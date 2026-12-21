"""Scalar, vectorized, closure-compiled, and stateful AST formula evaluation."""

from __future__ import annotations

from array import array
import ast
from collections import deque
from itertools import repeat
import math
import operator
from typing import Any, Callable, Mapping, Sequence

from nulz_telemetry.channels import parse_numeric
from nulz_telemetry.formula_ast import (
    ALLOWED_FUNCTIONS,
    CompiledFormula,
    FormulaError,
    _IF_PLACEHOLDER,
    _NULL_PLACEHOLDER,
    _STATEFUL_FUNCTIONS,
    check_ast_and_bind,
    preprocess_formula,
    safe_pow,
)

MAX_STATEFUL_HISTORY = 256


class StatefulEvalContext:
    """Bounded per-callsite state for time-series formula primitives (deriv, ema)."""

    def __init__(self) -> None:
        self._deriv_hist: dict[int, deque[tuple[float, float]]] = {}
        self._ema_state: dict[int, tuple[float, float]] = {}

    def reset(self) -> None:
        self._deriv_hist.clear()
        self._ema_state.clear()

    def step_deriv(
        self,
        slot_id: int,
        value: float,
        window_s: float,
        timestamp: float | None,
    ) -> float | None:
        if (
            timestamp is None
            or not (math.isfinite(timestamp) and math.isfinite(value) and math.isfinite(window_s))
            or window_s <= 0.0
        ):
            return None
        hist = self._deriv_hist.get(slot_id)
        if hist is None:
            hist = deque(maxlen=MAX_STATEFUL_HISTORY)
            self._deriv_hist[slot_id] = hist
        elif hist and timestamp < hist[-1][0]:
            hist.clear()
        if hist and timestamp == hist[-1][0]:
            hist[-1] = (timestamp, value)
        else:
            hist.append((timestamp, value))
        cutoff = timestamp - window_s
        while len(hist) > 2 and hist[1][0] <= cutoff:
            hist.popleft()
        t0, v0 = hist[0]
        dt = timestamp - t0
        if dt <= 1e-6:
            return None
        rate = (value - v0) / dt
        return rate if math.isfinite(rate) else None

    def step_ema(
        self,
        slot_id: int,
        value: float,
        tau_s: float,
        timestamp: float | None,
    ) -> float | None:
        if not (math.isfinite(value) and math.isfinite(tau_s)) or tau_s < 0.0:
            return None
        if tau_s == 0.0 or timestamp is None or not math.isfinite(timestamp):
            if timestamp is not None and math.isfinite(timestamp):
                self._ema_state[slot_id] = (timestamp, value)
            return value
        prev = self._ema_state.get(slot_id)
        if prev is None or timestamp < prev[0]:
            self._ema_state[slot_id] = (timestamp, value)
            return value
        dt = timestamp - prev[0]
        if dt <= 0.0:
            return prev[1]
        alpha = 1.0 - math.exp(-dt / tau_s)
        smoothed = prev[1] + alpha * (value - prev[1])
        if not math.isfinite(smoothed):
            return None
        self._ema_state[slot_id] = (timestamp, smoothed)
        return smoothed


_CMP_OPS: dict[type[ast.cmpop], Callable[[float, float], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def _eval_node(
    node: ast.AST,
    bindings: Mapping[str, str],
    read_value: Callable[[str], Any],
    *,
    timestamp: float | None = None,
    state: StatefulEvalContext | None = None,
) -> float | None:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, bindings, read_value, timestamp=timestamp, state=state)

    if isinstance(node, ast.Constant):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id == _NULL_PLACEHOLDER:
            return None
        channel_key = bindings.get(node.id)
        return None if channel_key is None else parse_numeric(read_value(channel_key))

    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, bindings, read_value, timestamp=timestamp, state=state)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.Not):
            return 0.0 if val != 0.0 else 1.0
        return None

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, bindings, read_value, timestamp=timestamp, state=state)
        right = _eval_node(node.right, bindings, read_value, timestamp=timestamp, state=state)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Pow):
            return safe_pow(left, right)
        if isinstance(node.op, ast.Div):
            out = None if right == 0.0 else left / right
        elif isinstance(node.op, ast.Mod):
            out = None if right == 0.0 else left % right
        else:
            op_fn = _BIN_OPS.get(type(node.op))
            out = None if op_fn is None else op_fn(left, right)
        return out if (out is not None and math.isfinite(out)) else None

    if isinstance(node, ast.BoolOp):
        values: list[float] = []
        for item in node.values:
            val = _eval_node(item, bindings, read_value, timestamp=timestamp, state=state)
            if val is None:
                return None
            values.append(val)
        if isinstance(node.op, ast.And):
            return 1.0 if all(v != 0.0 for v in values) else 0.0
        if isinstance(node.op, ast.Or):
            return 1.0 if any(v != 0.0 for v in values) else 0.0
        return None

    if isinstance(node, ast.Compare):
        current = _eval_node(node.left, bindings, read_value, timestamp=timestamp, state=state)
        if current is None:
            return None
        all_true = True
        for op, comparator in zip(node.ops, node.comparators):
            nxt = _eval_node(comparator, bindings, read_value, timestamp=timestamp, state=state)
            if nxt is None:
                return None
            if all_true:
                cmp_fn = _CMP_OPS.get(type(op))
                if cmp_fn is None:
                    return None
                all_true = cmp_fn(current, nxt)
            current = nxt
        return 1.0 if all_true else 0.0

    if isinstance(node, ast.Call):
        raw_fn = node.func.id
        if raw_fn == _IF_PLACEHOLDER:
            cond = _eval_node(node.args[0], bindings, read_value, timestamp=timestamp, state=state)
            if cond is None:
                return None
            branch = node.args[1] if cond != 0.0 else node.args[2]
            return _eval_node(branch, bindings, read_value, timestamp=timestamp, state=state)
        fn_name = raw_fn.lower()
        if fn_name in _STATEFUL_FUNCTIONS:
            if state is None:
                return None
            x_val = _eval_node(node.args[0], bindings, read_value, timestamp=timestamp, state=state)
            p_val = _eval_node(node.args[1], bindings, read_value, timestamp=timestamp, state=state)
            if x_val is None or p_val is None:
                return None
            if fn_name == "deriv":
                return state.step_deriv(id(node), x_val, p_val, timestamp)
            if fn_name == "ema":
                return state.step_ema(id(node), x_val, p_val, timestamp)
            return None
        _min_a, _max_a, impl = ALLOWED_FUNCTIONS[fn_name]
        args: list[float] = []
        for arg in node.args:
            val = _eval_node(arg, bindings, read_value, timestamp=timestamp, state=state)
            if val is None:
                return None
            args.append(val)
        out = impl(args)
        return float(out) if (out is not None and math.isfinite(out)) else None

    return None


def _sanitize_vec_infinities(buf: array) -> array:
    if math.inf not in buf and -math.inf not in buf:
        return buf
    nan = math.nan
    isfinite = math.isfinite
    return array("f", (v if isfinite(v) else nan for v in buf))


def _eval_vec_ast(
    node: ast.AST,
    bindings: Mapping[str, str],
    cols_by_key: Mapping[str, Sequence[float]],
    length: int,
) -> array | None:
    if isinstance(node, ast.Expression):
        return _eval_vec_ast(node.body, bindings, cols_by_key, length)
    if isinstance(node, ast.Constant):
        cval = float(node.value)
        return array("f", repeat(cval, length)) if math.isfinite(cval) else None
    if isinstance(node, ast.Name):
        if node.id == _NULL_PLACEHOLDER:
            return array("f", repeat(math.nan, length))
        channel_key = bindings.get(node.id)
        col = None if channel_key is None else cols_by_key.get(channel_key)
        if col is None:
            return array("f", repeat(math.nan, length))
        if isinstance(col, array) and col.typecode == "f":
            return _sanitize_vec_infinities(col)
        nan = math.nan
        isfinite = math.isfinite
        return array("f", (float(v) if (v is not None and isfinite(v)) else nan for v in col))
    if isinstance(node, ast.UnaryOp):
        sub = _eval_vec_ast(node.operand, bindings, cols_by_key, length)
        if sub is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return sub
        if isinstance(node.op, ast.USub):
            return array("f", map(operator.neg, sub))
        return None
    if isinstance(node, ast.BinOp):
        op = node.op
        if isinstance(op, ast.Div) and isinstance(node.right, ast.Constant):
            denom = float(node.right.value)
            if denom == 0.0 or not math.isfinite(denom):
                return array("f", repeat(math.nan, length))
            left = _eval_vec_ast(node.left, bindings, cols_by_key, length)
            if left is None:
                return None
            return _sanitize_vec_infinities(
                array("f", map(operator.mul, left, repeat(1.0 / denom, length)))
            )
        op_fn = _BIN_OPS.get(type(op))
        if op_fn is None:
            return None
        left = _eval_vec_ast(node.left, bindings, cols_by_key, length)
        right = None if left is None else _eval_vec_ast(node.right, bindings, cols_by_key, length)
        if left is None or right is None:
            return None
        return _sanitize_vec_infinities(array("f", map(op_fn, left, right)))
    return None


def _build_fast_evaluator(
    node: ast.AST,
    bindings: Mapping[str, str],
    *,
    col_index: Mapping[str, int] | None = None,
) -> Callable[[Any], float | None]:
    isfinite = math.isfinite

    if isinstance(node, ast.Expression):
        return _build_fast_evaluator(node.body, bindings, col_index=col_index)

    if isinstance(node, ast.Constant):
        cval = float(node.value)
        return lambda _src, _c=cval: _c

    if isinstance(node, ast.Name):
        if node.id == _NULL_PLACEHOLDER:
            return lambda _src: None
        channel_key = bindings.get(node.id)
        if channel_key is None:
            return lambda _src: None
        if col_index is not None:
            idx = col_index[channel_key]
            return lambda row, _i=idx: (v if (v := row[_i]) == v and isfinite(v) else None)
        return lambda read_value, _k=channel_key: parse_numeric(read_value(_k))

    if isinstance(node, ast.UnaryOp):
        sub = _build_fast_evaluator(node.operand, bindings, col_index=col_index)
        if isinstance(node.op, ast.UAdd):
            return lambda src, _s=sub: _s(src)
        if isinstance(node.op, ast.USub):
            return lambda src, _s=sub: (None if (v := _s(src)) is None else -v)
        if isinstance(node.op, ast.Not):
            return lambda src, _s=sub: (None if (v := _s(src)) is None else (0.0 if v != 0.0 else 1.0))
        return lambda _src: None

    if isinstance(node, ast.BinOp):
        lf = _build_fast_evaluator(node.left, bindings, col_index=col_index)
        rf = _build_fast_evaluator(node.right, bindings, col_index=col_index)
        op = node.op
        if isinstance(op, ast.Pow):
            return lambda src, _l=lf, _r=rf: (
                None if ((a := _l(src)) is None or (b := _r(src)) is None) else safe_pow(a, b)
            )
        if isinstance(op, (ast.Div, ast.Mod)):
            op_fn = operator.truediv if isinstance(op, ast.Div) else operator.mod

            def _divmod(src, _l=lf, _r=rf, _fn=op_fn):
                a = _l(src)
                if a is None:
                    return None
                b = _r(src)
                if b is None or b == 0.0:
                    return None
                out = _fn(a, b)
                return out if isfinite(out) else None

            return _divmod
        op_fn = _BIN_OPS.get(type(op))
        if op_fn is None:
            return lambda _src: None

        def _bin(src, _l=lf, _r=rf, _fn=op_fn):
            a = _l(src)
            if a is None:
                return None
            b = _r(src)
            if b is None:
                return None
            out = _fn(a, b)
            return out if isfinite(out) else None

        return _bin

    if isinstance(node, ast.BoolOp):
        subs = tuple(_build_fast_evaluator(it, bindings, col_index=col_index) for it in node.values)
        is_and = isinstance(node.op, ast.And)

        def _bool(src, _subs=subs, _and=is_and):
            vals = []
            for fn in _subs:
                v = fn(src)
                if v is None:
                    return None
                vals.append(v)
            return 1.0 if (all(v != 0.0 for v in vals) if _and else any(v != 0.0 for v in vals)) else 0.0

        return _bool

    if isinstance(node, ast.Compare):
        lf = _build_fast_evaluator(node.left, bindings, col_index=col_index)
        comp_fns = tuple(_build_fast_evaluator(c, bindings, col_index=col_index) for c in node.comparators)
        cmp_ops = tuple(_CMP_OPS.get(type(op_i)) for op_i in node.ops)

        def _cmp(src, _l=lf, _ops=cmp_ops, _comps=comp_fns):
            cur = _l(src)
            if cur is None:
                return None
            all_true = True
            for cmp_fn, cfn in zip(_ops, _comps):
                nxt = cfn(src)
                if nxt is None or cmp_fn is None:
                    return None
                if all_true:
                    all_true = cmp_fn(cur, nxt)
                cur = nxt
            return 1.0 if all_true else 0.0

        return _cmp

    if isinstance(node, ast.Call):
        raw_fn = node.func.id
        arg_fns = tuple(_build_fast_evaluator(a, bindings, col_index=col_index) for a in node.args)
        if raw_fn == _IF_PLACEHOLDER:
            c_fn, t_fn, f_fn = arg_fns
            return lambda src, _c=c_fn, _t=t_fn, _f=f_fn: (
                None if (cond := _c(src)) is None else (_t(src) if cond != 0.0 else _f(src))
            )
        _min_a, _max_a, impl = ALLOWED_FUNCTIONS[raw_fn.lower()]

        def _call(src, _args=arg_fns, _impl=impl):
            vals = []
            for fn in _args:
                v = fn(src)
                if v is None:
                    return None
                vals.append(v)
            out = _impl(vals)
            return float(out) if (out is not None and isfinite(out)) else None

        return _call

    return lambda _src: None


def compile_formula(
    source: str,
    catalog: Any,
    *,
    allow_stateful: bool = False,
) -> CompiledFormula:
    """Parse, validate, and bind one formula against ``catalog``."""
    expr_text, placeholders = preprocess_formula(source)
    try:
        tree = ast.parse(expr_text, mode="eval")
    except SyntaxError as error:
        raise FormulaError(f"Syntax error in formula: {error.msg}.", error.offset) from error

    bindings, deps, is_stateful = check_ast_and_bind(
        tree,
        placeholders,
        lambda token, bracketed: catalog.resolve_key(token, prefer_exact=bracketed),
        allow_stateful=allow_stateful,
    )
    col_index = {dep: idx for idx, dep in enumerate(deps)}
    fast_eval = None if is_stateful else _build_fast_evaluator(tree, bindings)
    col_eval = None if is_stateful else _build_fast_evaluator(tree, bindings, col_index=col_index)
    return CompiledFormula(
        source=source.strip(),
        tree=tree,
        bindings=bindings,
        dependencies=deps,
        fast_eval=fast_eval,
        col_eval=col_eval,
        col_deps=deps,
        is_stateful=is_stateful,
    )


def evaluate_compiled(
    compiled: CompiledFormula,
    read_value: Callable[[str], Any],
    *,
    timestamp: float | None = None,
    state: StatefulEvalContext | None = None,
) -> float | None:
    """Evaluate a pre-compiled formula using ``read_value(channel_key)``."""
    if not compiled.is_stateful and compiled.fast_eval is not None:
        result = compiled.fast_eval(read_value)
    else:
        result = _eval_node(
            compiled.tree,
            compiled.bindings,
            read_value,
            timestamp=timestamp,
            state=state,
        )
    if result is None or not math.isfinite(result):
        return None
    return result


def eval_compiled_vector(
    compiled: CompiledFormula,
    cols_by_key: Mapping[str, Sequence[float]],
    length: int,
) -> array | None:
    """Fast vectorized evaluation for pure arithmetic compiled formulas, or None."""
    if compiled.is_stateful:
        return None
    return _eval_vec_ast(compiled.tree, compiled.bindings, cols_by_key, length)


__all__ = [
    "MAX_STATEFUL_HISTORY",
    "StatefulEvalContext",
    "compile_formula",
    "eval_compiled_vector",
    "evaluate_compiled",
]
