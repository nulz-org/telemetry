"""Scalar, vectorized, closure-compiled, and stateful AST formula evaluation."""

from __future__ import annotations

import ast
import math
import operator
from array import array
from dataclasses import dataclass
from itertools import repeat
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from nulz_telemetry.channels import parse_numeric
from nulz_telemetry.formula_ast import (
    _IF_PLACEHOLDER,
    _NULL_PLACEHOLDER,
    _STATEFUL_FUNCTIONS,
    ALLOWED_FUNCTIONS,
    CompiledFormula,
    FormulaError,
    check_ast_and_bind,
    preprocess_formula,
    safe_pow,
)
from nulz_telemetry.formula_state import MAX_STATEFUL_HISTORY, StatefulEvalContext

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_SrcT = TypeVar("_SrcT")


class _KeyResolver(Protocol):
    def resolve_key(self, token: str, *, prefer_exact: bool = False) -> str | None: ...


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


@dataclass(frozen=True)
class _EvalEnv:
    bindings: Mapping[str, str]
    read_value: Callable[[str], Any]
    timestamp: float | None = None
    state: StatefulEvalContext | None = None


def _const_to_float(node: ast.Constant) -> float | None:
    val = node.value
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _eval_unary(node: ast.UnaryOp, env: _EvalEnv) -> float | None:
    val = _eval_node(node.operand, env)
    if val is None:
        return None
    if isinstance(node.op, ast.UAdd):
        return +val
    if isinstance(node.op, ast.USub):
        return -val
    if isinstance(node.op, ast.Not):
        return 0.0 if val != 0.0 else 1.0
    return None


def _eval_binop(node: ast.BinOp, env: _EvalEnv) -> float | None:
    left = _eval_node(node.left, env)
    right = _eval_node(node.right, env)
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


def _eval_boolop(node: ast.BoolOp, env: _EvalEnv) -> float | None:
    values: list[float] = []
    for item in node.values:
        val = _eval_node(item, env)
        if val is None:
            return None
        values.append(val)
    if isinstance(node.op, ast.And):
        return 1.0 if all(v != 0.0 for v in values) else 0.0
    if isinstance(node.op, ast.Or):
        return 1.0 if any(v != 0.0 for v in values) else 0.0
    return None


def _eval_compare(node: ast.Compare, env: _EvalEnv) -> float | None:
    current = _eval_node(node.left, env)
    if current is None:
        return None
    all_true = True
    for op, comparator in zip(node.ops, node.comparators, strict=True):
        nxt = _eval_node(comparator, env)
        if nxt is None:
            return None
        if all_true:
            cmp_fn = _CMP_OPS.get(type(op))
            if cmp_fn is None:
                return None
            all_true = cmp_fn(current, nxt)
        current = nxt
    return 1.0 if all_true else 0.0


def _eval_stateful_call(node: ast.Call, fn_name: str, env: _EvalEnv) -> float | None:
    if env.state is None:
        return None
    x_val = _eval_node(node.args[0], env)
    p_val = _eval_node(node.args[1], env)
    if x_val is None or p_val is None:
        return None
    if fn_name == "deriv":
        return env.state.step_deriv(id(node), x_val, p_val, env.timestamp)
    if fn_name == "ema":
        return env.state.step_ema(id(node), x_val, p_val, env.timestamp)
    return None


def _eval_call(node: ast.Call, env: _EvalEnv) -> float | None:
    if not isinstance(node.func, ast.Name):
        return None
    raw_fn = node.func.id
    if raw_fn == _IF_PLACEHOLDER:
        cond = _eval_node(node.args[0], env)
        if cond is None:
            return None
        branch = node.args[1] if cond != 0.0 else node.args[2]
        return _eval_node(branch, env)
    fn_name = raw_fn.lower()
    if fn_name in _STATEFUL_FUNCTIONS:
        return _eval_stateful_call(node, fn_name, env)
    _min_a, _max_a, impl = ALLOWED_FUNCTIONS[fn_name]
    args: list[float] = []
    for arg in node.args:
        val = _eval_node(arg, env)
        if val is None:
            return None
        args.append(val)
    out = impl(args)
    return float(out) if (out is not None and math.isfinite(out)) else None


def _eval_compound_node(node: ast.AST, env: _EvalEnv) -> float | None:
    if isinstance(node, ast.UnaryOp):
        return _eval_unary(node, env)
    if isinstance(node, ast.BinOp):
        return _eval_binop(node, env)
    if isinstance(node, ast.BoolOp):
        return _eval_boolop(node, env)
    if isinstance(node, ast.Compare):
        return _eval_compare(node, env)
    if isinstance(node, ast.Call):
        return _eval_call(node, env)
    return None


def _eval_node(node: ast.AST, env: _EvalEnv) -> float | None:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        return _const_to_float(node)
    if isinstance(node, ast.Name):
        if node.id == _NULL_PLACEHOLDER:
            return None
        channel_key = env.bindings.get(node.id)
        return None if channel_key is None else parse_numeric(env.read_value(channel_key))
    return _eval_compound_node(node, env)


def _sanitize_vec_infinities(buf: array[float]) -> array[float]:
    if math.inf not in buf and -math.inf not in buf:
        return buf
    nan = math.nan
    isfinite = math.isfinite
    return array("f", (v if isfinite(v) else nan for v in buf))


def _eval_vec_name(
    node: ast.Name,
    bindings: Mapping[str, str],
    cols_by_key: Mapping[str, Sequence[float | None]],
    length: int,
) -> array[float]:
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


def _eval_vec_binop(
    node: ast.BinOp,
    bindings: Mapping[str, str],
    cols_by_key: Mapping[str, Sequence[float | None]],
    length: int,
) -> array[float] | None:
    op = node.op
    if isinstance(op, ast.Div) and isinstance(node.right, ast.Constant):
        denom = _const_to_float(node.right)
        if denom is None or denom == 0.0 or not math.isfinite(denom):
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


def _eval_vec_unary(
    node: ast.UnaryOp,
    bindings: Mapping[str, str],
    cols_by_key: Mapping[str, Sequence[float | None]],
    length: int,
) -> array[float] | None:
    sub = _eval_vec_ast(node.operand, bindings, cols_by_key, length)
    if sub is None:
        return None
    if isinstance(node.op, ast.UAdd):
        return sub
    if isinstance(node.op, ast.USub):
        return array("f", map(operator.neg, sub))
    return None


def _eval_vec_ast(
    node: ast.AST,
    bindings: Mapping[str, str],
    cols_by_key: Mapping[str, Sequence[float | None]],
    length: int,
) -> array[float] | None:
    if isinstance(node, ast.Expression):
        return _eval_vec_ast(node.body, bindings, cols_by_key, length)
    if isinstance(node, ast.Constant):
        cval = _const_to_float(node)
        return (
            array("f", repeat(cval, length)) if (cval is not None and math.isfinite(cval)) else None
        )
    if isinstance(node, ast.Name):
        return _eval_vec_name(node, bindings, cols_by_key, length)
    if isinstance(node, ast.UnaryOp):
        return _eval_vec_unary(node, bindings, cols_by_key, length)
    if isinstance(node, ast.BinOp):
        return _eval_vec_binop(node, bindings, cols_by_key, length)
    return None


def _const_eval(value: float | None) -> Callable[[object], float | None]:
    def _eval(_src: object) -> float | None:
        return value

    return _eval


def _build_unary_fast(
    op: ast.unaryop,
    sub: Callable[[_SrcT], float | None],
) -> Callable[[_SrcT], float | None]:
    if isinstance(op, ast.UAdd):
        return sub
    if isinstance(op, ast.USub):

        def _neg(src: _SrcT) -> float | None:
            v = sub(src)
            return None if v is None else -v

        return _neg
    if isinstance(op, ast.Not):

        def _not(src: _SrcT) -> float | None:
            v = sub(src)
            return None if v is None else (0.0 if v != 0.0 else 1.0)

        return _not
    return _const_eval(None)


def _build_divmod_fast(
    div_fn: Callable[[float, float], float],
    left_fn: Callable[[_SrcT], float | None],
    right_fn: Callable[[_SrcT], float | None],
) -> Callable[[_SrcT], float | None]:
    isfinite = math.isfinite

    def _divmod(src: _SrcT) -> float | None:
        a = left_fn(src)
        if a is None:
            return None
        b = right_fn(src)
        if b is None or b == 0.0:
            return None
        out = div_fn(a, b)
        return out if isfinite(out) else None

    return _divmod


def _build_binop_fast(
    op: ast.operator,
    left_fn: Callable[[_SrcT], float | None],
    right_fn: Callable[[_SrcT], float | None],
) -> Callable[[_SrcT], float | None]:
    if isinstance(op, ast.Pow):

        def _pow(src: _SrcT) -> float | None:
            a = left_fn(src)
            b = right_fn(src)
            return None if (a is None or b is None) else safe_pow(a, b)

        return _pow
    if isinstance(op, (ast.Div, ast.Mod)):
        div_fn = operator.truediv if isinstance(op, ast.Div) else operator.mod
        return _build_divmod_fast(div_fn, left_fn, right_fn)
    op_fn = _BIN_OPS.get(type(op))
    if op_fn is None:
        return _const_eval(None)
    isfinite = math.isfinite

    def _bin(src: _SrcT) -> float | None:
        a = left_fn(src)
        if a is None:
            return None
        b = right_fn(src)
        if b is None:
            return None
        out = op_fn(a, b)
        return out if isfinite(out) else None

    return _bin


def _build_boolop_fast(
    op: ast.boolop,
    subs: tuple[Callable[[_SrcT], float | None], ...],
) -> Callable[[_SrcT], float | None]:
    is_and = isinstance(op, ast.And)

    def _bool(src: _SrcT) -> float | None:
        vals: list[float] = []
        for fn in subs:
            v = fn(src)
            if v is None:
                return None
            vals.append(v)
        truth = all(v != 0.0 for v in vals) if is_and else any(v != 0.0 for v in vals)
        return 1.0 if truth else 0.0

    return _bool


def _build_compare_fast(
    left_fn: Callable[[_SrcT], float | None],
    ops: tuple[Callable[[float, float], bool] | None, ...],
    comp_fns: tuple[Callable[[_SrcT], float | None], ...],
) -> Callable[[_SrcT], float | None]:
    def _cmp(src: _SrcT) -> float | None:
        cur = left_fn(src)
        if cur is None:
            return None
        all_true = True
        for cmp_fn, cfn in zip(ops, comp_fns, strict=True):
            nxt = cfn(src)
            if nxt is None or cmp_fn is None:
                return None
            if all_true:
                all_true = cmp_fn(cur, nxt)
            cur = nxt
        return 1.0 if all_true else 0.0

    return _cmp


def _build_call_fast(
    raw_fn: str,
    arg_fns: tuple[Callable[[_SrcT], float | None], ...],
) -> Callable[[_SrcT], float | None]:
    if raw_fn == _IF_PLACEHOLDER:
        c_fn, t_fn, f_fn = arg_fns

        def _if(src: _SrcT) -> float | None:
            cond = c_fn(src)
            if cond is None:
                return None
            return t_fn(src) if cond != 0.0 else f_fn(src)

        return _if
    _min_a, _max_a, impl = ALLOWED_FUNCTIONS[raw_fn.lower()]
    isfinite = math.isfinite

    def _call(src: _SrcT) -> float | None:
        vals: list[float] = []
        for fn in arg_fns:
            v = fn(src)
            if v is None:
                return None
            vals.append(v)
        out = impl(vals)
        return float(out) if (out is not None and isfinite(out)) else None

    return _call


def _build_compound_fast(
    node: ast.AST,
    bindings: Mapping[str, str],
    read_leaf: Callable[[str], Callable[[_SrcT], float | None]],
) -> Callable[[_SrcT], float | None]:
    if isinstance(node, ast.UnaryOp):
        return _build_unary_fast(
            node.op,
            _build_fast_evaluator(node.operand, bindings, read_leaf),
        )
    if isinstance(node, ast.BinOp):
        return _build_binop_fast(
            node.op,
            _build_fast_evaluator(node.left, bindings, read_leaf),
            _build_fast_evaluator(node.right, bindings, read_leaf),
        )
    if isinstance(node, ast.BoolOp):
        return _build_boolop_fast(
            node.op,
            tuple(_build_fast_evaluator(it, bindings, read_leaf) for it in node.values),
        )
    if isinstance(node, ast.Compare):
        return _build_compare_fast(
            _build_fast_evaluator(node.left, bindings, read_leaf),
            tuple(_CMP_OPS.get(type(op_i)) for op_i in node.ops),
            tuple(_build_fast_evaluator(c, bindings, read_leaf) for c in node.comparators),
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _build_call_fast(
            node.func.id,
            tuple(_build_fast_evaluator(a, bindings, read_leaf) for a in node.args),
        )
    return _const_eval(None)


def _build_fast_evaluator(
    node: ast.AST,
    bindings: Mapping[str, str],
    read_leaf: Callable[[str], Callable[[_SrcT], float | None]],
) -> Callable[[_SrcT], float | None]:
    if isinstance(node, ast.Expression):
        return _build_fast_evaluator(node.body, bindings, read_leaf)
    if isinstance(node, ast.Constant):
        return _const_eval(_const_to_float(node))
    if isinstance(node, ast.Name):
        if node.id == _NULL_PLACEHOLDER:
            return _const_eval(None)
        channel_key = bindings.get(node.id)
        return _const_eval(None) if channel_key is None else read_leaf(channel_key)
    return _build_compound_fast(node, bindings, read_leaf)


def _make_reader_leaf(channel_key: str) -> Callable[[Callable[[str], Any]], float | None]:
    def _read(read_value: Callable[[str], Any]) -> float | None:
        return parse_numeric(read_value(channel_key))

    return _read


def _make_col_leaf(
    col_index: Mapping[str, int],
) -> Callable[[str], Callable[[list[float]], float | None]]:
    isfinite = math.isfinite

    def _leaf(channel_key: str) -> Callable[[list[float]], float | None]:
        idx = col_index[channel_key]

        def _read(row: list[float]) -> float | None:
            v = row[idx]
            return v if isfinite(v) else None

        return _read

    return _leaf


def compile_formula(
    source: str,
    catalog: _KeyResolver,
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
    fast_eval = None if is_stateful else _build_fast_evaluator(tree, bindings, _make_reader_leaf)
    col_eval = (
        None if is_stateful else _build_fast_evaluator(tree, bindings, _make_col_leaf(col_index))
    )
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
        env = _EvalEnv(
            bindings=compiled.bindings,
            read_value=read_value,
            timestamp=timestamp,
            state=state,
        )
        result = _eval_node(compiled.tree, env)
    if result is None or not math.isfinite(result):
        return None
    return result


def eval_compiled_vector(
    compiled: CompiledFormula,
    cols_by_key: Mapping[str, Sequence[float | None]],
    length: int,
) -> array[float] | None:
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
