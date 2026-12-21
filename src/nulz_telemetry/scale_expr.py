"""Safe AST arithmetic evaluators for scale rules and single-value codecs."""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable

_SAFE_SCALE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_EXPR_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    **_SAFE_SCALE_BINOPS,
    ast.Mod: operator.mod,
}
_EXPR_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_EXPR_FUNCS: dict[str, tuple[int, int, Callable[[list[float]], float | None]]] = {
    "abs": (1, 1, lambda a: abs(a[0])),
    "min": (2, 16, lambda a: min(a)),
    "max": (2, 16, lambda a: max(a)),
    "clamp": (3, 3, lambda a: min(a[2], max(a[1], a[0]))),
    "sqrt": (1, 1, lambda a: None if a[0] < 0.0 else math.sqrt(a[0])),
    "round": (1, 2, lambda a: round(a[0], 0 if len(a) == 1 else int(max(0, min(6, round(a[1])))))),
}


def evaluate_scale_expression(expr: str, x: float = 1.0) -> float:
    """Safely evaluate a linear/affine arithmetic expression over optional ``x``.

    Supports numeric constants, ``x``, parentheses, unary ``+/-``, and binary
    ``+``, ``-``, ``*``, ``/``. Rejects attribute access, calls, and non-finite
    results.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("scale expression must be a non-empty string")
    if len(expr) > 256:
        raise ValueError("scale expression exceeds maximum length (256)")
    x_val = float(x)
    if not math.isfinite(x_val):
        raise ValueError("scale expression input x must be finite")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"invalid scale expression {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"unsupported constant {node.value!r} in scale expression")
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("non-finite constant in scale expression")
            return val
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x_val
            raise ValueError(f"unknown identifier {node.id!r} in scale expression")
        if isinstance(node, ast.UnaryOp):
            op = _EXPR_UNARYOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported unary operator in scale expression {expr!r}")
            return op(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op = _SAFE_SCALE_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported operator in scale expression {expr!r}")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0.0:
                raise ValueError(f"division by zero in scale expression {expr!r}")
            val = op(left, right)
            if not math.isfinite(val):
                raise ValueError(f"non-finite result in scale expression {expr!r}")
            return val
        raise ValueError(
            f"unsupported syntax {type(node).__name__} in scale expression {expr!r}"
        )

    try:
        result = _eval(tree)
    except RecursionError as exc:
        raise ValueError(f"scale expression {expr!r} is too deeply nested") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite result in scale expression {expr!r}")
    return result


def compile_raw_expr(expr: str) -> Callable[[float], float | None]:
    """Compile a safe single-variable AST expression over ``raw`` (or ``x``)."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("ExprCodec.expr must be a non-empty string")
    if len(expr) > 256:
        raise ValueError("ExprCodec.expr exceeds maximum length (256)")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"invalid codec expression {expr!r}: {exc}") from exc

    node_count = 0

    def _compile(node: ast.AST, depth: int = 0) -> Callable[[float], float | None]:
        nonlocal node_count
        node_count += 1
        if node_count > 128:
            raise ValueError(f"codec expression {expr!r} exceeds AST node limit")
        if depth > 32:
            raise ValueError(f"codec expression {expr!r} exceeds AST depth limit")
        if isinstance(node, ast.Expression):
            return _compile(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"unsupported constant {node.value!r} in codec expression")
            cval = float(node.value)
            if not math.isfinite(cval):
                raise ValueError("non-finite constant in codec expression")
            return lambda _r, _c=cval: _c
        if isinstance(node, ast.Name):
            if node.id in ("raw", "x"):
                return lambda r: r
            raise ValueError(f"unknown identifier {node.id!r} in codec expression (use 'raw')")
        if isinstance(node, ast.UnaryOp):
            op = _EXPR_UNARYOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported unary op in codec expression {expr!r}")
            sub = _compile(node.operand, depth + 1)
            return lambda r, _s=sub, _op=op: None if (v := _s(r)) is None else _op(v)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                lf = _compile(node.left, depth + 1)
                rf = _compile(node.right, depth + 1)

                def _pow(r: float, _l=lf, _r=rf) -> float | None:
                    a = _l(r)
                    b = _r(r)
                    if a is None or b is None or abs(b) > 100.0:
                        return None
                    if a == 0.0 and b < 0.0:
                        return None
                    if a < 0.0 and b != math.trunc(b):
                        return None
                    try:
                        out = math.pow(a, b)
                    except (OverflowError, ValueError):
                        return None
                    return out if math.isfinite(out) else None

                return _pow
            op = _EXPR_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported binary op in codec expression {expr!r}")
            lf = _compile(node.left, depth + 1)
            rf = _compile(node.right, depth + 1)
            is_div_mod = isinstance(node.op, (ast.Div, ast.Mod))

            def _bin(r: float, _l=lf, _r=rf, _op=op, _dm=is_div_mod) -> float | None:
                a = _l(r)
                b = _r(r)
                if a is None or b is None or (_dm and b == 0.0):
                    return None
                out = _op(a, b)
                return out if math.isfinite(out) else None

            return _bin
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError(f"unsupported function call in codec expression {expr!r}")
            spec = _EXPR_FUNCS.get(node.func.id.lower())
            if spec is None:
                raise ValueError(f"unsupported function {node.func.id!r} in codec expression")
            min_a, max_a, impl = spec
            if not (min_a <= len(node.args) <= max_a):
                raise ValueError(f"function {node.func.id!r} arity mismatch in codec expression")
            arg_fns = tuple(_compile(a, depth + 1) for a in node.args)

            def _call(r: float, _af=arg_fns, _impl=impl) -> float | None:
                vals: list[float] = []
                for fn in _af:
                    v = fn(r)
                    if v is None:
                        return None
                    vals.append(v)
                out = _impl(vals)
                return float(out) if (out is not None and math.isfinite(out)) else None

            return _call
        raise ValueError(f"unsupported syntax {type(node).__name__} in codec expression {expr!r}")

    return _compile(tree)


__all__ = [
    "compile_raw_expr",
    "evaluate_scale_expression",
]
