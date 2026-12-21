"""Safe AST arithmetic evaluators for scale rules and single-value codecs."""

from __future__ import annotations

import ast
import math
import operator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_MAX_EXPR_LENGTH = 256
_MAX_CODEC_AST_NODES = 128
_MAX_CODEC_AST_DEPTH = 32
_MAX_POWER_EXPONENT = 100.0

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


def _fn_abs(args: list[float]) -> float:
    return abs(args[0])


def _fn_clamp(args: list[float]) -> float:
    return min(args[2], max(args[1], args[0]))


def _fn_sqrt(args: list[float]) -> float | None:
    return None if args[0] < 0.0 else math.sqrt(args[0])


def _fn_round(args: list[float]) -> float:
    digits = 0 if len(args) == 1 else int(max(0, min(6, round(args[1]))))
    return round(args[0], digits)


_EXPR_FUNCS: dict[str, tuple[int, int, Callable[[list[float]], float | None]]] = {
    "abs": (1, 1, _fn_abs),
    "min": (2, 16, min),
    "max": (2, 16, max),
    "clamp": (3, 3, _fn_clamp),
    "sqrt": (1, 1, _fn_sqrt),
    "round": (1, 2, _fn_round),
}


def _extract_finite_constant(value: object, context: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"non-finite constant in {context}")
        return result
    raise ValueError(f"unsupported constant {value!r} in {context}")


def _eval_scale_binop(node: ast.BinOp, expr: str, x_val: float) -> float:
    op = _SAFE_SCALE_BINOPS.get(type(node.op))
    if op is None:
        raise ValueError(f"unsupported operator in scale expression {expr!r}")
    left = _eval_scale_node(node.left, expr, x_val)
    right = _eval_scale_node(node.right, expr, x_val)
    if isinstance(node.op, ast.Div) and right == 0.0:
        raise ValueError(f"division by zero in scale expression {expr!r}")
    val = op(left, right)
    if not math.isfinite(val):
        raise ValueError(f"non-finite result in scale expression {expr!r}")
    return val


def _eval_scale_node(node: ast.AST, expr: str, x_val: float) -> float:
    if isinstance(node, ast.Expression):
        return _eval_scale_node(node.body, expr, x_val)
    if isinstance(node, ast.Constant):
        return _extract_finite_constant(node.value, "scale expression")
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x_val
        raise ValueError(f"unknown identifier {node.id!r} in scale expression")
    if isinstance(node, ast.UnaryOp):
        op = _EXPR_UNARYOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported unary operator in scale expression {expr!r}")
        return op(_eval_scale_node(node.operand, expr, x_val))
    if isinstance(node, ast.BinOp):
        return _eval_scale_binop(node, expr, x_val)
    raise ValueError(f"unsupported syntax {type(node).__name__} in scale expression {expr!r}")


def evaluate_scale_expression(expr: str, x: float = 1.0) -> float:
    """Safely evaluate a linear/affine arithmetic expression over optional ``x``.

    Supports numeric constants, ``x``, parentheses, unary ``+/-``, and binary
    ``+``, ``-``, ``*``, ``/``. Rejects attribute access, calls, and non-finite
    results.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("scale expression must be a non-empty string")
    if len(expr) > _MAX_EXPR_LENGTH:
        raise ValueError("scale expression exceeds maximum length (256)")
    x_val = float(x)
    if not math.isfinite(x_val):
        raise ValueError("scale expression input x must be finite")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"invalid scale expression {expr!r}: {exc}") from exc

    try:
        result = _eval_scale_node(tree, expr, x_val)
    except RecursionError as exc:
        raise ValueError(f"scale expression {expr!r} is too deeply nested") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite result in scale expression {expr!r}")
    return result


class _RawExprCompiler:
    def __init__(self, expr: str) -> None:
        self._expr = expr
        self._node_count = 0

    def compile(self, node: ast.AST, depth: int = 0) -> Callable[[float], float | None]:
        self._node_count += 1
        if self._node_count > _MAX_CODEC_AST_NODES:
            raise ValueError(f"codec expression {self._expr!r} exceeds AST node limit")
        if depth > _MAX_CODEC_AST_DEPTH:
            raise ValueError(f"codec expression {self._expr!r} exceeds AST depth limit")
        if isinstance(node, ast.Expression):
            return self.compile(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            cval = _extract_finite_constant(node.value, "codec expression")
            return self._make_const(cval)
        if isinstance(node, ast.Name):
            if node.id in ("raw", "x"):
                return self._identity
            raise ValueError(f"unknown identifier {node.id!r} in codec expression (use 'raw')")
        if isinstance(node, ast.UnaryOp):
            return self._compile_unary(node, depth)
        if isinstance(node, ast.BinOp):
            return self._compile_binop(node, depth)
        if isinstance(node, ast.Call):
            return self._compile_call(node, depth)
        raise ValueError(
            f"unsupported syntax {type(node).__name__} in codec expression {self._expr!r}"
        )

    @staticmethod
    def _identity(raw: float) -> float:
        return raw

    @staticmethod
    def _make_const(value: float) -> Callable[[float], float | None]:
        def _const(_raw: float) -> float:
            return value

        return _const

    def _compile_unary(self, node: ast.UnaryOp, depth: int) -> Callable[[float], float | None]:
        op = _EXPR_UNARYOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported unary op in codec expression {self._expr!r}")
        sub = self.compile(node.operand, depth + 1)

        def _unary(raw: float) -> float | None:
            val = sub(raw)
            return None if val is None else op(val)

        return _unary

    def _compile_pow(
        self,
        left_fn: Callable[[float], float | None],
        right_fn: Callable[[float], float | None],
    ) -> Callable[[float], float | None]:
        def _pow(raw: float) -> float | None:
            a = left_fn(raw)
            b = right_fn(raw)
            if a is None or b is None or abs(b) > _MAX_POWER_EXPONENT:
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

    def _compile_binop(self, node: ast.BinOp, depth: int) -> Callable[[float], float | None]:
        if isinstance(node.op, ast.Pow):
            return self._compile_pow(
                self.compile(node.left, depth + 1),
                self.compile(node.right, depth + 1),
            )
        op = _EXPR_BINOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported binary op in codec expression {self._expr!r}")
        left_fn = self.compile(node.left, depth + 1)
        right_fn = self.compile(node.right, depth + 1)
        is_div_mod = isinstance(node.op, (ast.Div, ast.Mod))

        def _bin(raw: float) -> float | None:
            a = left_fn(raw)
            b = right_fn(raw)
            if a is None or b is None or (is_div_mod and b == 0.0):
                return None
            out = op(a, b)
            return out if math.isfinite(out) else None

        return _bin

    def _compile_call(self, node: ast.Call, depth: int) -> Callable[[float], float | None]:
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError(f"unsupported function call in codec expression {self._expr!r}")
        spec = _EXPR_FUNCS.get(node.func.id.lower())
        if spec is None:
            raise ValueError(f"unsupported function {node.func.id!r} in codec expression")
        min_a, max_a, impl = spec
        if not (min_a <= len(node.args) <= max_a):
            raise ValueError(f"function {node.func.id!r} arity mismatch in codec expression")
        arg_fns = tuple(self.compile(a, depth + 1) for a in node.args)

        def _call(raw: float) -> float | None:
            vals: list[float] = []
            for fn in arg_fns:
                v = fn(raw)
                if v is None:
                    return None
                vals.append(v)
            out = impl(vals)
            return float(out) if (out is not None and math.isfinite(out)) else None

        return _call


def compile_raw_expr(expr: str) -> Callable[[float], float | None]:
    """Compile a safe single-variable AST expression over ``raw`` (or ``x``)."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("ExprCodec.expr must be a non-empty string")
    if len(expr) > _MAX_EXPR_LENGTH:
        raise ValueError("ExprCodec.expr exceeds maximum length (256)")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"invalid codec expression {expr!r}: {exc}") from exc
    return _RawExprCompiler(expr).compile(tree)


__all__ = [
    "compile_raw_expr",
    "evaluate_scale_expression",
]
