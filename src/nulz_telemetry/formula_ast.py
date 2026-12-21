"""Safe AST formula preprocessing, whitelisted validation, and cycle detection."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

MAX_FORMULA_LENGTH = 500
MAX_AST_NODES = 256
MAX_AST_DEPTH = 32
MAX_POWER_EXPONENT = 100.0

_IF_PLACEHOLDER = "__nulz_if__"
_NULL_PLACEHOLDER = "__nulz_null__"
_REF_PREFIX = "__nulz_ref_"
_IF_ARG_COUNT = 3
_STATEFUL_FUNCTIONS: dict[str, tuple[int, int]] = {
    "deriv": (2, 2),
    "ema": (2, 2),
}


class FormulaError(ValueError):
    """Raised when a formula has invalid syntax or references."""

    def __init__(self, message: str, position: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.position = position


@dataclass(frozen=True)
class FormulaValidation:
    """Outcome of parsing, binding, and cycle-checking a formula."""

    ok: bool
    dependencies: tuple[str, ...] = ()
    error: str = ""
    compiled: CompiledFormula | None = None


@dataclass(frozen=True)
class CompiledFormula:
    """Validated AST bound to canonical channel keys."""

    source: str
    tree: ast.Expression
    bindings: dict[str, str]
    dependencies: tuple[str, ...]
    fast_eval: Callable[[Callable[[str], Any]], float | None] | None = None
    col_eval: Callable[[list[float]], float | None] | None = None
    col_deps: tuple[str, ...] = ()
    is_stateful: bool = False


def _fn_abs(args: list[float]) -> float:
    return abs(args[0])


def _fn_min(args: list[float]) -> float:
    return min(args)


def _fn_max(args: list[float]) -> float:
    return max(args)


def _fn_avg(args: list[float]) -> float:
    return sum(args) / len(args)


def _fn_clamp(args: list[float]) -> float:
    x, lo, hi = args
    return min(hi, max(lo, x))


def _fn_sqrt(args: list[float]) -> float | None:
    if args[0] < 0.0:
        return None
    return math.sqrt(args[0])


def safe_pow(base: float, exp: float) -> float | None:
    """Bounded exponentiation returning ``None`` on overflow or domain errors."""
    if not (math.isfinite(base) and math.isfinite(exp)):
        return None
    if abs(exp) > MAX_POWER_EXPONENT:
        return None
    if base == 0.0 and exp < 0.0:
        return None
    if base < 0.0 and exp != math.trunc(exp):
        return None
    try:
        value = math.pow(base, exp)
    except (OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _fn_pow(args: list[float]) -> float | None:
    return safe_pow(args[0], args[1])


def _fn_round(args: list[float]) -> float:
    x = args[0]
    digits = 0 if len(args) == 1 else int(max(0, min(6, round(args[1]))))
    return round(x, digits)


ALLOWED_FUNCTIONS: dict[str, tuple[int, int, Callable[[list[float]], float | None]]] = {
    "abs": (1, 1, _fn_abs),
    "min": (2, 16, _fn_min),
    "max": (2, 16, _fn_max),
    "avg": (1, 16, _fn_avg),
    "clamp": (3, 3, _fn_clamp),
    "sqrt": (1, 1, _fn_sqrt),
    "pow": (2, 2, _fn_pow),
    "round": (1, 2, _fn_round),
}


def _scan_bracket_ref(
    trimmed: str,
    start: int,
    placeholders: dict[str, tuple[str, bool]],
) -> tuple[str, int]:
    n = len(trimmed)
    i = start + 1
    buf: list[str] = []
    while i < n and trimmed[i] != "]":
        if trimmed[i] == "[":
            raise FormulaError('Nested "[" in channel reference.', i)
        buf.append(trimmed[i])
        i += 1
    if i >= n or trimmed[i] != "]":
        raise FormulaError('Unclosed "[" channel reference.', start)
    raw_ref = "".join(buf).strip()
    if not raw_ref:
        raise FormulaError("Empty channel reference [].", start)
    placeholder = f"{_REF_PREFIX}{len(placeholders)}__"
    placeholders[placeholder] = (raw_ref, True)
    return placeholder, i + 1


def _scan_number(trimmed: str, start: int) -> tuple[str, int]:
    n = len(trimmed)
    i = start
    has_dot = False
    while i < n and (trimmed[i].isdigit() or trimmed[i] == "."):
        if trimmed[i] == ".":
            if has_dot:
                raise FormulaError("Invalid number literal.", i)
            has_dot = True
        i += 1
    if i < n and trimmed[i] in ("e", "E"):
        exp_pos = i
        i += 1
        if i < n and trimmed[i] in ("+", "-"):
            i += 1
        digits_start = i
        while i < n and trimmed[i].isdigit():
            i += 1
        if i == digits_start:
            raise FormulaError("Invalid exponent in number literal.", exp_pos)
    raw_num = trimmed[start:i]
    try:
        val = float(raw_num)
    except ValueError as error:
        raise FormulaError(f'Invalid number "{raw_num}".', start) from error
    if not math.isfinite(val):
        raise FormulaError(f'Invalid number "{raw_num}".', start)
    return raw_num, i


def _scan_identifier(trimmed: str, start: int) -> tuple[str, int]:
    n = len(trimmed)
    i = start
    while i < n and (trimmed[i].isalnum() or trimmed[i] == "_"):
        i += 1
    ident = trimmed[start:i]
    if ident.startswith("__"):
        raise FormulaError(f'Disallowed identifier "{ident}".', start)
    lower = ident.lower()
    if lower in ("and", "or", "not"):
        return f" {lower} ", i
    if lower == "null":
        return _NULL_PLACEHOLDER, i
    if lower == "if":
        j = i
        while j < n and trimmed[j].isspace():
            j += 1
        if j < n and trimmed[j] == "(":
            return _IF_PLACEHOLDER, i
        raise FormulaError('Unexpected keyword "if" without "(".', start)
    return ident, i


def _scan_operator(trimmed: str, i: int) -> tuple[str, int]:
    two = trimmed[i : i + 2]
    if two in ("<=", ">=", "==", "!=", "**"):
        return two, i + 2
    if two == "&&":
        return " and ", i + 2
    if two == "||":
        return " or ", i + 2
    ch = trimmed[i]
    if ch == "^":
        return " ** ", i + 1
    if ch == "!":
        return " not ", i + 1
    if ch in "+-*/%<>(),":
        return ch, i + 1
    raise FormulaError(f'Unexpected character "{ch}".', i)


def preprocess_formula(source: str) -> tuple[str, dict[str, tuple[str, bool]]]:
    """Translate formula syntax into a restricted Python expression string."""
    if not isinstance(source, str):
        raise FormulaError("Formula must be a string.", 0)
    trimmed = source.strip()
    if not trimmed:
        raise FormulaError("Enter a formula expression.", 0)
    if len(trimmed) > MAX_FORMULA_LENGTH:
        raise FormulaError(
            f"Formula exceeds maximum length of {MAX_FORMULA_LENGTH} characters.",
            MAX_FORMULA_LENGTH,
        )

    out: list[str] = []
    placeholders: dict[str, tuple[str, bool]] = {}
    i = 0
    n = len(trimmed)

    while i < n:
        ch = trimmed[i]
        if ch.isspace():
            out.append(" ")
            i += 1
        elif ch == "[":
            token, i = _scan_bracket_ref(trimmed, i, placeholders)
            out.append(token)
        elif ch.isdigit() or (ch == "." and i + 1 < n and trimmed[i + 1].isdigit()):
            token, i = _scan_number(trimmed, i)
            out.append(token)
        elif ch.isalpha() or ch == "_":
            token, i = _scan_identifier(trimmed, i)
            out.append(token)
        else:
            token, i = _scan_operator(trimmed, i)
            out.append(token)

    return "".join(out).strip(), placeholders


class _AstBinder:
    def __init__(
        self,
        placeholders: Mapping[str, tuple[str, bool]],
        resolver: Callable[[str, bool], str | None],
        *,
        allow_stateful: bool,
    ) -> None:
        self._placeholders = placeholders
        self._resolver = resolver
        self._allow_stateful = allow_stateful
        self.bindings: dict[str, str] = {}
        self.deps: list[str] = []
        self._seen_deps: set[str] = set()
        self.unknown: list[str] = []
        self._node_count = 0
        self.is_stateful = False

    def walk(self, node: ast.AST, depth: int) -> None:
        self._node_count += 1
        if self._node_count > MAX_AST_NODES:
            raise FormulaError("Formula is too complex.")
        if depth > MAX_AST_DEPTH:
            raise FormulaError("Formula nesting depth is too deep.")

        if isinstance(node, ast.Expression):
            self.walk(node.body, depth + 1)
        elif isinstance(node, ast.Constant):
            self._check_constant(node)
        elif isinstance(node, ast.Name):
            self._bind_name(node)
        else:
            self._walk_compound(node, depth)

    def _walk_compound(self, node: ast.AST, depth: int) -> None:
        if isinstance(node, ast.UnaryOp):
            self._check_unary(node, depth)
        elif isinstance(node, ast.BinOp):
            self._check_binop(node, depth)
        elif isinstance(node, ast.BoolOp):
            self._check_boolop(node, depth)
        elif isinstance(node, ast.Compare):
            self._check_compare(node, depth)
        elif isinstance(node, ast.Call):
            self._check_call(node, depth)
        else:
            raise FormulaError(f"Unsupported expression construct: {type(node).__name__}.")

    @staticmethod
    def _check_constant(node: ast.Constant) -> None:
        val = node.value
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            raise FormulaError("Only finite numeric literals are allowed.")

    def _bind_name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise FormulaError("Invalid reference context.")
        if node.id == _IF_PLACEHOLDER:
            raise FormulaError('Unexpected use of "if".')
        if node.id == _NULL_PLACEHOLDER:
            return
        if node.id in self._placeholders:
            raw_ref, bracketed = self._placeholders[node.id]
        else:
            raw_ref, bracketed = node.id, False
        target = self._resolver(raw_ref, bracketed)
        if target is None:
            self.unknown.append(f"[{raw_ref}]" if bracketed else raw_ref)
            return
        self.bindings[node.id] = target
        if target not in self._seen_deps:
            self._seen_deps.add(target)
            self.deps.append(target)

    def _check_unary(self, node: ast.UnaryOp, depth: int) -> None:
        if not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
            raise FormulaError("Unsupported unary operator.")
        self.walk(node.operand, depth + 1)

    def _check_binop(self, node: ast.BinOp, depth: int) -> None:
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)):
            raise FormulaError("Unsupported binary operator.")
        self.walk(node.left, depth + 1)
        self.walk(node.right, depth + 1)

    def _check_boolop(self, node: ast.BoolOp, depth: int) -> None:
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise FormulaError("Unsupported boolean operator.")
        for value in node.values:
            self.walk(value, depth + 1)

    def _check_compare(self, node: ast.Compare, depth: int) -> None:
        for op in node.ops:
            if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                raise FormulaError("Unsupported comparison operator.")
        self.walk(node.left, depth + 1)
        for comparator in node.comparators:
            self.walk(comparator, depth + 1)

    def _check_call(self, node: ast.Call, depth: int) -> None:
        if not isinstance(node.func, ast.Name):
            raise FormulaError("Only direct function calls are allowed.")
        if node.keywords:
            raise FormulaError("Keyword arguments are not supported in formulas.")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise FormulaError("Starred arguments are not supported.")
        self._check_call_target(node.func.id, len(node.args))
        for arg in node.args:
            self.walk(arg, depth + 1)

    def _check_call_target(self, raw_fn: str, arg_count: int) -> None:
        if raw_fn == _IF_PLACEHOLDER:
            if arg_count != _IF_ARG_COUNT:
                raise FormulaError("if() expects 3 arguments.")
            return
        fn_name = raw_fn.lower()
        if fn_name in _STATEFUL_FUNCTIONS:
            if not self._allow_stateful:
                raise FormulaError(f'"{fn_name}()" is only supported in stateful derived channels.')
            self.is_stateful = True
            min_args, max_args = _STATEFUL_FUNCTIONS[fn_name]
        elif fn_name in ALLOWED_FUNCTIONS:
            min_args, max_args, _fn = ALLOWED_FUNCTIONS[fn_name]
        else:
            raise FormulaError(f'Unknown function "{raw_fn}()".')
        if not min_args <= arg_count <= max_args:
            expected = str(min_args) if min_args == max_args else f"{min_args}..{max_args}"
            raise FormulaError(f"{fn_name}() expects {expected} arguments.")


def check_ast_and_bind(
    tree: ast.Expression,
    placeholders: Mapping[str, tuple[str, bool]],
    resolver: Callable[[str, bool], str | None],
    *,
    allow_stateful: bool = False,
) -> tuple[dict[str, str], tuple[str, ...], bool]:
    """Validate AST against the strict whitelist and bind all channel names."""
    binder = _AstBinder(placeholders, resolver, allow_stateful=allow_stateful)
    binder.walk(tree, 0)
    if binder.unknown:
        formatted = ", ".join(f'"{item}"' for item in binder.unknown)
        raise FormulaError(f"Unknown channel {formatted}.")
    return binder.bindings, tuple(binder.deps), binder.is_stateful


def detect_cycle(
    target_key: str,
    direct_deps: Iterable[str],
    dependency_graph: Mapping[str, Iterable[str]],
) -> tuple[str, ...] | None:
    """Return the cycle path starting at target_key, or None if acyclic."""
    graph: dict[str, tuple[str, ...]] = {key: tuple(deps) for key, deps in dependency_graph.items()}
    graph[target_key] = tuple(direct_deps)

    visiting: set[str] = set()
    visited: set[str] = set()
    path: list[str] = []

    def dfs(node: str) -> tuple[str, ...] | None:
        if node in visiting:
            idx = path.index(node)
            return (*path[idx:], node)
        if node in visited or node not in graph:
            return None
        visiting.add(node)
        path.append(node)
        for nxt in graph[node]:
            cyc = dfs(nxt)
            if cyc is not None:
                return cyc
        path.pop()
        visiting.remove(node)
        visited.add(node)
        return None

    return dfs(target_key)


__all__ = [
    "ALLOWED_FUNCTIONS",
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_FORMULA_LENGTH",
    "MAX_POWER_EXPONENT",
    "CompiledFormula",
    "FormulaError",
    "FormulaValidation",
    "check_ast_and_bind",
    "detect_cycle",
    "preprocess_formula",
    "safe_pow",
]
