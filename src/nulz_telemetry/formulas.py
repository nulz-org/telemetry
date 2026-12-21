"""Formula engine facade re-exporting AST compilation, evaluation, and DerivedEngine."""

from __future__ import annotations

from nulz_telemetry.derived import DerivedEngine
from nulz_telemetry.formula_ast import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_FORMULA_LENGTH,
    MAX_POWER_EXPONENT,
    CompiledFormula,
    FormulaError,
    FormulaValidation,
    detect_cycle,
)
from nulz_telemetry.formula_eval import (
    MAX_STATEFUL_HISTORY,
    StatefulEvalContext,
    compile_formula,
    eval_compiled_vector,
    evaluate_compiled,
)

__all__ = [
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_FORMULA_LENGTH",
    "MAX_POWER_EXPONENT",
    "MAX_STATEFUL_HISTORY",
    "CompiledFormula",
    "DerivedEngine",
    "FormulaError",
    "FormulaValidation",
    "StatefulEvalContext",
    "compile_formula",
    "detect_cycle",
    "eval_compiled_vector",
    "evaluate_compiled",
]
