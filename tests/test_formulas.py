"""Tests for AST formula compilation, vector evaluation, stateful primitives, and DerivedEngine."""

from __future__ import annotations

import math
import unittest
from array import array
from typing import TYPE_CHECKING

from nulz_telemetry.channels import ChannelDef, ChannelLookup
from nulz_telemetry.derived import DerivedEngine
from nulz_telemetry.formula_ast import FormulaError, detect_cycle
from nulz_telemetry.formula_eval import compile_formula, eval_compiled_vector, evaluate_compiled
from nulz_telemetry.formula_state import StatefulEvalContext

if TYPE_CHECKING:
    from collections.abc import Sequence


class FormulasAndDerivedTest(unittest.TestCase):
    def test_compile_evaluate_and_cycle_detection(self) -> None:
        lookup = ChannelLookup((ChannelDef(key="rpm", label="RPM"),))
        with self.assertRaises(FormulaError):
            compile_formula("deriv(rpm, 0.2)", lookup)
        comp = compile_formula("if(rpm > 0, rpm / 1000.0, null)", lookup)
        val = evaluate_compiled(comp, {"rpm": 3500}.get)
        assert val is not None
        self.assertAlmostEqual(val, 3.5)
        self.assertIsNone(evaluate_compiled(comp, {"rpm": 0}.get))
        self.assertEqual(detect_cycle("a", ("b",), {"b": ("a",)}), ("a", "b", "a"))

    def test_eval_compiled_vector_arithmetic_and_non_vector_fallback(self) -> None:
        lookup = ChannelLookup((ChannelDef(key="a", label="A"), ChannelDef(key="b", label="B")))
        comp = compile_formula("(a + b) / 2.0", lookup)
        out = eval_compiled_vector(
            comp,
            {"a": array("f", [10.0, math.inf, 20.0]), "b": array("f", [2.0, 1.0, 4.0])},
            3,
        )
        assert out is not None
        self.assertAlmostEqual(out[0], 6.0, places=5)
        self.assertTrue(math.isnan(out[1]))
        self.assertAlmostEqual(out[2], 12.0, places=5)

        out_sparse = eval_compiled_vector(
            comp,
            {"a": [10.0, None, 20.0], "b": [2.0, 4.0, None]},
            3,
        )
        assert out_sparse is not None
        self.assertAlmostEqual(out_sparse[0], 6.0, places=5)
        self.assertTrue(math.isnan(out_sparse[1]))
        self.assertTrue(math.isnan(out_sparse[2]))

        # Stateful formulas return None from vector fast path
        stateful = compile_formula("ema(a, 0.2)", lookup, allow_stateful=True)
        self.assertIsNone(eval_compiled_vector(stateful, {"a": array("f", [1.0, 2.0])}, 2))

    def test_derived_engine_accepts_sequence_and_stateful_reset(self) -> None:
        base = (
            ChannelDef(key="a", label="A"),
            ChannelDef(key="b", label="B"),
        )
        eng = DerivedEngine(base, [(ChannelDef(key="c", label="C"), "a + b")])
        self.assertEqual(eng.errors, {})
        self.assertEqual(eng.evaluate_all({"a": 2.0, "b": 3.0}), {"c": 5.0})

        ctx = StatefulEvalContext()
        self.assertIsNone(ctx.step_deriv(1, 0.0, 0.2, 0.0))
        deriv_val = ctx.step_deriv(1, 10.0, 0.2, 0.1)
        assert deriv_val is not None
        self.assertAlmostEqual(deriv_val, 100.0, places=4)
        # Rewind clears history cleanly
        self.assertIsNone(ctx.step_deriv(1, 5.0, 0.2, 0.05))

    def test_derived_engine_accepts_typed_custom_catalog_protocols(self) -> None:
        base = (
            ChannelDef(key="a", label="A"),
            ChannelDef(key="b", label="B"),
        )

        class _SequenceVirtualCatalog:
            def __init__(self, lookup: ChannelLookup) -> None:
                self._lookup = lookup

            def with_virtuals(self, virtuals: Sequence[ChannelDef]) -> ChannelLookup:
                return self._lookup.with_extra(virtuals)

        class _ListExtraCatalog:
            def __init__(self, lookup: ChannelLookup) -> None:
                self._lookup = lookup

            def with_extra(self, extra: list[ChannelDef]) -> ChannelLookup:
                return self._lookup.with_extra(extra)

        eng_virt = DerivedEngine(
            _SequenceVirtualCatalog(ChannelLookup(base)),
            [(ChannelDef(key="c", label="C"), "a + b")],
        )
        self.assertEqual(eng_virt.errors, {})
        self.assertEqual(eng_virt.evaluate_all({"a": 1.5, "b": 2.5}), {"c": 4.0})

        eng_extra = DerivedEngine(
            _ListExtraCatalog(ChannelLookup(base)),
            [(ChannelDef(key="d", label="D"), "a * b")],
        )
        self.assertEqual(eng_extra.errors, {})
        self.assertEqual(eng_extra.evaluate_all({"a": 3.0, "b": 4.0}), {"d": 12.0})


if __name__ == "__main__":
    unittest.main()
