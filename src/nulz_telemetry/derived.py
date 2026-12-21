"""DAG-ordered evaluator for declarative ``TelemetryDef.derived`` channels."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from nulz_telemetry.channels import ChannelDef, ChannelLookup
from nulz_telemetry.formula_ast import CompiledFormula, FormulaError, detect_cycle
from nulz_telemetry.formula_eval import StatefulEvalContext, compile_formula, evaluate_compiled


class DerivedEngine:
    """DAG-ordered evaluator for declarative ``TelemetryDef.derived`` channels.

    Accepts a ``ChannelLookup``, a sequence of ``ChannelDef`` entries, or any
    catalog implementing ``resolve_key(token, prefer_exact=...)`` and
    ``with_virtuals(...)`` / ``with_extra(...)``.
    """

    def __init__(
        self,
        base_catalog: ChannelLookup | Sequence[ChannelDef] | Any,
        definitions: Sequence[tuple[Any, str]] = (),
    ) -> None:
        self._state = StatefulEvalContext()
        self._compiled: dict[str, CompiledFormula] = {}
        self._errors: dict[str, str] = {}
        self._topo_order: tuple[str, ...] = ()
        self._dependents: dict[str, set[str]] = {}

        derived_items: list[Any] = []
        formulas: dict[str, str] = {}
        for item, formula in definitions:
            key = item.key
            if key in formulas:
                continue
            formulas[key] = formula
            derived_items.append(item)

        if hasattr(base_catalog, "with_extra"):
            full_catalog = base_catalog.with_extra(derived_items)
        elif hasattr(base_catalog, "with_virtuals"):
            full_catalog = base_catalog.with_virtuals(derived_items)
        else:
            full_catalog = ChannelLookup((*base_catalog, *derived_items))

        raw_compiled: dict[str, CompiledFormula] = {}
        dep_graph: dict[str, tuple[str, ...]] = {}
        for key, formula in formulas.items():
            try:
                comp = compile_formula(formula, full_catalog, allow_stateful=True)
            except FormulaError as exc:
                self._errors[key] = exc.message
                dep_graph[key] = ()
            else:
                raw_compiled[key] = comp
                dep_graph[key] = comp.dependencies

        for key, comp in raw_compiled.items():
            cyc = detect_cycle(key, comp.dependencies, dep_graph)
            if cyc is not None:
                self._errors[key] = "Circular reference: " + " -> ".join(cyc) + "."
            else:
                self._compiled[key] = comp

        order: list[str] = []
        visited: set[str] = set()

        def _visit(k: str) -> None:
            if k in visited or k not in self._compiled:
                return
            visited.add(k)
            for dep in self._compiled[k].dependencies:
                if dep in self._compiled:
                    _visit(dep)
            order.append(k)

        for key in formulas:
            _visit(key)
        self._topo_order = tuple(order)

        for key in self._topo_order:
            seen: set[str] = set()
            stack = list(self._compiled[key].dependencies)
            while stack:
                dep = stack.pop()
                if dep in seen:
                    continue
                seen.add(dep)
                self._dependents.setdefault(dep, set()).add(key)
                if dep in self._compiled:
                    stack.extend(self._compiled[dep].dependencies)

    @property
    def errors(self) -> Mapping[str, str]:
        return dict(self._errors)

    @property
    def keys(self) -> tuple[str, ...]:
        return self._topo_order

    def reset(self) -> None:
        self._state.reset()

    def evaluate_all(
        self,
        values: Mapping[str, Any],
        *,
        timestamp: float | None = None,
        changed_keys: Iterable[str] | None = None,
    ) -> dict[str, float | None]:
        """Evaluate derived channels affected by ``changed_keys`` (or all if ``None``)."""
        if not self._topo_order:
            return {}
        if changed_keys is not None:
            active: set[str] = set()
            for ck in changed_keys:
                deps = self._dependents.get(ck)
                if deps:
                    active.update(deps)
            if not active:
                return {}
        else:
            active = set(self._topo_order)

        evaluated: dict[str, float | None] = {}

        def _reader(k: str) -> Any:
            if k in evaluated:
                return evaluated[k]
            return values.get(k)

        for key in self._topo_order:
            if key not in active:
                continue
            comp = self._compiled[key]
            evaluated[key] = evaluate_compiled(
                comp,
                _reader,
                timestamp=timestamp,
                state=self._state,
            )
        return evaluated


__all__ = ["DerivedEngine"]
