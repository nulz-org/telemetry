"""DAG-ordered evaluator for declarative ``TelemetryDef.derived`` channels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from nulz_telemetry.channels import ChannelDef, ChannelLookup
from nulz_telemetry.formula_ast import CompiledFormula, FormulaError, detect_cycle
from nulz_telemetry.formula_eval import StatefulEvalContext, compile_formula, evaluate_compiled

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


class _KeyedChannel(Protocol):
    @property
    def key(self) -> str: ...


class _ResolvedCatalog(Protocol):
    def resolve_key(self, token: str, *, prefer_exact: bool = False) -> str | None: ...


@runtime_checkable
class _CatalogWithExtra(Protocol):
    def with_extra(self, extra: Iterable[Any], /) -> _ResolvedCatalog: ...


@runtime_checkable
class _CatalogWithVirtuals(Protocol):
    def with_virtuals(self, _virtuals: Iterable[Any], /) -> _ResolvedCatalog: ...


def _build_full_catalog(
    base_catalog: ChannelLookup | Sequence[ChannelDef] | _CatalogWithExtra | _CatalogWithVirtuals,
    derived_items: list[Any],
) -> _ResolvedCatalog:
    if isinstance(base_catalog, _CatalogWithExtra):
        return base_catalog.with_extra(derived_items)
    if isinstance(base_catalog, _CatalogWithVirtuals):
        return base_catalog.with_virtuals(derived_items)
    return ChannelLookup((*base_catalog, *derived_items))


def _build_topo_order(
    keys: Iterable[str],
    compiled: Mapping[str, CompiledFormula],
) -> tuple[str, ...]:
    order: list[str] = []
    visited: set[str] = set()

    def _visit(k: str) -> None:
        if k in visited or k not in compiled:
            return
        visited.add(k)
        for dep in compiled[k].dependencies:
            if dep in compiled:
                _visit(dep)
        order.append(k)

    for key in keys:
        _visit(key)
    return tuple(order)


def _build_dependents(
    topo_order: tuple[str, ...],
    compiled: Mapping[str, CompiledFormula],
) -> dict[str, set[str]]:
    dependents: dict[str, set[str]] = {}
    for key in topo_order:
        seen: set[str] = set()
        stack = list(compiled[key].dependencies)
        while stack:
            dep = stack.pop()
            if dep in seen:
                continue
            seen.add(dep)
            dependents.setdefault(dep, set()).add(key)
            if dep in compiled:
                stack.extend(compiled[dep].dependencies)
    return dependents


class DerivedEngine:
    """DAG-ordered evaluator for declarative ``TelemetryDef.derived`` channels.

    Accepts a ``ChannelLookup``, a sequence of ``ChannelDef`` entries, or any
    catalog implementing ``resolve_key(token, prefer_exact=...)`` and
    ``with_virtuals(...)`` / ``with_extra(...)``.
    """

    def __init__(
        self,
        base_catalog: (
            ChannelLookup | Sequence[ChannelDef] | _CatalogWithExtra | _CatalogWithVirtuals
        ),
        definitions: Sequence[tuple[_KeyedChannel, str]] = (),
    ) -> None:
        self._state = StatefulEvalContext()
        self._compiled: dict[str, CompiledFormula] = {}
        self._errors: dict[str, str] = {}

        derived_items: list[_KeyedChannel] = []
        formulas: dict[str, str] = {}
        for item, formula in definitions:
            if item.key in formulas:
                continue
            formulas[item.key] = formula
            derived_items.append(item)

        full_catalog = _build_full_catalog(base_catalog, derived_items)
        self._compile_definitions(formulas, full_catalog)
        self._topo_order = _build_topo_order(formulas, self._compiled)
        self._dependents = _build_dependents(self._topo_order, self._compiled)

    def _compile_definitions(
        self,
        formulas: Mapping[str, str],
        full_catalog: _ResolvedCatalog,
    ) -> None:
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
                if deps is not None:
                    active.update(deps)
            if not active:
                return {}
        else:
            active = set(self._topo_order)

        evaluated: dict[str, float | None] = {}

        def _reader(k: str) -> object:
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
