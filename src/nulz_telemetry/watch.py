"""Layer 2: Dynamic Watch planner, payload decoder, provider protocol, and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from nulz_telemetry.catalog import DynamicSignalCatalog, DynamicSignalDef


@dataclass(frozen=True)
class DynamicWatchCapabilities:
    """Transport budget and constraints advertised by a ``DynamicWatchProvider``."""

    supported_binding_kinds: frozenset[str] = field(default_factory=lambda: frozenset({"ram"}))
    max_groups: int = 1
    max_bytes_per_group: int = 7
    max_slots_per_group: int | None = None
    max_signals: int | None = None
    allowed_widths: tuple[int, ...] = (1, 2, 4)
    allowed_dividers: tuple[int, ...] = (1,)
    base_rate_hz: float | None = None
    supports_live_reconfigure: bool = True
    requires_active_tx: bool = True
    address_alignment_required: bool = True
    address_range: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.max_groups < 1:
            raise ValueError(f"max_groups must be >= 1, got {self.max_groups}")
        if self.max_bytes_per_group < 1:
            raise ValueError(f"max_bytes_per_group must be >= 1, got {self.max_bytes_per_group}")
        if self.max_slots_per_group is not None and self.max_slots_per_group < 1:
            raise ValueError(f"max_slots_per_group must be >= 1, got {self.max_slots_per_group}")
        if self.max_signals is not None and self.max_signals < 1:
            raise ValueError(f"max_signals must be >= 1, got {self.max_signals}")
        if self.address_range is not None and self.address_range[0] > self.address_range[1]:
            raise ValueError("address_range min must be <= max")


@dataclass(frozen=True)
class DynamicWatchPlan:
    """Validated group packing plan ready to apply to an ECU or preview in UI."""

    groups: tuple[tuple[DynamicSignalDef, ...], ...]
    divider: int = 1
    generation: int = 1
    bytes_used: int = 0
    bytes_capacity: int = 0
    estimated_rate_hz: float | None = None

    @property
    def signal_keys(self) -> tuple[str, ...]:
        return tuple(sig.key for grp in self.groups for sig in grp)


@dataclass(frozen=True)
class DynamicWatchStatus:
    """Live runtime status of a ``DynamicWatchProvider`` session."""

    active: bool = False
    confirmed: bool = False
    generation: int = 0
    group_count: int = 0
    signal_keys: tuple[str, ...] = ()
    effective_hz: float | None = None
    unknown_frames: int = 0
    last_error: str = ""


def _validate_signal_for_provider(
    sig: DynamicSignalDef,
    capabilities: DynamicWatchCapabilities,
) -> None:
    binding = sig.binding
    if binding.kind not in capabilities.supported_binding_kinds:
        raise ValueError(
            f"{sig.key}: binding kind {binding.kind!r} unsupported by provider "
            f"(allowed: {sorted(capabilities.supported_binding_kinds)})"
        )
    if capabilities.allowed_widths and binding.width not in capabilities.allowed_widths:
        raise ValueError(
            f"{sig.key}: width {binding.width} not in allowed widths {capabilities.allowed_widths}"
        )
    if binding.kind != "ram":
        return
    if capabilities.address_alignment_required and binding.address % binding.width != 0:
        raise ValueError(
            f"{sig.key}: address 0x{binding.address:08X} is not aligned to {binding.width}"
        )
    if capabilities.address_range is not None:
        lo, hi = capabilities.address_range
        end_addr = binding.address + binding.width - 1
        if not (lo <= binding.address and end_addr <= hi):
            raise ValueError(
                f"{sig.key}: address range 0x{binding.address:08X}..0x{end_addr:08X} "
                f"outside 0x{lo:08X}..0x{hi:08X}"
            )


def _validate_pack_inputs(
    items: tuple[DynamicSignalDef, ...],
    capabilities: DynamicWatchCapabilities,
    divider: int,
) -> None:
    if not items:
        raise ValueError("at least one dynamic signal is required")
    if divider <= 0:
        raise ValueError(f"divider must be >= 1, got {divider}")
    if capabilities.allowed_dividers and divider not in capabilities.allowed_dividers:
        raise ValueError(
            f"divider {divider} is not in allowed dividers {capabilities.allowed_dividers}"
        )
    if capabilities.max_signals is not None and len(items) > capabilities.max_signals:
        raise ValueError(
            f"selected {len(items)} signals exceeds max_signals={capabilities.max_signals}"
        )
    seen: set[str] = set()
    for sig in items:
        if sig.key in seen:
            raise ValueError(f"duplicate dynamic signal {sig.key!r}")
        seen.add(sig.key)
        _validate_signal_for_provider(sig, capabilities)


def _place_signal_in_groups(
    sig: DynamicSignalDef,
    groups: list[list[DynamicSignalDef]],
    used: list[int],
    capabilities: DynamicWatchCapabilities,
) -> None:
    for idx, grp in enumerate(groups):
        slot_ok = (
            capabilities.max_slots_per_group is None or len(grp) < capabilities.max_slots_per_group
        )
        if used[idx] + sig.binding.width <= capabilities.max_bytes_per_group and slot_ok:
            grp.append(sig)
            used[idx] += sig.binding.width
            return
    if len(groups) >= capabilities.max_groups:
        raise ValueError(
            f"selected signals exceed {capabilities.max_groups} groups x "
            f"{capabilities.max_bytes_per_group} bytes"
        )
    groups.append([sig])
    used.append(sig.binding.width)


def pack_dynamic_groups(
    signals: Sequence[DynamicSignalDef],
    capabilities: DynamicWatchCapabilities,
    *,
    divider: int = 1,
    generation: int = 1,
) -> DynamicWatchPlan:
    """Deterministically pack ``signals`` into watch groups under ``capabilities``."""
    items = tuple(signals)
    _validate_pack_inputs(items, capabilities, divider)

    ordered = sorted(items, key=lambda item: (-item.binding.width, item.key))
    groups: list[list[DynamicSignalDef]] = []
    used: list[int] = []
    for sig in ordered:
        _place_signal_in_groups(sig, groups, used, capabilities)

    bytes_used = sum(used)
    bytes_capacity = capabilities.max_groups * capabilities.max_bytes_per_group
    est_hz: float | None = None
    if capabilities.base_rate_hz is not None and groups:
        est_hz = float(capabilities.base_rate_hz) / float(divider * len(groups))

    return DynamicWatchPlan(
        groups=tuple(tuple(g) for g in groups),
        divider=int(divider),
        generation=int(generation),
        bytes_used=bytes_used,
        bytes_capacity=bytes_capacity,
        estimated_rate_hz=est_hz,
    )


def decode_watch_group_payload(
    group_signals: Sequence[DynamicSignalDef],
    payload: bytes | bytearray | memoryview,
    *,
    start_offset: int = 0,
    key_prefix: str = "watch:",
) -> dict[str, Any]:
    """Decode one packed watch payload sequentially using each signal's ``ValueCodec``."""
    out: dict[str, Any] = {}
    offset = int(start_offset)
    nbytes = len(payload)
    for sig in group_signals:
        width = sig.binding.width
        if offset + width > nbytes:
            break
        val = sig.decode_bytes(payload, offset=offset)
        out[f"{key_prefix}{sig.key}" if key_prefix else sig.key] = val
        offset += width
    return out


@runtime_checkable
class DynamicWatchProvider(Protocol):
    """SDK plugin protocol for dynamic telemetry subscriptions (Watch, DDDI, LID, DAQ)."""

    provider_id: str
    display_name: str

    def capabilities(self) -> DynamicWatchCapabilities: ...

    def catalog_for(
        self, ecu_identity: Mapping[str, Any] | None = None
    ) -> DynamicSignalCatalog | None: ...

    def plan(
        self, signals: Sequence[DynamicSignalDef], *, divider: int = 1
    ) -> DynamicWatchPlan: ...

    def apply(
        self,
        connection: Any,  # noqa: ANN401
        plan: DynamicWatchPlan,
    ) -> DynamicWatchStatus: ...

    def clear(self, connection: Any) -> DynamicWatchStatus: ...  # noqa: ANN401

    def status(self) -> DynamicWatchStatus: ...


class DynamicWatchRegistry:
    """Ordered registry of ``DynamicWatchProvider`` plugins."""

    def __init__(self, providers: Sequence[DynamicWatchProvider] = ()) -> None:
        self._providers: dict[str, DynamicWatchProvider] = {}
        self._order: list[str] = []
        for provider in providers:
            self.register(provider)

    def register(self, provider: DynamicWatchProvider, *, replace: bool = True) -> None:
        pid = provider.provider_id.strip().lower()
        if not pid:
            raise ValueError("DynamicWatchProvider.provider_id cannot be empty")
        if pid in self._providers and not replace:
            raise ValueError(f"dynamic watch provider {pid!r} already registered")
        if pid not in self._providers:
            self._order.append(pid)
        self._providers[pid] = provider

    def unregister(self, provider_id: str) -> None:
        pid = provider_id.strip().lower()
        self._providers.pop(pid, None)
        if pid in self._order:
            self._order.remove(pid)

    def get(self, provider_id: str) -> DynamicWatchProvider | None:
        return self._providers.get(provider_id.strip().lower())

    def providers(self) -> tuple[DynamicWatchProvider, ...]:
        return tuple(self._providers[pid] for pid in self._order if pid in self._providers)

    def __len__(self) -> int:
        return len(self._providers)


__all__ = [
    "DynamicWatchCapabilities",
    "DynamicWatchPlan",
    "DynamicWatchProvider",
    "DynamicWatchRegistry",
    "DynamicWatchStatus",
    "decode_watch_group_payload",
    "pack_dynamic_groups",
]
