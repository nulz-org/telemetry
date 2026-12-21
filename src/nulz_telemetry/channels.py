"""Canonical telemetry channel descriptors, standard semantics, and lookup."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

ChannelKind = Literal["numeric", "enum", "bitmask", "packed", "text"]

_DEFAULT_SEMANTIC_PRIORITY = 100

RESERVED_FORMULA_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "abs",
        "min",
        "max",
        "avg",
        "clamp",
        "sqrt",
        "pow",
        "round",
        "if",
        "and",
        "or",
        "not",
        "null",
        "deriv",
        "ema",
    }
)

STANDARD_SEMANTICS: frozenset[str] = frozenset(
    {
        # Core engine & vehicle kinematics
        "engine_speed",
        "vehicle_speed",
        "throttle_pos",
        "accel_pedal_pos",
        "engine_load",
        "coolant_temp",
        "intake_air_temp",
        "oil_temp",
        "battery_voltage",
        "manifold_pressure",
        "baro_pressure",
        "maf_total",
        "ignition_timing",
        # Fueling & knock
        "afr_b1",
        "afr_b2",
        "lambda_b1",
        "lambda_b2",
        "target_afr",
        "stft_b1",
        "stft_b2",
        "ltft_b1",
        "ltft_b2",
        "total_fuel_trim_b1",
        "total_fuel_trim_b2",
        "knock_retard",
        "knock_count",
        # Drivetrain & vehicle dynamics
        "gear_current",
        "gear_target",
        "selector_position",
        "brake_switch",
        "steering_angle",
        "lateral_g",
        "longitudinal_g",
        "yaw_rate",
        "wheel_speed_fl",
        "wheel_speed_fr",
        "wheel_speed_rl",
        "wheel_speed_rr",
        # Runtime calibration & feature context
        "active_map_slot",
        "fuel_blend_pct",
        "launch_control_phase",
        "rotational_idle_phase",
    }
)


def _parse_channel_kind(raw: object, key: str) -> ChannelKind:
    text = str(raw).strip().lower()
    if text == "numeric":
        return "numeric"
    if text == "enum":
        return "enum"
    if text == "bitmask":
        return "bitmask"
    if text == "packed":
        return "packed"
    if text == "text":
        return "text"
    raise ValueError(f"ChannelDef({key!r}): invalid kind {text!r}")


def sanitize_alias(name: str) -> str:
    """Convert any channel key or name into a deterministic identifier alias."""
    base = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    if not base or base[0].isdigit():
        base = f"ch_{base}" if base else "ch"
    if base in RESERVED_FORMULA_IDENTIFIERS:
        base = f"{base}_ch"
    return base[:28]


def parse_numeric(value: object) -> float | None:
    """Convert a value to a finite float, rejecting booleans and blank text."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            result = float(text)
        except ValueError:
            return None
        return result if math.isfinite(result) else None
    return None


@dataclass(frozen=True)
class ChannelDef:
    """Canonical declarative channel descriptor shared across all telemetry sources."""

    key: str
    label: str
    group: str = "Telemetry"
    unit: str = ""
    digits: int = 1
    kind: ChannelKind = "numeric"
    alias: str = ""
    semantics: tuple[str, ...] = ()
    semantic_priority: int = _DEFAULT_SEMANTIC_PRIORITY
    description: str = ""
    hexadecimal: bool = False
    logparam: str | None = None
    unit_choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("ChannelDef.key must be a non-empty string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"ChannelDef({self.key!r}): label must be non-empty")
        if self.kind not in ("numeric", "enum", "bitmask", "packed", "text"):
            raise ValueError(f"ChannelDef({self.key!r}): invalid kind {self.kind!r}")

    @property
    def effective_alias(self) -> str:
        return sanitize_alias(self.alias or self.key)

    @property
    def is_numeric(self) -> bool:
        return self.kind == "numeric"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "label": self.label,
            "group": self.group,
            "unit": self.unit,
            "digits": self.digits,
            "kind": self.kind,
        }
        if self.alias:
            out["alias"] = self.alias
        if self.semantics:
            out["semantics"] = list(self.semantics)
        if self.semantic_priority != _DEFAULT_SEMANTIC_PRIORITY:
            out["semantic_priority"] = self.semantic_priority
        if self.description:
            out["description"] = self.description
        if self.hexadecimal:
            out["hexadecimal"] = True
        if self.logparam is not None and self.logparam:
            out["logparam"] = self.logparam
        if self.unit_choices:
            out["unit_choices"] = list(self.unit_choices)
        return out


class ChannelLookup:
    """Lightweight key/alias/label/logparam/semantic resolver over ``ChannelDef`` entries."""

    def __init__(self, channels: Iterable[ChannelDef] = ()) -> None:
        ordered: list[ChannelDef] = []
        by_key: dict[str, ChannelDef] = {}
        by_key_lower: dict[str, str] = {}
        by_alias: dict[str, str] = {}
        by_label: dict[str, str] = {}
        by_logparam: dict[str, str] = {}
        by_semantic: dict[str, list[tuple[int, int, str]]] = {}

        for idx, ch in enumerate(channels):
            if ch.key in by_key:
                continue
            ordered.append(ch)
            by_key[ch.key] = ch
            by_key_lower.setdefault(ch.key.lower(), ch.key)
            by_alias.setdefault(ch.effective_alias.lower(), ch.key)
            label_low = ch.label.strip().lower()
            if label_low:
                by_label.setdefault(label_low, ch.key)
            if ch.logparam is not None:
                lp_low = ch.logparam.strip().lower()
                if lp_low:
                    by_logparam.setdefault(lp_low, ch.key)
            for tag in ch.semantics:
                tag_low = tag.strip().lower()
                if tag_low:
                    by_semantic.setdefault(tag_low, []).append((ch.semantic_priority, idx, ch.key))

        self._ordered = tuple(ordered)
        self._by_key = by_key
        self._by_key_lower = by_key_lower
        self._by_alias = by_alias
        self._by_label = by_label
        self._by_logparam = by_logparam
        self._by_semantic: dict[str, tuple[str, ...]] = {
            tag: tuple(k for _prio, _idx, k in sorted(entries))
            for tag, entries in by_semantic.items()
        }

    def __len__(self) -> int:
        return len(self._ordered)

    def __iter__(self) -> Iterator[ChannelDef]:
        return iter(self._ordered)

    def __contains__(self, key: object) -> bool:
        return key in self._by_key

    def get(self, key: str) -> ChannelDef | None:
        return self._by_key.get(key)

    def keys_for_semantic(self, tag: str) -> tuple[str, ...]:
        return self._by_semantic.get(str(tag or "").strip().lower(), ())

    def key_for_semantic(self, tag: str) -> str | None:
        hits = self.keys_for_semantic(tag)
        return hits[0] if hits else None

    def with_extra(self, extra: Iterable[ChannelDef]) -> ChannelLookup:
        return ChannelLookup((*self._ordered, *extra))

    def resolve_key(self, token: str, *, prefer_exact: bool = False) -> str | None:
        """Resolve a canonical key, logparam ID, short alias, or display label."""
        cleaned = token.strip()
        if not cleaned:
            return None
        if cleaned in self._by_key:
            return cleaned
        low = cleaned.lower()
        lookup_order = (
            (self._by_logparam, self._by_key_lower, self._by_label, self._by_alias)
            if prefer_exact
            else (self._by_logparam, self._by_alias, self._by_key_lower, self._by_label)
        )
        for mapping in lookup_order:
            hit = mapping.get(low)
            if hit is not None:
                return hit
        return None


def channel_def_from_dict(data: Mapping[str, Any], *, key: str | None = None) -> ChannelDef:
    resolved_key = str(key if key is not None else data.get("key", "")).strip()
    label = str(data.get("label") or resolved_key.replace("_", " ").capitalize()).strip()
    raw_sem = data.get("semantics") or ()
    if isinstance(raw_sem, str):
        semantics = (raw_sem.strip(),) if raw_sem.strip() else ()
    else:
        semantics = tuple(str(s).strip() for s in raw_sem if str(s).strip())
    raw_units = data.get("unit_choices") or ()
    unit_choices = tuple(str(u).strip() for u in raw_units if str(u).strip())
    kind_val = _parse_channel_kind(data.get("kind", "numeric"), resolved_key)
    return ChannelDef(
        key=resolved_key,
        label=label,
        group=str(data.get("group") or "Telemetry").strip(),
        unit=str(data.get("unit") or "").strip(),
        digits=int(data.get("digits", 1)),
        kind=kind_val,
        alias=str(data.get("alias") or "").strip(),
        semantics=semantics,
        semantic_priority=int(data.get("semantic_priority", _DEFAULT_SEMANTIC_PRIORITY)),
        description=str(data.get("description") or "").strip(),
        hexadecimal=bool(data.get("hexadecimal", False)),
        logparam=str(data["logparam"]).strip() if data.get("logparam") else None,
        unit_choices=unit_choices,
    )


__all__ = [
    "RESERVED_FORMULA_IDENTIFIERS",
    "STANDARD_SEMANTICS",
    "ChannelDef",
    "ChannelKind",
    "ChannelLookup",
    "channel_def_from_dict",
    "parse_numeric",
    "sanitize_alias",
]
