"""Layer 1 data model: TelemetryDef v1 dataclasses and wire-identity CRC-16."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nulz_telemetry.bits import BitNumbering, ByteOrder, extract_bits
from nulz_telemetry.channels import ChannelDef, ChannelLookup

if TYPE_CHECKING:
    from collections.abc import Mapping

    from nulz_telemetry.catalog import DynamicBinding
    from nulz_telemetry.codecs import DecodedValue, ValueCodec

TELEMETRY_DEF_SCHEMA = "nulz.telemetry.v1"

_MAX_BYTE_WIDTH = 8
_MAX_BIT_LENGTH = 64


class _SkipSignalSentinel:
    pass


_SKIP_SIGNAL = _SkipSignalSentinel()


class TelemetryDefError(ValueError):
    """Raised when a TelemetryDef v1 document is malformed or violates invariants."""


def crc16_ccitt_false(data: bytes | bytearray | memoryview) -> int:
    """Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)."""
    value = 0xFFFF
    for byte in bytes(data):
        value ^= byte << 8
        for _ in range(8):
            value = ((value << 1) ^ 0x1021) & 0xFFFF if value & 0x8000 else (value << 1) & 0xFFFF
    return value


def _validate_byte_placement(offset: int | None, width: int | None) -> None:
    if offset is None or width is None:
        raise TelemetryDefError("SignalPlacement requires both offset and width")
    if offset < 0 or width <= 0 or width > _MAX_BYTE_WIDTH:
        raise TelemetryDefError(f"invalid byte placement offset={offset} width={width}")


def _validate_bit_placement(
    bit_offset: int | None,
    bit_length: int | None,
    byte_order: ByteOrder,
    bit_numbering: BitNumbering,
) -> None:
    if bit_offset is None or bit_length is None:
        raise TelemetryDefError("SignalPlacement requires both bit_offset and bit_length")
    if bit_offset < 0 or bit_length <= 0 or bit_length > _MAX_BIT_LENGTH:
        raise TelemetryDefError(
            f"invalid bit placement bit_offset={bit_offset} bit_length={bit_length}"
        )
    if bit_numbering == "msb0" and byte_order != "big":
        raise TelemetryDefError("SignalPlacement bit_numbering='msb0' requires byte_order='big'")
    if bit_numbering == "lsb0" and byte_order != "little":
        raise TelemetryDefError("SignalPlacement bit_numbering='lsb0' requires byte_order='little'")
    if bit_numbering == "dbc_motorola" and byte_order != "big":
        raise TelemetryDefError(
            "SignalPlacement bit_numbering='dbc_motorola' requires byte_order='big'"
        )


@dataclass(frozen=True)
class SignalPlacement:
    """Wire bit/byte placement of one signal inside a CAN frame payload."""

    offset: int | None = None
    width: int | None = None
    bit_offset: int | None = None
    bit_length: int | None = None
    byte_order: ByteOrder = "big"
    bit_numbering: BitNumbering = "msb0"
    signed: bool = False

    def __post_init__(self) -> None:
        if self.byte_order not in ("big", "little"):
            raise TelemetryDefError(f"invalid byte_order: {self.byte_order!r}")
        has_any_byte = self.offset is not None or self.width is not None
        has_any_bit = self.bit_offset is not None or self.bit_length is not None
        if has_any_byte and has_any_bit:
            raise TelemetryDefError(
                "SignalPlacement must specify either (offset, width) or "
                "(bit_offset, bit_length), not both"
            )
        if has_any_byte:
            _validate_byte_placement(self.offset, self.width)
        elif has_any_bit:
            _validate_bit_placement(
                self.bit_offset,
                self.bit_length,
                self.byte_order,
                self.bit_numbering,
            )
        else:
            raise TelemetryDefError(
                "SignalPlacement requires either (offset, width) or (bit_offset, bit_length)"
            )

    def extract(self, data: bytes | bytearray | memoryview) -> int | None:
        return extract_bits(
            data,
            offset=self.offset,
            width=self.width,
            bit_offset=self.bit_offset,
            bit_length=self.bit_length,
            byte_order=self.byte_order,
            bit_numbering=self.bit_numbering,
            signed=self.signed,
        )


@dataclass(frozen=True)
class SignalDef:
    """One decoded signal inside a CAN frame."""

    key: str
    placement: SignalPlacement
    codec: ValueCodec
    channel: ChannelDef
    dlc_min: int | None = None
    mux_value: int | None = None
    raw_name: str = ""

    def decode(self, payload: bytes | bytearray | memoryview) -> DecodedValue | _SkipSignalSentinel:
        if self.dlc_min is not None and len(payload) < self.dlc_min:
            return _SKIP_SIGNAL
        raw = self.placement.extract(payload)
        if raw is None:
            return _SKIP_SIGNAL
        return self.codec.decode(raw)


@dataclass(frozen=True)
class MuxSelectorDef:
    """Multiplexer selector field inside a multiplexed CAN frame."""

    placement: SignalPlacement


@dataclass(frozen=True)
class FrameDef:
    """One CAN message definition (absolute or relative to ``base_can_id``)."""

    frame_id: str
    group: str = "default"
    can_id: int | None = None
    can_id_offset: int | None = None
    is_extended_id: bool = False
    dlc_min: int = 0
    dlc_exact: int | None = None
    rate_div: int | None = None
    phase: int | None = None
    mux_selector: MuxSelectorDef | None = None
    signals: tuple[SignalDef, ...] = ()

    def __post_init__(self) -> None:
        if self.can_id is None and self.can_id_offset is None:
            raise TelemetryDefError(
                f"FrameDef({self.frame_id!r}) requires either can_id or can_id_offset"
            )
        if self.can_id is not None and self.can_id_offset is not None:
            raise TelemetryDefError(
                f"FrameDef({self.frame_id!r}) cannot specify both can_id and can_id_offset"
            )
        if self.can_id_offset is not None and self.can_id_offset < 0:
            raise TelemetryDefError(
                f"FrameDef({self.frame_id!r}) can_id_offset must be >= 0, got {self.can_id_offset}"
            )
        if self.can_id is not None:
            max_id = 0x1FFFFFFF if self.is_extended_id else 0x7FF
            if not (0 <= self.can_id <= max_id):
                raise TelemetryDefError(
                    f"FrameDef({self.frame_id!r}) can_id 0x{self.can_id:X} "
                    f"out of range 0..0x{max_id:X}"
                )

    def resolved_can_id(self, base_can_id: int) -> int:
        cid = self.can_id if self.can_id is not None else base_can_id + int(self.can_id_offset or 0)
        max_id = 0x1FFFFFFF if self.is_extended_id else 0x7FF
        if not (0 <= cid <= max_id):
            raise TelemetryDefError(
                f"FrameDef({self.frame_id!r}) resolved CAN ID 0x{cid:X} "
                f"out of range 0..0x{max_id:X}"
            )
        return cid


@dataclass(frozen=True)
class PollSignalDef:
    """One diagnostic/pollable signal using the same ChannelDef + ValueCodec."""

    key: str
    protocol: str
    binding: DynamicBinding
    codec: ValueCodec
    channel: ChannelDef


@dataclass(frozen=True)
class DerivedChannelDef:
    """One declarative derived channel evaluated over canonical telemetry keys."""

    key: str
    formula: str
    channel: ChannelDef


@dataclass(frozen=True)
class VariantRule:
    """Conditional override applied when ECU/vehicle context matches ``match``."""

    variant_id: str
    match: Mapping[str, tuple[str, ...]]
    signal_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    derived_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def matches(self, context: Mapping[str, Any] | None) -> bool:
        if context is None or not context:
            return False
        for field_name, allowed in self.match.items():
            raw = context.get(field_name)
            if raw is None:
                return False
            actual = str(raw).strip().lower()
            if actual not in {a.lower() for a in allowed}:
                return False
        return True


@dataclass(frozen=True)
class WireIdentitySpec:
    """Strict scope of wire layout fields contributing to firmware schema CRC."""

    algorithm: str = "crc16_ccitt_false"
    protocol_version: int = 1
    expected_crc16: int | None = None
    frame_group: str = "ecu_stream"
    version_key: str = "protocol_version"
    crc_key: str = "schema_crc16"


@dataclass(frozen=True)
class ControlSpec:
    """Declarative CAN stream control contract (start/stop/autostart/etc.)."""

    can_id_offset: int = 0x0F
    dlc: int = 8
    commands: Mapping[str, bytes] = field(default_factory=dict)
    opcodes: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TelemetryDef:
    """Versioned declarative telemetry definition (``nulz.telemetry.v1``)."""

    schema: str = TELEMETRY_DEF_SCHEMA
    def_id: str = "custom"
    display_name: str = ""
    transport: str = "can"
    byte_order: ByteOrder = "big"
    base_can_id: int = 0x6F0
    wire_identity: WireIdentitySpec | None = None
    control: ControlSpec | None = None
    frames: tuple[FrameDef, ...] = ()
    poll_signals: tuple[PollSignalDef, ...] = ()
    variants: tuple[VariantRule, ...] = ()
    derived: tuple[DerivedChannelDef, ...] = ()

    def all_channel_defs(self) -> tuple[ChannelDef, ...]:
        out: list[ChannelDef] = []
        seen: set[str] = set()
        for frame in self.frames:
            for sig in frame.signals:
                if sig.key not in seen:
                    seen.add(sig.key)
                    out.append(sig.channel)
        for poll in self.poll_signals:
            if poll.key not in seen:
                seen.add(poll.key)
                out.append(poll.channel)
        for drv in self.derived:
            if drv.key not in seen:
                seen.add(drv.key)
                out.append(drv.channel)
        return tuple(out)

    def raw_names_by_key(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for frame in self.frames:
            for sig in frame.signals:
                if sig.raw_name and sig.key not in out:
                    out[sig.key] = sig.raw_name
        return out

    def channel_lookup(self) -> ChannelLookup:
        return ChannelLookup(self.all_channel_defs())


def compute_wire_crc16(tdef: TelemetryDef) -> int:
    """Compute canonical wire-layout CRC-16 scoped strictly to ``wire_identity``."""
    wi = tdef.wire_identity
    if wi is None:
        raise TelemetryDefError(f"TelemetryDef({tdef.def_id!r}) has no wire_identity block")
    if wi.algorithm != "crc16_ccitt_false":
        raise TelemetryDefError(f"unsupported wire_identity algorithm: {wi.algorithm!r}")

    wire_frames: list[dict[str, Any]] = []
    wire_fields: list[dict[str, Any]] = []
    for f in tdef.frames:
        if f.group != wi.frame_group:
            continue
        if f.can_id_offset is None:
            raise TelemetryDefError(
                f"wire_identity frame {f.frame_id!r} must specify integer can_id_offset"
            )
        fidx = int(f.can_id_offset)
        wire_frames.append(
            {
                "frame": fidx,
                "rate_div": int(f.rate_div if f.rate_div is not None else 1),
                "phase": int(f.phase if f.phase is not None else 0),
            }
        )
        for sig in f.signals:
            p = sig.placement
            if p.offset is None or p.width is None:
                raise TelemetryDefError(
                    f"wire_identity signal {sig.key!r} must use byte offset and width"
                )
            wire_fields.append(
                {
                    "frame": fidx,
                    "offset": int(p.offset),
                    "width": int(p.width),
                    "signed": bool(p.signed),
                }
            )

    if not wire_frames:
        raise TelemetryDefError(
            f"wire_identity frame_group {wi.frame_group!r} matched no frames in {tdef.def_id!r}"
        )

    canonical = {
        "protocol_version": int(wi.protocol_version),
        "frames": sorted(wire_frames, key=lambda r: r["frame"]),
        "fields": sorted(wire_fields, key=lambda r: (r["frame"], r["offset"])),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return crc16_ccitt_false(encoded)


__all__ = [
    "TELEMETRY_DEF_SCHEMA",
    "ControlSpec",
    "DerivedChannelDef",
    "FrameDef",
    "MuxSelectorDef",
    "PollSignalDef",
    "SignalDef",
    "SignalPlacement",
    "TelemetryDef",
    "TelemetryDefError",
    "VariantRule",
    "WireIdentitySpec",
    "compute_wire_crc16",
    "crc16_ccitt_false",
]
