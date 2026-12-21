"""Layer 2: Declarative dynamic signal bindings and catalog loading."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nulz_telemetry.bits import (
    BitNumbering,
    ByteOrder,
    extract_bits,
    parse_bit_numbering,
    parse_byte_order,
)
from nulz_telemetry.channels import ChannelDef, channel_def_from_dict
from nulz_telemetry.codecs import DecodedValue, ValueCodec, codec_from_dict, codec_to_dict

DynamicBindingKind = Literal["ram", "did", "lid", "pid", "can_slot"]
ReadSafety = Literal["safe", "candidate", "restricted"]

_MAX_BYTE_WIDTH = 8
_MAX_BIT_LENGTH = 64


def _parse_int(value: object) -> int:
    if isinstance(value, str):
        return int(value.strip(), 0)
    if isinstance(value, (int, float)):
        return int(value)
    raise TypeError(f"expected int or numeric string, got {type(value).__name__}")


def _parse_binding_kind(value: object) -> DynamicBindingKind:
    text = str(value).strip().lower()
    if text == "ram":
        return "ram"
    if text == "did":
        return "did"
    if text == "lid":
        return "lid"
    if text == "pid":
        return "pid"
    if text == "can_slot":
        return "can_slot"
    raise ValueError(f"unsupported DynamicBinding kind: {text!r}")


def _parse_read_safety(value: object, key: str) -> ReadSafety:
    text = str(value).strip().lower()
    if text == "safe":
        return "safe"
    if text == "candidate":
        return "candidate"
    if text == "restricted":
        return "restricted"
    raise ValueError(f"DynamicSignalDef({key!r}): invalid read_safety {text!r}")


def _validate_bit_placement(
    bit_offset: int,
    bit_length: int,
    byte_order: ByteOrder,
    bit_numbering: BitNumbering,
) -> None:
    if bit_offset < 0 or bit_length <= 0 or bit_length > _MAX_BIT_LENGTH:
        raise ValueError(
            f"DynamicBinding invalid bit placement bit_offset={bit_offset} bit_length={bit_length}"
        )
    if bit_numbering == "msb0" and byte_order != "big":
        raise ValueError("DynamicBinding bit_numbering='msb0' requires byte_order='big'")
    if bit_numbering == "lsb0" and byte_order != "little":
        raise ValueError("DynamicBinding bit_numbering='lsb0' requires byte_order='little'")
    if bit_numbering == "dbc_motorola" and byte_order != "big":
        raise ValueError("DynamicBinding bit_numbering='dbc_motorola' requires byte_order='big'")
    if bit_numbering not in ("msb0", "lsb0", "dbc_motorola"):
        raise ValueError(f"unsupported DynamicBinding bit_numbering: {bit_numbering!r}")


@dataclass(frozen=True)
class DynamicBinding:
    """Transport-typed addressing descriptor for one dynamic signal."""

    kind: DynamicBindingKind
    address: int
    width: int = 1
    offset: int = 0
    signed: bool = False
    byte_order: ByteOrder = "big"
    bit_offset: int | None = None
    bit_length: int | None = None
    bit_numbering: BitNumbering = "msb0"

    def __post_init__(self) -> None:
        if self.kind not in ("ram", "did", "lid", "pid", "can_slot"):
            raise ValueError(f"unsupported DynamicBinding kind: {self.kind!r}")
        if self.address < 0:
            raise ValueError(f"DynamicBinding address must be >= 0, got {self.address}")
        if self.width <= 0 or self.width > _MAX_BYTE_WIDTH:
            raise ValueError(f"DynamicBinding width must be in 1..8, got {self.width}")
        if self.offset < 0:
            raise ValueError(f"DynamicBinding offset must be >= 0, got {self.offset}")
        if self.byte_order not in ("big", "little"):
            raise ValueError(f"unsupported DynamicBinding byte_order: {self.byte_order!r}")
        if (self.bit_offset is None) != (self.bit_length is None):
            raise ValueError(
                "DynamicBinding requires both bit_offset and bit_length when using bit extraction"
            )
        if self.bit_offset is not None and self.bit_length is not None:
            _validate_bit_placement(
                self.bit_offset,
                self.bit_length,
                self.byte_order,
                self.bit_numbering,
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "address": f"0x{self.address:X}",
            "width": self.width,
            "signed": self.signed,
            "byte_order": self.byte_order,
        }
        if self.offset:
            out["offset"] = self.offset
        if self.bit_offset is not None and self.bit_length is not None:
            out["bit_offset"] = self.bit_offset
            out["bit_length"] = self.bit_length
            out["bit_numbering"] = self.bit_numbering
        return out


@dataclass(frozen=True)
class DynamicSignalDef:
    """One dynamically observable signal with full engineering codec."""

    channel: ChannelDef
    codec: ValueCodec
    binding: DynamicBinding
    read_safety: ReadSafety = "safe"
    origin: str = "ecu_ram"

    def __post_init__(self) -> None:
        if self.read_safety not in ("safe", "candidate", "restricted"):
            raise ValueError(
                f"DynamicSignalDef({self.channel.key!r}): invalid read_safety {self.read_safety!r}"
            )

    @property
    def key(self) -> str:
        return self.channel.key

    def decode_raw(self, raw: int) -> DecodedValue:
        return self.codec.decode(raw)

    def decode_bytes(
        self,
        payload: bytes | bytearray | memoryview,
        *,
        offset: int = 0,
    ) -> DecodedValue:
        eff_offset = int(offset) + self.binding.offset
        if eff_offset < 0 or eff_offset > len(payload):
            return None
        if self.binding.bit_offset is not None and self.binding.bit_length is not None:
            raw = extract_bits(
                payload[eff_offset:],
                bit_offset=self.binding.bit_offset,
                bit_length=self.binding.bit_length,
                byte_order=self.binding.byte_order,
                bit_numbering=self.binding.bit_numbering,
                signed=self.binding.signed,
            )
        else:
            raw = extract_bits(
                payload,
                offset=eff_offset,
                width=self.binding.width,
                byte_order=self.binding.byte_order,
                signed=self.binding.signed,
            )
        if raw is None:
            return None
        return self.codec.decode(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel.to_dict(),
            "codec": codec_to_dict(self.codec),
            "binding": self.binding.to_dict(),
            "read_safety": self.read_safety,
            "origin": self.origin,
        }


@dataclass(frozen=True)
class DynamicWatchPreset:
    """Named bundle of dynamic signal keys for one diagnostic/tuning workflow."""

    preset_id: str
    name: str
    signal_keys: tuple[str, ...]
    description: str = ""
    default_divider: int = 1


@dataclass(frozen=True)
class DynamicSignalCatalog:
    """Declarative catalog of dynamically watchable signals for one ECU family/layout."""

    catalog_id: str
    ecu_families: tuple[str, ...] = ()
    rom_ids: tuple[str, ...] = ()
    signals: tuple[DynamicSignalDef, ...] = ()
    presets: tuple[DynamicWatchPreset, ...] = ()
    _by_key: Mapping[str, DynamicSignalDef] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_key: dict[str, DynamicSignalDef] = {}
        for sig in self.signals:
            if sig.key in by_key:
                raise ValueError(f"duplicate dynamic signal key {sig.key!r} in {self.catalog_id!r}")
            by_key[sig.key] = sig
        object.__setattr__(self, "_by_key", by_key)

    def get(self, key: str) -> DynamicSignalDef | None:
        return self._by_key.get(key)

    def matches_identity(self, ecu_identity: Mapping[str, Any] | None) -> bool:
        if not self.rom_ids and not self.ecu_families:
            return True
        if ecu_identity is None or not ecu_identity:
            return False
        if self.rom_ids:
            rom_id = str(ecu_identity.get("rom_id") or "").strip().lower()
            return bool(rom_id and rom_id in {r.lower() for r in self.rom_ids})
        fam = (
            str(ecu_identity.get("ecu_family") or ecu_identity.get("layout") or "").strip().lower()
        )
        return bool(fam and fam in {f.lower() for f in self.ecu_families})


def dynamic_binding_from_dict(
    data: Mapping[str, Any],
    *,
    default_order: ByteOrder = "big",
) -> DynamicBinding:
    """Parse a ``DynamicBinding`` from a JSON/TOML dictionary."""
    if not isinstance(data, Mapping):
        raise ValueError("dynamic binding must be a mapping")
    if "kind" not in data or "address" not in data:
        raise ValueError("dynamic binding requires 'kind' and 'address'")
    return DynamicBinding(
        kind=_parse_binding_kind(data["kind"]),
        address=_parse_int(data["address"]),
        width=int(data.get("width", 1)),
        offset=int(data.get("offset", 0)),
        signed=bool(data.get("signed", False)),
        byte_order=parse_byte_order(data.get("byte_order", default_order)),
        bit_offset=None if data.get("bit_offset") is None else int(data["bit_offset"]),
        bit_length=None if data.get("bit_length") is None else int(data["bit_length"]),
        bit_numbering=parse_bit_numbering(data.get("bit_numbering", "msb0")),
    )


def _load_catalog_doc(source: Mapping[str, Any] | Path | str) -> Mapping[str, Any]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        raw_bytes = path.read_bytes()
        if path.suffix.lower() == ".toml":
            return tomllib.loads(raw_bytes.decode("utf-8"))
        loaded: Mapping[str, Any] = json.loads(raw_bytes.decode("utf-8"))
        return loaded
    if isinstance(source, Mapping):
        return source
    raise TypeError(f"unsupported catalog source: {type(source).__name__}")


def _parse_catalog_signal(entry: object) -> DynamicSignalDef:
    if not isinstance(entry, Mapping):
        raise ValueError("each dynamic catalog signal entry must be a mapping")
    channel_raw = entry.get("channel")
    if not isinstance(channel_raw, Mapping):
        raise ValueError("dynamic catalog signal entry requires 'channel' mapping")
    binding_raw = entry.get("binding")
    if not isinstance(binding_raw, Mapping):
        raise ValueError("dynamic catalog signal entry requires 'binding' mapping")
    ch = channel_def_from_dict(channel_raw)
    codec = codec_from_dict(entry.get("codec"))
    try:
        binding = dynamic_binding_from_dict(binding_raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"dynamic signal {ch.key!r}: {exc}") from exc
    safety = _parse_read_safety(entry.get("read_safety", "safe"), ch.key)
    return DynamicSignalDef(
        channel=ch,
        codec=codec,
        binding=binding,
        read_safety=safety,
        origin=str(entry.get("origin", "ecu_ram")).strip(),
    )


def _parse_catalog_preset(p_raw: object) -> DynamicWatchPreset:
    if not isinstance(p_raw, Mapping):
        raise ValueError("each dynamic catalog preset entry must be a mapping")
    if "preset_id" not in p_raw:
        raise ValueError("dynamic catalog preset entry requires 'preset_id'")
    return DynamicWatchPreset(
        preset_id=str(p_raw["preset_id"]).strip(),
        name=str(p_raw.get("name") or p_raw["preset_id"]).strip(),
        signal_keys=tuple(str(k).strip() for k in p_raw.get("signal_keys", ()) if str(k).strip()),
        description=str(p_raw.get("description") or "").strip(),
        default_divider=int(p_raw.get("default_divider", 1)),
    )


def load_dynamic_catalog(source: Mapping[str, Any] | Path | str) -> DynamicSignalCatalog:
    """Load a ``DynamicSignalCatalog`` from a dict, JSON file, or TOML file."""
    doc = _load_catalog_doc(source)
    catalog_id = str(doc.get("catalog_id") or doc.get("layout") or "dynamic").strip()
    ecu_families = tuple(str(x).strip() for x in (doc.get("ecu_families") or ()) if str(x).strip())
    if not ecu_families and doc.get("layout"):
        ecu_families = (str(doc["layout"]).strip(),)
    rom_ids = tuple(str(x).strip() for x in (doc.get("rom_ids") or ()) if str(x).strip())

    signals = tuple(_parse_catalog_signal(entry) for entry in doc.get("signals", ()))
    presets = tuple(_parse_catalog_preset(p_raw) for p_raw in doc.get("presets", ()))

    return DynamicSignalCatalog(
        catalog_id=catalog_id,
        ecu_families=ecu_families,
        rom_ids=rom_ids,
        signals=signals,
        presets=presets,
    )


__all__ = [
    "DynamicBinding",
    "DynamicBindingKind",
    "DynamicSignalCatalog",
    "DynamicSignalDef",
    "DynamicWatchPreset",
    "ReadSafety",
    "dynamic_binding_from_dict",
    "load_dynamic_catalog",
]
