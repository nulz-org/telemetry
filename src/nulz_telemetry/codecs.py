"""Layer 0: ValueCodec family and serialization helpers.

Re-exports bit extraction, channel descriptors, and scale-expression helpers
for flat ``nulz_telemetry.codecs`` compatibility.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from nulz_telemetry.bits import BitNumbering, ByteOrder, extract_bits
from nulz_telemetry.channels import (
    RESERVED_FORMULA_IDENTIFIERS,
    STANDARD_SEMANTICS,
    ChannelDef,
    ChannelKind,
    ChannelLookup,
    channel_def_from_dict,
    parse_numeric,
    sanitize_alias,
)
from nulz_telemetry.scale_expr import compile_raw_expr, evaluate_scale_expression

_SAFE_ENUM_DEFAULT_RE = re.compile(r"\{raw(?::(0?[1-9]|1[0-6])?([dxX]))?\}")
_MIN_LUT_POINTS = 2
_MAX_BIT_INDEX = 64
_VALID_RANGE_LENGTH = 2

DecodedValue = float | int | str | None


def _coerce_int(value: object) -> int:
    if isinstance(value, str):
        return int(value, 0)
    if isinstance(value, (int, float)):
        return int(value)
    raise TypeError(f"expected int or numeric string, got {type(value).__name__}")


def _format_enum_default(template: str, raw: int) -> str:
    """Safely expand ``{raw}`` / ``{raw:02X}`` placeholders without ``str.format``."""
    if "{raw" not in template:
        return template

    def _sub(match: re.Match[str]) -> str:
        width = match.group(1) or ""
        conv = match.group(2) or "d"
        return format(raw, f"{width}{conv}")

    return _SAFE_ENUM_DEFAULT_RE.sub(_sub, template)


def _check_raw_guards(
    raw: int,
    invalid_raw: frozenset[int],
    valid_range: tuple[int, int] | None,
) -> bool:
    if raw in invalid_raw:
        return False
    return valid_range is None or valid_range[0] <= raw <= valid_range[1]


@dataclass(frozen=True)
class LinearCodec:
    """Fast affine codec: ``float(raw) * factor + offset``."""

    factor: float = 1.0
    offset: float = 0.0
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    valid_range: tuple[int, int] | None = None
    kind: Literal["linear"] = "linear"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.factor) and math.isfinite(self.offset)):
            raise ValueError("LinearCodec factor and offset must be finite")
        if self.valid_range is not None and self.valid_range[0] > self.valid_range[1]:
            raise ValueError("LinearCodec valid_range min must be <= max")

    def decode(self, raw: int) -> float | None:
        if not _check_raw_guards(raw, self.invalid_raw, self.valid_range):
            return None
        val = float(raw) * self.factor + self.offset
        return val if math.isfinite(val) else None


@dataclass(frozen=True)
class ExprCodec:
    """Safe AST expression codec over ``raw``."""

    expr: str
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    valid_range: tuple[int, int] | None = None
    kind: Literal["expr"] = "expr"
    _compiled: Callable[[float], float | None] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_compiled", compile_raw_expr(self.expr))
        if self.valid_range is not None and self.valid_range[0] > self.valid_range[1]:
            raise ValueError("ExprCodec valid_range min must be <= max")

    def decode(self, raw: int) -> float | None:
        if not _check_raw_guards(raw, self.invalid_raw, self.valid_range):
            return None
        return self._compiled(float(raw))


@dataclass(frozen=True)
class Lut1DCodec:
    """1D piecewise-linear lookup table codec (thermistors, nonlinear sensors)."""

    points: tuple[tuple[float, float], ...]
    clamp: bool = True
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    valid_range: tuple[int, int] | None = None
    kind: Literal["lut_1d"] = "lut_1d"
    _xs: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _ys: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.points) < _MIN_LUT_POINTS:
            raise ValueError("Lut1DCodec requires at least 2 (raw, value) points")
        if self.valid_range is not None and self.valid_range[0] > self.valid_range[1]:
            raise ValueError("Lut1DCodec valid_range min must be <= max")
        xs: list[float] = []
        ys: list[float] = []
        for rx, ry in self.points:
            fx, fy = float(rx), float(ry)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                raise ValueError("Lut1DCodec points must be finite")
            if xs and fx <= xs[-1]:
                raise ValueError("Lut1DCodec x points must be strictly increasing")
            xs.append(fx)
            ys.append(fy)
        object.__setattr__(self, "_xs", tuple(xs))
        object.__setattr__(self, "_ys", tuple(ys))

    def decode(self, raw: int) -> float | None:
        if not _check_raw_guards(raw, self.invalid_raw, self.valid_range):
            return None
        x = float(raw)
        xs, ys = self._xs, self._ys
        if x <= xs[0]:
            if self.clamp or x == xs[0]:
                return ys[0]
            slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
            return ys[0] + slope * (x - xs[0])
        if x >= xs[-1]:
            if self.clamp or x == xs[-1]:
                return ys[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            return ys[-1] + slope * (x - xs[-1])
        idx = bisect_right(xs, x) - 1
        x0, x1 = xs[idx], xs[idx + 1]
        y0, y1 = ys[idx], ys[idx + 1]
        t = (x - x0) / (x1 - x0)
        return y0 + t * (y1 - y0)


@dataclass(frozen=True)
class EnumCodec:
    """Discrete integer-to-label enumeration codec."""

    values: tuple[tuple[int, str], ...]
    default: str | None = None
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    kind: Literal["enum"] = "enum"
    _map: Mapping[int, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_map", {int(k): str(v) for k, v in self.values})

    def decode(self, raw: int) -> str | int | None:
        if raw in self.invalid_raw:
            return None
        hit = self._map.get(raw)
        if hit is not None:
            return hit
        if self.default is not None:
            return _format_enum_default(self.default, raw)
        return raw


@dataclass(frozen=True)
class BitmaskCodec:
    """Bitflag codec formatting active bits into a joined string."""

    bits: tuple[tuple[int, str], ...]
    zero_label: str = "NONE"
    all_mask: int | None = None
    all_label: str | None = None
    separator: str = " | "
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    kind: Literal["bitmask"] = "bitmask"

    def __post_init__(self) -> None:
        ordered = tuple(sorted(((int(b), str(lbl)) for b, lbl in self.bits), key=lambda kv: kv[0]))
        for bit, _ in ordered:
            if not (0 <= bit < _MAX_BIT_INDEX):
                raise ValueError(f"BitmaskCodec bit index {bit} out of range 0..63")
        object.__setattr__(self, "bits", ordered)

    def decode(self, raw: int) -> str | None:
        if raw in self.invalid_raw:
            return None
        if raw == 0:
            return self.zero_label
        if (
            self.all_mask is not None
            and self.all_label is not None
            and (raw & self.all_mask) == self.all_mask
        ):
            extra = [
                label
                for bit, label in self.bits
                if not (self.all_mask & (1 << bit)) and (raw & (1 << bit))
            ]
            return self.separator.join([self.all_label, *extra]) if extra else self.all_label
        active = [label for bit, label in self.bits if raw & (1 << bit)]
        return self.separator.join(active) if active else self.zero_label


@dataclass(frozen=True)
class PackedCodec:
    """Combined bitfield (``low..high`` decoded via sub-codec) plus independent flag bits."""

    low: int
    high: int
    field_codec: ValueCodec
    bits: tuple[tuple[int, str], ...] = ()
    separator: str = " | "
    invalid_raw: frozenset[int] = field(default_factory=frozenset)
    kind: Literal["packed"] = "packed"

    def __post_init__(self) -> None:
        if not (0 <= self.low <= self.high < _MAX_BIT_INDEX):
            raise ValueError(f"PackedCodec invalid bit range {self.low}..{self.high}")
        ordered = tuple(sorted(((int(b), str(lbl)) for b, lbl in self.bits), key=lambda kv: kv[0]))
        for bit, _ in ordered:
            if not (0 <= bit < _MAX_BIT_INDEX):
                raise ValueError(f"PackedCodec bit index {bit} out of range 0..63")
            if self.low <= bit <= self.high:
                raise ValueError(f"PackedCodec bit {bit} overlaps field {self.low}..{self.high}")
        object.__setattr__(self, "bits", ordered)

    def decode(self, raw: int) -> str | None:
        if raw in self.invalid_raw:
            return None
        width = self.high - self.low + 1
        sub_raw = (raw >> self.low) & ((1 << width) - 1)
        sub_val = self.field_codec.decode(sub_raw)
        if sub_val is None:
            head = ""
        elif isinstance(sub_val, float) and sub_val.is_integer():
            head = str(int(sub_val))
        else:
            head = str(sub_val)
        flags = [label for bit, label in self.bits if raw & (1 << bit)]
        parts = [p for p in (head, *flags) if p]
        return self.separator.join(parts) if parts else None


ValueCodec = LinearCodec | ExprCodec | Lut1DCodec | EnumCodec | BitmaskCodec | PackedCodec


def _parse_int_set(raw: object) -> frozenset[int]:
    if not raw:
        return frozenset()
    if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
        raise TypeError(f"invalid_raw must be an iterable of ints, got {type(raw).__name__}")
    return frozenset(_coerce_int(item) for item in raw)


def _parse_valid_range(raw: object) -> tuple[int, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError("valid_range must be a 2-element [min, max] sequence")
    if len(raw) != _VALID_RANGE_LENGTH:
        raise ValueError("valid_range must be a 2-element [min, max] sequence")
    return (_coerce_int(raw[0]), _coerce_int(raw[1]))


def _parse_int_label_pairs(raw: object, *, key_field: str) -> tuple[tuple[int, str], ...]:
    """Accept both mapping ``{"8": "P"}`` and list-of-dicts ``[{"value": 8, "name": "P"}]``."""
    pairs: list[tuple[int, str]] = []
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            pairs.append((_coerce_int(k), str(v)))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if not isinstance(item, Mapping):
                raise TypeError(f"expected mapping item in {key_field} list")
            pairs.append((_coerce_int(item[key_field]), str(item["name"])))
    else:
        raise TypeError(f"unsupported {key_field} table representation: {type(raw).__name__}")
    return tuple(sorted(pairs, key=lambda kv: kv[0]))


def _build_linear_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    valid_range: tuple[int, int] | None,
) -> LinearCodec:
    return LinearCodec(
        factor=float(data.get("factor", 1.0)),
        offset=float(data.get("offset", 0.0)),
        invalid_raw=invalid_raw,
        valid_range=valid_range,
    )


def _build_expr_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    valid_range: tuple[int, int] | None,
) -> ExprCodec:
    return ExprCodec(expr=str(data["expr"]), invalid_raw=invalid_raw, valid_range=valid_range)


def _build_lut1d_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    valid_range: tuple[int, int] | None,
) -> Lut1DCodec:
    raw_pts = data.get("points")
    if not isinstance(raw_pts, Sequence):
        raise TypeError("Lut1DCodec requires 'points' sequence")
    pts = tuple((float(p[0]), float(p[1])) for p in raw_pts)
    return Lut1DCodec(
        points=pts,
        clamp=bool(data.get("clamp", True)),
        invalid_raw=invalid_raw,
        valid_range=valid_range,
    )


def _build_enum_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    _valid_range: tuple[int, int] | None,
) -> EnumCodec:
    pairs = _parse_int_label_pairs(data.get("values", {}), key_field="value")
    default = data.get("default")
    return EnumCodec(
        values=pairs,
        default=None if default is None else str(default),
        invalid_raw=invalid_raw,
    )


def _build_bitmask_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    _valid_range: tuple[int, int] | None,
) -> BitmaskCodec:
    pairs = _parse_int_label_pairs(data.get("bits", {}), key_field="bit")
    all_mask_raw = data.get("all_mask")
    all_mask = None if all_mask_raw is None else _coerce_int(all_mask_raw)
    all_label = data.get("all_label")
    return BitmaskCodec(
        bits=pairs,
        zero_label=str(data.get("zero_label", "NONE")),
        all_mask=all_mask,
        all_label=None if all_label is None else str(all_label),
        separator=str(data.get("separator", " | ")),
        invalid_raw=invalid_raw,
    )


def _build_packed_codec(
    data: Mapping[str, Any],
    invalid_raw: frozenset[int],
    _valid_range: tuple[int, int] | None,
) -> PackedCodec:
    fld = data.get("field")
    if not isinstance(fld, Mapping):
        raise TypeError("PackedCodec requires 'field' mapping")
    sub_codec = codec_from_dict(fld.get("codec"))
    bits = _parse_int_label_pairs(data.get("bits", ()), key_field="bit")
    return PackedCodec(
        low=int(fld["low"]),
        high=int(fld["high"]),
        field_codec=sub_codec,
        bits=bits,
        separator=str(data.get("separator", " | ")),
        invalid_raw=invalid_raw,
    )


_CODEC_BUILDERS: dict[
    str,
    Callable[[Mapping[str, Any], frozenset[int], tuple[int, int] | None], ValueCodec],
] = {
    "linear": _build_linear_codec,
    "expr": _build_expr_codec,
    "lut_1d": _build_lut1d_codec,
    "enum": _build_enum_codec,
    "bitmask": _build_bitmask_codec,
    "packed": _build_packed_codec,
}


def codec_from_dict(data: Mapping[str, Any] | None) -> ValueCodec:
    """Build a ``ValueCodec`` from a JSON/TOML dictionary."""
    if data is None or not data:
        return LinearCodec()
    kind = str(data.get("kind") or "linear").strip().lower()
    builder = _CODEC_BUILDERS.get(kind)
    if builder is None:
        raise ValueError(f"unsupported ValueCodec kind: {kind!r}")
    invalid_raw = _parse_int_set(data.get("invalid_raw"))
    valid_range = _parse_valid_range(data.get("valid_range"))
    return builder(data, invalid_raw, valid_range)


def _bitmask_to_dict(codec: BitmaskCodec, out: dict[str, Any]) -> None:
    out["bits"] = {str(b): lbl for b, lbl in codec.bits}
    if codec.zero_label != "NONE":
        out["zero_label"] = codec.zero_label
    if codec.all_mask is not None:
        out["all_mask"] = codec.all_mask
    if codec.all_label is not None:
        out["all_label"] = codec.all_label
    if codec.separator != " | ":
        out["separator"] = codec.separator


def _packed_to_dict(codec: PackedCodec, out: dict[str, Any]) -> None:
    out["field"] = {
        "low": codec.low,
        "high": codec.high,
        "codec": codec_to_dict(codec.field_codec),
    }
    out["bits"] = {str(b): lbl for b, lbl in codec.bits}
    if codec.separator != " | ":
        out["separator"] = codec.separator


def _numeric_to_dict(codec: LinearCodec | ExprCodec | Lut1DCodec, out: dict[str, Any]) -> None:
    if isinstance(codec, LinearCodec):
        out["factor"] = codec.factor
        out["offset"] = codec.offset
    elif isinstance(codec, ExprCodec):
        out["expr"] = codec.expr
    else:
        out["points"] = [[x, y] for x, y in codec.points]
        if not codec.clamp:
            out["clamp"] = False
    if codec.valid_range is not None:
        out["valid_range"] = [codec.valid_range[0], codec.valid_range[1]]


def codec_to_dict(codec: ValueCodec) -> dict[str, Any]:
    """Serialize a ``ValueCodec`` back to a JSON/TOML-compatible dictionary."""
    out: dict[str, Any] = {"kind": codec.kind}
    if isinstance(codec, (LinearCodec, ExprCodec, Lut1DCodec)):
        _numeric_to_dict(codec, out)
    elif isinstance(codec, EnumCodec):
        out["values"] = {str(k): v for k, v in codec.values}
        if codec.default is not None:
            out["default"] = codec.default
    elif isinstance(codec, BitmaskCodec):
        _bitmask_to_dict(codec, out)
    else:
        _packed_to_dict(codec, out)
    if codec.invalid_raw:
        out["invalid_raw"] = sorted(codec.invalid_raw)
    return out


__all__ = [
    "RESERVED_FORMULA_IDENTIFIERS",
    "STANDARD_SEMANTICS",
    "BitNumbering",
    "BitmaskCodec",
    "ByteOrder",
    "ChannelDef",
    "ChannelKind",
    "ChannelLookup",
    "EnumCodec",
    "ExprCodec",
    "LinearCodec",
    "Lut1DCodec",
    "PackedCodec",
    "ValueCodec",
    "channel_def_from_dict",
    "codec_from_dict",
    "codec_to_dict",
    "evaluate_scale_expression",
    "extract_bits",
    "parse_numeric",
    "sanitize_alias",
]
