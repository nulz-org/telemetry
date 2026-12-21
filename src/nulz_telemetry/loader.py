"""Layer 1 loader, validator, and variant resolver for ``TelemetryDef`` v1."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from nulz_telemetry.bits import ByteOrder, parse_bit_numbering, parse_byte_order
from nulz_telemetry.catalog import dynamic_binding_from_dict
from nulz_telemetry.channels import ChannelDef, ChannelLookup, channel_def_from_dict
from nulz_telemetry.codecs import codec_from_dict
from nulz_telemetry.derived import DerivedEngine
from nulz_telemetry.model import (
    TELEMETRY_DEF_SCHEMA,
    ControlSpec,
    DerivedChannelDef,
    FrameDef,
    MuxSelectorDef,
    PollSignalDef,
    SignalDef,
    SignalPlacement,
    TelemetryDef,
    TelemetryDefError,
    VariantRule,
    WireIdentitySpec,
    compute_wire_crc16,
)


def _parse_int(value: object) -> int:
    try:
        if isinstance(value, str):
            return int(value.strip(), 0)
        if isinstance(value, (int, float)):
            return int(value)
    except (ValueError, TypeError) as exc:
        raise TelemetryDefError(f"invalid integer value: {value!r}") from exc
    raise TelemetryDefError(f"invalid integer value: {value!r}")


def _merge_override(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for k, v in incoming.items():
        if k == "channel" and isinstance(v, Mapping) and isinstance(target.get("channel"), Mapping):
            merged_ch = dict(target["channel"])
            merged_ch.update(v)
            target["channel"] = merged_ch
        else:
            target[k] = v


def _collect_base_channels(tdef: TelemetryDef) -> tuple[set[str], list[ChannelDef]]:
    base_keys: set[str] = set()
    base_defs: list[ChannelDef] = []
    for frame in tdef.frames:
        for sig in frame.signals:
            if sig.key not in base_keys:
                base_keys.add(sig.key)
                base_defs.append(sig.channel)
    for poll in tdef.poll_signals:
        if poll.key not in base_keys:
            base_keys.add(poll.key)
            base_defs.append(poll.channel)
    return base_keys, base_defs


def _validate_derived_channels(
    tdef: TelemetryDef,
    base_keys: set[str],
    base_defs: list[ChannelDef],
) -> set[str]:
    seen_derived: set[str] = set()
    for drv in tdef.derived:
        if drv.key in base_keys:
            raise TelemetryDefError(
                f"derived channel {drv.key!r} collides with a wire/poll "
                f"signal key in {tdef.def_id!r}"
            )
        if drv.key in seen_derived:
            raise TelemetryDefError(f"duplicate derived channel key {drv.key!r} in {tdef.def_id!r}")
        seen_derived.add(drv.key)
    if tdef.derived:
        engine = DerivedEngine(
            ChannelLookup(base_defs),
            [(d.channel, d.formula) for d in tdef.derived],
        )
        if engine.errors:
            details = "; ".join(f"{k}: {msg}" for k, msg in sorted(engine.errors.items()))
            raise TelemetryDefError(
                f"invalid derived channel formula(s) in {tdef.def_id!r}: {details}"
            )
    return seen_derived


def _validate_telemetry_def(tdef: TelemetryDef) -> None:
    if tdef.wire_identity is not None and tdef.wire_identity.expected_crc16 is not None:
        actual_crc = compute_wire_crc16(tdef)
        if actual_crc != tdef.wire_identity.expected_crc16:
            raise TelemetryDefError(
                f"wire_identity CRC mismatch for {tdef.def_id!r}: "
                f"computed 0x{actual_crc:04X}, expected 0x{tdef.wire_identity.expected_crc16:04X}"
            )
    base_keys, base_defs = _collect_base_channels(tdef)
    seen_derived = _validate_derived_channels(tdef, base_keys, base_defs)
    frame_signal_keys = {sig.key for frame in tdef.frames for sig in frame.signals}
    for rule in tdef.variants:
        unknown_sigs = sorted(set(rule.signal_overrides) - frame_signal_keys)
        if unknown_sigs:
            raise TelemetryDefError(
                f"variant {rule.variant_id!r} references unknown signal key(s): "
                f"{', '.join(unknown_sigs)}"
            )
        unknown_drvs = sorted(set(rule.derived_overrides) - seen_derived)
        if unknown_drvs:
            raise TelemetryDefError(
                f"variant {rule.variant_id!r} references unknown derived key(s): "
                f"{', '.join(unknown_drvs)}"
            )


def _apply_signal_override(sig: SignalDef, override: Mapping[str, Any]) -> SignalDef:
    try:
        codec = codec_from_dict(override["codec"]) if "codec" in override else sig.codec
    except (KeyError, ValueError, TypeError) as exc:
        raise TelemetryDefError(
            f"variant override for signal {sig.key!r}: invalid codec: {exc}"
        ) from exc
    channel = sig.channel
    if "channel" in override and isinstance(override["channel"], Mapping):
        merged = channel.to_dict()
        merged.update(override["channel"])
        try:
            channel = channel_def_from_dict(merged, key=sig.key)
        except (KeyError, ValueError, TypeError) as exc:
            raise TelemetryDefError(
                f"variant override for signal {sig.key!r}: invalid channel: {exc}"
            ) from exc
    placement = sig.placement
    placement_keys = (
        "offset",
        "width",
        "bit_offset",
        "bit_length",
        "byte_order",
        "bit_numbering",
        "signed",
    )
    if any(k in override for k in placement_keys):
        use_byte = "offset" in override or "width" in override
        use_bit = "bit_offset" in override or "bit_length" in override
        byte_order = (
            parse_byte_order(override["byte_order"], error_cls=TelemetryDefError)
            if "byte_order" in override
            else placement.byte_order
        )
        bit_numbering = (
            parse_bit_numbering(override["bit_numbering"], error_cls=TelemetryDefError)
            if "bit_numbering" in override
            else placement.bit_numbering
        )
        placement = SignalPlacement(
            offset=override.get("offset", None if use_bit else placement.offset),
            width=override.get("width", None if use_bit else placement.width),
            bit_offset=override.get("bit_offset", None if use_byte else placement.bit_offset),
            bit_length=override.get("bit_length", None if use_byte else placement.bit_length),
            byte_order=byte_order,
            bit_numbering=bit_numbering,
            signed=bool(override.get("signed", placement.signed)),
        )
    return replace(sig, placement=placement, codec=codec, channel=channel)


def resolve_variant(
    tdef: TelemetryDef,
    context: Mapping[str, Any] | None,
) -> TelemetryDef:
    """Return a copy of ``tdef`` with all matching ``variants`` applied in order."""
    if context is None or not context or not tdef.variants:
        return tdef
    matched = [v for v in tdef.variants if v.matches(context)]
    if not matched:
        return tdef

    sig_overrides: dict[str, dict[str, Any]] = {}
    drv_overrides: dict[str, dict[str, Any]] = {}
    for rule in matched:
        for key, ov in rule.signal_overrides.items():
            _merge_override(sig_overrides.setdefault(key, {}), ov)
        for key, ov in rule.derived_overrides.items():
            _merge_override(drv_overrides.setdefault(key, {}), ov)

    new_frames: list[FrameDef] = []
    for frame in tdef.frames:
        new_sigs = tuple(
            _apply_signal_override(sig, sig_overrides[sig.key]) if sig.key in sig_overrides else sig
            for sig in frame.signals
        )
        new_frames.append(replace(frame, signals=new_sigs))

    new_derived: list[DerivedChannelDef] = []
    for drv in tdef.derived:
        if drv.key in drv_overrides:
            ov = drv_overrides[drv.key]
            formula = str(ov.get("formula", drv.formula))
            channel = drv.channel
            if "channel" in ov and isinstance(ov["channel"], Mapping):
                merged = channel.to_dict()
                merged.update(ov["channel"])
                channel = channel_def_from_dict(merged, key=drv.key)
            new_derived.append(DerivedChannelDef(key=drv.key, formula=formula, channel=channel))
        else:
            new_derived.append(drv)

    resolved = replace(tdef, frames=tuple(new_frames), derived=tuple(new_derived))
    _validate_telemetry_def(resolved)
    return resolved


def _parse_placement(raw: Mapping[str, Any], default_order: ByteOrder) -> SignalPlacement:
    byte_order = parse_byte_order(
        raw.get("byte_order", default_order),
        error_cls=TelemetryDefError,
    )
    default_numbering = "msb0" if byte_order == "big" else "lsb0"
    bit_numbering = parse_bit_numbering(
        raw.get("bit_numbering", default_numbering),
        error_cls=TelemetryDefError,
    )
    return SignalPlacement(
        offset=None if raw.get("offset") is None else int(raw["offset"]),
        width=None if raw.get("width") is None else int(raw["width"]),
        bit_offset=None if raw.get("bit_offset") is None else int(raw["bit_offset"]),
        bit_length=None if raw.get("bit_length") is None else int(raw["bit_length"]),
        byte_order=byte_order,
        bit_numbering=bit_numbering,
        signed=bool(raw.get("signed", False)),
    )


def _load_doc(source: Mapping[str, Any] | Path | str) -> Mapping[str, Any]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        raw_bytes = path.read_bytes()
        if path.suffix.lower() == ".toml":
            return tomllib.loads(raw_bytes.decode("utf-8"))
        loaded: Mapping[str, Any] = json.loads(raw_bytes.decode("utf-8"))
        return loaded
    if isinstance(source, Mapping):
        return source
    raise TelemetryDefError(f"unsupported TelemetryDef source: {type(source).__name__}")


def _parse_wire_identity(wi_raw: object) -> WireIdentitySpec | None:
    if not isinstance(wi_raw, Mapping):
        return None
    exp_crc = wi_raw.get("expected_crc16")
    return WireIdentitySpec(
        algorithm=str(wi_raw.get("algorithm", "crc16_ccitt_false")).strip().lower(),
        protocol_version=int(wi_raw.get("protocol_version", 1)),
        expected_crc16=None if exp_crc is None else _parse_int(exp_crc),
        frame_group=str(wi_raw.get("frame_group", "ecu_stream")).strip(),
        version_key=str(wi_raw.get("version_key", "protocol_version")).strip(),
        crc_key=str(wi_raw.get("crc_key", "schema_crc16")).strip(),
    )


def _parse_control(ctrl_raw: object) -> ControlSpec | None:
    if not isinstance(ctrl_raw, Mapping):
        return None
    cmds: dict[str, bytes] = {}
    for name, hex_str in (ctrl_raw.get("commands") or {}).items():
        try:
            cmds[str(name).strip().lower()] = bytes.fromhex(str(hex_str))
        except ValueError as exc:
            raise TelemetryDefError(
                f"control command {name!r} has invalid hex payload: {exc}"
            ) from exc
    opcodes: dict[str, int] = {
        str(name).strip().lower(): _parse_int(code)
        for name, code in (ctrl_raw.get("opcodes") or {}).items()
    }
    return ControlSpec(
        can_id_offset=_parse_int(ctrl_raw.get("can_id_offset", 0x0F)),
        dlc=int(ctrl_raw.get("dlc", 8)),
        commands=cmds,
        opcodes=opcodes,
    )


def _parse_signal(frame_id: object, s_raw: object, frame_order: ByteOrder) -> SignalDef:
    if not isinstance(s_raw, Mapping):
        raise TelemetryDefError(f"frame {frame_id!r}: each signal entry must be a mapping")
    if "key" not in s_raw:
        raise TelemetryDefError(f"frame {frame_id!r}: signal entry is missing required field 'key'")
    key = str(s_raw["key"]).strip()
    placement = _parse_placement(s_raw, frame_order)
    try:
        codec = codec_from_dict(s_raw.get("codec"))
    except (KeyError, ValueError, TypeError) as exc:
        raise TelemetryDefError(f"signal {key!r}: invalid codec: {exc}") from exc
    ch_raw = dict(s_raw.get("channel") or {})
    if "kind" not in ch_raw:
        ch_raw["kind"] = codec.kind if codec.kind in ("enum", "bitmask", "packed") else "numeric"
    try:
        channel = channel_def_from_dict(ch_raw, key=key)
    except (KeyError, ValueError, TypeError) as exc:
        raise TelemetryDefError(f"signal {key!r}: invalid channel: {exc}") from exc
    return SignalDef(
        key=key,
        placement=placement,
        codec=codec,
        channel=channel,
        dlc_min=None if s_raw.get("dlc_min") is None else int(s_raw["dlc_min"]),
        mux_value=None if s_raw.get("mux_value") is None else _parse_int(s_raw["mux_value"]),
        raw_name=str(s_raw.get("raw_name") or "").strip(),
    )


def _require_sequence(raw: object, field_name: str) -> Sequence[Any]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TelemetryDefError(f"'{field_name}' must be a sequence")
    return raw


def _parse_frames(raw_frames: object, default_order: ByteOrder) -> tuple[FrameDef, ...]:
    items = _require_sequence(raw_frames, "frames")
    frames: list[FrameDef] = []
    for f_raw in items:
        if not isinstance(f_raw, Mapping):
            raise TelemetryDefError("each entry in 'frames' must be a mapping")
        if "id" not in f_raw:
            raise TelemetryDefError("frame entry is missing required field 'id'")
        f_order = parse_byte_order(
            f_raw.get("byte_order", default_order),
            error_cls=TelemetryDefError,
        )
        mux_sel: MuxSelectorDef | None = None
        if isinstance(f_raw.get("mux"), Mapping):
            mux_sel = MuxSelectorDef(placement=_parse_placement(f_raw["mux"], f_order))
        sigs = tuple(
            _parse_signal(f_raw["id"], s_raw, f_order) for s_raw in f_raw.get("signals", ())
        )
        can_id = None if f_raw.get("can_id") is None else _parse_int(f_raw["can_id"])
        can_id_offset = (
            None if f_raw.get("can_id_offset") is None else _parse_int(f_raw["can_id_offset"])
        )
        frames.append(
            FrameDef(
                frame_id=str(f_raw["id"]).strip(),
                group=str(f_raw.get("group", "default")).strip(),
                can_id=can_id,
                can_id_offset=can_id_offset,
                is_extended_id=bool(f_raw.get("is_extended_id", False)),
                dlc_min=int(f_raw.get("dlc_min", 0)),
                dlc_exact=None if f_raw.get("dlc_exact") is None else int(f_raw["dlc_exact"]),
                rate_div=None if f_raw.get("rate_div") is None else int(f_raw["rate_div"]),
                phase=None if f_raw.get("phase") is None else int(f_raw["phase"]),
                mux_selector=mux_sel,
                signals=sigs,
            )
        )
    return tuple(frames)


def _parse_poll_signals(raw_polls: object, default_order: ByteOrder) -> tuple[PollSignalDef, ...]:
    items = _require_sequence(raw_polls, "poll_signals")
    poll_signals: list[PollSignalDef] = []
    for p_raw in items:
        if not isinstance(p_raw, Mapping):
            raise TelemetryDefError("each entry in 'poll_signals' must be a mapping")
        if "key" not in p_raw or "binding" not in p_raw:
            raise TelemetryDefError("poll_signal entry requires 'key' and 'binding'")
        key = str(p_raw["key"]).strip()
        try:
            binding = dynamic_binding_from_dict(p_raw["binding"], default_order=default_order)
            codec = codec_from_dict(p_raw.get("codec"))
            channel = channel_def_from_dict(p_raw.get("channel") or {}, key=key)
        except (KeyError, ValueError, TypeError) as exc:
            raise TelemetryDefError(f"poll_signal {key!r}: {exc}") from exc
        poll_signals.append(
            PollSignalDef(
                key=key,
                protocol=str(p_raw.get("protocol") or "uds").strip().lower(),
                binding=binding,
                codec=codec,
                channel=channel,
            )
        )
    return tuple(poll_signals)


def _parse_variants(raw_variants: object) -> tuple[VariantRule, ...]:
    items = _require_sequence(raw_variants, "variants")
    variants: list[VariantRule] = []
    for v_raw in items:
        if not isinstance(v_raw, Mapping):
            raise TelemetryDefError("each entry in 'variants' must be a mapping")
        if "id" not in v_raw:
            raise TelemetryDefError("variant entry is missing required field 'id'")
        match_raw = v_raw.get("match") or {}
        match_norm: dict[str, tuple[str, ...]] = {
            str(k): (vals,) if isinstance(vals, str) else tuple(str(x) for x in vals)
            for k, vals in match_raw.items()
        }
        ov_raw = v_raw.get("overrides") or {}
        variants.append(
            VariantRule(
                variant_id=str(v_raw["id"]).strip(),
                match=match_norm,
                signal_overrides=dict(ov_raw.get("signals") or {}),
                derived_overrides=dict(ov_raw.get("derived") or {}),
            )
        )
    return tuple(variants)


def _parse_derived(raw_derived: object) -> tuple[DerivedChannelDef, ...]:
    items = _require_sequence(raw_derived, "derived")
    derived: list[DerivedChannelDef] = []
    for d_raw in items:
        if not isinstance(d_raw, Mapping):
            raise TelemetryDefError("each entry in 'derived' must be a mapping")
        if "key" not in d_raw or "formula" not in d_raw:
            raise TelemetryDefError("derived entry requires 'key' and 'formula'")
        key = str(d_raw["key"]).strip()
        try:
            channel = channel_def_from_dict(d_raw.get("channel") or {}, key=key)
        except (KeyError, ValueError, TypeError) as exc:
            raise TelemetryDefError(f"derived channel {key!r}: invalid channel: {exc}") from exc
        derived.append(DerivedChannelDef(key=key, formula=str(d_raw["formula"]), channel=channel))
    return tuple(derived)


def load_telemetry_def(source: Mapping[str, Any] | Path | str) -> TelemetryDef:
    """Parse and validate a ``nulz.telemetry.v1`` document from dict, JSON, or TOML."""
    doc = _load_doc(source)
    schema = str(doc.get("schema") or "").strip()
    if schema != TELEMETRY_DEF_SCHEMA:
        raise TelemetryDefError(
            f"unsupported telemetry schema {schema!r}; expected {TELEMETRY_DEF_SCHEMA!r}"
        )

    def_id = str(doc.get("id") or "custom").strip()
    display_name = str(doc.get("display_name") or def_id).strip()
    transport = str(doc.get("transport") or "can").strip().lower()
    default_order = parse_byte_order(
        doc.get("byte_order") or "big",
        error_cls=TelemetryDefError,
    )
    base_can_id = _parse_int(doc["base_can_id"]) if "base_can_id" in doc else 0x6F0

    tdef = TelemetryDef(
        schema=schema,
        def_id=def_id,
        display_name=display_name,
        transport=transport,
        byte_order=default_order,
        base_can_id=base_can_id,
        wire_identity=_parse_wire_identity(doc.get("wire_identity")),
        control=_parse_control(doc.get("control")),
        frames=_parse_frames(doc.get("frames"), default_order),
        poll_signals=_parse_poll_signals(doc.get("poll_signals"), default_order),
        variants=_parse_variants(doc.get("variants")),
        derived=_parse_derived(doc.get("derived")),
    )

    _validate_telemetry_def(tdef)
    return tdef


__all__ = [
    "load_telemetry_def",
    "resolve_variant",
]
