"""Layer 1 facade re-exporting TelemetryDef v1 model, loader, and decoder."""

from __future__ import annotations

from nulz_telemetry.decoder import TelemetryFrameDecoder
from nulz_telemetry.loader import load_telemetry_def, resolve_variant
from nulz_telemetry.model import (
    ControlSpec,
    DerivedChannelDef,
    FrameDef,
    MuxSelectorDef,
    PollSignalDef,
    SignalDef,
    SignalPlacement,
    TELEMETRY_DEF_SCHEMA,
    TelemetryDef,
    TelemetryDefError,
    VariantRule,
    WireIdentitySpec,
    compute_wire_crc16,
    crc16_ccitt_false,
)

__all__ = [
    "ControlSpec",
    "DerivedChannelDef",
    "FrameDef",
    "MuxSelectorDef",
    "PollSignalDef",
    "SignalDef",
    "SignalPlacement",
    "TELEMETRY_DEF_SCHEMA",
    "TelemetryDef",
    "TelemetryDefError",
    "TelemetryFrameDecoder",
    "VariantRule",
    "WireIdentitySpec",
    "compute_wire_crc16",
    "crc16_ccitt_false",
    "load_telemetry_def",
    "resolve_variant",
]
