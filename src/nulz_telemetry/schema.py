"""Layer 1 facade re-exporting TelemetryDef v1 model, loader, and decoder."""

from __future__ import annotations

from nulz_telemetry.decoder import TelemetryFrameDecoder
from nulz_telemetry.loader import load_telemetry_def, resolve_variant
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
    crc16_ccitt_false,
)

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
    "TelemetryFrameDecoder",
    "VariantRule",
    "WireIdentitySpec",
    "compute_wire_crc16",
    "crc16_ccitt_false",
    "load_telemetry_def",
    "resolve_variant",
]
