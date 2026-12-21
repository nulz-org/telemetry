"""Layer 2 facade re-exporting dynamic signal catalogs and watch contracts."""

from __future__ import annotations

from nulz_telemetry.catalog import (
    DynamicBinding,
    DynamicBindingKind,
    DynamicSignalCatalog,
    DynamicSignalDef,
    DynamicWatchPreset,
    ReadSafety,
    load_dynamic_catalog,
)
from nulz_telemetry.watch import (
    DynamicWatchCapabilities,
    DynamicWatchPlan,
    DynamicWatchProvider,
    DynamicWatchRegistry,
    DynamicWatchStatus,
    decode_watch_group_payload,
    pack_dynamic_groups,
)

__all__ = [
    "DynamicBinding",
    "DynamicBindingKind",
    "DynamicSignalCatalog",
    "DynamicSignalDef",
    "DynamicWatchCapabilities",
    "DynamicWatchPlan",
    "DynamicWatchPreset",
    "DynamicWatchProvider",
    "DynamicWatchRegistry",
    "DynamicWatchStatus",
    "ReadSafety",
    "decode_watch_group_payload",
    "load_dynamic_catalog",
    "pack_dynamic_groups",
]
