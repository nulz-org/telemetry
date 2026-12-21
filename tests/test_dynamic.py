"""Tests for Layer 2: DynamicSignalCatalog, planner, decoder, and registry."""

from __future__ import annotations

import unittest

from nulz_telemetry.catalog import (
    DynamicBinding,
    DynamicSignalCatalog,
    DynamicSignalDef,
    load_dynamic_catalog,
)
from nulz_telemetry.channels import ChannelDef
from nulz_telemetry.codecs import LinearCodec
from nulz_telemetry.watch import (
    DynamicWatchCapabilities,
    DynamicWatchPlan,
    DynamicWatchRegistry,
    DynamicWatchStatus,
    decode_watch_group_payload,
    pack_dynamic_groups,
)


class DynamicWatchLayer2Test(unittest.TestCase):
    def test_catalog_packing_decoding_and_registry(self) -> None:
        cat = load_dynamic_catalog(
            {
                "catalog_id": "ecu_family_a_watch",
                "ecu_families": ["family_a"],
                "rom_ids": ["ECU_A"],
                "signals": [
                    {
                        "channel": {
                            "key": "lc_phase",
                            "label": "LC Phase",
                            "group": "Launch",
                            "kind": "enum",
                        },
                        "codec": {
                            "kind": "enum",
                            "values": {"0": "IDLE", "1": "ACTIVE", "2": "COOLDOWN"},
                        },
                        "binding": {"kind": "ram", "address": "0xFFFF5D40", "width": 1},
                    },
                    {
                        "channel": {
                            "key": "lc_target_rpm",
                            "label": "LC Target RPM",
                            "group": "Launch",
                            "unit": "RPM",
                        },
                        "codec": {"kind": "linear", "factor": 12.5, "offset": 0.0},
                        "binding": {"kind": "ram", "address": "0xFFFF5D54", "width": 2},
                    },
                    {
                        "channel": {
                            "key": "event_counter",
                            "label": "Event counter",
                            "group": "Launch",
                        },
                        "codec": {"kind": "linear", "factor": 1.0, "offset": 0.0},
                        "binding": {"kind": "ram", "address": "0xFFFF6108", "width": 4},
                    },
                ],
            }
        )
        self.assertTrue(cat.matches_identity({"rom_id": "ECU_A"}))
        self.assertFalse(cat.matches_identity({"rom_id": "ECU_B", "ecu_family": "family_a"}))

        caps = DynamicWatchCapabilities(
            supported_binding_kinds=frozenset({"ram"}),
            max_groups=4,
            max_bytes_per_group=7,
            max_slots_per_group=7,
            allowed_widths=(1, 2, 4),
            allowed_dividers=(1, 2, 4, 8),
            base_rate_hz=97.65625,
            address_alignment_required=True,
            address_range=(0xFF000000, 0xFFFFFFFF),
        )
        plan = pack_dynamic_groups(cat.signals, caps, divider=1, generation=5)
        self.assertEqual(len(plan.groups), 1)
        self.assertEqual(plan.bytes_used, 7)
        assert plan.estimated_rate_hz is not None
        self.assertAlmostEqual(plan.estimated_rate_hz, 97.65625, places=3)

        raw_payload = (42).to_bytes(4, "big") + (320).to_bytes(2, "big") + bytes([1])
        decoded = decode_watch_group_payload(plan.groups[0], raw_payload)
        self.assertEqual(decoded["watch:event_counter"], 42.0)
        self.assertAlmostEqual(decoded["watch:lc_target_rpm"], 4000.0)
        self.assertEqual(decoded["watch:lc_phase"], "ACTIVE")

        bad_sig = DynamicSignalDef(
            channel=ChannelDef(key="unaligned", label="Bad"),
            codec=LinearCodec(),
            binding=DynamicBinding(kind="ram", address=0xFFFF5D41, width=2),
        )
        with self.assertRaises(ValueError):
            pack_dynamic_groups([bad_sig], caps)

        class _DummyConn:
            pass

        class _DummyProvider:
            provider_id = "test.watch"
            display_name = "Test Watch"

            def capabilities(self) -> DynamicWatchCapabilities:
                return caps

            def catalog_for(self, ecu_identity=None) -> DynamicSignalCatalog | None:
                return cat if cat.matches_identity(ecu_identity) else None

            def plan(self, signals, *, divider: int = 1) -> DynamicWatchPlan:
                return pack_dynamic_groups(signals, caps, divider=divider)

            def apply(self, connection: _DummyConn, plan: DynamicWatchPlan) -> DynamicWatchStatus:
                del connection
                return DynamicWatchStatus(
                    active=True, generation=plan.generation, group_count=len(plan.groups)
                )

            def clear(self, connection: _DummyConn) -> DynamicWatchStatus:
                del connection
                return DynamicWatchStatus(active=False)

            def status(self) -> DynamicWatchStatus:
                return DynamicWatchStatus()

        reg = DynamicWatchRegistry()
        reg.register(_DummyProvider(), replace=False)
        self.assertEqual(len(reg), 1)
        self.assertIsNotNone(reg.get("test.watch"))
        reg.unregister("test.watch")
        self.assertEqual(len(reg), 0)

    def test_bounds_and_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            DynamicBinding(kind="ram", address=-4, width=2)
        with self.assertRaises(ValueError):
            DynamicWatchCapabilities(max_groups=0)
        sig = DynamicSignalDef(
            channel=ChannelDef(key="x", label="X"),
            codec=LinearCodec(),
            binding=DynamicBinding(kind="ram", address=0xFFFF0000, width=2),
        )
        with self.assertRaises(ValueError):
            pack_dynamic_groups([sig], DynamicWatchCapabilities(allowed_dividers=()), divider=0)
        with self.assertRaises(ValueError):
            load_dynamic_catalog({"signals": ["not-a-mapping"]})
        with self.assertRaises(ValueError):
            load_dynamic_catalog({"presets": ["not-a-mapping"]})


if __name__ == "__main__":
    unittest.main()
