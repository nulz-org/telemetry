"""Standalone tests for nulz-telemetry (Layers 0-2 and derived formula engine)."""

from __future__ import annotations

import math
import unittest

from nulz_telemetry import (
    BitmaskCodec,
    ChannelDef,
    ChannelLookup,
    DerivedEngine,
    DynamicBinding,
    DynamicSignalCatalog,
    DynamicSignalDef,
    DynamicWatchCapabilities,
    DynamicWatchPlan,
    DynamicWatchRegistry,
    DynamicWatchStatus,
    EnumCodec,
    ExprCodec,
    FormulaError,
    LinearCodec,
    Lut1DCodec,
    PackedCodec,
    TELEMETRY_DEF_SCHEMA,
    TelemetryDefError,
    TelemetryFrameDecoder,
    codec_from_dict,
    codec_to_dict,
    compile_formula,
    compute_wire_crc16,
    decode_watch_group_payload,
    detect_cycle,
    evaluate_compiled,
    evaluate_scale_expression,
    extract_bits,
    load_dynamic_catalog,
    load_telemetry_def,
    pack_dynamic_groups,
    resolve_variant,
    sanitize_alias,
)


class BitExtractionAndCodecTest(unittest.TestCase):
    def test_extract_bits_byte_aligned_msb0_lsb0_and_dbc_motorola(self) -> None:
        payload = bytes([0x15, 0xE0, 0x12, 0x34, 0x56, 0x80, 0x00, 0x00])
        self.assertEqual(extract_bits(payload, offset=0, width=2, byte_order="big"), 5600)
        self.assertEqual(
            extract_bits(payload, bit_offset=16, bit_length=12, byte_order="big", bit_numbering="msb0"),
            0x123,
        )
        self.assertEqual(
            extract_bits(payload, bit_offset=28, bit_length=12, byte_order="big", bit_numbering="msb0"),
            0x456,
        )
        self.assertEqual(
            extract_bits(payload, bit_offset=40, bit_length=10, byte_order="big", bit_numbering="msb0"),
            0x200,
        )
        s16 = (-125).to_bytes(2, "little", signed=True)
        self.assertEqual(extract_bits(s16, offset=0, width=2, byte_order="little", signed=True), -125)
        self.assertEqual(
            extract_bits(s16, bit_offset=0, bit_length=16, byte_order="little", bit_numbering="lsb0", signed=True),
            -125,
        )
        # Motorola big-endian sawtooth signed 16-bit at bit 7 (-150)
        mot = (-150).to_bytes(2, "big", signed=True) + bytes(6)
        self.assertEqual(
            extract_bits(mot, bit_offset=7, bit_length=16, byte_order="big", bit_numbering="dbc_motorola", signed=True),
            -150,
        )
        self.assertIsNone(extract_bits(payload[:4], offset=4, width=2))
        self.assertIsNone(extract_bits(payload[:4], bit_offset=32, bit_length=8, bit_numbering="msb0"))

    def test_all_value_codecs_and_roundtrip_serialization(self) -> None:
        lin = LinearCodec(factor=0.125, offset=0.0, invalid_raw=frozenset({0xFFFF}), valid_range=(0, 65534))
        self.assertAlmostEqual(lin.decode(5600), 700.0)
        self.assertIsNone(lin.decode(0xFFFF))
        self.assertEqual(codec_from_dict(codec_to_dict(lin)), lin)

        expr = ExprCodec(expr="110 - raw", invalid_raw=frozenset({255}))
        self.assertAlmostEqual(expr.decode(95), 15.0)
        self.assertIsNone(expr.decode(255))
        with self.assertRaises(ValueError):
            ExprCodec(expr="__import__('os').system('echo')")

        lut = Lut1DCodec(points=((0.0, -40.0), (100.0, 20.0), (200.0, 120.0)), clamp=True)
        self.assertAlmostEqual(lut.decode(50), -10.0)
        self.assertAlmostEqual(lut.decode(150), 70.0)
        self.assertAlmostEqual(lut.decode(250), 120.0)
        self.assertEqual(codec_from_dict(codec_to_dict(lut)), lut)

        enum_from_list = codec_from_dict(
            {
                "kind": "enum",
                "values": [{"value": 0, "name": "IDLE"}, {"value": 1, "name": "ACTIVE"}],
                "default": "0x{raw:02X}",
            }
        )
        self.assertIsInstance(enum_from_list, EnumCodec)
        self.assertEqual(enum_from_list.decode(1), "ACTIVE")
        self.assertEqual(enum_from_list.decode(0x2A), "0x2A")

        mask = BitmaskCodec(
            bits=((0, "CYL1"), (1, "CYL2"), (2, "CYL3")),
            zero_label="none",
            all_mask=0x07,
            all_label="all",
        )
        self.assertEqual(mask.decode(0), "none")
        self.assertEqual(mask.decode(0x05), "CYL1 | CYL3")
        self.assertEqual(mask.decode(0x07), "all")

        packed = PackedCodec(
            low=0,
            high=5,
            field_codec=LinearCodec(factor=1.0, offset=0.0),
            bits=((6, "ROLLING"), (7, "READY")),
        )
        self.assertEqual(packed.decode(0xC0 | 20), "20 | ROLLING | READY")
        self.assertEqual(packed.decode(15), "15")

    def test_evaluate_scale_expression_and_channel_lookup(self) -> None:
        self.assertAlmostEqual(evaluate_scale_expression("x * 2.5 - 10", 4.0), 0.0)
        self.assertAlmostEqual(evaluate_scale_expression("1 / 128"), 1.0 / 128.0)
        with self.assertRaises(ValueError):
            evaluate_scale_expression("x / 0", 1.0)
        with self.assertRaises(ValueError):
            evaluate_scale_expression("abs(x)", 1.0)

        ch_stock = ChannelDef(
            key="stock_rpm",
            label="Stock RPM",
            alias="srpm",
            logparam="P8",
            semantics=("engine_speed",),
            semantic_priority=100,
        )
        ch_ecu = ChannelDef(
            key="ecu_rpm",
            label="ECU RPM",
            semantics=("engine_speed",),
            semantic_priority=10,
        )
        lookup = ChannelLookup((ch_stock, ch_ecu))
        self.assertEqual(lookup.key_for_semantic("engine_speed"), "ecu_rpm")
        self.assertEqual(lookup.keys_for_semantic("engine_speed"), ("ecu_rpm", "stock_rpm"))
        self.assertEqual(lookup.resolve_key("srpm"), "stock_rpm")
        self.assertEqual(lookup.resolve_key("P8"), "stock_rpm")
        self.assertEqual(lookup.resolve_key("ECU RPM", prefer_exact=True), "ecu_rpm")
        self.assertEqual(sanitize_alias("null"), "null_ch")


class TelemetryDefAndFormulasTest(unittest.TestCase):
    def _sample_oem_doc(self) -> dict:
        return {
            "schema": TELEMETRY_DEF_SCHEMA,
            "id": "oem.can_stream.v3_test",
            "display_name": "OEM High-Rate CAN Stream v3 + Stock Bus",
            "transport": "can",
            "byte_order": "big",
            "base_can_id": "0x6F0",
            "wire_identity": {
                "algorithm": "crc16_ccitt_false",
                "protocol_version": 3,
                "frame_group": "ecu_stream",
            },
            "control": {
                "can_id_offset": "0x0F",
                "commands": {"start": "0100000000004BB0", "stop": "0200000000008550"},
            },
            "frames": [
                {
                    "id": "ecu_0",
                    "group": "ecu_stream",
                    "can_id_offset": 0,
                    "dlc_exact": 8,
                    "rate_div": 1,
                    "phase": 0,
                    "signals": [
                        {
                            "key": "stft_b1",
                            "offset": 0,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.00390625, "offset": -100.0},
                            "channel": {"label": "STFT B1", "group": "Fuel trims", "unit": "%", "semantics": ["stft_b1"]},
                        },
                        {
                            "key": "ltft_b1",
                            "offset": 2,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.00390625, "offset": -100.0},
                            "channel": {"label": "LTFT B1", "group": "Fuel trims", "unit": "%", "semantics": ["ltft_b1"]},
                        },
                        {
                            "key": "af_state_factor",
                            "offset": 4,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.0078125, "offset": 0.0},
                            "channel": {"label": "AF state factor", "group": "Air and fuel", "unit": ""},
                        },
                        {
                            "key": "measured_afr_b1",
                            "offset": 6,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.01, "offset": 0.0},
                            "channel": {"label": "Measured AFR B1", "group": "Air and fuel", "unit": "AFR", "semantics": ["afr_b1"]},
                        },
                    ],
                },
                {
                    "id": "ecu_8",
                    "group": "ecu_stream",
                    "can_id_offset": 8,
                    "dlc_exact": 8,
                    "rate_div": 8,
                    "phase": 7,
                    "signals": [
                        {"key": "protocol_version", "offset": 0, "width": 1, "signed": False, "channel": {"label": "Protocol version"}},
                        {"key": "schema_crc16", "offset": 2, "width": 2, "signed": False, "channel": {"label": "Schema CRC16"}},
                    ],
                },
                {
                    "id": "stock_180",
                    "group": "stock_bus",
                    "can_id": "0x180",
                    "dlc_min": 5,
                    "signals": [
                        {
                            "key": "rpm",
                            "offset": 0,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.125, "offset": 0.0, "invalid_raw": [65535]},
                            "channel": {"label": "Engine speed", "group": "Engine", "unit": "RPM", "digits": 0, "semantics": ["engine_speed"]},
                        },
                        {
                            "key": "can_actual_torque",
                            "bit_offset": 16,
                            "bit_length": 12,
                            "byte_order": "big",
                            "bit_numbering": "msb0",
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 1.0, "offset": 0.0, "invalid_raw": [4095]},
                            "channel": {"label": "CAN actual torque", "group": "Torque"},
                        },
                        {
                            "key": "app_180_pct",
                            "dlc_min": 7,
                            "bit_offset": 40,
                            "bit_length": 10,
                            "byte_order": "big",
                            "bit_numbering": "msb0",
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.125, "offset": 0.0},
                            "channel": {"label": "APP 0x180", "group": "Throttle", "unit": "%"},
                        },
                    ],
                },
                {
                    "id": "stock_280",
                    "group": "stock_bus",
                    "can_id": "0x280",
                    "dlc_min": 6,
                    "signals": [
                        {
                            "key": "vehicle_speed_kmh",
                            "offset": 4,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.01, "offset": 0.0, "invalid_raw": [65535]},
                            "channel": {"label": "Vehicle speed", "group": "Vehicle", "unit": "km/h", "semantics": ["vehicle_speed"]},
                        }
                    ],
                },
                {
                    "id": "stock_421",
                    "group": "stock_bus",
                    "can_id": "0x421",
                    "dlc_min": 1,
                    "signals": [
                        {
                            "key": "gear",
                            "offset": 0,
                            "width": 1,
                            "signed": False,
                            "codec": {"kind": "enum", "values": {"8": "P", "32": "D", "128": "M1"}, "default": "TRANSITION"},
                            "channel": {"label": "Selector", "group": "Transmission", "kind": "enum"},
                        }
                    ],
                },
            ],
            "variants": [
                {
                    "id": "seven_speed_at",
                    "match": {"ecu_family": ["family_b", "family_c"], "transmission": ["7AT"]},
                    "overrides": {
                        "signals": {
                            "gear": {
                                "codec": {
                                    "kind": "enum",
                                    "values": {"8": "P", "32": "D", "168": "M6", "176": "M7"},
                                    "default": "TRANSITION",
                                }
                            }
                        }
                    },
                }
            ],
            "derived": [
                {
                    "key": "total_fuel_trim_b1_pct",
                    "formula": "stft_b1 + ltft_b1",
                    "channel": {"label": "Total fuel trim B1", "group": "Fuel trims", "unit": "%", "semantics": ["total_fuel_trim_b1"]},
                },
                {
                    "key": "target_afr",
                    "formula": "if(af_state_factor > 0.1, 14.7 / af_state_factor, null)",
                    "channel": {"label": "Target AFR", "group": "Air and fuel", "unit": "AFR", "semantics": ["target_afr"]},
                },
                {
                    "key": "lambda_error_b1_pct",
                    "formula": "if(target_afr > 1.0, (measured_afr_b1 - target_afr) / target_afr * 100.0, null)",
                    "channel": {"label": "Lambda error B1", "group": "Air and fuel", "unit": "%"},
                },
                {
                    "key": "longitudinal_g",
                    "formula": "ema(deriv(vehicle_speed_kmh, 0.25) / 3.6 / 9.80665, 0.2)",
                    "channel": {"label": "Longitudinal G", "group": "Vehicle dynamics", "unit": "g", "semantics": ["longitudinal_g"]},
                },
            ],
        }

    def test_wire_identity_crc_isolated_from_stock_derived_and_variants(self) -> None:
        doc = self._sample_oem_doc()
        tdef = load_telemetry_def(doc)
        crc1 = compute_wire_crc16(tdef)

        doc2 = self._sample_oem_doc()
        doc2["derived"].append({"key": "rpm_k", "formula": "rpm / 1000.0", "channel": {"label": "kRPM"}})
        doc2["frames"][2]["signals"][0]["channel"]["description"] = "Updated text"
        tdef2 = load_telemetry_def(doc2)
        self.assertEqual(compute_wire_crc16(tdef2), crc1)

        doc["wire_identity"]["expected_crc16"] = f"0x{crc1:04X}"
        locked = load_telemetry_def(doc)
        self.assertEqual(compute_wire_crc16(locked), crc1)

        doc_bad = self._sample_oem_doc()
        doc_bad["wire_identity"]["expected_crc16"] = f"0x{(crc1 ^ 1):04X}"
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(doc_bad)

    def test_decoder_wire_stock_derived_stateful_and_variants(self) -> None:
        doc = self._sample_oem_doc()
        tdef = load_telemetry_def(doc)
        crc = compute_wire_crc16(tdef)
        doc["wire_identity"]["expected_crc16"] = crc
        locked = load_telemetry_def(doc)

        dec = TelemetryFrameDecoder(locked)
        self.assertEqual(dec.derived_errors, {})

        f8 = bytes([3, 0, (crc >> 8) & 0xFF, crc & 0xFF, 0, 0, 0, 0])
        dec.decode_frame(0x6F8, f8, timestamp=0.05)
        self.assertTrue(dec.schema_verified)
        self.assertEqual(dec.reported_identity, (3, crc))

        f0 = (25600).to_bytes(2, "big") + (25600).to_bytes(2, "big") + (128).to_bytes(2, "big") + (1470).to_bytes(2, "big")
        out = dec.decode_frame(0x6F0, f0, timestamp=0.10)
        assert out is not None
        self.assertAlmostEqual(out["stft_b1"], 0.0, places=6)
        self.assertAlmostEqual(out["ltft_b1"], 0.0, places=6)
        self.assertAlmostEqual(out["total_fuel_trim_b1_pct"], 0.0, places=6)
        self.assertAlmostEqual(out["target_afr"], 14.7, places=4)
        self.assertAlmostEqual(out["lambda_error_b1_pct"], 0.0, places=4)

        f180 = bytes([0x15, 0xE0, 0xFF, 0xF0, 0x00, 0x80, 0x00, 0x00])
        out180 = dec.decode_frame(0x180, f180, timestamp=0.11)
        assert out180 is not None
        self.assertAlmostEqual(out180["rpm"], 700.0)
        self.assertIsNone(out180["can_actual_torque"])
        self.assertAlmostEqual(out180["app_180_pct"], 64.0)

        expected_g = 10.0 / 9.80665
        last_g = None
        for step in range(1, 20):
            t = step * 0.1
            vss_raw = int(round((step * 3.6) * 100))
            f280 = bytes(4) + vss_raw.to_bytes(2, "big")
            res = dec.decode_frame(0x280, f280, timestamp=t)
            assert res is not None
            if "longitudinal_g" in res:
                last_g = res["longitudinal_g"]
        self.assertIsNotNone(last_g)
        self.assertAlmostEqual(last_g, expected_g, delta=0.05)

        dec_7at = TelemetryFrameDecoder(locked, variant_context={"ecu_family": "family_b", "transmission": "7AT"})
        self.assertEqual(dec_7at.decode_frame(0x421, bytes([168]))["gear"], "M6")
        self.assertEqual(dec.decode_frame(0x421, bytes([168]))["gear"], "TRANSITION")

    def test_formula_compile_cycle_detection_and_stale_cache_clearing(self) -> None:
        lookup = ChannelLookup((ChannelDef(key="rpm", label="RPM"),))
        with self.assertRaises(FormulaError):
            compile_formula("deriv(rpm, 0.2)", lookup)
        comp = compile_formula("if(rpm > 0, rpm / 1000.0, null)", lookup)
        self.assertAlmostEqual(evaluate_compiled(comp, {"rpm": 3500}.get), 3.5)
        self.assertIsNone(evaluate_compiled(comp, {"rpm": 0}.get))
        self.assertEqual(detect_cycle("a", ("b",), {"b": ("a",)}), ("a", "b", "a"))

        doc = {
            "schema": TELEMETRY_DEF_SCHEMA,
            "id": "regression.stale_and_t0",
            "frames": [
                {
                    "id": "f0",
                    "can_id": "0x100",
                    "signals": [
                        {"key": "af_state", "offset": 0, "width": 2, "codec": {"kind": "linear", "factor": 0.01, "invalid_raw": [65535]}},
                        {"key": "afr", "offset": 2, "width": 2, "codec": {"kind": "linear", "factor": 0.01}},
                        {"key": "vss", "offset": 4, "width": 2, "codec": {"kind": "linear", "factor": 0.1}},
                    ],
                }
            ],
            "derived": [
                {"key": "target_afr", "formula": "if(af_state > 0.1, 14.7 / af_state, null)"},
                {"key": "lambda_err", "formula": "if(target_afr > 1.0, (afr - target_afr) / target_afr * 100.0, null)"},
                {"key": "dvss", "formula": "deriv(vss, 0.2)"},
            ],
        }
        dec = TelemetryFrameDecoder(load_telemetry_def(doc))
        p0 = (100).to_bytes(2, "big") + (1470).to_bytes(2, "big") + (0).to_bytes(2, "big")
        out0 = dec.decode_frame(0x100, p0, timestamp=0.0)
        assert out0 is not None
        self.assertAlmostEqual(out0["target_afr"], 14.7, places=4)

        p1 = (100).to_bytes(2, "big") + (1470).to_bytes(2, "big") + (100).to_bytes(2, "big")
        out1 = dec.decode_frame(0x100, p1, timestamp=0.1)
        assert out1 is not None
        self.assertAlmostEqual(out1["dvss"], 100.0, places=3)

        p2 = (0).to_bytes(2, "big") + (1470).to_bytes(2, "big") + (100).to_bytes(2, "big")
        out2 = dec.decode_frame(0x100, p2, timestamp=0.2)
        assert out2 is not None
        self.assertIsNone(out2["target_afr"])
        self.assertIsNone(out2["lambda_err"])


class DynamicWatchLayer2Test(unittest.TestCase):
    def test_catalog_packing_decoding_and_registry(self) -> None:
        cat = load_dynamic_catalog(
            {
                "catalog_id": "ecu_family_a_watch",
                "ecu_families": ["family_a"],
                "rom_ids": ["ECU_A"],
                "signals": [
                    {
                        "channel": {"key": "lc_phase", "label": "LC Phase", "group": "Launch", "kind": "enum"},
                        "codec": {"kind": "enum", "values": {"0": "IDLE", "1": "ACTIVE", "2": "COOLDOWN"}},
                        "binding": {"kind": "ram", "address": "0xFFFF5D40", "width": 1},
                    },
                    {
                        "channel": {"key": "lc_target_rpm", "label": "LC Target RPM", "group": "Launch", "unit": "RPM"},
                        "codec": {"kind": "linear", "factor": 12.5, "offset": 0.0},
                        "binding": {"kind": "ram", "address": "0xFFFF5D54", "width": 2},
                    },
                    {
                        "channel": {"key": "event_counter", "label": "Event counter", "group": "Launch"},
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

        class _DummyProvider:
            provider_id = "test.watch"
            display_name = "Test Watch"

            def capabilities(self) -> DynamicWatchCapabilities:
                return caps

            def catalog_for(self, ecu_identity=None) -> DynamicSignalCatalog | None:
                return cat if cat.matches_identity(ecu_identity) else None

            def plan(self, signals, *, divider: int = 1) -> DynamicWatchPlan:
                return pack_dynamic_groups(signals, caps, divider=divider)

            def apply(self, connection, plan: DynamicWatchPlan) -> DynamicWatchStatus:
                del connection
                return DynamicWatchStatus(active=True, generation=plan.generation, group_count=len(plan.groups))

            def clear(self, connection) -> DynamicWatchStatus:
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

    def test_derived_engine_accepts_sequence_of_channel_defs(self) -> None:
        base = (
            ChannelDef(key="a", label="A"),
            ChannelDef(key="b", label="B"),
        )
        eng = DerivedEngine(base, [(ChannelDef(key="c", label="C"), "a + b")])
        self.assertEqual(eng.errors, {})
        self.assertEqual(eng.evaluate_all({"a": 2.0, "b": 3.0}), {"c": 5.0})

    def test_adversarial_hardening_guards(self) -> None:
        # EnumCodec blocks Python format-string traversal and DoS widths
        enum_safe = EnumCodec(values=(), default="{raw.__class__.__mro__} / {raw:9999999d} / 0x{raw:02X}")
        self.assertEqual(
            enum_safe.decode(0x2A),
            "{raw.__class__.__mro__} / {raw:9999999d} / 0x2A",
        )

        # Lut1DCodec rejects inverted valid_range
        with self.assertRaises(ValueError):
            Lut1DCodec(points=((0.0, 0.0), (10.0, 10.0)), valid_range=(10, 5))

        # BitmaskCodec preserves active bits outside all_mask
        mask = BitmaskCodec(
            bits=((0, "CYL1"), (1, "CYL2"), (6, "EXTRA")),
            all_mask=0x03,
            all_label="all",
        )
        self.assertEqual(mask.decode(0x03), "all")
        self.assertEqual(mask.decode(0x43), "all | EXTRA")

        # FrameDef rejects both can_id and can_id_offset; decoder rejects overflowed CAN ID
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(
                {
                    "schema": TELEMETRY_DEF_SCHEMA,
                    "id": "ambiguous.frame",
                    "frames": [{"id": "f0", "can_id": "0x100", "can_id_offset": 0, "signals": []}],
                }
            )
        tdef_off = load_telemetry_def(
            {
                "schema": TELEMETRY_DEF_SCHEMA,
                "id": "offset.frame",
                "frames": [{"id": "f0", "can_id_offset": 8, "signals": [{"key": "a", "offset": 0, "width": 1}]}],
            }
        )
        with self.assertRaises(TelemetryDefError):
            TelemetryFrameDecoder(tdef_off, base_can_id=0x7FC)

        # Unknown variant override key rejected eagerly (prevents silent typos)
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(
                {
                    "schema": TELEMETRY_DEF_SCHEMA,
                    "id": "variant.typo",
                    "frames": [{"id": "f0", "can_id": "0x180", "signals": [{"key": "rpm", "offset": 0, "width": 2}]}],
                    "variants": [
                        {
                            "id": "v_typo",
                            "match": {"ecu_family": ["a"]},
                            "overrides": {"signals": {"engine_rpm": {"codec": {"kind": "linear", "factor": 1.0}}}},
                        }
                    ],
                }
            )

        # DynamicWatchCapabilities / pack_dynamic_groups reject zero divider and negative addresses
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


if __name__ == "__main__":
    unittest.main()
