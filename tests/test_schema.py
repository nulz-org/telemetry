"""Tests for Layer 1: TelemetryDef v1 loader, wire CRC, variants, and TelemetryFrameDecoder."""

from __future__ import annotations

import unittest
from typing import Any

from nulz_telemetry.decoder import TelemetryFrameDecoder
from nulz_telemetry.loader import load_telemetry_def, resolve_variant
from nulz_telemetry.model import TELEMETRY_DEF_SCHEMA, TelemetryDefError, compute_wire_crc16


class TelemetrySchemaAndDecoderTest(unittest.TestCase):
    def _sample_oem_doc(self) -> dict[str, Any]:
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
                            "channel": {
                                "label": "STFT B1",
                                "group": "Fuel trims",
                                "unit": "%",
                                "semantics": ["stft_b1"],
                            },
                        },
                        {
                            "key": "ltft_b1",
                            "offset": 2,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.00390625, "offset": -100.0},
                            "channel": {
                                "label": "LTFT B1",
                                "group": "Fuel trims",
                                "unit": "%",
                                "semantics": ["ltft_b1"],
                            },
                        },
                        {
                            "key": "af_state_factor",
                            "offset": 4,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.0078125, "offset": 0.0},
                            "channel": {
                                "label": "AF state factor",
                                "group": "Air and fuel",
                                "unit": "",
                            },
                        },
                        {
                            "key": "measured_afr_b1",
                            "offset": 6,
                            "width": 2,
                            "signed": False,
                            "codec": {"kind": "linear", "factor": 0.01, "offset": 0.0},
                            "channel": {
                                "label": "Measured AFR B1",
                                "group": "Air and fuel",
                                "unit": "AFR",
                                "semantics": ["afr_b1"],
                            },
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
                        {
                            "key": "protocol_version",
                            "offset": 0,
                            "width": 1,
                            "signed": False,
                            "channel": {"label": "Protocol version"},
                        },
                        {
                            "key": "schema_crc16",
                            "offset": 2,
                            "width": 2,
                            "signed": False,
                            "channel": {"label": "Schema CRC16"},
                        },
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
                            "codec": {
                                "kind": "linear",
                                "factor": 0.125,
                                "offset": 0.0,
                                "invalid_raw": [65535],
                            },
                            "channel": {
                                "label": "Engine speed",
                                "group": "Engine",
                                "unit": "RPM",
                                "digits": 0,
                                "semantics": ["engine_speed"],
                            },
                        },
                        {
                            "key": "can_actual_torque",
                            "bit_offset": 16,
                            "bit_length": 12,
                            "byte_order": "big",
                            "bit_numbering": "msb0",
                            "signed": False,
                            "codec": {
                                "kind": "linear",
                                "factor": 1.0,
                                "offset": 0.0,
                                "invalid_raw": [4095],
                            },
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
                            "codec": {
                                "kind": "linear",
                                "factor": 0.01,
                                "offset": 0.0,
                                "invalid_raw": [65535],
                            },
                            "channel": {
                                "label": "Vehicle speed",
                                "group": "Vehicle",
                                "unit": "km/h",
                                "semantics": ["vehicle_speed"],
                            },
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
                            "codec": {
                                "kind": "enum",
                                "values": {"8": "P", "32": "D", "128": "M1"},
                                "default": "TRANSITION",
                            },
                            "channel": {
                                "label": "Selector",
                                "group": "Transmission",
                                "kind": "enum",
                            },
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
                    "channel": {
                        "label": "Total fuel trim B1",
                        "group": "Fuel trims",
                        "unit": "%",
                        "semantics": ["total_fuel_trim_b1"],
                    },
                },
                {
                    "key": "target_afr",
                    "formula": "if(af_state_factor > 0.1, 14.7 / af_state_factor, null)",
                    "channel": {
                        "label": "Target AFR",
                        "group": "Air and fuel",
                        "unit": "AFR",
                        "semantics": ["target_afr"],
                    },
                },
                {
                    "key": "lambda_error_b1_pct",
                    "formula": (
                        "if(target_afr > 1.0, "
                        "(measured_afr_b1 - target_afr) / target_afr * 100.0, null)"
                    ),
                    "channel": {"label": "Lambda error B1", "group": "Air and fuel", "unit": "%"},
                },
                {
                    "key": "longitudinal_g",
                    "formula": "ema(deriv(vehicle_speed_kmh, 0.25) / 3.6 / 9.80665, 0.2)",
                    "channel": {
                        "label": "Longitudinal G",
                        "group": "Vehicle dynamics",
                        "unit": "g",
                        "semantics": ["longitudinal_g"],
                    },
                },
            ],
        }

    def test_wire_identity_crc_isolated_from_stock_derived_and_variants(self) -> None:
        doc = self._sample_oem_doc()
        tdef = load_telemetry_def(doc)
        crc1 = compute_wire_crc16(tdef)

        doc2 = self._sample_oem_doc()
        doc2["derived"].append(
            {"key": "rpm_k", "formula": "rpm / 1000.0", "channel": {"label": "kRPM"}}
        )
        doc2["frames"][2]["signals"][0]["channel"]["description"] = "Updated text"
        self.assertEqual(compute_wire_crc16(load_telemetry_def(doc2)), crc1)

        doc["wire_identity"]["expected_crc16"] = f"0x{crc1:04X}"
        self.assertEqual(compute_wire_crc16(load_telemetry_def(doc)), crc1)

        doc_bad = self._sample_oem_doc()
        doc_bad["wire_identity"]["expected_crc16"] = f"0x{(crc1 ^ 1):04X}"
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(doc_bad)

    def test_decoder_wire_stock_derived_stateful_and_variants(self) -> None:
        doc = self._sample_oem_doc()
        crc = compute_wire_crc16(load_telemetry_def(doc))
        doc["wire_identity"]["expected_crc16"] = crc
        locked = load_telemetry_def(doc)

        dec = TelemetryFrameDecoder(locked)
        self.assertEqual(dec.derived_errors, {})

        f8 = bytes([3, 0, (crc >> 8) & 0xFF, crc & 0xFF, 0, 0, 0, 0])
        dec.decode_frame(0x6F8, f8, timestamp=0.05)
        self.assertTrue(dec.schema_verified)
        self.assertEqual(dec.reported_identity, (3, crc))

        f0 = (
            (25600).to_bytes(2, "big")
            + (25600).to_bytes(2, "big")
            + (128).to_bytes(2, "big")
            + (1470).to_bytes(2, "big")
        )
        out = dec.decode_frame(0x6F0, f0, timestamp=0.10)
        assert out is not None
        self.assertAlmostEqual(out["stft_b1"], 0.0, places=6)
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
            vss_raw = round((step * 3.6) * 100)
            res = dec.decode_frame(
                0x280,
                bytes(4) + vss_raw.to_bytes(2, "big"),
                timestamp=step * 0.1,
            )
            assert res is not None
            if "longitudinal_g" in res:
                last_g = res["longitudinal_g"]
        assert last_g is not None
        self.assertAlmostEqual(last_g, expected_g, delta=0.05)

        dec_7at = TelemetryFrameDecoder(
            locked,
            variant_context={"ecu_family": "family_b", "transmission": "7AT"},
        )
        res_7at = dec_7at.decode_frame(0x421, bytes([168]))
        res_base = dec.decode_frame(0x421, bytes([168]))
        assert res_7at is not None
        assert res_base is not None
        self.assertEqual(res_7at["gear"], "M6")
        self.assertEqual(res_base["gear"], "TRANSITION")

    def test_stale_cache_clearing_and_validation_guards(self) -> None:
        doc = {
            "schema": TELEMETRY_DEF_SCHEMA,
            "id": "regression.stale_and_t0",
            "frames": [
                {
                    "id": "f0",
                    "can_id": "0x100",
                    "signals": [
                        {
                            "key": "af_state",
                            "offset": 0,
                            "width": 2,
                            "codec": {"kind": "linear", "factor": 0.01, "invalid_raw": [65535]},
                        },
                        {
                            "key": "afr",
                            "offset": 2,
                            "width": 2,
                            "codec": {"kind": "linear", "factor": 0.01},
                        },
                        {
                            "key": "vss",
                            "offset": 4,
                            "width": 2,
                            "codec": {"kind": "linear", "factor": 0.1},
                        },
                    ],
                }
            ],
            "derived": [
                {"key": "target_afr", "formula": "if(af_state > 0.1, 14.7 / af_state, null)"},
                {
                    "key": "lambda_err",
                    "formula": (
                        "if(target_afr > 1.0, (afr - target_afr) / target_afr * 100.0, null)"
                    ),
                },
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
                "frames": [
                    {
                        "id": "f0",
                        "can_id_offset": 8,
                        "signals": [{"key": "a", "offset": 0, "width": 1}],
                    }
                ],
            }
        )
        with self.assertRaises(TelemetryDefError):
            TelemetryFrameDecoder(tdef_off, base_can_id=0x7FC)

        # Unknown variant override key rejected eagerly
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(
                {
                    "schema": TELEMETRY_DEF_SCHEMA,
                    "id": "variant.typo",
                    "frames": [
                        {
                            "id": "f0",
                            "can_id": "0x180",
                            "signals": [{"key": "rpm", "offset": 0, "width": 2}],
                        }
                    ],
                    "variants": [
                        {
                            "id": "v_typo",
                            "match": {"ecu_family": ["a"]},
                            "overrides": {
                                "signals": {
                                    "engine_rpm": {"codec": {"kind": "linear", "factor": 1.0}}
                                }
                            },
                        }
                    ],
                }
            )

        # Multi-variant deep-merge preserves channel attributes across matched rules
        multi_var = load_telemetry_def(
            {
                "schema": TELEMETRY_DEF_SCHEMA,
                "id": "multi.var",
                "frames": [
                    {
                        "id": "f0",
                        "can_id": "0x100",
                        "signals": [
                            {
                                "key": "boost",
                                "offset": 0,
                                "width": 2,
                                "channel": {"label": "Boost", "unit": "kPa", "digits": 1},
                            }
                        ],
                    }
                ],
                "variants": [
                    {
                        "id": "v1",
                        "match": {"region": ["eu"]},
                        "overrides": {"signals": {"boost": {"channel": {"unit": "bar"}}}},
                    },
                    {
                        "id": "v2",
                        "match": {"trim": ["sport"]},
                        "overrides": {"signals": {"boost": {"channel": {"digits": 3}}}},
                    },
                ],
            }
        )
        ch = (
            resolve_variant(multi_var, {"region": "eu", "trim": "sport"})
            .frames[0]
            .signals[0]
            .channel
        )
        self.assertEqual(ch.unit, "bar")
        self.assertEqual(ch.digits, 3)

        # Non-sequence top-level collections must fail validation instead of silently disappearing
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(
                {
                    "schema": TELEMETRY_DEF_SCHEMA,
                    "id": "bad.frames",
                    "frames": {"id": "f0", "can_id": "0x100", "signals": []},
                }
            )
        with self.assertRaises(TelemetryDefError):
            load_telemetry_def(
                {
                    "schema": TELEMETRY_DEF_SCHEMA,
                    "id": "bad.derived",
                    "frames": [],
                    "derived": "not-a-list",
                }
            )

        # timestamp=None remains supported when derived channels are present
        out_no_ts = dec.decode_frame(
            0x100,
            (100).to_bytes(2, "big") + (1470).to_bytes(2, "big") + (100).to_bytes(2, "big"),
            timestamp=None,
        )
        assert out_no_ts is not None
        self.assertAlmostEqual(out_no_ts["target_afr"], 14.7, places=5)
        self.assertIsNone(out_no_ts["dvss"])


if __name__ == "__main__":
    unittest.main()
