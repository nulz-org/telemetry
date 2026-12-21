"""Tests for Layer 0: bit extraction, ChannelDef/ChannelLookup, scale_expr, and ValueCodec."""

from __future__ import annotations

import unittest

from nulz_telemetry.bits import extract_bits
from nulz_telemetry.channels import ChannelDef, ChannelLookup, sanitize_alias
from nulz_telemetry.codecs import (
    BitmaskCodec,
    EnumCodec,
    ExprCodec,
    LinearCodec,
    Lut1DCodec,
    PackedCodec,
    codec_from_dict,
    codec_to_dict,
)
from nulz_telemetry.scale_expr import evaluate_scale_expression


class BitExtractionAndCodecTest(unittest.TestCase):
    def test_extract_bits_byte_aligned_msb0_lsb0_and_dbc_motorola(self) -> None:
        payload = bytes([0x15, 0xE0, 0x12, 0x34, 0x56, 0x80, 0x00, 0x00])
        self.assertEqual(extract_bits(payload, offset=0, width=2, byte_order="big"), 5600)
        self.assertEqual(
            extract_bits(
                payload, bit_offset=16, bit_length=12, byte_order="big", bit_numbering="msb0"
            ),
            0x123,
        )
        self.assertEqual(
            extract_bits(
                payload, bit_offset=28, bit_length=12, byte_order="big", bit_numbering="msb0"
            ),
            0x456,
        )
        self.assertEqual(
            extract_bits(
                payload, bit_offset=40, bit_length=10, byte_order="big", bit_numbering="msb0"
            ),
            0x200,
        )
        s16 = (-125).to_bytes(2, "little", signed=True)
        self.assertEqual(
            extract_bits(s16, offset=0, width=2, byte_order="little", signed=True), -125
        )
        self.assertEqual(
            extract_bits(
                s16,
                bit_offset=0,
                bit_length=16,
                byte_order="little",
                bit_numbering="lsb0",
                signed=True,
            ),
            -125,
        )
        mot = (-150).to_bytes(2, "big", signed=True) + bytes(6)
        self.assertEqual(
            extract_bits(
                mot,
                bit_offset=7,
                bit_length=16,
                byte_order="big",
                bit_numbering="dbc_motorola",
                signed=True,
            ),
            -150,
        )
        self.assertIsNone(extract_bits(payload[:4], offset=4, width=2))
        self.assertIsNone(
            extract_bits(payload[:4], bit_offset=32, bit_length=8, bit_numbering="msb0")
        )
        mv = memoryview(payload)
        self.assertEqual(extract_bits(mv, offset=0, width=2, byte_order="big"), 5600)
        self.assertEqual(
            extract_bits(mv, bit_offset=16, bit_length=12, byte_order="big", bit_numbering="msb0"),
            0x123,
        )
        self.assertEqual(
            extract_bits(
                memoryview(s16),
                bit_offset=0,
                bit_length=16,
                byte_order="little",
                bit_numbering="lsb0",
                signed=True,
            ),
            -125,
        )
        self.assertEqual(
            extract_bits(
                memoryview(mot),
                bit_offset=7,
                bit_length=16,
                byte_order="big",
                bit_numbering="dbc_motorola",
                signed=True,
            ),
            -150,
        )
        self.assertIsNone(
            extract_bits(
                memoryview(mot[:1]),
                bit_offset=7,
                bit_length=16,
                byte_order="big",
                bit_numbering="dbc_motorola",
            )
        )
        with self.assertRaises(ValueError):
            codec_from_dict({"kind": "lut_1d", "points": "not-a-sequence"})
        with self.assertRaises(ValueError):
            codec_from_dict({"kind": "packed", "field": "not-a-mapping"})
        with self.assertRaises(ValueError):
            codec_from_dict({"kind": "linear", "valid_range": "12"})

    def test_all_value_codecs_and_roundtrip_serialization(self) -> None:
        lin = LinearCodec(
            factor=0.125, offset=0.0, invalid_raw=frozenset({0xFFFF}), valid_range=(0, 65534)
        )
        lin_val = lin.decode(5600)
        assert lin_val is not None
        self.assertAlmostEqual(lin_val, 700.0)
        self.assertIsNone(lin.decode(0xFFFF))
        self.assertEqual(codec_from_dict(codec_to_dict(lin)), lin)

        expr = ExprCodec(expr="110 - raw", invalid_raw=frozenset({255}))
        expr_val = expr.decode(95)
        assert expr_val is not None
        self.assertAlmostEqual(expr_val, 15.0)
        self.assertIsNone(expr.decode(255))
        with self.assertRaises(ValueError):
            ExprCodec(expr="__import__('os').system('echo')")

        lut = Lut1DCodec(points=((0.0, -40.0), (100.0, 20.0), (200.0, 120.0)), clamp=True)
        for raw_val, expected in ((50, -10.0), (150, 70.0), (250, 120.0)):
            lut_val = lut.decode(raw_val)
            assert lut_val is not None
            self.assertAlmostEqual(lut_val, expected)
        self.assertEqual(codec_from_dict(codec_to_dict(lut)), lut)
        with self.assertRaises(ValueError):
            Lut1DCodec(points=((0.0, 0.0), (10.0, 10.0)), valid_range=(10, 5))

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

        # Format-string traversal and DoS widths must remain literal text
        enum_safe = EnumCodec(
            values=(), default="{raw.__class__.__mro__} / {raw:9999999d} / 0x{raw:02X}"
        )
        self.assertEqual(
            enum_safe.decode(0x2A),
            "{raw.__class__.__mro__} / {raw:9999999d} / 0x2A",
        )

        mask = BitmaskCodec(
            bits=((0, "CYL1"), (1, "CYL2"), (2, "CYL3"), (6, "EXTRA")),
            zero_label="none",
            all_mask=0x07,
            all_label="all",
        )
        self.assertEqual(mask.decode(0), "none")
        self.assertEqual(mask.decode(0x05), "CYL1 | CYL3")
        self.assertEqual(mask.decode(0x07), "all")
        self.assertEqual(mask.decode(0x47), "all | EXTRA")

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


if __name__ == "__main__":
    unittest.main()
