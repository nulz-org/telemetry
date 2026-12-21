"""Bit-level integer extraction for CAN and diagnostic payloads."""

from __future__ import annotations

from typing import Literal

ByteOrder = Literal["big", "little"]
BitNumbering = Literal["msb0", "lsb0", "dbc_motorola"]


def _sign_extend(raw: int, bit_length: int) -> int:
    sign_bit = 1 << (bit_length - 1)
    if raw & sign_bit:
        return raw - (1 << bit_length)
    return raw


def extract_bits(
    data: bytes | bytearray | memoryview,
    *,
    offset: int | None = None,
    width: int | None = None,
    bit_offset: int | None = None,
    bit_length: int | None = None,
    byte_order: ByteOrder = "big",
    bit_numbering: BitNumbering = "msb0",
    signed: bool = False,
) -> int | None:
    """Extract a signed or unsigned integer from a payload byte buffer.

    Supports both byte-aligned descriptors (``offset`` + ``width``) and
    bit-level descriptors (``bit_offset`` + ``bit_length``) under three
    bit-numbering conventions:

    - ``"msb0"``: bit 0 is MSB (bit 7) of byte 0; bit ``8*B + (7 - b)`` is
      bit ``b`` of byte ``B``. Ideal for big-endian packed CAN words/nibbles.
    - ``"lsb0"``: Intel little-endian bit index (bit 0 is LSB of byte 0).
    - ``"dbc_motorola"``: Vector CANdb++ Motorola sawtooth ``@0`` where
      ``bit_offset`` is the MSB position in ``byte*8 + bit_in_byte`` form.
    """
    nbytes = len(data)
    if byte_order not in ("big", "little"):
        raise ValueError(f"unsupported byte_order: {byte_order!r}")
    has_byte = offset is not None or width is not None
    has_bit = bit_offset is not None or bit_length is not None
    if has_byte and has_bit:
        raise ValueError("specify either (offset, width) or (bit_offset, bit_length), not both")
    if has_byte:
        if offset is None or width is None:
            raise ValueError("both offset and width are required for byte-aligned extraction")
        if offset < 0 or width <= 0 or offset + width > nbytes:
            return None
        return int.from_bytes(
            data[offset : offset + width],
            "little" if byte_order == "little" else "big",
            signed=signed,
        )

    if bit_offset is None or bit_length is None:
        raise ValueError("either (offset, width) or (bit_offset, bit_length) is required")
    if bit_numbering == "msb0" and byte_order != "big":
        raise ValueError("bit_numbering='msb0' requires byte_order='big'")
    if bit_numbering == "lsb0" and byte_order != "little":
        raise ValueError("bit_numbering='lsb0' requires byte_order='little'")
    if bit_numbering == "dbc_motorola" and byte_order != "big":
        raise ValueError("bit_numbering='dbc_motorola' requires byte_order='big'")
    if bit_length <= 0 or bit_length > 64 or bit_offset < 0:
        return None

    if bit_length in (8, 16, 24, 32, 64) and (
        (bit_numbering == "msb0" and bit_offset % 8 == 0 and byte_order == "big")
        or (bit_numbering == "lsb0" and bit_offset % 8 == 0 and byte_order == "little")
    ):
        byte_off = bit_offset // 8
        byte_w = bit_length // 8
        if byte_off + byte_w > nbytes:
            return None
        return int.from_bytes(
            data[byte_off : byte_off + byte_w],
            "little" if byte_order == "little" else "big",
            signed=signed,
        )

    if bit_numbering == "lsb0":
        end_bit = bit_offset + bit_length
        if (end_bit + 7) // 8 > nbytes:
            return None
        raw = 0
        for i in range(bit_length):
            pos = bit_offset + i
            bit = (data[pos >> 3] >> (pos & 7)) & 1
            raw |= bit << i
        return _sign_extend(raw, bit_length) if signed else raw

    if bit_numbering == "msb0":
        end_bit = bit_offset + bit_length
        if (end_bit + 7) // 8 > nbytes:
            return None
        raw = 0
        for i in range(bit_length):
            pos = bit_offset + i
            byte_idx = pos >> 3
            bit_in_byte = 7 - (pos & 7)
            bit = (data[byte_idx] >> bit_in_byte) & 1
            raw = (raw << 1) | bit
        return _sign_extend(raw, bit_length) if signed else raw

    if bit_numbering == "dbc_motorola":
        byte_idx = bit_offset // 8
        bit_in_byte = bit_offset % 8
        if byte_idx >= nbytes:
            return None
        raw = 0
        for _ in range(bit_length):
            if byte_idx >= nbytes:
                return None
            bit = (data[byte_idx] >> bit_in_byte) & 1
            raw = (raw << 1) | bit
            if bit_in_byte == 0:
                byte_idx += 1
                bit_in_byte = 7
            else:
                bit_in_byte -= 1
        return _sign_extend(raw, bit_length) if signed else raw

    raise ValueError(f"unsupported bit_numbering: {bit_numbering!r}")


__all__ = [
    "BitNumbering",
    "ByteOrder",
    "extract_bits",
]
