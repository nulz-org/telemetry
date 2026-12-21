"""Bit-level integer extraction for CAN and diagnostic payloads."""

from __future__ import annotations

from typing import Literal

ByteOrder = Literal["big", "little"]
BitNumbering = Literal["msb0", "lsb0", "dbc_motorola"]

_MAX_BIT_LENGTH = 64
_BYTE_ALIGNED_BIT_LENGTHS = frozenset({8, 16, 24, 32, 64})
_BITS_PER_BYTE = 8


def parse_byte_order(value: object, *, error_cls: type[Exception] = ValueError) -> ByteOrder:
    text = str(value).strip().lower()
    if text == "big":
        return "big"
    if text == "little":
        return "little"
    raise error_cls(f"unsupported byte_order: {value!r}")


def parse_bit_numbering(
    value: object,
    *,
    error_cls: type[Exception] = ValueError,
) -> BitNumbering:
    text = str(value).strip().lower()
    if text == "msb0":
        return "msb0"
    if text == "lsb0":
        return "lsb0"
    if text == "dbc_motorola":
        return "dbc_motorola"
    raise error_cls(f"unsupported bit_numbering: {value!r}")


def _sign_extend(raw: int, bit_length: int) -> int:
    sign_bit = 1 << (bit_length - 1)
    if raw & sign_bit:
        return raw - (1 << bit_length)
    return raw


def _slice_bytes(
    data: bytes | bytearray | memoryview,
    start: int,
    end: int,
) -> bytes | bytearray:
    if isinstance(data, (bytes, bytearray)):
        return data[start:end]
    return bytes(data[start:end])


def _extract_byte_aligned(
    data: bytes | bytearray | memoryview,
    offset: int | None,
    width: int | None,
    byte_order: ByteOrder,
    *,
    signed: bool,
) -> int | None:
    if offset is None or width is None:
        raise ValueError("both offset and width are required for byte-aligned extraction")
    if offset < 0 or width <= 0 or offset + width > len(data):
        return None
    return int.from_bytes(data[offset : offset + width], byte_order, signed=signed)


def _validate_bit_spec(
    bit_offset: int | None,
    bit_length: int | None,
    byte_order: ByteOrder,
    bit_numbering: BitNumbering,
) -> tuple[int, int]:
    if bit_offset is None or bit_length is None:
        raise ValueError("either (offset, width) or (bit_offset, bit_length) is required")
    if bit_numbering == "msb0" and byte_order != "big":
        raise ValueError("bit_numbering='msb0' requires byte_order='big'")
    if bit_numbering == "lsb0" and byte_order != "little":
        raise ValueError("bit_numbering='lsb0' requires byte_order='little'")
    if bit_numbering == "dbc_motorola" and byte_order != "big":
        raise ValueError("bit_numbering='dbc_motorola' requires byte_order='big'")
    if bit_numbering not in ("msb0", "lsb0", "dbc_motorola"):
        raise ValueError(f"unsupported bit_numbering: {bit_numbering!r}")
    return bit_offset, bit_length


def _extract_lsb0(
    data: bytes | bytearray | memoryview,
    bit_offset: int,
    bit_length: int,
    *,
    signed: bool,
) -> int | None:
    end_byte = (bit_offset + bit_length + 7) // _BITS_PER_BYTE
    if end_byte > len(data):
        return None
    start_byte = bit_offset >> 3
    window = _slice_bytes(data, start_byte, end_byte)
    raw = 0
    for i in range(bit_length):
        pos = bit_offset + i
        bit = (window[(pos >> 3) - start_byte] >> (pos & 7)) & 1
        raw |= bit << i
    return _sign_extend(raw, bit_length) if signed else raw


def _extract_msb0(
    data: bytes | bytearray | memoryview,
    bit_offset: int,
    bit_length: int,
    *,
    signed: bool,
) -> int | None:
    end_byte = (bit_offset + bit_length + 7) // _BITS_PER_BYTE
    if end_byte > len(data):
        return None
    start_byte = bit_offset >> 3
    window = _slice_bytes(data, start_byte, end_byte)
    raw = 0
    for i in range(bit_length):
        pos = bit_offset + i
        byte_idx = (pos >> 3) - start_byte
        bit_in_byte = 7 - (pos & 7)
        bit = (window[byte_idx] >> bit_in_byte) & 1
        raw = (raw << 1) | bit
    return _sign_extend(raw, bit_length) if signed else raw


def _extract_dbc_motorola(
    data: bytes | bytearray | memoryview,
    bit_offset: int,
    bit_length: int,
    *,
    signed: bool,
) -> int | None:
    start_byte = bit_offset // _BITS_PER_BYTE
    bit_in_byte = bit_offset % _BITS_PER_BYTE
    rem_bits = bit_length - (bit_in_byte + 1)
    end_byte = start_byte + 1 + (0 if rem_bits <= 0 else (rem_bits + 7) // _BITS_PER_BYTE)
    if end_byte > len(data):
        return None
    window = _slice_bytes(data, start_byte, end_byte)
    byte_idx = 0
    raw = 0
    for _ in range(bit_length):
        bit = (window[byte_idx] >> bit_in_byte) & 1
        raw = (raw << 1) | bit
        if bit_in_byte == 0:
            byte_idx += 1
            bit_in_byte = 7
        else:
            bit_in_byte -= 1
    return _sign_extend(raw, bit_length) if signed else raw


def extract_bits(  # noqa: PLR0913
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
    if byte_order not in ("big", "little"):
        raise ValueError(f"unsupported byte_order: {byte_order!r}")
    has_byte = offset is not None or width is not None
    has_bit = bit_offset is not None or bit_length is not None
    if has_byte and has_bit:
        raise ValueError("specify either (offset, width) or (bit_offset, bit_length), not both")
    if has_byte:
        return _extract_byte_aligned(data, offset, width, byte_order, signed=signed)

    b_off, b_len = _validate_bit_spec(bit_offset, bit_length, byte_order, bit_numbering)
    if b_len <= 0 or b_len > _MAX_BIT_LENGTH or b_off < 0:
        return None

    if (
        b_len in _BYTE_ALIGNED_BIT_LENGTHS
        and b_off % _BITS_PER_BYTE == 0
        and bit_numbering in ("msb0", "lsb0")
    ):
        return _extract_byte_aligned(
            data,
            b_off // _BITS_PER_BYTE,
            b_len // _BITS_PER_BYTE,
            byte_order,
            signed=signed,
        )

    if bit_numbering == "lsb0":
        return _extract_lsb0(data, b_off, b_len, signed=signed)
    if bit_numbering == "msb0":
        return _extract_msb0(data, b_off, b_len, signed=signed)
    return _extract_dbc_motorola(data, b_off, b_len, signed=signed)


__all__ = [
    "BitNumbering",
    "ByteOrder",
    "extract_bits",
]
