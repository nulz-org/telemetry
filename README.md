# nulz-telemetry

Toolkit-free, zero-dependency Python engine for universal declarative ECU telemetry definitions (`nulz.telemetry.v1`).

## Layers

- **Layer 0 (`nulz_telemetry.codecs`)**: canonical `ChannelDef`, standard `semantics` vocabulary, bit-level extraction (`msb0`, `lsb0`, `dbc_motorola`), `ChannelLookup`, safe `evaluate_scale_expression()`, and the `ValueCodec` family (`LinearCodec`, `ExprCodec`, `Lut1DCodec`, `EnumCodec`, `BitmaskCodec`, `PackedCodec`).
- **Formulas (`nulz_telemetry.formulas`)**: safe AST-whitelisted formula compiler and DAG-ordered `DerivedEngine` supporting `null`, `if()`, and bounded stateful primitives `deriv(x, window_s)` and `ema(x, tau_s)`.
- **Layer 1 (`nulz_telemetry.schema`)**: `TelemetryDef` v1 loader/validator (JSON/TOML/dict), strict `wire_identity` CRC-16 scoping, platform/ROM `VariantRule` overrides, and `TelemetryFrameDecoder` for 11/29-bit static and multiplexed CAN frames.
- **Layer 2 (`nulz_telemetry.dynamic`)**: transport-agnostic `DynamicSignalCatalog`, deterministic group packer (`pack_dynamic_groups`), payload decoder (`decode_watch_group_payload`), and `DynamicWatchProvider` / `DynamicWatchRegistry` contracts.

## Installation

```bash
pip install nulz-telemetry
```

## Development

```bash
uv sync --frozen
make check
make test
make build
```

## Support

`nulz-telemetry` is developed and maintained independently. If it helps your project, you can support ongoing development at [nulz.org/support](https://nulz.org/support/?from=telemetry).
