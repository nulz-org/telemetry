# Changelog

All notable changes to `nulz-telemetry` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `AGENTS.md` with engineering verification gates, SemVer rules, and changelog maintenance policy.

## [0.1.2] - 2026-12-26

### Added
- `py.typed` PEP 561 typing marker for downstream type checkers.
- Automated PyPI publishing via OIDC Trusted Publishing in `.github/workflows/release.yml`.
- Strict static analysis and quality gate suite (`ruff`, `ty`, `deptry`, `vulture`, `actionlint`, `shellcheck`, `tombi`, file limits, `pre-commit`, and locked `uv.lock`).

### Fixed
- Widened `DerivedEngine` catalog protocol compatibility and hardened build/test scripts for Python 3.11+ smoke verification.

## [0.1.1] - 2026-12-21

### Changed
- Split monolithic telemetry modules and tests into focused codec, formula, schema, and dynamic watch components.
- Deduplicated dynamic binding parsing and isolated stateful formula evaluation (`StatefulEvalContext`).

## [0.1.0] - 2026-12-21

### Added
- Initial toolkit-free, zero-dependency `nulz-telemetry` package (Layers 0-2):
  - Layer 0 (`nulz_telemetry.codecs`): `ChannelDef`, `STANDARD_SEMANTICS`, bit-level extraction (`msb0`, `lsb0`, `dbc_motorola`), `ChannelLookup`, safe scale expression evaluation, and `ValueCodec` implementations (`LinearCodec`, `ExprCodec`, `Lut1DCodec`, `EnumCodec`, `BitmaskCodec`, `PackedCodec`).
  - Formulas (`nulz_telemetry.formulas`): AST-whitelisted formula compiler, cycle detection, and DAG-ordered `DerivedEngine` with bounded stateful `deriv()` and `ema()`.
  - Layer 1 (`nulz_telemetry.schema`): `TelemetryDef` v1 loader/validator, `wire_identity` CRC-16 scoping, `VariantRule` overrides, and `TelemetryFrameDecoder`.
  - Layer 2 (`nulz_telemetry.dynamic`): `DynamicSignalCatalog`, deterministic `pack_dynamic_groups`, `decode_watch_group_payload`, and `DynamicWatchProvider`/`DynamicWatchRegistry` contracts.

[Unreleased]: https://github.com/nulz-org/telemetry/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/nulz-org/telemetry/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/nulz-org/telemetry/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/nulz-org/telemetry/releases/tag/v0.1.0
