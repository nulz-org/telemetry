# Changelog

All notable changes to `nulz-telemetry` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-26

### Added
- `py.typed` PEP 561 typing marker for downstream type checkers.
- Automated PyPI publishing via OIDC Trusted Publishing in `.github/workflows/release.yml`.

### Fixed
- Widened `DerivedEngine` catalog protocol compatibility and hardened build/test scripts for Python 3.11+ smoke verification.

## [0.1.1] - 2026-12-21

### Changed
- Split monolithic telemetry modules and tests into focused codec, formula, schema, and dynamic watch components.
- Deduplicated dynamic binding parsing and isolated stateful formula evaluation (`StatefulEvalContext`).

## [0.1.0] - 2026-12-21

### Added
- Initial toolkit-free, zero-dependency `nulz-telemetry` package (Layers 0-2): codecs (`ChannelDef`, `ValueCodec` family), AST-whitelisted derived formulas (`DerivedEngine`), `TelemetryDef` v1 schema/decoder, and `DynamicSignalCatalog` / `DynamicWatchProvider` contracts.

[0.1.2]: https://github.com/nulz-org/telemetry/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/nulz-org/telemetry/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/nulz-org/telemetry/releases/tag/v0.1.0
