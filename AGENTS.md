# nulz-telemetry - Contributor and Agent Rules

Repository: `nulz-org/telemetry`
Package: **`nulz-telemetry`** (toolkit-free, zero-dependency Python engine for universal declarative ECU telemetry definitions, codecs, derived formulas, and dynamic watch contracts).

---

## Core Architectural Boundaries

1. **Zero Runtime Dependencies & Toolkit-Free Engine**:
   - Keep `dependencies = []` (Python 3.11+ standard library only); never introduce GUI, transport, or third-party runtime dependencies.
   - Remain 100% vendor- and ECU-agnostic across all layers (Layers 0-2: codecs, formulas, schema, dynamic watch).
   - Export all public symbols consistently from `src/nulz_telemetry/__init__.py` (`__all__`) and preserve PEP 561 `py.typed` coverage.

2. **Safe Evaluation & Deterministic Parsing**:
   - Preserve AST-whitelisted formula compilation bounds (`MAX_AST_DEPTH`, `MAX_AST_NODES`, `MAX_FORMULA_LENGTH`, `MAX_POWER_EXPONENT`, `MAX_STATEFUL_HISTORY`) and deterministic CRC-16 wire identity hashing.
   - Validate schema and codec inputs fail-closed with explicit `ValueError` / `TelemetryDefError` / `FormulaError`.

3. **File Size Hygiene**:
   - Respect `[tool.file_limits]` in `pyproject.toml` (`max_lines = 800`, `test_max_lines = 1500`), enforced by `scripts/check_file_limits.py`.

---

## Release & SemVer Policy

- `nulz-telemetry` follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html):
  - While in `0.x`:
    - **MINOR** (`0.Y.0`): Backward-compatible schema/API additions, new codec or formula primitives, or significant behavioral upgrades (and breaking changes only when explicitly documented).
    - **PATCH** (`0.Y.Z`): Bug fixes, validation/typing hardening, refactoring, documentation, and build/CI maintenance.
  - Starting at `1.0.0`:
    - **MAJOR**: Breaking changes to `nulz.telemetry.v1` schema contracts or public Python APIs.
    - **MINOR**: Backward-compatible schema, codec, formula, or dynamic-watch additions.
    - **PATCH**: Backward-compatible bug fixes and maintenance.
- **Single-Version Parity**: Whenever bumping the version, update all three locations in the same commit/PR:
  1. `pyproject.toml` (`[project].version`)
  2. `src/nulz_telemetry/__init__.py` (`__version__`)
  3. `uv.lock` (regenerated via `uv lock`)
- **Mandatory `CHANGELOG.md` Maintenance**:
  - Maintain [`CHANGELOG.md`](CHANGELOG.md) in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
  - Every PR that introduces user-visible features, schema/API changes, bug fixes, or a version bump must update `CHANGELOG.md` in the same PR.
  - Before cutting a release tag `vX.Y.Z`, move release entries from `## [Unreleased]` under `## [X.Y.Z] - YYYY-MM-DD` and update the comparison links at the bottom of `CHANGELOG.md`.
- **Release Flow**:
  - Merge the version-bumped PR (with updated `CHANGELOG.md`) into `master`.
  - Create and push an annotated Git tag `vX.Y.Z` on `master` matching `pyproject.toml` and `__version__`.
  - `.github/workflows/release.yml` validates tag/version parity and `origin/master` ancestry, runs static analysis, cross-platform tests, and wheel/sdist smoke tests, then publishes to PyPI via OIDC Trusted Publishing and creates the GitHub Release.

---

## Required Verification Gates

Run all gates locally before committing; the same checks run in `.github/workflows/ci.yml`:

| Gate | Command | Scope |
| --- | --- | --- |
| Static Analysis | `make check` | `ruff`, `ruff format --check`, `deptry`, `vulture`, `check_file_limits`, `actionlint`, `shellcheck`, `tombi`, strict `ty` |
| Unit Tests | `make test` (`uv run pytest`) | Full codecs, formulas, schema, and dynamic-watch test suite |
| Distribution Smoke Test | `make build` | Builds wheel and sdist and verifies isolated import + `__version__` parity |

---

## Code Style & Git Conventions

- Write all repository code, docstrings, comments, documentation, `CHANGELOG.md` entries, and commit messages in clean, neutral, professional English.
- Never commit or push directly to `master`. Always work on a dedicated feature branch (`feat/...`, `fix/...`, `chore/...`) and merge via a pull request.
- Use Conventional Commits: `type(scope): concise present-tense description` (for example, `fix(formulas): enforce AST depth bound on nested calls`).
- Do not include AI, model, or tool attribution trailers or footers in commits, code, PRs, or documentation.
