# nulz-telemetry

## Boundaries

- Zero third-party runtime dependencies (Python 3.11+ standard library only), toolkit-free, vendor- and ECU-agnostic.
- Keep public exports in `src/nulz_telemetry/__init__.py` (`__all__`) and PEP 561 `py.typed` intact.

## Release & SemVer

- Follows SemVer 2.0.0.
- Version bumps update `pyproject.toml`, `src/nulz_telemetry/__init__.py` (`__version__`), `uv.lock`, and `CHANGELOG.md` in the same PR.
- Every PR with user-visible changes updates `CHANGELOG.md` under the target version (`## [X.Y.Z] - YYYY-MM-DD`).
- Releases are cut by pushing tag `vX.Y.Z` on `master` (`.github/workflows/release.yml`).

## Gates & Git

- Run `make check`, `make test`, and `make build` before committing.
- Work on a branch and merge to `master` via PR using Conventional Commits (`type(scope): description`), English only, no AI attribution.
