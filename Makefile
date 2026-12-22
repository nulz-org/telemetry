SHELL := /bin/sh
.DEFAULT_GOAL := help

UV ?= uv

.PHONY: help lint typecheck check test build hooks-install

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'Targets:' \
		'  help           Show this help.' \
		'  lint           Run ruff, deptry, vulture, file_limits, actionlint, shellcheck, and tombi.' \
		'  typecheck      Run strict ty type checks.' \
		'  check          Run all static analysis checks (lint + typecheck).' \
		'  test           Run pytest suite.' \
		'  build          Build wheel and sdist and run isolated import smoke checks.' \
		'  hooks-install  Install local pre-commit hooks.'

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run deptry .
	$(UV) run vulture
	$(UV) run python scripts/check_file_limits.py
	$(UV) run actionlint -shellcheck shellcheck
	@if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
		git ls-files --cached --others --exclude-standard -- '*.sh' | while IFS= read -r f; do \
			if [ -f "$$f" ]; then \
				$(UV) run shellcheck "$$f" || exit 1; \
			fi; \
		done; \
	fi
	$(UV) run tombi lint --offline --error-on-warnings

typecheck:
	$(UV) run ty check

check: lint typecheck

test:
	$(UV) run pytest

build:
	rm -rf dist
	$(UV) build
	@set -eu; \
	expected_version="$$($(UV) run --no-project python -c 'import pathlib, tomllib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text("utf-8"))["project"]["version"])')"; \
	smoke_code='import os, nulz_telemetry as nt; expected = os.environ["EXPECTED_VERSION"]; assert nt.__version__ == expected, f"{nt.__version__} != {expected}"; assert hasattr(nt, "TelemetryFrameDecoder")'; \
	for art in dist/*.whl dist/*.tar.gz; do \
		test -f "$$art"; \
		EXPECTED_VERSION="$$expected_version" $(UV) run --isolated --no-project --with "$$art" python -c "$$smoke_code"; \
	done

hooks-install:
	$(UV) run pre-commit install
