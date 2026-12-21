SHELL := /bin/sh
.DEFAULT_GOAL := help

UV ?= uv

.PHONY: help lint typecheck check test build

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'Targets:' \
		'  help       Show this help.' \
		'  lint       Run ruff, deptry, vulture, file_limits, actionlint, and shellcheck.' \
		'  typecheck  Run strict ty type checks.' \
		'  check      Run all static analysis checks (lint + typecheck).' \
		'  test       Run pytest suite.' \
		'  build      Build wheel and sdist and run isolated import smoke checks.'

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run deptry .
	$(UV) run vulture
	$(UV) run python scripts/check_file_limits.py
	$(UV) run actionlint -shellcheck shellcheck
	@sh_files="$$(git ls-files --cached --others --exclude-standard '*.sh')"; \
	if [ -n "$$sh_files" ]; then \
		printf '%s\n' "$$sh_files" | xargs $(UV) run shellcheck; \
	fi

typecheck:
	$(UV) run ty check

check: lint typecheck

test:
	$(UV) run pytest

build:
	rm -rf dist
	$(UV) build
	@set -eu; \
	for art in dist/*.whl dist/*.tar.gz; do \
		$(UV) run --isolated --no-project --with "$$art" python -c \
			'import nulz_telemetry as nt; assert nt.__version__; assert hasattr(nt, "TelemetryFrameDecoder")'; \
	done
