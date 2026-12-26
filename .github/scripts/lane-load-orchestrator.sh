#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
set -euo pipefail

venv_dir="${1:-}"

if [ -n "$venv_dir" ]; then
    python3 -m venv "$venv_dir"
    # shellcheck disable=SC1091
    . "$venv_dir/bin/activate"
fi

python -m pip install --upgrade pip
# An open range would test PyPI's latest.
studio_pins="$(grep -E '^(fastapi|uvicorn)==' studio/backend/requirements/studio.txt)"
[ -n "$studio_pins" ] || { echo "no fastapi/uvicorn pins in studio.txt" >&2; exit 1; }
printf '%s\n' "$studio_pins" > "${TMPDIR:-/tmp}/load-orchestrator-pins.txt"
python -m pip install \
    'pytest>=8' \
    'httpx>=0.27,<1' \
    'anyio>=4' \
    -r "${TMPDIR:-/tmp}/load-orchestrator-pins.txt"

python -m pytest -v --tb=short tests/studio/load_freeze/
