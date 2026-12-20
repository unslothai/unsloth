# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CI that serves the Studio API in-process must use the fastapi / uvicorn Studio ships, not PyPI's
newest: fastapi 0.165.1 with opentelemetry-api 1.46.0 answers every request with a 500."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANE = ROOT / ".github" / "scripts" / "lane-load-orchestrator.sh"
FRONTEND_CI = ROOT / ".github" / "workflows" / "studio-frontend-ci.yml"
STUDIO_REQS = ROOT / "studio" / "backend" / "requirements" / "studio.txt"


def _install_lines(script: str) -> str:
    return "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))


def test_studio_txt_pins_fastapi_and_uvicorn():
    pins = re.findall(r"^(fastapi|uvicorn)==\S+", STUDIO_REQS.read_text(encoding = "utf-8"), re.M)
    assert {"fastapi", "uvicorn"} <= set(pins), pins


def test_the_lane_installs_fastapi_and_uvicorn_from_studio_txt():
    script = _install_lines(LANE.read_text(encoding = "utf-8"))
    assert "studio/backend/requirements/studio.txt" in script
    assert re.search(
        r"grep -E '\^\(fastapi\|uvicorn\)==' studio/backend/requirements/studio\.txt", script
    )


def test_the_lane_has_no_open_range_for_fastapi_or_uvicorn():
    script = _install_lines(LANE.read_text(encoding = "utf-8"))
    loose = re.findall(r"['\"]?(?:fastapi|uvicorn)\s*(?:>=|<|>|~=)[^'\"\s]*['\"]?", script)
    assert not loose, f"lane installs an open fastapi / uvicorn range: {loose}"


def test_the_frontend_ci_in_process_api_is_held_at_studio_pins():
    text = FRONTEND_CI.read_text(encoding = "utf-8")
    start = text.index("For the pinned chat persistence check's in-process API.")
    install = text[start : text.index("group_pids=()", start)]
    assert "pip install fastapi" in install
    assert "-c <(grep -E '^(fastapi|uvicorn)==' studio/backend/requirements/studio.txt)" in install
