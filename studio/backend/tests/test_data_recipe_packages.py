# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Data Recipes installs its packages on first use, with progress, cancel, retry and a clear message."""

import sys
import time
import types

import pytest
from fastapi import HTTPException

from core.data_recipe import packages
from models.data_recipe import McpToolsListRequest, RecipePayload, SeedInspectUploadRequest
from routes.data_recipe import jobs, mcp, seed, validate

RECIPE = {"columns": [{"column_type": "sampler", "name": "a"}]}

DOWNLOADS = """
import sys
for line in ("preparing|", "downloading|duckdb", "downloading|ruff", "downloaded|ruff"):
    print("UNSLOTH_DATA_RECIPES|" + line, flush = True)
"""


@pytest.fixture
def studio(monkeypatch, tmp_path):
    """A new installation: nothing is there until the fake installer writes the file."""
    there = tmp_path / "there"
    manifest = types.ModuleType("studio.install_manifest")
    manifest.data_recipes_missing = lambda: [] if there.exists() else ["duckdb"]
    monkeypatch.setitem(sys.modules, "studio", types.ModuleType("studio"))
    monkeypatch.setitem(sys.modules, "studio.install_manifest", manifest)
    monkeypatch.setattr(packages, "_ready", False)
    monkeypatch.setattr(packages, "_job", {"state": "idle"})

    def installer(code):
        script = tmp_path / "installer.py"
        script.write_text(f"THERE = {str(there)!r}\n{code}", encoding = "utf-8")
        monkeypatch.setattr(packages, "_INSTALLER", script)

    yield types.SimpleNamespace(installer = installer, there = there)
    packages.cancel()
    until(lambda status: status["state"] != "running")


def until(done, seconds = 30):
    deadline = time.monotonic() + seconds
    while not done(status := packages.status()):
        assert time.monotonic() < deadline, status
        time.sleep(0.02)
    return status


def test_every_route_that_needs_them_starts_the_install_and_says_so(studio, monkeypatch):
    started = []
    monkeypatch.setattr(packages, "start", lambda: started.append(1))
    monkeypatch.setattr(
        jobs,
        "get_job_manager",
        lambda: types.SimpleNamespace(get_status = lambda _id: None),
    )
    request = types.SimpleNamespace()
    calls = (
        lambda: validate.validate(RecipePayload(recipe = dict(RECIPE))),
        lambda: jobs.create_job(RecipePayload(recipe = dict(RECIPE)), request, ("user", None)),
        lambda: mcp.list_mcp_tools(McpToolsListRequest(mcp_providers = [])),
        lambda: seed.inspect_seed_upload(
            SeedInspectUploadRequest(block_id = "b", file_ids = ["f"], file_names = ["f.txt"])
        ),
        lambda: jobs.publish_job_dataset(
            request,
            "job",
            jobs.PublishDatasetRequest(
                repo_id = "a/b", description = "d", hf_token = "x", artifact_path = "p"
            ),
            False,
        ),
    )
    for call in calls:
        with pytest.raises(HTTPException) as caught:
            call()
        assert caught.value.status_code == 503
        assert caught.value.detail["code"] == "data_recipes_installing"
        assert "Try again" in caught.value.detail["message"]
        assert int(caught.value.headers["Retry-After"]) > 0
    assert len(started) == len(calls)


def test_the_install_reports_what_it_downloads_and_needs_no_restart(studio):
    studio.installer(
        DOWNLOADS
        + "import pathlib, time\n"
        + "while not pathlib.Path(THERE + '.go').exists(): time.sleep(0.02)\n"
        + "pathlib.Path(THERE).touch()\n"
    )
    assert packages.start()["state"] == "running"
    seen = until(lambda status: status.get("done") == 1)
    assert (seen["phase"], seen["packages"], seen["total"]) == ("downloading", ["duckdb"], 2)
    # A second page or process asks again: still one install.
    assert packages.start()["state"] == "running"
    studio.there.with_name("there.go").touch()
    assert until(lambda status: status["state"] != "running")["state"] == "done"
    packages.require()


@pytest.mark.parametrize(
    "output, reason",
    [
        ("error: Request failed: dns error: failed to lookup address information", "offline"),
        ("error: failed to write: No space left on device (os error 28)", "disk_full"),
        ("error: something else", "failed"),
    ],
)
def test_a_failed_install_says_why_and_the_next_call_tries_again(studio, output, reason):
    studio.installer(f"print({output!r})\nraise SystemExit(2)")
    packages.start()
    assert until(lambda status: status["state"] != "running")["reason"] == reason
    studio.installer("import pathlib; pathlib.Path(THERE).touch()")
    with pytest.raises(HTTPException) as caught:
        packages.require()
    assert packages.REASONS[reason] in caught.value.detail["message"]
    until(lambda status: status["installed"])


def test_cancel_stops_the_installer(studio):
    studio.installer(
        "import time; print('UNSLOTH_DATA_RECIPES|preparing|', flush = True); time.sleep(60)"
    )
    packages.start()
    packages.cancel()
    assert until(lambda status: status["state"] != "running")["state"] == "cancelled"


def test_the_agent_tool_gets_the_tag_and_when_to_ask_again():
    pytest.importorskip("fastmcp")
    from studio_mcp.errors import _describe

    body = {"detail": {"code": packages.PROBLEM, "message": "Data Recipes is installing."}}
    headers = {"retry-after": "10", "x-unsloth-problem": packages.PROBLEM}
    tag, message, _hint = _describe(503, body, headers, frozenset())
    assert tag == packages.PROBLEM
    assert "Data Recipes is installing." in message and "10 s" in message
