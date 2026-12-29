# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Managed catalog commands; synthetic catalog data, no transport or probes."""

from contextlib import nullcontext
import pytest

from test_llama_runtime_catalog import _manifest, _parse
from test_llama_runtime_profiles import registry_db, signed_owner, runtime_client


def _command(service, catalog, **kwargs):
    defaults = dict(
        action = "add",
        distribution_id = "sample",
        release_key = "sample-r1-win-x64-vulkan",
        target_id = None,
        expected_revision = 0,
        expected_generation = None,
        label = "Sample",
        retained_id = None,
    )
    defaults.update(kwargs)
    return service.preview(
        "session", catalog, ("windows", "x64", {"vulkan"}, {"gfx1101"}), **defaults
    )


def test_preview_resolves_exact_manifest_and_reserves_only_on_confirmation(
    registry_db, signed_owner
):
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_install as jobs

    catalog = _parse(_manifest())
    service = ManagedRuntimeApprovals()
    preview = _command(service, catalog)
    assert preview["publisher"] == "Sample" and preview["release_key"] == "sample-r1-win-x64-vulkan"
    assert preview["download_bytes"] == 1024 and preview["expanded_bytes"] == 4
    assert jobs._snapshot()[2]["jobs"] == {}
    with pytest.raises(PermissionError):
        service.confirm(
            "other",
            preview["reference"],
            catalog,
            ("windows", "x64", {"vulkan"}, {"gfx1101"}),
            nullcontext,
        )
    job, release = service.confirm(
        "session",
        preview["reference"],
        catalog,
        ("windows", "x64", {"vulkan"}, {"gfx1101"}),
        nullcontext,
    )
    assert release.key == preview["release_key"] and job["phase"] == "confirmed"
    with pytest.raises(RuntimeError, match = "preview"):
        service.confirm(
            "session",
            preview["reference"],
            catalog,
            ("windows", "x64", {"vulkan"}, {"gfx1101"}),
            nullcontext,
        )
    assert len(jobs._snapshot()[2]["jobs"]) == 1


def test_catalog_preview_stale_and_source_only_rejected(registry_db, signed_owner):
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_catalog, runtime_install as jobs

    service = ManagedRuntimeApprovals()
    catalog = _parse(_manifest())
    with pytest.raises(ValueError, match = "release"):
        _command(service, runtime_catalog.load_bundled_catalog(), distribution_id = "prismml")
    preview = _command(service, catalog)
    changed = _manifest()
    changed["version"] = 2
    with pytest.raises(RuntimeError, match = "catalog"):
        service.confirm(
            "session",
            preview["reference"],
            _parse(changed),
            ("windows", "x64", {"vulkan"}, {"gfx1101"}),
            nullcontext,
        )
    assert jobs._snapshot()[2]["jobs"] == {}


def test_preview_host_mismatch_and_expiry(registry_db, signed_owner):
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_install as jobs

    t = [0]
    service = ManagedRuntimeApprovals(clock = lambda: t[0], ttl_seconds = 5)
    catalog = _parse(_manifest())
    with pytest.raises(ValueError, match = "host"):
        service.preview(
            "session",
            catalog,
            ("linux", "x64", {"vulkan"}, None),
            action = "add",
            distribution_id = "sample",
            release_key = "sample-r1-win-x64-vulkan",
            target_id = None,
            expected_revision = 0,
            expected_generation = None,
            label = "Sample",
            retained_id = None,
        )
    preview = _command(service, catalog)
    t[0] = 6
    with pytest.raises(RuntimeError, match = "preview"):
        service.confirm(
            "session",
            preview["reference"],
            catalog,
            ("windows", "x64", {"vulkan"}, {"gfx1101"}),
            nullcontext,
        )
    assert jobs._snapshot()[2]["jobs"] == {}


def test_managed_settings_endpoints_are_owner_only(runtime_client):
    base = "/settings/llama-runtime-installs"
    for headers in ({"x-role": "user"}, {"x-api-key": "1"}):
        assert (
            runtime_client.get("/settings/llama-runtime-catalog", headers = headers).status_code
            == 403
        )
        assert runtime_client.get(base + "/unknown", headers = headers).status_code == 403
        assert (
            runtime_client.post(
                base + "/preview",
                headers = headers,
                json = dict(
                    action = "add",
                    distribution_id = "sample",
                    release_key = "sample-r1-win-x64-vulkan",
                    label = "Sample",
                    expected_revision = 0,
                ),
            ).status_code
            == 403
        )
        assert (
            runtime_client.post(base, headers = headers, json = {"reference": "any"}).status_code == 403
        )
        assert (
            runtime_client.post(
                base + "/unknown/approve", headers = headers, json = {"reference": "any"}
            ).status_code
            == 403
        )
        assert runtime_client.post(base + "/unknown/cancel", headers = headers).status_code == 403


def test_catalog_preview_confirm_and_second_review_are_session_bound(
    runtime_client, monkeypatch, registry_db, tmp_path
):
    from routes import llama_runtime_profiles as routes
    from utils.prebuilt import runtime_commands, runtime_install as jobs

    service = runtime_commands.ManagedRuntimeApprovals()
    monkeypatch.setattr(routes, "_managed_approvals", service)
    monkeypatch.setattr(routes, "_load_managed_catalog", lambda: _parse(_manifest()))
    monkeypatch.setattr(
        routes, "_managed_host", lambda *args, **kwargs: ("windows", "x64", {"vulkan"}, {"gfx1101"})
    )
    calls = []
    monkeypatch.setattr(
        routes, "_dispatch_managed_stage", lambda *args: calls.append(("stage", args))
    )
    monkeypatch.setattr(
        routes, "_dispatch_managed_activation", lambda *args: calls.append(("activate", args))
    )
    monkeypatch.setattr(
        jobs, "prepare_studio_managed_root", lambda: pytest.fail("GET or preview touched storage")
    )
    headers = {"authorization": "Bearer first"}
    other = {"authorization": "Bearer different"}
    base = "/settings/llama-runtime-installs"
    response = runtime_client.get("/settings/llama-runtime-catalog", headers = headers)
    assert response.status_code == 200 and response.json()["catalog_version"] == 1
    assert calls == []
    preview = runtime_client.post(
        base + "/preview",
        headers = headers,
        json = dict(
            action = "add",
            distribution_id = "sample",
            release_key = "sample-r1-win-x64-vulkan",
            label = "Sample",
            expected_revision = 0,
        ),
    )
    assert preview.status_code == 200
    body = {"reference": preview.json()["reference"]}
    assert runtime_client.post(base, headers = other, json = body).status_code == 403
    assert calls == []
    response = runtime_client.post(base, headers = headers, json = body)
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert calls[0][0] == "stage" and len(calls) == 1
    assert runtime_client.post(base, headers = headers, json = body).status_code == 409
    # Fixture supplies a prepared non-executable review; no worker/probe is run.
    stored, _, records = jobs._snapshot()
    record = records["jobs"][job_id]
    synthetic_root = str((tmp_path / "synthetic" / "instance").resolve())
    record.update(
        phase = "awaiting_approval",
        sequence = 5,
        review = dict(
            canonical_root = synthetic_root,
            relative_executable = "bin/llama-server.exe",
            bundle_digest = "a" * 64,
        ),
    )
    jobs._write(stored, records)
    status = runtime_client.get(base + "/" + job_id, headers = headers).json()
    assert status["review"]["canonical_root"] == synthetic_root
    reference = status["approval_reference"]
    assert (
        runtime_client.get(base + "/" + job_id, headers = headers).json()["approval_reference"]
        == reference
    )
    sanitized = runtime_client.get(base + "/" + job_id, headers = other).json()
    assert "review" not in sanitized and "approval_reference" not in sanitized
    assert (
        runtime_client.post(
            base + "/" + job_id + "/approve", headers = other, json = {"reference": reference}
        ).status_code
        == 403
    )
    assert (
        runtime_client.post(
            base + "/" + job_id + "/approve", headers = headers, json = {"reference": "\u2603"}
        ).status_code
        == 409
    )
    assert (
        runtime_client.post(
            base + "/" + job_id + "/approve", headers = headers, json = {"reference": reference}
        ).status_code
        == 200
    )
    assert (
        runtime_client.post(
            base + "/" + job_id + "/approve", headers = headers, json = {"reference": reference}
        ).status_code
        == 409
    )
    assert [call[0] for call in calls] == ["stage", "activate"]
    assert runtime_client.post(base + "/" + job_id + "/cancel", headers = other).status_code == 403
    studio = tmp_path / "studio"
    studio.mkdir()
    root = jobs.prepare_managed_root(studio, [])
    monkeypatch.setattr(jobs, "prepare_studio_recovery_root", lambda: root)
    response = runtime_client.post(base + "/" + job_id + "/cancel", headers = headers)
    assert response.status_code == 200
    assert response.json()["phase"] == "cancelled"


def test_managed_routes_remain_disabled_without_release_gate(runtime_client, monkeypatch):
    from routes import llama_runtime_profiles as routes
    monkeypatch.setattr(routes, "RUNTIME_PROFILES_ENABLED", False)
    assert runtime_client.get("/settings/llama-runtime-catalog").status_code == 404


@pytest.mark.parametrize("locked", [False, True])
def test_confirm_reconciles_expired_reservations_with_worker_lock(
    tmp_path, registry_db, signed_owner, monkeypatch, locked
):
    from datetime import timedelta
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_install as jobs
    from utils.paths import storage_roots

    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setattr(storage_roots, "studio_root", lambda: studio)
    root = jobs.prepare_managed_root(studio, [])
    service = ManagedRuntimeApprovals()
    catalog = _parse(_manifest())
    host = ("windows", "x64", {"vulkan"}, {"gfx1101"})
    old, _ = service.confirm(
        "session", _command(service, catalog)["reference"], catalog, host, nullcontext
    )
    future = jobs._now() + timedelta(hours = 1)
    monkeypatch.setattr(jobs, "_now", lambda: future)
    preview = _command(service, catalog)
    assert jobs.get_job(old["job_id"])["phase"] == "confirmed"
    with pytest.raises(PermissionError):
        service.confirm("other", preview["reference"], catalog, host, nullcontext)
    assert jobs.get_job(old["job_id"])["phase"] == "confirmed"
    if locked:
        with jobs.worker_lock(root, old["job_id"]):
            with pytest.raises(RuntimeError, match = "reserved"):
                service.confirm("session", preview["reference"], catalog, host, nullcontext)
        assert jobs.get_job(old["job_id"])["phase"] == "confirmed"
    else:
        new, _ = service.confirm("session", preview["reference"], catalog, host, nullcontext)
        assert new["job_id"] != old["job_id"]
        assert jobs.get_job(old["job_id"])["recovery"] == "expired"


@pytest.mark.parametrize("locked", [False, True])
def test_confirm_reconciles_stranded_validating_reservation(
    tmp_path, registry_db, signed_owner, monkeypatch, locked
):
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_install as jobs
    from utils.paths import storage_roots

    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setattr(storage_roots, "studio_root", lambda: studio)
    root = jobs.prepare_managed_root(studio, [])
    service = ManagedRuntimeApprovals()
    catalog = _parse(_manifest())
    host = ("windows", "x64", {"vulkan"}, {"gfx1101"})
    old, _ = service.confirm(
        "session", _command(service, catalog)["reference"], catalog, host, nullcontext
    )
    stored, registry, records = jobs._snapshot()
    records["jobs"][old["job_id"]].update(
        phase = "validating",
        sequence = 6,
        review = dict(
            canonical_root = str((tmp_path / "candidate").resolve()),
            relative_executable = "bin/llama-server.exe",
            bundle_digest = "a" * 64,
        ),
    )
    jobs._write(stored, records)
    # Still within the approval window, and this new owner session cannot cancel
    # the old bound request. Only an authenticated mutation may reclaim it.
    assert not jobs._expired(jobs.get_job(old["job_id"]))
    preview = service.preview(
        "replacement",
        catalog,
        host,
        action = "add",
        distribution_id = "sample",
        release_key = "sample-r1-win-x64-vulkan",
        target_id = None,
        expected_revision = 0,
        expected_generation = None,
        label = "Second",
        retained_id = None,
    )
    if locked:
        with jobs.worker_lock(root, old["job_id"]):
            with pytest.raises(RuntimeError, match = "reserved"):
                service.confirm("replacement", preview["reference"], catalog, host, nullcontext)
        assert jobs.get_job(old["job_id"])["phase"] == "validating"
    else:
        replacement, _ = service.confirm(
            "replacement", preview["reference"], catalog, host, nullcontext
        )
        assert replacement["job_id"] != old["job_id"]
        assert jobs.get_job(old["job_id"])["phase"] == "failed"
        assert jobs.get_job(old["job_id"])["recovery"] == "abandoned"
        assert jobs.get_job(old["job_id"])["sequence"] == 7
    assert jobs._snapshot()[1] == registry
