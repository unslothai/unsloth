# SPDX-License-Identifier: AGPL-3.0-only
"""Real pinned PrismML metadata, never production qualification or execution."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import pytest

from utils import llama_runtime_profiles as profiles
from utils.prebuilt import runtime_archive, runtime_catalog, runtime_install


def _candidate():
    path = Path(__file__).parent / "fixtures" / "prismml-windows-vulkan-candidate.review.json"
    evidence = json.loads(path.read_text(encoding = "utf8"))
    assert evidence["status"] == "candidate_only_not_managed_approved"
    catalog = runtime_catalog.parse_catalog(json.dumps(evidence["catalog_manifest_fixture"]))
    return catalog, catalog.distributions[0].releases[0]


def test_prismml_candidate_archive_is_exact_and_managed_gate_stays_closed():
    catalog, release = _candidate()
    artifact = release.artifacts[0]
    assert release.source_revision == "41c86f7d6d0ab27c5d0529958d7ee7aa3091309f"
    assert artifact.asset_id == "792949118"
    assert artifact.sha256 == "fe9bb194abcd7ac9cbaed7e2c35154fa481af5fedd022ecfbf23fc6bb1291009"
    assert len(artifact.files) == 72
    rows = runtime_catalog.catalog_options(
        catalog,
        platform = "windows",
        architecture = "x64",
        accelerators = {"vulkan"},
        device_families = None,
    )
    assert rows[0]["status"] == "awaiting_device_validation"
    bundled = next(
        item
        for item in runtime_catalog.load_bundled_catalog().distributions
        if item.id == "prismml"
    )
    current = next(item for item in bundled.releases if item.key == release.key)
    assert release.qualification.native is None and current.qualification.native is not None
    assert (
        current.artifacts == release.artifacts
        and current.source_revision == release.source_revision
    )
    assert {r.accelerator for r in bundled.releases} == {"vulkan", "hip"}
    # Actual Vulkan --list-devices evidence is a display name, not a delineated
    # gfx token or independently matched physical PCI device. Fail closed.
    with pytest.raises(RuntimeError, match = "matching observed device"):
        runtime_install._require_managed_device_evidence(
            release,
            profiles.ProbeEvidence(
                state = "ready",
                build = 12220,
                device_count = 1,
                device_rows = (("Vulkan0", "AMD Radeon RX 7800 XT (16368 MiB, 15404 MiB free)"),),
            ),
        )


def test_optional_real_prismml_archive_extract_only(tmp_path):
    source = os.environ.get("PRISMML_TEST_ARCHIVE")
    if not source:
        pytest.skip(
            "Set PRISMML_TEST_ARCHIVE to the independently verified official ZIP; never download here"
        )
    _, release = _candidate()
    archive = Path(source).resolve(strict = True)
    artifact = release.artifacts[0]
    with archive.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        assert digest.hexdigest() == artifact.sha256
    studio = tmp_path / "isolated-studio"
    studio.mkdir()
    managed = runtime_install.prepare_managed_root(studio, [])
    job = managed / "staging" / str(uuid.uuid4())
    (job / "archives").mkdir(parents = True)
    shutil.copyfile(archive, job / "archives" / artifact.filename)
    bundle = runtime_archive.extract_reviewed_release(release, job)
    assert runtime_archive.verify_reviewed_bundle(release, bundle) == bundle
    assert (bundle / "llama-server.exe").is_file()
    assert len([path for path in bundle.rglob("*") if path.is_file()]) == 72
    from routes import llama_runtime_profiles

    assert not llama_runtime_profiles.RUNTIME_PROFILES_ENABLED
    assert not llama_runtime_profiles.named_launch_ready()


def test_standalone_hip_worker_hash_rejects_wrong_driver_without_python311(monkeypatch, tmp_path):
    import ctypes
    from types import SimpleNamespace
    from utils.prebuilt import runtime_hip_host_worker as worker

    driver = tmp_path / "amdhip64_7.dll"
    driver.write_bytes(b"synthetic driver")

    def system_directory(buf, size):
        buf.value = str(tmp_path)
        return len(buf.value)

    monkeypatch.setattr(worker, "sys", SimpleNamespace(platform = "win32", argv = ["worker", "0" * 64]))
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32 = SimpleNamespace(GetSystemDirectoryW = system_directory)),
        raising = False,
    )
    monkeypatch.setattr(
        ctypes, "WinDLL", lambda *a, **k: pytest.fail("unverified driver executable"), raising = False
    )
    monkeypatch.delattr(hashlib, "file_digest", raising = False)
    with pytest.raises(RuntimeError, match = "System driver changed"):
        worker.main()


def test_fork_candidate_modules_do_not_evaluate_python310_union_annotations():
    import ast

    backend = Path(__file__).resolve().parents[1]
    paths = {
        "hub/services/models/prismml_browser.py": ("annotate_prismml_browser_response",),
        "utils/prebuilt/prismml_windows_host.py": ("identify_host", "probe_candidate_host"),
    }
    for name, functions in paths.items():
        tree = ast.parse((backend / name).read_text(encoding = "utf8"), feature_version = (3, 9))
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in functions:
                annotations = [
                    a.annotation
                    for a in fn.args.args + fn.args.kwonlyargs
                    if a.annotation is not None
                ]
                if fn.returns is not None:
                    annotations.append(fn.returns)
                assert not any(
                    isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr)
                    for ann in annotations
                    for n in ast.walk(ann)
                ), (name, fn.name)
