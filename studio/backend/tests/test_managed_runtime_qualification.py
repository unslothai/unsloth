# SPDX-License-Identifier: AGPL-3.0-only
"""Structured release evidence; no device utility/model execution in these tests."""

import copy
import pytest
from test_llama_runtime_catalog import _manifest, _release, _parse
from test_llama_runtime_profiles import registry_db, signed_owner
from utils.prebuilt import runtime_catalog as catalog


def structured(backend = "vulkan"):
    manifest = _manifest()
    release = _release(manifest)
    release["accelerator"] = backend
    release["key"] = f"sample-r1-win-x64-{backend}"
    release["qualification"]["native"] = {
        "build": 12220,
        "devices": [
            {
                "vendor_id": "1002",
                "device_id": "747e",
                "family": "gfx1101",
                "backend_driver": "observed-backend-version",
                "ordinal": 0,
                "description": "Synthetic Radeon",
                "dependencies": [
                    {
                        "filename": "example.dll",
                        "version": "1.2.3",
                        "sha256": "d" * 64,
                        "signer": "Synthetic trusted signer",
                    }
                ],
            }
        ],
        "models": [
            {
                "repo": "owner/model",
                "revision": "f" * 40,
                "format": "Q4_K_M",
                "graph": "llama",
                "model": {"filename": "model-Q4_K_M.gguf", "size_bytes": 32, "sha256": "1" * 64},
                "projector": {"filename": "mmproj-Q8_0.gguf", "size_bytes": 8, "sha256": "2" * 64},
                "max_context": 2048,
                "parallel": 1,
                "gpu_layers": 25,
            }
        ],
    }
    return manifest


@pytest.mark.parametrize("backend", ["vulkan", "hip"])
def test_native_claim_is_immutable_and_distinct_by_backend(backend):
    release = _parse(structured(backend)).distributions[0].releases[0]
    assert release.accelerator == backend
    claim = release.qualification.native
    assert claim.build == 12220 and claim.devices[0].device_id == "747e"
    assert claim.devices[0].dependencies[0].sha256 == "d" * 64
    assert claim.models[0].model.sha256 == "1" * 64 and claim.models[0].projector.sha256 == "2" * 64
    assert claim.models[0].gpu_layers == 25


@pytest.mark.parametrize(
    "mutate",
    [
        lambda n: n.update(build = True),
        lambda n: n.update(devices = []),
        lambda n: n["devices"].append(copy.deepcopy(n["devices"][0])),
        lambda n: n["devices"][0].update(vendor_id = "unknown"),
        lambda n: n["devices"][0].update(family = "gfx1200"),
        lambda n: n["devices"][0].update(ordinal = -1),
        lambda n: n["devices"][0]["dependencies"][0].update(filename = "../foreign.dll"),
        lambda n: n["devices"][0]["dependencies"][0].update(sha256 = "0" * 63),
        lambda n: n.update(models = []),
        lambda n: n["models"].append(copy.deepcopy(n["models"][0])),
        lambda n: n["models"][0].update(revision = "main"),
        lambda n: n["models"][0].update(format = "PQ2_0"),
        lambda n: n["models"][0].update(graph = "other"),
        lambda n: n["models"][0]["projector"].update(size_bytes = True),
        lambda n: n["models"][0].update(parallel = 0),
        lambda n: n["models"][0].update(gpu_layers = 0),
    ],
)
def test_native_claim_rejects_incomplete_malformed_or_duplicate(mutate):
    manifest = structured()
    mutate(_release(manifest)["qualification"]["native"])
    with pytest.raises(ValueError, match = "catalog"):
        _parse(manifest)


def test_legacy_family_accelerator_sets_cannot_admit_structured_release():
    manifest = _parse(structured())
    row = catalog.catalog_options(
        manifest,
        platform = "windows",
        architecture = "x64",
        accelerators = {"vulkan"},
        device_families = {"gfx1101"},
    )[0]
    assert row["status"] == "awaiting_device_validation"
    key = manifest.distributions[0].releases[0].key
    for observation, status in (
        ("eligible", "eligible"),
        ("unavailable", "unavailable"),
        ("awaiting_device_validation", "awaiting_device_validation"),
    ):
        rows = catalog.catalog_options(
            manifest,
            platform = "windows",
            architecture = "x64",
            accelerators = {"vulkan"},
            device_families = {"gfx1101"},
            release_host_status = {key: observation},
        )
        assert rows[0]["status"] == status
    with pytest.raises(ValueError):
        catalog.catalog_options(
            manifest,
            platform = "windows",
            architecture = "x64",
            accelerators = {"vulkan"},
            device_families = {"gfx1101"},
            release_host_status = {key: "unknown arbitrary"},
        )


def test_structured_qualification_changes_reservation_not_artifact_identity():
    m = structured()
    r = _parse(m).distributions[0].releases[0]
    _release(m)["qualification"]["native"]["models"][0]["max_context"] = 1024
    changed = _parse(m).distributions[0].releases[0]
    assert catalog.release_content_fingerprint(r) == catalog.release_content_fingerprint(changed)
    assert catalog.release_fingerprint(r, 1) != catalog.release_fingerprint(changed, 1)


def observed(release, **overrides):
    from utils.prebuilt.runtime_host_evidence import DeviceObservation

    claim = release.qualification.native.devices[0]
    fields = dict(
        accelerator = release.accelerator,
        vendor_id = claim.vendor_id,
        device_id = claim.device_id,
        driver = release.qualification.driver,
        backend_driver = claim.backend_driver,
        ordinal = claim.ordinal,
        description = claim.description,
        dependencies = claim.dependencies,
    )
    return DeviceObservation(**{**fields, **overrides})


@pytest.mark.parametrize("backend", ["hip", "vulkan"])
def test_host_observation_matches_only_same_backend_driver_and_device(backend):
    from utils.prebuilt.runtime_host_evidence import HostObservation, match_host

    release = _parse(structured(backend)).distributions[0].releases[0]
    good = observed(release)
    assert match_host(release, HostObservation("windows", "x64", (good,))) == "eligible"
    for different in (
        {"vendor_id": "8086"},
        {"device_id": "1638"},
        {"driver": "other"},
        {"backend_driver": "other"},
        {"ordinal": 1},
        {"description": "CPU fallback"},
        {"dependencies": ()},
    ):
        assert (
            match_host(
                release, HostObservation("windows", "x64", (observed(release, **different),))
            )
            == "unavailable"
        )
    assert match_host(release, HostObservation("windows", "x64", (good, good))) == "unavailable"
    assert match_host(release, HostObservation("linux", "x64", (good,))) == "unavailable"
    assert match_host(release, HostObservation("windows", "arm64", (good,))) == "unavailable"
    assert (
        match_host(release, HostObservation("windows", "x64", None)) == "awaiting_device_validation"
    )
    other = "hip" if backend == "vulkan" else "vulkan"
    assert (
        match_host(
            release, HostObservation("windows", "x64", (observed(release, accelerator = other),))
        )
        == "unavailable"
    )


@pytest.mark.parametrize("backend,ident", [("vulkan", "Vulkan0"), ("hip", "ROCm0")])
def test_verified_package_version_and_runtime_row_must_match_claim(backend, ident):
    from utils.prebuilt.runtime_host_evidence import (
        HostObservation,
        require_version,
        require_device,
    )
    from utils.llama_runtime_profiles import ProbeEvidence

    release = _parse(structured(backend)).distributions[0].releases[0]
    host = HostObservation("windows", "x64", (observed(release),))
    require_version(release, "version: 0.7.0-dev (build 12220, commit aaaaaaaaa)\n", 12220)
    for version, build in (
        ("version: 0.7.0-dev (build 12220, commit bbbbbbbbb)", 12220),
        ("version: 0.7.0-dev (build 12221, commit aaaaaaaaa)", 12221),
        ("version: 0.7.0-dev (build 12220, commit aaa)", 12220),
    ):
        with pytest.raises(RuntimeError):
            require_version(release, version, build)
    good = ProbeEvidence(
        "ready", 12220, 1, ((ident, "Synthetic Radeon (16368 MiB, 10000 MiB free)"),)
    )
    require_device(release, host, good)
    for row in (
        ("CPU", "Synthetic Radeon"),
        (ident, "Different Device"),
        (ident, "Synthetic Radeon unknown"),
    ):
        with pytest.raises(RuntimeError):
            require_device(release, host, ProbeEvidence("ready", 12220, 1, (row,)))
    with pytest.raises(RuntimeError):
        require_device(
            release,
            host,
            ProbeEvidence("ready", 12220, 2, (good.device_rows[0], good.device_rows[0])),
        )
    with pytest.raises(RuntimeError):
        require_device(release, HostObservation("windows", "x64", None), good)


def _os_row(
    bus = 3,
    address = 0,
    device = "747E",
    driver = "32.0.32031.5009",
):
    return {
        "PNPDeviceID": f"PCI\\VEN_1002&DEV_{device}&SUBSYS_00000000\\6&example",
        "DriverVersion": driver,
        "BusNumber": bus,
        "Address": address,
    }


_VULKAN_SUMMARY = """GPU0:
 driverVersion = 2.0.416
 vendorID = 0x1002
 deviceID = 0x747e
 deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
 deviceName = Synthetic Radeon
 driverID = DRIVER_ID_AMD_PROPRIETARY
 driverInfo = 26.12.1 (LLPC)
"""


def test_vulkan_device_identity_is_exact_independent_pci_id_not_display_name():
    from utils.prebuilt.runtime_windows_host import parse_vulkan

    rows = [_os_row(), _os_row(bus = 10, device = "1638", driver = "other")]
    result = parse_vulkan(_VULKAN_SUMMARY, rows, ())
    assert len(result) == 1 and result[0].vendor_id == "1002" and result[0].device_id == "747e"
    assert result[0].backend_driver == "DRIVER_ID_AMD_PROPRIETARY|2.0.416|26.12.1 (LLPC)"
    assert parse_vulkan(_VULKAN_SUMMARY, rows + [_os_row(bus = 4)], ()) is None
    assert parse_vulkan(_VULKAN_SUMMARY.replace("0x747e", "0x9999"), rows, ()) is None
    assert parse_vulkan(_VULKAN_SUMMARY + "GPU1:\n", rows, ()) is None
    assert parse_vulkan(_VULKAN_SUMMARY.replace("DISCRETE_GPU", "CPU"), rows, ()) is None
    assert parse_vulkan(_VULKAN_SUMMARY + "deviceID = 0x747e\n", rows, ()) is None


def test_hip_identity_uses_bus_and_function_not_same_name_or_family_union():
    from utils.prebuilt.runtime_windows_host import parse_hip

    rows = [_os_row(), _os_row(bus = 10, device = "1638", driver = "other")]
    probe = {
        "driver": 71726434,
        "runtime": 71726434,
        "devices": [{"ordinal": 0, "bus": "0000:03:00.0", "name": "Synthetic Radeon"}],
    }
    result = parse_hip(probe, rows, ())
    assert (
        len(result) == 1
        and result[0].device_id == "747e"
        and result[0].backend_driver == "hip-driver:71726434;runtime:71726434"
    )
    assert parse_hip(probe, rows + [_os_row()], ()) is None
    assert (
        parse_hip({**probe, "devices": [{**probe["devices"][0], "bus": "0001:03:00.0"}]}, rows, ())
        is None
    )
    assert (
        parse_hip({**probe, "devices": [{**probe["devices"][0], "bus": "0000:03:00.1"}]}, rows, ())
        is None
    )
    assert parse_hip({**probe, "devices": probe["devices"] * 2}, rows, ()) is None
    assert parse_hip({**probe, "driver": True}, rows, ()) is None
    mismatch = parse_hip(
        {**probe, "devices": [{**probe["devices"][0], "bus": "0000:0a:00.0"}]}, rows, ()
    )
    assert (
        mismatch[0].device_id == "1638"
    )  # matching later fails against reviewed 747e; name never overrides bus.


def test_windows_dependency_names_are_case_insensitive_but_identity_is_exact():
    from dataclasses import replace
    from utils.prebuilt.runtime_host_evidence import HostObservation, match_host

    release = _parse(structured()).distributions[0].releases[0]
    dep = release.qualification.native.devices[0].dependencies[0]
    assert (
        match_host(
            release,
            HostObservation(
                "windows",
                "x64",
                (observed(release, dependencies = (replace(dep, filename = dep.filename.upper()),)),),
            ),
        )
        == "eligible"
    )
    assert (
        match_host(
            release,
            HostObservation(
                "windows",
                "x64",
                (observed(release, dependencies = (replace(dep, sha256 = "a" * 64),)),),
            ),
        )
        == "unavailable"
    )


def test_known_sdk_location_does_not_change_metadata_but_visibility_override_does():
    from utils.prebuilt.runtime_windows_host import has_visibility_override
    assert not has_visibility_override({"HIP_PATH": "C:/SDK", "ROCM_PATH": "C:/SDK"})
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HSA_OVERRIDE_GFX_VERSION",
        "VK_ICD_FILENAMES",
        "GGML_BACKEND_PATH",
    ):
        assert has_visibility_override({name: "something"})


def test_profile_is_current_catalog_bound_and_derived_from_app_root(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_qualification as q, runtime_archive

    manifest = _parse(structured())
    release = manifest.distributions[0].releases[0]
    root = tmp_path / "runtime-profiles"
    path = root / "instances" / "instance"
    path.mkdir(parents = True)
    executable = path / "bin" / "llama-server.exe"
    executable.parent.mkdir()
    executable.touch()
    key = profiles.RuntimeKey("profile", 1, "instance", str(path), "bin/llama-server.exe", "3" * 64)
    entry = dict(kind = "managed", active_instance_id = "instance", approval_generation = 1)
    record = dict(
        source = "owner_approved_managed",
        distribution_id = "sample",
        artifact_digest = catalog.release_fingerprint(release, 1),
        content_digest = catalog.release_content_fingerprint(release),
        catalog_version = 1,
        source_revision = release.source_revision,
        platform = release.platform,
        architecture = release.architecture,
        accelerator = release.accelerator,
        device_families = list(release.device_families),
        reviewed_sequence = release.reviewed_sequence,
        repository = "example/sample",
    )
    instance = dict(
        kind = "managed",
        owning_profile_uuid = "profile",
        canonical_root = str(path),
        approved_relative_exe = key.relative_executable,
        bundle_digest = key.bundle_digest,
        artifact_key_if_managed = release.key,
        validation_record = record,
        last_probe = {"build": 12220},
    )
    registry = {"entries": {"profile": entry}, "instances": {"instance": instance}}
    monkeypatch.setattr(profiles, "get_named_runtime_key", lambda _: key)
    monkeypatch.setattr(profiles, "managed_runtime_root", lambda: root)
    monkeypatch.setattr(profiles, "read_registry", lambda: registry)
    checked = []
    monkeypatch.setattr(
        runtime_archive, "verify_reviewed_bundle", lambda rel, p: checked.append((rel, p))
    )
    monkeypatch.setattr(q, "require_host", lambda rel: None)
    assert q.require_profile("profile", manifest = manifest).release == release and checked == [
        (release, path)
    ]
    # A catalog update unrelated to this exact release preserves its identity.
    bumped = catalog.Catalog(2, manifest.distributions)
    assert q.require_profile("profile", manifest = bumped).key == key
    for target, field, bad in (
        (record, "accelerator", "hip"),
        (record, "artifact_digest", "4" * 64),
        (record, "catalog_version", 2),
        (entry, "approval_generation", 2),
        (instance, "owning_profile_uuid", "other"),
        (instance, "bundle_digest", "5" * 64),
        (instance, "canonical_root", str(tmp_path)),
        (instance, "approved_relative_exe", "other.exe"),
    ):
        old = target[field]
        target[field] = bad
        with pytest.raises(RuntimeError):
            q.require_profile("profile", manifest = manifest)
        target[field] = old
    monkeypatch.setattr(profiles, "managed_runtime_root", lambda: tmp_path / "different")
    with pytest.raises(RuntimeError):
        q.require_profile("profile", manifest = manifest)


def test_exact_model_and_postplacement_argv_environment_are_verified(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    import hashlib
    from utils.prebuilt import runtime_qualification as q

    release = _parse(structured()).distributions[0].releases[0]
    claim = release.qualification.native.models[0]
    model = tmp_path / "arbitrary-owner-path.gguf"
    model.write_bytes(b"exact model")
    projector = tmp_path / "different-cache-location.gguf"
    projector.write_bytes(b"exact projector")
    bad = tmp_path / "smaller.gguf"
    bad.write_bytes(b"bad")

    def blob(path):
        return catalog.ModelBlob(
            path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()
        )

    claim = replace(claim, model = blob(model), projector = blob(projector))
    release = replace(
        release,
        qualification = replace(
            release.qualification, native = replace(release.qualification.native, models = (claim,))
        ),
    )
    intent = SimpleNamespace(
        gguf_path = str(model),
        mmproj_path = str(projector),
        disable_vision = False,
        n_ctx = 2048,
        n_parallel = 1,
        gpu_layers = 25,
        gpu_ids = (0,),
        gpu_ids_are_vulkan_ordinals = True,
        expected_gpu_index_kind = "vulkan",
        tensor_split = None,
        extra_args = None,
        speculative_type = "off",
    )
    assert q.require_model(release, intent) == claim
    text = SimpleNamespace(**{**vars(intent), "disable_vision": True})
    argv = [
        "llama-server.exe",
        "-m",
        str(model),
        "--gpu-layers",
        "25",
        "--device",
        "Vulkan0",
        "-c",
        "2048",
        "--parallel",
        "1",
    ]
    q.require_spawn(release, claim, intent, [*argv, "--mmproj", str(projector)], {})
    q.require_spawn(release, claim, text, [*argv, "--no-mmproj-auto"], {})
    for changed in (
        {"n_ctx": 4096},
        {"n_parallel": 2},
        {"gpu_layers": 0},
        {"gpu_layers": 5},
        {"mmproj_path": str(bad)},
        {"gguf_path": str(bad)},
        {"speculative_type": "mtp"},
        {"extra_args": ("--device", "none")},
        {"gpu_ids": (1,)},
        {"cpu_fallback": True},
    ):
        with pytest.raises(RuntimeError):
            q.require_model(release, SimpleNamespace(**{**vars(intent), **changed}))
    for args in (
        [*argv, "--mmproj", str(bad)],
        [*argv, "--mmproj", str(projector), "--mmproj-auto"],
        [*argv, "--mmproj", str(projector), "--mmproj-url", "https://example.invalid/proj"],
        [*argv, "--mmproj", str(projector), "--mmproj", str(projector)],
        argv,
    ):
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, args, {})
    for key in (
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_MMPROJ_URL",
        "LLAMA_ARG_MODEL",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_N_GPU_LAYERS",
    ):
        with pytest.raises(RuntimeError):
            q.require_spawn(
                release, claim, intent, [*argv, "--mmproj", str(projector)], {key: "override"}
            )
    hip = replace(release, accelerator = "hip")
    hip_auto = SimpleNamespace(
        **{
            **vars(intent),
            "gpu_ids": None,
            "gpu_ids_are_vulkan_ordinals": False,
            "expected_gpu_index_kind": None,
        }
    )
    assert q.require_model(hip, hip_auto) == claim
    with pytest.raises(RuntimeError):
        q.require_model(hip, intent)
    q.require_spawn(
        hip,
        claim,
        hip_auto,
        [
            "llama-server.exe",
            "-m",
            str(model),
            "--gpu-layers",
            "25",
            "--device",
            "ROCm0",
            "-c",
            "2048",
            "--parallel",
            "1",
            "--mmproj",
            str(projector),
        ],
        {},
    )
    for bad in (
        [*argv, "--mmproj", str(projector), "--ctx-size", "4096"],
        [*argv, "--mmproj", str(projector), "--parallel", "2"],
        [*argv, "--mmproj", str(projector), "--mmproj-device", "CPU"],
    ):
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, bad, {})
    for env in ({"MTMD_BACKEND_DEVICE": "CPU"}, {"LLAMA_ARG_MMPROJ_OFFLOAD": "0"}):
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, [*argv, "--mmproj", str(projector)], env)
    model.write_bytes(b"not exact")
    with pytest.raises(RuntimeError):
        q.require_spawn(release, claim, intent, [*argv, "--mmproj", str(projector)], {})


def test_structured_second_approval_requires_fresh_eligible_host(
    registry_db, signed_owner, tmp_path
):
    from contextlib import nullcontext
    from utils.prebuilt.runtime_commands import ManagedRuntimeApprovals
    from utils.prebuilt import runtime_install as jobs
    from utils.prebuilt.runtime_host_evidence import HostContext

    manifest = _parse(structured())
    release = manifest.distributions[0].releases[0]
    service = ManagedRuntimeApprovals()
    unknown = HostContext("windows", "x64", ((release.key, "awaiting_device_validation"),))
    eligible = HostContext("windows", "x64", ((release.key, "eligible"),))
    preview = service.preview(
        "session",
        manifest,
        unknown,
        action = "add",
        distribution_id = "sample",
        release_key = release.key,
        target_id = None,
        expected_revision = 0,
        expected_generation = None,
        label = "Sample",
        retained_id = None,
    )
    assert preview["status"] == "awaiting_device_validation"
    job, _ = service.confirm("session", preview["reference"], manifest, unknown, nullcontext)
    stored, _, records = jobs._snapshot()
    record = records["jobs"][job["job_id"]]
    record.update(
        phase = "awaiting_approval",
        sequence = 5,
        review = dict(
            canonical_root = str(tmp_path / "synthetic"),
            relative_executable = "bin/llama-server.exe",
            bundle_digest = "a" * 64,
        ),
    )
    jobs._write(stored, records)
    ref = service.status("session", job["job_id"])["approval_reference"]
    with pytest.raises(RuntimeError, match = "host"):
        service.consume_second("session", job["job_id"], ref, manifest, unknown, nullcontext)
    # Unknown proof does not consume the owner's one-time second confirmation.
    actual, selected, digest = service.consume_second(
        "session", job["job_id"], ref, manifest, eligible, nullcontext
    )
    assert selected == release and digest == "a" * 64


def test_catalog_context_read_is_nonprobing_and_release_specific(monkeypatch):
    from utils.prebuilt import runtime_host_evidence as hosts, runtime_windows_host

    manifest = _parse(structured())
    r = manifest.distributions[0].releases[0]
    monkeypatch.setattr(hosts, "platform_tuple", lambda: ("windows", "x64"))
    monkeypatch.setattr(hosts, "_status_cache", {})
    calls = []
    monkeypatch.setattr(
        runtime_windows_host,
        "observe_release",
        lambda release: (
            calls.append(release.key),
            hosts.HostObservation("windows", "x64", (observed(release),)),
        )[1],
    )
    first = hosts.catalog_context(manifest, fresh = False)
    assert dict(first.statuses)[r.key] == "awaiting_device_validation" and not calls
    fresh = hosts.catalog_context(manifest, fresh = True)
    assert dict(fresh.statuses)[r.key] == "eligible" and calls == [r.key]
    cached = hosts.catalog_context(manifest, fresh = False)
    assert cached == fresh and calls == [r.key]
    changed = catalog.Catalog(manifest.version + 1, manifest.distributions)
    assert (
        dict(hosts.catalog_context(changed, fresh = False).statuses)[r.key]
        == "awaiting_device_validation"
    )


def test_qualified_loader_environment_does_not_leak_foreign_sdk_or_modify_stock(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import os
    from utils.prebuilt import runtime_qualification as q, runtime_windows_host as win

    system = tmp_path / "System32"
    system.mkdir()
    bundle = tmp_path / "approved"
    bundle.mkdir()
    monkeypatch.setattr(win, "_system_directory", lambda: system)
    runtime = SimpleNamespace(library_dir = str(bundle))
    release = _parse(structured()).distributions[0].releases[0]
    original = {
        "PATH": str(tmp_path / "foreign"),
        "HIP_PATH": str(tmp_path / "sdk"),
        "ROCM_PATH": str(tmp_path / "sdk"),
        "HOME": "account-home",
        "LLAMA_ARG_MMPROJ": "must-reject-at-final-guard",
    }
    result = q.restrict_loader_environment(runtime, release, original)
    assert result["PATH"] == str(bundle) + os.pathsep + str(system)
    assert result["VK_LOADER_LAYERS_DISABLE"] == "~implicit~"
    assert (
        result["HOME"] == "account-home"
        and result["LLAMA_ARG_MMPROJ"] == original["LLAMA_ARG_MMPROJ"]
    )
    assert "HIP_PATH" not in result and "ROCM_PATH" not in result and "HIP_PATH" in original
    for key in ("VK_ICD_FILENAMES", "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION"):
        with pytest.raises(RuntimeError):
            q.restrict_loader_environment(runtime, release, {**original, key: "override"})
    hip = _parse(structured("hip")).distributions[0].releases[0]
    assert "VK_LOADER_LAYERS_DISABLE" not in q.restrict_loader_environment(runtime, hip, original)


def test_cached_browser_profile_ids_require_same_reviewed_repo_snapshot_and_bytes(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from types import SimpleNamespace
    import hashlib
    from utils.prebuilt import runtime_qualification as q

    manifest = _parse(structured())
    release = manifest.distributions[0].releases[0]
    claim = release.qualification.native.models[0]
    cache = tmp_path / "models--owner--model"
    snapshot = cache / "snapshots" / claim.revision
    snapshot.mkdir(parents = True)
    model = snapshot / claim.model.filename
    model.write_bytes(b"exact model")
    proj = snapshot / claim.projector.filename
    proj.write_bytes(b"exact projector")

    def blob(path):
        return catalog.ModelBlob(
            path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()
        )

    claim = replace(claim, model = blob(model), projector = blob(proj))
    release = replace(
        release,
        qualification = replace(
            release.qualification, native = replace(release.qualification.native, models = (claim,))
        ),
    )
    manifest = replace(
        manifest, distributions = (replace(manifest.distributions[0], releases = (release,)),)
    )
    monkeypatch.setattr(
        q.profiles,
        "read_registry",
        lambda: {
            "entries": {
                "exact": {"kind": "managed"},
                "local": {"kind": "local"},
                "wrong": {"kind": "managed"},
            }
        },
    )

    def profile(pid, **kwargs):
        if pid == "wrong":
            raise RuntimeError("unqualified")
        assert pid == "exact" and kwargs["verify_bytes"] is False and kwargs["fresh_host"] is False
        return SimpleNamespace(release = release)

    monkeypatch.setattr(q, "require_profile", profile)
    # Host filtering is part of the contract; isolate the platform and evidence cache.
    monkeypatch.setattr(q.host_evidence, "_status_cache", {})
    monkeypatch.setattr(q.host_evidence, "platform_tuple", lambda: ("linux", "x64"))
    assert (
        q.qualified_cached_profile_ids(
            claim.repo, claim.model.filename, claim.model.size_bytes, str(cache), manifest = manifest
        )
        == []
    )
    monkeypatch.setattr(q.host_evidence, "platform_tuple", lambda: ("windows", "x64"))
    assert q.qualified_cached_profile_ids(
        claim.repo, claim.model.filename, claim.model.size_bytes, str(cache), manifest = manifest
    ) == ["exact"]
    assert (
        q.qualified_cached_profile_ids(
            "different/repo",
            claim.model.filename,
            claim.model.size_bytes,
            str(cache),
            manifest = manifest,
        )
        == []
    )
    assert (
        q.qualified_cached_profile_ids(
            claim.repo, claim.model.filename, claim.model.size_bytes, None, manifest = manifest
        )
        == []
    )
    proj.write_bytes(b"not reviewed")
    assert (
        q.qualified_cached_profile_ids(
            claim.repo, claim.model.filename, claim.model.size_bytes, str(cache), manifest = manifest
        )
        == []
    )


def test_runtime_options_block_unqualified_local_profiles_when_named_launch_ready(monkeypatch):
    from routes import llama_runtime_profiles as route
    from utils.prebuilt import runtime_qualification as q

    monkeypatch.setattr(route, "named_launch_ready", lambda: True)
    monkeypatch.setattr(route.stock_paths, "_environment_override", lambda: (None, False))

    def qualify(pid, **kwargs):
        if pid != "approved":
            raise RuntimeError("Not qualified")

    monkeypatch.setattr(q, "require_profile", qualify)
    registry = {
        "entries": {
            "approved": {
                "active_instance_id": "i1",
                "label": "PrismML HIP",
                "kind": "managed",
                "approval_generation": 1,
            },
            "local": {
                "active_instance_id": "i2",
                "label": "Other local",
                "kind": "local",
                "approval_generation": 1,
            },
        },
        "instances": {
            "i1": {"last_probe": {"build": 12220}},
            "i2": {"last_probe": {"build": 12220}},
        },
    }
    options = route._profile_options(registry)
    assert [(x["id"], x["availability"]) for x in options] == [
        ("default", "default"),
        ("approved", "registered"),
        ("local", "blocked"),
    ]


@pytest.mark.parametrize("backend", ["vulkan", "hip"])
def test_qualified_auto_spawn_rejects_remote_rpc_before_and_after_device_binding(
    tmp_path, monkeypatch, backend
):
    from dataclasses import replace
    from types import SimpleNamespace
    import hashlib
    from utils.prebuilt import runtime_qualification as q, runtime_windows_host as win

    release = _parse(structured(backend)).distributions[0].releases[0]
    claim = release.qualification.native.models[0]
    device = release.qualification.native.devices[0]
    model = tmp_path / "model.gguf"
    model.write_bytes(b"exact model")
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"exact projector")

    def blob(path):
        return catalog.ModelBlob(
            path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()
        )

    claim = replace(claim, model = blob(model), projector = blob(projector))
    release = replace(
        release,
        qualification = replace(
            release.qualification, native = replace(release.qualification.native, models = (claim,))
        ),
    )
    intent = SimpleNamespace(
        gguf_path = str(model),
        mmproj_path = str(projector),
        disable_vision = False,
        n_ctx = 2048,
        n_parallel = 1,
        gpu_layers = 25,
        gpu_ids = None,
        gpu_ids_are_vulkan_ordinals = False,
        expected_gpu_index_kind = None,
        tensor_split = None,
        extra_args = None,
        speculative_type = "off",
    )
    system = tmp_path / "System32"
    system.mkdir()
    bundle = tmp_path / "approved"
    bundle.mkdir()
    monkeypatch.setattr(win, "_system_directory", lambda: system)
    runtime = SimpleNamespace(library_dir = str(bundle))
    argv = [
        "llama-server.exe",
        "-m",
        str(model),
        "--gpu-layers",
        "25",
        "-c",
        "2048",
        "--parallel",
        "1",
        "--mmproj",
        str(projector),
    ]
    assert q.require_model(release, intent, device) == claim
    prepared, env = q.prepare_managed_spawn(runtime, release, device, argv, {})
    assert prepared[-2:] == ["--device", "Vulkan0" if backend == "vulkan" else "ROCm0"]
    q.require_spawn(release, claim, intent, prepared, env, device)
    for key in ("LLAMA_ARG_RPC", "llama_arg_rpc", "GGML_RPC_SERVERS", "LLAMA_ARG_RPC_SERVERS"):
        inherited = {key: "127.0.0.1:50052"}
        # The independent selected-runtime capability probe also uses this loader guard.
        with pytest.raises(RuntimeError):
            q.restrict_loader_environment(runtime, release, inherited)
        with pytest.raises(RuntimeError):
            q.prepare_managed_spawn(runtime, release, device, argv, inherited)
        # Recheck just before Popen even if a later planner/environment rewrite introduces RPC.
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, prepared, {**env, **inherited}, device)
    for extra in (
        ["--rpc", "127.0.0.1:50052"],
        ["--rpc=127.0.0.1:50052"],
        ["--rpc-server", "127.0.0.1:50052"],
    ):
        with pytest.raises(RuntimeError):
            q.prepare_managed_spawn(runtime, release, device, [*argv, *extra], {})
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, [*prepared, *extra], env, device)


@pytest.mark.parametrize("backend", ["vulkan", "hip"])
@pytest.mark.parametrize("explicit_device", [False, True])
@pytest.mark.parametrize("override_kind", ["kernel-only", "tensor-only"])
def test_qualified_spawn_rejects_external_kernel_paths_and_tensor_placement(
    tmp_path, monkeypatch, backend, explicit_device, override_kind
):
    from dataclasses import replace
    from types import SimpleNamespace
    import hashlib
    from utils.prebuilt import runtime_qualification as q, runtime_windows_host as win

    release = _parse(structured(backend)).distributions[0].releases[0]
    claim = release.qualification.native.models[0]
    device = release.qualification.native.devices[0]
    model = tmp_path / "model.gguf"
    model.write_bytes(b"exact model")
    projector = tmp_path / "projector.gguf"
    projector.write_bytes(b"exact projector")

    def blob(path):
        return catalog.ModelBlob(
            path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()
        )

    claim = replace(claim, model = blob(model), projector = blob(projector))
    release = replace(
        release,
        qualification = replace(
            release.qualification, native = replace(release.qualification.native, models = (claim,))
        ),
    )
    # HIP's qualified device remains Auto-only in the request contract; explicit
    # device here represents a manual effective planner argv, not a physical pin.
    pin = (0,) if explicit_device and backend == "vulkan" else None
    intent = SimpleNamespace(
        gguf_path = str(model),
        mmproj_path = str(projector),
        disable_vision = False,
        n_ctx = 2048,
        n_parallel = 1,
        gpu_layers = 25,
        gpu_ids = pin,
        gpu_ids_are_vulkan_ordinals = bool(pin),
        expected_gpu_index_kind = "vulkan" if pin else None,
        tensor_split = None,
        extra_args = None,
        speculative_type = "off",
    )
    system = tmp_path / "System32"
    system.mkdir()
    bundle = tmp_path / "approved"
    bundle.mkdir()
    monkeypatch.setattr(win, "_system_directory", lambda: system)
    runtime = SimpleNamespace(library_dir = str(bundle))
    argv = [
        "llama-server.exe",
        "-m",
        str(model),
        "--gpu-layers",
        "25",
        "-c",
        "2048",
        "--parallel",
        "1",
        "--mmproj",
        str(projector),
    ]
    native = "Vulkan0" if backend == "vulkan" else "ROCm0"
    if explicit_device:
        argv.extend(["--device", native])
    assert q.require_model(release, intent, device) == claim
    prepared, env = q.prepare_managed_spawn(runtime, release, device, argv, {})
    assert prepared[-2:] == ["--device", native]
    q.require_spawn(release, claim, intent, prepared, env, device)
    kernel_paths = (
        "ROCBLAS_TENSILE_LIBPATH",
        "rocblas_tensile_libpath",
        "HIPBLASLT_TENSILE_LIBPATH",
        "HIPBLASLT_EXT_OP_LIBRARY_PATH",
        "TENSILE_LIBRARY_PATH",
    )
    placement = {
        "LLAMA_ARG_OVERRIDE_TENSOR": "blk.*=CPU",
        "llama_arg_override_tensor": "blk.*=CPU",
        "LLAMA_ARG_CPU_MOE": "1",
        "LLAMA_ARG_N_CPU_MOE": "1",
        "LLAMA_ARG_N_CPU_FFN": "1",
        "LLAMA_ARG_OVERRIDE_TENSOR_DRAFT": "blk.*=CPU",
        "LLAMA_ARG_TENSOR_SPLIT": "1,1",
        "LLAMA_ARG_SPLIT_MODE": "tensor",
        "LLAMA_ARG_MAIN_GPU": "1",
    }
    overrides = (
        [(k, "C:/other/rocblas/library") for k in kernel_paths]
        if override_kind == "kernel-only"
        else list(placement.items())
    )
    for key, value in overrides:
        override = {key: value}
        if override_kind == "kernel-only":
            restricted = q.restrict_loader_environment(runtime, release, override)
            assert key not in restricted and override[key] == value
            effective, sanitized = q.prepare_managed_spawn(runtime, release, device, argv, override)
            assert key not in sanitized and override[key] == value
            q.require_spawn(release, claim, intent, effective, sanitized, device)
            # Presence is forbidden at the final boundary, even with an empty value.
            assert key not in q.restrict_loader_environment(runtime, release, {key: ""})
            with pytest.raises(RuntimeError):
                q.require_spawn(release, claim, intent, prepared, {**env, key: ""}, device)
        else:
            with pytest.raises(RuntimeError):
                q.restrict_loader_environment(runtime, release, override)
            with pytest.raises(RuntimeError):
                q.prepare_managed_spawn(runtime, release, device, argv, override)
        # Independent final check catches post-prepare environment replacement.
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, prepared, {**env, **override}, device)
    if override_kind == "kernel-only":
        return
    for safe in (
        ["--split-mode", "none", "--main-gpu", "0"],
        ["--split-mode", "layer", "-mg", "0"],
    ):
        effective, sanitized = q.prepare_managed_spawn(runtime, release, device, [*argv, *safe], {})
        q.require_spawn(release, claim, intent, effective, sanitized, device)
    for extra in (
        ["-ot", "blk.*=CPU"],
        ["--override-tensor=blk.*=CPU"],
        ["--override-tensor", "blk.*=CPU"],
        ["-otd", "blk.*=CPU"],
        ["--spec-draft-override-tensor=blk.*=CPU"],
        ["--cpu-moe"],
        ["-ncmoe", "1"],
        ["--n-cpu-ffn", "1"],
        ["--tensor-split", "1,1"],
        ["--split-mode", "tensor"],
        ["--main-gpu", "1"],
    ):
        with pytest.raises(RuntimeError):
            q.prepare_managed_spawn(runtime, release, device, [*argv, *extra], {})
        with pytest.raises(RuntimeError):
            q.require_spawn(release, claim, intent, [*prepared, *extra], env, device)


def test_catalog_bound_parallel_inspection_requires_current_owner_and_rechecks_after(
    monkeypatch, tmp_path
):
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_qualification as q

    raw = structured("hip")
    item = _release(raw)
    item["executable"] = "llama-server.exe"
    item["artifacts"][0]["files"][0]["path"] = "llama-server.exe"
    manifest = _parse(raw)
    release = manifest.distributions[0].releases[0]
    root = (tmp_path / "managed").resolve()
    path = root / "instances" / "instance"
    path.mkdir(parents = True)
    (path / "llama-server.exe").touch()
    key = profiles.RuntimeKey("profile", 1, "instance", str(path), "llama-server.exe", "3" * 64)
    entry = dict(kind = "managed", active_instance_id = "instance", approval_generation = 1)
    record = dict(
        source = "owner_approved_managed",
        distribution_id = "sample",
        artifact_digest = catalog.release_fingerprint(release, 1),
        content_digest = catalog.release_content_fingerprint(release),
        catalog_version = 1,
        source_revision = release.source_revision,
        platform = release.platform,
        architecture = release.architecture,
        accelerator = release.accelerator,
        device_families = list(release.device_families),
        reviewed_sequence = release.reviewed_sequence,
        repository = "example/sample",
    )
    instance = dict(
        kind = "managed",
        owning_profile_uuid = "profile",
        canonical_root = str(path),
        approved_relative_exe = key.relative_executable,
        bundle_digest = key.bundle_digest,
        artifact_key_if_managed = release.key,
        validation_record = record,
        last_probe = {"build": 12220},
    )
    registry = {"entries": {"profile": entry}, "instances": {"instance": instance}}
    monkeypatch.setattr(profiles, "get_named_runtime_key", lambda _: key)
    monkeypatch.setattr(profiles, "managed_runtime_root", lambda: root)
    monkeypatch.setattr(profiles, "read_registry", lambda: registry)
    monkeypatch.setattr(catalog, "load_bundled_catalog", lambda: manifest)
    seen = []
    result = profiles.BundleCandidate(str(path), key.relative_executable, key.bundle_digest)

    def inspect(raw_root, expected):
        seen.append(expected)
        return result

    monkeypatch.setattr(profiles, "inspect_reviewed_managed_bundle", inspect, raising = False)
    assert q.inspect_catalog_bound_runtime(key) is None  # small stays serial
    monkeypatch.setattr(profiles, "_REVIEWED_PARALLEL_MIN_FILES", 1, raising = False)
    monkeypatch.setattr(profiles, "_REVIEWED_PARALLEL_MIN_BYTES", 1, raising = False)
    assert q.inspect_catalog_bound_runtime(key) == result
    assert seen == [{"llama-server.exe": (4, "c" * 64)}]
    old = entry["kind"]
    entry["kind"] = "local"
    assert q.inspect_catalog_bound_runtime(key) is None
    entry["kind"] = old

    def revoke(raw_root, expected):
        entry["approval_generation"] = 2
        return result

    monkeypatch.setattr(profiles, "inspect_reviewed_managed_bundle", revoke)
    with pytest.raises(RuntimeError):
        q.inspect_catalog_bound_runtime(key)


def test_other_accelerators_never_enter_parallel_catalog_lookup(monkeypatch):
    from types import SimpleNamespace
    from utils import llama_runtime_profiles as profiles
    from utils.prebuilt import runtime_qualification as q

    key = SimpleNamespace(profile_id = "profile", instance_id = "instance")
    registry = {
        "entries": {"profile": {"kind": "managed"}},
        "instances": {"instance": {"validation_record": {"accelerator": "vulkan"}}},
    }
    monkeypatch.setattr(profiles, "read_registry", lambda: registry)
    monkeypatch.setattr(
        catalog,
        "load_bundled_catalog",
        lambda: pytest.fail("Vulkan serial path must not parse the HIP catalog"),
    )
    assert q.inspect_catalog_bound_runtime(key) is None


def test_model_blob_hash_without_python311_file_digest(monkeypatch, tmp_path):
    import hashlib
    from utils.prebuilt import runtime_qualification as qualification

    path = tmp_path / "model.gguf"
    data = b"test model" * 200000
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising = False)
    assert (
        qualification.verify_blob(path, catalog.ModelBlob(path.name, len(data), sha))
        == path.resolve()
    )
    with pytest.raises(RuntimeError, match = "not qualified"):
        qualification.verify_blob(path, catalog.ModelBlob(path.name, len(data), "0" * 64))
