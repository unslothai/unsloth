# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The picker, UNSLOTH_LLAMA_CPP_BACKEND and --llama-backend all record one backend in the marker."""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_studio = Path(__file__).resolve().parent.parent.parent
if str(_studio) not in sys.path:
    sys.path.insert(0, str(_studio))

ilp = importlib.import_module("install_llama_prebuilt")

FORK = ilp.DEFAULT_PUBLISHED_REPO


@pytest.fixture(autouse = True)
def _no_ambient_backend_env(monkeypatch):
    """A backend exported in the developer's shell would override every case here."""
    for name in ("UNSLOTH_LLAMA_CPP_BACKEND", "UNSLOTH_FORCE_VULKAN", "UNSLOTH_FORCE_ROCM_TORCH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: None)


def _marker(tmp_path: Path, **fields) -> Path:
    (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps({"release_tag": "b9925", **fields}), encoding = "utf-8"
    )
    return tmp_path


def _choice(install_kind: str, name: str = "bundle.tar.gz") -> ilp.AssetChoice:
    return ilp.AssetChoice(
        repo = FORK,
        tag = "b9925",
        name = name,
        url = "https://example/bundle",
        source_label = "published",
        install_kind = install_kind,
    )


def test_every_install_kind_the_installer_can_select_names_a_backend():
    """Every install_kind the installer selects must map to a backend in INSTALL_KIND_BACKENDS."""
    source = Path(ilp.__file__).read_text(encoding = "utf-8")
    # assignments only: the validate-install CLI also names kinds in help text
    selected = set(re.findall(r'install_kind = "([a-z0-9-]+)"', source))
    assert selected, "no install_kind assignments found -- has the pattern changed?"
    unmapped = sorted(selected - set(ilp.INSTALL_KIND_BACKENDS))
    assert unmapped == [], f"install kinds with no backend mapping: {unmapped}"


@pytest.mark.parametrize(
    "kind, backend",
    [
        ("linux-cuda", "cuda"),
        ("linux-arm64-cuda", "cuda"),
        ("windows-cuda", "cuda"),
        ("linux-rocm", "rocm"),
        ("windows-hip", "rocm"),
        ("windows-rocm", "rocm"),
        ("linux-vulkan", "vulkan"),
        ("windows-vulkan", "vulkan"),
        ("linux-cpu", "cpu"),
        ("linux-arm64", "cpu"),
        ("windows-arm64", "cpu"),
        ("macos-arm64", "metal"),
        ("sycl-someday", None),
    ],
)
def test_install_kind_maps_to_its_accelerator(kind, backend):
    assert ilp.backend_for_install_kind(kind) == backend


def test_install_kinds_for_backend_is_the_inverse():
    assert ilp.install_kinds_for_backend("vulkan") == ilp.VULKAN_INSTALL_KINDS
    assert "linux-cuda" in ilp.install_kinds_for_backend("cuda")
    assert ilp.install_kinds_for_backend(None) == frozenset()


def test_windows_rocm_bundle_satisfies_a_rocm_request():
    choice = _choice("windows-rocm", "llama-b9925-windows-rocm-gfx1100.zip")
    plan = ilp.InstallReleasePlan("latest", "b9925", "b9925", [choice], SimpleNamespace())

    filtered = ilp._backend_only_release_plans([plan], "rocm")

    assert filtered[0].attempts == [choice]


@pytest.mark.parametrize(
    "marker, expected",
    [
        ({"asset": "app-b1-linux-x64-cuda12.tar.gz", "force_cpu": False}, "auto"),
        ({"asset": "app-b1-linux-x64-cpu.tar.gz", "force_cpu": True}, "cpu"),
        ({"asset": "vulkan.tar.gz", "llama_backend": "vulkan"}, "vulkan"),
        # automatic Windows-AMD Vulkan routing: detected, not chosen
        ({"asset": "win-vulkan.zip", "llama_backend": "auto"}, "auto"),
        # older marker with no llama_backend key: the asset is the only evidence
        ({"asset": "llama-b1-bin-ubuntu-vulkan-x64.tar.gz"}, "vulkan"),
        ({"backend": "rocm", "backend_request": "rocm"}, "rocm"),
        ({"backend": "cuda", "backend_request": "auto"}, "auto"),
        # a newer Unsloth's choice comes back verbatim: "auto" would license a re-detect
        ({"backend": "sycl", "backend_request": "sycl"}, "sycl"),
        ({"asset": "x.tar.gz", "llama_backend": "sycl"}, "sycl"),
        ({"backend": "cuda", "backend_request": 7}, "auto"),
        ({"asset": "x.tar.gz", "llama_backend": 7}, "auto"),
    ],
)
def test_persisted_backend_request_reads_old_and_new_markers(tmp_path, marker, expected):
    assert ilp.persisted_backend_request(_marker(tmp_path, **marker)) == expected


def test_persisted_backend_request_without_an_install(tmp_path):
    assert ilp.persisted_backend_request(None) == "auto"
    assert ilp.persisted_backend_request(tmp_path) == "auto"


def test_the_flag_outranks_the_environment_and_the_install(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "cuda")
    install = _marker(tmp_path, backend_request = "cpu")
    assert ilp.effective_backend_request("vulkan", install_dir = install) == ("vulkan", True)


def test_the_environment_outranks_the_install(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "cuda")
    install = _marker(tmp_path, backend_request = "cpu")
    assert ilp.effective_backend_request(None, install_dir = install) == ("cuda", True)


def test_an_explicit_auto_clears_a_recorded_choice(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "auto")
    install = _marker(tmp_path, backend_request = "vulkan")
    assert ilp.effective_backend_request(None, install_dir = install) == ("auto", True)


def test_an_explicit_auto_suppresses_the_legacy_vulkan_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "auto")
    monkeypatch.setenv("UNSLOTH_FORCE_VULKAN", "1")
    install = _marker(tmp_path, backend_request = "vulkan")
    assert ilp.effective_backend_request(None, install_dir = install) == ("auto", True)


def test_legacy_force_vulkan_still_outranks_a_recorded_choice(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_FORCE_VULKAN", "1")
    install = _marker(tmp_path, backend_request = "cpu")
    assert ilp.effective_backend_request(None, install_dir = install) == ("vulkan", True)


def test_a_recorded_choice_applies_when_nobody_names_one(tmp_path):
    install = _marker(tmp_path, backend_request = "vulkan")
    assert ilp.effective_backend_request(None, install_dir = install) == ("vulkan", False)


def test_an_unknown_environment_value_falls_through_to_the_install(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "banana")
    install = _marker(tmp_path, backend_request = "vulkan")
    assert ilp.effective_backend_request(None, install_dir = install) == ("vulkan", False)


@pytest.mark.parametrize(
    "request_backend, kind, expected",
    [
        ("vulkan", "linux-vulkan", "vulkan"),
        ("cpu", "linux-cpu", "cpu"),
        ("auto", "linux-cuda", "auto"),
        (None, "linux-cuda", "auto"),
        # an unhonourable request is kept, not erased to "auto", so a later update can retry
        ("vulkan", "linux-cpu", "vulkan"),
        # Except where no release could ever honour it: macOS ships one universal Metal
        # bundle and the picker offers only "auto", so a preserved "cpu" is unappliable.
        ("cpu", "macos-arm64", "auto"),
        ("vulkan", "macos-x64", "auto"),
    ],
)
def test_the_request_is_recorded_verbatim(request_backend, kind, expected):
    assert ilp.persisted_marker_backend_request(request_backend, _choice(kind)) == expected


@pytest.mark.parametrize(
    "request_backend, kind, satisfied",
    [
        ("vulkan", "linux-vulkan", True),
        ("cpu", "linux-cpu", True),
        ("auto", "linux-cuda", True),
        (None, "linux-cuda", True),
        # a single-build platform cannot owe a request
        ("cpu", "macos-arm64", True),
        ("vulkan", "linux-cpu", False),
    ],
)
def test_a_request_the_install_could_not_honour_is_flagged(request_backend, kind, satisfied):
    """The other half of the pair: the request is preserved, so something has to say it
    is not what runs, or every reader would treat it as the installed backend."""
    assert ilp.marker_backend_request_was_satisfied(request_backend, _choice(kind)) is satisfied


def test_macos_backend_resolver_only_offers_automatic_metal(monkeypatch):
    host = ilp.HostInfo(
        system = "Darwin",
        machine = "arm64",
        is_windows = False,
        is_linux = False,
        is_macos = True,
        is_x86_64 = False,
        is_arm64 = True,
        nvidia_smi = None,
        driver_cuda_version = None,
        compute_caps = [],
        visible_cuda_devices = None,
        has_physical_nvidia = False,
        has_usable_nvidia = False,
        has_rocm = False,
        rocm_gfx_target = None,
        macos_version = (15, 5),
    )
    seen = []
    monkeypatch.setattr(ilp, "detect_host", lambda: host)
    monkeypatch.setattr(ilp, "load_prebuilt_metadata", lambda install_dir: None)

    def _select(**kwargs):
        seen.append(kwargs["backend"])
        return ilp.BackendSelection(
            backend = "auto",
            host = host,
            published_repo = FORK,
            published_release_tag = "",
            requested_tag = "latest",
            release_plans = [
                ilp.InstallReleasePlan(
                    "latest",
                    "b9925",
                    "b9925",
                    [_choice("macos-arm64")],
                    SimpleNamespace(),
                )
            ],
            persist_llama_backend = None,
            persist_rocm_gfx = None,
        )

    monkeypatch.setattr(ilp, "select_backend_install", _select)
    args = SimpleNamespace(
        published_repo = FORK,
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )

    payload = ilp.resolve_backends_payload("latest", args = args)

    assert seen == ["auto"]
    assert [entry["backend"] for entry in payload["backends"]] == ["auto"]
    assert payload["backends"][0]["resolved_backend"] == "metal"


def test_selection_payload_reports_the_backend_a_plan_would_install():
    primary = _choice("linux-cuda", "cuda13.tar.gz")
    fallback = _choice("linux-cuda", "cuda12.tar.gz")
    selection = SimpleNamespace(
        choice = primary,
        published_repo = FORK,
        release_plans = [
            SimpleNamespace(
                release_tag = "b9925",
                llama_tag = "b9925",
                attempts = [primary, fallback],
            )
        ],
    )

    payload = ilp._selection_payload(selection)

    assert payload["asset"] == "cuda13.tar.gz"
    assert payload["backend"] == "cuda"


def test_explicit_rocm_reprobes_and_suppresses_cuda_on_a_mixed_host(monkeypatch):
    automatic_host = ilp.HostInfo(
        system = "Linux",
        machine = "x86_64",
        is_windows = False,
        is_linux = True,
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = "/usr/bin/nvidia-smi",
        driver_cuda_version = (13, 0),
        compute_caps = ["120"],
        visible_cuda_devices = None,
        has_physical_nvidia = True,
        has_usable_nvidia = True,
    )
    mixed_host = ilp.dataclasses_replace(
        automatic_host,
        has_rocm = True,
        rocm_gfx_target = "gfx1100",
        rocm_gfx_targets = ["gfx1100"],
    )
    probes = []

    def _detect_host(*, probe_rocm_with_nvidia = False):
        probes.append(probe_rocm_with_nvidia)
        return mixed_host if probe_rocm_with_nvidia else automatic_host

    monkeypatch.setattr(ilp, "detect_host", _detect_host)

    route = ilp.route_backend_request(
        backend = "rocm",
        published_repo = FORK,
        published_release_tag = "",
        host = automatic_host,
    )

    assert probes == [True]
    assert route.host.has_usable_nvidia is False
    assert route.host.has_physical_nvidia is False
    assert route.host.has_rocm is True
    assert route.host.rocm_gfx_target == "gfx1100"


_NVIDIA_ONLY_PROFILE = ilp.HostInfo(
    system = "Linux",
    machine = "x86_64",
    is_windows = False,
    is_linux = True,
    is_macos = False,
    is_x86_64 = True,
    is_arm64 = False,
    nvidia_smi = "/usr/bin/nvidia-smi",
    driver_cuda_version = (13, 0),
    compute_caps = ["86"],
    visible_cuda_devices = None,
    has_physical_nvidia = True,
    has_usable_nvidia = True,
)
_MIXED_PROFILE = ilp.dataclasses_replace(
    _NVIDIA_ONLY_PROFILE,
    has_rocm = True,
    rocm_gfx_target = "gfx1201",
    rocm_gfx_targets = ["gfx1201"],
)


def _stub_amd_probe(monkeypatch, *, amd_present: bool) -> list:
    probes = []

    def _detect_host(*, probe_rocm_with_nvidia = False):
        probes.append(probe_rocm_with_nvidia)
        return _MIXED_PROFILE if (probe_rocm_with_nvidia and amd_present) else _NVIDIA_ONLY_PROFILE

    monkeypatch.setattr(ilp, "detect_host", _detect_host)
    return probes


def _route(backend):
    return ilp.route_backend_request(
        backend = backend,
        published_repo = FORK,
        published_release_tag = "",
        host = _NVIDIA_ONLY_PROFILE,
    )


@pytest.mark.parametrize("backend", [None, "auto"])
def test_auto_follows_rocm_torch_on_a_mixed_host(monkeypatch, backend):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: True)
    probes = _stub_amd_probe(monkeypatch, amd_present = True)

    route = _route(backend)

    assert probes == [True]
    assert route.host.has_rocm is True
    assert route.host.has_usable_nvidia is False
    assert route.host.has_physical_nvidia is False
    assert route.host.rocm_gfx_target == "gfx1201"


def test_auto_keeps_cuda_on_a_mixed_host_with_cuda_torch(monkeypatch):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: False)
    probes = _stub_amd_probe(monkeypatch, amd_present = True)

    route = _route("auto")

    assert probes == []
    assert route.host.has_usable_nvidia is True
    assert route.host.has_rocm is False


def test_auto_keeps_cuda_when_rocm_torch_finds_no_amd_gpu(monkeypatch):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: True)
    probes = _stub_amd_probe(monkeypatch, amd_present = False)

    route = _route("auto")

    assert probes == [True]
    assert route.host.has_usable_nvidia is True
    assert route.host.has_physical_nvidia is True
    assert route.host.has_rocm is False


def _route_auto_with(
    monkeypatch,
    *,
    env = None,
    override_has_rocm = False,
    override_rocm_gfx = None,
):
    for name in ("UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_ROCM_GFX_REMEMBERED"):
        monkeypatch.delenv(name, raising = False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: True)
    probes = _stub_amd_probe(monkeypatch, amd_present = False)
    route = ilp.route_backend_request(
        backend = "auto",
        published_repo = FORK,
        published_release_tag = "",
        override_has_rocm = override_has_rocm,
        override_rocm_gfx = override_rocm_gfx,
        host = _NVIDIA_ONLY_PROFILE,
    )
    assert probes == [True]
    return route.host


def test_auto_follows_rocm_torch_on_the_operators_arch_when_the_probe_misses(monkeypatch):
    # argparse feeds UNSLOTH_ROCM_GFX_ARCH in as the --rocm-gfx default
    host = _route_auto_with(
        monkeypatch, env = {"UNSLOTH_ROCM_GFX_ARCH": "gfx1201"}, override_rocm_gfx = "gfx1201"
    )

    assert host.has_rocm is True
    assert host.has_usable_nvidia is False
    assert host.rocm_gfx_target == "gfx1201"


@pytest.mark.parametrize(
    "stale",
    [
        {"override_rocm_gfx": "gfx1201"},
        {"override_has_rocm": True},
        {"env": {"UNSLOTH_ROCM_GFX_REMEMBERED": "gfx1201"}},
    ],
)
def test_auto_keeps_cuda_when_only_the_old_marker_names_an_amd_gpu(monkeypatch, stale):
    host = _route_auto_with(monkeypatch, **stale)

    assert host.has_usable_nvidia is True
    assert host.has_physical_nvidia is True


def test_force_rocm_torch_env_makes_auto_prefer_rocm(monkeypatch):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: False)
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", " Yes ")
    probes = _stub_amd_probe(monkeypatch, amd_present = True)

    route = _route("auto")

    assert probes == [True]
    assert route.host.has_rocm is True
    assert route.host.has_usable_nvidia is False


@pytest.mark.parametrize(
    "torch_is_rocm, env, follows",
    [
        (False, {}, False),
        (None, {}, True),
        (True, {}, True),
        (False, {"HIP_VISIBLE_DEVICES": "0"}, True),
        (False, {"UNSLOTH_ROCM_GFX_ARCH": "gfx1036"}, True),
    ],
)
def test_forced_rocm_on_a_lone_igpu_follows_the_torch_refusal(
    monkeypatch, torch_is_rocm, env, follows
):
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_ROCM_GFX_ARCH"):
        monkeypatch.delenv(name, raising = False)
    for name, value in {"UNSLOTH_FORCE_ROCM_TORCH": "1", **env}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: torch_is_rocm)
    igpu = ilp.dataclasses_replace(
        _NVIDIA_ONLY_PROFILE,
        has_rocm = True,
        rocm_gfx_target = "gfx1036",
        physical_compute_caps = ["86"],
    )
    monkeypatch.setattr(ilp, "detect_host", lambda **_: igpu)
    monkeypatch.setattr(ilp, "_kfd_rocm_gfx_targets", lambda: [])

    assert _route("auto").host.has_usable_nvidia is not follows

    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_BACKEND", raising = False)
    monkeypatch.delenv("UNSLOTH_FORCE_VULKAN", raising = False)
    monkeypatch.setattr(ilp.sys, "argv", ["install_llama_prebuilt.py", "--follows-rocm-torch"])
    assert (ilp.main() == 0) is follows


@pytest.mark.parametrize("probed", [None, "gfx1030"], ids = ["no-arch", "hsa-spoof"])
@pytest.mark.parametrize(
    "kfd, keeps_cuda", [(["gfx1036"], True), (["gfx1036", "gfx1201"], False), ([], False)]
)
def test_forced_rocm_reads_the_physical_igpu_from_kfd(monkeypatch, kfd, keeps_cuda, probed):
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: False)
    monkeypatch.setattr(ilp, "_kfd_rocm_gfx_targets", lambda: kfd)
    seen = ilp.dataclasses_replace(
        _NVIDIA_ONLY_PROFILE, has_rocm = True, rocm_gfx_target = probed, physical_compute_caps = ["86"]
    )
    monkeypatch.setattr(ilp, "detect_host", lambda **_: seen)

    assert _route("auto").host.has_usable_nvidia is keeps_cuda


@pytest.mark.parametrize("cvd, keeps_cuda", [("1", False), ("2", True)])
def test_a_mask_ordinal_counts_every_kfd_card(monkeypatch, cvd, keeps_cuda):
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_ROCM_GFX_ARCH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: False)
    monkeypatch.setattr(ilp, "_kfd_rocm_gfx_targets", lambda: ["gfx1100", "gfx1100", "gfx1036"])
    probed = ilp.dataclasses_replace(_MIXED_PROFILE, physical_compute_caps = ["86"])
    assert ilp._rocm_request_refused_for_igpu(probed) is keeps_cuda


@pytest.mark.parametrize(
    "node, caps, keeps_cuda", [(False, [], False), (True, [], True), (False, ["86"], True)]
)
def test_forced_rocm_takes_the_igpu_when_nvidia_is_only_in_proc(
    monkeypatch, node, caps, keeps_cuda
):
    """A container given only the AMD devices still reads the host's /proc/driver/nvidia/gpus."""
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_ROCM_GFX_ARCH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_ROCM_TORCH", "1")
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: False)
    real_exists = ilp.os.path.exists
    monkeypatch.setattr(
        ilp.os.path, "exists", lambda p: node if p == "/dev/nvidiactl" else real_exists(p)
    )
    igpu = ilp.dataclasses_replace(
        _NVIDIA_ONLY_PROFILE,
        has_rocm = True,
        rocm_gfx_target = "gfx1036",
        physical_compute_caps = caps,
    )
    monkeypatch.setattr(ilp, "detect_host", lambda **_: igpu)
    monkeypatch.setattr(ilp, "_kfd_rocm_gfx_targets", lambda: [])

    assert _route("auto").host.has_usable_nvidia is keeps_cuda


def test_explicit_cuda_ignores_rocm_torch(monkeypatch):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: True)
    probes = _stub_amd_probe(monkeypatch, amd_present = True)

    route = _route("cuda")

    assert probes == []
    assert route.host.has_usable_nvidia is True
    assert route.host.has_rocm is False


@pytest.mark.parametrize(
    "text, expected",
    [
        ("__version__ = '2.11.0+rocm7.1'\nhip = '7.1.52802'\ncuda = None\n", True),
        ("__version__ = '2.11.0+cu130'\ncuda = '13.0'\nhip = None\n", False),
        ("hip: Optional[str] = None\n", False),
        ("__version__ = '2.9.0+rocmsdk20251116'\nhip: Optional[str] = None\n", True),
        ("__version__ = '2.8.0+rocm6.4'\nhip: Optional[str] = None\n", True),
    ],
)
def test_torch_version_py_names_its_vendor(tmp_path, text, expected):
    version_py = tmp_path / "version.py"
    version_py.write_text(text, encoding = "utf-8")

    assert ilp._torch_version_py_is_rocm(version_py) is expected


def test_torch_version_py_missing_is_unknown(tmp_path):
    assert ilp._torch_version_py_is_rocm(tmp_path / "version.py") is None


def test_backend_resolver_labels_auto_rocm_on_a_mixed_rocm_torch_host(monkeypatch):
    monkeypatch.setattr(ilp, "_installed_torch_is_rocm", lambda: True)
    _stub_amd_probe(monkeypatch, amd_present = True)
    monkeypatch.setattr(ilp, "load_prebuilt_metadata", lambda install_dir: None)

    def _plans(llama_tag, host, published_repo, published_release_tag):
        kind = "linux-rocm" if host.has_rocm and not host.has_usable_nvidia else "linux-cuda"
        plan = ilp.InstallReleasePlan(
            "latest", "b9925", "b9925", [_choice(kind, f"{kind}.tar.gz")], SimpleNamespace()
        )
        return "latest", [plan]

    monkeypatch.setattr(ilp, "resolve_simple_install_release_plans", _plans)
    args = SimpleNamespace(
        published_repo = FORK,
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )

    payload = ilp.resolve_backends_payload("latest", args = args)

    entries = {entry["backend"]: entry for entry in payload["backends"]}
    assert entries["auto"]["resolved_backend"] == "rocm"
    assert entries["rocm"]["resolved_backend"] == "rocm"
    assert entries["cuda"]["resolved_backend"] == "cuda"


def test_backend_resolver_does_not_turn_a_switch_into_a_version_update(monkeypatch):
    monkeypatch.setattr(
        ilp,
        "detect_host",
        lambda: SimpleNamespace(is_macos = False, system = "Linux", machine = "x86_64"),
    )
    monkeypatch.setattr(
        ilp, "load_prebuilt_metadata", lambda install_dir: {"release_tag": "b9900-mix-old"}
    )
    seen_pins = []

    def _unavailable(**kwargs):
        seen_pins.append(kwargs["published_release_tag"])
        raise ilp.BackendUnavailable("release no longer publishes this backend")

    monkeypatch.setattr(ilp, "select_backend_install", _unavailable)
    args = SimpleNamespace(
        published_repo = FORK,
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )

    payload = ilp.resolve_backends_payload("latest", args = args, install_dir = Path("unused"))

    assert payload["pinned_release_tag"] == "b9900-mix-old"
    assert seen_pins == ["b9900-mix-old"] * len(ilp.REQUESTABLE_BACKENDS)
    assert not any(entry["available"] for entry in payload["backends"])


def test_backend_resolver_rejects_cross_repository_switches(monkeypatch):
    host = SimpleNamespace(is_macos = False, system = "Linux", machine = "aarch64")
    monkeypatch.setattr(ilp, "detect_host", lambda: host)
    monkeypatch.setattr(
        ilp,
        "load_prebuilt_metadata",
        lambda install_dir: {"release_tag": "b9900-mix-old", "published_repo": FORK},
    )

    def _upstream_selection(**kwargs):
        choice = ilp.AssetChoice(
            repo = ilp.UPSTREAM_REPO,
            tag = "b9999",
            name = "llama-b9999-bin-ubuntu-vulkan-arm64.tar.gz",
            url = "https://example/upstream-vulkan",
            source_label = "upstream",
            install_kind = "linux-vulkan",
        )
        plan = ilp.InstallReleasePlan("latest", "b9999", "b9999", [choice], SimpleNamespace())
        return ilp.BackendSelection(
            backend = kwargs["backend"],
            host = host,
            published_repo = ilp.UPSTREAM_REPO,
            published_release_tag = "",
            requested_tag = "latest",
            release_plans = [plan],
            persist_llama_backend = "vulkan",
            persist_rocm_gfx = None,
        )

    monkeypatch.setattr(ilp, "select_backend_install", _upstream_selection)
    args = SimpleNamespace(
        published_repo = FORK,
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )

    payload = ilp.resolve_backends_payload("latest", args = args, install_dir = Path("unused"))

    assert not any(entry["available"] for entry in payload["backends"])
    # Its own reason, so the picker says "update" rather than "no build for this machine".
    assert all(entry["reason"] == "other_release" for entry in payload["backends"])


def test_backend_resolver_fails_when_every_option_hits_an_unexpected_error(monkeypatch):
    monkeypatch.setattr(
        ilp,
        "detect_host",
        lambda: SimpleNamespace(is_macos = False, system = "Linux", machine = "x86_64"),
    )
    monkeypatch.setattr(ilp, "load_prebuilt_metadata", lambda install_dir: None)

    def _offline(**kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(ilp, "select_backend_install", _offline)
    args = SimpleNamespace(
        published_repo = FORK,
        published_release_tag = "",
        has_rocm = False,
        rocm_gfx = None,
    )

    with pytest.raises(RuntimeError, match = "could not resolve any"):
        ilp.resolve_backends_payload("latest", args = args)


def test_metadata_records_both_the_backend_and_the_choice(tmp_path):
    checksums = ilp.ApprovedReleaseChecksums(
        repo = FORK,
        release_tag = "b9925",
        upstream_tag = "b9925",
        source_repo = FORK,
        source_repo_url = f"https://github.com/{FORK}",
    )
    ilp.write_prebuilt_metadata(
        tmp_path,
        requested_tag = "latest",
        llama_tag = "b9925",
        release_tag = "b9925",
        choice = _choice("linux-vulkan", "app-b9925-linux-x64-vulkan.tar.gz"),
        approved_checksums = checksums,
        prebuilt_fallback_used = False,
        llama_backend = "vulkan",
        backend_request = "vulkan",
    )
    marker = json.loads((tmp_path / "UNSLOTH_PREBUILT_INFO.json").read_text())
    assert marker["backend"] == "vulkan"
    assert marker["backend_request"] == "vulkan"
    # the superseded field stays, so an older Unsloth keeps re-asserting Vulkan
    assert marker["llama_backend"] == "vulkan"


def test_a_detected_install_records_its_backend_but_no_choice(tmp_path):
    checksums = ilp.ApprovedReleaseChecksums(
        repo = FORK,
        release_tag = "b9925",
        upstream_tag = "b9925",
        source_repo = FORK,
        source_repo_url = f"https://github.com/{FORK}",
    )
    ilp.write_prebuilt_metadata(
        tmp_path,
        requested_tag = "latest",
        llama_tag = "b9925",
        release_tag = "b9925",
        choice = _choice("linux-cuda", "app-b9925-linux-x64-cuda12.tar.gz"),
        approved_checksums = checksums,
        prebuilt_fallback_used = False,
    )
    marker = json.loads((tmp_path / "UNSLOTH_PREBUILT_INFO.json").read_text())
    assert marker["backend"] == "cuda"
    assert marker["backend_request"] == "auto"


def _stub_selection(
    monkeypatch,
    *,
    available,
    install_kind = "linux-cuda",
):
    """Record which backend the install path asked for, and answer for it."""
    seen = []
    # avoid the unrelated DiffusionGemma backfill download
    monkeypatch.setattr(ilp, "diffusion_visual_server_backfill_needed", lambda *a, **k: False)

    def _select(
        *,
        backend,
        llama_tag,
        published_repo,
        published_release_tag,
        route = None,
        **_,
    ):
        seen.append(backend)
        if backend in available:
            plan = ilp.InstallReleasePlan(
                "latest",
                "b9925",
                "b9925",
                [_choice(install_kind)],
                SimpleNamespace(ggml_tree = None, repo = FORK),
            )
            return ilp.BackendSelection(
                backend = backend,
                host = route.host if route is not None else ilp.detect_host(),
                published_repo = published_repo,
                published_release_tag = published_release_tag,
                requested_tag = "latest",
                release_plans = [plan],
                persist_llama_backend = None,
                persist_rocm_gfx = None,
            )
        raise ilp.BackendUnavailable(f"no {backend} prebuilt bundle attempts were available")

    monkeypatch.setattr(ilp, "select_backend_install", _select)
    return seen


def test_an_install_applies_the_choice_its_marker_recorded(monkeypatch, tmp_path):
    seen = _stub_selection(monkeypatch, available = {"vulkan"}, install_kind = "linux-vulkan")
    monkeypatch.setattr(ilp, "existing_install_matches_plan", lambda *a, **k: True)
    _marker(tmp_path, backend = "vulkan", backend_request = "vulkan")

    ilp.install_prebuilt(tmp_path, "latest", FORK, "")

    assert seen == ["vulkan"]


def test_an_update_refuses_to_replace_an_unknown_recorded_choice(monkeypatch, tmp_path):
    seen = _stub_selection(monkeypatch, available = {"auto"})
    marker_path = _marker(tmp_path, backend = "sycl", backend_request = "sycl")

    with pytest.raises(SystemExit) as raised:
        ilp.install_prebuilt(tmp_path, "latest", FORK, "")

    # EXIT_ERROR, not a source fallback: a source build would choose its own backend.
    assert raised.value.code == ilp.EXIT_ERROR
    assert seen == []
    marker = json.loads((marker_path / "UNSLOTH_PREBUILT_INFO.json").read_text())
    assert marker["backend_request"] == "sycl"


def test_a_recorded_choice_this_host_cannot_serve_falls_back_to_detection(monkeypatch, tmp_path):
    seen = _stub_selection(monkeypatch, available = {"auto"})
    monkeypatch.setattr(ilp, "existing_install_matches_plan", lambda *a, **k: True)
    _marker(tmp_path, backend = "rocm", backend_request = "rocm")

    ilp.install_prebuilt(tmp_path, "latest", FORK, "")

    assert seen == ["rocm", "auto"]
    marker = json.loads((tmp_path / "UNSLOTH_PREBUILT_INFO.json").read_text())
    # the choice survives, flagged; erasing it to "auto" let a Vulkan install revert to ROCm
    assert marker["backend_request"] == "rocm"
    assert marker["backend_request_unsatisfied"] is True


def test_a_named_backend_this_host_cannot_serve_fails_instead(monkeypatch, tmp_path):
    seen = _stub_selection(monkeypatch, available = {"auto"})
    _marker(tmp_path, backend = "cuda", backend_request = "auto")

    with pytest.raises(SystemExit) as raised:
        ilp.install_prebuilt(tmp_path, "latest", FORK, "", llama_backend = "vulkan")

    assert raised.value.code == ilp.EXIT_BACKEND_UNAVAILABLE
    assert seen == ["vulkan"]


@pytest.mark.parametrize(
    "backend_request,expected_exit",
    [("cpu", ilp.EXIT_BACKEND_UNAVAILABLE), ("auto", ilp.EXIT_FALLBACK)],
)
def test_only_automatic_selection_can_source_fallback_after_candidate_failure(
    monkeypatch, tmp_path, backend_request, expected_exit
):
    _stub_selection(monkeypatch, available = {backend_request}, install_kind = "linux-cpu")
    _marker(tmp_path, backend = "cpu", backend_request = backend_request)
    monkeypatch.setattr(ilp, "existing_install_matches_plan", lambda *a, **k: False)
    monkeypatch.setattr(ilp, "diffusion_visual_server_backfill_needed", lambda *a, **k: False)
    monkeypatch.setattr(ilp, "resolve_validation_model", lambda probe: probe)
    monkeypatch.setattr(
        ilp,
        "validate_prebuilt_attempts",
        lambda *a, **k: (_ for _ in ()).throw(ilp.PrebuiltFallback("candidate failed")),
    )
    monkeypatch.setattr(ilp, "collect_system_report", lambda *a, **k: "report")

    with pytest.raises(SystemExit) as raised:
        ilp.install_prebuilt(tmp_path, "latest", FORK, "")

    assert raised.value.code == expected_exit


def test_backend_unavailable_uses_the_prebuilt_rollback_path():
    assert issubclass(ilp.BackendUnavailable, ilp.PrebuiltFallback)
