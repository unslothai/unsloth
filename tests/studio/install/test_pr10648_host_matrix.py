# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from _pr10648_helpers import llama_host, load_studio_module  # noqa: E402

from test_keep_install_backcompat_9979 import build_install  # noqa: E402

# Distinct sys.modules name, or monkeypatches leak across xdist tests.
ILP = load_studio_module(
    "studio_install_llama_prebuilt_pr10648_matrix", "install_llama_prebuilt.py"
)

HostInfo = ILP.HostInfo
host_profile = ILP.host_profile
existing_install_current_without_plan = ILP.existing_install_current_without_plan

# CUDA_VISIBLE_DEVICES is set on any GPU box, so clear routing env per test.
_ENV_KEYS = (
    "UNSLOTH_PREBUILT_FULL_CHECK",
    "UNSLOTH_LLAMA_DISABLE_DOWNLOAD_HOST_RESOLVE",
    "UNSLOTH_ROCM_GFX_ARCH",
    "UNSLOTH_ROCM_GFX_REMEMBERED",
    "UNSLOTH_LLAMA_CPP_BACKEND",
    "UNSLOTH_FORCE_VULKAN",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "GGML_VK_VISIBLE_DEVICES",
)

RELEASE_TAG = "release-1"
UPSTREAM_TAG = "b9001"
PUBLISHED_REPO = "unslothai/llama.cpp"


def make_host(**overrides) -> HostInfo:
    return llama_host(HostInfo, **overrides)


# WSL reports itself as Linux and HostInfo has no WSL flag.
ROWS = {
    "linux": dict(system = "Linux", machine = "x86_64"),
    "windows": dict(system = "Windows", machine = "AMD64"),
    "wsl": dict(system = "Linux", machine = "x86_64"),
    "macos-arm64": dict(system = "Darwin", machine = "arm64", macos_version = (15, 5)),
    "macos-x86_64": dict(system = "Darwin", machine = "x86_64", macos_version = (14, 6)),
}

GPU_ROWS = ("linux", "windows", "wsl")

NVIDIA_CUDA12 = dict(
    nvidia_smi = "nvidia-smi",
    has_physical_nvidia = True,
    has_usable_nvidia = True,
    driver_cuda_version = (12, 8),
    compute_caps = ["8.9"],
)
NVIDIA_CUDA13 = dict(
    nvidia_smi = "nvidia-smi",
    has_physical_nvidia = True,
    has_usable_nvidia = True,
    driver_cuda_version = (13, 0),
    compute_caps = ["8.9"],
)
# Discrete gfx1100: integrated archs route to Vulkan, testing the router not the profile.
AMD_ROCM = dict(has_rocm = True, rocm_gfx_target = "gfx1100", rocm_gfx_targets = ["gfx1100"])
AMD_NO_ROCM = dict(has_amd_gpu_without_rocm = True)
INTEL = dict(has_intel_gpu = True)

ACCELERATORS = {
    "nvidia-cuda12": NVIDIA_CUDA12,
    "nvidia-cuda13": NVIDIA_CUDA13,
    "amd-rocm": AMD_ROCM,
    "amd-no-rocm": AMD_NO_ROCM,
    "intel": INTEL,
    "cpu": {},
    "metal": {},
}

COLUMNS = tuple(ACCELERATORS)

_KINDS = {
    "linux": {
        "nvidia-cuda12": ("linux-cuda", "cuda"),
        "nvidia-cuda13": ("linux-cuda", "cuda"),
        "amd-rocm": ("linux-rocm", "rocm"),
        "amd-no-rocm": ("linux-vulkan", "vulkan"),
        "intel": ("linux-vulkan", "vulkan"),
        "cpu": ("linux-cpu", None),
    },
    "windows": {
        "nvidia-cuda12": ("windows-cuda", "cuda"),
        "nvidia-cuda13": ("windows-cuda", "cuda"),
        "amd-rocm": ("windows-rocm", "rocm"),
        "amd-no-rocm": ("windows-vulkan", "vulkan"),
        "intel": ("windows-vulkan", "vulkan"),
        "cpu": ("windows-cpu", None),
    },
}

_MACOS_KIND = {"macos-arm64": "macos-arm64", "macos-x86_64": "macos-x64"}

_CUDA_LINES = {"nvidia-cuda12": ("cuda12",), "nvidia-cuda13": ("cuda13",)}
_ROCM_RUNTIME = (6, 2)


@dataclasses.dataclass(frozen = True)
class Cell:
    cell_id: str
    row: str
    column: str
    host: HostInfo
    install_kind: str
    payload_backend: "str | None"
    runtime_line: "str | None"
    cuda_lines: "tuple[str, ...]"
    rocm_runtime: "tuple[int, int] | None"


def _skip_reason(row: str, column: str) -> "str | None":
    is_macos = row.startswith("macos")
    if column == "metal" and not is_macos:
        return "Metal is the macOS backend; there is no Metal install kind off Darwin"
    if is_macos and column != "metal":
        return (
            "macOS publishes one universal Metal bundle and no CUDA, ROCm or Vulkan "
            "install kind, so this accelerator column has no cell on Darwin"
        )
    return None


def _cell(row: str, column: str) -> Cell:
    host = make_host(**ROWS[row], **ACCELERATORS[column])
    if row.startswith("macos"):
        install_kind, payload_backend = _MACOS_KIND[row], None
    else:
        install_kind, payload_backend = _KINDS["windows" if row == "windows" else "linux"][column]
    cuda_lines = _CUDA_LINES.get(column, ())
    return Cell(
        cell_id = f"{row}-{column}",
        row = row,
        column = column,
        host = host,
        install_kind = install_kind,
        payload_backend = payload_backend,
        runtime_line = cuda_lines[0] if cuda_lines else None,
        cuda_lines = cuda_lines,
        rocm_runtime = _ROCM_RUNTIME if column == "amd-rocm" else None,
    )


MATRIX = [(row, column) for row in ROWS for column in COLUMNS]
MATRIX_IDS = [f"{row}-{column}" for row, column in MATRIX]
REACHABLE = [(row, column) for row, column in MATRIX if _skip_reason(row, column) is None]
REACHABLE_IDS = [f"{row}-{column}" for row, column in REACHABLE]


class Probe:
    def __init__(self, monkeypatch):
        self.host: "HostInfo | None" = None
        self.cuda_lines: "tuple[str, ...]" = ()
        self.rocm_runtime: "tuple[int, int] | None" = None
        self.torch_line: "str | None" = None
        self.latest_release = RELEASE_TAG
        monkeypatch.setattr(ILP, "detect_host", lambda **_kwargs: self.host)
        monkeypatch.setattr(
            ILP, "detected_linux_runtime_lines", lambda: (list(self.cuda_lines), {})
        )
        monkeypatch.setattr(
            ILP, "detected_windows_runtime_lines", lambda: (list(self.cuda_lines), {})
        )
        monkeypatch.setattr(ILP, "_detect_host_rocm_version", lambda: self.rocm_runtime)
        monkeypatch.setattr(
            ILP,
            "detect_torch_cuda_runtime_preference",
            lambda _host: SimpleNamespace(runtime_line = self.torch_line, selection_log = []),
        )
        monkeypatch.setattr(
            ILP, "_download_host_latest_release_tag", lambda _repo: self.latest_release
        )

    def set(
        self,
        host: HostInfo,
        *,
        cuda_lines: "tuple[str, ...]" = (),
        rocm_runtime: "tuple[int, int] | None" = None,
        torch_line: "str | None" = None,
    ) -> HostInfo:
        self.host = host
        self.cuda_lines = cuda_lines
        self.rocm_runtime = rocm_runtime
        self.torch_line = torch_line
        return host

    def set_from(
        self,
        cell: Cell,
        host: "HostInfo | None" = None,
        **overrides,
    ) -> HostInfo:
        answers = dict(
            cuda_lines = cell.cuda_lines,
            rocm_runtime = cell.rocm_runtime,
            torch_line = cell.runtime_line,
        )
        answers.update(overrides)
        return self.set(cell.host if host is None else host, **answers)


@pytest.fixture
def probe(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising = False)
    return Probe(monkeypatch)


def route_for(host: HostInfo, repo: str = PUBLISHED_REPO):
    """The host is passed explicitly so routing and probes cannot diverge."""
    return ILP.route_backend_request(
        backend = "auto",
        published_repo = repo,
        published_release_tag = "",
        host = host,
    )


def install_cell(
    tmp_path: Path,
    probe: Probe,
    cell: Cell,
    *,
    name: str = "install",
) -> Path:
    probe.set_from(cell)
    route = route_for(cell.host)
    install_dir = build_install(
        tmp_path / name,
        host = route.host,
        marker = None,
        payload_backend = cell.payload_backend,
    )
    runtime_dir = ILP.install_runtime_dir(install_dir, route.host)
    # build_install writes the DiffusionGemma visual server on Linux and Windows only.
    visual_server = runtime_dir / (
        "llama-diffusion-gemma-visual-server" + (".exe" if route.host.is_windows else "")
    )
    if not visual_server.exists():
        visual_server.write_text("#!/bin/sh\nexit 0\n", encoding = "utf-8")
    choice = ILP.AssetChoice(
        repo = route.published_repo or PUBLISHED_REPO,
        tag = RELEASE_TAG,
        name = f"llama-{UPSTREAM_TAG}-{cell.install_kind}.tar.gz",
        url = f"https://example.com/llama-{UPSTREAM_TAG}-{cell.install_kind}.tar.gz",
        source_label = "published",
        install_kind = cell.install_kind,
        expected_sha256 = "a" * 64,
        runtime_line = cell.runtime_line,
        coverage_class = "targeted" if cell.runtime_line else None,
        supported_sms = ["89"] if cell.runtime_line else None,
        bundle_profile = f"{cell.runtime_line}-newer" if cell.runtime_line else None,
        gfx_target = cell.host.rocm_gfx_target,
        mapped_targets = list(cell.host.rocm_gfx_targets or []),
    )
    checksums = _checksums(choice, repo = route.published_repo or PUBLISHED_REPO)
    ILP.write_prebuilt_metadata(
        install_dir,
        host = route.host,
        requested_tag = "latest",
        llama_tag = UPSTREAM_TAG,
        release_tag = RELEASE_TAG,
        choice = choice,
        approved_checksums = checksums,
        prebuilt_fallback_used = False,
        backend_request = "auto",
    )
    return install_dir


def _checksums(choice, *, repo: str):
    logical = ILP.source_archive_logical_name(UPSTREAM_TAG)
    artifacts = {
        logical: ILP.ApprovedArtifactHash(
            asset_name = logical,
            sha256 = "b" * 64,
            repo = "ggml-org/llama.cpp",
            kind = "upstream-source",
        ),
        choice.name: ILP.ApprovedArtifactHash(
            asset_name = choice.name,
            sha256 = choice.expected_sha256,
            repo = repo,
            kind = "prebuilt",
        ),
    }
    return ILP.ApprovedReleaseChecksums(
        repo = repo,
        release_tag = RELEASE_TAG,
        upstream_tag = UPSTREAM_TAG,
        source_commit = "deadbeef",
        artifacts = artifacts,
    )


def check(install_dir: Path, **overrides) -> bool:
    kwargs = dict(
        llama_tag = "latest",
        published_repo = PUBLISHED_REPO,
        published_release_tag = "",
        backend_request = "auto",
        force_cpu = False,
    )
    kwargs.update(overrides)
    return existing_install_current_without_plan(install_dir, **kwargs)


def marker_of(install_dir: Path) -> dict:
    return json.loads((install_dir / "UNSLOTH_PREBUILT_INFO.json").read_text(encoding = "utf-8"))


def moved(tmp_path: Path, probe: Probe, cell: Cell, after: HostInfo, **answers) -> Path:
    install_dir = install_cell(tmp_path, probe, cell)
    assert check(install_dir) is True, f"fixture is not current on its own host: {cell.cell_id}"
    probe.set_from(cell, after, **answers)
    return install_dir


def assert_reinstall_forced(monkeypatch, install_dir: Path) -> None:
    assert check(install_dir) is False
    recorded = marker_of(install_dir)["host_profile"]
    monkeypatch.setattr(ILP, "host_profile", lambda _host: recorded)
    # The SM / gfx coverage guard behind it catches the same card swaps; neutralised too.
    monkeypatch.setattr(ILP, "_kept_install_covers_host", lambda *_: True)
    assert check(install_dir) is True, (
        "the install was refused by some other guard, so this case does not show the "
        "host profile closing anything"
    )


@pytest.mark.parametrize(("row", "column"), MATRIX, ids = MATRIX_IDS)
def test_every_cell_of_the_matrix_is_reachable_or_explicitly_impossible(row, column):
    reason = _skip_reason(row, column)
    if reason is not None:
        pytest.skip(reason)
    cell = _cell(row, column)
    assert cell.install_kind in ILP.INSTALL_KIND_BACKENDS, cell.cell_id
    prefix = "windows-" if cell.host.is_windows else "macos-" if cell.host.is_macos else "linux-"
    assert cell.install_kind.startswith(prefix), cell.cell_id


@pytest.mark.parametrize(("row", "column"), REACHABLE, ids = REACHABLE_IDS)
def test_an_unchanged_box_keeps_its_install_in_every_cell(tmp_path, probe, row, column):
    cell = _cell(row, column)
    install_dir = install_cell(tmp_path, probe, cell)
    assert check(install_dir) is True, cell.cell_id
    assert marker_of(install_dir)["host_profile"] == host_profile(route_for(cell.host).host)


@pytest.mark.parametrize(("row", "column"), REACHABLE, ids = REACHABLE_IDS)
def test_a_second_update_on_the_same_box_is_still_current(tmp_path, probe, row, column):
    cell = _cell(row, column)
    install_dir = install_cell(tmp_path, probe, cell)
    assert check(install_dir) is True, cell.cell_id
    assert check(install_dir) is True, cell.cell_id
    assert check(install_dir) is True, cell.cell_id


def _cpu_cell(row: str) -> Cell:
    return _cell(row, "cpu")


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_gpu_added_to_a_cpu_only_box_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cpu_cell(row)
    after = make_host(**ROWS[row], **NVIDIA_CUDA12)
    install_dir = moved(tmp_path, probe, cell, after, cuda_lines = ("cuda12",), torch_line = None)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_gpu_removed_since_the_install_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row])
    install_dir = moved(tmp_path, probe, cell, after, cuda_lines = (), torch_line = None)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_cuda_12_to_cuda_13_move_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row], **NVIDIA_CUDA13)
    install_dir = moved(
        tmp_path, probe, cell, after, cuda_lines = ("cuda13",), torch_line = cell.runtime_line
    )
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_only_the_cuda_runtimes_on_disk_moving_is_not_current(tmp_path, probe, monkeypatch, row):
    """cuda_runtime_lines is the only profile field that can carry this change."""
    cell = _cell(row, "nvidia-cuda12")
    install_dir = moved(
        tmp_path,
        probe,
        cell,
        cell.host,
        cuda_lines = ("cuda12", "cuda13"),
        torch_line = cell.runtime_line,
    )
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_swapping_an_nvidia_card_for_an_amd_one_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row], **AMD_ROCM)
    install_dir = moved(tmp_path, probe, cell, after, cuda_lines = (), rocm_runtime = _ROCM_RUNTIME)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_swapping_an_amd_card_for_an_nvidia_one_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "amd-rocm")
    after = make_host(**ROWS[row], **NVIDIA_CUDA12)
    install_dir = moved(tmp_path, probe, cell, after, cuda_lines = ("cuda12",), rocm_runtime = None)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_rocm_runtime_version_bump_is_not_current(tmp_path, probe, monkeypatch, row):
    """ROCm asset choice follows the runtime major.minor, not any GPU field."""
    cell = _cell(row, "amd-rocm")
    install_dir = moved(tmp_path, probe, cell, cell.host, rocm_runtime = (6, 4))
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_rocm_gfx_target_change_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "amd-rocm")
    after = make_host(
        **ROWS[row],
        has_rocm = True,
        rocm_gfx_target = "gfx1030",
        rocm_gfx_targets = ["gfx1030"],
    )
    install_dir = moved(tmp_path, probe, cell, after, rocm_runtime = _ROCM_RUNTIME)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_second_amd_card_the_bundle_has_no_kernels_for_is_not_current(
    tmp_path, probe, monkeypatch, row
):
    """rocm_gfx_targets is the inventory the runtime device gate reads."""
    cell = _cell(row, "amd-rocm")
    after = make_host(
        **ROWS[row],
        has_rocm = True,
        rocm_gfx_target = "gfx1100",
        rocm_gfx_targets = ["gfx1100", "gfx1030"],
    )
    install_dir = moved(tmp_path, probe, cell, after, rocm_runtime = _ROCM_RUNTIME)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_an_intel_gpu_that_appeared_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cpu_cell(row)
    after = make_host(**ROWS[row], **INTEL)
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_an_intel_gpu_that_disappeared_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "intel")
    after = make_host(**ROWS[row])
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_physical_nvidia_disappearing_behind_an_intel_gpu_is_not_current(
    tmp_path, probe, monkeypatch, row
):
    """A hidden NVIDIA card still holds the Vulkan route off via has_physical_nvidia."""
    cell = dataclasses.replace(
        _cpu_cell(row),
        host = make_host(
            **ROWS[row],
            **INTEL,
            has_physical_nvidia = True,
            has_usable_nvidia = False,
            nvidia_smi = "nvidia-smi",
            visible_cuda_devices = "",
        ),
    )
    probe.set_from(cell)
    before_profile = host_profile(route_for(cell.host).host)
    assert before_profile["has_physical_nvidia"] is True
    assert before_profile["has_usable_nvidia"] is False
    assert before_profile["has_intel_gpu"] is True
    after = make_host(**ROWS[row], **INTEL)
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_home_directory_carried_to_another_cpu_architecture_is_not_current(
    tmp_path, probe, monkeypatch, row
):
    cell = _cpu_cell(row)
    arm = "ARM64" if row == "windows" else "aarch64"
    after = make_host(**{**ROWS[row], "machine": arm})
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_new_card_with_a_different_sm_is_not_current(tmp_path, probe, monkeypatch, row):
    """A bundle has kernels only for its supported_sms set."""
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row], **{**NVIDIA_CUDA12, "compute_caps": ["12.0"]})
    install_dir = moved(
        tmp_path, probe, cell, after, cuda_lines = cell.cuda_lines, torch_line = cell.runtime_line
    )
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", GPU_ROWS)
def test_the_same_cards_reported_in_another_order_is_not_a_hardware_change(tmp_path, probe, row):
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row], **{**NVIDIA_CUDA12, "compute_caps": [" 8.9 ", "8.9"]})
    install_dir = moved(
        tmp_path, probe, cell, after, cuda_lines = cell.cuda_lines, torch_line = cell.runtime_line
    )
    assert check(install_dir) is True


MACOS_ROWS = ("macos-arm64", "macos-x86_64")


@pytest.mark.parametrize("row", MACOS_ROWS)
def test_a_macos_upgrade_across_the_min_os_floor_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "metal")
    before = cell.host.macos_version
    assert before is not None and before < ILP._PINNED_MACOS_LATEST_FLOOR
    after = make_host(**{**ROWS[row], "macos_version": ILP._PINNED_MACOS_LATEST_FLOOR})
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


@pytest.mark.parametrize("row", MACOS_ROWS)
def test_a_macos_point_release_is_not_current(tmp_path, probe, monkeypatch, row):
    cell = _cell(row, "metal")
    major, minor = cell.host.macos_version
    after = make_host(**{**ROWS[row], "macos_version": (major, minor + 1)})
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


def test_a_mac_home_directory_restored_onto_apple_silicon_is_not_current(
    tmp_path, probe, monkeypatch
):
    cell = _cell("macos-x86_64", "metal")
    after = make_host(**{**ROWS["macos-x86_64"], "machine": "arm64"})
    install_dir = moved(tmp_path, probe, cell, after)
    assert_reinstall_forced(monkeypatch, install_dir)


def _assert_everything_but_the_host_still_matches(install_dir: Path, after: HostInfo) -> dict:
    marker = marker_of(install_dir)
    route = route_for(after)
    assert marker["release_tag"] == RELEASE_TAG
    assert marker["published_repo"] == (route.published_repo or ILP.DEFAULT_PUBLISHED_REPO)
    assert marker["backend_request"] == "auto"
    assert marker["prebuilt_fallback_used"] is False
    assert ILP._marker_install_fingerprint(marker) == marker["install_fingerprint"]
    assert (
        ILP._expected_release_tag_without_plan(
            marker, "latest", PUBLISHED_REPO, "", host = route.host
        )
        == RELEASE_TAG
    )
    assert ILP._marker_backend_fits_host(marker, route.host) is True
    assert ILP._install_tree_is_usable(install_dir, route.host) is True
    assert ILP._kept_install_payload_is_healthy(install_dir, route.host) is True
    assert ILP._runtime_files_match(install_dir, route.host, marker) is True
    assert ILP._diffusion_visual_server_missing_for_marker(install_dir, route.host, marker) is False
    assert ILP._runtime_preference_moved(marker, route.host) is False
    assert marker["host_profile"] != host_profile(route.host)
    return marker


@pytest.mark.parametrize("row", GPU_ROWS)
def test_adding_a_gpu_is_rejected_by_the_host_profile_and_nothing_else(
    tmp_path, probe, monkeypatch, row
):
    cell = _cpu_cell(row)
    after = make_host(**ROWS[row], **NVIDIA_CUDA12)
    install_dir = moved(tmp_path, probe, cell, after, cuda_lines = ("cuda12",), torch_line = None)
    assert check(install_dir) is False
    marker = _assert_everything_but_the_host_still_matches(install_dir, after)
    monkeypatch.setattr(ILP, "host_profile", lambda _host: marker["host_profile"])
    assert (
        check(install_dir) is True
    ), "without the host_profile guard this box keeps its CPU bundle after gaining a GPU"


@pytest.mark.parametrize("row", GPU_ROWS)
def test_a_cuda_line_move_is_rejected_by_the_host_profile_and_nothing_else(
    tmp_path, probe, monkeypatch, row
):
    cell = _cell(row, "nvidia-cuda12")
    after = make_host(**ROWS[row], **NVIDIA_CUDA13)
    install_dir = moved(
        tmp_path, probe, cell, after, cuda_lines = ("cuda13",), torch_line = cell.runtime_line
    )
    assert check(install_dir) is False
    marker = _assert_everything_but_the_host_still_matches(install_dir, after)
    monkeypatch.setattr(ILP, "host_profile", lambda _host: marker["host_profile"])
    assert (
        check(install_dir) is True
    ), "without the host_profile guard this box keeps its cuda12 bundle after moving to cuda13"


def _tuples_in(value) -> bool:
    if isinstance(value, tuple):
        return True
    if isinstance(value, dict):
        return any(_tuples_in(item) for item in value.values())
    if isinstance(value, list):
        return any(_tuples_in(item) for item in value)
    return False


@pytest.mark.parametrize(("row", "column"), REACHABLE, ids = REACHABLE_IDS)
def test_a_profile_written_to_a_marker_reads_back_equal_to_a_fresh_one(
    tmp_path, probe, row, column
):
    cell = _cell(row, column)
    install_dir = install_cell(tmp_path, probe, cell)
    recorded = marker_of(install_dir)["host_profile"]
    fresh = host_profile(route_for(cell.host).host)
    assert recorded == fresh, cell.cell_id
    # A tuple reads back from JSON as a list and never compares equal.
    assert not _tuples_in(fresh), f"{cell.cell_id}: a tuple would never read back equal"
    assert json.loads(json.dumps(fresh)) == fresh, cell.cell_id


@pytest.mark.parametrize(("row", "column"), REACHABLE, ids = REACHABLE_IDS)
def test_every_profile_field_is_present_in_every_cell(tmp_path, probe, row, column):
    """Absent and null compare differently."""
    cell = _cell(row, column)
    probe.set_from(cell)
    profile = host_profile(route_for(cell.host).host)
    assert set(profile) == {
        "machine",
        "has_usable_nvidia",
        "has_physical_nvidia",
        "driver_cuda_version",
        "compute_caps",
        "has_rocm",
        "rocm_runtime",
        "rocm_gfx_target",
        "rocm_gfx_targets",
        "has_intel_gpu",
        "has_amd_gpu_without_rocm",
        "macos_version",
        "cuda_runtime_lines",
    }, cell.cell_id


def test_the_tuple_valued_fields_survive_the_marker_round_trip(tmp_path, probe):
    cuda = _cell("linux", "nvidia-cuda12")
    cuda_marker = marker_of(install_cell(tmp_path, probe, cuda, name = "cuda"))["host_profile"]
    assert cuda_marker["driver_cuda_version"] == [12, 8]
    assert cuda_marker["compute_caps"] == ["8.9"]
    assert cuda_marker["cuda_runtime_lines"] == ["cuda12"]

    rocm = _cell("linux", "amd-rocm")
    rocm_marker = marker_of(install_cell(tmp_path, probe, rocm, name = "rocm"))["host_profile"]
    assert rocm_marker["rocm_runtime"] == [6, 2]
    assert rocm_marker["rocm_gfx_target"] == "gfx1100"
    assert rocm_marker["rocm_gfx_targets"] == ["gfx1100"]

    mac = _cell("macos-arm64", "metal")
    mac_marker = marker_of(install_cell(tmp_path, probe, mac, name = "mac"))["host_profile"]
    assert mac_marker["macos_version"] == [15, 5]
    assert mac_marker["machine"] == "arm64"

    for cell, parsed in ((cuda, cuda_marker), (rocm, rocm_marker), (mac, mac_marker)):
        probe.set_from(cell)
        assert parsed == host_profile(route_for(cell.host).host), cell.cell_id


def test_a_marker_with_no_host_profile_cannot_answer_and_takes_the_full_path(tmp_path, probe):
    cell = _cell("linux", "nvidia-cuda12")
    install_dir = install_cell(tmp_path, probe, cell)
    assert check(install_dir) is True
    marker = marker_of(install_dir)
    marker.pop("host_profile")
    (install_dir / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps(marker, indent = 2) + "\n", encoding = "utf-8"
    )
    assert check(install_dir) is False


def test_two_different_boxes_never_record_the_same_profile(probe):
    owner_of_profile: dict[str, str] = {}
    profile_of_cell: dict[str, str] = {}
    for row, column in REACHABLE:
        cell = _cell(row, column)
        probe.set_from(cell)
        key = json.dumps(host_profile(route_for(cell.host).host), sort_keys = True)
        profile_of_cell[cell.cell_id] = key
        if row == "wsl":
            assert key == profile_of_cell[f"linux-{column}"], "WSL must read exactly as Linux"
            continue
        clash = owner_of_profile.get(key)
        assert clash is None, f"{cell.cell_id} records the same profile as {clash}"
        owner_of_profile[key] = cell.cell_id
