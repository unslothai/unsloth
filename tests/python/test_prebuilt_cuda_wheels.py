# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Workflow wheel names must equal what the resolver asks for, or installs 404; override is cu13 only."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "prebuilt-cuda-wheels.yml"
SCRIPTS = REPO / ".github" / "scripts"

sys.path.insert(0, str(REPO / "studio"))
sys.path.insert(0, str(REPO / "studio" / "backend"))

from utils import wheel_utils  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prebuilt_wheels = _load("prebuilt_wheels", SCRIPTS / "prebuilt_wheels.py")
prebuilt_wheels_shard = _load("prebuilt_wheels_shard", SCRIPTS / "prebuilt_wheels_shard.py")


def env(
    *,
    torch_mm: str = "2.13",
    cuda_major: str = "13",
    cxx11abi: str = "TRUE",
    python_tag: str = "cp313",
    platform_tag: str = "linux_x86_64",
) -> dict[str, str]:
    """The shape probe_torch_wheel_env() returns, with the fields the resolvers read."""
    return {
        "torch_mm": torch_mm,
        "cuda_major": cuda_major,
        "cxx11abi": cxx11abi,
        "python_tag": python_tag,
        "platform_tag": platform_tag,
        "torch_version": f"{torch_mm}.0+cu{cuda_major}0",
        "cuda_version": "13.0",
    }


OUR_BASE = "https://github.com/unslothai/unsloth/releases/download/prebuilt-wheels-cu13/"


def triggers(doc: dict) -> dict:
    """PyYAML is YAML 1.1, where a bare `on:` key parses as the boolean True."""
    return doc.get(True) if True in doc else doc.get("on")


class TestWorkflowAndResolverAgree:
    def test_every_cell_the_workflow_builds_is_what_the_resolver_asks_for(self):
        """Nothing else checks the workflow's wheel name matches the installer's download; a
        mismatch is a 404. The resolver asks only for the interpreters published (cp313: the
        workflow's default), not every one the workflow could be dispatched to build."""
        checked = 0
        for package, spec in prebuilt_wheels.SPECS.items():
            for torch_version in prebuilt_wheels.TORCH_VERSIONS:
                for python_version in prebuilt_wheels.PYTHON_VERSIONS:
                    built = prebuilt_wheels.wheel_name(package, torch_version, python_version)
                    url = wheel_utils.unsloth_prebuilt_wheel_url(
                        filename_prefix = spec["dist"],
                        env = env(
                            torch_mm = prebuilt_wheels.torch_minor(torch_version),
                            python_tag = prebuilt_wheels.python_tag(python_version),
                        ),
                    )
                    if python_version not in prebuilt_wheels.DEFAULT_PYTHON:
                        assert url is None, (package, torch_version, python_version)
                        continue
                    assert url is not None, (package, torch_version, python_version)
                    assert url.rsplit("/", 1)[1] == built
                    assert url.startswith(OUR_BASE)
                    checked += 1
        # 3 packages x 2 torch minors x cp313; guards against an emptied table.
        assert checked == 6

    def test_every_url_the_resolver_can_emit_is_a_published_cell(self):
        """Every URL the resolver emits must be a published cell, or it is a 404 in front of the
        fallback."""
        published = set()
        for platform in prebuilt_wheels.PLATFORMS:
            for torch_version in prebuilt_wheels._platform_torches(platform):
                packages = prebuilt_wheels._platform_packages(platform, torch_version)
                torch_mm = prebuilt_wheels.torch_minor(torch_version)
                extra = wheel_utils._UNSLOTH_PREBUILT_EXTRA_CELLS.get((platform, torch_mm))
                pythons = (
                    prebuilt_wheels.DEFAULT_PYTHON
                    if extra is None
                    else tuple(
                        v
                        for v in prebuilt_wheels.PYTHON_VERSIONS
                        if prebuilt_wheels.python_tag(v) in extra
                    )
                )
                for package in packages:
                    # flash-attn on win_arm64 is published for every interpreter it is built for.
                    shared = package in prebuilt_wheels._platform(platform, "shared_device_code")
                    for python_version in (
                        prebuilt_wheels._platform_pythons(platform, package) if shared else pythons
                    ):
                        published.add(
                            prebuilt_wheels.wheel_name(
                                package, torch_version, python_version, platform
                            )
                        )
        emitted = set()
        for platform in (
            "linux_x86_64",
            "linux_aarch64",
            "win_amd64",
            "win_arm64",
            "macosx_14_0_arm64",
        ):
            for torch_mm in ("2.6", "2.9", "2.10", "2.11", "2.12", "2.13", "2.14", "2.15", "2.16"):
                for python_tag in ("cp310", "cp311", "cp312", "cp313", "cp314"):
                    for cuda_version in ("12.8", "13.0", "13.4"):
                        for spec in prebuilt_wheels.SPECS.values():
                            probe = env(
                                torch_mm = torch_mm,
                                cuda_major = cuda_version.split(".")[0],
                                python_tag = python_tag,
                                platform_tag = platform,
                            )
                            probe["cuda_version"] = cuda_version
                            url = wheel_utils.unsloth_prebuilt_wheel_url(
                                filename_prefix = spec["dist"], env = probe
                            )
                            if url is not None:
                                assert url.startswith(OUR_BASE)
                                emitted.add(url.rsplit("/", 1)[1])
        assert emitted, "the resolver emitted nothing"
        assert emitted <= published, sorted(emitted - published)

    @pytest.mark.parametrize(
        "platform, torch_mm, python_tag, cuda_version",
        [
            ("linux_x86_64", "2.13", "cp312", "13.0"),
            ("linux_x86_64", "2.14", "cp310", "13.0"),
            ("linux_x86_64", "2.13", "cp311", "13.0"),
            ("win_arm64", "2.14", "cp311", "13.4"),
            ("win_arm64", "2.14", "cp312", "13.4"),
        ],
    )
    def test_unpublished_interpreters_resolve_to_nothing(
        self, platform, torch_mm, python_tag, cuda_version
    ):
        probe = env(torch_mm = torch_mm, python_tag = python_tag, platform_tag = platform)
        probe["cuda_version"] = cuda_version
        for prefix in ("causal_conv1d", "mamba_ssm"):
            assert wheel_utils.unsloth_prebuilt_wheel_url(filename_prefix = prefix, env = probe) is None
            # Nor an upstream URL: there is no upstream asset for torch 2.13+ either.
            assert (
                wheel_utils.direct_wheel_url(
                    filename_prefix = prefix,
                    package_version = "1.6.1",
                    release_tag = "v1.6.1.post4",
                    release_base_url = "https://github.com/Dao-AILab/causal-conv1d/releases/download",
                    env = probe,
                )
                is None
            )

    @pytest.mark.parametrize("cuda_major", ["12", "13"])
    def test_no_upstream_url_for_torch_213_and_later(self, cuda_major):
        probe = env(torch_mm = "2.13", cuda_major = cuda_major, python_tag = "cp312")
        assert (
            wheel_utils.direct_wheel_url(
                filename_prefix = "mamba_ssm",
                package_version = "2.3.1",
                release_tag = "v2.3.1",
                release_base_url = "https://github.com/state-spaces/mamba/releases/download",
                env = probe,
            )
            is None
        )
        # torch 2.12: cu12 keeps its upstream (2.10 reuse) URL, cu13 takes ours.
        url = wheel_utils.direct_wheel_url(
            filename_prefix = "mamba_ssm",
            package_version = "2.3.1",
            release_tag = "v2.3.1",
            release_base_url = "https://github.com/state-spaces/mamba/releases/download",
            env = env(torch_mm = "2.12", cuda_major = cuda_major, python_tag = "cp312"),
        )
        if cuda_major == "13":
            assert url == (
                f"{OUR_BASE}mamba_ssm-2.3.2.post1+cu13torch2.12cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
            )
        else:
            assert url.endswith("torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl")

    def test_the_versions_published_are_the_versions_resolved(self):
        for package, spec in prebuilt_wheels.SPECS.items():
            assert wheel_utils._UNSLOTH_PREBUILT_VERSIONS[spec["dist"]] == spec["version"], package

    def test_every_extra_cell_the_workflow_builds_is_what_the_resolver_asks_for(self):
        """torch 2.10 to 2.12 (every package on win_amd64, causal-conv1d and mamba-ssm on Linux):
        outside TORCH_VERSIONS, so the class above does not see them."""
        checked = 0
        for (platform, torch_mm), pythons in wheel_utils._UNSLOTH_PREBUILT_EXTRA_CELLS.items():
            built_torches = prebuilt_wheels._platform_torches(platform)
            torch_version = next(v for v in built_torches if v.startswith(f"{torch_mm}."))
            assert torch_version not in prebuilt_wheels.TORCH_VERSIONS
            for python_version in prebuilt_wheels.PYTHON_VERSIONS:
                tag = prebuilt_wheels.python_tag(python_version)
                for package, spec in prebuilt_wheels.SPECS.items():
                    url = wheel_utils.unsloth_prebuilt_wheel_url(
                        filename_prefix = spec["dist"],
                        env = env(
                            torch_mm = torch_mm,
                            python_tag = tag,
                            platform_tag = platform,
                        ),
                    )
                    built_here = prebuilt_wheels._platform_packages(platform, torch_version)
                    if tag not in pythons or package not in built_here:
                        assert url is None, (platform, torch_mm, tag, package)
                        continue
                    built = prebuilt_wheels.wheel_name(
                        package, torch_version, python_version, platform
                    )
                    assert url == f"{OUR_BASE}{built}"
                    checked += 1
        # win_amd64: 3 torches x 3 interpreters x 3 packages; Linux x86_64 and aarch64: 3 x 3 x 2.
        assert checked == 27 + 36
        extra = {
            (platform, prebuilt_wheels.torch_minor(v))
            for platform in prebuilt_wheels.PLATFORMS
            for v in prebuilt_wheels._platform_torches(platform)
            if v not in prebuilt_wheels.TORCH_VERSIONS
        }
        # The resolver only asks for cells the workflow builds. A new cell is built and published
        # before the resolver asks for it, so users never get a 404 in between.
        assert set(wheel_utils._UNSLOTH_PREBUILT_EXTRA_CELLS) <= extra

    def test_linux_older_torches_keep_upstream_flash_attn(self):
        """Upstream flash-attn 2.8.1 for torch 2.10 (125 MB, no PTX) is smaller than ours there."""
        for platform in ("linux_x86_64", "linux_aarch64"):
            for torch_mm in ("2.10", "2.11", "2.12"):
                probe = env(torch_mm = torch_mm, python_tag = "cp312", platform_tag = platform)
                assert (
                    wheel_utils.unsloth_prebuilt_wheel_url(filename_prefix = "flash_attn", env = probe)
                    is None
                )
                for prefix in ("causal_conv1d", "mamba_ssm"):
                    url = wheel_utils.unsloth_prebuilt_wheel_url(filename_prefix = prefix, env = probe)
                    assert url is not None and url.startswith(OUR_BASE)
                    assert url.endswith(f"torch{torch_mm}cxx11abiTRUE-cp312-cp312-{platform}.whl")
                # cu12 torch and unpublished interpreters keep upstream's wheels.
                for other in (
                    env(
                        torch_mm = torch_mm,
                        python_tag = "cp312",
                        platform_tag = platform,
                        cuda_major = "12",
                    ),
                    env(torch_mm = torch_mm, python_tag = "cp310", platform_tag = platform),
                ):
                    assert (
                        wheel_utils.unsloth_prebuilt_wheel_url(
                            filename_prefix = "mamba_ssm", env = other
                        )
                        is None
                    )

    def test_the_two_torch_tables_are_the_same_set(self):
        built = {prebuilt_wheels.torch_minor(version) for version in prebuilt_wheels.TORCH_VERSIONS}
        assert built == set(wheel_utils._UNSLOTH_PREBUILT_TORCH_MM)

    def test_the_release_tag_the_workflow_defaults_to_is_the_one_we_resolve(self):
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
        default = triggers(workflow)["workflow_dispatch"]["inputs"]["release_tag"]["default"]
        assert default == wheel_utils.UNSLOTH_PREBUILT_RELEASE_TAG


class TestOverrideScope:
    @pytest.mark.parametrize("torch_mm", ["2.13", "2.14"])
    @pytest.mark.parametrize(
        "prefix,version",
        [("flash_attn", "2.8.4"), ("causal_conv1d", "1.7.0"), ("mamba_ssm", "2.3.2.post1")],
    )
    def test_exact_url(self, torch_mm, prefix, version):
        url = wheel_utils.unsloth_prebuilt_wheel_url(
            filename_prefix = prefix, env = env(torch_mm = torch_mm)
        )
        assert url == (
            f"{OUR_BASE}{prefix}-{version}+cu13torch{torch_mm}"
            "cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )

    @pytest.mark.parametrize("torch_mm", ["2.15", "2.16"])
    def test_newer_torch_is_served_the_torch_2_14_assets(self, torch_mm):
        url = wheel_utils.unsloth_prebuilt_wheel_url(
            filename_prefix = "flash_attn", env = env(torch_mm = torch_mm)
        )
        assert (
            url
            == f"{OUR_BASE}flash_attn-2.8.4+cu13torch2.14cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )

    @pytest.mark.parametrize("torch_mm", ["2.4", "2.9", "2.10", "2.11", "2.12", "2.17", "3.0"])
    def test_other_torch_minors_are_not_ours(self, torch_mm):
        assert (
            wheel_utils.unsloth_prebuilt_wheel_url(
                filename_prefix = "flash_attn", env = env(torch_mm = torch_mm)
            )
            is None
        )

    # win_amd64, win_arm64 and linux_aarch64 are published too; their own tests cover them.
    @pytest.mark.parametrize("platform_tag", ["macosx_11_0_arm64", "linux_armv7l"])
    def test_no_wheel_for_an_unbuilt_platform(self, platform_tag):
        assert (
            wheel_utils.unsloth_prebuilt_wheel_url(
                filename_prefix = "mamba_ssm", env = env(platform_tag = platform_tag)
            )
            is None
        )

    @pytest.mark.parametrize("cuda_major", ["11", "12", "14", ""])
    def test_only_cuda_13(self, cuda_major):
        assert (
            wheel_utils.unsloth_prebuilt_wheel_url(
                filename_prefix = "mamba_ssm", env = env(cuda_major = cuda_major)
            )
            is None
        )

    def test_only_cxx11_abi_true(self):
        assert (
            wheel_utils.unsloth_prebuilt_wheel_url(
                filename_prefix = "flash_attn", env = env(cxx11abi = "FALSE")
            )
            is None
        )

    def test_unknown_package_is_not_ours(self):
        assert wheel_utils.unsloth_prebuilt_wheel_url(filename_prefix = "xformers", env = env()) is None

    def test_no_env_is_not_ours(self):
        assert (
            wheel_utils.unsloth_prebuilt_wheel_url(filename_prefix = "flash_attn", env = None) is None
        )

    @pytest.mark.parametrize(
        "python_tag, published", [("cp311", False), ("cp312", False), ("cp313", True)]
    )
    def test_only_the_interpreters_published(self, python_tag, published):
        url = wheel_utils.unsloth_prebuilt_wheel_url(
            filename_prefix = "flash_attn", env = env(python_tag = python_tag)
        )
        if published:
            assert url is not None and f"-{python_tag}-{python_tag}-" in url
        else:
            assert url is None


class TestBackwardsCompatible:
    def test_torch_210_still_resolves_upstream_flash_attn(self):
        url = wheel_utils.flash_attn_wheel_url(env(torch_mm = "2.10"))
        assert url == (
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/"
            "flash_attn-2.8.1+cu13torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )

    @pytest.mark.parametrize("torch_mm", ["2.11", "2.12"])
    def test_the_torch210_reuse_window_is_untouched(self, torch_mm):
        assert wheel_utils.prebuilt_wheel_torch_mm(torch_mm) == "2.10"
        url = wheel_utils.flash_attn_wheel_url(env(torch_mm = torch_mm))
        assert "torch2.10" in url
        assert "Dao-AILab" in url

    def test_torch_29_still_resolves_upstream(self):
        url = wheel_utils.flash_attn_wheel_url(env(torch_mm = "2.9"))
        assert "Dao-AILab/flash-attention/releases/download/v2.8.3/" in url
        assert "torch2.9" in url

    def test_upstream_causal_conv1d_url_is_unchanged_on_212_cu12_and_cp310(self):
        for cuda_major, python_tag in (("12", "cp313"), ("13", "cp310")):
            url = wheel_utils.direct_wheel_url(
                filename_prefix = "causal_conv1d",
                package_version = "1.6.1",
                release_tag = "v1.6.1.post4",
                release_base_url = "https://github.com/Dao-AILab/causal-conv1d/releases/download",
                env = env(torch_mm = "2.12", cuda_major = cuda_major, python_tag = python_tag),
            )
            assert url == (
                "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.1.post4/"
                f"causal_conv1d-1.6.1+cu{cuda_major}torch2.10cxx11abiTRUE-{python_tag}-{python_tag}"
                "-linux_x86_64.whl"
            )

    def test_212_cu13_takes_our_causal_conv1d(self):
        url = wheel_utils.direct_wheel_url(
            filename_prefix = "causal_conv1d",
            package_version = "1.6.1",
            release_tag = "v1.6.1.post4",
            release_base_url = "https://github.com/Dao-AILab/causal-conv1d/releases/download",
            env = env(torch_mm = "2.12"),
        )
        assert (
            url
            == f"{OUR_BASE}causal_conv1d-1.7.0+cu13torch2.12cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )

    def test_213_takes_over_the_same_call(self):
        """Same call site, same arguments, different answer only for the new minors."""
        url = wheel_utils.direct_wheel_url(
            filename_prefix = "causal_conv1d",
            package_version = "1.6.1",
            release_tag = "v1.6.1.post4",
            release_base_url = "https://github.com/Dao-AILab/causal-conv1d/releases/download",
            env = env(torch_mm = "2.13"),
        )
        assert (
            url
            == f"{OUR_BASE}causal_conv1d-1.7.0+cu13torch2.13cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )

    def test_a_windows_env_never_reaches_an_upstream_name(self):
        """No upstream release publishes a Windows asset, so a name built for one could only 404."""
        url = wheel_utils.direct_wheel_url(
            filename_prefix = "something_else",
            package_version = "1.0",
            release_tag = "v1.0",
            release_base_url = "https://example.invalid/download",
            env = env(torch_mm = "2.13", platform_tag = "win_amd64"),
        )
        assert url is None

    def test_no_cuda_still_resolves_to_nothing(self):
        assert (
            wheel_utils.direct_wheel_url(
                filename_prefix = "flash_attn",
                package_version = "2.8.1",
                release_tag = "v2.8.1",
                release_base_url = "https://example.invalid/download",
                env = env(cuda_major = ""),
            )
            is None
        )


class TestMatrix:
    def test_defaults_are_both_torch_minors_on_cp313(self):
        include = prebuilt_wheels.build_matrix()
        # 3 packages x 2 torch minors, on each of the two platforms.
        assert len(include) == 12
        assert {cell["torch"] for cell in include} == {"2.13.0", "2.14.0"}
        assert {cell["python_tag"] for cell in include} == {"cp313"}
        assert {cell["package"] for cell in include} == set(prebuilt_wheels.SPECS)
        assert {cell["platform"] for cell in include} == {"linux_x86_64", "win_amd64"}
        for platform in ("linux_x86_64", "win_amd64"):
            assert len([cell for cell in include if cell["platform"] == platform]) == 6

    def test_extra_interpreters_are_separate_cells(self):
        include = prebuilt_wheels.build_matrix(pythons = "3.11,3.12,3.13")
        assert len(include) == 36
        assert len({cell["wheel_name"] for cell in include}) == 36

    def test_one_torch_minor_at_a_time(self):
        include = prebuilt_wheels.build_matrix(torches = "2.14.0")
        assert {cell["torch_mm"] for cell in include} == {"2.14"}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"packages": "flash-attn; rm -rf /"},
            {"packages": "torchvision"},
            {"torches": "2.9.0"},
            {"torches": "$(whoami)"},
            {"pythons": "3.9"},
            {"pythons": "3.13 && curl evil"},
        ],
    )
    def test_anything_not_on_the_allowlist_is_refused(self, kwargs):
        with pytest.raises(SystemExit):
            prebuilt_wheels.build_matrix(**kwargs)

    def test_every_cell_carries_what_the_steps_read(self):
        needed = {
            "package",
            "dist",
            "version",
            "repo",
            "ref",
            "submodules",
            "patch",
            "torch",
            "torch_mm",
            "python",
            "python_tag",
            "cuda_tag",
            "abi",
            "max_jobs",
            "nvcc_threads",
            "build_timeout",
            "build_env",
            "import_names",
            "wheel_name",
            "label",
        }
        for cell in prebuilt_wheels.build_matrix(pythons = "3.11,3.12,3.13"):
            assert needed <= set(cell), needed - set(cell)

    def test_sources_are_pinned_to_a_commit(self):
        """A branch or a floating tag would make a rebuild silently different from the last one,
        which for a signed binary is the one property worth keeping."""
        for package, spec in prebuilt_wheels.SPECS.items():
            assert re.fullmatch(r"[0-9a-f]{40}", spec["ref"]), (package, spec["ref"])

    def test_the_build_env_is_name_equals_value_pairs_only(self):
        """The workflow `export`s these. Anything with a space or a shell metacharacter in it
        would be an injection with a constant on the other end, which is still an injection."""
        for cell in prebuilt_wheels.build_matrix():
            for pair in cell["build_env"].split(" "):
                assert re.fullmatch(r"[A-Z0-9_]+=[A-Za-z0-9_;.,-]+", pair), pair

    def test_force_build_is_set_for_every_package(self):
        """Without it each setup.py downloads an upstream wheel and repackages it, which for
        torch 2.13 means publishing the very binary that does not load."""
        for package, spec in prebuilt_wheels.SPECS.items():
            forced = [key for key in spec["env"] if key.endswith("FORCE_BUILD")]
            assert len(forced) == 1, package
            assert spec["env"][forced[0]] == "TRUE", package

    def test_mamba_keeps_the_cuda_kernels(self):
        """MAMBA_KEEP_CUDA_BUILD is opt-in upstream, and selective_scan_cuda -- the extension
        whose missing symbols are the entire problem -- is absent from the wheel without it."""
        assert prebuilt_wheels.SPECS["mamba-ssm"]["env"]["MAMBA_KEEP_CUDA_BUILD"] == "TRUE"
        assert "selective_scan_cuda" in prebuilt_wheels.SPECS["mamba-ssm"]["import_names"]

    def test_flash_attn_archs_cover_what_we_claim(self):
        archs = prebuilt_wheels.SPECS["flash-attn"]["env"]["FLASH_ATTN_CUDA_ARCHS"].split(";")
        # 86 and 89 run on the forward-compatible 80 cubin; listing them adds full passes.
        assert archs == ["80", "90", "100", "120"]


class TestWheelNames:
    def test_the_local_version_segment_is_upstreams(self):
        """Byte for byte what Dao-AILab and state-spaces put in their own release assets, so a
        wheel of ours drops into any tooling that already pattern-matches theirs."""
        assert (
            prebuilt_wheels.wheel_name("flash-attn", "2.13.0", "3.13")
            == "flash_attn-2.8.4+cu13torch2.13cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
        )
        assert (
            prebuilt_wheels.wheel_name("mamba-ssm", "2.14.0", "3.12")
            == "mamba_ssm-2.3.2.post1+cu13torch2.14cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        )
        assert (
            prebuilt_wheels.wheel_name("causal-conv1d", "2.13.0", "3.11")
            == "causal_conv1d-1.7.0+cu13torch2.13cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
        )

    def test_round_trip(self):
        for package in prebuilt_wheels.SPECS:
            name = prebuilt_wheels.wheel_name(package, "2.14.0", "3.13")
            parsed = prebuilt_wheels.parse_wheel_name(name)
            assert parsed["package"] == package
            assert parsed["torch"] == "2.14"
            assert parsed["python"] == "cp313"
            assert parsed["abi"] == "TRUE"

    @pytest.mark.parametrize(
        "name",
        [
            "SHA256SUMS",
            "flash_attn-2.8.4+cu13torch2.13cxx11abiTRUE-cp313-cp313-linux_x86_64.whl.sigstore.json",
            "flash_attn-2.8.1+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
            "torch-2.13.0-cp313-cp313-linux_x86_64.whl",
        ],
    )
    def test_things_that_are_not_our_wheels_are_not_parsed_as_wheels(self, name):
        assert prebuilt_wheels.parse_wheel_name(name) is None


class TestReleaseNotes:
    def _notes(self):
        entries = [
            (f"{index:064x}", prebuilt_wheels.wheel_name(package, torch, "3.13"))
            for index, (package, torch) in enumerate(
                (package, torch)
                for torch in prebuilt_wheels.TORCH_VERSIONS
                for package in prebuilt_wheels.SPECS
            )
        ]
        entries.append(("deadbeef", "SHA256SUMS"))
        return prebuilt_wheels.render_notes(
            entries, tag = "prebuilt-wheels-cu13", repo = "unslothai/unsloth"
        )

    def test_the_body_is_one_sentence_naming_what_is_attached(self):
        assert self._notes() == (
            "Prebuilt Linux x86_64 CUDA 13 wheels for flash-attn 2.8.4, causal-conv1d 1.7.0 and "
            "mamba-ssm 2.3.2.post1, built for PyTorch 2.13 and 2.14 on Python 3.13.\n"
        )

    def test_it_describes_only_the_assets_present(self):
        notes = prebuilt_wheels.render_notes(
            [("0" * 64, prebuilt_wheels.wheel_name("mamba-ssm", "2.14.0", "3.12"))],
            tag = "t",
            repo = "o/r",
        )
        assert notes == (
            "Prebuilt Linux x86_64 CUDA 13 wheels for mamba-ssm 2.3.2.post1, "
            "built for PyTorch 2.14 on Python 3.12.\n"
        )

    def test_an_empty_release_says_so(self):
        notes = prebuilt_wheels.render_notes([("deadbeef", "SHA256SUMS")], tag = "t", repo = "o/r")
        assert notes == "No wheels are attached to this release yet.\n"


class TestMambaPatch:
    SOURCE = """
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "nvcc": ["-O3", "-std=c++17"],
}
other = {
    "cxx": ["-O3", "-std=c++17"],
    "nvcc": ["-O3", "-std=c++17"],
}
"""

    def _run(self, tmp_path, source):
        setup = tmp_path / "setup.py"
        setup.write_text(source, encoding = "utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "patch_mamba_cxx20.py"), str(setup)],
            capture_output = True,
            text = True,
        )
        return result, setup

    def test_it_patches_all_four(self, tmp_path):
        result, setup = self._run(tmp_path, self.SOURCE)
        assert result.returncode == 0, result.stderr
        patched = setup.read_text(encoding = "utf-8")
        assert patched.count('"-std=c++20"') == 4
        assert '"-std=c++17"' not in patched

    def test_it_is_idempotent(self, tmp_path):
        result, setup = self._run(tmp_path, self.SOURCE)
        assert result.returncode == 0
        again = subprocess.run(
            [sys.executable, str(SCRIPTS / "patch_mamba_cxx20.py"), str(setup)],
            capture_output = True,
            text = True,
        )
        assert again.returncode == 0, again.stderr
        assert "nothing to do" in again.stdout
        assert setup.read_text(encoding = "utf-8").count('"-std=c++20"') == 4

    def test_an_upstream_change_fails_loudly(self, tmp_path):
        """If upstream makes this change itself, or moves to c++23, the run must stop rather
        than build something nobody chose."""
        result, _ = self._run(tmp_path, self.SOURCE.replace('"-std=c++17"', '"-std=c++23"', 2))
        assert result.returncode == 1
        assert "expected 4 occurrences" in result.stderr

    def test_a_missing_file_fails(self, tmp_path):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "patch_mamba_cxx20.py"), str(tmp_path / "nope.py")],
            capture_output = True,
            text = True,
        )
        assert result.returncode == 1


@pytest.fixture(scope = "module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))


class TestWorkflow:
    def test_dispatch_only(self, workflow):
        """Signs and releases as us, so pull_request or push triggers would let forks reach it."""
        assert set(triggers(workflow)) == {"workflow_dispatch"}

    def test_publishing_is_opt_in(self, workflow):
        """Publishing is opt-in, since the expensive, irreversible half must be asked for."""
        inputs = triggers(workflow)["workflow_dispatch"]["inputs"]
        assert inputs["publish"]["default"] is False
        assert inputs["gpu_smoke"]["default"] is False
        assert "inputs.publish &&" in workflow["jobs"]["publish"]["if"]
        assert "inputs.gpu_smoke &&" in workflow["jobs"]["gpu-smoke"]["if"]

    def test_only_publish_can_write_contents(self, workflow):
        assert workflow["permissions"] == {"contents": "read"}
        for name, job in workflow["jobs"].items():
            permissions = job.get("permissions", {})
            if name == "publish":
                assert permissions == {"contents": "write"}
            else:
                assert permissions.get("contents", "read") == "read", name

    def test_only_the_sign_job_gets_an_oidc_token(self, workflow):
        for name, job in workflow["jobs"].items():
            permissions = job.get("permissions", {})
            expected = "write" if name == "sign" else None
            assert permissions.get("id-token") == expected, name
            assert permissions.get("attestations") == expected, name

    def test_the_signing_job_names_the_gateable_environment(self, workflow):
        assert workflow["jobs"]["sign"]["environment"] == "release-signing"

    def test_the_publish_job_builds_nothing(self, workflow):
        """contents: write and a compiler in the same job is how a poisoned build reaches a
        release. The publish job only downloads an artifact and uploads it."""
        steps = workflow["jobs"]["publish"]["steps"]
        body = json.dumps(steps)
        assert "setup.py" not in body
        assert "pip install" not in body

    def test_it_never_becomes_the_latest_release(self, workflow):
        """Installers resolve the latest release, which a wheelhouse tag must not take."""
        body = json.dumps(workflow["jobs"]["publish"]["steps"])
        assert body.count("--latest=false") == 3
        assert "gh release create" in body
        assert "--clobber" in body

    def test_every_action_is_pinned_to_a_sha(self, workflow):
        for name, job in workflow["jobs"].items():
            for step in job["steps"]:
                uses = step.get("uses")
                if uses is None or uses.startswith("./"):
                    continue
                assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", uses), (name, uses)

    def test_it_signs_with_sigstore_and_attests_provenance(self, workflow):
        uses = [step.get("uses", "") for step in workflow["jobs"]["sign"]["steps"]]
        assert any(u.startswith("sigstore/gh-action-sigstore-python@") for u in uses)
        assert any(u.startswith("actions/attest-build-provenance@") for u in uses)

    def test_the_signature_is_verified_in_the_same_job(self, workflow):
        """The bundle must verify against the identity the release notes tell people to use."""
        step = next(
            step
            for step in workflow["jobs"]["sign"]["steps"]
            if step.get("uses", "").startswith("sigstore/")
        )
        assert step["with"]["verify"] is True
        identity = step["with"]["verify-cert-identity"]
        assert ".github/workflows/prebuilt-cuda-wheels.yml@" in identity
        assert step["with"]["verify-oidc-issuer"] == "https://token.actions.githubusercontent.com"

    def test_the_build_job_gates_on_the_import(self, workflow):
        """The import check is the point of the release. If it ever becomes informational this
        workflow publishes exactly the broken wheels it exists to replace."""
        smoke = next(
            step
            for step in workflow["jobs"]["build"]["steps"]
            if step.get("name", "").startswith("Smoke test")
        )
        assert "continue-on-error" not in smoke
        assert "importlib.import_module" in smoke["run"]

    def test_the_smoke_venv_takes_its_dependencies_from_the_wheel_metadata(self, workflow):
        """A hand-kept dependency list failed the run twice (einops, then huggingface_hub).
        The venv installs what the wheel's own METADATA declares, minus torch and the two
        sibling packages, under a constraints file so torch can never be swapped."""
        smoke = next(
            step
            for step in workflow["jobs"]["build"]["steps"]
            if step.get("name", "").startswith("Smoke test")
        )
        run = smoke["run"]
        assert "Requires-Dist" in run
        assert '"torch", "flash-attn"' in run and '"mamba-ssm"' in run and '"causal-conv1d"' in run
        assert "--constraint" in run
        assert "pip freeze | grep -E '^(torch|triton)=='" in run
        assert "--no-deps" in run.split("importlib.import_module")[0]
        lines = run.splitlines()
        start = next(i for i, line in enumerate(lines) if line.endswith("<<'PY'"))
        end = next(i for i, line in enumerate(lines) if line == "PY")
        compile("\n".join(lines[start + 1 : end]), "<smoke>", "exec")

    def test_the_build_runs_on_the_older_ubuntu(self, workflow):
        """The wheels are tagged linux_x86_64, which pip installs without a glibc check, so the
        runner's glibc is the real compatibility floor. The runner now comes from the cell."""
        assert workflow["jobs"]["build"]["runs-on"] == "${{ matrix.runner }}"
        assert prebuilt_wheels.PLATFORMS["linux_x86_64"]["runner"] == "ubuntu-22.04"
        for cell in prebuilt_wheels.build_matrix(platforms = "linux_x86_64"):
            assert cell["runner"] == "ubuntu-22.04"

    def test_the_gpu_job_uses_a_label_that_already_exists(self, workflow):
        """Never invent a runner label: a job with one queues until the run is cancelled."""
        existing = set()
        for path in (REPO / ".github" / "workflows").glob("*.yml"):
            for job in (
                (yaml.safe_load(path.read_text(encoding = "utf-8")) or {}).get("jobs", {}).values()
            ):
                runs_on = job.get("runs-on")
                if isinstance(runs_on, list):
                    existing.add(tuple(runs_on))
        assert tuple(workflow["jobs"]["gpu-smoke"]["runs-on"]) in existing

    def test_the_build_cannot_outlive_githubs_job_limit(self, workflow):
        """A job at the 6 h cap is reported cancelled with no logs, so keep timeouts below it."""
        assert workflow["jobs"]["build"]["timeout-minutes"] < 360
        for spec in prebuilt_wheels.SPECS.values():
            minutes = int(spec["build_timeout"].removesuffix("m"))
            assert minutes < workflow["jobs"]["build"]["timeout-minutes"]

    def test_the_sign_job_refuses_a_short_matrix(self, workflow):
        """A missing leg publishes a set with a hole in it, which downstream reads as "no wheel"
        and sends the user into a source build."""
        body = json.dumps(workflow["jobs"]["sign"]["steps"])
        assert "expected $EXPECTED wheels" in body

    def test_concurrency_queues_rather_than_cancels(self, workflow):
        assert workflow["concurrency"]["cancel-in-progress"] is False


class TestWarmSlices:
    def test_the_slices_compile_every_object_exactly_once(self):
        objects = [f"/src/build/temp/csrc/kernel_{i:03d}.o" for i in range(97)]
        listing = "\n".join(
            [f"{o}: cuda_compile" for o in reversed(objects)]
            + [f"{objects[0]}: cuda_compile", "/src/build/temp/flash_api.o: compile", "all: phony"]
        )
        expected = sorted(objects + ["/src/build/temp/flash_api.o"])
        slices = [prebuilt_wheels_shard.slice_objects(listing, k, 8) for k in range(8)]
        assert sorted(o for s in slices for o in s) == expected
        assert max(map(len, slices)) - min(map(len, slices)) <= 1

    @pytest.mark.parametrize("shard", [-1, 8])
    def test_a_slice_outside_the_range_is_refused(self, shard):
        with pytest.raises(SystemExit):
            prebuilt_wheels_shard.slice_objects("a.o: compile", shard, 8)

    def test_every_sharded_cell_gets_one_warm_job_per_slice(self):
        include = prebuilt_wheels.build_matrix()
        warm = prebuilt_wheels.warm_matrix(include)
        for cell in include:
            jobs = [w for w in warm if w["wheel_name"] == cell["wheel_name"]]
            assert [w["shard"] for w in jobs] == list(range(cell["shards"]))
            for w in jobs:
                assert w["label"] == f"{cell['label']} / shard {w['shard'] + 1} of {cell['shards']}"
        assert {w["package"] for w in warm} == {"flash-attn"}

    def test_nothing_to_warm_without_flash_attn(self):
        include = prebuilt_wheels.build_matrix(packages = "causal-conv1d,mamba-ssm")
        assert prebuilt_wheels.warm_matrix(include) == []

    def test_the_plan_step_writes_the_warm_outputs(self, tmp_path):
        output = tmp_path / "output"
        subprocess.run(
            [sys.executable, str(SCRIPTS / "prebuilt_wheels.py"), "matrix", "--github"],
            env = {
                "GITHUB_OUTPUT": str(output),
                "UW_PACKAGES": "flash-attn,mamba-ssm",
                "UW_TORCH_VERSIONS": "2.13.0",
                "UW_PYTHON_VERSIONS": "",
                "UW_PLATFORMS": "linux_x86_64",
            },
            check = True,
            capture_output = True,
        )
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        warm = json.loads(values["warm_matrix"])["include"]
        assert (
            values["warm_count"]
            == str(len(warm))
            == str(prebuilt_wheels.SPECS["flash-attn"]["shards"])
        )
        assert values["count"] == "2"
        assert values["gpu_count"] == "2"
        assert (
            json.loads(values["gpu_matrix"])["include"] == json.loads(values["matrix"])["include"]
        )


class TestWarmWiring:
    def test_warm_and_build_hash_the_same_compiles(self, workflow):
        warm, build = workflow["jobs"]["warm"], workflow["jobs"]["build"]
        assert warm["env"] == build["env"]
        assert warm["runs-on"] == build["runs-on"] == "${{ matrix.runner }}"
        assert (
            warm["env"]["PYTORCH_NVCC"]
            == build["env"]["PYTORCH_NVCC"]
            == "${{ matrix.pytorch_nvcc }}"
        )

    def test_the_build_waits_for_warm_but_not_on_its_success(self, workflow):
        warm, build = workflow["jobs"]["warm"], workflow["jobs"]["build"]
        assert warm["continue-on-error"] is True
        assert "warm" in build["needs"]
        assert "!cancelled()" in build["if"]
        assert warm["strategy"]["matrix"] == "${{ fromJSON(needs.plan.outputs.warm_matrix) }}"

    def test_a_skipped_warm_does_not_skip_what_follows_the_build(self, workflow):
        """Without a status function a skipped warm would silently skip signing and publishing."""
        jobs = workflow["jobs"]

        def needs(name):
            value = jobs[name].get("needs", [])
            return [value] if isinstance(value, str) else value

        def ancestors(name):
            return {a for n in needs(name) for a in {n} | ancestors(n)}

        downstream = [name for name in jobs if "warm" in ancestors(name)]
        assert set(downstream) == {"build", "gpu-smoke", "sign-windows", "sign", "publish"}
        for name in downstream:
            assert "!cancelled()" in jobs[name]["if"], name
            for parent in needs(name):
                if parent not in ("plan", "warm"):
                    assert f"needs.{parent}.result == 'success'" in jobs[name]["if"], name

    def test_the_build_downloads_the_names_warm_uploads(self, workflow):
        def step(job, name):
            return next(s for s in workflow["jobs"][job]["steps"] if s.get("name") == name)

        uploaded = step("warm", "Hand the slice to the build job")["with"]["name"]
        pattern = step("build", "Download the warm slices")["with"]["pattern"]
        assert pattern.endswith("*")
        assert uploaded.startswith(pattern[:-1])
        assert uploaded[len(pattern) - 1 :] == "${{ matrix.shard }}"


class TestFatbinCompression:
    """nvcc compresses only PTX by default; uncompressed cubins made flash-attn 1.49 GB."""

    def test_every_cell_compresses_every_fatbin_image(self):
        flags = prebuilt_wheels.NVCC_APPEND_FLAGS.split()
        assert "-compress-all" in flags
        assert flags[flags.index("-compress-all") - 1] == "-Xfatbin"
        assert "--compress-mode=size" in flags
        everywhere = ",".join(prebuilt_wheels.PLATFORMS)
        cells = prebuilt_wheels.build_matrix(torches = "2.13.0,2.14.0", platforms = everywhere)
        cells += prebuilt_wheels.build_matrix(
            torches = "2.10.0,2.11.0,2.12.0", pythons = "3.12", platforms = "win_amd64"
        )
        assert {cell["platform"] for cell in cells} == set(prebuilt_wheels.PLATFORMS)
        for cell in cells:
            assert cell["nvcc_append_flags"] == prebuilt_wheels.NVCC_APPEND_FLAGS
            assert cell["ccache_tag"] == prebuilt_wheels.CCACHE_TAG
            assert (
                cell["max_extension_mb"]
                == prebuilt_wheels.SPECS[cell["package"]]["max_extension_mb"]
            )
            # Never through the word-split build_env.
            assert "compress" not in cell["build_env"]

    def test_warm_and_build_append_the_flags_before_compiling(self, workflow):
        for job, step_name in (
            ("warm", "Compile slice ${{ matrix.shard }} of ${{ matrix.shards }}"),
            ("build", "Build the wheel"),
        ):
            assert workflow["jobs"][job]["env"]["FATBIN_FLAGS"] == "${{ matrix.nvcc_append_flags }}"
            script = next(s for s in workflow["jobs"][job]["steps"] if s.get("name") == step_name)[
                "run"
            ]
            # Appended, so the Windows _USE_MATH_DEFINES already in NVCC_APPEND_FLAGS survives.
            assert (
                'export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+$NVCC_APPEND_FLAGS }$FATBIN_FLAGS"'
                in script
            )
            # An empty value would compile, and in warm save, uncompressed objects under the tag.
            assert 'if [ -z "$FATBIN_FLAGS" ]' in script
            assert script.index("NVCC_APPEND_FLAGS=") < script.index("prebuilt_wheels") or (
                script.index("NVCC_APPEND_FLAGS=") < script.index("bdist_wheel")
            )

    def test_no_ccache_from_before_the_flags_is_restored(self, workflow):
        """ccache does not hash NVCC_APPEND_FLAGS, so the cache key has to carry them."""
        keyed = [
            step
            for job in workflow["jobs"].values()
            for step in job.get("steps", [])
            if "actions/cache" in step.get("uses", "")
        ]
        assert len(keyed) == 2
        for step in keyed:
            keys = [step["with"]["key"], *step["with"].get("restore-keys", "").splitlines()]
            for key in filter(None, (k.strip() for k in keys)):
                assert key.startswith(
                    "prebuilt-ccache-${{ matrix.platform }}-${{ matrix.ccache_tag }}-"
                ), key

    def test_the_size_gate_runs_before_the_wheel_leaves_the_build(self, workflow):
        names = [s.get("name") for s in workflow["jobs"]["build"]["steps"]]
        gate = names.index("Check the extension size")
        assert names.index("Name the wheel the way upstream names it") < gate
        assert gate < names.index("Smoke test the wheel in a fresh venv")
        run = workflow["jobs"]["build"]["steps"][gate]["run"]
        assert run.startswith("python ../unsloth/.github/scripts/prebuilt_wheels.py size-gate ")
        assert '--package "$PACKAGE"' in run

    @pytest.mark.parametrize("megabytes, status", [(0.001, 0), (0.0001, 1)])
    def test_size_gate(self, tmp_path, monkeypatch, megabytes, status):
        import zipfile

        wheel = tmp_path / "flash_attn-2.8.4-cp313-cp313-linux_x86_64.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("flash_attn_2_cuda.cpython-313-x86_64-linux-gnu.so", b"x" * 500)
            archive.writestr("flash_attn/__init__.py", b"")
        monkeypatch.setitem(prebuilt_wheels.SPECS["flash-attn"], "max_extension_mb", megabytes)
        assert prebuilt_wheels.main(["size-gate", "--package", "flash-attn", str(wheel)]) == status

    def test_size_gate_refuses_a_wheel_without_an_extension(self, tmp_path):
        import zipfile

        wheel = tmp_path / "x.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("x/__init__.py", b"")
        with pytest.raises(SystemExit):
            prebuilt_wheels.main(["size-gate", "--package", "flash-attn", str(wheel)])


def test_release_lookups_do_not_pass_arg_to_gh_jq():
    """gh's --jq has no --arg flag: `--jq --arg tag X` fails the publish job before any release call."""
    workflow = (REPO / ".github" / "workflows" / "prebuilt-cuda-wheels.yml").read_text(
        encoding = "utf-8"
    )
    assert "--jq --arg" not in workflow
    assert workflow.count("== env.TAG") == 2


# The wheels on causal-conv1d v1.6.1.post4 and mamba v2.3.1 (identical cells for both), read from
# the two release asset lists: (platform, CUDA major, cxx11abi, torch minor), each for cp310-cp313.
_UPSTREAM_PUBLISHED = {
    ("linux_x86_64", "11", "FALSE", "2.6"),
    ("linux_x86_64", "11", "TRUE", "2.6"),
    ("linux_x86_64", "11", "TRUE", "2.7"),
    ("linux_x86_64", "12", "FALSE", "2.6"),
    *(("linux_x86_64", "12", "TRUE", t) for t in ("2.6", "2.7", "2.8", "2.9", "2.10")),
    *(("linux_x86_64", "13", "TRUE", t) for t in ("2.9", "2.10")),
    *(("linux_aarch64", "12", "TRUE", t) for t in ("2.7", "2.8", "2.9", "2.10")),
    *(("linux_aarch64", "13", "TRUE", t) for t in ("2.9", "2.10")),
}
_UPSTREAM_PINS = {
    "causal_conv1d": (
        "1.6.1",
        "v1.6.1.post4",
        "https://github.com/Dao-AILab/causal-conv1d/releases/download",
    ),
    "mamba_ssm": ("2.3.1", "v2.3.1", "https://github.com/state-spaces/mamba/releases/download"),
}


def test_every_upstream_url_the_resolver_can_emit_is_published():
    """CUDA 13 before torch 2.9, aarch64 before 2.7, abiFALSE after 2.6, torch 2.13+ and any
    interpreter outside cp310-cp313 have no upstream asset: no URL, not a 404."""
    published = {
        f"{prefix}-{version}+cu{cuda}torch{torch_mm}cxx11abi{abi}-{py}-{py}-{platform}.whl"
        for platform, cuda, abi, torch_mm in _UPSTREAM_PUBLISHED
        for prefix, (version, _, _) in _UPSTREAM_PINS.items()
        for py in ("cp310", "cp311", "cp312", "cp313")
    }
    emitted = set()
    for platform in ("linux_x86_64", "linux_aarch64"):
        for cuda in ("11", "12", "13"):
            for abi in ("TRUE", "FALSE"):
                for torch_mm in (
                    "2.5",
                    "2.6",
                    "2.7",
                    "2.8",
                    "2.9",
                    "2.10",
                    "2.11",
                    "2.12",
                    "2.13",
                    "2.14",
                ):
                    for py in ("cp39", "cp310", "cp311", "cp312", "cp313", "cp314"):
                        probe = env(
                            torch_mm = torch_mm,
                            cuda_major = cuda,
                            cxx11abi = abi,
                            python_tag = py,
                            platform_tag = platform,
                        )
                        probe["cuda_version"] = f"{cuda}.0"
                        for prefix, (version, tag, base) in _UPSTREAM_PINS.items():
                            url = wheel_utils.direct_wheel_url(
                                filename_prefix = prefix,
                                package_version = version,
                                release_tag = tag,
                                release_base_url = base,
                                env = probe,
                            )
                            if url is None or url.startswith(OUR_BASE):
                                continue
                            assert url.startswith(f"{base}/{tag}/"), url
                            emitted.add(url.rsplit("/", 1)[1])
    assert emitted <= published, sorted(emitted - published)
    # And nothing published is lost (torch 2.11 / 2.12 reuse the 2.10 wheels), except the cu13
    # torch 2.10 to 2.12 cells on cp311-cp313, which resolve to our own wheels instead.
    ours = {
        name
        for name in published
        if "+cu13torch2.10cxx11abiTRUE-" in name
        and any(f"-{py}-{py}-" in name for py in ("cp311", "cp312", "cp313"))
    }
    assert ours
    assert emitted == published - ours
