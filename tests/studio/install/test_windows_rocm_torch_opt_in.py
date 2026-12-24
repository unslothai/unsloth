# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""UNSLOTH_ROCM_TORCH opts a Windows RDNA install into AMD's ROCm 10.1 multi-arch torch (unslothai/unsloth#9932).

The default stays 2.11.0+rocm7.14.0. The installed torch is never read from this host: every test pins it.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
_STACK_PY = PACKAGE_ROOT / "studio" / "install_python_stack.py"
_INSTALL_PS1 = PACKAGE_ROOT / "install.ps1"
_SETUP_PS1 = PACKAGE_ROOT / "studio" / "setup.ps1"


def _load_stack_module():
    spec = importlib.util.spec_from_file_location(
        "studio_install_python_stack_rocm_opt_in", _STACK_PY
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


stack_mod = _load_stack_module()

_MULTIARCH = "https://repo.amd.com/rocm/whl-multi-arch/"
_NEXT = "https://stable.repo.amd.com/rocm/whl-next/"
_DEFAULT_TRIO = (
    "torch[device-gfx1201]==2.11.0+rocm7.14.0",
    "torchvision[device-gfx1201]==0.26.0+rocm7.14.0",
    "torchaudio==2.11.0+rocm7.14.0",
)
_ROCM101_TRIO = (
    "torch[device-gfx1201]==2.14.0+rocm10.1.0",
    "torchvision[device-gfx1201]==0.29.0a0+rocm10.1.0",
    "torchaudio==2.11.0.3+rocm10.1.0",
)


@pytest.fixture
def host(monkeypatch):
    """No mirror, no request, and a torch tag the test sets (default: none installed)."""
    for name in (
        "UNSLOTH_ROCM_TORCH",
        "UNSLOTH_ROCM_WINDOWS_MIRROR",
        "UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR",
        "UNSLOTH_AMD_WHL_NEXT_MIRROR",
    ):
        monkeypatch.delenv(name, raising = False)
    # Built at import, so a mirror in the developer's shell would leak in.
    monkeypatch.setattr(
        stack_mod,
        "_ROCM_WINDOWS_OPT_IN_TORCH_SETS",
        tuple(
            s._replace(index_base = _NEXT.rstrip("/"))
            for s in stack_mod._ROCM_WINDOWS_OPT_IN_TORCH_SETS
        ),
    )
    monkeypatch.setattr(stack_mod, "_ROCM_WINDOWS_INDEX_BASE", "https://repo.amd.com/rocm/whl")
    monkeypatch.setattr(
        stack_mod, "_ROCM_WINDOWS_MULTIARCH_INDEX_BASE", "https://repo.amd.com/rocm/whl-multi-arch"
    )
    monkeypatch.setattr(stack_mod, "_ROCM_TORCH_SET_WARNED", False)
    state = SimpleNamespace(tag = "")
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: state.tag)
    monkeypatch.setattr(stack_mod, "_multiarch_device_pack_installed", lambda gfx: True)
    monkeypatch.setattr(stack_mod, "_detect_windows_gfx_arch", lambda: "gfx1201")
    state.mp = monkeypatch
    return state


class TestSelection:
    def test_default_is_unchanged(self, host):
        assert stack_mod._windows_rocm_index_url("gfx1201") == _MULTIARCH
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _DEFAULT_TRIO

    @pytest.mark.parametrize("value", ["rocm10.1", "ROCm10.1.0", " rocm10.1 "])
    def test_opt_in_installs_the_exact_10_1_trio_from_whl_next(self, host, value):
        host.mp.setenv("UNSLOTH_ROCM_TORCH", value)
        assert stack_mod._windows_rocm_index_url("gfx1201") == _NEXT
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _ROCM101_TRIO

    def test_an_installed_10_1_trio_is_kept_without_the_variable(self, host):
        host.tag = "rocm10.1.0"
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _ROCM101_TRIO
        assert not stack_mod._rocm_windows_torch_set_switch_pending("rocm10.1.0")

    @pytest.mark.parametrize("value", ["default", "rocm7.14", "rocm7.14.0"])
    def test_default_switches_an_opted_in_venv_back(self, host, value):
        host.tag = "rocm10.1.0"
        host.mp.setenv("UNSLOTH_ROCM_TORCH", value)
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _DEFAULT_TRIO
        assert stack_mod._rocm_windows_torch_set_switch_pending("rocm10.1.0")

    def test_an_unknown_value_warns_once_and_keeps_the_default(self, host, capsys):
        host.mp.setenv("UNSLOTH_ROCM_TORCH", "rocm10.2")
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _DEFAULT_TRIO
        assert stack_mod._windows_rocm_torch_pkg_specs("gfx1201") == _DEFAULT_TRIO
        assert capsys.readouterr().out.count("UNSLOTH_ROCM_TORCH=rocm10.2 is not a known set") == 1

    def test_an_older_default_tag_is_left_to_the_existing_repairs(self, host):
        # Default users must not get a new reinstall from this change.
        assert not stack_mod._rocm_windows_torch_set_switch_pending("rocm7.13.0")
        assert not stack_mod._rocm_windows_torch_set_switch_pending("rocm7.14.0")

    def test_opting_in_marks_a_default_venv_for_reinstall(self, host):
        host.mp.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
        assert stack_mod._rocm_windows_torch_set_switch_pending("rocm7.14.0")

    def test_a_multiarch_mirror_serves_the_opt_in_set_too(self, host):
        host.mp.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
        mirror = "https://mirror.example/amd?token=abc"
        host.mp.setattr(
            stack_mod,
            "_ROCM_WINDOWS_OPT_IN_TORCH_SETS",
            tuple(s._replace(index_base = mirror) for s in stack_mod._ROCM_WINDOWS_OPT_IN_TORCH_SETS),
        )
        url = stack_mod._windows_rocm_index_url("gfx1201")
        assert url == "https://mirror.example/amd/?token=abc"
        assert stack_mod._windows_rocm_torch_pkg_specs_for(url, "gfx1201") == _ROCM101_TRIO

    def test_whl_next_counts_as_a_multiarch_index(self, host):
        assert stack_mod._index_is_multiarch(_NEXT)
        assert stack_mod._index_is_multiarch("https://other.example/rocm/whl-next")


class TestFastPath:
    @pytest.fixture
    def windows(self, host):
        host.mp.setattr(stack_mod, "IS_WINDOWS", True)
        host.mp.setattr(stack_mod, "NO_TORCH", False)
        host.mp.setattr(stack_mod, "_TORCH_BACKEND", "")
        for name in (
            "_explicit_unknown_family_torch_index_url",
            "_explicit_rocm_torch_index_url",
        ):
            host.mp.setattr(stack_mod, name, lambda: None)
        host.mp.setattr(stack_mod, "_explicit_torch_index_is_unusable", lambda: False)
        host.mp.setattr(stack_mod, "_has_usable_nvidia_gpu", lambda: False)
        return host

    def _installed(self, windows, version):
        import importlib.metadata as md
        windows.tag = version.rpartition("+")[2]
        windows.mp.setattr(md, "version", lambda name: version)

    def test_opting_in_sends_a_default_venv_through_the_dependency_pass(self, windows):
        self._installed(windows, "2.11.0+rocm7.14.0")
        assert not stack_mod._windows_rocm_device_packs_need_dependency_pass()
        windows.mp.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
        assert stack_mod._windows_rocm_device_packs_need_dependency_pass()

    def test_an_opted_in_venv_keeps_the_fast_path(self, windows):
        self._installed(windows, "2.14.0+rocm10.1.0")
        assert not stack_mod._windows_rocm_device_packs_need_dependency_pass()


class TestFusedAttentionGate:
    def _gate(
        self,
        host,
        works,
        restore_ok = True,
    ):
        calls = []
        host.mp.setattr(stack_mod, "_rocm_fused_sdpa_works", lambda gfx: works)
        host.mp.setattr(stack_mod, "pip_install_try", lambda *a, **k: calls.append(a) or restore_ok)
        return stack_mod._rocm_windows_opt_in_fused_sdpa_gate("gfx1201"), calls

    def test_the_default_trio_is_never_probed(self, host):
        host.tag = "rocm7.14.0"
        host.mp.setattr(stack_mod, "_rocm_fused_sdpa_works", lambda gfx: pytest.fail("probed"))
        assert stack_mod._rocm_windows_opt_in_fused_sdpa_gate("gfx1201")

    def test_working_fused_attention_keeps_the_opt_in(self, host, capsys):
        host.tag = "rocm10.1.0"
        assert self._gate(host, True) == (True, [])
        assert "fused attention runs" in capsys.readouterr().out

    def test_no_answer_keeps_the_opt_in(self, host):
        host.tag = "rocm10.1.0"
        assert self._gate(host, None) == (True, [])

    def test_failing_fused_attention_puts_the_default_back(self, host, capsys):
        host.tag = "rocm10.1.0"
        host.mp.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
        kept, calls = self._gate(host, False)
        assert kept
        assert len(calls) == 1
        assert calls[0][-3:] == _DEFAULT_TRIO
        assert _MULTIARCH in calls[0]
        assert "fused attention" in capsys.readouterr().out

    def test_a_failed_restore_is_reported_and_returned(self, host, capsys):
        host.tag = "rocm10.1.0"
        kept, calls = self._gate(host, False, restore_ok = False)
        assert not kept
        assert len(calls) == 1
        assert "still installed" in capsys.readouterr().out

    def test_setup_stops_when_the_failing_trio_stays(self, host):
        host.tag = "rocm10.1.0"
        host.mp.setenv("UNSLOTH_ROCM_TORCH_INSTALLED", "1")
        host.mp.setattr(stack_mod, "IS_WINDOWS", True)
        host.mp.setattr(stack_mod, "_TORCH_BACKEND", "")
        for name in (
            "_explicit_unknown_family_torch_index_url",
            "_explicit_rocm_torch_index_url",
            "_explicit_torch_index_family",
        ):
            host.mp.setattr(stack_mod, name, lambda: None)
        host.mp.setattr(stack_mod, "_explicit_torch_index_is_unusable", lambda: False)
        host.mp.setattr(
            stack_mod,
            "_probe_torch_runtime",
            lambda: (True, True, "2.14.0+rocm10.1.0", "7.16.26385", ""),
        )
        host.mp.setattr(
            stack_mod,
            "_install_bnb_windows_rocm",
            lambda: pytest.fail("bnb after a failed restore"),
        )
        host.mp.setattr(stack_mod, "_rocm_windows_opt_in_fused_sdpa_gate", lambda gfx: False)
        assert stack_mod._ensure_rocm_torch() is False


class TestFusedAttentionProbe:
    @pytest.mark.parametrize(
        "stdout, expected",
        [
            ("UNSLOTH_FUSED_SDPA=start\nUNSLOTH_FUSED_SDPA=ok\n", True),
            ("UNSLOTH_FUSED_SDPA=start\nUNSLOTH_FUSED_SDPA=fail:FLASH_ATTENTION\n", False),
            # Reached the GPU and died inside a fused kernel (the 7.14.1 hipErrorInvalidValue shape).
            ("UNSLOTH_FUSED_SDPA=start\n", False),
            # No GPU, or torch never imported: no answer.
            ("", None),
            # Neither fused backend has a kernel for this arch (RDNA 1/2): nothing to judge.
            ("UNSLOTH_FUSED_SDPA=start\nUNSLOTH_FUSED_SDPA=none\n", None),
        ],
    )
    def test_reads_the_probe(self, monkeypatch, stdout, expected):
        monkeypatch.setattr(
            stack_mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = stdout)
        )
        assert stack_mod._rocm_fused_sdpa_works() is expected

    def test_the_probe_script_compiles_and_checks_gradients(self, monkeypatch):
        seen = {}

        def capture(cmd, **k):
            seen["code"] = cmd[2]
            return SimpleNamespace(stdout = "")

        monkeypatch.setattr(stack_mod.subprocess, "run", capture)
        stack_mod._rocm_fused_sdpa_works()
        compile(seen["code"], "<probe>", "exec")
        assert "t.grad" in seen["code"] and "SDPBackend.MATH" in seen["code"]
        # .to(float32) on an fp32 tensor is the same tensor: without the clone the bf16 leaves have no .grad.
        assert "t.detach().clone().to(dtype).requires_grad_()" in seen["code"]
        # A backend with no kernel for the arch is not a broken one.
        assert "'No available kernel' not in str(e)" in seen["code"]

    @pytest.mark.parametrize(
        "gfx, selected", [("gfx1201", [1]), ("gfx1036", [0]), ("gfx1100", []), (None, [])]
    )
    def test_the_probe_runs_on_the_gpu_the_kernels_are_for(self, monkeypatch, gfx, selected):
        """A Ryzen integrated GPU can be device 0, with no kernels installed for it."""
        seen = {}

        def capture(cmd, **k):
            seen["code"], seen["argv"] = cmd[2], ["-c", *cmd[3:]]
            return SimpleNamespace(stdout = "")

        monkeypatch.setattr(stack_mod.subprocess, "run", capture)
        stack_mod._rocm_fused_sdpa_works(gfx)

        def stop(**k):
            raise SystemExit

        archs, chosen = ["gfx1036", "gfx1201:xnack-"], []
        cuda = SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: len(archs),
            get_device_properties = lambda i: SimpleNamespace(gcnArchName = archs[i]),
            set_device = chosen.append,
        )
        torch = SimpleNamespace(cuda = cuda, Generator = stop)
        functional = SimpleNamespace()
        torch.nn = SimpleNamespace(functional = functional)
        for name, module in (
            ("torch", torch),
            ("torch.nn", torch.nn),
            ("torch.nn.functional", functional),
            ("torch.nn.attention", SimpleNamespace(SDPBackend = None, sdpa_kernel = None)),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(sys, "argv", seen["argv"])
        with pytest.raises(SystemExit):
            exec(compile(seen["code"], "<probe>", "exec"), {})
        assert chosen == selected

    def test_a_timeout_is_no_answer(self, monkeypatch):
        def boom(*a, **k):
            raise stack_mod.subprocess.TimeoutExpired("python", 180)

        monkeypatch.setattr(stack_mod.subprocess, "run", boom)
        assert stack_mod._rocm_fused_sdpa_works() is None


def _ps_sets(path):
    text = path.read_text(encoding = "utf-8")
    start = text.index("function Get-RocmWindowsTorchSet")
    body = text[
        start : text.index("\n}", start)
        if path.name == "setup.ps1"
        else text.index("\n    }", start)
    ]
    return {
        m.group(1): (m.group(2), m.group(3), m.group(4), m.group(5))
        for m in re.finditer(
            r'Name = "([^"]+)"; IndexBase = [^;]+;(?: IndexUrl = [^;]+;)? Tag = "([^"]+)"; Torch = "([^"]+)"; Vision = "([^"]+)"; Audio = "([^"]+)"',
            body,
        )
    }


class TestPowerShellTablesMatch:
    @pytest.mark.parametrize("path", [_INSTALL_PS1, _SETUP_PS1], ids = ["install.ps1", "setup.ps1"])
    def test_same_sets_as_python(self, path):
        expected = {
            s.name: (s.tag, s.torch, s.torchvision, s.torchaudio)
            for s in (
                stack_mod._rocm_windows_default_torch_set(),
                *stack_mod._ROCM_WINDOWS_OPT_IN_TORCH_SETS,
            )
        }
        assert _ps_sets(path) == expected


# Linux: an unpinned update keeps a +rocm10.1.0 torch that install.sh's UNSLOTH_ROCM_TORCH=rocm10.1 put in.
@pytest.mark.parametrize(
    "tag, hip, family, switch, keeps",
    [
        ("rocm10.1.0", "7.16.26385", None, "", True),
        ("rocm10.1.0", "7.16.26385", None, "default", False),
        ("rocm10.1.0", "7.16.26385", None, "rocm10.1", True),
        # Same as install.sh: an unknown value is the default, so it switches back.
        ("rocm10.1.0", "7.16.26385", None, "rocm7.14", False),
        ("rocm10.1.0", "7.16.26385", "whl-next", "", False),
        ("rocm10.1.0", "", None, "", False),
        ("rocm7.2", "7.2.26015", None, "", False),
    ],
)
def test_linux_update_keeps_rocm10_torch(monkeypatch, tag, hip, family, switch, keeps):
    monkeypatch.setenv("UNSLOTH_ROCM_TORCH", switch)
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: family)
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: tag)
    monkeypatch.setattr(
        stack_mod, "_probe_torch_runtime", lambda: (True, True, f"2.14.0+{tag}", hip, "")
    )
    monkeypatch.setattr(stack_mod, "_linux_rocm10_host_gfx", lambda: ([], [], None))
    assert stack_mod._linux_keeps_rocm10_torch() is keeps


@pytest.mark.parametrize(
    "codes, keeps",
    [(["gfx906"], False), (["gfx1033"], False), (["gfx906", "gfx1100"], True), (["gfx1201"], True)],
)
def test_linux_rocm10_torch_is_not_kept_for_a_card_it_has_no_build_for(
    swapped_card, monkeypatch, codes, keeps
):
    """gfx906 needs the rocm6.3 repair that runs after the keep path."""
    swapped_card.codes = codes
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH", raising = False)
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: None)
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: "rocm10.1.0")
    monkeypatch.setattr(
        stack_mod, "_probe_torch_runtime", lambda: (True, True, "2.14.0+rocm10.1.0", "7.16", "")
    )
    assert stack_mod._linux_keeps_rocm10_torch() is keeps


def test_linux_rocm10_request_without_it_installed_points_at_install_sh(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: None)
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: "rocm7.2")
    assert stack_mod._linux_keeps_rocm10_torch() is False
    assert "applied by install.sh" in capsys.readouterr().out


def test_linux_default_over_rocm10_points_at_install_sh(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_ROCM_TORCH", "default")
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: None)
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: "rocm10.1.0")
    assert stack_mod._linux_keeps_rocm10_torch() is False
    assert "switch back" in capsys.readouterr().out


@pytest.mark.parametrize("gfx906", [False, True])
def test_linux_kept_rocm10_torch_still_repairs_bitsandbytes(monkeypatch, gfx906):
    """Keeping torch must not skip the bnb check every other Linux update runs."""
    monkeypatch.delenv("UNSLOTH_ROCM_TORCH_INSTALLED", raising = False)
    for name, value in (
        ("IS_WINDOWS", False),
        ("IS_MACOS", False),
        ("_TORCH_BACKEND", "rocm"),
    ):
        monkeypatch.setattr(stack_mod, name, value)
    monkeypatch.setattr(stack_mod, "_explicit_unknown_family_torch_index_url", lambda: None)
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: None)
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_is_unusable", lambda: False)
    monkeypatch.setattr(stack_mod, "_linux_keeps_rocm10_torch", lambda: True)
    monkeypatch.setattr(stack_mod, "_runtime_target_is_gfx906", lambda: gfx906)
    calls = []
    monkeypatch.setattr(stack_mod, "_ensure_linux_rocm_bnb", calls.append)
    assert stack_mod._ensure_rocm_torch() is None
    assert calls == [gfx906]


@pytest.fixture
def swapped_card(monkeypatch):
    """A +rocm10.1.0 torch holding only gfx1100 packs; the GPUs are what the test sets."""
    state = SimpleNamespace(codes = ["gfx1201"], kfd = [], inferred = None, calls = [])
    extras = [f"device-{g}" for g in ("gfx1033", "gfx1100", "gfx1151", "gfx1200", "gfx1201")]
    for name in (
        "UNSLOTH_ROCM_GFX_ARCH",
        "HSA_OVERRIDE_GFX_VERSION",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        "importlib.metadata.metadata", lambda name: SimpleNamespace(get_all = lambda key: extras)
    )
    monkeypatch.setattr(stack_mod, "_visible_masks_select_no_gpu", lambda: False)
    monkeypatch.setattr(stack_mod, "_infer_linux_amd_gfx_arch", lambda: state.inferred)
    monkeypatch.setattr(stack_mod, "_detect_rocm_version", lambda: (7, 2))
    monkeypatch.setattr(stack_mod, "_detect_amd_gfx_codes", lambda **k: list(state.codes))
    monkeypatch.setattr(stack_mod, "_kfd_gfx_targets", lambda: state.kfd)
    monkeypatch.setattr(stack_mod, "_multiarch_device_pack_installed", lambda g: g == "gfx1100")
    monkeypatch.setattr(stack_mod, "pip_install_try", lambda *a, **k: state.calls.append(a) or True)
    return state


def test_linux_kept_rocm10_torch_gets_a_swapped_cards_kernels(swapped_card):
    swapped_card.codes = ["gfx1100", "gfx1201"]
    stack_mod._ensure_linux_rocm10_device_packs()
    (args,) = swapped_card.calls
    assert args[1:4] == _ROCM101_TRIO
    assert "--force-reinstall" not in args


@pytest.mark.parametrize(
    "codes, kfd, missing",
    [
        (["gfx1100"], [], []),
        ([], [], []),
        ([], ["gfx1200"], ["gfx1200"]),
        # No build on the index: nothing to add.
        (["gfx906"], [], []),
        # Built, but computes wrong results.
        (["gfx1033", "gfx1201"], [], ["gfx1201"]),
    ],
)
def test_linux_rocm10_missing_device_packs(swapped_card, codes, kfd, missing):
    swapped_card.codes, swapped_card.kfd = codes, kfd
    assert stack_mod._linux_rocm10_missing_device_packs() == missing


def test_linux_kept_rocm10_torch_serves_the_real_arch_behind_a_spoof(swapped_card, monkeypatch):
    """HSA_OVERRIDE_GFX_VERSION=11.0.0 on Strix Halo: gfx1151 kernels, and the override cleared."""
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    swapped_card.codes, swapped_card.kfd = ["gfx1100"], ["gfx1151"]
    swapped_card.inferred = "gfx1151"
    stack_mod._ensure_linux_rocm10_device_packs()
    (args,) = swapped_card.calls
    assert args[1] == "torch[device-gfx1151]==2.14.0+rocm10.1.0"
    assert "HSA_OVERRIDE_GFX_VERSION" not in stack_mod.os.environ


def test_linux_swapped_card_leaves_the_update_fast_path(swapped_card, monkeypatch):
    for name, value in (("NO_TORCH", False), ("IS_LINUX", True), ("_TORCH_BACKEND", "")):
        monkeypatch.setattr(stack_mod, name, value)
    monkeypatch.setattr(stack_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(stack_mod, "_explicit_rocm_torch_index_url", lambda: None)
    monkeypatch.setattr(stack_mod, "_explicit_torch_index_family", lambda: None)
    monkeypatch.setattr(stack_mod, "_has_usable_nvidia_gpu", lambda: False)
    monkeypatch.setattr(stack_mod, "_installed_torch_local_tag", lambda: "rocm10.1.0")
    monkeypatch.setattr(stack_mod, "_linux_keeps_rocm10_torch", lambda: True)
    monkeypatch.setattr(stack_mod, "_has_rocm_gpu", lambda: False)
    assert stack_mod._amd_torch_needs_dependency_pass() is True
    swapped_card.codes = ["gfx1100"]
    assert stack_mod._amd_torch_needs_dependency_pass() is False


def test_whl_next_mirror_query_token_survives(monkeypatch):
    """A ?token= ending in "/" is not trimmed; only the path gets its slash."""
    monkeypatch.setenv("UNSLOTH_ROCM_TORCH", "rocm10.1")
    monkeypatch.setenv("UNSLOTH_AMD_WHL_NEXT_MIRROR", "https://m.example/next/?token=ab/")
    monkeypatch.delenv("UNSLOTH_ROCM_WINDOWS_MIRROR", raising = False)
    monkeypatch.delenv("UNSLOTH_ROCM_WINDOWS_MULTIARCH_MIRROR", raising = False)
    fresh = _load_stack_module()
    monkeypatch.setattr(fresh, "_ROCM_TORCH_SET_WARNED", False)
    monkeypatch.setattr(fresh, "_installed_torch_local_tag", lambda: "")
    assert fresh._windows_rocm_index_url("gfx1201") == "https://m.example/next/?token=ab/"
