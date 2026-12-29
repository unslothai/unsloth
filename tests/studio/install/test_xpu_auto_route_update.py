# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import importlib.util
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "studio_install_python_stack_xpu_auto", ROOT / "studio" / "install_python_stack.py"
)
stack = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = stack
_SPEC.loader.exec_module(stack)


def _pci(monkeypatch, tmp_path, *devices):
    root = tmp_path / "pci"
    root.mkdir(exist_ok = True)
    for old in root.iterdir():
        for f in old.iterdir():
            f.unlink()
        old.rmdir()
    for i, (vendor, device, cls) in enumerate(devices):
        d = root / f"0000_{i:02x}_00.0"  # ":" is not legal in Windows paths
        d.mkdir()
        (d / "vendor").write_text(vendor + "\n")
        (d / "device").write_text(device + "\n")
        (d / "class").write_text(cls + "\n")
    monkeypatch.setattr(stack, "_PCI_DEVICES_ROOT", str(root), raising = False)


@pytest.fixture(autouse = True)
def _linux(monkeypatch, tmp_path):
    monkeypatch.setattr(stack, "NO_TORCH", False)
    monkeypatch.setattr(stack, "IS_MACOS", False)
    monkeypatch.setattr(stack, "IS_WINDOWS", False)
    for var in ("UNSLOTH_TORCH_INDEX_URL", "UNSLOTH_TORCH_INDEX_FAMILY"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: False)
    monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: False)
    monkeypatch.setattr(stack, "_is_wsl", lambda: False)
    monkeypatch.setattr(stack.platform, "machine", lambda: "x86_64")
    for var in (
        "UV_OFFLINE",
        "ZE_AFFINITY_MASK",
        "ONEAPI_DEVICE_SELECTOR",
        "SYCL_DEVICE_FILTER",
        "SYCL_DEVICE_ALLOWLIST",
        "UNSLOTH_DISABLE_XPU_AUTO",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(var, raising = False)
    # install.sh exports this beside the backend it resolved.
    monkeypatch.setenv("UNSLOTH_TORCH_BACKEND_SOURCE", "resolved")
    _pci(monkeypatch, tmp_path, ("0x8086", "0x56a0", "0x030000"))
    plenty = type("Usage", (), {"free": 100 * 1024**3})()
    monkeypatch.setattr(stack.shutil, "disk_usage", lambda _path: plenty)
    stack._invalidate_torch_runtime_probe()
    yield
    stack._invalidate_torch_runtime_probe()


def _run(
    backend,
    recorded,
    version = "2.11.0+cpu",
    probe_only = False,
):
    with (
        patch.object(stack, "_TORCH_BACKEND", backend),
        patch.object(stack, "_RECORDED_TORCH_TAG", recorded),
        patch.object(stack, "_probe_torch_runtime", return_value = (True, True, version, None, None)),
        patch.object(stack, "pip_install_try", return_value = False),
        patch.object(stack, "pip_install") as pip,
    ):
        pip.result = (
            stack._ensure_xpu_torch(probe_only = probe_only)
            if probe_only
            else stack._ensure_xpu_torch()
        )
    return pip


@pytest.mark.parametrize(
    ("backend", "recorded"),
    [("xpu", None), ("", "xpu")],
    ids = ["install.sh route", "standalone update, recorded xpu"],
)
def test_the_auto_route_repairs_a_cpu_wheel_from_the_xpu_index(backend, recorded):
    pip = _run(backend, recorded)
    assert pip.called
    assert pip.call_args.args[-2:] == ("--index-url", "https://download.pytorch.org/whl/xpu")


@pytest.mark.parametrize(
    ("backend", "recorded"),
    [("cpu", None), ("cpu", "cpu"), ("cpu", "xpu"), ("cuda", None), ("rocm", "xpu"), ("", "cu128")],
)
def test_no_xpu_signal_or_another_stated_backend_leaves_torch_alone(backend, recorded):
    assert not _run(backend, recorded).called


def test_another_family_pin_wins_over_a_recorded_xpu(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "cpu")
    assert not _run("", "xpu").called


def test_a_supported_xpu_wheel_is_left_alone():
    assert not _run("xpu", None, version = "2.9.1+xpu").called


def test_install_sh_exports_the_xpu_backend():
    source = (ROOT / "install.sh").read_text(encoding = "utf-8")
    assert re.search(r'^\s*xpu\)\s*export UNSLOTH_TORCH_BACKEND="xpu"', source, re.M)


@pytest.mark.parametrize("vendor", ["_has_usable_nvidia_gpu", "_has_rocm_gpu"])
def test_a_recorded_xpu_flavor_yields_to_a_gpu_added_since(monkeypatch, vendor):
    monkeypatch.setattr(stack, vendor, lambda: True)
    assert not _run("", "xpu").called


def test_install_sh_route_still_acts_beside_another_vendor_probe(monkeypatch):
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    assert _run("xpu", None).called


@pytest.mark.parametrize(("backend", "recorded"), [("xpu", None), ("", "xpu")])
def test_an_unexpressible_repair_is_reported(monkeypatch, backend, recorded):
    monkeypatch.setattr(stack, "_pytorch_whl_leaf_url", lambda leaf: None)
    pip = _run(backend, recorded)
    assert pip.result is False and not pip.called
    assert _run(backend, recorded, version = "2.9.1+xpu").result is None


@pytest.mark.parametrize(
    ("backend", "recorded", "version", "needs"),
    [
        ("", "xpu", "2.11.0+cpu", True),
        ("", "xpu", "2.9.1+xpu", False),
        ("", "cpu", "2.11.0+cpu", True),
        ("", None, "2.11.0+cpu", True),
        ("", "cpu", "2.10.0+xpu", False),
    ],
)
def test_the_fast_path_probe_matches_the_repair(backend, recorded, version, needs):
    pip = _run(backend, recorded, version = version, probe_only = True)
    assert bool(pip.result) is needs and not pip.called


def test_setup_sh_forces_the_pass_on_a_stale_xpu_wheel():
    setup = (ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
    stack_src = (ROOT / "studio" / "install_python_stack.py").read_text(encoding = "utf-8")
    assert setup.count("--xpu-torch-needs-dependency-pass") == 2
    assert 'sys.argv[1:] == ["--xpu-torch-needs-dependency-pass"]' in stack_src


@pytest.mark.parametrize("backend, recorded", [("xpu", None), ("", "xpu")])
@pytest.mark.parametrize(
    "case",
    [
        "intel gone",
        "non-Arc iGPU only",
        "Cedar Trail 0x0be0",
        "Cedar Trail 0x0be5",
        "AMD beside Arc",
        "mask set",
        "oneAPI selector",
        "SYCL filter",
        "SYCL allowlist",
        "opt-out",
    ],
)
def test_the_unpinned_route_is_revalidated(monkeypatch, tmp_path, backend, recorded, case):
    if case == "intel gone":
        _pci(monkeypatch, tmp_path)
    elif case == "non-Arc iGPU only":
        _pci(monkeypatch, tmp_path, ("0x8086", "0x46a6", "0x030000"))
    elif case.startswith("Cedar Trail"):
        _pci(monkeypatch, tmp_path, ("0x8086", case.split()[-1], "0x030000"))
    elif case == "oneAPI selector":
        monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    elif case == "SYCL filter":
        monkeypatch.setenv("SYCL_DEVICE_FILTER", "level_zero:gpu:0")
    elif case == "SYCL allowlist":
        monkeypatch.setenv("SYCL_DEVICE_ALLOWLIST", "DeviceType:cpu")
    elif case == "AMD beside Arc":
        _pci(
            monkeypatch,
            tmp_path,
            ("0x8086", "0x56a0", "0x030000"),
            ("0x1002", "0x744c", "0x030000"),
        )
    elif case == "mask set":
        monkeypatch.setenv("ZE_AFFINITY_MASK", "0")
    else:
        monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    assert not _run(backend, recorded).called


def test_a_stated_xpu_backend_is_not_revalidated(monkeypatch, tmp_path):
    # The user asked for XPU, so a hidden Arc does not undo it.
    _pci(monkeypatch, tmp_path)
    monkeypatch.delenv("UNSLOTH_TORCH_BACKEND_SOURCE")
    assert _run("xpu", None).called
    assert not _run("", "xpu").called


def test_an_explicit_pin_stays_authoritative(monkeypatch, tmp_path):
    _pci(monkeypatch, tmp_path)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "xpu")
    assert _run("", None).called


# An older installer put CPU torch on an Intel GPU that install.sh now gives XPU torch (#28205).


_CPU_TRIO = {"torch": "2.11.0+cpu", "torchvision": "0.26.0+cpu", "torchaudio": "2.11.0+cpu"}


def _update(
    recorded = "cpu",
    pinned = False,
    backend = "",
    version = "2.11.0+cpu",
    cuda = None,
    outcome = "ok",
    tried = None,
    unsloth = "2026.12.17",
):
    """One `unsloth studio update` pass: what it installs, records and asks of the next update.

    outcome: "ok"; "no download" leaves the venv alone, as uv does; "half" stops after torch was
    removed; "no import" and "hang" install an XPU build that does not load; "no card" one that
    loads but finds no GPU.
    """
    state = {"probe": (True, True, version), "trio": dict(_CPU_TRIO), "unsloth": unsloth}
    installs, restores = [], []

    def attempt(label, *args, **_kwargs):
        installs.append((label, args))
        if outcome == "no download":
            return False
        state["trio"] = {}
        if outcome == "half":
            state["probe"] = (True, False, None)
            return False
        state["trio"] = {"torch": "2.10.0+xpu"}
        state["probe"] = {
            "ok": (True, True, "2.10.0+xpu"),
            "no card": (True, True, "2.10.0+xpu"),
            "no import": (True, False, None),
            "hang": (False, False, None),
        }[outcome]
        return True

    def probe(*, ask_xpu_card = False):
        if ask_xpu_card:
            stack._TORCH_RUNTIME_XPU_CARD = str(outcome != "no card")
        return (*state["probe"], None, cuda)

    def install(label, *args, **_kwargs):
        restores.append(args)
        state["probe"], state["trio"] = (True, True, version), dict(_CPU_TRIO)

    with (
        patch.object(stack, "_TORCH_BACKEND", backend),
        patch.object(stack, "_RECORDED_TORCH_TAG", recorded),
        patch.object(stack, "_RECORDED_TORCH_TAG_PINNED", pinned),
        patch.object(stack, "_XPU_MOVE_TRIED", tried, create = True),
        patch.object(stack, "_XPU_MOVE_DECLINED", False, create = True),
        patch.object(stack, "_probe_torch_runtime", probe),
        patch.object(stack, "_TORCH_RUNTIME_XPU_CARD", "", create = True),
        patch.object(
            stack,
            "_installed_distribution_version",
            lambda name: state["trio"].get(name) or (unsloth if name == "unsloth" else None),
        ),
        patch.object(stack, "pip_install", install),
        patch.object(stack, "pip_install_try", attempt),
    ):
        needs = stack._xpu_torch_needs_dependency_pass()
        results = []
        for _ in range(2):  # the pass checks torch early and again at the end
            results.append(stack._ensure_xpu_torch())
            results.append(stack._ensure_cpu_torch())
        tag = stack._recordable_torch_flavor_tag(stack._expected_torch_flavor_tag())
        record = (tag, bool(tag) and stack._expected_torch_flavor_was_pinned(tag))
        # The next run starts from the manifest alone.
        with patch.object(stack, "_XPU_MOVE_DECLINED", False, create = True):
            again = stack._xpu_torch_needs_dependency_pass()
        tried = stack._XPU_MOVE_TRIED
    return {
        "needs": needs,
        "installs": installs,
        "restores": restores,
        "torch": state["probe"],
        "record": record,
        "tried": tried,
        "again": again,
        "results": results,
    }


@pytest.mark.parametrize("recorded", ["cpu", None])
@pytest.mark.parametrize("device", ["0x7d55", "0x56a0", "0xe20b"])
def test_an_update_moves_an_older_cpu_install_once(monkeypatch, tmp_path, capsys, recorded, device):
    _pci(monkeypatch, tmp_path, ("0x8086", device, "0x030000"))
    got = _update(recorded)
    assert got["needs"] is True and got["again"] is False
    ((_label, args),) = got["installs"]
    assert args[-2:] == ("--index-url", "https://download.pytorch.org/whl/xpu")
    assert set(stack._XPU_TORCH_PKG_SPEC) <= set(args) and got["restores"] == []
    assert got["record"] == ("xpu", False)
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert "2.4 GB" in line and "7 GB" in line and "UNSLOTH_DISABLE_XPU_AUTO=1" in line


@pytest.mark.parametrize(
    "case",
    [
        "opt-out",
        "pinned family cpu",
        "stated cpu backend",
        "recorded pinned cpu",
        "NVIDIA beside Arc",
        "AMD beside Arc",
        "AMD without a PCI record",
        "non-listed iGPU",
        "ONEAPI_DEVICE_SELECTOR",
        "ZE_AFFINITY_MASK",
        "SYCL_DEVICE_FILTER",
        "SYCL_DEVICE_ALLOWLIST",
        "WSL",
        "aarch64",
        "no torch",
        "macOS",
        "Windows",
        "private CUDA build",
        "private CPU build",
        "recorded CUDA",
    ],
)
def test_an_update_keeps_torch_where_xpu_was_not_the_automatic_choice(monkeypatch, tmp_path, case):
    arc = ("0x8086", "0x7d55", "0x030000")
    kwargs = {}
    if case == "opt-out":
        monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    elif case == "pinned family cpu":
        monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "cpu")
        kwargs["backend"] = "cpu"
    elif case == "stated cpu backend":
        monkeypatch.delenv("UNSLOTH_TORCH_BACKEND_SOURCE")
        kwargs["backend"] = "cpu"
    elif case == "recorded pinned cpu":
        kwargs["pinned"] = True
    elif case == "NVIDIA beside Arc":
        monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: True)
    elif case == "AMD beside Arc":
        _pci(monkeypatch, tmp_path, arc, ("0x1002", "0x744c", "0x030000"))
    elif case == "AMD without a PCI record":
        monkeypatch.setattr(stack, "_has_rocm_gpu", lambda: True)
    elif case == "non-listed iGPU":
        _pci(monkeypatch, tmp_path, ("0x8086", "0x46a6", "0x030000"))
    elif case == "WSL":
        monkeypatch.setattr(stack, "_is_wsl", lambda: True)
    elif case == "aarch64":
        monkeypatch.setattr(stack.platform, "machine", lambda: "aarch64")
    elif case == "no torch":
        monkeypatch.setattr(stack, "NO_TORCH", True)
    elif case == "macOS":
        monkeypatch.setattr(stack, "IS_MACOS", True)
    elif case == "Windows":
        monkeypatch.setattr(stack, "IS_WINDOWS", True)
    elif case == "private CUDA build":
        kwargs.update(version = "2.11.0", cuda = "12.8")
    elif case == "private CPU build":
        kwargs["version"] = "2.12.0a0+git1234"
    elif case == "recorded CUDA":
        kwargs["recorded"] = "cu128"
    else:
        monkeypatch.setenv(case, "0")
    got = _update(**kwargs)
    assert got["installs"] == [] and got["needs"] is False


def test_the_opt_out_is_remembered(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    tag, pinned = _update()["record"]
    assert (tag, pinned) == ("cpu", True)
    monkeypatch.delenv("UNSLOTH_DISABLE_XPU_AUTO")
    assert _update(tag, pinned)["installs"] == []


def test_the_opt_out_is_remembered_after_a_failed_move(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_XPU_AUTO", "1")
    assert _update(tried = "2026.12.17")["record"] == ("cpu", True)


def test_an_offline_pass_leaves_the_cpu_build(monkeypatch, capsys):
    monkeypatch.setenv("UV_OFFLINE", "1")
    got = _update()
    # setup.sh reads the probe and says that the switch waits for the next online update.
    assert got["installs"] == [] and got["needs"] is True and got["record"] == ("cpu", False)
    # Not a failed try: the next online update makes the move.
    assert got["tried"] is None and got["again"] is True
    assert capsys.readouterr().out.count("waits for an online update") == 1


def _is_a_kept_cpu_install(got):
    assert not any(result is False for result in got["results"])  # False aborts the update
    assert got["torch"] == (True, True, "2.11.0+cpu") and got["record"] == ("cpu", False)
    assert got["again"] is False
    return True


def test_a_mirror_without_an_xpu_index_keeps_the_update_working(monkeypatch, capsys):
    monkeypatch.setattr(stack, "_pytorch_whl_leaf_url", lambda leaf: None)
    got = _update()
    assert _is_a_kept_cpu_install(got) and got["installs"] == [] and got["needs"] is False
    assert capsys.readouterr().out.count("this mirror has no XPU index") == 1


@pytest.mark.parametrize("outcome", ["no download", "half", "no import", "hang"])
def test_a_failed_move_keeps_cpu_torch_and_the_update(capsys, outcome):
    got = _update(outcome = outcome)
    assert _is_a_kept_cpu_install(got)
    assert len(got["installs"]) == 1  # not again at the end of the same pass
    if outcome == "no download":
        assert got["restores"] == []
    else:
        ((*specs, flag, index),) = got["restores"]
        assert (flag, index) == ("--index-url", "https://download.pytorch.org/whl/cpu")
        assert specs[-3:] == ["torch==2.11.0", "torchvision==0.26.0", "torchaudio==2.11.0"]
    out = [ln for ln in capsys.readouterr().out.splitlines() if "keeps the CPU build" in ln]
    assert len(out) == 1
    # One try per Unsloth version: this one is done, the next one tries again.
    assert got["tried"] == "2026.12.17"
    assert _update(tried = got["tried"])["installs"] == []
    later = _update(tried = got["tried"], unsloth = "2026.12.18")
    assert later["needs"] is True and later["record"] == ("xpu", False)


def test_an_xpu_build_that_finds_no_card_stays_and_names_the_driver(capsys):
    got = _update(outcome = "no card")
    assert len(got["installs"]) == 1 and got["restores"] == []
    assert got["record"] == ("xpu", False) and got["again"] is False
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if "finds no Intel GPU" in ln]
    for name in ("intel-compute-runtime", "oneapi-level-zero", "libze-intel-gpu1", "libze1"):
        assert name in line
    _update()
    assert "finds no Intel GPU" not in capsys.readouterr().out


@pytest.mark.parametrize("sees_card", [True, False])
def test_only_the_move_asks_the_driver_for_a_card(monkeypatch, tmp_path, sees_card):
    package = tmp_path / "torch"
    package.mkdir()
    asked = tmp_path / "asked"
    (package / "__init__.py").write_text(
        f"""from types import SimpleNamespace as N
__version__ = "2.10.0+xpu"
version = N(hip = None, cuda = None, xpu = "20250301")
xpu = N(is_available = lambda: bool(open({str(asked)!r}, "w")) and {sees_card})
""",
        encoding = "utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(stack, "_TORCH_RUNTIME_XPU", "")
    monkeypatch.setattr(stack, "_TORCH_RUNTIME_XPU_CARD", "")
    assert stack._probe_torch_runtime()[:3] == (True, True, "2.10.0+xpu") and not asked.exists()
    stack._invalidate_torch_runtime_probe()
    assert stack._probe_torch_runtime(ask_xpu_card = True)[:3] == (True, True, "2.10.0+xpu")
    assert asked.exists() and stack._TORCH_RUNTIME_XPU_CARD == str(sees_card)


def test_the_download_shows_progress(monkeypatch):
    events = []

    @contextlib.contextmanager
    def heartbeat(label):
        events.append(label)
        yield
        events.append("end")

    def attempt(*_args, **_kwargs):
        events.append("install")
        return False

    monkeypatch.setattr(stack, "_install_heartbeat", heartbeat)
    monkeypatch.setattr(stack, "_torch_trio_versions", lambda: {})
    monkeypatch.setattr(stack, "pip_install_try", attempt)
    monkeypatch.setattr(
        stack, "_probe_torch_runtime", lambda **_kw: (True, True, "2.11.0+cpu", "", "")
    )
    monkeypatch.setattr(stack, "_XPU_MOVE_DECLINED", False)
    monkeypatch.setattr(stack, "_XPU_MOVE_TRIED", None)
    stack._move_cpu_torch_to_xpu()
    assert events == ["XPU PyTorch", "install", "end"]


def test_a_restore_first_removes_a_half_copied_torch(monkeypatch, tmp_path):
    site = tmp_path / "site"
    for name in ("torch", "torchvision"):
        (site / name).mkdir(parents = True)
    monkeypatch.setattr(stack.sysconfig, "get_path", lambda _key: str(site))
    monkeypatch.setattr(stack, "_torch_trio_versions", lambda: {"torchvision": "0.25.0+xpu"})
    seen = []
    monkeypatch.setattr(
        stack, "pip_install", lambda *_a, **_k: seen.extend(p.name for p in site.iterdir())
    )
    stack._restore_cpu_torch({"torch": "2.11.0+cpu", "torchvision": "0.26.0+cpu"})
    assert seen == ["torchvision"]


def test_a_failed_restore_stops_the_update():
    def broken(*_args, **_kwargs):
        raise SystemExit(1)

    with (
        patch.object(stack, "_torch_trio_versions", lambda: {"torch": "2.11.0+cpu"}),
        patch.object(stack, "pip_install_try", return_value = False),
        patch.object(stack, "_probe_torch_runtime", return_value = (True, False, None, None, None)),
        patch.object(stack, "pip_install", broken),
        pytest.raises(SystemExit),
    ):
        stack._move_cpu_torch_to_xpu()


@pytest.mark.parametrize("short", ["venv", "uv cache", "temp, no uv", "temp, no uv cache"])
def test_too_little_disk_space_downloads_nothing(monkeypatch, tmp_path, capsys, short):
    cache = tmp_path / "uv"
    cache.mkdir()
    monkeypatch.setenv("UV_CACHE_DIR", str(cache / "not" / "made" / "yet"))
    monkeypatch.setattr(stack, "USE_UV", short != "temp, no uv")
    monkeypatch.setenv("UV_NO_CACHE", "1" if short == "temp, no uv cache" else "")
    temp = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setattr(stack.tempfile, "gettempdir", lambda: str(temp))
    full = {"venv": Path(sys.prefix), "uv cache": cache}.get(short, temp)

    def usage(path):
        free = 7 if Path(path) == full else 100
        return type("U", (), {"free": free * 1024**3})()

    monkeypatch.setattr(stack.shutil, "disk_usage", usage)
    got = _update()
    assert _is_a_kept_cpu_install(got) and got["installs"] == []
    out = capsys.readouterr().out
    assert out.count("needs 8 GB of free disk space") == 1 and str(full) in out


def test_a_pass_killed_after_the_switch_records_xpu():
    got = _update("cpu", version = "2.10.0+xpu")
    assert got["installs"] == [] and got["record"] == ("xpu", False)


@pytest.mark.parametrize("pinned", [True, False])
def test_the_rerun_of_a_replaced_installer_keeps_a_cpu_choice(monkeypatch, pinned):
    # The first half has deleted the manifest, so the second half knows only what it is handed.
    monkeypatch.setattr(stack, "_RECORDED_TORCH_TAG", "cpu")
    monkeypatch.setattr(stack, "_RECORDED_TORCH_TAG_PINNED", pinned)
    monkeypatch.setattr(stack, "_XPU_MOVE_TRIED", "2026.12.17")
    monkeypatch.setattr(stack.subprocess, "run", lambda *_a, env, **_k: seen.update(env) or _Done)
    seen, _Done = {}, type("Done", (), {"returncode": 0})
    assert stack._rerun_replaced_installer() == 0
    monkeypatch.setattr(stack.install_manifest, "read_manifest", lambda root = None: None)
    for name in (stack._RERUN_KEPT_CPU_ENV, stack._RERUN_XPU_TRIED_ENV):
        monkeypatch.setenv(name, seen[name])
    spec = importlib.util.spec_from_file_location("studio_stack_rerun", _SPEC.origin)
    rerun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rerun)
    assert rerun._RECORDED_TORCH_TAG_PINNED is pinned
    assert rerun._RECORDED_TORCH_TAG == ("cpu" if pinned else None)
    assert rerun._XPU_MOVE_TRIED == "2026.12.17"


def test_setup_sh_gives_every_xpu_torch_an_xpu_bitsandbytes_after_the_pass():
    setup = (ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
    spec = re.search(r'^_BNB_XPU_SPEC="([^"]+)"', (ROOT / "install.sh").read_text("utf-8"), re.M)[1]
    step = setup.index(f'"install bitsandbytes (xpu)" fast_install --no-deps "{spec}"')
    assert setup.index("--xpu-torch-needs-dependency-pass") < step
    assert setup.index("\n    install_python_stack\n") < step


def test_the_allowlist_matches_hardware_py():
    import ast

    def tables(path):
        out = {}
        for node in ast.parse(path.read_text(encoding = "utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ("_INTEL_XPU_PCI_ID_RANGES", "_INTEL_XPU_PCI_IDS"):
                    value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
                    out[name] = set(ast.literal_eval(value))
        return out

    hardware = tables(ROOT / "studio" / "backend" / "utils" / "hardware" / "hardware.py")
    assert tables(ROOT / "studio" / "install_python_stack.py") == hardware
    assert len(hardware) == 2


@pytest.mark.parametrize("device", ["0x0bd0", "0x0bd5", "0x0b69", "0x0b6e", "0xb084", "0xb087"])
def test_pvc_and_ptl_arc_pro_ids_route(monkeypatch, tmp_path, device):
    _pci(monkeypatch, tmp_path, ("0x8086", device, "0x030000"))
    assert stack._intel_xpu_auto_route_holds()


@pytest.mark.parametrize("mask", ["", "default"])
def test_an_unset_equivalent_mask_keeps_the_route(monkeypatch, tmp_path, mask):
    # Level Zero reads these as no mask, so every Intel GPU stays visible.
    _pci(monkeypatch, tmp_path, ("0x8086", "0x56a0", "0x030000"))
    monkeypatch.setenv("ZE_AFFINITY_MASK", mask)
    assert stack._intel_xpu_auto_route_holds()


def test_an_explicit_pin_wins_over_a_sycl_selector(monkeypatch, tmp_path):
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    monkeypatch.setenv("UNSLOTH_TORCH_INDEX_FAMILY", "xpu")
    assert _run("", None).called
