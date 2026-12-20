# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ROCm load probes (regional compile, SDPA children, RDNA W8A8 parity) persist their verdicts in the probe cache,
so a returning process skips them; a toolchain change re-probes; NVIDIA never reaches them. CPU-only fakes."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_attention as attn
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_probe_cache as pc
from core.inference import diffusion_rocm_compile as rc
from core.inference import diffusion_speed as speed


@pytest.fixture
def rocm(monkeypatch, tmp_path):
    """A visible gfx1151 card on a ROCm torch with a readable driver; ``new_process()`` drops every in-RAM answer."""
    props = types.SimpleNamespace(
        name = "AMD Radeon 8060S", uuid = "GPU-amd-1", major = 11, minor = 5, gcnArchName = "gfx1151"
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(torch.version, "hip", "7.1.25424")
    monkeypatch.setattr(torch, "__version__", "2.9.1+rocm7.1")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    monkeypatch.delenv(rc.ENV, raising = False)
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    state = {"driver": "hipdriver70125424,amdgpu6.16.6"}
    monkeypatch.setattr(pc, "_rocm_driver", lambda: state["driver"])
    monkeypatch.setattr(
        pc, "_nvidia_driver", lambda: pytest.fail("a ROCm card asked the NVIDIA driver")
    )

    def new_process():
        monkeypatch.setattr(pc, "_DRIVER", [])
        rc._reset_for_tests()
        getattr(attn, "_SDPA_CHILD_STORE", []).clear()
        getattr(rdna, "_PARITY_STORE", []).clear()

    new_process()
    state["new_process"] = new_process
    state["props"] = props
    yield state
    new_process()


def _counting_probe(monkeypatch, verdict = (True, "rel max err 0.00415, 25.6s")):
    calls = []

    def probe(
        torch_mod,
        index,
        device = None,
    ):
        calls.append(index)
        return verdict

    monkeypatch.setattr(rc, "_probe", probe)
    return calls


# (a) a second process reads the stored verdict and does not compile


def test_a_returning_process_reads_the_stored_compile_verdict(monkeypatch, rocm, caplog):
    calls = _counting_probe(monkeypatch)
    assert rc.rocm_block_compile_probe(0) == (True, "rel max err 0.00415, 25.6s")
    assert calls == [0]
    rocm["new_process"]()
    assert rc.rocm_block_compile_known(0) is None  # status reads never touch the disk
    ok, why = rc.rocm_block_compile_probe(0)
    assert (ok, calls) == (True, [0])
    assert "rel max err 0.00415" in why
    assert rc.probe_result(0) == (ok, why)


@pytest.mark.parametrize(
    ("why", "stored"),
    [
        ("compiled block disagrees with eager (rel max err 0.3)", True),
        ("non-finite compiled output", True),
        ("OutOfMemoryError: HIP out of memory", False),
        ("BrokenProcessPool: worker died", False),
        ("InductorError: hipcc failed", False),
    ],
)
def test_an_accuracy_failure_persists_but_an_error_or_oom_reprobes(monkeypatch, rocm, why, stored):
    calls = _counting_probe(monkeypatch, (False, why))
    assert rc.rocm_block_compile_probe(0)[0] is False
    rocm["new_process"]()
    assert rc.rocm_block_compile_probe(0)[0] is False
    assert calls == ([0] if stored else [0, 0])


def test_kill_switch_and_force_skip_the_store(monkeypatch, rocm, tmp_path):
    calls = _counting_probe(monkeypatch)
    monkeypatch.setenv(rc.ENV, "0")
    assert rc.rocm_block_compile_probe(0)[0] is False
    monkeypatch.setenv(rc.ENV, "1")
    assert rc.rocm_block_compile_probe(0)[0] is True
    assert calls == []
    assert not list(tmp_path.glob("diffusion_rocm_block_compile.json"))


# (b) the key invalidates on a version change


@pytest.mark.parametrize("change", ["torch", "driver", "arch", "triton", "source", "env"])
def test_a_toolchain_change_reprobes(monkeypatch, rocm, change):
    calls = _counting_probe(monkeypatch)
    rc.rocm_block_compile_probe(0)
    rocm["new_process"]()
    if change == "torch":
        monkeypatch.setattr(torch, "__version__", "2.10.0+rocm7.2")
    elif change == "driver":
        rocm["driver"] = "hipdriver70226000,amdgpu6.17.0"
    elif change == "arch":
        monkeypatch.setattr(rocm["props"], "gcnArchName", "gfx1201")
    elif change == "triton":
        real = pc._triton_version()
        monkeypatch.setattr(pc, "_triton_version", lambda: f"{real}-changed")
    elif change == "source":
        monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: "edited")
    else:
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    rc.rocm_block_compile_probe(0)
    assert calls == [0, 0]


def test_amd_sdk_wheel_without_torch_version_hip_reads_the_rocm_driver(monkeypatch, rocm):
    # AMD SDK / Radeon wheels leave torch.version.hip unset; asking the NVIDIA driver returned None, so nothing persisted.
    monkeypatch.setattr(torch.version, "hip", None)
    fp = pc.fingerprint("cuda:0")
    assert fp is not None and fp["driver"] == rocm["driver"]
    calls = _counting_probe(monkeypatch)
    rc.rocm_block_compile_probe(0)
    rocm["new_process"]()
    rc.rocm_block_compile_probe(0)
    assert calls == [0]


# (c) NVIDIA is unchanged


def test_nvidia_never_probes_reads_or_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu130")
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    rc._reset_for_tests()
    monkeypatch.setattr(rc, "_probe", lambda *a, **k: pytest.fail("compiled on NVIDIA"))
    monkeypatch.setattr(
        rc, "_namespace", lambda: pytest.fail("probe cache read on NVIDIA"), raising = False
    )
    assert rc.rocm_block_compile_probe(0) == (True, "not ROCm")
    target = types.SimpleNamespace(backend = "cuda", ordinal = 0)
    assert speed.rocm_compile_probe_passes(target) is True
    assert speed.rocm_compile_probe_passes(target, probe = False) is True
    assert not list(tmp_path.iterdir())


def test_nvidia_fingerprint_keeps_asking_the_nvidia_driver(monkeypatch, tmp_path):
    props = types.SimpleNamespace(name = "NVIDIA L4", uuid = "GPU-nv", major = 8, minor = 9)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu130")
    monkeypatch.setattr(pc, "_DRIVER", [])
    monkeypatch.setattr(pc, "_nvidia_driver", lambda: "nvrm580.95.05")
    monkeypatch.setattr(
        pc, "_rocm_driver", lambda: pytest.fail("an NVIDIA card asked the ROCm driver")
    )
    fp = pc.fingerprint("cuda:0")
    assert fp is not None and fp["driver"] == "nvrm580.95.05" and fp["hip"] == "None"


# (d) a small host compiles the probe in-process


@pytest.mark.parametrize(
    ("cpus", "env", "expected"),
    [
        (4, None, 1),  # cgroup CPU quota below Inductor's pool
        (None, None, None),  # no quota keeps Inductor's choice
        (32, None, None),
        (64, None, None),
        (4, "8", None),  # an explicit TORCHINDUCTOR_COMPILE_THREADS wins
    ],
)
def test_small_host_caps_the_probe_compile_pool(monkeypatch, cpus, env, expected):
    monkeypatch.setattr(rc, "_cpu_limit", lambda: cpus)
    if env is None:
        monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising = False)
    else:
        monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", env)
    assert rc.probe_compile_threads(32) == expected
    assert rc.probe_compile_threads(1) is None


@pytest.mark.parametrize(("small", "expected"), [(True, 1), (False, "unchanged")])
def test_the_probe_compiles_under_the_cap_and_restores_it(monkeypatch, small, expected):
    cfg = torch._inductor.config
    before = cfg.compile_threads
    monkeypatch.setattr(cfg, "compile_threads", 32)
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising = False)
    monkeypatch.setattr(rc, "_cpu_limit", lambda: 4 if small else 64)
    seen = []

    def fake_compile(module, **kwargs):
        def run(*args):
            seen.append(cfg.compile_threads)
            return module(*args)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    ok, why = rc._probe(torch, 0, device = torch.device("cpu"))
    assert ok, why
    assert seen == [1, 1] if expected == 1 else seen == [32, 32]
    assert cfg.compile_threads == 32
    monkeypatch.setattr(cfg, "compile_threads", before)


# the other two uncached ROCm probes


def test_sdpa_children_are_answered_from_the_store_on_return(monkeypatch, rocm):
    runs = []
    monkeypatch.setattr(
        attn, "_run_rocm_sdpa_children", lambda d, t: runs.append(d) or ("math", "flash")
    )
    monkeypatch.setattr(attn, "SDPA_MATH", "math")
    monkeypatch.setattr(attn, "SDPA_FLASH", "flash")
    monkeypatch.setattr(attn, "_rocm_children_experimental", lambda d: True)
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ("math", "flash")
    rocm["new_process"]()
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ("math", "flash")
    assert runs == ["cuda:0"]
    # A different experimental-kernel answer is another slot.
    monkeypatch.setattr(attn, "_rocm_children_experimental", lambda d: False)
    attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16)
    assert runs == ["cuda:0", "cuda:0"]


def test_incomplete_sdpa_children_answers_are_never_stored(monkeypatch, rocm):
    runs = []
    monkeypatch.setattr(attn, "_run_rocm_sdpa_children", lambda d, t: runs.append(d) or ())
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ()
    rocm["new_process"]()
    assert attn._rocm_sdpa_children_stored("cuda:0", torch.bfloat16) == ()
    assert len(runs) == 2


def _rdna_ready(monkeypatch, verdict):
    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": None, "mm": None}
    )
    monkeypatch.delenv(rdna.RDNA_TRITON_ENV, raising = False)
    monkeypatch.setattr(rdna, "_triton_version_ok", lambda: True)
    monkeypatch.setattr(rdna, "_kernels", lambda: types.SimpleNamespace())
    monkeypatch.setattr(rdna, "_ops", lambda: types.SimpleNamespace(rotq = "rotq", mm = "mm"))
    calls = []
    monkeypatch.setattr(rdna, "_probe", lambda key: calls.append(key) or verdict)
    return calls


@pytest.mark.parametrize(
    ("verdict", "stored"),
    [
        (None, True),
        ("int8 GEMM differs (torch.bfloat16)", True),
        ("rotq: OutOfMemoryError: x", False),
    ],
)
def test_rdna_w8a8_parity_persists_passes_and_mismatches_only(monkeypatch, rocm, verdict, stored):
    calls = _rdna_ready(monkeypatch, verdict)
    assert rdna.prepare("cuda:0") is (verdict is None)
    rocm["new_process"]()
    _rdna_ready(monkeypatch, verdict)
    calls2 = _rdna_ready(monkeypatch, verdict)
    assert rdna.prepare("cuda:0") is (verdict is None)
    assert len(calls) == 1 and len(calls2) == (0 if stored else 1)
    assert rdna.enabled_for(0) is (verdict is None)


def test_rdna_w8a8_parity_digest_covers_the_modules_the_probe_runs():
    from pathlib import Path
    here = Path(rdna.__file__).resolve().parent
    for name in (
        "diffusion_convrot.py",
        "diffusion_rdna_int8_tile_race.py",
        "diffusion_native_w8a8_rdna.py",
        "triton_closure_globals.py",
    ):
        assert name in rdna._PARITY_SOURCES
        assert (here / name).is_file()


def test_a_cgroup_v1_quota_caps_the_probe_pool(monkeypatch, tmp_path):
    # Older container runtimes expose only cpu.cfs_quota_us / cpu.cfs_period_us.
    from utils import cpu_threads

    monkeypatch.setattr(cpu_threads.sys, "platform", "linux")
    monkeypatch.setattr(cpu_threads, "_cgroup_v2_cpu_quota", lambda *a, **k: None)
    monkeypatch.setattr(cpu_threads, "_cgroup_v1_cpu_quota", lambda *a, **k: 4.0)
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising = False)
    assert rc._cpu_limit() == 4
    assert rc.probe_compile_threads(32) == 1


def test_a_rocm_package_repair_reprobes(monkeypatch, rocm):
    # `unsloth studio update` can repair the AMD device / SDK packages under the same torch version.
    monkeypatch.setattr(pc, "_ROCM_DISTS", [["amd-torch-device-gfx1151==1.0"]])
    calls = _counting_probe(monkeypatch)
    rc.rocm_block_compile_probe(0)
    rocm["new_process"]()
    monkeypatch.setattr(pc, "_ROCM_DISTS", [["amd-torch-device-gfx1151==1.1"]])
    rc.rocm_block_compile_probe(0)
    assert calls == [0, 0]


def test_nvidia_fingerprint_has_no_rocm_packages(monkeypatch):
    props = types.SimpleNamespace(name = "NVIDIA L4", uuid = "GPU-nv", major = 8, minor = 9)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu130")
    monkeypatch.setattr(pc, "_DRIVER", [])
    monkeypatch.setattr(pc, "_nvidia_driver", lambda: "nvrm580.95.05")
    monkeypatch.setattr(pc, "_rocm_distributions", lambda: pytest.fail("NVIDIA read ROCm packages"))
    monkeypatch.setenv(
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1"
    )  # Studio sets it on every platform
    fp = pc.fingerprint("cuda:0")
    assert fp is not None and "rocm_packages" not in fp
    assert "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL" not in fp["env"]


def test_rocm_distributions_skip_a_broken_dist(monkeypatch):
    import importlib.metadata as md

    def dist(name, version):
        return types.SimpleNamespace(
            metadata = None if name is None else {"Name": name}, version = version
        )

    fakes = [
        dist("numpy", "2.0"),
        dist(None, "?"),
        dist("amd-torch-device-gfx1151", "7.2"),
        dist("rocm-sdk-core", "7.2"),
    ]
    monkeypatch.setattr(md, "distributions", lambda: iter(fakes))
    monkeypatch.setattr(pc, "_ROCM_DISTS", [])
    assert pc._rocm_distributions() == ["amd-torch-device-gfx1151==7.2", "rocm-sdk-core==7.2"]


@pytest.mark.parametrize(
    "name",
    ["PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "TRITON_INTERPRET", "HSA_OVERRIDE_GFX_VERSION"],
)
def test_rocm_runtime_switches_key_rocm_fingerprints_only(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    assert name in pc._env_switches(rocm = True)
    assert name not in pc._env_switches()
