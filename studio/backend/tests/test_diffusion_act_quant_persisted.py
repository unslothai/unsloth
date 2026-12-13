# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The FP8 / NVFP4 activation quantisers' on-device checks are persisted per card in ``diffusion_probe_cache``: a
returning process reads the stored verdict instead of re-checking, any key change (driver, Triton, torch, card,
kernel source) or a corrupt entry re-checks, an error is never stored, and the kill switches still win."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

from core.inference import diffusion_fp8_act_quant as fq  # noqa: E402
from core.inference import diffusion_fp8_row_quant as frq  # noqa: E402
from core.inference import diffusion_probe_cache as pc  # noqa: E402

_FP = {
    "gpu_name": "NVIDIA L4",
    "gpu_uuid": "GPU-0",
    "capability": "8.9",
    "driver": "nvrm580.95",
    "torch": "2.10.0",
    "triton": "3.6.0",
}


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """A real Namespace on a tmp dir and a fake card fingerprint the test can change; ``new_process()`` drops every
    in-process verdict, as a fresh Studio process would start."""
    fp = dict(_FP)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.setattr(pc, "fingerprint", lambda card: dict(fp, card = card))
    if fq.triton is None:
        monkeypatch.setattr(fq, "triton", object())
    if frq.triton is None:
        monkeypatch.setattr(frq, "triton", object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (8, 9))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(fq, "capturing", lambda device: False)
    monkeypatch.setattr(frq, "capturing", lambda device: False)
    monkeypatch.setattr(frq, "supported", lambda device: True)

    def new_process():
        monkeypatch.setattr(fq, "_STATE", {"verified": {}, "calls": 0, "reason": ""})
        monkeypatch.setattr(
            frq,
            "_STATE",
            {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0},
        )
        fq._STORE.forget()
        frq._STORE.forget()

    new_process()
    return types.SimpleNamespace(fp = fp, new_process = new_process, dir = tmp_path)


def _counting(result):
    calls = []

    def fake(*args, **_kw):
        calls.append(args)
        if isinstance(result, BaseException):
            raise result
        return result

    return fake, calls


_DEV = types.SimpleNamespace(index = 0, type = "cuda")


# ---------------------------------------------------------------- diffusion_fp8_act_quant


@pytest.mark.parametrize("verdict", [True, False])
def test_act_quant_second_process_reads_the_stored_verdict(monkeypatch, cache, verdict):
    fake, calls = _counting(verdict)
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.ready(_DEV) is verdict and len(calls) == 1
    assert (cache.dir / "diffusion_fp8_act_quant.json").is_file()
    cache.new_process()
    assert fq.ready(_DEV) is verdict and len(calls) == 1  # read, not re-checked
    assert fq.describe()["persisted"] == {"0": verdict}


@pytest.mark.parametrize("change", ["driver", "triton", "torch", "card", "source"])
def test_act_quant_key_change_rechecks(monkeypatch, cache, change):
    fake, calls = _counting(
        False
    )  # a negative verdict must never outlive a kernel / Triton / driver change
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.ready(_DEV) is False
    cache.new_process()
    if change == "driver":
        cache.fp["driver"] = "nvrm590.10"
    elif change == "triton":
        cache.fp["triton"] = "3.7.0"
    elif change == "torch":
        cache.fp["torch"] = "2.11.0"
    elif change == "card":
        cache.fp.update(gpu_name = "NVIDIA RTX 5090", gpu_uuid = "GPU-1", capability = "12.0")
    else:
        monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: "edited")
    fake2, calls2 = _counting(True)
    monkeypatch.setattr(fq, "_verify", fake2)
    assert fq.ready(_DEV) is True and len(calls2) == 1


@pytest.mark.parametrize("corrupt", ["garbage", "entry"])
def test_act_quant_corrupt_cache_rechecks(monkeypatch, cache, corrupt):
    fake, calls = _counting(True)
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.ready(_DEV) and len(calls) == 1
    path = cache.dir / "diffusion_fp8_act_quant.json"
    if corrupt == "garbage":
        path.write_bytes(b"\x00{not json")
    else:
        data = json.loads(path.read_text())
        for entry in data.values():
            entry["decisions"] = {k: "yes" for k in entry["decisions"]}
        path.write_text(json.dumps(data))
    cache.new_process()
    assert fq.ready(_DEV) and len(calls) == 2


def test_act_quant_kill_switches_win_over_a_stored_verdict(monkeypatch, cache):
    fake, calls = _counting(True)
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.ready(_DEV)
    cache.new_process()
    monkeypatch.setenv(fq.FAST_QUANT_ENV, "0")
    assert fq.ready(_DEV) is False
    monkeypatch.delenv(fq.FAST_QUANT_ENV)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")  # cache off: checked as before
    cache.new_process()
    assert fq.ready(_DEV) and len(calls) == 2


def test_act_quant_an_error_is_never_stored(monkeypatch, cache):
    fake, calls = _counting(RuntimeError("triton compile failed"))
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.ready(_DEV) is False and "compile failed" in fq.describe()["reason"]
    cache.new_process()
    fake2, calls2 = _counting(True)
    monkeypatch.setattr(fq, "_verify", fake2)
    assert fq.ready(_DEV) is True and len(calls2) == 1


def test_act_quant_prewarm_checks_and_compiles_at_load(monkeypatch, cache):
    fake, calls = _counting(True)
    launched = []
    monkeypatch.setattr(fq, "_verify", fake)
    monkeypatch.setattr(fq, "_warm_launch", lambda device: launched.append(device))
    assert fq.prewarm(torch.device("cuda", 0)) is True
    assert len(calls) == 1 and launched == [torch.device("cuda", 0)]
    assert fq.ready(_DEV) and len(calls) == 1  # the first denoise step finds the verdict
    fake2, _ = _counting(False)
    cache.new_process()
    monkeypatch.setattr(fq, "_verify", fake2)
    monkeypatch.setattr(
        fq, "_STORE", fq._STORE.__class__("x_fresh", ())
    )  # a cold cache: check fails
    assert (
        fq.prewarm(torch.device("cuda", 0)) is False and len(launched) == 1
    )  # no launch after a failed check


def test_act_quant_prewarm_is_a_noop_when_off_or_without_cuda(monkeypatch, cache):
    fake, calls = _counting(True)
    monkeypatch.setattr(fq, "_verify", fake)
    assert fq.prewarm(torch.device("cpu")) is False
    monkeypatch.setenv(fq.FAST_QUANT_ENV, "0")
    assert fq.prewarm(torch.device("cuda", 0)) is False
    assert calls == []


def test_act_quant_second_real_process_reads_the_stored_verdict(tmp_path):
    """Two real interpreters sharing the cache dir: the second never runs the check."""
    code = textwrap.dedent(
        """
        import sys, types, torch
        from core.inference import diffusion_probe_cache as pc, diffusion_fp8_act_quant as fq
        pc._cache_file = lambda: __import__("pathlib").Path(sys.argv[1]) / "diffusion_quant_probe.json"
        pc.fingerprint = lambda card: {"card": card, "driver": "d", "triton": "t", "torch": "x"}
        fq.triton = fq.triton or object()
        fq.capturing = lambda device: False
        torch.cuda.get_device_capability = lambda *_a: (8, 9)
        calls = []
        fq._verify = lambda device: calls.append(1) or True
        print("READY", fq.ready(types.SimpleNamespace(index = 0)), "CHECKS", len(calls))
        """
    )
    outs = []
    for _ in range(2):
        out = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)],
            cwd = str(_BACKEND),
            env = dict(os.environ, CUDA_VISIBLE_DEVICES = ""),
            capture_output = True,
            text = True,
            timeout = 300,
        )
        assert out.returncode == 0, out.stderr[-3000:]
        outs.append(out.stdout.strip().splitlines()[-1])
    assert outs == ["READY True CHECKS 1", "READY True CHECKS 0"]


# ---------------------------------------------------------------- diffusion_fp8_row_quant


def test_row_quant_second_process_reads_each_width(monkeypatch, cache):
    fake, calls = _counting(True)
    monkeypatch.setattr(frq, "_verify", fake)
    dev = torch.device("cuda", 0)
    assert frq.ready(dev, torch.bfloat16, (3072, 12288), (1e-12,)) and len(calls) == 1
    cache.new_process()
    assert frq.ready(dev, torch.bfloat16, (3072, 12288), (1e-12,)) and len(calls) == 1
    assert frq.ready(dev, torch.bfloat16, (3072,), (1e-12,)) and len(calls) == 1
    # a width never checked on this card is still checked, and only it
    assert frq.ready(dev, torch.bfloat16, (3072, 4096), (1e-12,)) and len(calls) == 2
    assert calls[-1][2:] == ((4096,), (1e-12,))
    assert frq.describe()["persisted"] >= 2


def test_row_quant_stored_mismatch_keeps_torchao(monkeypatch, cache):
    def fake(dev, dtype, ks, lbs):
        frq._STATE["failed"] = (ks[-1], lbs[0])
        return False

    monkeypatch.setattr(frq, "_verify", fake)
    dev = torch.device("cuda", 0)
    assert not frq.ready(dev, torch.bfloat16, (64, 128), (1e-12,))
    cache.new_process()
    fake2, calls2 = _counting(True)
    monkeypatch.setattr(frq, "_verify", fake2)
    assert not frq.ready(dev, torch.bfloat16, (128,), (1e-12,)) and calls2 == []
    cache.new_process()
    cache.fp["triton"] = "3.7.0"  # a Triton update re-checks the stored mismatch
    assert frq.ready(dev, torch.bfloat16, (128,), (1e-12,)) and len(calls2) == 1


def test_row_quant_errors_and_ooms_are_never_stored(monkeypatch, cache):
    dev = torch.device("cuda", 0)
    for exc in (RuntimeError("compile failed"), torch.OutOfMemoryError("CUDA out of memory")):
        fake, _calls = _counting(exc)
        monkeypatch.setattr(frq, "_verify", fake)
        assert not frq.ready(dev, torch.bfloat16, (64,), (1e-12,))
        cache.new_process()
    fake, calls = _counting(True)
    monkeypatch.setattr(frq, "_verify", fake)
    assert frq.ready(dev, torch.bfloat16, (64,), (1e-12,)) and len(calls) == 1


def test_row_quant_kill_switch_and_corrupt_file(monkeypatch, cache):
    fake, calls = _counting(True)
    monkeypatch.setattr(frq, "_verify", fake)
    dev = torch.device("cuda", 0)
    assert frq.ready(dev, torch.bfloat16, (64,), (1e-12,))
    cache.new_process()
    monkeypatch.setenv(frq.ROW_QUANT_ENV, "0")
    assert not frq.ready(dev, torch.bfloat16, (64,), (1e-12,))
    monkeypatch.delenv(frq.ROW_QUANT_ENV)
    (cache.dir / "diffusion_fp8_row_quant.json").write_text("[1, 2")
    cache.new_process()
    assert frq.ready(dev, torch.bfloat16, (64,), (1e-12,)) and len(calls) == 2


# ---------------------------------------------------------------- diffusion_nvfp4_act_quant


@pytest.fixture
def nvfp4_env(monkeypatch, cache):
    pytest.importorskip("torchao")
    nvfp4 = pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from core.inference import diffusion_nvfp4_act_quant as aq

    monkeypatch.setattr(nvfp4.NVFP4Tensor, "to_nvfp4", nvfp4.NVFP4Tensor.__dict__["to_nvfp4"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(aq, "_set_compile_cache_tag", lambda tag: None)
    monkeypatch.setattr(aq, "_build_op", lambda: None)

    def new_process():
        monkeypatch.setattr(aq, "_ORIGINAL", None)
        monkeypatch.setattr(
            aq, "_STATE", {"installed": False, "verified": None, "reason": "", "fallback": 0}
        )
        aq._STORE.forget()

    new_process()
    return types.SimpleNamespace(aq = aq, new_process = new_process)


@pytest.mark.parametrize("ok", [True, False])
def test_nvfp4_second_process_skips_the_compiled_check(monkeypatch, cache, nvfp4_env, ok):
    aq = nvfp4_env.aq
    calls = []
    monkeypatch.setattr(aq, "verify", lambda: calls.append(1) or (ok, "stub"))
    assert aq.install_nvfp4_act_quant_patch() is ok and len(calls) == 1
    aq.uninstall_nvfp4_act_quant_patch()
    nvfp4_env.new_process()
    assert aq.install_nvfp4_act_quant_patch() is ok and len(calls) == 1
    assert aq.describe()["persisted"] is True and aq.describe()["installed"] is ok
    aq.uninstall_nvfp4_act_quant_patch()
    nvfp4_env.new_process()
    cache.fp["driver"] = "nvrm590.10"
    assert aq.install_nvfp4_act_quant_patch() is ok and len(calls) == 2
    aq.uninstall_nvfp4_act_quant_patch()


def test_nvfp4_kill_switch_and_errors(monkeypatch, cache, nvfp4_env):
    aq = nvfp4_env.aq
    calls = []
    monkeypatch.setattr(aq, "verify", lambda: calls.append(1) or (True, "stub"))
    assert aq.install_nvfp4_act_quant_patch()
    aq.uninstall_nvfp4_act_quant_patch()
    nvfp4_env.new_process()
    monkeypatch.setenv(aq.FAST_ACT_QUANT_ENV, "0")
    assert aq.install_nvfp4_act_quant_patch() is False and len(calls) == 1
    monkeypatch.delenv(aq.FAST_ACT_QUANT_ENV)
    (cache.dir / "diffusion_nvfp4_act_quant.json").write_text("{")
    nvfp4_env.new_process()

    def boom():
        raise RuntimeError("inductor failed")

    monkeypatch.setattr(aq, "verify", boom)
    assert aq.install_nvfp4_act_quant_patch() is False
    nvfp4_env.new_process()
    monkeypatch.setattr(aq, "verify", lambda: calls.append(1) or (True, "stub"))
    assert aq.install_nvfp4_act_quant_patch() and len(calls) == 2  # the error was not stored
    aq.uninstall_nvfp4_act_quant_patch()


@pytest.mark.parametrize(
    "runtime, device, want",
    [("static", "cuda", True), ("dynamic", "cuda", False), ("static", "mps", False)],
)
def test_video_load_prewarms_only_a_static_w8a8_cuda_load(monkeypatch, runtime, device, want):
    video = pytest.importorskip("core.inference.video")
    from core.inference.diffusion_modelopt_fp8 import MODELOPT_ATTR

    seen = []
    monkeypatch.setattr(fq, "prewarm", lambda dev: seen.append(dev) or True)
    transformer = types.SimpleNamespace(**{MODELOPT_ATTR: {"runtime": runtime, "fp8": 3}})
    target = types.SimpleNamespace(device = device, torch_device = f"{device}:1")
    assert video._prewarm_modelopt_act_quant(transformer, target) is want
    assert seen == (["cuda:1"] if want else [])
    monkeypatch.setattr(fq, "prewarm", lambda dev: 1 / 0)
    assert video._prewarm_modelopt_act_quant(transformer, target) is False  # never raises


# ---------------------------------------------------------------- diffusion_int8_fused (_device_ok / _act_quant_device_ok)


@pytest.fixture
def i8(monkeypatch, cache):
    from core.inference import diffusion_int8_fused as fused

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fused, "is_rocm_torch", lambda _torch: False)
    monkeypatch.setattr(fused, "_triton_version_ok", lambda *a: True)
    monkeypatch.setattr(fused, "_triton_jit_toolchain_ok", lambda: True)
    monkeypatch.setattr(fused, "_kernels", lambda: object())
    monkeypatch.setattr(fused, "_op", lambda: object())
    monkeypatch.setattr(fused, "_act_quant_op", lambda: object())

    def new_process():
        fused._device_ok.cache_clear()
        fused._act_quant_device_ok.cache_clear()
        fused._STORE.forget()

    new_process()
    yield types.SimpleNamespace(fused = fused, new_process = new_process)
    new_process()


@pytest.mark.parametrize(
    "fn, check", [("_device_ok", "_device_check"), ("_act_quant_device_ok", "_act_quant_check")]
)
@pytest.mark.parametrize("verdict", [True, False])
def test_int8_fused_second_process_reads_the_stored_verdict(
    monkeypatch, cache, i8, fn, check, verdict
):
    fake, calls = _counting(verdict)
    monkeypatch.setattr(i8.fused, check, fake)
    assert getattr(i8.fused, fn)(0) is verdict and len(calls) == 1
    i8.new_process()
    assert getattr(i8.fused, fn)(0) is verdict and len(calls) == 1
    assert (
        getattr(i8.fused, fn)(1) is verdict and len(calls) == 2
    )  # another card is checked on its own
    i8.new_process()
    cache.fp["driver"] = "nvrm590.10"  # a driver update re-checks, a stored mismatch included
    assert getattr(i8.fused, fn)(0) is verdict and len(calls) == 3


@pytest.mark.parametrize(
    "fn, check", [("_device_ok", "_device_check"), ("_act_quant_device_ok", "_act_quant_check")]
)
def test_int8_fused_errors_corrupt_entries_and_kill_switch(monkeypatch, cache, i8, fn, check):
    fake, _ = _counting(RuntimeError("ptxas failed"))
    monkeypatch.setattr(i8.fused, check, fake)
    assert getattr(i8.fused, fn)(0) is False  # an error keeps the stock path ...
    i8.new_process()
    fake, calls = _counting(True)
    monkeypatch.setattr(i8.fused, check, fake)
    assert getattr(i8.fused, fn)(0) is True and len(calls) == 1  # ... and was never stored
    path = cache.dir / "diffusion_int8_fused.json"
    data = json.loads(path.read_text())
    for entry in data.values():
        entry["decisions"] = {k: 1 for k in entry["decisions"]}  # not a bool: re-checked
    path.write_text(json.dumps(data))
    i8.new_process()
    assert getattr(i8.fused, fn)(0) is True and len(calls) == 2
    i8.new_process()
    monkeypatch.setattr(
        i8.fused, "_kernels", lambda: None
    )  # no Triton kernels: stock path, no stored read
    assert getattr(i8.fused, fn)(0) is False and len(calls) == 2


# ---------------------------------------------------------------- LTX-2.5 / Qwen-Image-2.1 fused QK norm + RoPE probes


@pytest.fixture
def rope_probes(monkeypatch, cache):
    import contextlib

    from core.inference import diffusion_qwenimage21_qkrope as q21
    from core.inference import video_ltx25_qk_rope as ltx

    monkeypatch.setattr(torch.cuda, "device", lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(q21, "_capturing", lambda dev: False)

    def new_process():
        monkeypatch.setattr(ltx, "_VERDICTS", {})
        monkeypatch.setattr(q21, "_VERDICTS", {})
        ltx._STORE.forget()
        q21._STORE.forget()

    new_process()
    return types.SimpleNamespace(ltx = ltx, q21 = q21, new_process = new_process)


@pytest.mark.parametrize("passed", [True, False])
def test_ltx25_probe_second_process_reads_the_stored_verdict(
    monkeypatch, cache, rope_probes, passed
):
    ltx = rope_probes.ltx
    fake, calls = _counting(passed)
    monkeypatch.setattr(ltx, "_probe", fake)
    q, table = torch.zeros(1, 4, 4096, dtype = torch.bfloat16), torch.zeros(1, dtype = torch.float32)
    assert ltx.verdict(q, 32, table, True) is passed and len(calls) == 1
    rope_probes.new_process()
    assert ltx.verdict(q, 32, table, True) is passed and len(calls) == 1
    assert (
        ltx.verdict(q, 32, table, False) is passed and len(calls) == 2
    )  # another shape key: probed
    rope_probes.new_process()
    cache.fp["triton"] = "3.7.0"
    assert ltx.verdict(q, 32, table, True) is passed and len(calls) == 3


def test_ltx25_probe_error_is_never_stored_and_corrupt_rechecks(monkeypatch, cache, rope_probes):
    ltx = rope_probes.ltx
    fake, _ = _counting(RuntimeError("JIT failed"))
    monkeypatch.setattr(ltx, "_probe", fake)
    q, table = torch.zeros(1, 4, 4096, dtype = torch.bfloat16), torch.zeros(1, dtype = torch.float32)
    assert ltx.verdict(q, 32, table, True) is False
    rope_probes.new_process()
    fake, calls = _counting(True)
    monkeypatch.setattr(ltx, "_probe", fake)
    assert ltx.verdict(q, 32, table, True) is True and len(calls) == 1
    (cache.dir / "diffusion_ltx25_qk_rope.json").write_text("not json")
    rope_probes.new_process()
    assert ltx.verdict(q, 32, table, True) is True and len(calls) == 2


@pytest.mark.parametrize(
    "result",
    [
        {"exact": True, "fusion": ("x", "s"), "why": ""},
        {"exact": False, "fusion": ("x", "s"), "why": "q differs (seed 11)"},
    ],
)
def test_q21_qkrope_second_process_reads_the_stored_verdict(
    monkeypatch, cache, rope_probes, result
):
    q21 = rope_probes.q21
    fake, calls = _counting(result)
    monkeypatch.setattr(q21, "_check", fake)
    dev = torch.device("cuda", 0)
    assert q21.verdict(dev, torch.bfloat16)["exact"] is result["exact"] and len(calls) == 1
    rope_probes.new_process()
    found = q21.verdict(dev, torch.bfloat16)
    assert len(calls) == 1 and found["persisted"] is True
    assert found["exact"] is result["exact"] and found["fusion"] == result["fusion"]
    rope_probes.new_process()
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: "edited")
    q21.verdict(dev, torch.bfloat16)
    assert len(calls) == 2


def test_q21_qkrope_stored_verdict_is_kept_for_graph_capture(monkeypatch, cache, rope_probes):
    q21 = rope_probes.q21
    fake, calls = _counting({"exact": True, "fusion": ("x", "s"), "why": ""})
    monkeypatch.setattr(q21, "_check", fake)
    dev = torch.device("cuda", 0)
    q21.verdict(dev, torch.bfloat16)
    rope_probes.new_process()
    assert q21.verdict(dev, torch.bfloat16)["persisted"] is True and len(calls) == 1
    monkeypatch.setattr(q21, "_capturing", lambda device: True)
    found = q21.verdict(dev, torch.bfloat16)
    assert found is not None and found["exact"] is True and len(calls) == 1


def test_q21_qkrope_launch_error_is_never_stored(monkeypatch, cache, rope_probes):
    q21 = rope_probes.q21
    fake, _ = _counting(
        {"exact": False, "fusion": ("x",), "why": "RuntimeError: ptxas", "error": True}
    )
    monkeypatch.setattr(q21, "_check", fake)
    dev = torch.device("cuda", 0)
    assert q21.verdict(dev, torch.bfloat16)["exact"] is False
    rope_probes.new_process()
    fake, calls = _counting({"exact": True, "fusion": ("x", "s"), "why": ""})
    monkeypatch.setattr(q21, "_check", fake)
    assert q21.verdict(dev, torch.bfloat16)["exact"] is True and len(calls) == 1
    path = cache.dir / "diffusion_qwenimage21_qkrope.json"
    data = json.loads(path.read_text())
    for entry in data.values():
        entry["decisions"] = {
            k: {"exact": True, "fusion": None} for k in entry["decisions"]
        }  # unusable
    path.write_text(json.dumps(data))
    rope_probes.new_process()
    assert q21.verdict(dev, torch.bfloat16)["exact"] is True and len(calls) == 2
