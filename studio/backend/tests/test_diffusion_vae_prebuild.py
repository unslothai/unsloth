# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""First-start fused-VAE Triton prebuild in a child process (``diffusion_vae_prebuild``)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch.torch_version import TorchVersion  # noqa: E402


from core.inference import diffusion_vae_prebuild as prebuild  # noqa: E402

# Faking NVIDIA must also clear a +rocm version tag.
_CUDA_TORCH_VERSION = TorchVersion(str(torch.__version__).split("+")[0] + "+cu130")

BACKEND = Path(__file__).resolve().parents[1]


class _Param:
    def __init__(self, dtype, device):
        self.dtype = dtype
        self.device = device

    def is_floating_point(self):
        return True


class _Decoder:
    def __init__(self, param):
        self._p = param

    def parameters(self):
        yield self._p


def _vae(
    config,
    *,
    fused = 5,
    device = types.SimpleNamespace(type = "cuda", index = 1),
):
    vae = types.SimpleNamespace(config = config, decoder = _Decoder(_Param(torch.bfloat16, device)))
    vae._unsloth_vae_fused_installed = fused
    return vae


def test_plan_describes_the_class_config_dtype_and_a_small_latent():
    job = prebuild.plan(
        types.SimpleNamespace(vae = _vae({"latent_channels": 16, "block_out_channels": (128, 256)}))
    )
    assert job["name"] == "SimpleNamespace" and job["dtype"] == "bfloat16" and job["device"] == 1
    assert job["shape"] == [1, 16, prebuild._LATENT_SIDE, prebuild._LATENT_SIDE]
    assert job["config"]["block_out_channels"] == [128, 256]  # JSON-safe for the spawn
    video = prebuild.plan(types.SimpleNamespace(vae = _vae({"z_dim": 16})))
    assert video["shape"] == [1, 16, 1, prebuild._LATENT_SIDE, prebuild._LATENT_SIDE]


def test_nothing_to_prebuild_without_fused_passes_on_a_cuda_vae():
    assert prebuild.plan(types.SimpleNamespace(vae = None)) is None
    assert prebuild.plan(types.SimpleNamespace(vae = _vae({"latent_channels": 4}, fused = 0))) is None
    cpu = types.SimpleNamespace(type = "cpu", index = None)
    assert (
        prebuild.plan(types.SimpleNamespace(vae = _vae({"latent_channels": 4}, device = cpu))) is None
    )
    assert prebuild.plan(types.SimpleNamespace(vae = _vae({"something_else": 1}))) is None


def test_restart_and_kill_switch_never_spawn(monkeypatch):
    spawned = []
    monkeypatch.setattr(prebuild, "_spawn", lambda job, logger: spawned.append(job) or True)
    monkeypatch.setattr(prebuild, "plan", lambda pipe: {"device": 0})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64 * 1024**3, 96 * 1024**3))
    pipe = types.SimpleNamespace()
    assert prebuild.maybe_kick(pipe, types.SimpleNamespace(hit = True)) is False
    assert prebuild.maybe_kick(pipe, None) is False
    monkeypatch.setenv("UNSLOTH_DIFFUSION_VAE_PREBUILD", "0")
    assert prebuild.maybe_kick(pipe, types.SimpleNamespace(hit = False)) is False
    monkeypatch.delenv("UNSLOTH_DIFFUSION_VAE_PREBUILD")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 * 1024**3, 24 * 1024**3))
    assert (
        prebuild.maybe_kick(pipe, types.SimpleNamespace(hit = False)) is False
    )  # too little VRAM for a 2nd context
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64 * 1024**3, 96 * 1024**3))
    assert prebuild.maybe_kick(pipe, types.SimpleNamespace(hit = False)) is True
    assert spawned == [{"device": 0, "owner": "image"}]


def test_a_video_vae_plans_a_5d_latent():
    job = prebuild.plan(
        types.SimpleNamespace(
            vae = _vae({"latent_channels": 128, "temporal_compression_ratio": 8, "patch_size": 4})
        )
    )
    assert job["shape"] == [1, 128, *prebuild._VIDEO_LATENT]


def _video_gates(
    monkeypatch,
    tmp_path,
    name = "AutoencoderKLLTX2Video",
):
    spawned = []
    monkeypatch.setattr(prebuild, "_spawn", lambda job, logger: spawned.append(job) or True)
    monkeypatch.setattr(
        prebuild,
        "plan",
        lambda pipe: {
            "name": name,
            "config": {"a": 1},
            "dtype": "bfloat16",
            "shape": [1],
            "device": 0,
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64 * 1024**3, 96 * 1024**3))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    return spawned


def test_video_kick_spawns_once_per_triton_cache(monkeypatch, tmp_path):
    spawned = _video_gates(monkeypatch, tmp_path)
    pipe = types.SimpleNamespace()
    assert prebuild.maybe_kick_video(pipe) is True
    marker = spawned[0]["marker"]
    assert marker.startswith(str(tmp_path)) and not os.path.exists(marker)
    # the child writes the marker after its decode: the next load (or restart) on this cache spawns nothing
    os.makedirs(os.path.dirname(marker))
    Path(marker).write_text("x")
    assert prebuild.maybe_kick_video(pipe) is False
    assert len(spawned) == 1
    # another card arch keys another build
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert prebuild.maybe_kick_video(pipe) is True


def test_video_kick_gates(monkeypatch, tmp_path):
    spawned = _video_gates(monkeypatch, tmp_path)
    pipe = types.SimpleNamespace()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_VAE_PREBUILD", "0")
    assert prebuild.maybe_kick_video(pipe) is False
    monkeypatch.delenv("UNSLOTH_DIFFUSION_VAE_PREBUILD")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 * 1024**3, 24 * 1024**3))
    assert prebuild.maybe_kick_video(pipe) is False  # too little VRAM for a 2nd context
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64 * 1024**3, 96 * 1024**3))
    monkeypatch.setattr(prebuild, "plan", lambda pipe: None)
    assert prebuild.maybe_kick_video(pipe) is False
    assert spawned == []
    other = _video_gates(
        monkeypatch, tmp_path, name = "AutoencoderKLWan"
    )  # only the measured video VAE
    assert prebuild.maybe_kick_video(pipe) is False and other == []


def test_video_kick_never_raises(monkeypatch, tmp_path):
    _video_gates(monkeypatch, tmp_path)

    def boom(job, logger):
        raise RuntimeError("spawn failed")

    monkeypatch.setattr(prebuild, "_spawn", boom)
    assert prebuild.maybe_kick_video(types.SimpleNamespace()) is False


@pytest.mark.parametrize(
    "owner, room_mib, starts",
    [
        ("image", None, True),
        ("image", 12_288, True),
        ("image", 12_287, False),
        ("download", 6_144, True),
        ("download", 6_143, False),
    ],
)
def test_no_child_where_ram_plus_page_file_cannot_hold_it(monkeypatch, owner, room_mib, starts):
    import multiprocessing as mp

    from core.inference import diffusion_memory as mem

    class Started(Exception):
        pass

    def start(_method):
        raise Started

    monkeypatch.setattr(mem, "_windows_commit_room_for_blocks_mib", lambda: room_mib)
    monkeypatch.setattr(mp, "get_context", start)
    job = {"name": "AutoencoderKLFlux2", "device": 0, "owner": owner}
    if starts:
        with pytest.raises(Started):
            prebuild._spawn(job, None)
    else:
        assert prebuild._spawn(job, None) is False


@pytest.mark.skipif(sys.platform != "win32", reason = "reads the memory of a real Windows")
def test_windows_itself_says_what_is_free(monkeypatch):
    from core.inference import diffusion_memory as mem

    monkeypatch.delenv(mem.WINDOWS_COMMIT_BLOCKS_ENV, raising = False)
    room = mem._windows_commit_room_for_blocks_mib()
    assert room and not prebuild._commit_is_short((room // 2) << 20)
    assert prebuild._commit_is_short((room + 16_384) << 20)


def test_a_quit_during_the_load_never_starts_the_child(monkeypatch):
    import multiprocessing as mp

    from utils import process_lifetime

    started = []
    monkeypatch.setattr(mp, "get_context", lambda method: started.append(method))
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: True)
    assert prebuild._spawn({"name": "AutoencoderKL"}, None) is False
    assert started == []


def test_unload_kills_a_child_that_is_still_building():
    class _Proc:
        pid = None
        alive = True

        def is_alive(self):
            return self.alive

        def kill(self):
            self.alive = False

        def join(self, timeout = None):
            pass

    proc = _Proc()
    prebuild._LIVE[proc] = ("image", 0)
    assert prebuild.cancel_all("image") == 1
    assert proc.alive is False and proc not in prebuild._LIVE
    assert prebuild.cancel_all() == 0


class _LiveProc:
    pid = None

    def __init__(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def kill(self):
        self.alive = False

    def join(self, timeout = None):
        pass


def test_an_unload_cancels_only_its_own_kind_of_child():
    image, video = _LiveProc(), _LiveProc()
    prebuild._LIVE[image] = ("image", 0)
    prebuild._LIVE[video] = ("video", 0)
    try:
        assert prebuild.cancel_all("video") == 1
        assert video.alive is False and image.alive is True and image in prebuild._LIVE
        assert prebuild.cancel_all("image") == 1
        assert image.alive is False and not prebuild._LIVE
    finally:
        prebuild._LIVE.clear()


@pytest.mark.parametrize("free_gib, stopped", [(6.5, True), (12.0, False)])
def test_a_render_on_a_tight_card_stops_the_building_video_child(monkeypatch, free_gib, stopped):
    import core.inference.diffusion_memory as mem

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (int(free_gib * 2**30), 24 * 2**30))
    monkeypatch.setattr(mem, "user_budget_reserve_bytes", lambda d, t: 0)
    video, image = _LiveProc(), _LiveProc()
    prebuild._LIVE[video] = ("video", 0)
    prebuild._LIVE[image] = ("image", 0)
    try:
        assert prebuild.yield_to_render("video") == int(stopped)
        assert video.alive is (not stopped)
        assert image.alive is True  # another owner's child is never touched
    finally:
        prebuild._LIVE.clear()


def test_the_video_marker_follows_the_triton_cache_key_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 9))
    job = {
        "name": "AutoencoderKLLTX2Video",
        "config": {"a": 1},
        "dtype": "bfloat16",
        "shape": [1, 128, 2, 8, 8],
        "device": 0,
    }
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising = False)
    a = prebuild._marker_path(job)
    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "1")
    b = prebuild._marker_path(job)
    assert a != b and a.startswith(str(tmp_path)) and b.startswith(str(tmp_path))


@pytest.mark.parametrize("dist", ["triton", "triton-windows", "triton-rocm"])
def test_a_new_triton_builds_the_kernels_again_under_every_name(monkeypatch, tmp_path, dist):
    import importlib.metadata as metadata

    real, installed = metadata.version, {}

    def version(name):
        if not name.startswith(("triton", "pytorch-triton")):
            return real(name)
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 9))
    job = {"name": "x", "config": {}, "dtype": "bf16", "shape": [1], "device": 0}
    installed[dist] = "3.7.0"
    before = prebuild._marker_path(job)
    installed[dist] = "3.8.0"
    assert before and prebuild._marker_path(job) != before


def test_legacy_triton_cache_dir_honours_triton_home(monkeypatch, tmp_path):
    import builtins

    real_import = builtins.__import__

    def no_triton(name, *args, **kwargs):
        if name == "triton":
            raise ImportError("no triton")
        return real_import(name, *args, **kwargs)

    monkeypatch.delenv("TRITON_CACHE_DIR", raising = False)
    monkeypatch.setenv("TRITON_HOME", str(tmp_path))
    monkeypatch.setattr(builtins, "__import__", no_triton)
    assert prebuild._triton_cache_dir() == os.path.join(str(tmp_path), ".triton", "cache")


_SCRIPT = textwrap.dedent(
    r"""
    import os, sys, json
    sys.path.insert(0, os.environ["BACKEND"])
    import torch
    from diffusers import AutoencoderKL
    from core.inference import diffusion_vae_fused, diffusion_vae_prebuild as prebuild

    cfg = dict(block_out_channels = [32, 64], down_block_types = ["DownEncoderBlock2D"] * 2,
               up_block_types = ["UpDecoderBlock2D"] * 2, latent_channels = 4, norm_num_groups = 32,
               layers_per_block = 1)
    vae = AutoencoderKL.from_config(cfg).cuda().to(torch.bfloat16).eval()
    if not diffusion_vae_fused.install(vae, None):
        print("RESULT", json.dumps({"skip": "fused VAE does not install here"}))
        raise SystemExit
    cache = os.environ["TRITON_CACHE_DIR"]
    count = lambda: sum(len(f) for _, _, f in os.walk(cache))
    mode = sys.argv[1]
    if mode == "child":
        prebuild._child_entry(prebuild.plan(type("P", (), {"vae": vae})()))
        print("RESULT", json.dumps({"files": count()}))
    else:
        before = count()
        with torch.inference_mode():
            vae.decode(torch.zeros(1, 4, 128, 128, device = "cuda", dtype = torch.bfloat16))
        torch.cuda.synchronize()
        print("RESULT", json.dumps({"before": before, "after": count()}))
    """
)


def test_the_child_builds_its_vae_on_the_card_and_not_in_ram():
    """LTX-2.5's VAE in float32 took 2.5 GB of RAM while the first prompt was read."""
    diffusers = pytest.importorskip("diffusers")
    from torch.utils._python_dispatch import TorchDispatchMode

    made = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                made.append((out.device.type, out.dtype, out.numel()))
            return out

    config = {
        "block_out_channels": [32, 32],
        "down_block_types": ["DownEncoderBlock2D"] * 2,
        "up_block_types": ["UpDecoderBlock2D"] * 2,
        "latent_channels": 4,
    }
    default = torch.get_default_dtype()
    with Watch():
        vae = prebuild._untrained(diffusers.AutoencoderKL, config, "meta", torch.bfloat16)
    assert torch.get_default_dtype() == default
    assert {(p.device.type, p.dtype) for p in vae.parameters()} == {("meta", torch.bfloat16)}
    assert [m for m in made if m[2] > 64 and m[:2] != ("meta", torch.bfloat16)] == []


def _run(tmp_path: Path, mode: str) -> dict:
    import json

    env = dict(
        os.environ,
        BACKEND = str(BACKEND),
        TRITON_CACHE_DIR = str(tmp_path / "triton"),
        PYTHONPATH = str(BACKEND),
    )
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT, mode],
        cwd = str(BACKEND),
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(line[-1][len("RESULT ") :])


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason = "the child JIT-compiles real Triton kernels, which needs a CUDA GPU",
)
def test_child_fills_the_triton_cache_the_full_size_decode_then_reads(tmp_path):
    child = _run(tmp_path, "child")
    if "skip" in child:
        pytest.skip(child["skip"])
    assert child["files"] > 0
    parent = _run(tmp_path, "parent")
    assert parent["after"] == parent["before"], parent


def test_video_kick_runs_under_the_teardown_lock_after_the_token_check():
    """An unload between the load's lock release and the kick would run cancel_all() before the child exists."""
    import ast

    src = (Path(__file__).resolve().parents[1] / "core" / "inference" / "video.py").read_text(
        encoding = "utf-8"
    )
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        ctx = [ast.unparse(item.context_expr) for item in node.items]
        if ctx != ["self._lock"]:
            continue
        body = ast.unparse(node)
        if "maybe_kick_video" in body:
            hits.append(body)
    assert len(hits) == 1, "maybe_kick_video must be called inside one `with self._lock:` block"
    body = hits[0]
    assert body.index("_load_token != self._load_token") < body.index("maybe_kick_video")
    assert src.count("maybe_kick_video(") == 1


@pytest.mark.parametrize(
    "module, cls, owner, before",
    [
        ("diffusion.py", "DiffusionBackend", "image", "resolve_batch_jobs"),
        ("video.py", "VideoBackend", "video", "_state_device_target"),
    ],
)
def test_a_render_yields_to_its_own_prebuild_child_before_it_allocates(module, cls, owner, before):
    import ast

    src = (BACKEND / "core" / "inference" / module).read_text(encoding = "utf-8")
    klass = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == cls)
    generate = next(
        n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "generate"
    )
    calls = [
        (getattr(n.func, "attr", None) or getattr(n.func, "id", None), n.lineno, n.args)
        for n in ast.walk(generate)
        if isinstance(n, ast.Call)
    ]
    yields = [
        ln
        for name, ln, args in calls
        if name == "yield_to_render"
        and args
        and isinstance(args[0], ast.Constant)
        and args[0].value == owner
    ]
    assert len(yields) == 1, f"{cls}.generate never calls yield_to_render({owner!r})"
    firsts = [ln for name, ln, _ in calls if name == before]
    assert firsts and yields[0] < min(firsts), (yields, firsts)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "PR_SET_PDEATHSIG is Linux-only")
def test_child_outlives_the_load_thread_that_started_it(tmp_path):
    # The load thread returns right after kicking the prebuild; the child must keep building after it exits.
    (tmp_path / "pb_target.py").write_text(
        textwrap.dedent(
            """
            import pathlib, time
            def run(job):
                time.sleep(3)
                pathlib.Path(job["mark"]).write_text("built")
            """
        )
    )
    script = textwrap.dedent(
        f"""
        import sys, threading, time
        sys.path[:0] = [{str(BACKEND)!r}, {str(tmp_path)!r}]
        from core.inference import diffusion_vae_prebuild as vp

        def main():
            codes = []
            job = {{"name": "probe", "owner": "image", "device": 0, "mark": {str(tmp_path / "mark")!r}}}
            def load():
                assert vp._spawn(job, None, target = ("pb_target", "run"), timeout = 60, on_exit = codes.append)
            t = threading.Thread(target = load)
            t.start()
            t.join()
            deadline = time.time() + 60
            while not codes and time.time() < deadline:
                time.sleep(0.2)
            print("EXIT", codes)

        if __name__ == "__main__":
            main()
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, timeout = 120, cwd = tmp_path
    )
    assert "EXIT [0]" in out.stdout, out.stdout + out.stderr
    assert (tmp_path / "mark").read_text() == "built"
