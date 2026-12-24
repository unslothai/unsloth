# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""POST /images/download-plan runs before /images/load unloads the chat or video model, so it has to count the RAM
they are about to give back. Without it the plan declines INT8 and orders the full-size files the load never opens."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import gpu_arbiter as arb  # noqa: E402
from core.inference import gpu_residency as residency  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402

GIB = 1024
REPO = "Tongyi-MAI/Z-Image-Turbo"
INT8 = "Z-Image-Turbo-INT8-ConvRot.safetensors"
SHARDS = {f"transformer/diffusion_pytorch_model-0000{i}-of-00002.safetensors" for i in (1, 2)}
BASE_FILES = {
    "model_index.json": 512,
    "tokenizer/tokenizer.json": 2048,
    "vae/config.json": 512,
    "vae/diffusion_pytorch_model.safetensors": 168_000_000,
    "text_encoder/config.json": 512,
    "text_encoder/model.safetensors": 8_000_000_000,
    "transformer/config.json": 512,
    **dict.fromkeys(SHARDS, 6_150_000_000),
}
INT8_FILES = {
    INT8: 6_200_000_000,
    "Z-Image-Turbo-text_encoder-INT8-ConvRot.safetensors": 4_100_000_000,
}


class _Hub:
    def __init__(self, *_args, **_kwargs):
        pass

    def model_info(self, repo, **_kwargs):
        files = INT8_FILES if "fp8" in repo.lower() else BASE_FILES
        siblings = [types.SimpleNamespace(rfilename = f, size = n) for f, n in files.items()]
        return types.SimpleNamespace(
            id = repo, sha = "a" * 40, gated = False, private = False, siblings = siblings
        )


@pytest.fixture
def pc(monkeypatch):
    """A 12 GB card in a PC with 32 GB of RAM, 8 GB of it free: streaming INT8 (5.9 GiB, pinned) wants 11.5 free.
    ROCm on Linux, where every streamed INT8 weight has to be pinned."""
    from core.inference import hub_replay
    from routes import inference as routes

    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
        ordinal = 0,
    )
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 11 * GIB, 12 * GIB)
    host = types.SimpleNamespace(free = 8 * GIB, mode = "off", chat = None, video = None)
    patch = monkeypatch.setattr
    patch(D, "resolve_diffusion_device_target", lambda **_k: target)
    patch(D.DiffusionBackend, "_target_for_ordinal", lambda *_a, **_k: target)
    for module in (D, dm):
        patch(module, "snapshot_device_memory", lambda _t: memory)
    for name in ("_capability", "_target_capability"):
        patch(tq, name, lambda *_a, **_k: (8, 9))
    patch(tq, "_scheme_supported", lambda scheme, *_a, **_k: scheme in ("int8", "fp8"))
    for module in (tq, D):
        patch(module, "dense_transformer_supported", lambda _t: True)
    patch(D, "compile_eligible", lambda *_a, **_k: True)
    patch(D, "start_probe_table_prewarm", lambda *_a, **_k: None)
    patch(D, "join_probe_table_prewarm", lambda *_a, **_k: None)
    prequant = "core.inference.diffusion_prequant."
    patch(prequant + "restricted_prequant_load_supported", lambda *_a, **_k: True)
    patch(prequant + "hosted_prequant_refusal", lambda *_a, **_k: None)
    patch(dm, "_installed_torchao_version", lambda: (0, 18))
    patch(dm, "_installed_diffusers_version", lambda: (0, 42))
    patch(dm, "is_rocm_torch", lambda _t: True)
    patch(dm, "_partial_denoiser_pin_supported", lambda *_a: False)
    patch(dm, "_pinned_memory_capped", lambda: False)
    patch(dm, "_is_wsl2", lambda: False)
    patch(dm, "_host_ram_capacity_mib", lambda: 32 * GIB)
    patch(dm, "_available_system_memory_mib", lambda: host.free)
    patch(dm, "_windows_commit_headroom_mib", lambda: host.free)
    patch(dm, "_cgroup_memory_limit_mib", lambda: None)
    patch(dm, "_idle_pinned_pool_mib", lambda: 0)
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)

    patch("huggingface_hub.HfApi", _Hub)
    patch(D, "_assert_base_repo_accessible", lambda *_a, **_k: None)
    parts = frozenset(("scheduler", "text_encoder", "tokenizer", "transformer", "vae"))
    patch(D, "_pipeline_components_from_index", lambda *_a, **_k: (parts, frozenset()))
    patch("core.inference.diffusion_hub_evidence.prefetch_for_pick", lambda *_a, **_k: None)
    patch(D.DiffusionBackend, "_hub_file_is_cached", staticmethod(lambda *_a, **_k: False))
    patch(D.DiffusionBackend, "assert_precision_available", lambda *_a, **_k: None)
    patch(D, "get_diffusion_backend", lambda backend = D.DiffusionBackend(): backend)

    async def as_is(request, *_a, **_k):
        return request, None

    async def first_card(*_a, **_k):
        return 0

    patch(hub_replay, "enabled", lambda: False)
    patch(routes, "_route_nvfp4_request", as_is)
    patch(routes, "_selected_gpu_ordinal", first_card)
    patch(routes, "_training_is_active", lambda: False)
    patch(
        "core.inference.diffusion_engine_router.predict_engine",
        lambda *_a, **_k: "diffusers",
    )

    def video_engine():
        return types.SimpleNamespace(_state = host.video and types.SimpleNamespace(pipe = host.video))

    patch("utils.multi_model_settings.get_multi_model_mode", lambda: host.mode)
    patch(residency, "_media_engine", lambda owner: video_engine() if owner == arb.VIDEO else None)
    patch(routes, "get_llama_cpp_backend", lambda: types.SimpleNamespace(_process = host.chat))
    patch(routes, "_peek_inference_backend", lambda: None)
    patch(
        arb,
        "residents",
        lambda: {
            **({arb.VIDEO: None} if host.video else {}),
            **({arb.CHAT: None} if host.chat else {}),
        },
    )
    return host


def _video(gib):
    """A loaded video pipeline with ``gib`` offloaded to RAM (address space only: nothing is written)."""
    module = torch.nn.Module()
    weight = torch.empty(int(gib * 2**30), dtype = torch.uint8)
    module.weight = torch.nn.Parameter(weight, requires_grad = False)
    return types.SimpleNamespace(components = {"transformer": module})


def _planned():
    """The files POST /images/download-plan orders for Z-Image-Turbo with every setting on auto."""
    from models.inference import DiffusionLoadRequest
    from routes import inference as routes

    request = DiffusionLoadRequest(model_path = REPO, model_kind = "pipeline")
    plan = asyncio.run(routes.diffusion_download_plan(request = request, current_subject = "u"))
    return {f for entry in plan.entries for f in entry.files}


def test_a_loaded_video_model_does_not_turn_int8_into_the_full_size_files(pc):
    assert SHARDS <= _planned()  # nothing to give back: 8 GB free really is too little
    pc.video = _video(8)
    files = _planned()
    assert INT8 in files and not SHARDS & files
    # The load asks again after the unload: the RAM is in the free reading then, and counted once.
    pc.video, pc.free = None, 16 * GIB
    assert residency.outgoing_host_mib() == 0
    assert INT8 in _planned()


def test_the_plan_agrees_with_the_load_when_free_ram_is_under_the_reserve(pc):
    # 2 GB free and 8 back make 10: less than the 11.5 INT8 wants, so the load reads the full-size files.
    pc.video, pc.free = _video(8), 2 * GIB
    before = _planned()
    pc.video, pc.free = None, 10 * GIB
    assert before == _planned() and SHARDS <= before


@pytest.mark.parametrize("wsl2, windows", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("pageable", [False, True])
@pytest.mark.parametrize("free", [1, 40])
def test_the_pin_budget_before_an_unload_is_the_one_after_it(
    pc, monkeypatch, wsl2, windows, pageable, free
):
    back = 8 * GIB
    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: wsl2)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 64 * GIB)
    if windows:
        monkeypatch.setattr(dm, "sys", types.SimpleNamespace(platform = "win32", modules = sys.modules))
    pc.free = free * GIB
    monkeypatch.setattr(dm, "_locked_host_mib", lambda: back)
    planned = dm._pin_budget_after_unload_mib(back, pageable = pageable)
    pc.free += back
    monkeypatch.setattr(dm, "_locked_host_mib", lambda: 0)
    assert planned == dm._pin_budget_mib(pageable = pageable)


def test_the_staging_pool_both_engines_share_is_counted_once(pc, monkeypatch):
    # Both loaded: "Keep multiple models loaded" was turned off with two in memory.
    monkeypatch.setattr(dm, "_idle_pinned_pool_mib", lambda: 3 * GIB)
    pc.video = _video(8)
    backend = D.DiffusionBackend()
    assert backend._outgoing_host_mib() == 11 * GIB
    monkeypatch.setattr(backend, "_state", types.SimpleNamespace(pipe = _video(2)))
    assert backend._outgoing_host_mib() == 13 * GIB


def test_a_loaded_chat_model_counts_with_the_ram_only_it_holds(pc, monkeypatch):
    pc.chat = types.SimpleNamespace(pid = 4242)
    private = {4242: 2 * GIB}
    monkeypatch.setattr(
        residency,
        "_private_host_mib",
        lambda server: private.get(getattr(getattr(server, "_process", None), "pid", None), 0),
    )
    assert SHARDS <= _planned()
    private[4242] = 8 * GIB
    files = _planned()
    assert INT8 in files and not SHARDS & files


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_models_that_may_stay_loaded_are_not_counted(pc, mode):
    pc.video, pc.mode = _video(8), mode
    assert SHARDS <= _planned()


def test_the_encoder_pick_of_a_card_without_bf16_counts_it_too(pc, monkeypatch):
    from core.inference import diffusion_te_prequant as te

    seen = []
    monkeypatch.setattr(te, "_base_components", lambda *_a: ({"text_encoder": 1}, "test"))
    monkeypatch.setattr(
        "core.inference.diffusion_small_host.dense_load_fits",
        lambda *_a, **kw: (seen.append(kw), (True, 1))[1],
    )
    fam = types.SimpleNamespace(name = "z-image")
    te.dense_fp16_encoder_fits_host(fam)
    pc.video = _video(8)
    te.dense_fp16_encoder_fits_host(fam)
    assert [kw["host_available_mib"] for kw in seen] == [8 * GIB, 16 * GIB]


@pytest.mark.skipif(sys.platform == "darwin", reason = "no discrete GPU")
@pytest.mark.parametrize("own", ["bytearray(b'\\1') * (64 << 20)", "mmap.mmap(-1, 64 << 20)"])
def test_a_child_process_counts_its_own_memory_not_the_file_it_maps(tmp_path, monkeypatch, own):
    """Shared anonymous pages (the second kind) are where Linux counts page-locked memory."""
    if "mmap" in own and not sys.platform.startswith("linux"):
        pytest.skip(reason = "RssShmem is a counter only Linux has")
    big = tmp_path / "weights"
    big.write_bytes(b"\1" * (96 << 20))
    code = (
        "import mmap, sys\n"
        f"own = {own}\nfor i in range(0, len(own), 4096): own[i] = 1\n"
        "f = open(sys.argv[1], 'rb'); m = mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ)\n"
        "sum(m[i] for i in range(0, len(m), 4096)); print('ready', flush = True); sys.stdin.read()\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(big)], stdin = subprocess.PIPE, stdout = subprocess.PIPE
    )
    try:
        assert child.stdout.readline().strip() == b"ready"
        for server in ({"_process": child}, {"_proc": child}):
            assert 64 <= residency._private_host_mib(types.SimpleNamespace(**server)) < 120
        if "mmap" in own:
            # A file on a RAM disk is in the same counter and stays there: rather too little than too much.
            small_host = "core.inference.diffusion_small_host._fs_type"
            monkeypatch.setattr(small_host, lambda path: "tmpfs" if path == str(big) else "ext4")
            assert residency._private_host_mib(types.SimpleNamespace(_process = child)) < 32

            def unreadable(_pid):
                raise PermissionError

            monkeypatch.setattr(residency, "_ram_disk_kib", unreadable)
            anon = residency._private_host_mib(types.SimpleNamespace(_process = child))
            assert 0 < anon < 32
    finally:
        child.communicate(timeout = 20)
    assert residency._private_host_mib(types.SimpleNamespace(_process = child)) == 0
    assert residency._private_host_mib(None) == 0


def test_asking_imports_no_engine():
    code = (
        "import sys; from core.inference import gpu_residency as g; before = set(sys.modules)\n"
        "assert g.outgoing_host_mib() == 0\n"
        "new = set(sys.modules) - before; heavy = ('torch', 'diffusers', 'core.inference.diffusion', 'core.inference.video', 'routes')\n"
        "assert not [m for m in new if m.startswith(heavy)], new\n"
    )
    backend = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], cwd = backend, check = True, timeout = 120)
