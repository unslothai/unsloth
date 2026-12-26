# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import copy
import io
import shutil
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import huggingface_hub
import pytest
from core.inference import (
    diffusion as dmod,
    diffusion_download_pool,
    diffusion_families as df,
    diffusion_minimax_h3_image as h3i,
    diffusion_precision as dprec,
    diffusion_prequant as dpreq,
    video_minimax_h3_te as h3te,
)
from core.inference.diffusion import DiffusionBackend, _LoadingState
from core.inference.diffusion_device import DiffusionDeviceTarget
from utils import hf_xet_fallback

BASE = "MiniMaxAI/MiniMax-H3-Image"
HOSTED = "unsloth/MiniMax-H3-Image-FP8"
HOSTED_INT8 = "MiniMax-H3-Image-INT8-ConvRot.safetensors"
TE_UPSTREAM = "MiniMaxAI/MiniMax-H3"
TE_MIRROR = "unsloth/MiniMax-H3"
TE_INT8_REPO = "unsloth/MiniMax-H3-FP8"
TE_INT8_FILE = "text_encoders/official/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE_WEIGHTS = "vae/diffusion_pytorch_model.safetensors"
H3_OVERLAP_ENV = "UNSLOTH_H3_IMAGE_FETCH_OVERLAP"
H3_PRELOCK_ENV = "UNSLOTH_H3_IMAGE_PRELOCK_STAGE"
DIFFUSION_OVERLAP_ENV = "UNSLOTH_DIFFUSION_HOSTED_FETCH_OVERLAP"
MEET_S = 1.2
START_S = 2.0
FIRST_START_S = 30.0
REAL_DOWNLOAD_WORKERS = diffusion_download_pool.download_workers


@pytest.fixture(scope = "module")
def tiny_assets(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import _minimax_h3_image_tiny as tiny

    src = tmp_path_factory.mktemp("h3_tiny_hub")
    release_dir = src / "release"
    ref = tiny.make_tiny_release(release_dir, seed = 0)
    te = tiny.make_text_encoder(ref["tokenizer"], seed = 3)
    te_dir = src / "te_mirror" / "text_encoder"
    te_dir.mkdir(parents = True, exist_ok = True)
    te.config.to_json_file(str(te_dir / "config.json"))
    hosted_dir = src / "hosted"
    hosted_dir.mkdir(parents = True, exist_ok = True)
    (hosted_dir / HOSTED_INT8).write_bytes(b"tiny-int8-dit")
    te_int8_path = src / "te_int8" / TE_INT8_FILE
    te_int8_path.parent.mkdir(parents = True, exist_ok = True)
    te_int8_path.write_bytes(b"tiny-int8-te")
    return SimpleNamespace(
        release_dir = release_dir,
        te_mirror_dir = src / "te_mirror",
        hosted_dir = hosted_dir,
        te_int8_dir = src / "te_int8",
        dense_transformer = ref["transformer"],
        text_encoder = te,
    )


def _sib(name: str, size: int) -> SimpleNamespace:
    return SimpleNamespace(
        rfilename = name,
        size = max(1, int(size)),
        lfs = {"sha256": f"sha_{abs(hash(name))}"},
        blob_id = None,
    )


def _install_fake_hub(
    monkeypatch,
    tiny_assets,
    cache_root: Path,
    *,
    on_download = None,
):
    repo_sources = {
        BASE: tiny_assets.release_dir,
        HOSTED: tiny_assets.hosted_dir,
        TE_MIRROR: tiny_assets.te_mirror_dir,
        TE_UPSTREAM: tiny_assets.te_mirror_dir,
        TE_INT8_REPO: tiny_assets.te_int8_dir,
    }
    listings: dict[str, list[SimpleNamespace]] = {}
    for repo, folder in repo_sources.items():
        rows = []
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                rel = path.relative_to(folder).as_posix()
                rows.append(_sib(rel, path.stat().st_size))
        listings[repo] = rows

    rev = "c" * 40

    def _stage_into_cache(repo_id: str, filename: str) -> str:
        src_folder = repo_sources.get(repo_id)
        if src_folder is None or not (src_folder / filename).is_file():
            raise FileNotFoundError(f"{repo_id}/{filename}")
        snap = cache_root / ("models--" + repo_id.replace("/", "--")) / "snapshots" / rev
        refs = snap.parent.parent / "refs"
        refs.mkdir(parents = True, exist_ok = True)
        (refs / "main").write_text(rev, encoding = "utf-8")
        dst = snap / filename
        dst.parent.mkdir(parents = True, exist_ok = True)
        if not dst.is_file():
            shutil.copy2(src_folder / filename, dst)
        return str(dst)

    def model_info(_api, repo, **_kw):
        if repo not in listings:
            raise FileNotFoundError(repo)
        return SimpleNamespace(siblings = list(listings[repo]))

    def _is_cached(repo_id: str, filename: str) -> bool:
        snap = cache_root / ("models--" + repo_id.replace("/", "--")) / "snapshots" / rev
        return (snap / filename).is_file()

    def fake_xet_download(
        repo_id,
        filename,
        _token = None,
        *,
        cancel_event = None,
        **_kw,
    ):
        if not _is_cached(repo_id, filename) and on_download is not None:
            on_download(repo_id, filename, cancel_event, "xet")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled")
        return _stage_into_cache(repo_id, filename)

    def fake_hf_download(repo_id, filename, **kw):
        if not _is_cached(repo_id, filename) and on_download is not None:
            on_download(repo_id, filename, None, "hf_hub_download")
        return _stage_into_cache(repo_id, filename)

    def fake_snapshot_download(
        repo_id,
        allow_patterns = None,
        **_kw,
    ):
        from fnmatch import fnmatch

        patterns = list(allow_patterns or ["*"])
        snap = cache_root / ("models--" + repo_id.replace("/", "--")) / "snapshots" / rev
        for sib in listings.get(repo_id, ()):
            if any(fnmatch(sib.rfilename, pat) for pat in patterns):
                if not (snap / sib.rfilename).is_file() and on_download is not None:
                    on_download(repo_id, sib.rfilename, None, "snapshot_download")
                _stage_into_cache(repo_id, sib.rfilename)
        return str(snap)

    def fake_load_prequant_transformer(_cls, base, source, **kw):
        cancel_ev = kw.get("cancel_event")
        path = dpreq._resolve_checkpoint_path(
            source,
            kw.get("hf_token"),
            kw.get("cache_dir"),
            local_files_only = bool(kw.get("local_files_only")),
            scheme = kw.get("scheme"),
            logger = kw.get("logger"),
            **(
                {"cancel_event": cancel_ev}
                if "cancel_event" in dpreq._resolve_checkpoint_path.__code__.co_varnames
                else {}
            ),
        )
        assert path and Path(path).is_file()
        return copy.deepcopy(tiny_assets.dense_transformer)

    def fake_load_quantized_te(base, scheme, **kw):
        cancel_ev = kw.get("cancel_event")
        path = hf_xet_fallback.hf_hub_download_with_xet_fallback(
            TE_INT8_REPO,
            TE_INT8_FILE,
            kw.get("hf_token"),
            cache_dir = kw.get("cache_dir"),
            cancel_event = cancel_ev,
            reuse_other_cache_root = True,
            local_files_only = bool(kw.get("local_files_only")),
        )
        cfg_path = hf_xet_fallback.hf_hub_download_with_xet_fallback(
            base,
            h3i.H3_IMAGE_TE_CONFIG_FILE,
            kw.get("hf_token"),
            cache_dir = kw.get("cache_dir"),
            cancel_event = cancel_ev,
            reuse_other_cache_root = True,
            local_files_only = bool(kw.get("local_files_only")),
        )
        assert Path(path).is_file() and Path(cfg_path).is_file()
        return copy.deepcopy(tiny_assets.text_encoder)

    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: str(cache_root))
    monkeypatch.setattr(dmod.hub_reachability, "model_info", model_info)
    monkeypatch.setattr(df, "_upstream_is_cached", lambda *a, **k: False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.setattr(h3te, "h3_te_quant_source", lambda _scheme: TE_INT8_REPO)
    monkeypatch.setattr(h3te, "load_h3_quantized_text_encoder", fake_load_quantized_te)
    monkeypatch.setattr(dpreq, "load_prequantized_transformer", fake_load_prequant_transformer)
    monkeypatch.setattr(dprec, "torchao_quantize_importable", lambda: True)
    monkeypatch.setattr(
        h3i,
        "hosted_prequant_available",
        lambda repo, filename, **_kw: bool(
            repo in listings and any(s.rfilename == filename for s in listings[repo])
        ),
    )
    monkeypatch.setattr(
        h3i,
        "resolve_dit_scheme",
        lambda *a, **k: ("int8", "auto: int8 ConvRot (auto order int8, fp8, bf16)"),
    )
    monkeypatch.setattr(h3i, "h3_image_device_refusal", lambda _dev: None)
    monkeypatch.setattr(h3i, "te_mapped_for", lambda scheme, **_kw: scheme == "int8")
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_xet_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        DiffusionBackend,
        "_target_for_ordinal",
        lambda self, _fam, _ord = None: DiffusionDeviceTarget(
            device = "cpu",
            dtype = __import__("torch").float32,
            backend = "cpu",
            vendor = None,
            supports_model_cpu_offload = False,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
            ordinal = None,
        ),
    )
    monkeypatch.setattr(dmod, "apply_diffusion_device_ordinal", lambda _target: None)


def _noise_png(size: int) -> str:
    import numpy as np
    from PIL import Image

    pixels = np.random.RandomState(7).randint(0, 256, (size, size, 3), dtype = np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format = "PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _render_pixels(pipe):
    import torch
    out = pipe(
        prompt = "a red cube",
        height = 64,
        width = 64,
        generator = torch.Generator().manual_seed(11),
    )
    return torch.tensor(list(out.images[0].getdata()))


def test_h3_image_cold_load_stages_dit_conditioner_and_base_side_by_side_outside_lock(
    monkeypatch, tmp_path, tiny_assets
):
    import torch

    for env in (
        H3_OVERLAP_ENV,
        H3_PRELOCK_ENV,
        DIFFUSION_OVERLAP_ENV,
        diffusion_download_pool.WORKERS_ENV,
        h3i.VRAM_BUDGET_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))

    barrier = threading.Barrier(3)
    rec_lock = threading.Lock()
    met: dict[str, bool] = {}
    lock_during: dict[str, bool] = {}
    resident_during: dict[str, bool] = {}
    cancel_events: dict[str, object] = {}

    backend = DiffusionBackend()
    resident_state = dmod._LoadState(
        pipe = SimpleNamespace(),
        family = SimpleNamespace(name = "z-image"),
        repo_id = "Tongyi-MAI/Z-Image-Turbo",
        base_repo = "Tongyi-MAI/Z-Image-Turbo",
        device = "cpu",
        dtype = "float32",
        cpu_offload = False,
    )
    backend._state = resident_state

    def on_download(_repo, filename, cancel_ev, _via):
        if filename in (HOSTED_INT8, TE_INT8_FILE, VAE_WEIGHTS):
            try:
                barrier.wait(timeout = MEET_S)
                ok = True
            except threading.BrokenBarrierError:
                ok = False
            with rec_lock:
                met[filename] = ok
                lock_during[filename] = backend._lock.locked()
                resident_during[filename] = backend._state is resident_state
                cancel_events[filename] = cancel_ev

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_overlap", on_download = on_download)
    token = 11
    load_cancel = threading.Event()
    backend._load_token = token
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = token,
        _cancel_event = load_cancel,
    )

    assert met == {HOSTED_INT8: True, TE_INT8_FILE: True, VAE_WEIGHTS: True}
    assert lock_during == {HOSTED_INT8: False, TE_INT8_FILE: False, VAE_WEIGHTS: False}
    assert resident_during == {HOSTED_INT8: True, TE_INT8_FILE: True, VAE_WEIGHTS: True}
    for name in (HOSTED_INT8, TE_INT8_FILE, VAE_WEIGHTS):
        assert cancel_events[name] is not None
    assert backend._state is not None and backend._state is not resident_state
    overlap_pixels = _render_pixels(backend._state.pipe)
    backend.unload()

    monkeypatch.setenv(H3_PRELOCK_ENV, "0")
    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_legacy")
    backend._load_token = 12
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 12,
        _cancel_event = threading.Event(),
    )
    try:
        legacy_pixels = _render_pixels(backend._state.pipe)
    finally:
        backend.unload()
    assert torch.equal(overlap_pixels, legacy_pixels)


def test_h3_image_unload_cancels_inflight_downloads_at_once_without_dense_fallback(
    monkeypatch, tmp_path, tiny_assets
):
    for env in (
        H3_OVERLAP_ENV,
        H3_PRELOCK_ENV,
        DIFFUSION_OVERLAP_ENV,
        diffusion_download_pool.WORKERS_ENV,
        h3i.VRAM_BUDGET_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))

    started = threading.Event()
    requested: list[str] = []
    seen_cancels: dict[str, object] = {}
    rec_lock = threading.Lock()

    def on_download(_repo, filename, cancel_ev, _via):
        with rec_lock:
            requested.append(filename)
        if filename in (HOSTED_INT8, TE_INT8_FILE):
            with rec_lock:
                seen_cancels[filename] = cancel_ev
            started.set()
            if cancel_ev is None:
                time.sleep(2.2)
                return
            assert cancel_ev.wait(timeout = 5.0)
            raise RuntimeError("Cancelled")

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_unload", on_download = on_download)
    backend = DiffusionBackend()
    load_cancel = backend._cancel_event
    backend._load_token = 21
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)

    worker = threading.Thread(
        target = lambda: backend._run_load(
            repo_id = BASE,
            model_kind = "pipeline",
            _load_token = 21,
            _cancel_event = load_cancel,
        ),
        daemon = True,
    )
    worker.start()
    assert started.wait(timeout = FIRST_START_S)
    t0 = time.perf_counter()
    backend.unload()
    unload_elapsed = time.perf_counter() - t0
    worker.join(timeout = 5.0)

    assert unload_elapsed < 0.8, f"unload() blocked for {unload_elapsed:.2f}s waiting on download"
    assert not worker.is_alive()
    assert seen_cancels and all(ev is not None for ev in seen_cancels.values())
    assert not any(name.startswith("transformer/model-") for name in requested)
    assert not any(name.startswith("text_encoder/model-") for name in requested)


def test_h3_image_cancelled_load_before_lock_preserves_resident_model(
    monkeypatch, tmp_path, tiny_assets
):
    for env in (
        H3_OVERLAP_ENV,
        H3_PRELOCK_ENV,
        DIFFUSION_OVERLAP_ENV,
        diffusion_download_pool.WORKERS_ENV,
        h3i.VRAM_BUDGET_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))

    both_started = threading.Barrier(2)
    first_started = threading.Event()

    def on_download(_repo, filename, cancel_ev, _via):
        if filename in (HOSTED_INT8, TE_INT8_FILE):
            first_started.set()
            try:
                both_started.wait(timeout = START_S)
            except threading.BrokenBarrierError:
                pass
            if cancel_ev is not None:
                assert cancel_ev.wait(timeout = 5.0)
                raise RuntimeError("Cancelled")

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_switch", on_download = on_download)
    backend = DiffusionBackend()
    resident_state = dmod._LoadState(
        pipe = SimpleNamespace(),
        family = SimpleNamespace(name = "flux.3-klein"),
        repo_id = "black-forest-labs/FLUX.3-klein-4B",
        base_repo = "black-forest-labs/FLUX.3-klein-4B",
        device = "cpu",
        dtype = "float32",
        cpu_offload = False,
    )
    backend._state = resident_state
    load_cancel = threading.Event()
    backend._load_token = 31
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)

    def cancel_once_running() -> None:
        first_started.wait(timeout = FIRST_START_S)
        try:
            both_started.wait(timeout = START_S)
        except threading.BrokenBarrierError:
            pass
        load_cancel.set()

    canceller = threading.Thread(target = cancel_once_running, daemon = True)
    canceller.start()
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 31,
        _cancel_event = load_cancel,
    )
    canceller.join(timeout = 5.0)

    assert backend._state is resident_state
    assert backend._loading is not None and backend._loading.error == "Cancelled"


@pytest.mark.parametrize("stop_enabled", [True, False])
def test_h3_image_stop_during_mapped_encoder(monkeypatch, tmp_path, tiny_assets, stop_enabled):
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "44.6")
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_TE_STOP", raising = False)
    if not stop_enabled:
        monkeypatch.setenv("UNSLOTH_H3_IMAGE_TE_STOP", "0")
    transfers = []
    _install_fake_hub(
        monkeypatch, tiny_assets, tmp_path / "hub_stop", on_download = lambda *a: transfers.append(a)
    )
    for repo in (BASE, HOSTED, TE_INT8_REPO, TE_MIRROR, TE_UPSTREAM):
        huggingface_hub.snapshot_download(repo)
    transfers.clear()
    real_plan = h3i.plan_placement

    def short_host(**kw):
        return real_plan(**{**kw, "vram_gb": 12.4})

    monkeypatch.setattr(h3i, "plan_placement", short_host)
    backend = DiffusionBackend()
    backend._load_token = 41
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        local_files_only = True,
        model_kind = "pipeline",
        _load_token = 41,
        _cancel_event = threading.Event(),
    )
    try:
        pipe = backend._state.pipe
        plan = pipe._unsloth_h3_plan
        assert plan.te_mapped and not plan.te_kept_on_host and plan.placement == h3i.PLACE_STREAM
        layers = []
        original = h3i.ModuleListStreamer._onload

        def observe(self, module, args):
            original(self, module, args)
            if self._unsloth_role == "text_encoder":
                layers.append(id(module))
                if len(layers) == 5:
                    assert backend.cancel_generate()

        monkeypatch.setattr(h3i.ModuleListStreamer, "_onload", observe)
        request = dict(prompt = "a red cube", seed = 11, width = 256, height = 256, steps = 6, guidance = 1.0)
        with pytest.raises(RuntimeError) as err:
            backend.generate(**request)
        assert str(err.value) == df.DIFFUSION_CANCELLED_MSG
        assert len(layers) == (5 if stop_enabled else 50)
        assert pipe.text_encoder is None
        assert not any(s._unsloth_role == "text_encoder" for s in pipe._unsloth_h3_streamers)
        assert not backend.cancel_generate()
        assert backend.generate(**request)["images"]
        if stop_enabled:
            assert len(layers) == 55  # retry encoded all layers, no partial prompt cached
        assert not transfers
    finally:
        backend.unload()


@pytest.mark.parametrize("stop_enabled", [True, False])
@pytest.mark.parametrize("stage", ["prompt", "vision", "reference", "last_step"])
def test_h3_image_stop_on_a_host_that_keeps_the_encoder(
    monkeypatch, tmp_path, tiny_assets, stage, stop_enabled
):
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setenv(h3i.SOURCE_RESIZE_ENV, "0")
    monkeypatch.delenv("UNSLOTH_IMAGE_STOP", raising = False)
    if not stop_enabled:
        monkeypatch.setenv("UNSLOTH_IMAGE_STOP", "0")
    monkeypatch.setattr(h3i, "H3_IMAGE_REFERENCE_SHORT_EDGE", (64, 64))
    monkeypatch.setattr(h3i, "H3_IMAGE_VISION_SHORT_EDGE", (64, 64))
    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_kept")
    for repo in (BASE, HOSTED, TE_INT8_REPO, TE_MIRROR, TE_UPSTREAM):
        huggingface_hub.snapshot_download(repo)
    real_plan = h3i.plan_placement
    monkeypatch.setattr(h3i, "plan_placement", lambda **kw: real_plan(**{**kw, "vram_gb": 12.4}))
    backend = DiffusionBackend()
    backend._load_token = 42
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        local_files_only = True,
        model_kind = "pipeline",
        _load_token = 42,
        _cancel_event = threading.Event(),
    )
    try:
        pipe = backend._state.pipe
        assert pipe._unsloth_h3_plan.te_kept_on_host and pipe._unsloth_h3_te_loader is None
        request = dict(prompt = "a red cube", seed = 11, width = 256, height = 256, steps = 6, guidance = 1.0)
        if stage in ("vision", "reference"):
            image_pad = pipe.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            pipe.__dict__["processor"] = SimpleNamespace(
                image_processor = SimpleNamespace(patch_size = 16, temporal_patch_size = 2, merge_size = 2),
                create_mm_token_type_ids = lambda rows: [
                    [int(token == image_pad) for token in row] for row in rows
                ],
            )
            request["init_image"] = _noise_png(64)
            pipe.vae.enable_tiling(32, 32, 16, 16)
        model = pipe.text_encoder.model
        calls = {"vision": 0, "prompt": 0, "reference": 0, "last_step": 0, "decode": 0}
        stop_at = {"prompt": 5, "vision": 1, "reference": 2, "last_step": 6}
        armed = []

        def count(name):
            def hook(_module, _args):
                calls[name] += 1
                if armed and name == stage and calls[name] == stop_at[name]:
                    assert backend.cancel_generate()

            return hook

        for name, modules in (
            ("vision", model.visual.blocks),
            ("prompt", model.language_model.layers),
            ("reference", [pipe.vae.encoder]),
            ("last_step", [pipe.transformer]),
            ("decode", [pipe.vae.decoder]),
        ):
            for module in modules:
                module.register_forward_pre_hook(count(name))
        hooked = (*model.visual.blocks, *model.language_model.layers, pipe.vae.encoder)
        hooks = [len(m._forward_pre_hooks) for m in hooked]

        def forget():
            calls.update(dict.fromkeys(calls, 0))
            pipe._unsloth_prompt_cache.clear()
            pipe.__dict__.get("_unsloth_h3_ref_posteriors", {}).clear()

        expected = backend.generate(**request)["images"][0].tobytes()
        full = dict(calls)
        assert full["prompt"] == 50 and full["last_step"] == 6 and full["decode"]
        forget()
        armed.append(1)
        with pytest.raises(RuntimeError) as err:
            backend.generate(**request)
        assert str(err.value) == df.DIFFUSION_CANCELLED_MSG
        if stop_enabled:
            assert calls[stage] == stop_at[stage]
            assert calls["decode"] == 0
            assert calls["last_step"] == (6 if stage == "last_step" else 0)
        else:
            assert calls[stage] == full[stage] if stage != "last_step" else calls["decode"]
            assert calls["last_step"] == (6 if stage == "last_step" else 1)
        assert [len(m._forward_pre_hooks) for m in hooked] == hooks

        armed.clear()
        if stop_enabled and stage != "last_step":
            calls.update(dict.fromkeys(calls, 0))
        else:
            forget()
        assert backend.generate(**request)["images"][0].tobytes() == expected
        if stage != "reference":
            assert calls == full
        assert calls["reference"] == full["reference"]
    finally:
        backend.unload()


@pytest.mark.parametrize("stop_enabled", [True, False])
def test_h3_image_stop_between_reference_pictures(monkeypatch, stop_enabled):
    Image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv(h3i.SOURCE_RESIZE_ENV, "0")
    monkeypatch.setenv("UNSLOTH_IMAGE_STOP", "1" if stop_enabled else "0")
    monkeypatch.setattr(h3i, "_PREPARED_PICTURES", h3i.OrderedDict())
    cancel, resized = threading.Event(), []
    real = h3i.lanczos_resize

    def resize(picture, size):
        resized.append(picture.getpixel((0, 0))[0])
        cancel.set()
        return real(picture, size)

    monkeypatch.setattr(h3i, "lanczos_resize", resize)
    pictures = [Image.new("RGB", (64, 64), (shade, 0, 0)) for shade in (10, 20, 30)]
    with h3i.deferred_te_stop_scope(cancel):
        if stop_enabled:
            with pytest.raises(RuntimeError, match = df.DIFFUSION_CANCELLED_MSG):
                h3i.MiniMaxH3ImagePipeline.prepare_references(pictures)
            assert set(resized) == {10}
        else:
            h3i.MiniMaxH3ImagePipeline.prepare_references(pictures)
            assert set(resized) == {10, 20, 30}


def test_h3_image_short_host_ram_downloads_the_conditioner_in_the_load(
    monkeypatch, tmp_path, tiny_assets
):
    for env in (
        H3_OVERLAP_ENV,
        H3_PRELOCK_ENV,
        DIFFUSION_OVERLAP_ENV,
        diffusion_download_pool.WORKERS_ENV,
        h3i.VRAM_BUDGET_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(h3i.VRAM_BUDGET_ENV, "12")
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "28")
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    real_plan = h3i.plan_placement

    def cpu_short_host_plan(**kw):
        p = real_plan(**{**kw, "vram_gb": 12.0})
        assert not p.te_kept_on_host and p.te_mapped
        p.placement = h3i.PLACE_RESIDENT
        return p

    monkeypatch.setattr(h3i, "plan_placement", cpu_short_host_plan)

    downloaded: list[tuple[str, str, bool, bool]] = []
    planned_during_dit: list[set[str]] = []
    rec_lock = threading.Lock()
    backend = DiffusionBackend()

    def on_download(repo, filename, cancel_ev, _via):
        with rec_lock:
            downloaded.append((repo, filename, backend._lock.locked(), cancel_ev is not None))
            if filename == HOSTED_INT8 and backend._loading is not None:
                planned_during_dit.append({r for r, _n, _s in backend._loading.planned_files})

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_short", on_download = on_download)
    backend._load_token = 41
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 41,
        _cancel_event = threading.Event(),
    )
    try:
        names = [name for _r, name, _locked, _has_cancel in downloaded]
        assert HOSTED_INT8 in names and VAE_WEIGHTS in names
        assert TE_INT8_FILE in names and h3i.H3_IMAGE_TE_CONFIG_FILE in names
        for _repo, name, locked, has_cancel in downloaded:
            if name in (HOSTED_INT8, VAE_WEIGHTS, TE_INT8_FILE):
                assert not locked and has_cancel
        assert planned_during_dit and TE_INT8_REPO in planned_during_dit[0]  # in the progress bar
        pipe = backend._state.pipe
        assert pipe.text_encoder is None and pipe._unsloth_h3_te_loader is not None
        downloaded.clear()
        encoder = pipe._unsloth_h3_te_loader()  # what the first image does
        assert encoder is not None and not downloaded
    finally:
        backend.unload()


def test_h3_image_short_host_ram_stop_ends_the_conditioner_download(
    monkeypatch, tmp_path, tiny_assets
):
    for env in (H3_OVERLAP_ENV, H3_PRELOCK_ENV, DIFFUSION_OVERLAP_ENV, h3i.VRAM_BUDGET_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "28")
    monkeypatch.setenv(diffusion_download_pool.WORKERS_ENV, "1")
    real_plan = h3i.plan_placement

    def short_host_plan(**kw):
        plan = real_plan(**{**kw, "vram_gb": 12.0})
        assert not plan.te_kept_on_host
        return plan

    monkeypatch.setattr(h3i, "plan_placement", short_host_plan)
    started: list[str] = []
    stop = threading.Event()

    def on_download(_repo, filename, cancel_ev, _via):
        started.append(filename)
        if filename == TE_INT8_FILE:
            stop.set()
            assert cancel_ev.wait(START_S)

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_stop", on_download = on_download)
    with pytest.raises(Exception, match = "(?i)cancel"):
        h3i.stage_minimax_h3_image_downloads(
            BASE, device = "cpu", cache_dir = str(tmp_path / "hub_stop"), cancel_event = stop
        )
    assert started[-1] == TE_INT8_FILE and VAE_WEIGHTS not in started


@pytest.mark.parametrize(
    "env",
    [
        (H3_OVERLAP_ENV, "0"),
        (DIFFUSION_OVERLAP_ENV, "0"),
        (diffusion_download_pool.WORKERS_ENV, "1"),
    ],
)
def test_h3_image_kill_switches_serialize_outside_lock_and_direct_loader_overlaps(
    monkeypatch, tmp_path, tiny_assets, env
):
    for key in (
        H3_OVERLAP_ENV,
        H3_PRELOCK_ENV,
        DIFFUSION_OVERLAP_ENV,
        diffusion_download_pool.WORKERS_ENV,
        h3i.VRAM_BUDGET_ENV,
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "64")
    monkeypatch.setenv(*env)
    if env[0] == diffusion_download_pool.WORKERS_ENV:
        monkeypatch.setattr(diffusion_download_pool, "download_workers", REAL_DOWNLOAD_WORKERS)
    else:
        monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))

    events: list[str] = []
    lock_states: list[bool] = []
    cancel_seen: list[bool] = []
    backend = DiffusionBackend()

    def on_download(_repo, filename, cancel_ev, _via):
        tag = {HOSTED_INT8: "dit", TE_INT8_FILE: "te", VAE_WEIGHTS: "vae"}.get(filename)
        if tag is not None:
            events.append(tag)
            lock_states.append(backend._lock.locked())
            cancel_seen.append(cancel_ev is not None)

    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_serial", on_download = on_download)
    backend._load_token = 51
    backend._loading = _LoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 51,
        _cancel_event = threading.Event(),
    )
    backend.unload()

    assert events == ["dit", "te", "vae"]
    assert lock_states == [False, False, False]
    assert cancel_seen == [True, True, True]

    for key in (H3_OVERLAP_ENV, DIFFUSION_OVERLAP_ENV, diffusion_download_pool.WORKERS_ENV):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    pair_barrier = threading.Barrier(2)
    pair_met: dict[str, bool] = {}
    pair_lock = threading.Lock()

    def on_direct_download(_repo, filename, _cancel_ev, _via):
        if filename in (HOSTED_INT8, TE_INT8_FILE):
            try:
                pair_barrier.wait(timeout = MEET_S)
                ok = True
            except threading.BrokenBarrierError:
                ok = False
            with pair_lock:
                pair_met[filename] = ok

    _install_fake_hub(
        monkeypatch, tiny_assets, tmp_path / "hub_direct", on_download = on_direct_download
    )
    pipe = h3i.load_minimax_h3_image_pipeline(
        BASE,
        device = "cpu",
        cache_dir = str(tmp_path / "hub_direct"),
    )
    try:
        assert pair_met == {HOSTED_INT8: True, TE_INT8_FILE: True}
    finally:
        pipe.release()


@pytest.mark.parametrize("resident_present", [True, False])
def test_h3_image_staging_plan_never_probes_the_card_beside_a_resident_model(
    monkeypatch, resident_present
):
    monkeypatch.delenv(H3_PRELOCK_ENV, raising = False)
    seen: dict = {}

    class _Stop(Exception):
        pass

    def fake_resolve(*args, **kwargs):
        seen["rdna_probe"] = kwargs.get("rdna_probe", True)
        return None, "fit"

    def fake_link(
        device,
        scheme = None,
        *,
        probe = True,
    ):
        seen["link_probe"] = probe
        raise _Stop

    monkeypatch.setattr(h3i, "resolve_dit_scheme", fake_resolve)
    monkeypatch.setattr(h3i, "link_measurements", fake_link)
    monkeypatch.setattr(h3i, "_planning_budgets", lambda *a, **k: (24.0, 64.0))
    monkeypatch.setattr(h3i, "device_budgets", lambda *a, **k: (24.0, 64.0))
    monkeypatch.setattr(h3i, "stream_inflight", lambda: 1)
    with pytest.raises(_Stop):
        h3i.stage_minimax_h3_image_downloads(
            BASE,
            device = "cuda",
            transformer_quant = "none",
            resident_present = resident_present,
            listings = {BASE: {VAE_WEIGHTS: (10, None)}},
        )
    assert seen == {"rdna_probe": False, "link_probe": not resident_present}


def test_link_measurements_without_probe_reads_only_cached_values(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_memory

    def boom(*_a, **_k):
        raise AssertionError("probed the card")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(diffusion_memory, "_offload_cost_measurements", boom)
    monkeypatch.setattr(h3i, "_int8_gemm_tops", boom)
    monkeypatch.delenv(h3i.H2D_ENV, raising = False)
    monkeypatch.setattr(diffusion_memory, "_OFFLOAD_COST_PROBES", {})
    monkeypatch.setattr(h3i, "_INT8_RATE_PROBES", {})
    assert h3i.link_measurements("cuda:0", "int8", probe = False) == (None, None)
    monkeypatch.setattr(diffusion_memory, "_OFFLOAD_COST_PROBES", {0: (20.0, 100.0)})
    monkeypatch.setattr(h3i, "_INT8_RATE_PROBES", {("cuda", 0): 400.0})
    h2d, tops = h3i.link_measurements("cuda:0", "int8", probe = False)
    assert h2d == 20.0 and tops == pytest.approx(400.0 * h3i.INT8_BLOCK_EFFICIENCY)


def test_cancellable_checkpoint_revalidation_keeps_the_other_cache_root(monkeypatch, tmp_path):
    seen: list = []

    def fake_fetch(repo, name, token, **kw):
        seen.append(kw)
        return str(tmp_path / name)

    other = tmp_path / "other" / HOSTED_INT8
    other.parent.mkdir(parents = True)
    other.write_bytes(b"x")
    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_fetch)
    monkeypatch.setattr(
        dpreq,
        "_cached_in_root",
        lambda source, root, name: None if root is not None else str(other),
    )
    source = SimpleNamespace(location = HOSTED, kind = "repo")
    dpreq._download_checkpoint_name(
        source,
        HOSTED_INT8,
        None,
        str(tmp_path / "studio_root"),
        propagate_missing = False,
        cancel_event = threading.Event(),
    )
    assert seen and seen[0]["cache_dir"] is None and seen[0]["reuse_other_cache_root"] is True


def test_direct_h3_image_load_after_unload_does_not_inherit_the_set_cancel_event(monkeypatch):
    torch = pytest.importorskip("torch")
    # load_pipeline imports diffusers before staging; the stub returns before any diffusers use, so a bare module is enough.
    monkeypatch.setitem(sys.modules, "diffusers", ModuleType("diffusers"))
    backend = DiffusionBackend()
    backend._cancel_event.set()
    assert dmod._H3_IMAGE_LOAD_CANCEL.get() is None
    captured: dict = {}

    def fake_stage(self, **kw):
        captured["cancel_event"] = kw["cancel_event"]
        raise RuntimeError("stop")

    monkeypatch.setattr(DiffusionBackend, "_stage_h3_image_outside_lock", fake_stage)
    monkeypatch.setattr(h3i, "h3_image_device_refusal", lambda _dev: None)
    monkeypatch.setattr(
        DiffusionBackend,
        "_target_for_ordinal",
        lambda self, _fam, _ord = None: DiffusionDeviceTarget(
            device = "cpu",
            dtype = torch.float32,
            backend = "cpu",
            vendor = None,
            supports_model_cpu_offload = False,
            supports_default_torch_compile = False,
            supports_pinned_transfer = False,
            ordinal = None,
        ),
    )
    monkeypatch.setattr(dmod, "apply_diffusion_device_ordinal", lambda _target: None)
    with pytest.raises(RuntimeError, match = "stop"):
        backend.load_pipeline(repo_id = BASE, local_files_only = True)
    assert "cancel_event" in captured and captured["cancel_event"] is None


def test_dense_dit_load_keeps_the_staged_companion_root(monkeypatch, tmp_path, tiny_assets):
    _install_fake_hub(monkeypatch, tiny_assets, tmp_path / "hub_dense")
    dit_only = tmp_path / "active_cache_snapshot"
    shutil.copytree(tiny_assets.release_dir / "transformer", dit_only / "transformer")
    shutil.copy2(tiny_assets.release_dir / h3i.PDD_HEADS_FILE, dit_only / h3i.PDD_HEADS_FILE)
    real_hub_files = h3i._hub_files

    def hub_files(repo_id, patterns, **kw):
        if list(patterns) == list(h3i.H3_IMAGE_DENSE_DIT_PATTERNS):
            return dit_only
        return real_hub_files(repo_id, patterns, **kw)

    vae_roots: list = []
    real_vae = h3i.load_h3_image_vae
    monkeypatch.setattr(h3i, "_hub_files", hub_files)
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *a, **k: (None, "bf16"))

    def record_vae(root, *a, **k):
        vae_roots.append(Path(root))
        return real_vae(root, *a, **k)

    monkeypatch.setattr(h3i, "load_h3_image_vae", record_vae)
    import torch

    pipe = h3i.load_minimax_h3_image_pipeline(
        BASE,
        dtype = torch.float32,
        device = "cpu",
        transformer_quant = "none",
        text_encoder = tiny_assets.text_encoder,
        _staged_base_root = tiny_assets.release_dir,
        _pre_staged = True,
    )
    assert pipe is not None and vae_roots == [Path(tiny_assets.release_dir)]
