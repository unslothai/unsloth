# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ._sparse_file import extend_sparse

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CONVERTER = (
    Path(__file__).with_name("data") / "minimax_h3_image" / "convert_minimax_h3_to_diffusers.py.txt"
)


def _stack():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    try:
        from diffusers import DiffusionPipeline  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - a broken diffusers / hub pair
        pytest.skip(f"diffusers pipelines unavailable: {exc}")
    return torch


_TEST_TIMEOUT_S = 300
pytestmark = pytest.mark.timeout(_TEST_TIMEOUT_S)


@pytest.fixture(autouse = True)
def _fail_fast_on_a_hang(request):
    if request.config.pluginmanager.hasplugin("timeout"):
        yield
        return
    import faulthandler

    try:  # pytest's real stderr dup; fd 2 is the capture file
        from _pytest.faulthandler import fault_handler_stderr_fd_key
        fd = request.config.stash[fault_handler_stderr_fd_key]
    except (ImportError, KeyError):
        fd = sys.__stderr__.fileno()
    faulthandler.dump_traceback_later(_TEST_TIMEOUT_S, exit = True, file = fd)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse = True)
def _picture_one_at_its_own_size(monkeypatch):
    """Off here, or every CPU edit would render a 4 MP reference."""
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")


@pytest.fixture(scope = "module")
def h3i():
    _stack()
    from core.inference import diffusion_minimax_h3_image
    return diffusion_minimax_h3_image


@pytest.fixture(scope = "module")
def release(h3i, tmp_path_factory):
    import _minimax_h3_image_tiny as tiny

    root = tmp_path_factory.mktemp("h3img_release")
    ref = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(ref["tokenizer"])
    return root, ref, te


@pytest.fixture(scope = "module")
def pipe(h3i, release):
    root, _ref, te = release
    return h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)


def test_a_resident_load_frees_pages_again_once_its_files_are_read(h3i, release, monkeypatch):
    import contextlib

    events = []

    def upload(
        modules,
        device,
        logger = None,
        shared_radeon = False,
    ):
        events.append((type(modules[0]).__name__, shared_radeon))
        return contextlib.nullcontext(0)

    monkeypatch.setattr(h3i, "mapped_upload", upload)
    monkeypatch.setattr(
        h3i, "make_room_for_load", lambda mib, *_a, check, **_k: events.append(round(mib))
    )
    root, _ref, te = release
    pipe = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    plan = pipe._unsloth_h3_plan
    mib = lambda gb: round(gb * 1e9 / 2**20)  # noqa: E731
    assert plan.placement == h3i.PLACE_RESIDENT
    dit = {
        (type(m).__name__, False)
        for m in (pipe.transformer, pipe.transformer.transformer_blocks[0])
    }
    assert dit & set(events)
    events[:] = [event for event in events if event not in dit]
    assert events[1:] == [
        (type(te).__name__, True),
        mib(plan.vae_gb + h3i.activation_gb(2048, 2048)),
        (type(pipe.vae).__name__, True),
    ]
    assert events[0] > events[2]  # all weights first
    # an encoder that is read again for each prompt keeps the copy it had
    events.clear()
    h3i._place_text_encoder(pipe, te, plan, "cpu", per_prompt = True)
    assert events == [(type(te).__name__, False)]


def test_a_stop_while_pages_are_freed_again_lets_go_of_the_model(h3i, release, monkeypatch):
    import gc
    import weakref

    from core.inference.diffusion_failed_load_cleanup import clear_exception_frames

    calls, built = [], []
    vae_of = h3i.load_h3_image_vae

    def vae(*args, **kwargs):
        module = vae_of(*args, **kwargs)
        built.append(weakref.ref(module))
        return module

    def room(*_args, check, **_kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("Diffusion load was cancelled.")

    monkeypatch.setattr(h3i, "load_h3_image_vae", vae)
    monkeypatch.setattr(h3i, "make_room_for_load", room)
    root, _ref, te = release
    with pytest.raises(RuntimeError, match = "cancelled") as stopped:
        h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    assert len(calls) == 2
    clear_exception_frames(stopped.value)
    del stopped
    gc.collect()
    assert [ref() for ref in built] == [None]


def test_vendored_files_match_the_manifest():
    manifest = json.loads(
        (_BACKEND / "vendor" / "diffusers_minimax_h3_image_manifest.json").read_text(
            encoding = "utf-8"
        )
    )
    assert manifest["license"] == "Apache-2.0"
    assert len(manifest["upstream_commit"]) == 40
    for rel, digest in manifest["files"].items():
        data = (_BACKEND / "vendor" / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, rel
    for rel in manifest["files"]:
        if rel.endswith(".py") and rel not in manifest["guard_files"]:
            text = (_BACKEND / "vendor" / rel).read_text(encoding = "utf-8")
            assert "Licensed under the Apache License, Version 2.0" in text
            assert "\nfrom ." not in text


def test_vendored_directory_is_not_importable_as_a_package(h3i, monkeypatch):
    # native_tls appends vendor/ to sys.path; the copy must be reachable only through _load_vendored().
    monkeypatch.syspath_prepend(str(_BACKEND / "vendor"))
    monkeypatch.delitem(sys.modules, "diffusers_minimax_h3_image", raising = False)
    with pytest.raises(ImportError, match = "_load_vendored"):
        importlib.import_module("diffusers_minimax_h3_image.transformer_minimax_h3_image")
    mod = h3i._load_vendored("transformer_minimax_h3_image")
    assert mod.__name__ == "unsloth_studio_vendor_minimax_h3_image.transformer_minimax_h3_image"


def test_classes_resolve_to_diffusers_or_the_vendored_copy(h3i):
    t, v = h3i.transformer_class(), h3i.vae_class()
    assert t.__name__ == "MiniMaxH3ImageTransformer2DModel"
    assert v.__name__ == "AutoencoderKLMiniMaxH3Image"
    assert h3i.classes_source() in ("diffusers", "vendored")
    assert h3i.in_tree_class("MiniMaxH3DiTModel") is t
    assert h3i.in_tree_class("MiniMaxH3ImagePipeline") is h3i.MiniMaxH3ImagePipeline


def test_native_release_loads_bitwise(h3i, release):
    import torch

    root, ref, _te = release
    model, stats = h3i.load_h3_image_transformer(
        root, dtype = torch.bfloat16, scheme = None, device = "cpu", keep_on_device = True, table = False
    )
    assert stats["layout"] == "native"
    want = {k: v for k, v in ref["transformer"].state_dict().items() if not k.startswith("rope.")}
    got = {k: v for k, v in model.state_dict().items() if not k.startswith("rope.")}
    assert set(got) == set(want)
    for k in want:
        assert got[k].dtype == want[k].dtype, k
        assert torch.equal(got[k], want[k]), k
    vae = h3i.load_h3_image_vae(root)
    vwant = ref["vae"].state_dict()
    vgot = vae.state_dict()
    assert set(vgot) == set(vwant)
    assert all(torch.equal(vgot[k], vwant[k]) for k in vwant)


def _converter():
    loader = importlib.machinery.SourceFileLoader("h3_converter_reference", str(CONVERTER))
    spec = importlib.util.spec_from_loader("h3_converter_reference", loader)
    module = importlib.util.module_from_spec(spec)
    try:
        loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - it imports diffusers internals of its own era
        pytest.skip(f"PR converter not importable here: {exc}")
    return module


def test_key_conversion_matches_the_pr_converter(h3i):
    import torch

    conv = _converter()
    cfg = {
        **conv.MINIMAX_H3_IMAGE_TRANSFORMER_CONFIG,
        "num_attention_heads": 2,
        "attention_head_dim": 8,
    }
    g = torch.Generator().manual_seed(0)
    keys = [
        ("blocks.3.attn.qkv_proj.weight", (2 * 3 * 8, 16)),
        ("blocks.3.mlp.fc1.weight", (32, 16)),
        ("blocks.3.mlp.fc2.weight", (16, 16)),
        ("blocks.3.attn.out_proj.weight", (16, 16)),
        ("blocks.3.attn.q_norm.weight", (8,)),
        ("token_refiner.blocks.1.attn.qkv_proj.weight", (2 * 3 * 8, 16)),
        ("final_layer.adaln_proj.linear.weight", (32, 8)),
        ("time_embedder.proj_in.weight", (8, 4)),
        ("condition_proj.bias", (16,)),
        ("video_patch_proj.weight", (16, 96)),
    ]
    for key, shape in keys:
        tensor = torch.randn(shape, generator = g)
        source = tensor
        if key.endswith(".attn.qkv_proj.weight"):
            source = conv.reorder_interleaved_qkv(tensor, 2, 8)
        want = dict(conv.convert_transformer_key(key, source, cfg))
        got = dict(h3i.convert_native_transformer_tensor(key, tensor, 2, 8))
        assert set(got) == set(want), key
        assert all(torch.equal(got[k], want[k]) for k in want), key
    for dropped in ("rope.inv_freq", "final_layer.video_out.weight"):
        assert h3i.convert_native_transformer_tensor(dropped, torch.zeros(4), 2, 8) == []
    vcfg = {"decoder_num_attention_heads": 2, "decoder_attention_head_dim": 8}
    for key, shape in (
        ("decoder.transformer_blocks.0.attn.to_qkv.weight", (48, 16)),
        ("decoder.transformer_blocks.0.ff.w1.weight", (64, 16)),
        ("encoder.down.2.block.1.nin_shortcut.weight", (4, 4, 1, 1, 1)),
        ("encoder.down.1.downsample.conv.bias", (4,)),
        ("decoder.x_embedder.weight", (16, 24)),
    ):
        tensor = torch.randn(shape, generator = g)
        want = dict(conv.convert_video_vae_key(key, tensor, vcfg))
        got = dict(h3i.convert_native_vae_tensor(key, tensor, 2, 8))
        assert set(got) == set(want), key
        assert all(torch.equal(got[k], want[k]) for k in want), key


def test_pdd_heads_split_and_count_is_checked(h3i):
    import torch

    heads = {"video_out.weight": torch.randn(6, 4, 3), "video_out.bias": torch.randn(6, 4)}
    out = h3i.split_pdd_heads(heads, 6)
    assert sorted(out) == sorted(
        f"pdd_proj_out.{i}.{s}" for i in range(6) for s in ("weight", "bias")
    )
    assert torch.equal(out["pdd_proj_out.5.weight"], heads["video_out.weight"][5])
    with pytest.raises(ValueError):
        h3i.split_pdd_heads(heads, 7)
    with pytest.raises(KeyError):
        h3i.split_pdd_heads({"video_out.weight": heads["video_out.weight"]}, 6)


def test_native_config_maps_and_refuses_the_video_dit(h3i):
    real = json.loads(
        (
            Path(__file__).with_name("data") / "minimax_h3_image" / "transformer_config.json"
        ).read_text(encoding = "utf-8")
    )
    cfg = h3i.transformer_config_from_native(real)
    assert cfg["num_layers"] == 50 and cfg["hidden_size"] == 5376 and cfg["ffn_dim"] == 14336
    assert cfg["in_channels"] == 24 and cfg["text_dim"] == 5120 and cfg["num_pdd_heads"] == 6
    assert cfg["freq_dim"] == 256 and cfg["rope_freq_dim"] == 16 and cfg["num_refiner_layers"] == 2
    with pytest.raises(ValueError):
        h3i.transformer_config_from_native({**real, "audio_enabled": True})


def _forward_inputs(
    h3i,
    timesteps,
    n_ref = 0,
):
    import torch

    g = torch.Generator().manual_seed(5)
    n_text, lh, lw = 7, 8, 6
    tags = torch.full((n_text,), h3i.H3_IMAGE_TEXT_TAG)
    grids = [(4, 4)] * n_ref
    pos, tok, img, txt, nref = h3i.build_packed_layout(tags, grids, lh, lw)
    rows = torch.randn(img.numel(), 96, generator = g)
    text = torch.randn(1, n_text, 48, generator = g).to(torch.bfloat16)
    plan = h3i.row_timestep_plan(
        torch.tensor(timesteps), int(img.numel() + txt.numel()), img[:nref]
    )
    return rows, text, pos, tok, img, txt, plan


@pytest.mark.parametrize("n_ref", [0, 2])
def test_table_adaln_matches_the_dense_projection(h3i, release, n_ref):
    import copy

    import torch

    _root, ref, _te = release
    dense = ref["transformer"]
    table = copy.deepcopy(dense)
    assert h3i.convert_dense_transformer_to_table(table) == len(dense.transformer_blocks)
    sched = h3i.MiniMaxH3ImageScheduler(sample_sigmas = list(h3i.H3_IMAGE_SIGMAS))
    sched.set_timesteps(6)
    steps = sched.timesteps.tolist()
    rows, text, pos, tok, img, txt, plan = _forward_inputs(h3i, steps, n_ref)
    for i in (0, 3, 5):
        unique, index = plan[i]
        kw = dict(
            hidden_states = rows[None],
            encoder_hidden_states = text,
            timestep = unique,
            timestep_indices = index,
            token_tags = tok,
            position_ids = pos,
            image_indices = img,
            text_indices = txt,
            pdd_step_index = i,
            return_dict = False,
        )
        with torch.no_grad():
            want = dense(**kw)[0]
            got = table(**kw)[0]
        assert torch.allclose(got, want, atol = 2e-2, rtol = 0), (i, (got - want).abs().max())
        assert (got - want).abs().mean() < 2e-3


def test_table_rows_are_exactly_the_dense_rows(h3i, release):
    import torch

    _root, ref, _te = release
    dense = ref["transformer"]
    grid = h3i.grid_timesteps()
    temb = h3i.grid_temb((dense.time_proj, dense.time_embedder), grid)
    lin = dense.transformer_blocks[0].adaln_proj.linear
    rows = h3i.dense_adaln_rows(temb, lin.weight, lin.bias, lin.weight.dtype)
    linear = h3i.table_linear(rows)
    onehot = torch.nn.functional.one_hot(torch.arange(len(grid)), len(grid)).to(torch.bfloat16)
    assert torch.equal(linear(onehot), rows)


def test_grid_has_seven_timesteps_and_refuses_off_grid(h3i):
    import torch

    grid = h3i.grid_timesteps()
    assert len(grid) == 7 and grid[0] == 0.0 and abs(grid[-1] - 0.999) < 1e-6
    embedder = h3i._grid_embedder_class()(grid)
    assert embedder(torch.tensor(grid)).argmax(dim = 1).tolist() == list(range(7))
    with pytest.raises(ValueError, match = "AdaLN table"):
        embedder(torch.tensor([0.5]))


def test_canvas_rule(h3i):
    assert h3i.canvas_size(2048, 2048) == (2048, 2048)
    assert h3i.canvas_size(1024, 1024) == (2048, 2048)
    assert h3i.canvas_size(1024, 1024, 1024) == (1024, 1024)
    h, w = h3i.canvas_size(768, 1344)
    assert (
        h % 32 == 0
        and w % 32 == 0
        and h * w >= 0.98 * 2048 * 2048
        and abs(w / h - 1344 / 768) < 0.03
    )
    assert h3i.canvas_size(4096, 4096) == (4096, 4096)
    with pytest.raises(ValueError):
        h3i.canvas_size(512, 512, 512)
    for w_, h_ in h3i.H3_IMAGE_PRESETS:
        assert w_ % 32 == 0 and h_ % 32 == 0
    for w_, h_ in h3i.H3_IMAGE_16MP_SIZES:
        assert 15.5e6 < w_ * h_ < 17.5e6


def test_reference_short_edge_bounds(h3i):
    # In range is still snapped to the 32 grid with Python's round (half to even).
    assert h3i.size_short_edge(1500, 1200, 1024, 2048) == (1504, 1216)
    assert h3i.size_short_edge(1536, 1024, 1024, 2048) == (1536, 1024)
    assert h3i.size_short_edge(600, 400, 1024, 2048) == (1536, 1024)
    assert h3i.size_short_edge(5000, 3000, 1024, 2048) == (3424, 2048)
    assert h3i.size_short_edge(2000, 1500, 1024, 1024) == (1376, 1024)
    assert h3i.size_short_edge(1024, 1050, 1024, 1024) == (1024, 1056)


def test_packed_layout_text_references_target(h3i):
    import torch

    tags = torch.tensor([1, 1, 0, 0, 0, 1, 1])
    pos, tok, img, txt, nref = h3i.build_packed_layout(tags, [(4, 6), (8, 2)], 8, 8)
    assert nref == 2 * 3 + 4 * 1
    assert txt.tolist() == list(range(7)) and img[0] == 7 and img[-1] == pos.shape[0] - 1
    assert tok[:7].tolist() == tags.tolist() and bool((tok[7:] == h3i.H3_IMAGE_IMAGE_TAG).all())
    assert pos.dtype == torch.float64
    assert pos[:7, 0].tolist() == list(range(7))
    assert set(pos[7:13, 0].tolist()) == {7.0} and set(pos[13:17, 0].tolist()) == {8.0}
    assert set(pos[17:, 0].tolist()) == {9.0} and pos.shape[0] == 7 + 10 + 16
    plan = h3i.row_timestep_plan(torch.tensor([0.0, 0.5]), pos.shape[0], img[:nref])
    unique, index = plan[1]
    assert unique.tolist() == pytest.approx([0.5, 0.999])
    assert bool((index[img[:nref]] == 1).all()) and bool((index[txt] == 0).all())


def test_patchify_roundtrip(h3i):
    import torch

    x = torch.randn(1, 24, 1, 8, 6)
    rows = h3i.patchify(x, (1, 2, 2))
    assert rows.shape == (12, 96)
    assert torch.equal(h3i.unpatchify(rows, 8, 6, 24, (1, 2, 2)), x[:, :, 0])


def test_scheduler_is_the_reference_euler_on_the_simple_schedule(h3i):
    import torch

    s = h3i.MiniMaxH3ImageScheduler(sample_sigmas = list(h3i.H3_IMAGE_SIGMAS))
    s.set_timesteps()
    assert s.timesteps.numel() == 6 and float(s.sigmas[-1]) == 0.0
    assert torch.equal(s.sigmas, h3i.reference_sigmas(6))
    x, v = torch.randn(4, 3), torch.randn(4, 3)
    out = s.step(v, s.timesteps[0], x)[0]
    denoised = x + v * s.sigmas[0]
    assert torch.equal(out, x + (x - denoised) / s.sigmas[0] * (s.sigmas[1] - s.sigmas[0]))
    s.set_timesteps(3)
    assert s.timesteps.numel() == 3
    noisy = s.scale_noise(torch.ones(2), torch.tensor(0.999), torch.zeros(2))
    assert torch.allclose(noisy, torch.full((2,), 0.999))


def test_vae_encode_decode_shapes(h3i, release):
    import torch

    _root, ref, _te = release
    vae = ref["vae"]
    assert vae.spatial_compression_ratio == 16
    x = torch.randn(1, 3, 64, 96)
    post = vae.encode(x, return_dict = False)[0]
    z = post.sample(generator = torch.Generator().manual_seed(0))
    assert z.shape[1] == 24 and z.shape[-2:] == (4, 6)
    y = vae.decode(z.squeeze(2) if z.ndim == 5 else z, return_dict = False)[0]
    assert y.shape == (1, 3, 64, 96)


def test_t2i_renders_at_the_requested_size_and_is_seeded(h3i, pipe):
    import numpy as np
    import torch

    a = pipe(
        prompt = "a cat",
        height = 192,
        width = 256,
        generator = torch.Generator().manual_seed(0),
        min_generation_area = 1024,
    )
    b = pipe(
        prompt = "a cat",
        height = 192,
        width = 256,
        generator = torch.Generator().manual_seed(0),
        min_generation_area = 1024,
    )
    c = pipe(
        prompt = "a cat",
        height = 192,
        width = 256,
        generator = torch.Generator().manual_seed(1),
        min_generation_area = 1024,
    )
    assert a.images[0].size == (256, 192)
    assert np.array_equal(np.asarray(a.images[0]), np.asarray(b.images[0]))
    assert not np.array_equal(np.asarray(a.images[0]), np.asarray(c.images[0]))


def test_a_small_request_renders_natively_and_the_floor_is_opt_in(h3i, pipe):
    import torch

    img = pipe(
        prompt = "a cat", height = 64, width = 96, generator = torch.Generator().manual_seed(0)
    ).images[0]
    assert img.size == (96, 64) and pipe._unsloth_h3_last_stats["canvas"] == (96, 64)
    img = pipe(
        prompt = "a cat",
        height = 64,
        width = 96,
        min_generation_area = 192 * 192,
        generator = torch.Generator().manual_seed(0),
    ).images[0]
    assert img.size == (96, 64)
    w, h = pipe._unsloth_h3_last_stats["canvas"]
    assert w * h >= 0.9 * 192 * 192 and w % 32 == 0 and h % 32 == 0


def test_edit_packs_labels_vision_tokens_and_reference_rows(h3i, pipe, monkeypatch):
    import numpy as np
    import torch
    from PIL import Image

    if pipe.processor is None:
        pytest.skip("no Qwen3-VL processor in this transformers")
    seen = {}
    real = h3i.qwen3vl_hidden_state

    def spy(encoder, processor, token_ids, vision_inputs, **kw):
        seen["ids"] = list(token_ids)
        seen["grid"] = vision_inputs.get("image_grid_thw")
        return real(encoder, processor, token_ids, vision_inputs, **kw)

    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", spy)
    ref = Image.fromarray((np.random.RandomState(0).rand(40, 60, 3) * 255).astype("uint8"))
    out = pipe(
        prompt = "<Picture 1> a cat",
        image = [ref],
        height = 64,
        width = 64,
        generator = torch.Generator().manual_seed(0),
        min_generation_area = 1024,
    )
    assert out.images[0].size == (64, 64)
    tok = pipe.tokenizer
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    merge = pipe.processor.image_processor.merge_size**2
    assert seen["ids"].count(pad) == int(seen["grid"][0].prod()) // merge
    label = tok("Picture 1: ", add_special_tokens = False)["input_ids"]
    assert seen["ids"][: len(label)] == label


def test_edit_refuses_more_than_sixteen_references(h3i, pipe):
    from PIL import Image
    img = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match = "at most 16"):
        pipe.prepare_references([img] * 17)


def test_step_and_guidance_contract(h3i, pipe):
    with pytest.raises(ValueError, match = "6 steps"):
        pipe(prompt = "a cat", num_inference_steps = 20, height = 64, width = 64)
    with pytest.raises(ValueError, match = "guidance"):
        pipe(prompt = "a cat", guidance_scale = 3.5, height = 64, width = 64)
    with pytest.raises(ValueError, match = "prompt"):
        pipe(prompt = None, height = 64, width = 64)


def test_step_callback_sees_bchw_latents_and_interrupt_stops(h3i, pipe):
    import torch

    calls = []

    def cb(p, i, t, kw):
        calls.append((i, tuple(kw["latents"].shape)))
        if i == 1:
            p._interrupt = True
        return kw

    out = pipe(
        prompt = "a cat",
        height = 64,
        width = 64,
        generator = torch.Generator().manual_seed(0),
        min_generation_area = 1024,
        callback_on_step_end = cb,
    )
    assert calls == [(0, (1, 24, 4, 4)), (1, (1, 24, 4, 4))]
    assert out.images == []


def test_int8_quantizes_only_the_block_linears(h3i, release):
    import torch

    pytest.importorskip("torchao")
    root, _ref, _te = release
    model, stats = h3i.load_h3_image_transformer(
        root, dtype = torch.bfloat16, scheme = "int8", device = "cpu", keep_on_device = True
    )
    assert stats["quantized_linears"] == 6 * len(model.transformer_blocks)
    block = model.transformer_blocks[0]
    assert (
        type(block.attn.to_q.weight).__name__ != "Parameter"
        or not isinstance(block.attn.to_q.weight.data, torch.Tensor)
        or type(block.attn.to_q.weight.data).__name__ != "Tensor"
    )
    assert type(block.adaln_proj.linear.weight.data).__name__ == "Tensor"
    assert type(model.token_refiner.refiner_blocks[0].attn.to_q.weight.data).__name__ == "Tensor"


@pytest.mark.parametrize(
    "vram, host, te, placement, te_kept",
    [
        (95.0, 177.0, 27.2, "resident", True),
        (39.5, 83.5, 27.2, "dit_resident", True),
        (22.0, 50.0, 27.2, "stream", True),
        (22.0, 39.0, 27.2, "stream", False),
        (79.0, 167.0, 66.7, "dit_resident", True),
    ],
)
def test_planner_tiers(h3i, vram, host, te, placement, te_kept):
    plan = h3i.plan_placement(
        vram_gb = vram, host_gb = host, dit_gb = h3i.H3_IMAGE_DIT_TABLE_INT8_GB, te_gb = te
    )
    assert plan.placement == placement, plan.reasons
    assert plan.te_kept_on_host is te_kept
    if placement == "stream":
        assert 10 <= plan.dit_resident_blocks < 50 and plan.te_resident_layers == 0
    if placement == "dit_resident":
        assert 0 <= plan.te_resident_layers <= 50


@pytest.mark.parametrize("vram, host", [(22.0, 30.0), (23.5, 32.0), (11.0, 40.0)])
def test_a_host_below_the_per_prompt_encoder_peak_is_refused_at_plan_time(h3i, vram, host):
    # Per-prompt loading still holds the whole encoder beside the host-side DiT blocks while it loads.
    with pytest.raises(RuntimeError, match = "free system memory"):
        h3i.plan_placement(
            vram_gb = vram, host_gb = host, dit_gb = h3i.H3_IMAGE_DIT_TABLE_INT8_GB, te_gb = 27.2
        )


def test_the_host_refusal_names_a_need_above_what_is_available(h3i):
    # Rounded to whole GB, the refusal once read as needing 52 GB with 52.2 GB available.
    import re

    with pytest.raises(RuntimeError) as err:
        h3i.plan_placement(
            vram_gb = 15.5,
            host_gb = 52.2,
            dit_gb = h3i.H3_IMAGE_DIT_TABLE_INT8_GB,
            te_gb = 27.2,
            forced = "sequential",
        )
    need, have = (
        float(x)
        for x in re.findall(r"about ([0-9.]+) GB.*?([0-9.]+) GB is available", str(err.value))[0]
    )
    assert need > have


def test_a_quantized_dit_without_the_adaln_table_budgets_the_dense_adaln(h3i):
    dense = h3i.H3_IMAGE_DIT_BF16_GB - h3i.H3_IMAGE_DIT_TABLE_BF16_GB
    assert h3i.dit_gb_for("int8") == h3i.H3_IMAGE_DIT_TABLE_INT8_GB
    assert h3i.dit_gb_for("int8", table = False) == pytest.approx(
        h3i.H3_IMAGE_DIT_TABLE_INT8_GB + dense
    )
    assert h3i.dit_gb_for(None, table = False) == pytest.approx(h3i.H3_IMAGE_DIT_BF16_GB)
    args = dict(vram_gb = 39.5, host_gb = 83.5, te_gb = 27.2)
    assert h3i.plan_placement(dit_gb = h3i.dit_gb_for("int8"), **args).placement == "dit_resident"
    assert (
        h3i.plan_placement(dit_gb = h3i.dit_gb_for("int8", table = False), **args).placement == "stream"
    )


# (capability, free VRAM GB, host GB)
_H3_CARDS = {
    "g4": ((12, 0), 95.0, 160.0),
    "a100_80": ((8, 0), 79.0, 160.0),
    "l4": ((8, 9), 22.0, 50.0),
    "t4": ((7, 5), 14.5, 50.0),
}


def _fake_card(monkeypatch, cap):
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: cap)


@pytest.mark.parametrize("card", sorted(_H3_CARDS))
@pytest.mark.parametrize("width, height", [(1024, 1024), (2048, 2048)])
def test_auto_takes_int8_on_every_card_even_where_bf16_fits(h3i, monkeypatch, card, width, height):
    pytest.importorskip("torchao")
    cap, vram, host = _H3_CARDS[card]
    _fake_card(monkeypatch, cap)
    te = h3i.te_gb_for("int8")
    for kwargs in ({}, {"host_gb": host, "te_gb": te}):
        got, reason = h3i.resolve_dit_scheme(
            None, device = "cuda", vram_gb = vram, width = width, height = height, **kwargs
        )
        assert got == "int8", reason
        assert "int8" in reason
    assert h3i.resolve_dit_scheme("auto", device = "cuda", vram_gb = vram)[0] == "int8"


@pytest.mark.parametrize("card", sorted(_H3_CARDS))
def test_explicit_requests_are_untouched_by_the_auto_order(h3i, monkeypatch, card):
    pytest.importorskip("torchao")
    cap, vram, _host = _H3_CARDS[card]
    _fake_card(monkeypatch, cap)
    for req in ("bf16", "none", "off", "dense"):
        assert h3i.resolve_dit_scheme(req, device = "cuda", vram_gb = vram)[0] is None
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = vram)[0] == "int8"
    fp8 = h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = vram)[0]
    assert fp8 == ("fp8" if cap >= (8, 9) else "int8")


def test_auto_falls_to_fp8_then_bf16_when_int8_is_ruled_out(h3i, monkeypatch):
    pytest.importorskip("torchao")
    from core.inference import diffusion_transformer_quant as tq

    monkeypatch.setitem(tq._FAMILY_AUTO_SKIP, h3i.H3_IMAGE_FAMILY_NAME, frozenset({"int8"}))
    _fake_card(monkeypatch, (12, 0))
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 95.0)[0] == "fp8"
    _fake_card(monkeypatch, (8, 0))
    got, reason = h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 79.0)
    assert got is None and "bf16" in reason
    monkeypatch.setitem(tq._FAMILY_AUTO_SKIP, h3i.H3_IMAGE_FAMILY_NAME, frozenset({"int8", "fp8"}))
    _fake_card(monkeypatch, (12, 0))
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 95.0)[0] is None
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 95.0)[0] == "int8"


@pytest.mark.parametrize(
    "rocm, cap",
    [(True, (9, 4)), (True, (11, 5)), (True, (11, 0)), (False, (7, 0)), (False, (6, 1))],
)
def test_auto_keeps_the_fit_choice_on_rocm_and_pre_turing(h3i, monkeypatch, rocm, cap):
    """ROCm capability is a gfx version and pre-Turing lacks int8 tensor cores: auto follows what fits."""
    pytest.importorskip("torchao")
    import core._torchao_stub as stub

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: rocm)
    _fake_card(monkeypatch, cap)
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 192.0)[0] is None
    te = h3i.te_gb_for("int8")
    assert (
        h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 192.0, host_gb = 512.0, te_gb = te)[0]
        is None
    )
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 32.0)[0] == "int8"
    assert h3i.resolve_dit_scheme(None, device = "cuda", vram_gb = 16.0)[0] == "int8"
    assert h3i.resolve_dit_scheme("int8", device = "cuda", vram_gb = 192.0)[0] == "int8"
    assert h3i.resolve_dit_scheme("bf16", device = "cuda", vram_gb = 16.0)[0] is None


def test_auto_off_cuda_stays_bf16(h3i):
    assert h3i.resolve_dit_scheme(None, device = "cpu", vram_gb = None)[0] is None
    assert h3i.resolve_dit_scheme("int8", device = "cpu", vram_gb = None)[0] is None


@pytest.mark.parametrize(
    "cap, family_skip, expected",
    [
        ((12, 0), frozenset(), ("int8", "fp8")),
        ((9, 0), frozenset(), ("int8", "fp8")),
        ((8, 9), frozenset(), ("int8", "fp8")),
        ((8, 0), frozenset(), ("int8",)),
        ((7, 5), frozenset(), ("int8",)),
        ((7, 0), frozenset(), ()),
        ((12, 0), frozenset({"int8"}), ("fp8",)),
        (None, frozenset(), ()),
    ],
)
def test_hosted_auto_scheme_order(monkeypatch, cap, family_skip, expected):
    from core.inference import diffusion_transformer_quant as tq
    monkeypatch.setitem(tq._FAMILY_AUTO_SKIP, "fake-family", family_skip)
    assert tq.hosted_auto_scheme_order("fake-family", cap) == expected


def test_the_plan_sizes_the_encoder_the_request_takes(h3i, monkeypatch):
    seen = []
    monkeypatch.setattr(
        h3i, "resolve_dit_scheme", lambda req, **kw: seen.append(kw["te_gb"]) or (None, "x")
    )
    h3i.planned_dit_scheme(None, "cpu")
    h3i.planned_dit_scheme(None, "cpu", "none")
    assert seen == [h3i.H3_IMAGE_TE_INT8_GB, h3i.H3_IMAGE_TE_BF16_READ_GB]


def test_the_plan_credits_host_memory_the_unload_frees(h3i, monkeypatch):
    pytest.importorskip("torchao")
    import torch

    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    monkeypatch.delenv(h3i.HOST_BUDGET_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(h3i, "device_budgets", lambda dev: (80.0, 20.0))
    seen = []
    real = h3i.resolve_dit_scheme
    monkeypatch.setattr(
        h3i, "resolve_dit_scheme", lambda req, **kw: seen.append(kw["host_gb"]) or real(req, **kw)
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: (8, 0))
    assert h3i.planned_dit_scheme(None, "cuda") == "int8"
    assert h3i.planned_dit_scheme(None, "cuda", reclaimable_host_gb = 44.0) == "int8"
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "20")
    assert h3i.planned_dit_scheme(None, "cuda", reclaimable_host_gb = 44.0) == "int8"
    assert seen == [pytest.approx(20.0), pytest.approx(64.0), pytest.approx(20.0)]


def test_the_backend_plan_passes_the_resident_pipeline_host_memory(h3i, monkeypatch):
    import types

    from core.inference import diffusion as dmod

    seen = []
    monkeypatch.setattr(
        h3i, "planned_dit_scheme", lambda *a, **kw: seen.append(kw["reclaimable_host_gb"])
    )
    monkeypatch.setattr(dmod, "pipeline_host_mib", lambda pipe: 4096 if pipe == "resident" else 0)
    backend = dmod.DiffusionBackend()
    monkeypatch.setattr(
        backend, "_target_for_ordinal", lambda fam, ordinal: types.SimpleNamespace(device = "cpu")
    )
    backend._state = types.SimpleNamespace(pipe = "resident")
    backend._h3_image_planned_dit_scheme(None, None, None)
    assert seen == [pytest.approx(4096 * 2**20 / 1e9)]


def test_streamer_runs_blocks_from_the_host(h3i):
    import torch

    blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
    x = torch.randn(2, 4)
    want = blocks[2](blocks[1](blocks[0](x)))
    streamer = h3i.ModuleListStreamer(blocks, "cpu", resident = 1)
    assert streamer.streamed == 2
    got = blocks[2](blocks[1](blocks[0](x)))
    assert torch.equal(got, want)
    streamer.remove()


def test_family_routing_and_defaults():
    from core.inference import diffusion_families as df
    from core.inference import video_families as vf

    fam = df.detect_family("MiniMaxAI/MiniMax-H3-Image")
    assert fam is not None and fam.name == "minimax-h3-image"
    assert df.detect_family_by_pipeline_class("MiniMaxH3ImagePipeline") is fam
    assert df.default_generation_params("MiniMaxAI/MiniMax-H3-Image") == (6, 1.0)
    assert fam.reference and fam.reference_edit and fam.max_condition_images == 16
    assert not fam.uses_guidance and not fam.uses_negative_prompt
    assert fam.te_quant_auto is None and fam.dimension_multiple == 32
    assert df.in_tree_pipeline("MiniMaxH3ImagePipeline")
    # The video registry shares the "minimax-h3" token: it must not claim the image model.
    assert vf.detect_video_family("MiniMaxAI/MiniMax-H3-Image") is None
    assert "Images page" in (
        vf.unsupported_video_checkpoint_reason("MiniMaxAI/MiniMax-H3-Image") or ""
    )
    assert vf.detect_video_family("MiniMaxAI/MiniMax-H3").name == "minimax-h3"


@pytest.mark.parametrize("choice", ["static", "fbcache", None])
def test_backend_reports_unsupported_step_cache(h3i, release, monkeypatch, choice):
    from core.inference import diffusion_attention
    from core.inference.diffusion import DiffusionBackend
    from models.inference import DiffusionStatusResponse

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    root, _ref, te = release
    te.save_pretrained(str(root / "text_encoder"))
    backend = DiffusionBackend()
    try:
        backend.load_pipeline(str(root), model_kind = "pipeline", transformer_cache = choice)
        status = DiffusionStatusResponse.model_validate(backend.status())
        assert status.transformer_cache is None
        if choice is None:
            assert "transformer_cache" not in status.resolved
        else:
            entry = status.resolved["transformer_cache"]
            assert entry.requested == choice and entry.value == "off"
            assert entry.status == "unsupported" and entry.source == "explicit"
    finally:
        backend.unload()


def test_backend_loads_and_generates(h3i, release, tmp_path, monkeypatch):
    import base64
    import io

    import torch
    from PIL import Image

    from core.inference import diffusion_attention
    from core.inference.diffusion import DiffusionBackend

    # A real CPU load memoizes the SDPA probe process-wide; later tests run against a faked torch.
    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")

    root, _ref, te = release
    te.save_pretrained(str(root / "text_encoder"))
    backend = DiffusionBackend()
    try:
        status = backend.load_pipeline(str(root), model_kind = "pipeline")
        assert backend._state is not None and backend._state.family.name == "minimax-h3-image"
        assert backend._state.pipe._unsloth_h3_report.layout == "native"
        from core.inference import diffusion_prompt_cache as prompt_cache

        cache = prompt_cache.cache_for(backend._state.pipe)
        assert cache is not None, "the H3-Image load must install the prompt cache"
        out = backend.generate(prompt = "a cat", width = 256, height = 256, steps = 6, guidance = 1.0, seed = 3)
        assert out["images"], out
        assert cache.stats["misses"] == 1 and cache.stats["hits"] == 0
        again = backend.generate(
            prompt = "a cat", width = 256, height = 256, steps = 6, guidance = 1.0, seed = 4
        )
        assert again["images"] and cache.stats["hits"] == 1
        assert backend._state.pipe._unsloth_h3_last_stats["encode_cached"] is True
        raw = out["images"][0]
        data = raw.get("b64") if isinstance(raw, dict) else raw
        if isinstance(data, str):
            img = Image.open(io.BytesIO(base64.b64decode(data.split(",")[-1])))
            assert img.size == (256, 256)
        assert status
    finally:
        backend.unload()


@pytest.mark.parametrize("phase", ["transformer", "text_encoder"])
def test_cancel_stops_the_load_between_pinned_layers(h3i, release, tmp_path, monkeypatch, phase):
    """Use the load and unload entry points and real diffusers groups, replacing CUDA transfers with CPU copies."""
    import gc
    import time
    import weakref
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from core.inference import diffusion_attention, diffusion_memory
    from core.inference import diffusion_offload_prefetch as streams
    from core.inference import diffusion_pinned_arena as arena
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_LOAD_STOP", raising = False)
    root, _, te = release
    path = _release_copy(root, tmp_path / "tiny", with_encoder = False)
    te.save_pretrained(str(path / "text_encoder"))
    backend = DiffusionBackend()
    plan = h3i.plan_placement
    stream = streams.stream_module_list
    group = streams._go().ModuleGroup
    initialize = group._init_cpu_param_dict
    pinned, owners, pending, slabs = [], [], [], []
    diffusion_memory.install_group_offload_buffer_restore()  # permanent compatibility hook, before the temporary arena
    original_copy = group._to_cpu

    def allocate(size):
        slab = torch.empty(size, dtype = torch.uint8)
        slabs.append(weakref.ref(slab))
        return slab

    def streamed(**kwargs):
        # Run the 16 GB INT8 plan and scale its resident share to the tiny two-block transformer.
        layout = plan(
            vram_gb = 16.0,
            host_gb = 60.0,
            dit_gb = h3i.dit_gb_for("int8"),
            te_gb = h3i.te_gb_for("int8"),
            inflight = h3i.stream_inflight(),
        )
        assert layout.placement == h3i.PLACE_STREAM and layout.te_kept_on_host
        layout.dit_resident_blocks = 2 * layout.dit_resident_blocks // 50
        return layout

    def place(owner, members, *args, **kwargs):
        name = "transformer" if hasattr(owner, "transformer_blocks") else "text_encoder"
        owners.append(weakref.ref(owner))

        def copy_group(self):
            copied = initialize(self)
            if not copied:  # the last, unused encoder layer is a stand-in
                return copied
            pinned.append(name)
            if name == phase and not pending:
                token = backend._load_token
                pending.append(pool.submit(backend.unload))
                deadline = time.monotonic() + 10
                while backend._load_token == token and time.monotonic() < deadline:
                    time.sleep(0.001)
                assert backend._cancel_event.is_set()
            return copied

        with monkeypatch.context() as upload:
            upload.setattr(group, "_init_cpu_param_dict", copy_group)
            upload.setattr(torch.cuda, "Stream", lambda **kw: object())
            upload.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor.clone())
            return stream(owner, members, *args, **kwargs)

    with ThreadPoolExecutor(max_workers = 1) as pool:
        with monkeypatch.context() as loading:
            loading.setattr(h3i, "plan_placement", streamed)
            loading.setattr(streams, "stream_module_list", place)
            loading.setattr(streams, "_list_stream_refusal", lambda device: None)
            loading.setattr(diffusion_memory, "_pin_budget_mib", lambda: 65536)
            loading.setattr(arena, "_alloc_slab", allocate)
            with pytest.raises(RuntimeError, match = "(?i)cancelled"):
                backend.load_pipeline(str(path), model_kind = "pipeline")
        assert len(pending) == 1
        pending[0].result(timeout = 10)
    assert backend._state is None
    assert pinned.count(phase) == 1
    if phase == "transformer":
        assert "text_encoder" not in pinned
    gc.collect()
    assert group._to_cpu is original_copy
    assert slabs and all(ref() is None for ref in owners + slabs)
    try:
        backend.load_pipeline(str(path), model_kind = "pipeline")
        result = backend.generate(
            prompt = "a cat", width = 256, height = 256, steps = 6, guidance = 1.0, seed = 3
        )
        assert result["images"]
    finally:
        backend.unload()


@pytest.mark.parametrize("layers", [51, 53])
def test_read_layer_hook_equals_hidden_states_50(h3i, release, layers):
    import torch

    import _minimax_h3_image_tiny as tiny

    _root, ref, te = release
    encoder = te if layers == 51 else tiny.make_text_encoder(ref["tokenizer"], layers = layers)
    ids = ref["tokenizer"]("a cat", add_special_tokens = False)["input_ids"]
    with torch.no_grad():
        got = h3i.qwen3vl_hidden_state(encoder, None, ids, {}, layer = 50, device = torch.device("cpu"))
        x = torch.tensor([ids])
        want = encoder.model(
            input_ids = x, attention_mask = torch.ones_like(x), output_hidden_states = True
        ).hidden_states[50]
    assert torch.equal(got, want)


def test_release_drops_components_and_hooks(h3i, release):
    import torch

    root, _ref, te = release
    import copy

    supplied = copy.deepcopy(te)
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = supplied)
    assert p._unsloth_h3_owned == {"transformer", "vae"}
    held_dit, held_vae = p.transformer, p.vae  # an outside reference that outlives the unload
    blocks = p.transformer.transformer_blocks
    p._unsloth_h3_streamers.append(h3i.ModuleListStreamer(blocks, "cpu", resident = 0))
    assert any(b._forward_pre_hooks for b in blocks)
    p.release()
    assert p.transformer is None and p.text_encoder is None and p.vae is None
    assert not any(b._forward_pre_hooks for b in blocks)
    assert torch.is_tensor(next(blocks[0].parameters()))
    # Owned components are emptied in place even while held; a supplied encoder stays intact.
    assert all(t.numel() == 0 for t in [*held_dit.parameters(), *held_vae.parameters()])
    assert all(
        a.numel() and torch.equal(a, b) for a, b in zip(supplied.parameters(), te.parameters())
    )


def test_freeing_storage_reaches_quantized_weights(h3i):
    import gc
    import weakref

    import torch

    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    block = torch.nn.Sequential(torch.nn.Linear(256, 64)).to(torch.bfloat16)
    quantize_(block, _make_quant_config("int8"))
    weight = block[0].weight
    inner = [weakref.ref(getattr(weight, n)) for n in weight.__tensor_flatten__()[0]]
    assert h3i.free_module_storage(block) == 2
    gc.collect()
    assert weight.numel() == 0 and block[0].bias.numel() == 0
    assert all(ref() is None for ref in inner)


def test_int8_linears_pad_rows_to_the_supported_multiple_exactly(h3i):
    import torch

    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.Linear(256, 64, bias = False)).to(torch.bfloat16)
    quantize_(block, _make_quant_config("int8"))
    x = torch.randn(1, 37, 256, dtype = torch.bfloat16)
    with torch.no_grad():
        want = block[0](x)
    assert h3i.wrap_row_multiple(block, ["0"]) == 1
    seen = []
    block[0].inner.register_forward_pre_hook(lambda m, a: seen.append(a[0].shape[0]))
    with torch.no_grad():
        got = block[0](x)
    assert h3i.ROW_MULTIPLE == 32
    assert seen == [64] and got.shape == want.shape
    assert torch.equal(got, want)


def test_the_family_declares_the_hosted_dits(h3i):
    from core.inference.diffusion_families import (
        detect_family,
        family_prequant_filename,
        family_prequant_repo,
    )

    fam = detect_family("MiniMaxAI/MiniMax-H3-Image")
    assert fam.name == "minimax-h3-image"
    for scheme, filename in (
        ("int8", "MiniMax-H3-Image-INT8-ConvRot.safetensors"),
        ("fp8", "MiniMax-H3-Image-FP8.safetensors"),
    ):
        assert (
            family_prequant_repo(fam, scheme, "MiniMaxAI/MiniMax-H3-Image")
            == "unsloth/MiniMax-H3-Image-FP8"
        )
        assert family_prequant_filename(fam, scheme) == filename


def test_an_unpublished_hosted_dit_falls_back_without_fetching(h3i, monkeypatch):
    import huggingface_hub

    from core.inference import diffusion_prequant

    calls = []
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "file_exists", lambda *a, **k: calls.append(a) or False)
    monkeypatch.setattr(
        diffusion_prequant, "load_prequantized_transformer", lambda *a, **k: pytest.fail("fetched")
    )
    h3i._hub_file_exists.cache_clear()
    kwargs = dict(
        base = "MiniMaxAI/MiniMax-H3-Image",
        device = "cpu",
        dtype = None,
        hf_token = None,
        cache_dir = None,
        keep_on_device = False,
    )
    assert h3i.load_hosted_prequant_transformer("int8", local_files_only = False, **kwargs) is None
    assert calls == [("unsloth/MiniMax-H3-Image-FP8", "MiniMax-H3-Image-INT8-ConvRot.safetensors")]
    assert h3i.load_hosted_prequant_transformer("fp8", local_files_only = True, **kwargs) is None
    assert len(calls) == 1
    h3i._hub_file_exists.cache_clear()


def test_a_published_hosted_dit_loads_through_the_curve_hook(h3i, monkeypatch):
    import huggingface_hub

    from core.inference import diffusion_prequant

    seen = {}

    def _load(cls, base, source, **kwargs):
        seen.update(cls = cls, base = base, source = source, **kwargs)
        return "model"

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: "/cache/file")
    monkeypatch.setattr(diffusion_prequant, "load_prequantized_transformer", _load)
    got = h3i.load_hosted_prequant_transformer(
        "int8",
        base = "MiniMaxAI/MiniMax-H3-Image",
        device = "cpu",
        dtype = None,
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        keep_on_device = False,
    )
    assert got == "model"
    assert seen["source"].location == "unsloth/MiniMax-H3-Image-FP8"
    assert seen["source"].filename == "MiniMax-H3-Image-INT8-ConvRot.safetensors"
    assert seen["family"] == "minimax-h3-image" and seen["scheme"] == "int8"


def test_the_prepare_hook_installs_the_curve_form(h3i):
    import torch

    from _minimax_h3_image_tiny import TINY_TRANSFORMER_NATIVE

    cfg = h3i.transformer_config_from_native(TINY_TRANSFORMER_NATIVE)
    model = h3i.transformer_class()(**cfg).eval()
    prepare = h3i.h3_image_prepare_prequant_model()
    prepare(model, {"adaln_form": "curve", "curve_dim": "8", "curve_grid": "17"})
    assert model.transformer_blocks[0].adaln_proj.linear.in_features == 8
    assert model.norm_out.linear.in_features == 8
    assert tuple(model.time_embedder.table.shape) == (17, 8)
    t = torch.tensor([0.25, 0.999], dtype = torch.float32)
    assert torch.equal(model.time_proj(t), t)
    dense = h3i.transformer_class()(**cfg).eval()
    prepare(dense, {})
    assert dense.transformer_blocks[0].adaln_proj.linear.in_features != 8


@pytest.mark.parametrize(
    "device, where",
    [("mps", "Apple Silicon"), ("cpu", "the CPU"), ("xpu", "this xpu device")],
)
def test_only_cuda_and_rocm_hosts_may_load(h3i, monkeypatch, device, where):
    monkeypatch.delenv(h3i.ALLOW_ANY_DEVICE_ENV, raising = False)
    assert h3i.h3_image_device_refusal("cuda") is None
    assert h3i.h3_image_device_refusal("cuda:1") is None
    refusal = h3i.h3_image_device_refusal(device)
    assert refusal.startswith("MiniMax-H3-Image needs an NVIDIA or AMD GPU") and where in refusal


def test_the_backend_refuses_a_cpu_host_before_loading(h3i, release, monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.delenv(h3i.ALLOW_ANY_DEVICE_ENV, raising = False)
    root, _ref, te = release
    if not (root / "text_encoder" / "config.json").is_file():
        te.save_pretrained(
            str(root / "text_encoder")
        )  # a complete local pipeline, so only the device can refuse
    backend = DiffusionBackend()
    with pytest.raises(ValueError, match = "needs an NVIDIA or AMD GPU"):
        backend.validate_load_request(str(root), model_kind = "pipeline")
    assert backend._state is None


@pytest.mark.parametrize(
    "repo_id",
    [
        "MiniMaxAI/MiniMax-H3-Image",
        "unsloth/MiniMax-H3-Image-FP8",
        "minimaxai/minimax_h3_image",
        "/models/MiniMax-H3-Image",
    ],
)
def test_h3_image_ids_route_to_the_image_family_not_the_video_one(repo_id):
    from core.inference import diffusion_families as df
    from core.inference import video_families as vf

    assert vf.detect_video_family(repo_id) is None
    assert "Images page" in (vf.unsupported_video_checkpoint_reason(repo_id) or "")
    assert df.detect_family(repo_id).name == "minimax-h3-image"


@pytest.mark.parametrize(
    "files",
    [
        {"model_index.json": {"_class_name": "MiniMaxH3ImagePipeline"}},
        {"model_index.json": {"_class_name": "Other", "_minimax_h3": {"partition": "image"}}},
        {
            "modular_model_index.json": {
                "_class_name": "X",
                "_blocks_class_name": "MiniMaxH3ImageBlocks",
            }
        },
        {"transformer_diffusers/config.json": {"_class_name": "MiniMaxH3ImageTransformer2DModel"}},
    ],
)
def test_a_folder_that_says_h3_image_is_never_a_video_pick(tmp_path, files):
    import json

    from core.inference import diffusion_families as df
    from core.inference import video_families as vf

    # Named only "h3", the video family's alias: the folder's own metadata decides.
    root = tmp_path / "h3"
    for name, payload in files.items():
        (root / name).parent.mkdir(parents = True, exist_ok = True)
        (root / name).write_text(json.dumps(payload))
    assert vf.is_minimax_h3_image_folder(str(root))
    assert vf.detect_video_family(str(root)) is None
    assert "Images page" in (vf.unsupported_video_checkpoint_reason(str(root)) or "")
    if (
        "model_index.json" in files
        and files["model_index.json"]["_class_name"] == "MiniMaxH3ImagePipeline"
    ):
        assert df.detect_family_for_pick(str(root)).name == "minimax-h3-image"


def test_the_h3_video_release_and_its_folders_stay_video(tmp_path):
    import json

    from core.inference import video_families as vf

    for repo_id in ("MiniMaxAI/MiniMax-H3", "unsloth/MiniMax-H3-FP8", "unsloth/MiniMax-H3-GGUF"):
        assert vf.detect_video_family(repo_id).name == "minimax-h3"
    root = tmp_path / "MiniMax-H3"
    root.mkdir()
    (root / "modular_model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ModularPipeline"})
    )
    assert not vf.is_minimax_h3_image_folder(str(root))
    assert vf.detect_video_family(str(root)).name == "minimax-h3"


def test_the_hosted_files_conditioning_path_runs_dense(h3i, monkeypatch):
    import torch

    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_quant_pad import is_quantized_linear
    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.context_embedder = torch.nn.Linear(256, 64)
    model.token_refiner = torch.nn.Module()
    model.token_refiner.refiner_blocks = torch.nn.ModuleList([torch.nn.Linear(256, 256)])
    model.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(256, 256)])
    model.to(torch.bfloat16)
    quantize_(model, _make_quant_config("int8"))
    want = model.context_embedder.weight.dequantize().to(torch.bfloat16)
    monkeypatch.setenv(h3i.QUANT_CONDITIONING_ENV, "1")
    assert h3i.densify_conditioning_path(model) == 0
    monkeypatch.delenv(h3i.QUANT_CONDITIONING_ENV)
    assert h3i.densify_conditioning_path(model) == 2
    assert not is_quantized_linear(model.context_embedder)
    assert not is_quantized_linear(model.token_refiner.refiner_blocks[0])
    assert torch.equal(model.context_embedder.weight, want)
    assert is_quantized_linear(model.transformer_blocks[0])


def test_the_quantized_conditioning_switch_is_ignored_on_an_fp16_load(h3i, monkeypatch):
    """The int8 conditioning stream overflows float16, so an fp16 load densifies despite the env switch."""
    import torch

    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_quant_pad import is_quantized_linear
    from core.inference.diffusion_transformer_quant import _make_quant_config

    def model():
        torch.manual_seed(0)
        m = torch.nn.Module()
        m.context_embedder = torch.nn.Linear(256, 64)
        m.token_refiner = torch.nn.Module()
        m.token_refiner.refiner_blocks = torch.nn.ModuleList([torch.nn.Linear(256, 256)])
        m.to(torch.bfloat16)
        quantize_(m, _make_quant_config("int8"))
        return m

    monkeypatch.setenv(h3i.QUANT_CONDITIONING_ENV, "1")
    bf16 = model()
    assert h3i.densify_conditioning_path(bf16, torch.bfloat16) == 0
    assert is_quantized_linear(bf16.context_embedder)
    fp16 = model()
    assert h3i.densify_conditioning_path(fp16, torch.float16) == 2
    assert not is_quantized_linear(fp16.context_embedder)
    assert fp16.context_embedder.weight.dtype == torch.float16


def test_the_dense_conditioning_path_runs_in_fp16_where_the_card_has_no_bf16(h3i):
    """sm75 runs fp16: context_embedder must never add a bf16 bias to fp16 activations."""
    import torch

    pytest.importorskip("torchao")
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.context_embedder = torch.nn.Linear(256, 64)
    model.token_refiner = torch.nn.Module()
    model.token_refiner.norm = torch.nn.LayerNorm(64)
    model.token_refiner.refiner_blocks = torch.nn.ModuleList([torch.nn.Linear(64, 64)])
    model.to(torch.bfloat16)
    quantize_(model, _make_quant_config("int8"))
    assert h3i.densify_conditioning_path(model, torch.float16) == 2
    h3i.follow_compute_dtype(model, torch.float16)
    params = dict(model.context_embedder.named_parameters()) | {
        f"token_refiner.{k}": v for k, v in model.token_refiner.named_parameters()
    }
    assert {k: v.dtype for k, v in params.items() if v.dtype != torch.float16} == {}
    x = torch.randn(1, 3, 256, dtype = torch.float16)
    out = model.token_refiner.norm(model.context_embedder(x))
    assert out.dtype == torch.float16 and torch.isfinite(out).all()


def _hosted_layout_dit(h3i):
    """Hosted int8 layout: curve AdaLN, proj_in, timestep embedder, PDD heads float32; rest bf16 or int8."""
    import torch
    from torchao.quantization import quantize_

    from _minimax_h3_image_tiny import TINY_TRANSFORMER_NATIVE
    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    model = h3i.transformer_class()(
        **h3i.transformer_config_from_native(TINY_TRANSFORMER_NATIVE)
    ).eval()
    h3i.h3_image_prepare_prequant_model()(
        model,
        {
            "adaln_form": "curve",
            "curve_dim": "8",
            "curve_grid": "17",
            "adaln_out_dtype": "bfloat16",
        },
    )
    fp32 = ("proj_in.", "time_embedder.", "pdd_proj_out.", "norm_out.linear.")
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(0, 0.05)
            if not (name.startswith(fp32) or ".adaln_proj.linear." in name):
                p.data = p.data.to(torch.bfloat16)
        model.time_embedder.table.normal_(
            0, 1.0
        )  # an uninitialised buffer until a checkpoint fills it
    quantize_(
        model,
        _make_quant_config("int8"),
        filter_fn = lambda m, fqn: isinstance(m, torch.nn.Linear)
        and fqn.startswith(("context_embedder", "token_refiner.", "transformer_blocks."))
        and "adaln_proj" not in fqn,
    )
    return model


def test_the_hosted_dit_runs_in_fp16_end_to_end_where_the_card_has_no_bf16(
    h3i, release, monkeypatch
):
    """Hosted bf16 tensors must follow the fp16 pipeline dtype, or the dtypes mismatch or promote to float32."""
    import numpy as np
    import torch

    pytest.importorskip("torchao")
    root, _ref, te = release
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    monkeypatch.setattr(
        h3i, "load_hosted_prequant_transformer", lambda *a, **k: _hosted_layout_dit(h3i)
    )
    monkeypatch.setattr(h3i, "resolve_dit_scheme", lambda *a, **k: ("int8", "test"))
    hub_files = h3i._hub_files
    monkeypatch.setattr(
        h3i, "_hub_files", lambda repo, patterns, **k: hub_files(str(root), patterns, **k)
    )
    pipe = h3i.load_minimax_h3_image_pipeline(
        "MiniMaxAI/MiniMax-H3-Image",
        device = "cpu",
        dtype = torch.float16,
        text_encoder = te.to(torch.float16),
    )
    seen, refiner, attn_in = [], [], []
    hooks = (
        [
            block.attn.norm_q.register_forward_hook(lambda m, i, o: attn_in.append(o.dtype))
            for block in pipe.transformer.token_refiner.refiner_blocks
        ]
        + [
            block.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
            for block in pipe.transformer.transformer_blocks
        ]
        + [
            block.register_forward_hook(lambda m, i, o: refiner.append(o.dtype))
            for block in pipe.transformer.token_refiner.refiner_blocks
        ]
    )
    try:
        image = pipe(
            prompt = "a cat",
            height = 64,
            width = 64,
            generator = torch.Generator().manual_seed(0),
            min_generation_area = 1024,
        ).images[0]
    finally:
        for hook in hooks:
            hook.remove()
    assert seen and set(seen) == {torch.float16}
    assert refiner and set(refiner) == {torch.float32}
    tr = pipe.transformer
    dense = {n: p.dtype for n, p in tr.named_parameters() if not hasattr(p, "__tensor_flatten__")}
    assert {n: d for n, d in dense.items() if d not in (torch.float16, torch.float32)} == {}
    assert dense["proj_in.weight"] == dense["pdd_proj_out.0.weight"] == torch.float32
    assert dense["transformer_blocks.0.adaln_proj.linear.weight"] == torch.float32
    assert (
        dense["transformer_blocks.0.norm1.weight"]
        == dense["context_embedder.bias"]
        == torch.float16
    )
    assert dense["token_refiner.final_norm.weight"] == torch.float32
    # attention keeps float16 (q / k / v out of a norm), which every attention backend takes
    assert dense["token_refiner.refiner_blocks.0.attn.norm_q.weight"] == torch.float16
    assert set(attn_in) == {torch.float16}
    assert tr.transformer_blocks[0].adaln_proj._unsloth_adaln_out_dtype == torch.float16
    assert tr._unsloth_stream_scale == h3i.FP16_STREAM_SCALE
    assert image.size == (64, 64) and np.isfinite(np.asarray(image, dtype = np.float32)).all()


def test_the_fp16_conditioning_path_computes_past_the_fp16_range(h3i):
    """context_embedder writes past 65504, so the conditioning path must compute in float32."""
    import torch

    pytest.importorskip("torchao")
    model = _hosted_layout_dit(h3i)
    h3i.densify_conditioning_path(model, torch.float16)
    h3i.follow_compute_dtype(model, torch.float16)
    with torch.no_grad():
        model.context_embedder.weight.mul_(4096.0)
    x = torch.randn(1, 7, model.context_embedder.in_features) * 64.0
    with torch.no_grad():
        want = h3i.refined_text(_float32_copy(model), x)
        assert not torch.isfinite(h3i.refined_text(model, x.half())).all()
        h3i.conditioning_computes_in_float32(model)
        got = h3i.refined_text(model, x.half())
    assert got.dtype == torch.float16 and torch.isfinite(got).all()
    assert float((got.float() - want).norm() / want.norm()) < 1e-2


def test_the_fp16_int8_blocks_rescale_in_float32(h3i):
    """torchao casts int32 acc * x_scale to float16 before the weight scale, which overflows on H3 blocks."""
    import torch

    pytest.importorskip("torchao")
    model = _hosted_layout_dit(h3i)
    lin = model.transformer_blocks[0].attn.to_q
    x = torch.randn(4, 9, lin.in_features) * 512.0
    want = x @ lin.weight.dequantize().float().t()
    with torch.no_grad():
        assert not torch.isfinite(lin(x.half())).all()
        assert h3i.int8_blocks_rescale_in_float32(model) == 6 * len(model.transformer_blocks)
        got = lin(x.half())
        same = lin(x.to(torch.bfloat16))
    assert got.dtype == torch.float16 and torch.isfinite(got).all()
    assert float((got.float() - want).norm() / want.norm()) < 2e-2
    assert same.dtype == torch.bfloat16
    assert h3i.int8_blocks_rescale_in_float32(model) == 0


def test_the_fp16_block_stream_runs_rescaled_past_the_fp16_range(h3i):
    """The fp16 stream overflows: rows and block writes scale by 1/4096, norm eps by 1/4096^2."""
    import torch

    pytest.importorskip("torchao")
    model = _hosted_layout_dit(h3i)
    h3i.densify_conditioning_path(model, torch.float16)
    h3i.follow_compute_dtype(model, torch.float16)
    with torch.no_grad():
        model.proj_in.weight.mul_(2.0**18)
    ref = _float32_copy(model)
    h3i.conditioning_computes_in_float32(model)
    h3i.int8_blocks_rescale_in_float32(model)
    h3i.install_h3_image_forward(model)
    rows, text, pos, tok, img, txt, plan = _forward_inputs(h3i, h3i.grid_timesteps()[:6])
    unique, index = plan[0]
    kw = dict(
        hidden_states = rows[None],
        timestep = unique,
        timestep_indices = index,
        token_tags = tok,
        position_ids = pos,
        image_indices = img,
        text_indices = txt,
        pdd_step_index = 0,
        return_dict = False,
    )
    with torch.no_grad():
        want = ref(encoder_hidden_states = text.float(), **kw)[0]
        assert not torch.isfinite(model(encoder_hidden_states = text.half(), **kw)[0]).all()
        assert h3i.stream_runs_rescaled(model) == 2 * len(model.transformer_blocks)
        assert h3i.stream_runs_rescaled(model) == 0
        got = model(encoder_hidden_states = text.half(), **kw)[0]
    assert torch.isfinite(got).all()
    assert float((got.float() - want).norm() / want.norm()) < 2e-2


def test_the_fp16_swiglu_product_runs_rescaled_past_the_fp16_range(h3i):
    """SwiGLU is linear in the value half, projected at 1/256 and undone by the down projection."""
    import torch

    pytest.importorskip("torchao")
    model = _hosted_layout_dit(h3i)
    h3i.densify_conditioning_path(model, torch.float16)
    h3i.follow_compute_dtype(model, torch.float16)
    with torch.no_grad():
        for block in model.transformer_blocks:
            block.norm2.weight.mul_(8192.0)
    ref = _float32_copy(model)
    for fn in (
        h3i.conditioning_computes_in_float32,
        h3i.int8_blocks_rescale_in_float32,
        h3i.stream_runs_rescaled,
        h3i.install_h3_image_forward,
    ):
        fn(model)
    ff = model.transformer_blocks[0].ff
    assert ff.net[0].proj._unsloth_value_half_scale == 1.0 / h3i.FP16_MLP_SCALE
    rows, text, pos, tok, img, txt, plan = _forward_inputs(h3i, h3i.grid_timesteps()[:6])
    unique, index = plan[0]
    kw = dict(
        hidden_states = rows[None],
        timestep = unique,
        timestep_indices = index,
        token_tags = tok,
        position_ids = pos,
        image_indices = img,
        text_indices = txt,
        pdd_step_index = 0,
        return_dict = False,
    )
    with torch.no_grad():
        want = ref(encoder_hidden_states = text.float(), **kw)[0]
        got = model(encoder_hidden_states = text.half(), **kw)[0]
        for block in model.transformer_blocks:
            block.ff.net[0].proj._unsloth_value_half_scale = None
            block.ff.net[2]._unsloth_out_scale = 1.0 / h3i.FP16_STREAM_SCALE
        unscaled = model(encoder_hidden_states = text.half(), **kw)[0]
    assert not torch.isfinite(unscaled).all()
    assert torch.isfinite(got).all()
    assert float((got.float() - want).norm() / want.norm()) < 2e-2


@pytest.mark.parametrize("case", ["stream", "swiglu"])
def test_a_dense_fp16_dit_runs_rescaled_past_the_fp16_range(h3i, case):
    import torch

    from _minimax_h3_image_tiny import TINY_TRANSFORMER_NATIVE

    torch.manual_seed(0)
    model = h3i.transformer_class()(
        **h3i.transformer_config_from_native(TINY_TRANSFORMER_NATIVE)
    ).eval()
    h3i.h3_image_prepare_prequant_model()(
        model,
        {
            "adaln_form": "curve",
            "curve_dim": "8",
            "curve_grid": "17",
            "adaln_out_dtype": "bfloat16",
        },
    )
    keep_fp32 = ("proj_in.", "time_embedder.", "pdd_proj_out.", "norm_out.linear.")
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.normal_(0, 0.05)
            if not (name.startswith(keep_fp32) or ".adaln_proj.linear." in name):
                param.data = param.data.to(torch.float16)
        model.time_embedder.table.normal_(0, 1.0)
        if case == "stream":
            model.proj_in.weight.mul_(2.0**18)
        else:
            for block in model.transformer_blocks:
                block.norm2.weight.mul_(8192.0)
    h3i.follow_compute_dtype(model, torch.float16)
    ref = _float32_copy(model)
    h3i.install_h3_image_forward(ref)
    for fn in (
        h3i.conditioning_computes_in_float32,
        h3i.int8_blocks_rescale_in_float32,
        h3i.stream_runs_rescaled,
        h3i.install_h3_image_forward,
    ):
        fn(model)
    assert h3i._int8_epilogue(model.transformer_blocks[0].ff.net[2])
    rows, text, pos, tok, img, txt, plan = _forward_inputs(h3i, h3i.grid_timesteps()[:6])
    unique, index = plan[0]
    kw = dict(
        hidden_states = rows[None],
        timestep = unique,
        timestep_indices = index,
        token_tags = tok,
        position_ids = pos,
        image_indices = img,
        text_indices = txt,
        pdd_step_index = 0,
        return_dict = False,
    )
    with torch.no_grad():
        want = ref(encoder_hidden_states = text.float(), **kw)[0]
        got = model(encoder_hidden_states = text.half(), **kw)[0]
    assert torch.isfinite(want).all()
    assert torch.isfinite(got).all()
    assert float((got.float() - want).norm() / want.norm()) < 2e-2


def _float32_copy(model):
    import copy

    import torch

    ref = copy.deepcopy(model)
    for module in ref.modules():
        for key, param in list(module.named_parameters(recurse = False)):
            if param.is_floating_point() and not hasattr(param, "__tensor_flatten__"):
                setattr(
                    module, key, torch.nn.Parameter(param.detach().float(), requires_grad = False)
                )
    return ref


def _release_copy(root, dst, with_encoder):
    import shutil
    shutil.copytree(
        root, dst, ignore = None if with_encoder else shutil.ignore_patterns("text_encoder")
    )
    return dst


def _bf16_sized(h3i, monkeypatch, encoder_cls):
    real_gb, real_plan = h3i._module_gb, h3i.plan_placement
    sized = []
    monkeypatch.setattr(
        h3i,
        "_module_gb",
        lambda m: h3i.H3_IMAGE_TE_BF16_GB if isinstance(m, encoder_cls) else real_gb(m),
    )
    monkeypatch.setattr(
        h3i, "plan_placement", lambda **kw: sized.append(kw["te_gb"]) or real_plan(**kw)
    )
    return sized


def test_the_plan_is_redone_when_the_int8_encoder_falls_back_to_bf16(
    h3i, release, tmp_path, monkeypatch
):
    import copy

    root, _ref, te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    monkeypatch.setattr(
        h3i, "load_h3_image_text_encoder", lambda scheme, **kw: (copy.deepcopy(te), None)
    )
    sized = _bf16_sized(h3i, monkeypatch, type(te))
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert sized == [h3i.H3_IMAGE_TE_INT8_GB, h3i.H3_IMAGE_TE_BF16_GB]
    assert pipe._unsloth_h3_plan.te_gb == h3i.H3_IMAGE_TE_BF16_GB
    assert "planned again" in pipe._unsloth_h3_plan.reasons[0]
    pipe.release()


def _no_hosted_int8(monkeypatch):
    """A bf16 from_pretrained is recorded here and never allocated."""
    import transformers
    from core.inference import video_minimax_h3_te

    monkeypatch.setattr(video_minimax_h3_te, "load_h3_quantized_text_encoder", lambda *a, **k: None)
    calls = []

    def _record(*a, **k):
        calls.append(a)
        raise AssertionError("the bf16 encoder was materialised")

    monkeypatch.setattr(transformers.Qwen3VLForConditionalGeneration, "from_pretrained", _record)
    return calls


def test_the_bf16_fallback_is_refused_before_it_allocates_when_the_host_cannot_hold_it(
    h3i, release, tmp_path, monkeypatch
):
    root, _ref, _te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    calls = _no_hosted_int8(monkeypatch)
    # Room for the 27.2 GB int8 encoder, not for the 66.7 GB bf16 one.
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "40")
    with pytest.raises(RuntimeError, match = "free system memory"):
        h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert calls == []


def test_a_local_dense_encoder_is_refused_before_it_allocates_when_the_host_cannot_hold_it(
    h3i, release, tmp_path, monkeypatch
):
    import transformers

    root, _ref, _te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    folder = rel / "text_encoder"
    folder.mkdir(exist_ok = True)
    (folder / "config.json").write_text("{}")
    with open(folder / "model.safetensors", "wb") as f:  # sparse: 66 GB on paper, no disk used
        extend_sparse(f, 66 * 10**9)
    calls = []
    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration,
        "from_pretrained",
        lambda *a, **k: calls.append(a),
    )
    monkeypatch.setenv(h3i.HOST_BUDGET_ENV, "40")
    with pytest.raises(RuntimeError, match = "free system memory"):
        h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert calls == []


def test_the_per_prompt_encoder_refuses_the_bf16_fallback_before_it_allocates(h3i, monkeypatch):
    calls = _no_hosted_int8(monkeypatch)

    def refuse():
        raise RuntimeError("refused")

    with pytest.raises(RuntimeError, match = "refused"):
        h3i.load_h3_image_text_encoder(
            "int8",
            dtype = None,
            text_encoder_repo = "x/y",
            hf_token = None,
            cache_dir = None,
            local_files_only = True,
            fallback_check = refuse,
        )
    assert calls == []


def test_a_streamed_dit_is_placed_before_the_encoder_is_materialised(
    h3i, release, tmp_path, monkeypatch
):
    import copy

    root, _ref, te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    real_plan = h3i.plan_placement

    def stream(**kw):
        plan = real_plan(**kw)
        plan.placement, plan.dit_resident_blocks = h3i.PLACE_STREAM, 1
        return plan

    seen = []

    def load_te(scheme, **kw):
        blocks = pipe_blocks[0]
        seen.append([bool(b._forward_pre_hooks) for b in blocks])
        return copy.deepcopy(te), "int8"

    pipe_blocks = []
    real_place = h3i._place_streamed_dit

    def place(transformer, *a, **k):
        pipe_blocks.append(transformer.transformer_blocks)
        return real_place(transformer, *a, **k)

    monkeypatch.setattr(h3i, "plan_placement", stream)
    monkeypatch.setattr(h3i, "_place_streamed_dit", place)
    monkeypatch.setattr(h3i, "load_h3_image_text_encoder", load_te)
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert len(pipe_blocks) == 1 and seen and seen[0][0] is False and all(seen[0][1:])
    assert [getattr(x, "_unsloth_role", None) for x in pipe._unsloth_h3_streamers].count(
        "transformer"
    ) == 1
    pipe.release()


def test_the_plan_is_redone_for_a_local_text_encoder_folder(h3i, release, tmp_path, monkeypatch):
    import transformers

    root, _ref, te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    te.save_pretrained(str(rel / "text_encoder"))
    sized = _bf16_sized(h3i, monkeypatch, transformers.Qwen3VLForConditionalGeneration)
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert sized == [h3i.H3_IMAGE_TE_INT8_GB, h3i.H3_IMAGE_TE_BF16_GB]
    assert pipe._unsloth_h3_plan.te_gb == h3i.H3_IMAGE_TE_BF16_GB
    pipe.release()


def test_replanning_moves_to_a_tier_that_fits_and_refuses_when_none_does(h3i, monkeypatch):
    args = {
        "vram_gb": 95.0,
        "host_gb": 177.0,
        "dit_gb": 21.9,
        "width": 2048,
        "height": 2048,
        "forced": None,
    }
    plan = h3i.plan_placement(te_gb = h3i.H3_IMAGE_TE_INT8_GB, **args)
    assert plan.placement == h3i.PLACE_RESIDENT
    again = h3i.replan_for_encoder(plan, h3i.H3_IMAGE_TE_BF16_GB, args)
    assert again.placement == h3i.PLACE_DIT_RESIDENT and again.te_gb == h3i.H3_IMAGE_TE_BF16_GB
    assert h3i.replan_for_encoder(plan, h3i.H3_IMAGE_TE_INT8_GB + 0.5, args) is plan
    # 8 GB: the int8 encoder's parked stream layout fits, the bf16 one's layer window does not
    small = dict(args, vram_gb = 8.0)
    with pytest.raises(RuntimeError, match = "free GPU memory|no placement fits"):
        h3i.replan_for_encoder(
            h3i.plan_placement(te_gb = 27.2, **small), h3i.H3_IMAGE_TE_BF16_GB, small
        )
    # The measured working set floors the stream tier near 4.5 GB; with it off, near 7.2 GB.
    with pytest.raises(RuntimeError, match = "free GPU memory"):
        h3i.plan_placement(te_gb = 27.2, **dict(args, vram_gb = 4.0))
    monkeypatch.setenv(h3i.MEASURED_WORKING_SET_ENV, "0")
    with pytest.raises(RuntimeError, match = "free GPU memory"):
        h3i.plan_placement(te_gb = 27.2, **dict(args, vram_gb = 6.0))


def test_the_per_prompt_encoder_refuses_a_bf16_fallback(h3i, release, tmp_path, monkeypatch):
    import copy

    root, _ref, te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    real_plan = h3i.plan_placement

    def low_host(**kw):
        plan = real_plan(**kw)
        plan.te_kept_on_host = False  # the low-host tier: the encoder loads for each prompt
        return plan

    monkeypatch.setattr(h3i, "plan_placement", low_host)
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert pipe.text_encoder is None and pipe._unsloth_h3_te_loader is not None
    monkeypatch.setattr(
        h3i, "load_h3_image_text_encoder", lambda scheme, **kw: (copy.deepcopy(te), None)
    )
    with pytest.raises(RuntimeError, match = "bf16 encoder it would fall back to"):
        pipe._unsloth_h3_te_loader()
    pipe.release()


def _cached_pipe(h3i, release):
    from core.inference import diffusion_prompt_cache as prompt_cache

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    assert prompt_cache.install(p, identity = {"family": "minimax-h3-image"})
    return p, prompt_cache.cache_for(p)


def _latents(
    p,
    prompt,
    seed,
    image = None,
):
    import torch
    out = p(
        prompt = prompt,
        image = image,
        height = 256,
        width = 256,
        generator = torch.Generator("cpu").manual_seed(seed),
        output_type = "latent",
    )
    return out.images[0]


def test_a_repeated_prompt_reuses_the_conditioning_bitwise(h3i, release, monkeypatch):
    import torch

    p, cache = _cached_pipe(h3i, release)
    calls = []
    real = h3i.qwen3vl_hidden_state
    monkeypatch.setattr(
        h3i, "qwen3vl_hidden_state", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    first = _latents(p, "a red bicycle", 5)
    hit = _latents(p, "a red bicycle", 5)
    assert (
        len(calls) == 1 and cache.stats["hits"] == 1 and p._unsloth_h3_last_stats["encode_cached"]
    )
    assert torch.equal(first, hit)
    _latents(p, "a blue bicycle", 5)
    assert len(calls) == 2 and not p._unsloth_h3_last_stats["encode_cached"]
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE", "0")
    from core.inference import diffusion_prompt_cache as prompt_cache

    q = h3i.load_minimax_h3_image_pipeline(str(release[0]), device = "cpu", text_encoder = release[2])
    assert not prompt_cache.install(q, identity = {"family": "minimax-h3-image"})
    assert torch.equal(_latents(q, "a red bicycle", 5), first)


def test_the_conditioning_cache_keys_on_the_reference_pixels(h3i, release, monkeypatch):
    from PIL import Image

    p, cache = _cached_pipe(h3i, release)
    seen = []
    real = h3i.qwen3vl_hidden_state
    monkeypatch.setattr(
        h3i, "qwen3vl_hidden_state", lambda *a, **k: seen.append(1) or real(*a, **k)
    )
    if p.processor is None:
        pytest.skip("tiny release has no processor")
    red = Image.new("RGB", (128, 128), (200, 10, 10))
    blue = Image.new("RGB", (128, 128), (10, 10, 200))
    _latents(p, "<Picture 1> at night", 1, image = [red])
    _latents(p, "<Picture 1> at night", 2, image = [red.copy()])
    assert len(seen) == 1 and cache.stats["hits"] == 1
    _latents(p, "<Picture 1> at night", 1, image = [blue])
    assert len(seen) == 2


def test_a_repeated_reference_samples_the_cached_posterior_bitwise(h3i, release, monkeypatch):
    """Only the posterior sample draws from the generator, so a cached encode must match bit for bit."""
    import numpy as np
    import torch
    from PIL import Image

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    if p.processor is None:
        pytest.skip("tiny release has no processor")
    calls = []
    real = p.vae.encode
    monkeypatch.setattr(p.vae, "encode", lambda *a, **k: calls.append(1) or real(*a, **k))
    pic = Image.fromarray((np.random.RandomState(3).rand(128, 160, 3) * 255).astype("uint8"))
    first = _latents(p, "<Picture 1> at night", 1, image = [pic])
    second = _latents(p, "<Picture 1> at dawn", 2, image = [pic.copy()])
    assert len(calls) == 1 and p._unsloth_h3_last_stats["reference_cached"] == 1
    _latents(p, "<Picture 1> at dawn", 2, image = [pic.transpose(Image.FLIP_LEFT_RIGHT)])
    assert len(calls) == 2 and p._unsloth_h3_last_stats["reference_cached"] == 0
    monkeypatch.setenv(h3i.REF_CACHE_ENV, "0")
    assert torch.equal(_latents(p, "<Picture 1> at night", 1, image = [pic]), first)
    assert torch.equal(_latents(p, "<Picture 1> at dawn", 2, image = [pic]), second)
    assert len(calls) == 4
    p.release()
    assert not p._unsloth_h3_ref_posteriors


def test_every_backend_loader_installs_the_prompt_cache():
    import ast

    path = _BACKEND / "core" / "inference" / "diffusion.py"
    src = path.read_text(encoding = "utf-8")
    loaders = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = {ast.unparse(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)}
        if "_LoadState" in calls:
            loaders.append(node.name)
            assert (
                "prompt_cache.install" in calls
            ), f"{node.name} commits a load without the prompt cache"
    assert {"load_pipeline", "_load_h3_image_locked"} <= set(loaders), loaders


def test_a_declared_int8_attention_maps_to_sage():
    from core.inference import diffusion_attention as da

    assert da.checkpoint_attention_backend("int8") == "sage"
    assert da.checkpoint_attention_backend(" INT8 ") == "sage"
    assert da.checkpoint_attention_backend("fp4") is None
    assert da.checkpoint_attention_backend(None) is None


def test_int8_attention_follows_the_checkpoint_and_the_switch(h3i, monkeypatch):
    import types

    t = types.SimpleNamespace()
    monkeypatch.delenv(h3i.INT8_ATTENTION_ENV, raising = False)
    assert h3i.checkpoint_attention_wanted(t, "int8") == "sage"
    assert h3i.checkpoint_attention_wanted(t, "fp8") is None
    assert h3i.checkpoint_attention_wanted(t, None) is None
    setattr(t, h3i.CHECKPOINT_ATTENTION_ATTR, "int8")
    assert h3i.checkpoint_attention_wanted(t, "fp8") == "sage"
    monkeypatch.setenv(h3i.INT8_ATTENTION_ENV, "0")
    assert h3i.checkpoint_attention_wanted(t, "int8") is None
    monkeypatch.setenv(h3i.INT8_ATTENTION_ENV, "1")
    assert h3i.checkpoint_attention_wanted(types.SimpleNamespace(), None) == "sage"


def test_int8_attention_engages_on_the_blocks_only_and_comes_off(h3i, release, monkeypatch):
    from core.inference import diffusion_attention as da

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    mods = h3i._attention_processors(p.transformer)
    blocks = {id(m) for b in p.transformer.transformer_blocks for m in b.modules()}
    before = {id(m): m.processor._attention_backend for m in mods}

    def fake_apply(
        pipe,
        backend,
        logger = None,
        target = None,
    ):
        for m in h3i._attention_processors(pipe.transformer):
            m.processor._attention_backend = backend
        return backend

    monkeypatch.setattr(da, "apply_attention_backend", fake_apply)
    assert h3i.install_checkpoint_attention(p, "cuda", scheme = "int8") == "sage"
    for m in mods:
        want = "sage" if id(m) in blocks else before[id(m)]
        assert m.processor._attention_backend == want
    assert any(id(m) not in blocks for m in mods)
    assert h3i.install_checkpoint_attention(p, "cuda", scheme = "int8") is None
    assert h3i.remove_checkpoint_attention(p) == len(mods)
    assert {id(m): m.processor._attention_backend for m in mods} == before
    monkeypatch.setattr(
        da, "apply_attention_backend", lambda *a, **k: fake_apply(a[0], None) and None
    )
    assert h3i.install_checkpoint_attention(p, "cuda", scheme = "int8") is None
    assert {id(m): m.processor._attention_backend for m in mods} == before
    assert h3i.install_checkpoint_attention(p, "cpu", scheme = "int8") is None


def test_an_explicit_attention_pick_beats_the_checkpoint_and_its_races(h3i, release, monkeypatch):
    from core.inference import diffusion_attention as da

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    mods = h3i._attention_processors(p.transformer)
    blocks = {id(m) for b in p.transformer.transformer_blocks for m in b.modules()}
    before = {id(m): m.processor._attention_backend for m in mods}
    applied: list = []

    def fake_apply(
        pipe,
        backend,
        logger = None,
        target = None,
        requested = None,
    ):
        applied.append(requested)
        for m in h3i._attention_processors(pipe.transformer):
            m.processor._attention_backend = backend
        return backend

    raced: list = []

    def no_race(*a, **k):
        raise AssertionError("an explicit sage pick was raced against native")

    def kernel_race(transformer, block_modules, saved, dev, dtype, sage, forced, log, **k):
        raced.append((sage, forced))
        return 0, None

    monkeypatch.setattr(da, "apply_attention_backend", fake_apply)
    monkeypatch.setattr(h3i, "race_checkpoint_attention", no_race)
    monkeypatch.setattr(h3i, "_race_int8_kernel", kernel_race)
    # fp8 declares no attention: the pick alone engages it
    assert (
        h3i.install_checkpoint_attention(p, "cuda", scheme = "fp8", attention_backend = "sage")
        == "sage"
    )
    assert applied == ["sage"] and raced == [(True, True)]
    routed = da.attention_census(p)
    assert routed.get("sage") == sum(1 for m in mods if id(m) in blocks) > 0
    entry = da.attention_resolved_entry("sage", "sage", p)
    assert entry[1] == "sage" and len(entry) == 3
    assert h3i.remove_checkpoint_attention(p) == len(mods)
    assert {id(m): m.processor._attention_backend for m in mods} == before
    assert (
        h3i.install_checkpoint_attention(p, "cuda", scheme = "int8", attention_backend = "native")
        is None
    )
    assert {id(m): m.processor._attention_backend for m in mods} == before
    assert (
        h3i.explicit_attention_pick("auto") is None
        and h3i.explicit_attention_pick("unsloth_int8") is None
    )


def test_h3_image_load_passes_the_pick_and_reports_it():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "core" / "inference" / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    body = src[src.index("    def _load_h3_image_locked(") :]
    body = body[: body.index("\n    def ", 10)]
    assert "attention_backend = attention_backend," in body
    assert '"attention_backend": attention_resolved_entry(' in body
    assert "annotate_attention_resolved(resolved, pipe)" in body


def test_int8_attention_stays_off_where_it_loses_the_race(h3i, release, monkeypatch):
    from core.inference import diffusion_attention as da

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    mods = h3i._attention_processors(p.transformer)
    before = {id(m): m.processor._attention_backend for m in mods}

    def fake_apply(
        pipe,
        backend,
        logger = None,
        target = None,
    ):
        for m in h3i._attention_processors(pipe.transformer):
            m.processor._attention_backend = backend
        return backend

    monkeypatch.setattr(da, "apply_attention_backend", fake_apply)
    raced = []
    monkeypatch.setattr(
        h3i,
        "race_checkpoint_attention",
        lambda *a, **k: raced.append(1)
        or {"keep": False, "ms": [1.0, 1.2], "native": "_native_flash"},
    )
    monkeypatch.delenv(h3i.INT8_ATTENTION_ENV, raising = False)
    assert h3i.install_checkpoint_attention(p, "cuda", scheme = "int8") is None
    assert raced and {id(m): m.processor._attention_backend for m in mods} == before
    monkeypatch.setenv(h3i.INT8_ATTENTION_ENV, "1")
    raced.clear()
    assert h3i.install_checkpoint_attention(p, "cuda", scheme = "int8") == "sage"
    assert not raced
    assert h3i.remove_checkpoint_attention(p) == len(mods)


def test_int8_kernel_takes_the_blocks_only_from_the_backend_it_beats(h3i, release, monkeypatch):
    """The int8 block race also decides SageAttention."""
    from core.inference import diffusion_attention as da
    from core.inference import diffusion_int8_attention as int8

    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    mods = h3i._attention_processors(p.transformer)
    blocks = {id(m) for b in p.transformer.transformer_blocks for m in b.modules()}
    before = {id(m): m.processor._attention_backend for m in mods}
    world = {"sage": True, "keep": True, "kernel": 0}
    seen: list = []

    def fake_apply(
        pipe,
        backend,
        logger = None,
        target = None,
    ):
        if not world["sage"]:
            return None
        for m in h3i._attention_processors(pipe.transformer):
            m.processor._attention_backend = backend
        return backend

    def fake_kernel(transformer, block_modules, saved, dev, dtype, sage, forced, log):
        seen.append({"sage": sage, "forced": forced, "blocks": {id(m) for m in block_modules}})
        race = (
            {"keep": world["keep"], "ms": [1.0, 1.2], "native": "_native_flash"}
            if sage is None
            else None
        )
        return (world["kernel"] and len(block_modules)), race

    monkeypatch.setattr(da, "apply_attention_backend", fake_apply)
    monkeypatch.setattr(
        h3i,
        "race_checkpoint_attention",
        lambda *a, **k: {"keep": world["keep"], "ms": [1.0, 1.2], "native": "_native_flash"},
    )
    monkeypatch.setattr(h3i, "_race_int8_kernel", fake_kernel)
    removed: list = []
    monkeypatch.setattr(int8, "remove_int8_attention", lambda t: removed.append(t) or 0)
    monkeypatch.delenv(h3i.INT8_ATTENTION_ENV, raising = False)

    def backends():
        return {id(m): m.processor._attention_backend for m in mods}

    def install():
        seen.clear()
        return h3i.install_checkpoint_attention(p, "cuda", scheme = "int8")

    for sage, keep, incumbent_is_sage in (
        (True, True, None),
        (True, False, None),
        (False, True, False),
    ):
        world.update(sage = sage, keep = keep, kernel = 1)
        assert install() == int8.BACKEND
        assert seen == [
            {"sage": incumbent_is_sage, "forced": False, "blocks": blocks & set(before)}
        ]
        assert backends() == before
        assert install() is None and not seen
        assert h3i.remove_checkpoint_attention(p) == len(mods) and removed.pop() is p.transformer
        assert backends() == before
    world.update(sage = True, keep = True, kernel = 0)
    assert install() == "sage" and seen[0]["sage"] is None
    assert all((m.processor._attention_backend == "sage") == (id(m) in blocks) for m in mods)
    assert h3i.remove_checkpoint_attention(p) == len(mods)
    for sage, keep in ((True, False), (False, True)):
        world.update(sage = sage, keep = keep)
        assert install() is None and not seen[0]["sage"]
        assert backends() == before and not getattr(p, h3i.ATTENTION_SAVED_ATTR, None)
    world.update(sage = True, keep = False)
    monkeypatch.setenv(h3i.INT8_ATTENTION_ENV, "1")
    assert install() == "sage" and seen == [
        {"sage": True, "forced": True, "blocks": blocks & set(before)}
    ]
    assert h3i.remove_checkpoint_attention(p) == len(mods)


def test_hosted_metadata_attention_is_recorded(h3i):
    import types

    t = types.SimpleNamespace()
    h3i.h3_image_prepare_prequant_model()(t, {"attention": "INT8"})
    assert getattr(t, h3i.CHECKPOINT_ATTENTION_ATTR) == "int8"


def test_a_hub_snapshot_never_loads_the_bundled_encoder_or_the_converted_copy(
    h3i, release, tmp_path, monkeypatch
):
    import copy

    import transformers

    root, _ref, te = release
    snap = _release_copy(root, tmp_path / "snap", with_encoder = False)
    te.save_pretrained(str(snap / "text_encoder"))
    fetched = []
    monkeypatch.setattr(
        h3i, "_hub_files", lambda repo, patterns, **kw: fetched.extend(patterns) or snap
    )
    loaded = []
    monkeypatch.setattr(
        h3i,
        "load_h3_image_text_encoder",
        lambda scheme, **kw: loaded.append(scheme) or (copy.deepcopy(te), scheme),
    )

    def _no_local_encoder(*a, **k):
        raise AssertionError(f"the bundled encoder was loaded: {a}")

    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration, "from_pretrained", _no_local_encoder
    )
    pipe = h3i.load_minimax_h3_image_pipeline(
        h3i.H3_IMAGE_BASE_REPO, device = "cpu", text_encoder_quant = "int8"
    )
    assert pipe._unsloth_h3_report.te_scheme == "int8"
    assert loaded in ([], ["int8"])
    assert not [p for p in fetched if "text_encoder" in p or "_diffusers" in p]
    assert "transformer/*" in fetched
    pipe.release()


def test_a_local_folder_still_brings_its_own_encoder(h3i, release, tmp_path, monkeypatch):
    import transformers

    root, _ref, te = release
    rel = _release_copy(root, tmp_path / "rel", with_encoder = False)
    te.save_pretrained(str(rel / "text_encoder"))
    monkeypatch.setattr(
        h3i,
        "load_h3_image_text_encoder",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("the hosted encoder was fetched")),
    )
    sized = _bf16_sized(h3i, monkeypatch, transformers.Qwen3VLForConditionalGeneration)
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert pipe._unsloth_h3_report.te_scheme is None
    assert sized[-1] == h3i.H3_IMAGE_TE_BF16_GB
    pipe.release()


@pytest.mark.parametrize(
    "native, converted, reads_native",
    [(True, True, True), (True, False, True), (False, True, False), (False, False, True)],
)
def test_the_native_layout_wins_when_both_are_present(
    h3i, tmp_path, native, converted, reads_native
):
    for name, present in (("transformer", native), ("transformer_diffusers", converted)):
        if present:
            (tmp_path / name).mkdir()
            (tmp_path / name / "config.json").write_text("{}")
    assert h3i._native_layout(tmp_path, "transformer", "transformer_diffusers") is reads_native


@pytest.mark.parametrize(
    "request_value, scheme",
    [
        (None, "int8"),
        ("", "int8"),
        ("auto", "int8"),
        ("int8", "int8"),
        ("none", None),
        ("Off", None),
        ("bf16", None),
    ],
)
def test_the_encoder_scheme_follows_the_raw_request(h3i, request_value, scheme):
    assert h3i.h3_image_te_scheme(request_value) == scheme


def test_explicit_dit_schemes_are_honored_or_refused(h3i, monkeypatch):
    import torch

    from core.inference import diffusion_precision

    monkeypatch.setattr(diffusion_precision, "torchao_quantize_importable", lambda: True)
    assert h3i.explicit_scheme_refusal("int8", "cpu") is None
    assert h3i.explicit_scheme_refusal("fp8", "cpu") is None
    assert "not nvfp4" in h3i.explicit_scheme_refusal("nvfp4", "cpu")
    assert "not mxfp8" in h3i.explicit_scheme_refusal("mxfp8", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: (8, 0))
    assert "8.9 or newer" in h3i.explicit_scheme_refusal("fp8", "cuda")
    assert h3i.explicit_scheme_refusal("int8", "cuda") is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev = None: (8, 9))
    assert h3i.explicit_scheme_refusal("fp8", "cuda") is None


@pytest.mark.parametrize("cap", [(9, 4), (9, 5)])
def test_rocm_mi300_class_keeps_explicit_fp8(h3i, monkeypatch, cap):
    import torch
    import core._torchao_stub as stub
    from core.inference import diffusion_precision as dp

    monkeypatch.setattr(dp, "torchao_quantize_importable", lambda: True)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _fake_card(monkeypatch, cap)

    assert h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = 64.0)[0] == "fp8"
    assert h3i.explicit_scheme_refusal("fp8", "cuda") is None


def test_the_plan_scheme_plans_the_whole_card(h3i, monkeypatch):
    """The load evicts chat first, so the plan uses the whole card."""
    import torch

    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    seen = []
    monkeypatch.setattr(h3i, "device_budgets", lambda dev: (20.0, 500.0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev = None: (20e9, 80e9))
    monkeypatch.setattr(
        h3i,
        "resolve_dit_scheme",
        lambda req, *, device, vram_gb, **kw: seen.append(vram_gb) or (None, "x"),
    )
    assert h3i.planned_dit_scheme(None, "cuda") is None
    monkeypatch.setenv(h3i.VRAM_BUDGET_ENV, "24")
    monkeypatch.setattr(h3i, "device_budgets", lambda dev: (24.0, 500.0))
    h3i.planned_dit_scheme(None, "cuda")
    assert seen == [pytest.approx(80.0), pytest.approx(24.0)]


@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_the_preflight_passes_explicit_h3_schemes_without_a_compile(h3i, monkeypatch, scheme):
    """int8 / fp8 bypass the torchao compile gate."""
    from core.inference import diffusion as dmod
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.diffusion_families import detect_family_for_pick

    from core.inference import diffusion_precision

    fam = detect_family_for_pick("MiniMaxAI/MiniMax-H3-Image", None, None)
    monkeypatch.setattr(dmod, "compile_eligible", lambda target, **kw: False)
    monkeypatch.setattr(diffusion_precision, "torchao_quantize_importable", lambda: True)
    backend = dmod.DiffusionBackend()
    import dataclasses

    target = dataclasses.replace(resolve_diffusion_device_target(), device = "cpu")
    kwargs = {"model_kind": "pipeline", "te_mode": None, "memory_mode": None, "cpu_offload": False}
    backend._assert_precision_for_target(fam, target, pinned = scheme, **kwargs)
    with pytest.raises(RuntimeError, match = "MiniMax-H3-Image runs int8 or fp8"):
        backend._assert_precision_for_target(fam, target, pinned = "mxfp8", **kwargs)


@pytest.mark.parametrize("scheme", ["int8", "fp8"])
def test_an_explicit_scheme_without_torchao_is_refused_not_run_as_bf16(h3i, monkeypatch, scheme):
    import dataclasses

    from core.inference import diffusion as dmod
    from core.inference import diffusion_precision
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.diffusion_families import detect_family_for_pick

    monkeypatch.setattr(diffusion_precision, "torchao_quantize_importable", lambda: False)
    assert "torchao is not importable" in h3i.explicit_scheme_refusal(scheme, "cpu")
    fam = detect_family_for_pick("MiniMaxAI/MiniMax-H3-Image", None, None)
    target = dataclasses.replace(resolve_diffusion_device_target(), device = "cpu")
    with pytest.raises(RuntimeError, match = "torchao is not importable"):
        dmod.DiffusionBackend()._assert_precision_for_target(
            fam,
            target,
            model_kind = "pipeline",
            pinned = scheme,
            te_mode = None,
            memory_mode = None,
            cpu_offload = False,
        )


def test_a_dit_scheme_the_plan_cannot_settle_marks_the_plan_partial(h3i, monkeypatch):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_families import detect_family_for_pick

    def _broken(*a, **k):
        raise RuntimeError("no device answer")

    monkeypatch.setattr(h3i, "planned_dit_scheme", _broken)
    fam = detect_family_for_pick("MiniMaxAI/MiniMax-H3-Image", None, None)
    failures = []
    assert dmod.DiffusionBackend()._h3_image_planned_dit_scheme(fam, None, None, failures) is None
    assert [str(e) for e in failures] == ["no device answer"]
    monkeypatch.setattr(h3i, "planned_dit_scheme", lambda *a, **k: "int8")
    failures.clear()
    assert dmod.DiffusionBackend()._h3_image_planned_dit_scheme(fam, None, None, failures) == "int8"
    assert failures == []


def test_the_request_ceiling_admits_every_family_side(h3i):
    from pydantic import ValidationError

    from core.inference.diffusion_conditioning import MAX_REQUEST_SIDE
    from core.inference.diffusion_families import _FAMILIES
    from models.inference import DiffusionGenerateRequest

    assert MAX_REQUEST_SIDE == max(int(f.max_output_side) for f in _FAMILIES)
    for width, height in h3i.H3_IMAGE_16MP_SIZES:
        DiffusionGenerateRequest(prompt = "x", width = width, height = height)
    with pytest.raises(ValidationError):
        DiffusionGenerateRequest(prompt = "x", width = MAX_REQUEST_SIDE + 16, height = 1024)


@pytest.mark.parametrize("cap", [(11, 5), (12, 0), (11, 0), (10, 3)])
def test_rocm_explicit_fp8_is_refused_and_downgraded(h3i, monkeypatch, cap):
    """ROCm gfx versions show as capability >= 8.9, so the ROCm check must refuse fp8 first."""
    import torch
    import core._torchao_stub as stub
    from core.inference import diffusion_precision as dp

    monkeypatch.setattr(dp, "torchao_quantize_importable", lambda: True)
    monkeypatch.setattr(stub, "torch_is_rocm", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _fake_card(monkeypatch, cap)

    scheme, reason = h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = 64.0)
    assert scheme == "int8" and "rocm" in reason.lower()

    refusal = h3i.explicit_scheme_refusal("fp8", "cuda")
    assert refusal is not None and "rocm" in refusal.lower()

    monkeypatch.setattr(stub, "torch_is_rocm", lambda: False)
    assert h3i.resolve_dit_scheme("fp8", device = "cuda", vram_gb = 64.0)[0] == "fp8"
    assert h3i.explicit_scheme_refusal("fp8", "cuda") is None
