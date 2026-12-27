# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import logging
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from safetensors.torch import save_file

from core.inference import diffusion as diff
from core.inference import diffusion_cfg_batch as cfg_batch
from core.inference import diffusion_lora as dl
from core.inference import diffusion_lora_files as dlf
from core.inference import diffusion_lora_memory, diffusion_lora_placement
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as prefetch

LOG = logging.getLogger("test")
PRICE = getattr(diffusion_lora_memory, "price_kept_lora", None)
LAYERS = {
    "flux.1": (
        "x_embedder",
        "transformer_blocks.0.attn.to_q",
        "single_transformer_blocks.3.proj_mlp",
    ),
    "z-image": ("cap_embedder.1", "layers.0.attention.to_q", "layers.4.attention.to_k"),
    "flux.2-klein": (
        "x_embedder",
        "transformer_blocks.0.attn.to_q",
        "single_transformer_blocks.3.attn.to_out",
    ),
    "krea-2": ("img_in", "transformer_blocks.0.attn.to_q", "transformer_blocks.4.ff.up"),
}


def _vae():
    return diffusers.AutoencoderKL(
        block_out_channels = (32, 32), latent_channels = 4, layers_per_block = 1
    )


def _encoder():
    config = transformers.T5Config(
        vocab_size = 500, d_model = 256, d_ff = 1024, d_kv = 64, num_layers = 4, num_heads = 4
    )
    return transformers.T5EncoderModel(config).eval()


def _pipe(family):
    torch.manual_seed(0)
    common = dict(scheduler = diffusers.FlowMatchEulerDiscreteScheduler(), vae = _vae())
    if family == "flux.1":
        dit = diffusers.FluxTransformer2DModel(
            patch_size = 1,
            in_channels = 4,
            num_layers = 2,
            num_single_layers = 4,
            attention_head_dim = 64,
            num_attention_heads = 4,
            joint_attention_dim = 256,
            pooled_projection_dim = 64,
            axes_dims_rope = [16, 24, 24],
        ).eval()
        return diffusers.FluxPipeline(
            **common,
            text_encoder = None,
            tokenizer = None,
            text_encoder_2 = _encoder(),
            tokenizer_2 = None,
            transformer = dit,
        )
    if family == "flux.2-klein":
        dit = diffusers.Flux2Transformer2DModel(
            in_channels = 4,
            num_layers = 2,
            num_single_layers = 4,
            attention_head_dim = 64,
            num_attention_heads = 4,
            joint_attention_dim = 256,
            timestep_guidance_channels = 64,
            axes_dims_rope = (16, 16, 16, 16),
            guidance_embeds = False,
        ).eval()
        return diffusers.Flux2KleinPipeline(
            **common, text_encoder = _encoder(), tokenizer = None, transformer = dit
        )
    if family == "krea-2":
        dit = diffusers.Krea2Transformer2DModel(
            in_channels = 16,
            num_layers = 8,
            attention_head_dim = 64,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            intermediate_size = 512,
            timestep_embed_dim = 64,
            text_hidden_dim = 64,
            num_text_layers = 2,
            text_num_attention_heads = 2,
            text_num_key_value_heads = 2,
            text_intermediate_size = 128,
            num_layerwise_text_blocks = 1,
            num_refiner_text_blocks = 1,
            axes_dims_rope = (16, 24, 24),
        ).eval()
        common["vae"] = diffusers.AutoencoderKLQwenImage(
            base_dim = 8,
            z_dim = 4,
            dim_mult = [1, 1],
            num_res_blocks = 1,
            temperal_downsample = [False],
        )
        return diffusers.Krea2Pipeline(
            **common,
            text_encoder = _encoder(),
            tokenizer = None,
            transformer = dit,
            text_encoder_select_layers = [0, 1],
        )
    dit = diffusers.ZImageTransformer2DModel(
        in_channels = 16,
        dim = 240,
        n_layers = 5,
        n_refiner_layers = 1,
        n_heads = 2,
        n_kv_heads = 2,
        cap_feat_dim = 256,
        axes_dims = [40, 40, 40],
        axes_lens = [512, 64, 64],
    ).eval()
    return diffusers.ZImagePipeline(
        **common, text_encoder = _encoder(), tokenizer = None, transformer = dit
    )


def _krea_step(latents, text, t):
    ids = torch.zeros(text.shape[1] + latents.shape[1], 3)
    ids[text.shape[1] :, 1] = torch.arange(latents.shape[1])
    return dict(
        hidden_states = latents,
        encoder_hidden_states = text,
        timestep = torch.tensor([t]),
        position_ids = ids,
    )


def _run(dit, family):
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator = g)  # noqa: E731
    if family == "flux.1":
        inputs = dict(
            hidden_states = r(1, 16, 4),
            encoder_hidden_states = r(1, 6, 256),
            pooled_projections = r(1, 64),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(16, 3),
            txt_ids = torch.zeros(6, 3),
        )
    elif family == "flux.2-klein":
        inputs = dict(
            hidden_states = r(1, 16, 4),
            encoder_hidden_states = r(1, 6, 256),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(1, 16, 4),
            txt_ids = torch.zeros(1, 6, 4),
        )
    elif family == "krea-2":
        inputs = _krea_step(r(1, 16, 16), r(1, 6, 2, 64), 0.5)
    else:
        inputs = dict(x = [r(16, 1, 8, 8)], t = torch.tensor([0.5]), cap_feats = [r(5, 256)])
    with torch.no_grad():
        out = dit(**inputs, return_dict = False)[0]
    return (out[0] if isinstance(out, list) else out).clone()


def _file(
    dit,
    family,
    path,
    seed,
    dora = False,
):
    g = torch.Generator().manual_seed(seed)
    state = {}
    for name in LAYERS[family]:
        layer = dit.get_submodule(name)
        state[f"transformer.{name}.lora_A.weight"] = (
            torch.randn(4, layer.in_features, generator = g) * 0.1
        )
        state[f"transformer.{name}.lora_B.weight"] = (
            torch.randn(layer.out_features, 4, generator = g) * 0.1
        )
        if dora:
            state[f"transformer.{name}.lora_magnitude_vector"] = (
                layer.weight.detach().norm(dim = 1) * 1.1
            )
    save_file({k: v.contiguous() for k, v in state.items()}, path)


def _forward_takes(
    monkeypatch,
    mib,
    seen = lambda _modules: None,
):
    def price(_pipe, modules, **_):
        seen(modules)
        return diffusion_lora_memory.LoraPricing((), 0, False, 1, mib)

    monkeypatch.setattr(diffusion_lora_memory, "price_kept_lora", price, raising = False)


def _stream_copies(module):
    stream = types.SimpleNamespace(
        synchronize = lambda: None, wait_event = lambda _e: None, wait_stream = lambda _s: None
    )
    accel = types.SimpleNamespace(
        stream = lambda _s: contextlib.nullcontext(), current_stream = lambda: stream
    )
    for g in dm._offload_groups(module):
        if g.offload_leader is module:
            continue
        g.stream, g._torch_accelerator_module, g.record_stream = stream, accel, False
        g.cpu_param_dict = {t: t.data.detach().clone() for t in dm._resident_tensors(g)}
        g._pinned_memory_tensors = lambda _g = g: contextlib.nullcontext(_g.cpu_param_dict)


@pytest.fixture(params = list(LAYERS))
def rig(request, monkeypatch, tmp_path):
    family = request.param
    pipe = _pipe(family)
    plain = copy.deepcopy(pipe)
    for n, name in enumerate("ab"):
        _file(pipe.transformer, family, tmp_path / f"{name}.safetensors", n)
    _file(pipe.transformer, family, tmp_path / "dora.safetensors", 5, dora = True)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(
                i, dl.sanitize_alias(i), str(tmp_path / f"{i}.safetensors"), "safetensors", w
            )
            for i, w in specs
        ],
    )
    _forward_takes(monkeypatch, 1)
    dit = pipe.transformer
    encoder = pipe.components.get("text_encoder_2") or pipe.text_encoder
    monkeypatch.setattr(
        dm, "_apply_group_offloading_packed", _packed(dm._apply_group_offloading_packed)
    )
    room = sum(t.nbytes for t in dit.parameters()) * 2 // 3 >> 20
    dm._apply_streaming_offload(
        pipe, "cpu", LOG, resident_transformer_mib = room, resident_text_encoder_mib = 6
    )

    def state(p, **kw):
        return types.SimpleNamespace(
            **{
                **dict(
                    pipe = p,
                    family = types.SimpleNamespace(name = family),
                    kind = "gguf",
                    transformer_quant = None,
                    speed_optims = (),
                    base_repo = "x/y",
                    hf_token = None,
                    offload_policy = "streaming",
                    memory_mode = "auto",
                    lora_fuse = "off",
                    cuda_graphs = (),
                ),
                **kw,
            }
        )

    backend = diff.DiffusionBackend()

    def apply(loras, **kw):
        backend._apply_loras(state(pipe, **kw), loras, threading.Event())
        return _run(dit, family)

    def expected(loras):
        backend._apply_loras(state(plain, offload_policy = "none"), loras, threading.Event())
        return _run(plain.transformer, family)

    return types.SimpleNamespace(
        family = family,
        pipe = pipe,
        dit = dit,
        encoder = encoder,
        apply = apply,
        expected = expected,
        path = tmp_path,
    )


def _packed(apply_packed):
    def run(
        apply,
        module,
        kwargs,
        logger = None,
    ):
        out = apply_packed(apply, module, kwargs, logger)
        _stream_copies(module)
        return out

    return run


def _resident(module):
    return {id(g) for g in dm._offload_groups(module) if getattr(g, "_unsloth_resident", False)}


def _groups(module):
    return [id(g) for g in dm._offload_groups(module)]


def _count_loads(monkeypatch):
    loads = []
    load = dlf.load_adapter
    monkeypatch.setattr(dlf, "load_adapter", lambda *a: loads.append(a[2]) or load(*a))
    return loads


def test_the_resident_blocks_stay_and_a_new_strength_loads_nothing(rig, monkeypatch):
    loads = _count_loads(monkeypatch)
    groups = _groups(rig.dit), _groups(rig.encoder)
    dit, encoder = _resident(rig.dit), _resident(rig.encoder)
    assert len(dit) > 2 and encoder
    bare = _run(rig.dit, rig.family)
    assert torch.equal(rig.apply([("a", 1.0)]), rig.expected([("a", 1.0)]))
    assert (_groups(rig.dit), _groups(rig.encoder)) == groups
    assert len(dit) - len(_resident(rig.dit)) in (0, 1, 2) and _resident(rig.encoder) == encoder
    loads.clear()
    assert torch.equal(rig.apply([("a", 0.4)]), rig.expected([("a", 0.4)]))
    assert loads == []
    assert torch.equal(rig.apply([]), bare)
    assert (_groups(rig.dit), _groups(rig.encoder)) == groups
    assert (_resident(rig.dit), _resident(rig.encoder)) == (dit, encoder)


def test_other_loras_and_two_at_once_match_the_unstreamed_model(rig):
    bare = _run(rig.dit, rig.family)
    before = _resident(rig.dit)
    for loras in ([("a", 1.0)], [("b", 0.7)], [("a", 0.5), ("b", 1.0)], [("b", 1.0), ("a", 0.2)]):
        assert torch.equal(rig.apply(loras), rig.expected(loras)), loras
        assert _resident(rig.dit)
    assert torch.equal(rig.apply([]), bare) and _resident(rig.dit) == before


def _drop_resident_copies(module):
    """As on NVIDIA once the load is done: a block on the card has no copy in RAM."""
    for g in dm._offload_groups(module):
        if getattr(g, "_unsloth_resident", False) and g.cpu_param_dict:
            setattr(g, dm._HOST_DROPPED_ATTR, list(g.cpu_param_dict))
            g.cpu_param_dict.clear()


def _in_ram(pipe):
    copies = [
        c
        for m in (pipe.transformer, pipe.components.get("text_encoder_2") or pipe.text_encoder)
        for g in dm._offload_groups(m)
        for c in g.cpu_param_dict.values()
    ]
    return sum(c.nbytes for c in copies), len(copies)


def test_adding_a_lora_beside_another_and_taking_both_out_ends_where_it_began(rig, monkeypatch):
    _forward_takes(monkeypatch, 4)
    _drop_resident_copies(rig.dit)
    bare, blocks, ram = _run(rig.dit, rig.family), _resident(rig.dit), _in_ram(rig.pipe)
    fewer = []
    for loras in ([("a", 1.0)], [("a", 1.0), ("b", 0.6)], [("b", 0.6)]):
        assert torch.equal(rig.apply(loras), rig.expected(loras)), loras
        fewer.append(len(_resident(rig.dit)))
    assert all(0 < n < len(blocks) for n in fewer)
    assert _in_ram(rig.pipe)[0] > ram[0]
    adapters = [weakref.ref(p) for n, p in rig.dit.named_parameters() if ".lora_" in n]
    assert adapters
    assert torch.equal(rig.apply([]), bare)
    assert _resident(rig.dit) == blocks and _in_ram(rig.pipe) == ram
    gc.collect()
    assert not any(ref() is not None for ref in adapters)
    assert not any(
        diffusion_lora_placement.WHOLE_ATTR in vars(g) for g in dm._offload_groups(rig.dit)
    )


@pytest.mark.parametrize("beyond", [False, True])
def test_a_lora_larger_than_the_room_keeps_fewer_blocks_and_is_never_refused(rig, tmp_path, beyond):
    on = [g for g in dm._offload_groups(rig.dit) if getattr(g, "_unsloth_resident", False)]
    total = sum(dm._group_nbytes(g) for g in on)
    encoder = sum(
        dm._group_nbytes(g)
        for g in dm._offload_groups(rig.encoder)
        if getattr(g, "_unsloth_resident", False)
    )
    name = LAYERS[rig.family][1]
    layer = rig.dit.get_submodule(name)
    rank = int((total + encoder + (4 << 20) if beyond else total * 0.6) / 4)
    rank //= layer.in_features + layer.out_features
    save_file(
        {
            f"transformer.{name}.lora_A.weight": torch.randn(rank, layer.in_features) * 0.01,
            f"transformer.{name}.lora_B.weight": torch.randn(layer.out_features, rank) * 0.01,
        },
        tmp_path / "large.safetensors",
    )
    bare = _run(rig.dit, rig.family)
    assert torch.equal(rig.apply([("large", 1.0)]), rig.expected([("large", 1.0)]))
    left = len(_resident(rig.dit))
    assert left == 0 if beyond else 0 < left < len(on)
    assert torch.equal(rig.apply([]), bare)
    assert beyond or len(_resident(rig.dit)) == len(on)


def test_blocks_released_for_a_large_request_come_back_with_the_lora(rig):
    want = rig.expected([("a", 1.0)])
    rig.apply([("a", 1.0)])
    kept = _resident(rig.dit)
    restore = dm.release_resident_groups(rig.pipe, 10_000, LOG)
    assert not _resident(rig.dit)
    assert torch.equal(_run(rig.dit, rig.family), want)
    restore()
    assert _resident(rig.dit) == kept
    assert torch.equal(_run(rig.dit, rig.family), want)


def test_a_lokr_reserves_room_for_a_forward_nobody_priced(rig, monkeypatch):
    monkeypatch.setattr(diffusion_lora_memory, "price_kept_lora", PRICE)
    needs = []
    release = dm.release_resident_groups
    monkeypatch.setattr(
        dm,
        "release_resident_groups",
        lambda p, need, *a, **k: needs.append(need) or release(p, need, *a, **k),
    )
    bare = _run(rig.dit, rig.family)
    layer = rig.dit.get_submodule(LAYERS[rig.family][1])
    w1, w2 = (
        torch.randn(4, 4) * 0.1,
        torch.randn(layer.out_features // 4, layer.in_features // 4) * 0.1,
    )
    with diffusion_lora_placement.keep_placement(rig.pipe):
        rig.pipe.__dict__[dlf.KRON_ATTR] = {"k": [dlf.KronAdapter(rig.dit, layer, w1, w2, 1.0)]}
    assert needs[0] >= diffusion_lora_memory._UNPRICED_MIB
    assert not torch.equal(_run(rig.dit, rig.family), bare)
    dlf.unload_adapters(rig.pipe)
    assert torch.equal(_run(rig.dit, rig.family), bare)


def test_a_lora_without_room_streams_in_the_blocks_it_belongs_to(rig, monkeypatch):
    _forward_takes(monkeypatch, 100_000)
    from diffusers.hooks import group_offloading as go

    monkeypatch.setattr(go, "_apply_group_offloading", lambda *_a: pytest.fail("hooks rebuilt"))
    ahead = prefetch.GroupPrefetcher(rig.dit, dm._offload_groups(rig.dit), "cpu", 2)
    monkeypatch.setitem(vars(rig.dit), prefetch.PREFETCHER_ATTR, ahead)
    window, sizes = ahead.window, dict(ahead.nbytes)
    bare, blocks, ram = _run(rig.dit, rig.family), _resident(rig.dit), _in_ram(rig.pipe)
    groups = _groups(rig.dit), _groups(rig.encoder)
    for loras in ([("a", 1.0)], [("a", 0.3)], [("a", 0.5), ("b", 1.0)], [("b", 1.0)]):
        assert torch.equal(rig.apply(loras), rig.expected(loras)), loras
        assert not _resident(rig.dit) and _in_ram(rig.pipe)[1] > ram[1]
        embedder = LAYERS[rig.family][0] + ".lora_"
        added = {n: p.nbytes for n, p in rig.dit.named_parameters() if ".lora_" in n}
        added = sum(size for n, size in added.items() if not n.startswith(embedder))
        assert sum(ahead.nbytes.values()) == sum(sizes.values()) + added
        assert window < ahead.window <= window + 3 * added
    assert torch.equal(rig.apply([]), bare)
    assert (_groups(rig.dit), _groups(rig.encoder)) == groups
    assert _resident(rig.dit) == blocks and _in_ram(rig.pipe) == ram
    assert (ahead.window, ahead.nbytes) == (window, sizes)


def test_blocks_come_back_after_a_larger_lora_replaced_one_that_streamed(rig, monkeypatch):
    _forward_takes(monkeypatch, 100_000)
    bare, blocks = _run(rig.dit, rig.family), _resident(rig.dit)
    name = LAYERS[rig.family][1]
    layer, g = rig.dit.get_submodule(name), torch.Generator().manual_seed(1)
    rank = (6 << 20) // (4 * (layer.in_features + layer.out_features))
    a, b = (
        torch.randn(*shape, generator = g) * 0.01
        for shape in ((rank, layer.in_features), (layer.out_features, rank))
    )
    save_file(
        {f"transformer.{name}.lora_A.weight": a, f"transformer.{name}.lora_B.weight": b},
        rig.path / "large.safetensors",
    )
    for loras in ([("a", 1.0)], [("large", 1.0)]):
        assert torch.equal(rig.apply(loras), rig.expected(loras)), loras
    assert torch.equal(rig.apply([]), bare)
    assert _resident(rig.dit) == blocks


def test_a_lokr_strength_set_before_the_first_step_reaches_the_streamed_copy(rig, monkeypatch):
    _forward_takes(monkeypatch, 100_000)
    # pinning copies: the block then uploads another tensor than the one the layer held
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _t: True)
    monkeypatch.setattr(prefetch, "_pin_or_pageable", lambda t: t.clone())
    bare = _run(rig.dit, rig.family)
    layer = rig.dit.get_submodule(LAYERS[rig.family][1])
    w1, w2 = torch.ones(4, 4), torch.ones(layer.out_features // 4, layer.in_features // 4)
    with diffusion_lora_placement.keep_placement(rig.pipe):
        kron = dlf.KronAdapter(rig.dit, layer, w1, w2, 1.0)
        rig.pipe.__dict__[dlf.KRON_ATTR] = {"k": [kron]}
    dlf.set_kron_weights(rig.pipe, {"k": 0.0})
    assert torch.equal(_run(rig.dit, rig.family), bare)
    dlf.set_kron_weights(rig.pipe, {"k": 1.0})
    assert not torch.equal(_run(rig.dit, rig.family), bare)
    dlf.unload_adapters(rig.pipe)
    assert torch.equal(_run(rig.dit, rig.family), bare)


def _guided(pipe, seed = 3):
    """Four guided steps, each branch its own call as the pipelines make them."""
    g = torch.Generator().manual_seed(seed)
    latents, text = torch.randn(1, 16, 16, generator = g), torch.randn(2, 6, 2, 64, generator = g)
    with torch.no_grad():
        for i in range(4):
            x = latents.clone()
            yes, no = (
                pipe.transformer(**_krea_step(x, text[b : b + 1], 1 - i / 4), return_dict = False)[0]
                for b in (0, 1)
            )
            latents = latents - 0.2 * (no + 3 * (yes - no))
    cfg_batch.end_cfg_batch_render(pipe)
    return latents


@pytest.mark.parametrize("rig", ["krea-2"], indirect = True)
@pytest.mark.parametrize("why", ["room", "no room", "switched off", "a file that fails"])
def test_guidance_draws_the_same_picture_after_a_lora_as_before(rig, monkeypatch, why):
    if why == "no room":
        _forward_takes(monkeypatch, 100_000)
    if why in ("switched off", "a file that fails"):
        monkeypatch.setenv("UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT", "0")
    assert cfg_batch.install_cfg_batch(rig.pipe, offload_policy = "group") is None
    router = cfg_batch.router_for(rig.pipe)
    steps = lambda: router.stats["batched_steps"] + router.stats["paired_steps"]  # noqa: E731
    fresh = _guided(rig.pipe)
    per_picture = steps()
    assert per_picture
    if why == "a file that fails":
        with monkeypatch.context() as m, pytest.raises(ValueError):
            m.setattr(
                dlf, "set_adapter_weights", lambda *_a: (_ for _ in ()).throw(ValueError("no"))
            )
            rig.apply([("a", 1.0)])
    else:
        rig.apply([("a", 1.0)])
        router.end_render()
        assert not torch.equal(_guided(rig.pipe), fresh)
        assert steps() == 2 * per_picture
        rig.apply([])
    router.end_render()
    before = steps()
    assert torch.equal(_guided(rig.pipe), fresh)
    assert steps() - before == per_picture


def _adapters_in_groups(rig, base):
    return sum(
        id(t) not in base
        for m in (rig.dit, rig.encoder)
        for g in dm._offload_groups(m)
        for t in (*g.cpu_param_dict, *g.parameters, *g.buffers)
    )


@pytest.mark.parametrize("why", ["no room", "dora", "there at load"])
def test_a_lora_diffusers_streamed_leaves_no_copy_behind(rig, monkeypatch, why):
    from diffusers.hooks import group_offloading as go

    base = {id(t): t for m in (rig.dit, rig.encoder) for t in (*m.parameters(), *m.buffers())}
    rebuild = go._apply_group_offloading
    monkeypatch.setattr(
        go, "_apply_group_offloading", lambda m, c: (rebuild(m, c), _stream_copies(m))
    )
    bare = _run(rig.dit, rig.family)
    if why == "no room":
        _forward_takes(monkeypatch, 100_000)
    if why == "there at load":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT", "0")
    rig.apply([("dora" if why == "dora" else "a", 1.0)])
    monkeypatch.delenv("UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT", raising = False)
    adapters = [weakref.ref(p) for n, p in rig.dit.named_parameters() if ".lora_" in n]
    want = rig.expected([("b", 0.7)])
    assert torch.equal(rig.apply([("b", 0.7)]), want)
    gc.collect()
    assert not any(ref() is not None for ref in adapters)
    assert torch.equal(rig.apply([]), bare)
    assert _adapters_in_groups(rig, base) == 0


def test_a_kept_lora_is_priced_like_one_loaded_with_the_model(rig):
    rig.apply([("a", 1.0)])
    for cfg in (False, True):
        at_load = diffusion_lora_memory.price_attached_loras(rig.pipe, cfg = cfg, compute_bytes = 2)
        kept = PRICE(rig.pipe, [rig.dit], cfg = cfg)
        assert dataclasses.replace(at_load, signature = ()) == kept
    vars(rig.pipe).pop(diffusion_lora_memory.PRICED_ATTR)
    vars(rig.pipe)[diffusion_lora_memory.KEPT_ATTR] = kept
    extra = lambda side: diffusion_lora_memory.request_extra_mib(rig.pipe, width = side, height = side)  # noqa: E731
    assert extra(1024) == 0
    vars(rig.pipe)[diffusion_lora_memory.KEPT_ATTR] = dataclasses.replace(
        kept, bytes_per_token = 1 << 15, mib = 320
    )
    assert extra(2048) > 700
    rig.apply([])
    assert diffusion_lora_memory.KEPT_ATTR not in vars(rig.pipe)


def test_every_picked_lora_is_active_when_the_room_is_priced(rig, monkeypatch):
    seen = []
    active = lambda m: {  # noqa: E731
        n for layer in m.modules() if hasattr(layer, "lora_A") for n in layer.active_adapters
    }
    _forward_takes(monkeypatch, 1, lambda modules: seen.extend(map(active, modules)))
    rig.apply([("a", 1.0), ("b", 0.6)])
    assert seen == [{"a", "b"}]


def test_a_copy_made_for_another_reason_stays_in_ram(rig):
    _drop_resident_copies(rig.encoder)
    rig.apply([("a", 1.0)])
    group = next(
        g for g in dm._offload_groups(rig.encoder) if getattr(g, dm._HOST_DROPPED_ATTR, None)
    )
    dm.rebuild_dropped_host_copy(group)
    rig.apply([])
    assert group.cpu_param_dict and not getattr(group, dm._HOST_DROPPED_ATTR)


def test_dora_and_a_switched_off_placement_still_match(rig, monkeypatch):
    bare = _run(rig.dit, rig.family)
    want = rig.expected([("dora", 1.0)])
    torch.testing.assert_close(rig.apply([("dora", 1.0)]), want)
    assert torch.equal(rig.apply([]), bare)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT", "0")
    torch.testing.assert_close(rig.apply([("a", 1.0)]), rig.expected([("a", 1.0)]))
    assert not _resident(rig.dit)


def test_a_file_that_fails_leaves_the_placement_and_the_model(rig, monkeypatch):
    bare, before = _run(rig.dit, rig.family), _resident(rig.dit)
    monkeypatch.setattr(
        dlf, "set_adapter_weights", lambda *_a: (_ for _ in ()).throw(ValueError("no"))
    )
    with pytest.raises(ValueError):
        rig.apply([("a", 1.0)])
    assert torch.equal(_run(rig.dit, rig.family), bare) and _resident(rig.dit) == before


def test_a_streamed_step_graph_is_dropped_once_and_strengths_need_no_reload(rig, monkeypatch):
    declined = []

    class _Placement:
        mode = "group"
        _declined = None

        def decline(self, reason):
            self._declined = reason
            declined.append(reason)

    handle = types.SimpleNamespace(placement = _Placement(), reset = lambda: None)
    rig.apply([("a", 1.0)], cuda_graphs = (handle,))
    assert len(declined) == 1
    loads = _count_loads(monkeypatch)
    rig.apply([("a", 0.3)], cuda_graphs = (handle,))
    assert loads == []
    monkeypatch.setenv("UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT", "0")
    rig.apply([("a", 0.2)], cuda_graphs = (handle,))
    assert loads == ["a"] and len(declined) == 1


@pytest.mark.parametrize("rig", ["flux.2-klein"], indirect = True)
@pytest.mark.parametrize("copy_in_ram", [True, False])
def test_blocks_a_lora_changes_only_through_a_norm_carry_the_change(rig, monkeypatch, copy_in_ram):
    if not copy_in_ram:
        _drop_resident_copies(rig.dit)
    state = {}
    for name, part in (("lora_A", (4, 256)), ("lora_B", (256, 4))):
        state[f"transformer.transformer_blocks.0.attn.to_q.{name}.weight"] = (
            torch.randn(*part) * 0.1
        )
    norms = [f"single_transformer_blocks.{i}.attn.norm_q.weight" for i in range(4)]
    for i in range(4):
        state[f"diffusion_model.single_blocks.{i}.norm.query_norm.diff"] = torch.randn(64)
    save_file(state, rig.path / "norms.safetensors")
    _forward_takes(monkeypatch, 4)

    bare, blocks = _run(rig.dit, rig.family), _resident(rig.dit)
    params = dict(rig.dit.named_parameters())
    before = {n: params[n].detach().clone() for n in norms}
    copies = lambda n: [  # noqa: E731
        params[n].detach(),
        *(
            g.cpu_param_dict[params[n]]
            for g in dm._offload_groups(rig.dit)
            if params[n] in g.cpu_param_dict
        ),
    ]
    for loras in ([("norms", 1.0)], [("norms", 0.4)], [("norms", 1.0), ("b", 0.6)]):
        want = rig.expected(loras)
        assert torch.equal(rig.apply(loras), want), loras
        assert all(not torch.equal(c, before[n]) for n in norms for c in copies(n))
        kept = _resident(rig.dit)
        assert 0 < len(kept) < len(blocks)
        restore = dm.release_resident_groups(rig.pipe, 10_000, LOG)
        assert torch.equal(_run(rig.dit, rig.family), want), loras
        restore()
        assert torch.equal(_run(rig.dit, rig.family), want) and _resident(rig.dit) == kept
    assert torch.equal(rig.apply([]), bare) and _resident(rig.dit) == blocks
    assert all(torch.equal(c, before[n]) for n in norms for c in copies(n))
