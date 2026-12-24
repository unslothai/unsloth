# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest
import torch

from core.inference import diffusion_cfg_batch as cb
from core.inference import diffusion_cfg_pair as cp

diffusers = pytest.importorskip("diffusers")
WanTransformer3DModel = diffusers.WanTransformer3DModel
from diffusers.hooks import apply_group_offloading  # noqa: E402
from diffusers.models.transformers import transformer_wan as tw  # noqa: E402


def _tiny(seed = 0, layers = 3):
    torch.manual_seed(seed)
    m = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 12,
        in_channels = 4,
        out_channels = 4,
        text_dim = 16,
        freq_dim = 32,
        ffn_dim = 32,
        num_layers = layers,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.2)
    return m


def _offload(m):
    apply_group_offloading(
        m, onload_device = torch.device("cpu"), offload_type = "block_level", num_blocks_per_group = 1
    )
    return m


class _Pipe:
    def __init__(
        self,
        transformer,
        transformer_2 = None,
    ):
        self.transformer = transformer
        self.transformer_2 = transformer_2


def _a14b(offload_high = True, offload_low = True):
    high, low = _tiny(0), _tiny(1)
    return _Pipe(_offload(high) if offload_high else high, _offload(low) if offload_low else low)


def _loop(
    pipe,
    steps = 6,
    boundary = 3,
    *,
    guided = True,
    swap_neg_at = None,
    scales = (4.0, 3.0),
):
    g = torch.Generator().manual_seed(3)
    latents = torch.randn(1, 4, 2, 8, 8, generator = g)
    pos = torch.randn(1, 6, 16, generator = g)
    neg = torch.randn(1, 6, 16, generator = g)
    outs = []
    with torch.no_grad():
        for i in range(steps):
            if i == swap_neg_at:
                neg = torch.randn(1, 6, 16, generator = g)
            model = pipe.transformer if i < boundary else pipe.transformer_2
            scale = scales[0] if i < boundary else scales[1]
            latent_model_input = latents.to(torch.float32)
            timestep = torch.tensor([1000.0 - 150 * i]).expand(latents.shape[0])
            with model.cache_context("cond"):
                cond = model(
                    hidden_states = latent_model_input,
                    timestep = timestep,
                    encoder_hidden_states = pos,
                    attention_kwargs = None,
                    return_dict = False,
                )[0]
            if guided:
                with model.cache_context("uncond"):
                    uncond = model(
                        hidden_states = latent_model_input,
                        timestep = timestep,
                        encoder_hidden_states = neg,
                        attention_kwargs = None,
                        return_dict = False,
                    )[0]
                pred = uncond + scale * (cond - uncond)
            else:
                pred = cond
            latents = latents - 0.1 * pred
            outs.append(pred)
    return latents, outs


def _block_calls(model):
    counts = [0] * len(model.blocks)
    for i, b in enumerate(model.blocks):
        b.register_forward_pre_hook(lambda *_a, _i = i: counts.__setitem__(_i, counts[_i] + 1))
    return counts


def _routed(model):
    return isinstance(model.__dict__.get("forward"), cb.CfgBatchRouter)


def _equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def test_both_experts_pair_bit_identical_and_upload_each_block_once():
    ref, ref_outs = _loop(_a14b())
    pipe = _a14b()
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    group = cb.router_for(pipe)
    assert set(group.routers) == {"transformer", "transformer_2"}
    assert all(r.paired is not None for r in group.routers.values())
    high, low = _block_calls(pipe.transformer), _block_calls(pipe.transformer_2)
    got, outs = _loop(pipe)
    assert torch.equal(got, ref)
    assert _equal(outs, ref_outs)
    # per expert: 1 plain step (2 calls per block), then 2 paired (1 call per block)
    assert high == [2 + 2] * len(high) and low == [2 + 2] * len(low)
    desc = cb.cfg_batch_status(pipe)
    assert desc["mode"] == "expert" and desc["paired_steps"] == 4 and desc["hits"] == 4
    assert desc["experts"]["transformer"]["paired_steps"] == 2
    assert desc["experts"]["transformer_2"]["paired_steps"] == 2
    cb.end_cfg_batch_render(pipe)
    got2, _ = _loop(pipe)
    assert torch.equal(got2, ref)
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 8


def test_the_expert_switch_step_starts_the_low_noise_expert_plain():
    for boundary in (1, 5):
        ref, ref_outs = _loop(_a14b(), boundary = boundary)
        pipe = _a14b()
        cb.install_cfg_batch(pipe, offload_policy = "group")
        got, outs = _loop(pipe, boundary = boundary)
        assert torch.equal(got, ref) and _equal(outs, ref_outs)
        experts = cb.cfg_batch_status(pipe)["experts"]
        assert experts["transformer"]["paired_steps"] == boundary - 1
        assert experts["transformer_2"]["paired_steps"] == 6 - boundary - 1


def _recording_blocks(monkeypatch):
    stock = tw.WanTransformerBlock.forward
    seen: dict = {}

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        seen.setdefault(id(self), []).append(
            (
                hidden_states.clone(),
                encoder_hidden_states.clone(),
                temb.clone(),
                tuple(r.clone() for r in rotary_emb),
            )
        )
        return stock(self, hidden_states, encoder_hidden_states, temb, rotary_emb)

    monkeypatch.setattr(tw.WanTransformerBlock, "forward", forward)
    return seen


def test_each_paired_block_call_gets_its_branch_inputs(monkeypatch):
    seen = _recording_blocks(monkeypatch)
    serial = _a14b()
    _loop(serial)
    ref = [seen.pop(id(b)) for m in (serial.transformer, serial.transformer_2) for b in m.blocks]
    pipe = _a14b()
    cb.install_cfg_batch(pipe, offload_policy = "group")
    _loop(pipe)
    got = [seen.pop(id(b)) for m in (pipe.transformer, pipe.transformer_2) for b in m.blocks]
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 4
    assert len(got) == len(ref)
    for calls, ref_calls in zip(got, ref):
        assert len(calls) == len(ref_calls) == 6
        for c, r in zip(calls, ref_calls):
            assert torch.equal(c[0], r[0]) and torch.equal(c[1], r[1]) and torch.equal(c[2], r[2])
            assert all(torch.equal(x, y) for x, y in zip(c[3], r[3]))


def test_paired_forward_equals_two_serial_branch_calls():
    model = _offload(_tiny())
    g = torch.Generator().manual_seed(9)
    x = torch.randn(1, 4, 2, 8, 8, generator = g)
    t = torch.tensor([700.0])
    common = dict(hidden_states = x, timestep = t, attention_kwargs = None, return_dict = False)
    first = ((), dict(common, encoder_hidden_states = torch.randn(1, 6, 16, generator = g)))
    second = ((), dict(common, encoder_hidden_states = torch.randn(1, 6, 16, generator = g)))
    with torch.no_grad():
        a = model(*first[0], **first[1])[0]
        b = model(*second[0], **second[1])[0]
        pf = cp.PairedForward(model, expert = True)
        counts = _block_calls(model)
        mine, other = pf.run(
            model, model.forward, cp.root_forward(model, model.forward), first, second
        )
    assert torch.equal(mine[0], a) and torch.equal(other[0], b)
    assert counts == [1] * len(model.blocks)


def test_guidance_off_never_pairs_and_stays_exact():
    ref, _ = _loop(_a14b(), guided = False)
    pipe = _a14b()
    cb.install_cfg_batch(pipe, offload_policy = "group")
    got, _ = _loop(pipe, guided = False)
    assert torch.equal(got, ref)
    desc = cb.cfg_batch_status(pipe)
    assert desc["paired_steps"] == 0 and desc["hits"] == 0


def test_a_changed_negative_prompt_reruns_plain():
    ref, ref_outs = _loop(_a14b(), steps = 7, boundary = 4, swap_neg_at = 2)
    pipe = _a14b()
    cb.install_cfg_batch(pipe, offload_policy = "group")
    got, outs = _loop(pipe, steps = 7, boundary = 4, swap_neg_at = 2)
    assert torch.equal(got, ref) and _equal(outs, ref_outs)
    high = cb.cfg_batch_status(pipe)["experts"]["transformer"]
    assert high["misses"] == 1 and high["paired_steps"] == 3 and high["hits"] == 2


@pytest.mark.parametrize("env", ["UNSLOTH_DIFFUSION_CFG_PAIR", "UNSLOTH_DIFFUSION_CFG_PAIR_WAN"])
def test_kill_switches_leave_both_experts_serial(monkeypatch, env):
    monkeypatch.setenv(env, "0")
    pipe = _a14b()
    reason = cb.install_cfg_batch(pipe, offload_policy = "group")
    assert reason is not None and cb.router_for(pipe) is None
    assert not _routed(pipe.transformer) and not _routed(pipe.transformer_2)
    high = _block_calls(pipe.transformer)
    ref, _ = _loop(_a14b())
    got, _ = _loop(pipe)
    assert torch.equal(got, ref)
    assert high == [2 * 3] * len(high)


def test_resident_experts_are_untouched():
    pipe = _a14b(offload_high = False, offload_low = False)
    assert cb.install_cfg_batch(pipe, offload_policy = "none") is not None
    assert cb.router_for(pipe) is None
    assert not _routed(pipe.transformer) and not _routed(pipe.transformer_2)


def test_only_the_streamed_expert_pairs():
    ref, ref_outs = _loop(_a14b(offload_low = False))
    pipe = _a14b(offload_low = False)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    group = cb.router_for(pipe)
    assert set(group.routers) == {"transformer"}
    assert "transformer_2" in group.declined
    assert not _routed(pipe.transformer_2)
    got, outs = _loop(pipe)
    assert torch.equal(got, ref) and _equal(outs, ref_outs)
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 2


def test_uninstall_restores_both_forwards():
    pipe = _a14b()
    cb.install_cfg_batch(pipe, offload_policy = "group")
    assert _routed(pipe.transformer) and _routed(pipe.transformer_2)
    cb.uninstall_cfg_batch(pipe)
    assert cb.router_for(pipe) is None
    assert not _routed(pipe.transformer) and not _routed(pipe.transformer_2)


def _batch_variant_linear(monkeypatch):
    """A GEMM whose result depends on the batch it runs in (a doubled batch picks other tiles on a GPU)."""
    stock = torch.nn.Linear.forward

    def forward(self, x):
        out = stock(self, x)
        return out + 1e-3 * (x.shape[0] - 1) if x.dim() == 3 else out

    monkeypatch.setattr(torch.nn.Linear, "forward", forward)


def test_a_single_streamed_wan_pairs_and_matches_serial_guidance_bit_for_bit(monkeypatch):
    _batch_variant_linear(monkeypatch)
    ref, ref_outs = _loop(_Pipe(_offload(_tiny())), boundary = 6)
    pipe = _Pipe(_offload(_tiny()))
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    counts = _block_calls(pipe.transformer)
    for render in range(2):
        got, outs = _loop(pipe, boundary = 6)
        # latents equal serial guidance whatever the routing: plain step 1, paired steps 2-6
        assert torch.equal(got, ref) and _equal(outs, ref_outs)
        cb.end_cfg_batch_render(pipe)
    assert cb.router_for(pipe).paired is not None
    assert counts == [2 * (2 + 5)] * len(counts)
    assert cb.cfg_batch_status(pipe)["paired_steps"] == 10


def test_the_wan_pair_switch_keeps_a_single_wan_on_the_doubled_batch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_PAIR_WAN", "0")
    pipe = _Pipe(_offload(_tiny()))
    assert "UNSLOTH_DIFFUSION_CFG_PAIR_WAN=0" in cb.cfg_pair_decline(pipe, offload_policy = "group")
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    router = cb.router_for(pipe)
    assert isinstance(router, cb.CfgBatchRouter) and router.paired is None


def test_a_module_walk_beside_a_paired_step_sees_every_block():
    """T4: the cast cache writes beside the render and walks the denoiser by name; while a paired step swapped the
    block list for the second branch's prologue it read a one-block list (``ModuleList has no attribute 11``)."""
    import threading

    from core.inference import diffusion_cast_cache as cc

    model = _offload(_tiny())
    full = [n for n, _d, _s in cc._state_names(model)]
    g = torch.Generator().manual_seed(9)
    x = torch.randn(1, 4, 2, 8, 8, generator = g)
    common = dict(
        hidden_states = x, timestep = torch.tensor([700.0]), attention_kwargs = None, return_dict = False
    )
    first = ((), dict(common, encoder_hidden_states = torch.randn(1, 6, 16, generator = g)))
    second = ((), dict(common, encoder_hidden_states = torch.randn(1, 6, 16, generator = g)))
    root = cp.root_forward(model, model.forward)
    seen: dict = {}

    def walk():
        seen["names"] = [n for n, _d, _s in cc._state_names(model)]
        seen["ref"] = cc._resolve_ref(model, "blocks.2.ffn.net.2.weight")

    def prologue(**kw):
        if "thread" not in seen:
            seen["thread"] = threading.Thread(target = walk)
            seen["thread"].start()
            seen["thread"].join(0.3)  # the walk waits for the swap to end
        return root(**kw)

    with torch.no_grad():
        cp.PairedForward(model).run(model, model.forward, prologue, first, second)
    seen["thread"].join(10)
    assert seen["names"] == full
    assert seen["ref"] is model.blocks[2].ffn.net[2].weight


def test_a_lora_scale_keeps_an_expert_step_plain():
    model = _offload(_tiny())
    pf = cp.PairedForward(model, expert = True)
    with pytest.raises(cp.NotPairable):
        pf.run(model, model.forward, None, ((), {"attention_kwargs": {"scale": 0.5}}), ((), {}))


@pytest.mark.parametrize("dual", [False, True])
def test_unload_releases_cfg_experts(monkeypatch, dual):
    import weakref

    from core.inference import diffusion_prompt_cache, video

    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_MB", "1")
    backend = video.VideoBackend()

    class Pipe(_Pipe):
        def encode_prompt(self, prompt):
            return prompt

    def load():
        repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers" if dual else "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        models = [_offload(_tiny(i, layers = 1)) for i in range(2 if dual else 1)]
        pipe = Pipe(*models)
        backend._state = video._VideoLoadState(
            pipe,
            video.detect_video_family(repo),
            repo,
            repo,
            "cpu",
            "float32",
            "pipeline",
            offload_policy = "group",
        )
        assert diffusion_prompt_cache.install(pipe)
        assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
        assert cb.router_for(pipe).describe()["mode"] == ("expert" if dual else "pair")
        return [weakref.ref(next(m.parameters())) for m in models]

    weights = load()
    assert all(ref() is not None for ref in weights)
    assert not backend.unload()["loaded"]
    assert all(ref() is None for ref in weights)
