# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Automatic TP-2 for Qwen-Image-2.1 / Turbo (diffusion_tp2.auto_wanted): with the env unset, a two-card host whose
Automatic plan streams the denoiser from host memory shards it over both cards (Kaggle 2x T4: the fp16 denoiser
streams every step on one card); a plan that keeps the denoiser resident on one card, a layer split, an explicit
memory mode, one card, a host whose cards cannot hold the shards and ``UNSLOTH_DIFFUSION_TP=0`` keep the plan."""

from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import pytest

if os.environ.get("UNSLOTH_TP2_REQUIRE_REAL_MODEL") == "1":
    import torch
    from diffusers.models.transformers import transformer_qwenimage21 as q21
else:
    torch = pytest.importorskip("torch")
    q21 = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_tp2 as tp2  # noqa: E402
from core.inference.diffusion_memory import DeviceMemory, MemoryPlan  # noqa: E402

# Qwen-Image-2.1 fp16 on a T4: 32 blocks of 416 MiB, about 290 MiB of prologue / epilogue (embedders, norm_out ...)
BLOCKS_MIB, ALL_MIB = 13312, 13600
T4 = (15022, 15360)  # free / total MiB of an idle Kaggle T4


def _tiny(layers = 2):
    torch.manual_seed(0)
    m = q21.QwenImage21Transformer2DModel(
        num_layers = layers,
        attention_head_dim = 32,
        num_attention_heads = 4,
        context_in_dim = 48,
        in_channels = 16,
        out_channels = 16,
        axes_dims_rope = (8, 12, 12),
    ).eval()
    return m


def _plan(**kw):
    """The Automatic plan main records on Kaggle 2x T4 for Qwen-Image-2.1 fp16: group offload on cuda:0, every
    denoiser group streamed (no layer split fits, no CFG replica for a one-branch request)."""
    base = dict(
        requested_mode = "auto",
        offload_policy = "group",
        vae_tiling = False,
        vae_slicing = False,
        device_memory = DeviceMemory(
            backend = "cuda",
            device = "cuda",
            memory_kind = "discrete_vram",
            free_mib = T4[0],
            total_mib = T4[1],
        ),
        estimates = {},
        reasons = ("planned",),
        stream_text_encoders = True,
        stream_transformer = True,
        resident_transformer_mib = None,
    )
    base.update(kw)
    return MemoryPlan(**base)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(tp2.TP_ENV, raising = False)
    monkeypatch.delenv(tp2.TP_LORA_ENV, raising = False)
    monkeypatch.delenv(tp2.TP_COMPILE_ENV, raising = False)


def _host(
    monkeypatch,
    card = T4,
    cards = 2,
):
    """A ``cards``-card host of ``card`` (free, total) MiB each holding the real-size fp16 Qwen-Image-2.1 denoiser:
    ``fit_refusal`` and ``auto_wanted`` run for real on those sizes; ``install`` is recorded, not run."""
    seen: list = []
    secondaries = tuple(range(1, cards))
    monkeypatch.setattr(
        mg,
        "current_selection",
        lambda: mg.MultiGpuSelection(primary = 0, secondaries = secondaries),
    )
    monkeypatch.setattr(mg, "placement_refusal", lambda *a, **k: None)
    monkeypatch.setattr(tp2, "refusal", lambda tr, devs: None)
    monkeypatch.setattr(tp2, "_card_free_total_mib", lambda d: card)
    block_ids: set = set()

    def storage_mib(tensors):
        ts = list(tensors)
        if block_ids and all(id(t) in block_ids for t in ts):
            return BLOCKS_MIB
        return ALL_MIB

    def track(tr):
        block_ids.update(
            id(t) for b in tr.transformer_blocks for t in (*b.parameters(), *b.buffers())
        )
        return tr

    monkeypatch.setattr(tp2, "_storage_mib", storage_mib)
    monkeypatch.setattr(
        tp2,
        "install",
        lambda tr, devs, comm = None, logger = None, retire = True: seen.append([str(d) for d in devs])
        or {"devices": [str(d) for d in devs]},
    )
    return seen, track


def test_auto_engages_qwen21_when_the_automatic_plan_streams_the_denoiser(monkeypatch):
    seen, track = _host(monkeypatch)
    pipe = SimpleNamespace(transformer = track(_tiny()))
    plan = _plan()
    out = tp2.engage_for_plan(pipe, plan)
    assert seen == [["cuda:0", "cuda:1"]]
    assert (
        out is not plan and out.stream_transformer is False and out.resident_transformer_mib is None
    )
    assert (
        out.offload_policy == "group" and out.stream_text_encoders is True
    )  # only the encoders stream now
    assert "tensor parallel over cuda:0, cuda:1" in out.reasons[-1]
    assert pipe._unsloth_tp2 == {"devices": ["cuda:0", "cuda:1"]}


def test_auto_engages_qwen21_on_a_partly_streamed_plan_and_takes_the_parked_card(monkeypatch):
    seen, track = _host(monkeypatch)
    plan = _plan(
        resident_transformer_mib = 6000,  # half the denoiser resident, the rest streamed every step
        parked_ordinal = 1,
        parked_components = ("text_encoder",),
    )
    out = tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan)
    assert len(seen) == 1 and out.parked_ordinal is None and out.parked_components is None
    plan = _plan(offload_policy = "streaming", resident_transformer_mib = None)
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is not plan
    assert len(seen) == 2


@pytest.mark.parametrize(
    "plan",
    [
        _plan(
            offload_policy = "none", stream_transformer = True, stream_text_encoders = False
        ),  # fits one card
        _plan(stream_transformer = False),  # denoiser resident on one card, only the encoders stream
        _plan(resident_transformer_mib = ALL_MIB),  # group offload that pins every denoiser group
        _plan(offload_policy = "model"),  # whole-module offload
        _plan(requested_mode = "low_vram"),  # an explicit memory mode is the user's call
        _plan(layer_split = "split"),  # a layer split already holds it resident across the cards
        _plan(
            offload_policy = "none",
            secondary_ordinal = 1,
            secondary_components = ("text_encoder",),
        ),  # companion split: the denoiser is resident on cuda:0, the encoder on cuda:1
    ],
)
def test_auto_keeps_a_qwen21_plan_that_does_not_stream_the_denoiser(monkeypatch, plan):
    seen, track = _host(monkeypatch)
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is plan
    assert seen == []


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch_keeps_the_streaming_plan(monkeypatch, value):
    seen, track = _host(monkeypatch)
    monkeypatch.setenv(tp2.TP_ENV, value)
    plan = _plan()
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is plan
    assert seen == []
    monkeypatch.setenv(tp2.TP_ENV, "auto")  # same as unset
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is not plan
    assert len(seen) == 1


def test_forced_env_still_engages_a_resident_plan(monkeypatch):
    seen, track = _host(monkeypatch)
    monkeypatch.setenv(tp2.TP_ENV, "1")
    plan = _plan(stream_transformer = False)
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is not plan
    assert len(seen) == 1


def test_auto_on_one_card_keeps_the_streaming_plan(monkeypatch):
    seen, track = _host(monkeypatch, cards = 1)
    plan = _plan()
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is plan
    monkeypatch.setattr(mg, "current_selection", lambda: None)  # no multi-GPU selection at all
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is plan
    assert seen == []


def test_auto_keeps_the_plan_when_the_cards_cannot_hold_the_shards(monkeypatch):
    seen, track = _host(
        monkeypatch, card = (7600, 8192)
    )  # 2x 8 GB: 6.5 GiB shard + working set + reserve
    plan = _plan()
    assert tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), plan) is plan
    assert seen == []


def test_auto_with_load_time_loras(monkeypatch):
    seen, track = _host(monkeypatch)
    plan = _plan()
    assert (
        tp2.engage_for_plan(
            SimpleNamespace(transformer = track(_tiny())), plan, loras = [("style", 0.8)]
        )
        is not plan
    )  # TP-2 carries the adapters (lora_view)
    assert len(seen) == 1
    monkeypatch.setenv(tp2.TP_LORA_ENV, "0")
    assert (
        tp2.engage_for_plan(
            SimpleNamespace(transformer = track(_tiny())), plan, loras = [("style", 0.8)]
        )
        is plan
    )
    assert len(seen) == 1


def test_decode_lend_stays_krea2_only():
    """Qwen-Image-2.1's VAE decode fits beside its shard on a T4 (9.3 GiB peak on cuda:0 at 1024 px): no lend."""
    m = _tiny(layers = 1)
    tp2.install(m, [torch.device("cpu"), torch.device("cpu")])
    assert tp2.is_installed(m) and tp2.lend_for_decode(SimpleNamespace(transformer = m)) is None


def test_auto_dits_are_the_verified_dits():
    assert tp2._AUTO_DITS == tp2._DITS == frozenset({"QwenImage21Transformer2DModel", tp2._KREA2})


def test_auto_plan_is_a_real_memory_plan_copy(monkeypatch):
    seen, track = _host(monkeypatch)
    out = tp2.engage_for_plan(SimpleNamespace(transformer = track(_tiny())), _plan())
    assert isinstance(out, MemoryPlan) and dataclasses.is_dataclass(out)
    assert (
        out.layer_split is None and out.secondary_components is None and out.fallback_plan is None
    )


CPU2 = [torch.device("cpu"), torch.device("cpu")]


def _eager_states(m):
    from core.inference import diffusion_qwenimage21_eager as q21e
    return [mod.__dict__.get(q21e._ATTR) for mod in [m, *tp2.shard_attentions(m)]]


def test_deferred_profile_demotes_every_shard_only_when_the_stages_compile(monkeypatch):
    from core.inference import diffusion_qwenimage21_eager as q21e

    m = _tiny()
    q21e.set_state(m, q21e.EAGER)
    tp2.install(m, CPU2)
    assert len(tp2.shard_attentions(m)) == 4
    q21e.demote(SimpleNamespace(transformer = m))
    # eager stages: nothing compiled replaces the fused path
    assert set(_eager_states(m)) == {q21e.EAGER}
    # demote runs before the deferred compile: the opt-in decides, not the stack's state yet
    monkeypatch.setenv(tp2.TP_COMPILE_ENV, "1")
    assert tp2.stages_uncompiled(m)
    q21e.demote(SimpleNamespace(transformer = m))
    assert set(_eager_states(m)) == {q21e.BG}
    q21e.set_state(m, None)
    assert set(_eager_states(m)) == {None}


def test_regional_compile_of_eager_tp_stages_reports_nothing_compiled():
    from core.inference import diffusion_speed as speed

    m = _tiny()
    tp2.install(m, CPU2)
    assert tp2.stages_uncompiled(m)
    assert speed._compile_repeated_blocks(SimpleNamespace(transformer = m), None) is False
    assert not tp2.stages_uncompiled(_tiny())


def test_background_compile_never_takes_a_tp_denoiser(monkeypatch):
    from core.inference import diffusion_bg_compile as bg
    from core.inference import diffusion_cuda_graph as cg

    m, plain = _tiny(), _tiny()
    tp2.install(m, CPU2)
    monkeypatch.setattr(bg, "enabled", lambda: True)
    kw = dict(
        speed_optims = ("compiled",),
        default_tier = True,
        quantized = False,
        gguf = False,
        step_cache = False,
        device = "cuda",
        backend = "cuda",
        denoiser_hooked = False,
    )
    for module, want in ((m, None), (plain, plain)):
        monkeypatch.setattr(cg, "_denoiser_modules", lambda pipe, mod = module: [mod])
        assert bg.select_module(SimpleNamespace(transformer = module), **kw) is want


def test_tp_plan_drops_the_one_card_encoder_pin():
    plan = dataclasses.replace(_plan(), resident_text_encoder_mib = 4096)
    out = tp2._tp_plan(plan, {"devices": ["cuda:0", "cuda:1"]})
    assert out.resident_text_encoder_mib is None and out.resident_transformer_mib is None


def test_tp_drops_the_one_card_measured_reserve_and_decode_lend():
    from core.inference import diffusion as D

    m = _tiny()
    tp2.install(m, CPU2)
    pipe = SimpleNamespace(transformer = m, _unsloth_measured_reserve = 512)
    setattr(pipe, D.DECODE_LEND_ATTR, object())
    assert D._drop_measured_reserve_for_layer_split(pipe, _plan()) is True
    assert pipe._unsloth_measured_reserve is None and getattr(pipe, D.DECODE_LEND_ATTR) is None
    one_card = SimpleNamespace(transformer = _tiny(), _unsloth_measured_reserve = 512)
    assert D._drop_measured_reserve_for_layer_split(one_card, _plan()) is False
    assert one_card._unsloth_measured_reserve == 512
