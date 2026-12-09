# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""TP-2 over a small-host denoiser: a host whose RAM cannot hold the dense fp16 load keeps the denoiser's Linears
memory-mapped at bf16, each with a layerwise cast to fp16 (diffusion_small_host.prepare_streamed_encoder_). Each
shard casts its own copy once on its card, so Automatic TP-2 still engages on 2x T4 hosts with ~29 GB of RAM."""

from __future__ import annotations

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
from core.inference.diffusion_small_host import prepare_streamed_encoder_  # noqa: E402

CPU2 = [torch.device("cpu"), torch.device("cpu")]
T4 = (15022, 15360)
BLOCKS_MIB, ALL_MIB = 13312, 13600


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
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    return m


def _small_host(
    compute,
    keep_mapping = False,
    layers = 2,
):
    """Studio's small-host dense denoiser: bf16 storage, one layerwise cast per Linear to ``compute``."""
    m = _tiny(layers).to(torch.bfloat16)
    prepare_streamed_encoder_(m, compute, keep_mapping = keep_mapping, stored_dtype = torch.bfloat16)
    return m


def _run(m, dtype):
    g = torch.Generator().manual_seed(1)
    h, w, text = 4, 6, 5
    tokens = h * w
    img_mask = torch.zeros(1, text + tokens // 4, dtype = torch.bool)
    img_mask[:, text:] = True
    with torch.no_grad():
        return m(
            hidden_states = torch.randn(1, tokens, 16, generator = g).to(dtype),
            encoder_hidden_states = torch.randn(1, text, 48, generator = g).to(dtype),
            timestep = torch.tensor([0.7]).to(dtype),
            img_shapes = [[(1, h, w)]],
            img_mask = img_mask,
            encoder_hidden_states_mask = torch.ones(1, text, dtype = torch.bool),
            return_dict = False,
        )[0]


def _mapped_leaves(m):
    return [n for n, s in m.named_modules() if s.__dict__.get("_unsloth_mmap_streamed")]


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in (tp2.TP_ENV, tp2.TP_LORA_ENV, tp2.TP_COMPILE_ENV, tp2.TP_REDUCE_ENV):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize("keep_mapping", [False, True])
@pytest.mark.parametrize(
    "compute,tol",
    [(torch.float32, 1e-5), (torch.float16, 2e-3)],
)
def test_small_host_mapped_denoiser_shards_cast_once_and_match_the_hooked_model(
    compute, tol, keep_mapping
):
    ref = _small_host(compute, keep_mapping)
    tp = _small_host(compute, keep_mapping)
    assert any(n.startswith("transformer_blocks.") for n in _mapped_leaves(tp))
    expected = _run(ref, compute)

    assert tp2.refusal(tp, CPU2) is None
    rec = tp2.install(tp, CPU2, retire = False)
    assert rec["comm"] == "cpu"
    for card in tp.transformer_blocks[0].shards():
        for blk in card:
            for sub in blk.modules():
                # no hook and no stored-dtype weight reaches a shard: the cast happened once, on the card
                assert "_diffusers_hook" not in sub.__dict__ and "forward" not in sub.__dict__
                assert not sub.__dict__.get("_unsloth_mmap_streamed")
            assert {p.dtype for p in blk.parameters()} <= {compute, torch.float32}
            assert torch.bfloat16 not in {p.dtype for p in blk.parameters()}
    torch.testing.assert_close(_run(tp, compute), expected, rtol = tol, atol = tol)

    # the originals keep their hooks and bf16 storage until placement commits: uninstall restores the hooked model
    assert tp2.uninstall(tp) is True
    assert _mapped_leaves(tp) == _mapped_leaves(ref)
    assert tp.transformer_blocks[0].attn.to_q.weight.dtype == torch.bfloat16
    assert torch.equal(_run(tp, compute), expected)


def test_a_block_offload_hook_still_declines():
    from diffusers.hooks import HookRegistry, ModelHook

    m = _small_host(torch.float32)
    HookRegistry.check_if_exists_or_initialize(m.transformer_blocks[0]).register_hook(
        ModelHook(), "group_offloading"
    )
    why = tp2.refusal(m, CPU2)
    assert why is not None and "hooks" in why


def test_a_second_hook_on_a_mapped_linear_still_declines():
    from diffusers.hooks import HookRegistry, ModelHook

    m = _small_host(torch.float32)
    HookRegistry.check_if_exists_or_initialize(m.transformer_blocks[0].attn.to_q).register_hook(
        ModelHook(), "group_offloading"
    )
    why = tp2.refusal(m, CPU2)
    assert why is not None and "attn.to_q" in why


def test_a_layerwise_cast_outside_the_small_host_route_still_declines():
    # stock diffusers layerwise casting (no memory-mapped marker), e.g. fp8 storage: not this route's cast
    from diffusers.hooks import apply_layerwise_casting

    m = _tiny()
    apply_layerwise_casting(
        m.transformer_blocks[0].attn.to_q,
        storage_dtype = torch.bfloat16,
        compute_dtype = torch.float32,
        skip_modules_pattern = None,
        skip_modules_classes = None,
    )
    why = tp2.refusal(m, CPU2)
    assert why is not None and "hooks" in why


# Automatic on a fake 2x T4 host whose small-host route mapped the denoiser (the Kaggle 2x T4 case: ~29 GB RAM,
# text encoder kept bf16, dense fp16 load ~34.8 GB).


def _plan(**kw):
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
        estimates = {"small_host_loaded_transformer_mib": 13572},
        reasons = ("small-host route: encoders stream from memory-mapped storage",),
        stream_text_encoders = True,
        stream_transformer = True,
        resident_transformer_mib = 1873,
    )
    base.update(kw)
    return MemoryPlan(**base)


def _two_t4(monkeypatch, cards = 2):
    seen: list = []
    monkeypatch.setattr(
        mg,
        "current_selection",
        lambda: mg.MultiGpuSelection(primary = 0, secondaries = tuple(range(1, cards))),
    )
    monkeypatch.setattr(mg, "placement_refusal", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d = None: (7, 5))
    monkeypatch.setattr(tp2, "_card_free_total_mib", lambda d: T4)
    block_ids: set = set()

    def storage_mib(tensors):
        ts = list(tensors)
        return BLOCKS_MIB if block_ids and all(id(t) in block_ids for t in ts) else ALL_MIB

    monkeypatch.setattr(tp2, "_storage_mib", storage_mib)
    monkeypatch.setattr(
        tp2,
        "install",
        lambda tr, devs, comm = None, logger = None, retire = True: seen.append([str(d) for d in devs])
        or {"devices": [str(d) for d in devs]},
    )

    def pipe():
        tr = _small_host(torch.float16)
        block_ids.update(
            id(t) for b in tr.transformer_blocks for t in (*b.parameters(), *b.buffers())
        )
        return SimpleNamespace(
            transformer = tr,
            _unsloth_small_host = {
                "components": {
                    "transformer": "memory-mapped bfloat16, layerwise cast to float16 (13569 MiB)"
                }
            },
        )

    return seen, pipe


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *args):
        self.lines.append(msg % args if args else msg)

    warning = info


def test_auto_engages_on_a_small_host_mapped_denoiser_over_two_t4(monkeypatch):
    seen, pipe = _two_t4(monkeypatch)
    p, plan, log = pipe(), _plan(), _Log()
    out = tp2.engage_for_plan(p, plan, log)
    assert seen == [["cuda:0", "cuda:1"]], log.lines
    assert (
        out is not plan and out.stream_transformer is False and out.resident_transformer_mib is None
    )
    assert out.offload_policy == "group" and out.stream_text_encoders is True
    assert not any("not engaged" in line for line in log.lines)


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch_keeps_the_small_host_plan(monkeypatch, value):
    seen, pipe = _two_t4(monkeypatch)
    monkeypatch.setenv(tp2.TP_ENV, value)
    plan = _plan()
    assert tp2.engage_for_plan(pipe(), plan) is plan
    assert seen == []


def test_one_card_keeps_the_small_host_plan(monkeypatch):
    seen, pipe = _two_t4(monkeypatch, cards = 1)
    plan = _plan()
    assert tp2.engage_for_plan(pipe(), plan) is plan
    assert seen == []


@pytest.mark.parametrize("compute,ratio", [(torch.float16, 0), (torch.float32, 1)])
def test_fit_prices_mapped_shards_at_their_compute_dtype(monkeypatch, compute, ratio):
    # bf16 storage cast to fp32 doubles each shard on its card; to fp16 it keeps the stored size
    m = _small_host(compute, layers = 4)
    mapped = sum(
        t.nbytes
        for b in m.transformer_blocks
        for s in b.modules()
        if s.__dict__.get("_unsloth_mmap_streamed")
        for t in s.parameters(recurse = False)
        if t.dtype == torch.bfloat16
    )
    assert tp2._cast_delta_bytes(m.transformer_blocks) == mapped * ratio
    raw_mib = tp2._storage_mib(
        t for b in m.transformer_blocks for t in (*b.parameters(), *b.buffers())
    )
    raw_shard = -(-raw_mib // 2)
    monkeypatch.setattr(mg, "replica_working_mib", lambda tr: 0)
    monkeypatch.setattr(mg, "_replica_reserve_mib", lambda free, total: 0)
    # card 1 holds only its shard: free memory for the stored-size shard fits only when no cast grows it
    monkeypatch.setattr(
        tp2, "_card_free_total_mib", lambda d: (10**6, 10**6) if d == "c0" else (raw_shard, 10**6)
    )
    why = tp2.fit_refusal(m, ["c0", "c1"])
    assert (why is None) == (ratio == 0), why


def test_lora_stays_blocked_on_a_tensor_parallel_mapped_denoiser(monkeypatch):
    # its prologue / epilogue Linears stay mapped and hooked on the first card: adapters there would run in bf16
    from core.inference import diffusion

    m = _small_host(torch.float16)
    tp2.install(m, CPU2)
    assert tp2.carries_loras(m)
    pipe = SimpleNamespace(
        transformer = m,
        _unsloth_small_host = {
            "components": {
                "transformer": "memory-mapped bfloat16, layerwise cast to float16 (1 MiB)"
            }
        },
    )
    why = diffusion._lora_load_block_reason(pipe)
    assert why is not None and "small-host route" in why
