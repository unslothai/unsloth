# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CUDA-graph decode (forced on / off per test through _decode_graphs.ENABLED): a replayed step is bit for bit the eager step
(greedy tokens and raw logits, 16-bit and 4-bit, batch 1 and a left-padded batch), graphs are
re-captured when LoRA weights change between generate() calls, and the KV cache may grow."""

import types

import pytest

import unsloth  # noqa: F401  (must precede transformers)
from unsloth import FastLanguageModel
import torch

import unsloth.models._decode_graphs as G
from unsloth.kernels import utils as kernel_utils

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")
MODELS = (
    "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
    "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-Coder",
)
PROMPTS = [
    "Once upon a time there was",
    "The capital of France is Paris and",
    "def f(x):",
    "1, 2, 3,",
]


def _load(
    name,
    load_in_4bit,
    lora = False,
):
    model, tok = FastLanguageModel.from_pretrained(
        name, max_seq_length = 2048, load_in_4bit = load_in_4bit
    )
    if lora:
        model = FastLanguageModel.get_peft_model(
            model, r = 8, lora_alpha = 16, random_state = 0,
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )  # fmt: skip
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _causal(model):
    base = getattr(model, "base_model", model)
    return base.model if hasattr(base, "model") and hasattr(base.model, "lm_head") else model


def _generate(
    model,
    tok,
    enc,
    enabled,
    monkeypatch,
    new = 40,
):
    monkeypatch.setattr(G, "ENABLED", enabled)
    out = model.generate(
        **enc, max_new_tokens = new, min_new_tokens = new, do_sample = False, use_cache = True,
        pad_token_id = tok.pad_token_id, output_logits = True, return_dict_in_generate = True,
    )  # fmt: skip
    return out.sequences.cpu(), torch.stack(out.logits).cpu()


def _plain(
    model,
    tok,
    enc,
    new = 20,
):
    return model.generate(
        **enc,
        max_new_tokens = new,
        min_new_tokens = new,
        do_sample = False,
        pad_token_id = tok.pad_token_id,
    )


def _manual_loop(
    model,
    ids,
    enabled,
    monkeypatch,
    steps = 12,
    start = None,
):
    monkeypatch.setattr(G, "ENABLED", enabled)
    with torch.inference_mode():
        out = model(ids, use_cache = True, return_dict = True)
        past, nxt, logits = out.past_key_values, out.logits[:, -1:].argmax(-1), []
        for i in range(steps):
            p = (ids.shape[1] if start is None else start) + i
            pos = torch.full((ids.shape[0], 1), p, device = "cuda", dtype = torch.long)
            out = model(
                nxt, past_key_values = past, position_ids = pos, use_cache = True, return_dict = True
            )
            past = out.past_key_values
            logits.append(out.logits[:, -1].float().cpu())
            nxt = out.logits[:, -1:].argmax(-1)
    return torch.stack(logits)


@cuda
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("load_in_4bit", [False, True])
@pytest.mark.parametrize("bsz", [1, 4])
def test_graph_decode_is_bitwise_eager(name, load_in_4bit, bsz, monkeypatch):
    model, tok = _load(name, load_in_4bit)
    enc = tok(PROMPTS[:bsz], return_tensors = "pt", padding = True).to("cuda")
    eager = _generate(model, tok, enc, False, monkeypatch)
    before = G.stats(_causal(model)).get("replays", 0)
    graph = _generate(model, tok, enc, True, monkeypatch)
    stats = G.stats(_causal(model))
    assert stats["disabled"] is None, stats
    # Every step but the first (eager: it fills the cache) was replayed.
    assert stats["replays"] - before == 40 - 2
    assert torch.equal(eager[0], graph[0])
    assert torch.equal(eager[1], graph[1])
    # generate() calls that return no cache reuse the buffers and the captured step.
    _plain(model, tok, enc)
    captures = G.stats(_causal(model))["captures"]
    _plain(model, tok, enc)
    assert G.stats(_causal(model))["captures"] == captures
    again = _generate(model, tok, enc, True, monkeypatch)
    assert torch.equal(eager[1], again[1])


@cuda
@pytest.mark.parametrize("bsz", [1, 4])
def test_qwen2_sliding_window_graph_decode_is_bitwise_eager(bsz, monkeypatch):
    """Past the sliding window, replay attends over the same trailing window as eager."""
    model, tok = _load(MODELS[2], False)
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and hasattr(config, "sliding_window"):
            config.sliding_window = 16
    enc = tok(PROMPTS[:bsz], return_tensors = "pt", padding = True).to("cuda")
    eager = _generate(model, tok, enc, False, monkeypatch)
    before = G.stats(_causal(model)).get("replays", 0)
    graph = _generate(model, tok, enc, True, monkeypatch)
    stats = G.stats(_causal(model))
    assert stats["disabled"] is None, stats
    assert stats["replays"] - before == 40 - 2
    assert torch.equal(eager[0], graph[0])
    assert torch.equal(eager[1], graph[1])


@cuda
def test_returned_cache_is_not_overwritten(monkeypatch):
    """A cache handed back by generate(return_dict_in_generate=True) keeps its values through a
    later generate(): the persistent buffers it views are released to the caller."""
    model, tok = _load(MODELS[0], False)
    monkeypatch.setattr(G, "ENABLED", True)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    out = model.generate(
        **enc,
        max_new_tokens = 20,
        do_sample = False,
        pad_token_id = tok.pad_token_id,
        return_dict_in_generate = True,
    )
    K, V = out.past_key_values[0]
    kept = K.clone(), V.clone()
    other = tok(PROMPTS[1:2], return_tensors = "pt").to("cuda")
    _plain(model, tok, other)
    assert torch.equal(K, kept[0]) and torch.equal(V, kept[1])


@cuda
def test_shift_labels_decode_loss(monkeypatch):
    model, tok = _load(MODELS[0], False)
    ids = tok(PROMPTS[:1], return_tensors = "pt").input_ids.to("cuda")

    def losses(enabled):
        monkeypatch.setattr(G, "ENABLED", enabled)
        with torch.inference_mode():
            out = model(ids, use_cache = True, return_dict = True)
            past, nxt, res = out.past_key_values, out.logits[:, -1:].argmax(-1), []
            for i in range(6):
                pos = torch.full((1, 1), ids.shape[1] + i, device = "cuda", dtype = torch.long)
                out = model(
                    nxt,
                    past_key_values = past,
                    position_ids = pos,
                    use_cache = True,
                    return_dict = True,
                    shift_labels = torch.full((1, 1), 7, device = "cuda", dtype = torch.long),
                )
                past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
                res.append(out.loss)
        return res

    eager, graph = losses(False), losses(True)
    assert all(l is not None for l in graph)
    assert all(torch.equal(a, b) for a, b in zip(eager, graph))


QUANT_TENSORS = ("absmax", "code", "offset", "state2.absmax", "state2.code")


def _quant_owner(state, field):
    return (state.state2 if field.startswith("state2.") else state), field.rpartition(".")[2]


@pytest.mark.parametrize("field", QUANT_TENSORS)
def test_every_quant_state_tensor_is_part_of_the_graph_key(field):
    """Tensor parallel rollouts gather a new 4-bit copy: any one of these can move while the others do not."""
    nested = types.SimpleNamespace(absmax = torch.ones(2), code = torch.ones(256))
    state = types.SimpleNamespace(
        absmax = torch.ones(8), code = torch.ones(16), offset = torch.ones(1), state2 = nested
    )
    before = G._quant_ident(state)
    assert G._quant_ident(state) == before
    owner, name = _quant_owner(state, field)
    old = getattr(owner, name)
    setattr(owner, name, old.clone())
    assert G._quant_ident(state) != before


def test_a_moved_fp8_scale_is_part_of_the_graph_key():
    scale = torch.ones(8)
    assert G._quant_ident(scale) == G._quant_ident(scale) != G._quant_ident(scale.clone())


def test_int8_codes_are_part_of_the_graph_key():
    state = types.SimpleNamespace(wq = torch.ones(8, dtype = torch.int8), ws = torch.ones(8), _key = (1, 2))
    before = G._quant_ident(state)
    state._key = (3, 4)  # bookkeeping: no new capture
    state._unsloth_gemv_plan = [0, (torch.ones(2),)]
    assert G._quant_ident(state) == before
    state.wq = state.wq.clone()
    assert G._quant_ident(state) != before


def test_a_state_without_tensors_is_keyed_by_identity():
    state = types.SimpleNamespace(shape = (4, 4))
    assert G._quant_ident(state) == id(state) and G._quant_ident(None) == id(None)


@cuda
@pytest.mark.parametrize("field", QUANT_TENSORS)
def test_moved_quant_state_recaptures(field, monkeypatch):
    model, tok = _load(MODELS[1], True)
    ids = tok(PROMPTS[:1], return_tensors = "pt").input_ids.to("cuda")
    eager = _manual_loop(model, ids, False, monkeypatch)
    assert torch.equal(eager, _manual_loop(model, ids, True, monkeypatch))
    states = [getattr(p, "quant_state", None) for p in model.parameters()]
    owners = [_quant_owner(state, field) for state in states if state is not None]
    old = [getattr(owner, name) for owner, name in owners]
    assert old
    for (owner, name), tensor in zip(owners, old):
        setattr(owner, name, tensor.clone())
    for tensor in old:  # freed, and written by someone else
        tensor.fill_(float("nan") if tensor.is_floating_point() else 0)
    captures = G.stats(_causal(model))["captures"]
    assert torch.equal(eager, _manual_loop(model, ids, True, monkeypatch))
    assert G.stats(_causal(model))["captures"] > captures


@cuda
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("stale_control", [False, True])
def test_lora_change_between_generations_recaptures(name, stale_control, monkeypatch):
    """GRPO: optimizer step, in-place adapter edit, adapter disabled between decodes; stale_control
    re-makes the decode casts at new addresses behind a pinned fingerprint, so old graphs replay
    old casts; proving the in-place refresh keeps graphs on the live adapter."""
    model, tok = _load(name, False, lora = True)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    ids = enc.input_ids
    _plain(model, tok, enc)
    _manual_loop(model, ids, True, monkeypatch)
    if stale_control:
        pinned = G._state(_causal(model)).fingerprint
        monkeypatch.setattr(G, "_fingerprint", lambda *a: pinned)
        monkeypatch.setattr(kernel_utils, "_refresh_lora_cast", lambda *a: False)
    params = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    # for_training() frees the graphs; keep them here, so the fingerprint alone must catch the edits.
    monkeypatch.setattr(G, "release_for_training", lambda model: None)
    FastLanguageModel.for_training(model)
    opt = torch.optim.SGD(params, lr = 1.0)
    for p in params:
        p.grad = torch.randn_like(p) * 0.05
    opt.step()
    opt.zero_grad(set_to_none = True)
    FastLanguageModel.for_inference(model)
    _plain(model, tok, enc)
    eager = _manual_loop(model, ids, False, monkeypatch)
    graph = _manual_loop(model, ids, True, monkeypatch)
    if stale_control:
        assert not torch.equal(eager, graph)
        return
    assert torch.equal(eager, graph)
    with torch.no_grad():
        for p in params:
            p.mul_(-1.0)
    assert torch.equal(
        _manual_loop(model, ids, False, monkeypatch), _manual_loop(model, ids, True, monkeypatch)
    )
    with model.disable_adapter():
        assert torch.equal(
            _manual_loop(model, ids, False, monkeypatch),
            _manual_loop(model, ids, True, monkeypatch),
        )


@cuda
@pytest.mark.parametrize("load_in_4bit", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_generate_decodes_a_hotswapped_adapter(enabled, load_in_4bit, monkeypatch, tmp_path):
    """hotswap_adapter writes through `.data`: the next generate() decodes the new adapter."""
    from peft.utils.hotswap import hotswap_adapter

    model, tok = _load(MODELS[0], load_in_4bit, lora = True)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    lora_B = [p for n, p in model.named_parameters() if "lora_B" in n]
    first = [p.detach().clone() for p in lora_B]
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in lora_B:
            p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    model.save_pretrained(tmp_path)
    with torch.no_grad():
        for p, value in zip(lora_B, first):
            p.copy_(value)
    old = _generate(model, tok, enc, enabled, monkeypatch)
    hotswap_adapter(model, str(tmp_path), adapter_name = "default")
    live = _generate(model, tok, enc, enabled, monkeypatch)
    for p in model.parameters():
        p.__dict__.pop("_fast_lora", None)
    fresh = _generate(model, tok, enc, enabled, monkeypatch)
    assert not torch.equal(old[1], fresh[1])
    assert torch.equal(live[0], fresh[0]) and torch.equal(live[1], fresh[1])


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("stale, keep", [(False, "1"), (True, "1"), (False, "auto")])
def test_kept_graphs_replay_updated_adapters_after_optimizer_steps(stale, keep, monkeypatch):
    """RL loop with graphs kept: no capture after round one, bit-exact to eager; freed cuBLAS
    workspaces re-capture; stale=True re-makes casts behind a pinned fingerprint, which the
    comparison must catch; auto keeps graphs since CUDA VMM KV caches sleep through training."""
    from unsloth.models import _decode_vmm as V

    monkeypatch.setenv("UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING", keep)
    if keep == "auto" and not V.available(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("CUDA virtual memory management")
    sleeps = V.SLEEPS
    model, tok = _load(MODELS[1], False, lora = True)
    ids = tok(PROMPTS[:2], return_tensors = "pt", padding = True).input_ids.to("cuda")
    causal = _causal(model)
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = 1e-2, fused = True)
    captures = []
    for r in range(3):
        FastLanguageModel.for_inference(model)
        eager = _manual_loop(model, ids, False, monkeypatch)
        before = G.stats(causal).get("captures", 0)
        graph = _manual_loop(model, ids, True, monkeypatch)
        captures.append(G.stats(causal)["captures"] - before)
        if stale and r > 0:
            assert not torch.equal(eager, graph)
            return
        assert torch.equal(eager, graph), r
        if stale and r == 0:
            pinned = G._state(causal).fingerprint
            monkeypatch.setattr(G, "_fingerprint", lambda *a: pinned)
            monkeypatch.setattr(kernel_utils, "_refresh_lora_cast", lambda *a: False)
        FastLanguageModel.for_training(model)
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        if r == 1:
            torch._C._cuda_clearCublasWorkspaces()
    assert not stale
    assert captures == [1, 0, 1], captures
    if keep == "auto":
        assert V.SLEEPS > sleeps


@cuda
def test_manual_decode_loop_grows_cache(monkeypatch):
    """Direct forward calls (no generate() length hint): the cache grows past its first allocation
    (new addresses), and the graphs re-capture instead of replaying the old buffers."""
    model, tok = _load(MODELS[0], False)
    ids = tok(PROMPTS[:1], return_tensors = "pt").input_ids.to("cuda")

    def loop(enabled, steps = 800):
        monkeypatch.setattr(G, "ENABLED", enabled)
        with torch.inference_mode():
            out = model(ids, use_cache = True, return_dict = True)
            past, nxt, logits = out.past_key_values, out.logits[:, -1:].argmax(-1), []
            for i in range(steps):
                pos = torch.full((1, 1), ids.shape[1] + i, device = "cuda", dtype = torch.long)
                out = model(
                    nxt, past_key_values = past, position_ids = pos, use_cache = True, return_dict = True
                )
                past = out.past_key_values
                logits.append(out.logits[:, -1].float().cpu())
                nxt = out.logits[:, -1:].argmax(-1)
        return torch.stack(logits)

    eager = loop(False)
    stats0 = dict(G.stats(_causal(model)))
    graph = loop(True)
    stats = G.stats(_causal(model))
    assert stats["captures"] - stats0.get("captures", 0) >= 2, stats
    assert torch.equal(eager, graph)


@cuda
def test_manual_loop_adapter_toggle_and_merge(monkeypatch):
    """Decode loops outside generate(): each prefill re-checks the fingerprint, so a disabled or
    merged adapter is never replayed from graphs captured with it active."""
    model, tok = _load(MODELS[0], False, lora = True)
    ids = tok(PROMPTS[:1], return_tensors = "pt").input_ids.to("cuda")
    assert torch.equal(
        _manual_loop(model, ids, False, monkeypatch), _manual_loop(model, ids, True, monkeypatch)
    )
    with model.disable_adapter():
        assert torch.equal(
            _manual_loop(model, ids, False, monkeypatch),
            _manual_loop(model, ids, True, monkeypatch),
        )
    model.merge_adapter()
    try:
        assert torch.equal(
            _manual_loop(model, ids, False, monkeypatch),
            _manual_loop(model, ids, True, monkeypatch),
        )
    finally:
        model.unmerge_adapter()
    assert torch.equal(
        _manual_loop(model, ids, False, monkeypatch), _manual_loop(model, ids, True, monkeypatch)
    )


@cuda
def test_explicit_positions_past_rope_table(monkeypatch):
    """Positions past the RoPE rows the graphs were sized for run eagerly (the eager step grows the
    table), and the graphs re-capture against the new table."""
    model, tok = _load(MODELS[0], False)
    ids = tok(PROMPTS[:1], return_tensors = "pt").input_ids.to("cuda")
    _manual_loop(model, ids, True, monkeypatch)
    far = 40000
    eager = _manual_loop(model, ids, False, monkeypatch, start = far)
    graph = _manual_loop(model, ids, True, monkeypatch, start = far)
    assert torch.equal(eager, graph)
    assert torch.equal(
        _manual_loop(model, ids, False, monkeypatch), _manual_loop(model, ids, True, monkeypatch)
    )


@cuda
def test_release_drops_graphs_and_buffers(monkeypatch):
    model, tok = _load(MODELS[0], False, lora = True)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    _generate(model, tok, enc, True, monkeypatch)
    G.release(model)
    assert G.stats(_causal(model))["graphs"] == 0
    assert not any("_unsloth_graph_buffers" in m.__dict__ for m in model.modules())
    torch.cuda.empty_cache()
    assert torch.equal(
        _generate(model, tok, enc, False, monkeypatch)[1],
        _generate(model, tok, enc, True, monkeypatch)[1],
    )


@cuda
def test_ineligible_generation_frees_graphs_and_recovers(monkeypatch):
    """Compare mode: a generation the graphs cannot serve (here a DoRA adapter, faked) frees the
    captured steps, and the next eligible generation is graphed again instead of eager for good."""
    model, tok = _load(MODELS[0], False, lora = True)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    causal = _causal(model)
    eager = _generate(model, tok, enc, False, monkeypatch)
    # _plain returns no cache, so generate() keeps the captured steps (a returned one releases them).
    monkeypatch.setattr(G, "ENABLED", True)
    _plain(model, tok, enc)
    assert G.stats(causal)["graphs"] >= 1
    plain = kernel_utils._has_active_dora_adapter
    monkeypatch.setattr(kernel_utils, "_has_active_dora_adapter", lambda proj: True)
    replays = G.stats(causal)["replays"]
    _plain(model, tok, enc)
    stats = G.stats(causal)
    assert stats["graphs"] == 0 and stats["replays"] == replays, stats
    assert stats["disabled"] is None, stats
    monkeypatch.setattr(kernel_utils, "_has_active_dora_adapter", plain)
    graph = _generate(model, tok, enc, True, monkeypatch)
    assert G.stats(causal)["replays"] > replays
    assert torch.equal(graph[1], eager[1])


@cuda
def test_failed_capture_joins_the_side_stream(monkeypatch):
    """A capture failing in warmup still joins the side stream before the eager fallback."""
    model, tok = _load(MODELS[0], False)
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    joins = []
    wait = torch.cuda.Stream.wait_stream

    def spy(self, other):
        joins.append((self, other))
        return wait(self, other)

    def fail(*args, **kwargs):
        raise RuntimeError("injected warmup failure")

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", spy)
    monkeypatch.setattr(G, "_run_step", fail)
    eager = _generate(model, tok, enc, False, monkeypatch)
    graph = _generate(model, tok, enc, True, monkeypatch)
    side = G._state(_causal(model)).stream
    assert side is not None and any(
        other is side and self is not side for self, other in joins
    ), joins
    assert torch.equal(eager[1], graph[1])


@cuda
def test_steps_counter_present():
    # The adapter-change check keys on this counter (bumped by every optimizer step).
    assert isinstance(kernel_utils._OPTIMIZER_STEPS, int)


def test_graph_statics_are_per_thread():
    """A capture's statics are invisible to another thread's (or model's) eager decode."""
    import threading

    seen = []
    G._TLS.statics = object()
    try:
        t = threading.Thread(target = lambda: seen.append(G.static()))
        t.start()
        t.join()
    finally:
        G._TLS.statics = None
    assert seen == [None] and G.static() is None
