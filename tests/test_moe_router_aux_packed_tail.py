# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed (padding-free) row padded to pad_to_multiple_of has no attention_mask, so its filler tail must not
enter the MoE load-balancing loss: the loss and router gradients equal an unpacked batch's over the same
documents. Without a tail nothing changes."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.context_parallel import _forward_globals
from unsloth.models import moe_router_aux

transformers = pytest.importorskip("transformers")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

_LENS = (5, 9, 7)
_TAIL = 11
_E, _K = 8, 2


def _install(model):
    install = getattr(moe_router_aux, "install_packed_router_aux_mask", None)
    return False if install is None else install(model)


def _model(seed = 1):
    config = Qwen3MoeConfig(
        vocab_size = 97,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = _E,
        num_experts_per_tok = _K,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        output_router_logits = True,
        router_aux_loss_coef = 0.01,
        max_position_embeddings = 128,
        pad_token_id = 0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    return Qwen3MoeForCausalLM(config).eval()


@pytest.fixture
def restore_globals():
    from transformers.models.mixtral import modeling_mixtral

    scope = _forward_globals(_model())
    saved = scope["load_balancing_loss_func"]
    saved_mixtral = modeling_mixtral.load_balancing_loss_func
    yield
    scope["load_balancing_loss_func"] = saved
    modeling_mixtral.load_balancing_loss_func = saved_mixtral
    state = getattr(moe_router_aux, "_PACKED_ROWS", None)
    if state is not None:
        state.value = None


def _packed(tail):
    g = torch.Generator().manual_seed(0)
    ids = torch.cat([torch.randint(1, 97, (n,), generator = g) for n in _LENS])
    pos = torch.cat([torch.arange(n) for n in _LENS])
    if tail:
        ids = torch.cat([ids, torch.zeros(tail, dtype = torch.long)])
        pos = torch.cat([pos, torch.zeros(tail, dtype = torch.long)])
    return dict(
        input_ids = ids[None],
        position_ids = pos[None],
        packed_seq_lengths = torch.tensor(_LENS, dtype = torch.int32),
    )


def _gate_grads(model):
    return [p.grad.clone() for n, p in model.named_parameters() if n.endswith("mlp.gate.weight")]


def _run(model, batch):
    model.zero_grad()
    out = model(**batch, output_router_logits = True)
    out.aux_loss.backward()
    return out, _gate_grads(model)


def _reference(model, batch):
    """Unpacked semantics: the same router logits, real rows only, through transformers' own loss."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    real = sum(_LENS)
    model.zero_grad()
    out = model(**batch, output_router_logits = True)
    rows = tuple(r[:real] for r in out.router_logits)
    fn = modeling_qwen3_moe.load_balancing_loss_func
    fn = getattr(fn, "_unsloth_packed_mask_original", fn)
    aux = fn(rows, _E, _K, None)
    aux.backward()
    return aux, _gate_grads(model)


def test_packed_tail_aux_and_router_grads_match_unpacked(restore_globals):
    model = _model()
    _install(model)  # main has no installer: the comparison below shows the tail leaking in
    batch = _packed(_TAIL)
    out, grads = _run(model, batch)
    ref, ref_grads = _reference(model, batch)
    assert torch.allclose(out.aux_loss, ref, rtol = 1e-6, atol = 1e-7), (
        out.aux_loss.item(),
        ref.item(),
    )
    for a, b in zip(grads, ref_grads):
        assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-8)


def test_padded_unpacked_batch_equals_packed_tail(restore_globals):
    """Same documents as a right-padded batch with an attention mask (eager attention: same router inputs
    only when every row sees its own document, so compare the loss over the packed row's router logits)."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    model = _model()
    _install(model)
    batch = _packed(_TAIL)
    out = model(**batch, output_router_logits = True)
    real = sum(_LENS)
    width = max(_LENS)
    padded, mask = [], torch.zeros(len(_LENS), width, dtype = torch.long)
    for i, n in enumerate(_LENS):
        mask[i, :n] = 1
    for r in out.router_logits:
        rows = torch.zeros(len(_LENS) * width, _E)
        start = 0
        for i, n in enumerate(_LENS):
            rows[i * width : i * width + n] = r[start : start + n]
            start += n
        padded.append(rows)
    fn = modeling_qwen3_moe.load_balancing_loss_func
    fn = getattr(fn, "_unsloth_packed_mask_original", fn)
    unpacked = fn(tuple(padded), _E, _K, mask)
    assert torch.allclose(out.aux_loss, unpacked, rtol = 1e-6, atol = 1e-7)
    assert real < out.router_logits[0].shape[0]


def test_no_tail_is_bitwise_unchanged(restore_globals):
    batch = _packed(0)
    before, before_grads = _run(_model(), batch)
    model = _model()
    assert _install(model)
    after, after_grads = _run(model, batch)
    assert torch.equal(before.aux_loss, after.aux_loss)
    for a, b in zip(before_grads, after_grads):
        assert torch.equal(a, b)


def test_unpacked_forward_is_bitwise_unchanged(restore_globals):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 97, (2, 9), generator = g)
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    before, before_grads = _run(_model(), dict(input_ids = ids, attention_mask = mask))
    model = _model()
    assert _install(model)
    after, after_grads = _run(model, dict(input_ids = ids, attention_mask = mask))
    assert torch.equal(before.aux_loss, after.aux_loss)
    for a, b in zip(before_grads, after_grads):
        assert torch.equal(a, b)


def test_kill_switch_keeps_previous_behavior(restore_globals, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_AUX_PACKED_MASK", "0")
    model = _model()
    assert not _install(model)
    batch = _packed(_TAIL)
    out, _ = _run(model, batch)
    ref, _ = _reference(model, batch)
    assert not torch.allclose(out.aux_loss, ref, rtol = 1e-4, atol = 1e-5)


def test_composes_with_statistics_wrapper():
    """transformers < 5.16 installs the statistics form first; the tail mask reaches it."""
    if not hasattr(moe_router_aux, "_packed_mask_load_balancing_loss"):
        pytest.fail("install_packed_router_aux_mask is missing")
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    base = modeling_qwen3_moe.load_balancing_loss_func
    base = getattr(base, "_unsloth_packed_mask_original", base)
    fn = moe_router_aux._packed_mask_load_balancing_loss(
        moe_router_aux._statistics_load_balancing_loss(base)
    )
    g = torch.Generator().manual_seed(4)
    real, total = 21, 32
    logits = tuple(torch.randn(total, _E, generator = g).requires_grad_(True) for _ in range(3))
    for t in logits:
        setattr(t, moe_router_aux._TAG, (real, total))
    got = fn(logits, _E, _K, None)
    want = base(tuple(t[:real] for t in logits), _E, _K, None)
    assert torch.allclose(got, want, rtol = 1e-6, atol = 1e-7)
    got_grads = torch.autograd.grad(got, logits)
    want_grads = torch.autograd.grad(want, logits)
    for a, b in zip(got_grads, want_grads):
        assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-8)
        assert a[real:].abs().max() == 0


def test_tail_is_sliced_not_masked(restore_globals):
    """transformers < 5.16's masked path divides by a float16 count that overflows: hand the original the
    real-token prefix and no mask."""
    seen = []

    def original(
        gate_logits,
        num_experts = None,
        top_k = 2,
        attention_mask = None,
    ):
        seen.append(([g.shape[0] for g in gate_logits], attention_mask))
        return torch.zeros(())

    fn = moe_router_aux._packed_mask_load_balancing_loss(original)
    logits = tuple(torch.randn(32, _E) for _ in range(3))
    for t in logits:
        setattr(t, moe_router_aux._TAG, (21, 32))
    fn(logits, _E, _K, None)
    assert seen == [([21, 21, 21], None)]


def test_other_signatures_are_left_alone(restore_globals):
    """A family whose loss takes extra arguments (num_keys) keeps its own function: no TypeError."""
    model = _model()
    scope = _forward_globals(model)
    current = scope["load_balancing_loss_func"]

    def five_args(
        gate_logits,
        num_experts = None,
        num_keys = None,
        top_k = 2,
        attention_mask = None,
    ):
        return current(gate_logits, num_experts, top_k, attention_mask)

    scope["load_balancing_loss_func"] = five_args
    assert not _install(model)
    assert scope["load_balancing_loss_func"] is five_args


def test_failed_forward_does_not_leak_the_row(restore_globals):
    """A forward that raises after the decoder ran leaves no packed row for the next loss on this thread."""
    model = _model()
    assert _install(model)
    batch = _packed(_TAIL)
    bad = dict(batch, labels = torch.zeros(1, 3, dtype = torch.long))
    with pytest.raises(Exception):
        model(**bad, output_router_logits = True)
    assert getattr(moe_router_aux._PACKED_ROWS, "value", None) is None


def test_composite_owner_reads_coefficient_from_text_config():
    """A composite (Qwen3.5 MoE) has no router_aux_loss_coef attribute; the owner is the module whose
    forward calls load_balancing_loss_func."""
    from types import SimpleNamespace

    class Composite(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(text_config = SimpleNamespace(router_aux_loss_coef = 0.01))
            self.model = torch.nn.Linear(2, 2)

        def forward(self, x):
            return load_balancing_loss_func(x)  # noqa: F821  (only its name is inspected)

    composite = Composite()
    wrapper = torch.nn.Sequential(composite)
    assert (
        moe_router_aux._router_loss_owner(wrapper) is None
    )  # no callable in this module's globals
    globals()["load_balancing_loss_func"] = lambda g, n = None, k = 2, m = None: 0
    try:
        assert moe_router_aux._router_loss_owner(wrapper) is composite
    finally:
        del globals()["load_balancing_loss_func"]


def test_statistics_install_after_packing_keeps_both(restore_globals):
    """Packing installed first (one model) does not stop the statistics form for a later model."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    model = _model()
    scope = _forward_globals(model)
    base = scope["load_balancing_loss_func"]
    base = getattr(base, "_unsloth_packed_mask_original", base)
    base = getattr(base, "_unsloth_statistics_original", base)
    scope["load_balancing_loss_func"] = base
    assert _install(model)
    installed = moe_router_aux.install_statistics_load_balancing_loss(_model())
    current = scope["load_balancing_loss_func"]
    inner = current._unsloth_packed_mask_original
    if "one_hot" in base.__code__.co_names:
        assert installed and inner._unsloth_statistics_original is base
    else:
        assert not installed and inner is base
    assert modeling_qwen3_moe is not None


def test_context_parallel_shards_exclude_the_tail(monkeypatch):
    """Under Ulysses cp the lengths stay global: each shard masks its tokens at or past their sum, so the
    statistics summed over the shards equal one process's over the real rows."""
    from types import SimpleNamespace

    from unsloth import context_parallel
    from unsloth.models.pp_native import _load_balancing_from_statistics, _router_statistics

    real, total, size = 21, 32, 2
    rows = total // size
    g = torch.Generator().manual_seed(5)
    logits = [torch.randn(total, _E, generator = g).requires_grad_(True) for _ in range(3)]
    summed = []

    class _Sum:
        @staticmethod
        def apply(stats, group):
            summed.append(stats)
            return stats

    monkeypatch.setattr(context_parallel, "_SumOverGroup", _Sum)
    fn = context_parallel._cp_load_balancing_loss(lambda *a: None)
    for rank in range(size):
        manager = SimpleNamespace(
            router_aux_scale = 1.0,
            size = size,
            in_training_step = True,
            packed_seq_lengths = torch.tensor(_LENS, dtype = torch.int32),
            mesh = SimpleNamespace(get_local_rank = lambda r = rank: r, get_group = lambda: None),
            real_token_mask = lambda n: None,
        )
        monkeypatch.setattr(context_parallel, "_ACTIVE_MANAGER", manager)
        fn(tuple(t[rank * rows : (rank + 1) * rows] for t in logits), _E, _K, None)
    want = _router_statistics(tuple(t[:real] for t in logits), _E, _K, None)
    torch.testing.assert_close(summed[0] + summed[1], want)
    torch.testing.assert_close(
        _load_balancing_from_statistics(summed[0] + summed[1], _E),
        _load_balancing_from_statistics(want, _E),
    )


def test_fused_lm_head_loss_gets_the_prefix(restore_globals):
    """TRL's fused LM head (loss_type="dft") calls Mixtral's loss, not the CausalLM forward's."""
    from transformers.models.mixtral import modeling_mixtral

    saved = modeling_mixtral.load_balancing_loss_func
    saved = getattr(saved, "_unsloth_packed_mask_original", saved)
    modeling_mixtral.load_balancing_loss_func = saved
    try:
        model = _model()
        assert _install(model)
        fn = modeling_mixtral.load_balancing_loss_func
        assert fn._unsloth_packed_mask_original is saved
        batch = _packed(_TAIL)
        seen = {}

        def fused_forward(**kwargs):
            # TRL's fused head replaces the CausalLM forward: backbone, then Mixtral's loss.
            kwargs.pop("packed_seq_lengths", None)
            out = model.model(**kwargs)
            seen["logits"] = out.router_logits
            return fn(out.router_logits, _E, _K, None)

        model.forward = fused_forward
        got = model(**batch, output_router_logits = True)
        want = saved(tuple(r[: sum(_LENS)] for r in seen["logits"]), _E, _K, None)
        torch.testing.assert_close(got, want)
    finally:
        modeling_mixtral.load_balancing_loss_func = saved


def test_statistics_install_leaves_context_parallel_chain(restore_globals):
    """A context parallel wrapper outermost (it copies the packed marker) is never replaced."""
    model = _model()
    scope = _forward_globals(model)
    sentinel = lambda gate_logits, num_experts = None, top_k = 2, attention_mask = None: 0  # noqa: E731
    sentinel._unsloth_cp_original = scope["load_balancing_loss_func"]
    sentinel._unsloth_packed_mask_original = scope["load_balancing_loss_func"]
    scope["load_balancing_loss_func"] = sentinel
    assert not moe_router_aux.install_statistics_load_balancing_loss(_model())
    assert scope["load_balancing_loss_func"] is sentinel


def test_causal_lm_dropping_kwargs_still_excludes_the_tail(restore_globals):
    """Qwen2-MoE's CausalLM (transformers 4.x) does not pass **kwargs to self.model: the CausalLM records."""
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
    from transformers.models.qwen2_moe import modeling_qwen2_moe

    config = Qwen2MoeConfig(
        vocab_size = 97,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        shared_expert_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = _E,
        num_experts_per_tok = _K,
        output_router_logits = True,
        router_aux_loss_coef = 0.01,
        max_position_embeddings = 128,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen2MoeForCausalLM(config).eval()
    scope = _forward_globals(model)
    saved = scope["load_balancing_loss_func"]
    base = getattr(saved, "_unsloth_packed_mask_original", saved)
    scope["load_balancing_loss_func"] = base
    try:
        assert _install(model)
        out = model(**_packed(_TAIL), output_router_logits = True)
        rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
        want = base(rows, _E, _K, None)
        torch.testing.assert_close(out.aux_loss, want)
        assert getattr(moe_router_aux._PACKED_ROWS, "value", None) is None
    finally:
        scope["load_balancing_loss_func"] = saved
    assert modeling_qwen2_moe is not None


def test_context_parallel_records_nothing(restore_globals, monkeypatch):
    """Under cp the lengths are global and the shard local: the cp loss masks the tail, the wrapper stays out."""
    from types import SimpleNamespace

    from unsloth import context_parallel

    monkeypatch.setattr(context_parallel, "_ACTIVE_MANAGER", SimpleNamespace(size = 2))
    model = _model()
    batch = _packed(_TAIL)
    moe_router_aux._record_packed_rows(
        model, model.model, (), dict(batch, output_router_logits = True)
    )
    assert getattr(moe_router_aux._PACKED_ROWS, "value", None) is None


def test_direct_decoder_call_does_not_leak_into_next_forward(restore_globals):
    """A backbone call that never reaches the loss (returning or raising) leaves nothing for the next forward."""
    model = _model()
    assert _install(model)
    batch = _packed(_TAIL)
    total = batch["input_ids"].shape[1]
    model.model(**batch, output_router_logits = True)
    assert getattr(moe_router_aux._PACKED_ROWS, "value", None) is None  # outside a model forward
    ids = torch.randint(1, 97, (2, total // 2), generator = torch.Generator().manual_seed(7))
    got = model(input_ids = ids, output_router_logits = True)
    want_fn = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    torch.testing.assert_close(got.aux_loss, want_fn(got.router_logits, _E, _K, None))

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    handle = model.model.layers[0].register_forward_pre_hook(boom)
    with pytest.raises(RuntimeError):
        model(**batch, output_router_logits = True)
    handle.remove()
    assert getattr(moe_router_aux._PACKED_ROWS, "value", None) is None
    assert getattr(moe_router_aux._PACKED_ROWS, "depth", 0) == 0
    try:
        raise ValueError("handled")
    except ValueError:
        # A forward run inside an except block still drops the tail.
        out = model(**batch, output_router_logits = True)
    rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
    torch.testing.assert_close(out.aux_loss, want_fn(rows, _E, _K, None))


def test_wrapper_delegating_getattr_gets_its_own_hooks(restore_globals):
    """PeftModel / torch.compile wrappers forward getattr to the wrapped model: hook them anyway."""
    model = _model()
    assert _install(model)

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.base = inner

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.base, name)

        def forward(self, **kwargs):
            return self.base(**kwargs)

    wrapper = Wrapper(model)
    assert wrapper._unsloth_packed_rows_hook  # delegated
    assert _install(wrapper)
    assert wrapper.__dict__.get("_unsloth_packed_rows_hook")
    assert len(wrapper._forward_pre_hooks) == 1 and len(wrapper._forward_hooks) == 1
    got = wrapper(**_packed(_TAIL), output_router_logits = True)
    rows = tuple(r[: sum(_LENS)] for r in got.router_logits)
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    torch.testing.assert_close(got.aux_loss, base(rows, _E, _K, None))


def _skip_unless_fullgraph_compiles(batch):
    torch._dynamo.reset()
    try:
        torch.compile(_model(), fullgraph = True, backend = "eager")(**batch, output_router_logits = True)
    except Exception as exc:
        pytest.skip(
            f"fullgraph fails without the install on this transformers: {type(exc).__name__}"
        )


def test_whole_model_fullgraph_compile_traces(restore_globals):
    """Without a host lengths copy the record reads a tensor sum: skipped while compiling, no graph break."""
    batch = _packed(_TAIL)
    _skip_unless_fullgraph_compiles(batch)
    model = _model()
    assert _install(model)
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph = True, backend = "eager")
    out = compiled(**batch, output_router_logits = True)
    assert torch.isfinite(out.aux_loss)


def test_kill_switch_reaches_installed_hooks(restore_globals, monkeypatch):
    """UNSLOTH_MOE_AUX_PACKED_MASK=0 set after a first install (a second trainer) restores the old loss."""
    model = _model()
    assert _install(model)
    monkeypatch.setenv("UNSLOTH_MOE_AUX_PACKED_MASK", "0")
    batch = _packed(_TAIL)
    out = model(**batch, output_router_logits = True)
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    torch.testing.assert_close(out.aux_loss, base(out.router_logits, _E, _K, None))


def test_prepended_prompt_rows_are_not_cut(restore_globals):
    """PEFT prompt tuning prepends virtual rows below the outer model: the outer row decides, nothing is cut."""
    model = _model()
    virtual = 4

    class PromptWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, **kwargs):
            embeds = self.inner.get_input_embeddings()(input_ids)
            prompt = torch.zeros(1, virtual, embeds.shape[-1])
            kwargs.pop("position_ids", None)
            return self.inner(inputs_embeds = torch.cat([prompt, embeds], 1), **kwargs)

    wrapper = PromptWrapper(model)
    assert _install(wrapper)
    batch = _packed(0)  # no tail: the documents fill the row
    out = wrapper(**batch, output_router_logits = True)
    assert out.router_logits[0].shape[0] == sum(_LENS) + virtual
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    torch.testing.assert_close(out.aux_loss, base(out.router_logits, _E, _K, None))


def _family(name):
    if name == "jetmoe":
        from transformers import JetMoeConfig, JetMoeForCausalLM
        config = JetMoeConfig(
            vocab_size = 97,
            hidden_size = 32,
            num_hidden_layers = 2,
            num_key_value_heads = 2,
            kv_channels = 8,
            intermediate_size = 32,
            num_local_experts = 4,
            num_experts_per_tok = 2,
            output_router_logits = True,
            max_position_embeddings = 128,
        )
        cls = JetMoeForCausalLM
    else:
        from transformers import DbrxConfig, DbrxForCausalLM
        config = DbrxConfig(
            d_model = 32,
            n_heads = 4,
            n_layers = 2,
            max_seq_len = 128,
            vocab_size = 97,
            attn_config = {"kv_n_heads": 2, "rope_theta": 10000.0, "clip_qkv": 8.0},
            ffn_config = {"ffn_hidden_size": 32, "moe_num_experts": 4, "moe_top_k": 2},
            output_router_logits = True,
        )
        cls = DbrxForCausalLM
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return cls(config).eval()


@pytest.mark.parametrize("name", ["jetmoe", "dbrx"])
def test_families_with_other_coefficient_or_decoder_names(name, restore_globals):
    """JetMoE names the coefficient aux_loss_coef, DBRX its backbone transformer."""
    try:
        model = _family(name)
    except Exception as exc:
        pytest.skip(f"{name} unavailable: {exc}")
    scope = _forward_globals(model)
    saved = scope["load_balancing_loss_func"]
    base = getattr(saved, "_unsloth_packed_mask_original", saved)
    if not moe_router_aux._takes_standard_arguments(base):
        pytest.skip(f"{name}'s loss takes other arguments on this transformers")
    scope["load_balancing_loss_func"] = base
    try:
        assert _install(model)
        try:
            out = model(**_packed(_TAIL), output_router_logits = True)
        except Exception as exc:
            pytest.skip(f"{name} forward fails on this transformers: {exc}")
        rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
        torch.testing.assert_close(out.aux_loss, base(rows, 4, 2, None))
    finally:
        scope["load_balancing_loss_func"] = saved


@pytest.mark.parametrize("reference_hooked", [False, True])
def test_reference_model_in_the_same_step_keeps_its_rows(restore_globals, reference_hooked):
    """A second model run inside the packed model's forward, e.g. a reference model, keeps all its rows,
    hooked or not; the packed model still drops its tail."""
    student = _model()
    reference = _model(seed = 2)
    assert _install(student)
    if reference_hooked:
        assert _install(reference)
    batch = _packed(_TAIL)
    total = batch["input_ids"].shape[1]
    ref_ids = torch.randint(1, 97, (1, total), generator = torch.Generator().manual_seed(9))
    seen = {}

    def run_reference(module, args, kwargs):
        seen["ref"] = reference(input_ids = ref_ids, output_router_logits = True)

    handle = student.model.register_forward_pre_hook(run_reference, with_kwargs = True)
    try:
        out = student(**batch, output_router_logits = True)
    finally:
        handle.remove()
    base = _forward_globals(student)["load_balancing_loss_func"]._unsloth_packed_mask_original
    ref = seen["ref"]
    torch.testing.assert_close(ref.aux_loss, base(ref.router_logits, _E, _K, None))
    rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
    torch.testing.assert_close(out.aux_loss, base(rows, _E, _K, None))


def test_context_parallel_tail_mask_traces_fullgraph(monkeypatch):
    """Without a host lengths copy the cp tail mask is a tensor comparison: no data-dependent branch."""
    from types import SimpleNamespace

    from unsloth import context_parallel

    manager = SimpleNamespace(
        packed_seq_lengths = torch.tensor(_LENS, dtype = torch.int32),
        mesh = SimpleNamespace(get_local_rank = lambda: 1),
    )

    def mask(rows):
        return context_parallel._cp_packed_tail_mask(manager, rows, torch.device("cpu"))

    torch._dynamo.reset()
    got = torch.compile(mask, fullgraph = True, backend = "eager")(16)
    want = (torch.arange(16, 32) < sum(_LENS)).reshape(1, -1)
    assert torch.equal(got, want)
    assert torch.equal(mask(16), want)


def test_context_parallel_tail_mask_compiles_once_across_splits():
    """A host lengths copy does not specialize the compiled cp tail mask on each document split."""
    from types import SimpleNamespace

    from unsloth import context_parallel

    manager = SimpleNamespace(mesh = SimpleNamespace(get_local_rank = lambda: 1))

    def mask(rows):
        return context_parallel._cp_packed_tail_mask(manager, rows, torch.device("cpu"))

    torch._dynamo.reset()
    compiled = torch.compile(mask, fullgraph = True, backend = "eager")
    for split in ((5, 9, 7), (7, 7, 7), (1, 19, 1)):
        lengths = torch.tensor(split, dtype = torch.int32)
        lengths._unsloth_lengths_tuple = split
        manager.packed_seq_lengths = lengths
        got = compiled(16)
        assert torch.equal(got, (torch.arange(16, 32) < 21).reshape(1, -1))
        if split == (5, 9, 7):
            torch._dynamo.config.error_on_recompile = True
    torch._dynamo.config.error_on_recompile = False


def test_packed_forward_does_not_keep_the_model_alive(restore_globals):
    import gc
    import weakref

    model = _model()
    assert _install(model)
    model(**_packed(_TAIL), output_router_logits = True)
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None


def test_install_on_compiled_wrapper_then_eager_model(restore_globals):
    model = _model()
    compiled = torch.compile(model, backend = "eager")
    assert _install(compiled)
    assert _install(model)
    out, _ = _run(model, _packed(_TAIL))
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
    torch.testing.assert_close(out.aux_loss, base(rows, _E, _K, None))


def test_compiled_model_does_not_specialize_on_real_token_count(restore_globals):
    _skip_unless_fullgraph_compiles(_packed(_TAIL))
    model = _model()
    compiled = torch.compile(model, backend = "eager", fullgraph = True)
    assert _install(compiled)
    torch._dynamo.reset()
    total = sum(_LENS) + _TAIL
    try:
        for i, lens in enumerate(((5, 9, 7), (5, 9, 7), (5, 9, 8), (5, 9, 9), (3, 4, 5))):
            ids = torch.randint(1, 97, (1, total), generator = torch.Generator().manual_seed(i))
            pos = torch.arange(total)[None]
            compiled(
                input_ids = ids,
                position_ids = pos,
                packed_seq_lengths = torch.tensor(lens, dtype = torch.int32),
                output_router_logits = True,
            )
            # The first two calls compile twice anyway (transformers' output hooks); none after that.
            torch._dynamo.config.error_on_recompile = i >= 1
    finally:
        torch._dynamo.config.error_on_recompile = False


def test_moe_load_logger_counts_what_the_loss_counted(restore_globals):
    from unsloth.utils.moe_load import MoERoutingLoad

    model = _model().train()
    assert _install(model)
    counter = MoERoutingLoad(model)
    assert counter.attach()
    counter.start()
    out = model(**_packed(_TAIL), output_router_logits = True)
    counter.stop()
    counter.detach()
    assert counter.tokens.tolist() == [sum(_LENS)] * len(counter)
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
    assert counter.stats()["moe_aux_loss"] == pytest.approx(
        float(base(rows, _E, _K, None)), rel = 1e-5
    )


def test_tuple_return_decoder_logits_are_tagged(restore_globals):
    """return_dict=False decoders (GraniteMoeHybrid on transformers 4.x) return the router logits last."""
    inner = object()
    logits = tuple(torch.zeros(32, _E) for _ in range(2))
    moe_router_aux._PACKED_ROWS.claimed = [(21, 32)]
    moe_router_aux._tag_router_logits(inner, None, (), (torch.zeros(1, 32, 4), logits))
    assert [g.shape[0] for g in moe_router_aux.packed_real_prefix(logits)] == [21, 21]


def test_second_call_of_the_same_model_in_one_forward_keeps_its_rows(restore_globals):
    """A reference pass of the same model inside the packed forward (adapters disabled) is not cut."""
    model = _model()
    assert _install(model)
    batch = _packed(_TAIL)
    total = batch["input_ids"].shape[1]
    ref_ids = torch.randint(1, 97, (1, total), generator = torch.Generator().manual_seed(9))
    seen = {}

    def run_again(module, args, output):
        if "ref" not in seen:
            seen["ref"] = None
            seen["ref"] = model(input_ids = ref_ids, output_router_logits = True)

    handle = model.model.register_forward_hook(run_again)
    try:
        out = model(**batch, output_router_logits = True)
    finally:
        handle.remove()
    base = _forward_globals(model)["load_balancing_loss_func"]._unsloth_packed_mask_original
    ref = seen["ref"]
    torch.testing.assert_close(ref.aux_loss, base(ref.router_logits, _E, _K, None))
    rows = tuple(r[: sum(_LENS)] for r in out.router_logits)
    torch.testing.assert_close(out.aux_loss, base(rows, _E, _K, None))


@pytest.mark.parametrize("cut", [True, False])
def test_pad_document_gets_no_gradient_when_trl_turns_the_loss_on(
    restore_globals, monkeypatch, cut
):
    """TRL passes output_router_logits per call. With an all zero pad embedding any gradient there grows in every norm."""
    monkeypatch.setenv("UNSLOTH_MOE_AUX_PACKED_MASK", "1" if cut else "0")
    model = _model().train()
    model.config.output_router_logits = False
    _install(model)
    batch = _packed(_TAIL)
    real = sum(_LENS)
    batch["packed_seq_lengths"] = torch.tensor([*_LENS, _TAIL], dtype = torch.int32)
    batch["position_ids"][0, real:] = torch.arange(_TAIL)
    batch["labels"] = batch["input_ids"].clone()
    batch["labels"][0, real:] = -100
    batch[moe_router_aux.ROUTER_REAL_KEY] = real
    embed = model.get_input_embeddings()
    assert not embed.weight[0].any()
    seen = []
    embed.register_forward_hook(lambda m, a, out: out.register_hook(seen.append) and None)
    model(**batch, output_router_logits = True).loss.backward()
    assert seen[0][0, :real].any()
    assert bool(seen[0][0, real:].any()) is not cut
