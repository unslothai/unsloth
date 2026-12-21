# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA + QAT fake quantizes the frozen base weight once (unsloth/models/_qat_weight_memo.py).

The cached tensor is the quantizer's own output, so outputs and LoRA gradients must be bitwise identical
to UNSLOTH_QAT_WEIGHT_MEMO=0; the cache must refresh on an in-place weight change and PEFT merge / unmerge,
never hold a trainable weight, never cache in inference mode, and leave a torch.compile trace unchanged.
"""

import copy
import pickle

import pytest
import torch

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")

import unsloth  # noqa: F401
from unsloth.models import _qat_weight_memo as memo
from unsloth.models._utils import TorchAOConfig, _prepare_model_for_qat

DIM = 128


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = torch.nn.Linear(DIM, 2 * DIM, bias = False)
        self.down_proj = torch.nn.Linear(2 * DIM, DIM, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


@pytest.fixture(autouse = True)
def _fresh_state():
    state = getattr(memo, "_STATE", {})
    saved = dict(state)
    state.update(armed = False, disabled = False, tokens = 0, rows = 0, row_probes = 0, steps = 0)
    getattr(memo, "_DEVICE", {}).clear()
    yield
    state.update(armed = saved.get("armed", False), disabled = False)


def _arm():
    """One optimizer step anywhere in the process arms the cache (the run's own peak is then known)."""
    p = torch.nn.Parameter(torch.zeros(1))
    p.grad = torch.zeros(1)
    torch.optim.SGD([p], lr = 0.0).step()


def _model(
    scheme,
    monkeypatch,
    mode = "auto",
    arm = True,
):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", mode)
    monkeypatch.setenv("UNSLOTH_QAT_ROUND_INPLACE", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _Block(),
        peft.LoraConfig(
            r = 16, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.02)
    if (
        scheme == "int8-int4"
    ):  # the built-in recipe also unties embeddings, which this block has none of
        from torchao.quantization import Int8DynamicActivationIntxWeightConfig
        from torchao.quantization.granularity import PerGroup

        config = Int8DynamicActivationIntxWeightConfig(
            weight_dtype = torch.int4, weight_granularity = PerGroup(32)
        )
        only_base = lambda m, fqn: isinstance(m, torch.nn.Linear) and fqn.endswith("base_layer")
        scheme = TorchAOConfig(qat_scheme = None, base_config_and_filter_fns = [(config, only_base)])
    model = _prepare_model_for_qat(model, scheme)
    if arm:
        _arm()
    return model


def _run(model, x):
    model.zero_grad(set_to_none = True)
    out = model(x)
    out.float().square().mean().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.detach().clone(), grads


def _equal(a, b):
    return (
        torch.equal(a[0], b[0])
        and a[1].keys() == b[1].keys()
        and all(torch.equal(a[1][k], b[1][k]) for k in a[1])
    )


def _hits():
    return memo.qat_weight_memo_stats()["hits"]


@pytest.mark.parametrize("scheme", ["int4", "int8", "int8-int4", "cactus"])
def test_bitwise_and_engaged(scheme, monkeypatch):
    model = _model(scheme, monkeypatch)
    assert memo.install_qat_weight_memo(model) == 2  # idempotent: the two base layers, no adapters
    x = torch.randn(4, DIM, requires_grad = True)
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    ref = _run(model, x)
    h0 = _hits()
    assert _equal(ref, _run(model, x)) and _hits() == h0  # kill switch: A/A bitwise, no cache hit
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "auto")
    for _ in range(3):
        assert _equal(ref, _run(model, x))
    assert _hits() - h0 >= 2  # first call remembers, second caches, third serves both layers


def test_refresh_on_weight_change_and_merge(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(3):
        _run(model, x)
    base = model.base_model.model.up_proj.base_layer
    with torch.no_grad():
        base.weight.mul_(1.5)  # bumps the version counter

    def off_on():
        monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
        with torch.no_grad():
            want = model(x)
        monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "auto")
        with torch.no_grad():
            got = [model(x) for _ in range(3)]
        return all(torch.equal(want, g) for g in got)

    assert off_on()
    model.merge_adapter()  # writes base weights through .data: no version bump, cache dropped by the patch
    assert off_on()
    model.unmerge_adapter()
    assert off_on()
    base.weight.data = base.weight.data.to(torch.float32).clone()  # new storage, same object
    assert off_on()


def test_skips_trainable_and_inference(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    base = model.base_model.model.up_proj.base_layer
    state = base.weight_fake_quantizer.__dict__["_unsloth_qat_weight_memo"]
    base.weight.requires_grad_(True)
    for _ in range(3):
        _run(model, x)
    assert state.out is None
    base.weight.requires_grad_(False)
    with torch.inference_mode():
        for _ in range(3):
            model(x)
    assert state.out is None
    for _ in range(2):
        _run(model, x)
    assert state.out is not None and not state.out.is_inference()


def test_disabled_at_prepare(monkeypatch):
    model = _model("int8", monkeypatch, mode = "0")
    assert not any("_unsloth_qat_weight_memo" in vars(m) for m in model.modules())


def _compile_count(model, x):
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(model, backend = counter, fullgraph = True)
    with torch.no_grad():
        for _ in range(2):
            out = compiled(x)
    return counter.frame_count, out


@pytest.mark.parametrize("scheme", ["int4", "int8-int4"])
def test_compile_trace_unchanged(scheme, monkeypatch):
    model = _model(scheme, monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    try:
        frames, out = _compile_count(model, x)
    except Exception as error:
        # Some torchao/torch pairs cannot trace quantizers fullgraph (torchao 0.17 + torch 2.11
        # skips the qparam check); only unwrapped forward tracing matters
        owners = {
            owner
            for m in model.modules()
            for owner in type(m).__mro__
            if getattr(owner.__dict__.get("forward"), "_unsloth_qat_weight_memo", False)
        }
        for owner in owners:
            monkeypatch.setattr(owner, "forward", owner.__dict__["forward"].__wrapped__)
        try:
            _compile_count(model, x)
        except Exception:
            pytest.skip(
                f"{scheme} does not compile fullgraph without the memo either: {type(error).__name__}"
            )
        raise
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    with torch.no_grad():
        want = model(x)
    assert frames == 1
    assert torch.equal(out, want)


def test_copy_and_pickle(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(3):
        _run(model, x)
    clone = copy.deepcopy(model)  # (the model itself does not pickle: torchao_config holds lambdas)
    state = clone.base_model.model.up_proj.base_layer.weight_fake_quantizer.__dict__[
        "_unsloth_qat_weight_memo"
    ]
    assert state.out is None  # caches never travel with a copy
    with torch.no_grad():
        assert torch.equal(clone(x), model(x))
    quantizer = pickle.loads(
        pickle.dumps(model.base_model.model.up_proj.base_layer.weight_fake_quantizer)
    )
    assert quantizer.__dict__["_unsloth_qat_weight_memo"].out is None
    assert not any("memo" in k for k in model.state_dict())


def _memo_of(model, name = "up_proj"):
    base = getattr(model.base_model.model, name).base_layer
    return base.weight_fake_quantizer.__dict__["_unsloth_qat_weight_memo"]


def test_nothing_cached_before_first_optimizer_step(monkeypatch):
    # The first optimizer step must run exactly as without the cache, so its peak is the run's own.
    model = _model("int8", monkeypatch, arm = False)
    x = torch.randn(4, DIM)
    stores = memo.qat_weight_memo_stats()["stores"]
    for _ in range(3):
        _run(model, x)
    assert _memo_of(model).out is None
    assert memo.qat_weight_memo_stats()["stores"] == stores
    _arm()
    _run(model, x)
    assert _memo_of(model).out is not None


def test_limit_from_observed_peak_and_full_length_batch(monkeypatch):
    """Accelerator budget: only what stays free at the observed peak, minus a full length batch's extra."""
    GiB = 2**30
    model = _model("int8", monkeypatch, arm = False)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    stats = {}
    monkeypatch.setattr(memo, "_device_stats", lambda device: stats["now"])
    monkeypatch.setattr(memo, "_unlimited", lambda: False)
    monkeypatch.setattr(memo, "_bounded", lambda device: True)  # treat the CPU as a 15 GiB card
    # A 15 GiB card: model 8 GiB, step peak 11 GiB with a 256 token batch, max_seq_length 2048.
    memo._STATE.update(tokens = 256, rows = 1, max_seq = 2048, quadratic = False)
    stats["now"] = (int(3.5 * GiB), 15 * GiB, int(11.5 * GiB), 8 * GiB, 11 * GiB)
    _arm()
    budget = memo._BUDGET[torch.device("cpu")]
    assert budget[0] == 0  # 3 GiB swing x 8 for a 2048 token batch does not fit: cache nothing
    _run(model, x)
    _run(model, x)
    assert _memo_of(model).out is None
    # A 2048 token batch was seen and peaked at 13 GiB: 2 GiB free at the peak, minus the margin.
    memo._STATE.update(tokens = 2048, rows = 1)
    stats["now"] = (int(1.5 * GiB), 15 * GiB, int(13.5 * GiB), 8 * GiB, 13 * GiB)
    _arm()
    want = 15 * GiB - 13 * GiB - int(15 * GiB * memo._MARGIN_FRACTION)
    assert budget[0] == want
    _run(model, x)
    _run(model, x)
    assert _memo_of(model).out is not None
    # The cache filled during that step and the peak rose by exactly its size: same limit, no eviction.
    limit, held = budget[0], budget[1]
    evictions = memo.qat_weight_memo_stats()["evictions"]
    assert held > 0
    memo._STATE.update(tokens = 2048, rows = 1)
    stats["now"] = (
        int(1.5 * GiB) - held,
        15 * GiB,
        int(13.5 * GiB) + held,
        8 * GiB + held,
        13 * GiB + held,
    )
    _arm()
    assert budget[0] == limit and budget[1] == held
    assert memo.qat_weight_memo_stats()["evictions"] == evictions
    # The next step peaks higher than the cache allows: it is evicted down to the new limit.
    memo._STATE.update(tokens = 2048, rows = 1)
    stats["now"] = (int(0.2 * GiB), 15 * GiB, int(14.8 * GiB), 8 * GiB + budget[1], 14.6 * GiB)
    _arm()
    assert budget[1] <= budget[0] and memo.qat_weight_memo_stats()["evictions"] > evictions


def test_eval_mode_drops_the_cache(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    assert _memo_of(model).out is not None
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    with torch.no_grad():
        want = model.eval()(x)
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "auto")
    with torch.no_grad():
        got = [model(x) for _ in range(3)]
    assert all(torch.equal(want, g) for g in got)
    assert _memo_of(model).out is None and _memo_of(model, "down_proj").out is None
    model.train()
    for _ in range(2):
        _run(model, x)
    assert _memo_of(model).out is not None


def test_out_of_memory_turns_the_cache_off(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    ref = _run(model, x)
    _run(model, x)
    assert _memo_of(model).out is not None
    memo._on_oom(0, 0, 0, 0)
    assert _equal(ref, _run(model, x))
    assert _memo_of(model).out is None and _memo_of(model, "down_proj").out is None
    for _ in range(2):
        _run(model, x)
    _arm()
    assert _memo_of(model).out is None


def test_batch_size_seen_by_the_model(monkeypatch):
    model = _model("int8", monkeypatch)
    model.train()
    memo._record_batch(model, (), {"input_ids": torch.zeros(3, 100, dtype = torch.long)})
    position_ids = torch.cat([torch.arange(50), torch.arange(70), torch.arange(30)])[None]
    memo._record_batch(
        model,
        (),
        {"input_ids": torch.zeros(1, 150, dtype = torch.long), "position_ids": position_ids},
    )
    assert memo._STATE["tokens"] == 300 and memo._STATE["rows"] == 3
    model.eval()
    memo._record_batch(model, (), {"input_ids": torch.zeros(8, 2048, dtype = torch.long)})
    assert memo._STATE["tokens"] == 300  # evaluation batches do not count


def test_waits_while_a_checkpoint_skip_plan_is_pending(monkeypatch):
    from unsloth.kernels import dequant_cache as dc

    monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    pending = [True]
    monkeypatch.setattr(dc, "_checkpoint_skip_pending", lambda: pending[0])
    model = _model("int8", monkeypatch, arm = False)
    x = torch.randn(4, DIM)
    _run(model, x)
    _arm()
    _run(model, x)
    assert _memo_of(model).out is None
    pending[0] = False
    _arm()
    _run(model, x)
    assert _memo_of(model).out is not None
    memo._STATE.pop("gc_skip_waits", None)


def test_checkpoint_skip_planner_arms_one_step_later(monkeypatch):
    # UNSLOTH_GC_KEEP_LAYERS applies its plan from the second step: the cache waits for a step with it.
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "auto")
    model = _model("int8", monkeypatch, arm = False)
    x = torch.randn(4, DIM)
    _run(model, x)
    _arm()
    for _ in range(2):
        _run(model, x)
    assert _memo_of(model).out is None
    _arm()
    _run(model, x)
    assert _memo_of(model).out is not None


def test_deleted_model_releases_its_budget(monkeypatch):
    # A notebook that deletes a model and loads another must not keep the old caches' bytes as used.
    import gc

    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    held = _memo_of(model).nbytes + _memo_of(model, "down_proj").nbytes
    assert held > 0
    before = memo.qat_weight_memo_stats()["cached_bytes"]
    del model
    gc.collect()
    assert memo.qat_weight_memo_stats()["cached_bytes"] == before - held  # no optimizer step needed
    other = _model("int8", monkeypatch)
    for _ in range(2):
        _run(other, x)
    _memo_of(other).drop()
    _memo_of(
        other, "down_proj"
    ).drop()  # an explicit drop, then the release at deletion: no double count
    del other
    gc.collect()
    assert memo.qat_weight_memo_stats()["cached_bytes"] == before - held


def test_lora_ga_rebase_refreshes_cache(monkeypatch, tmp_path):
    # Loading a converted residual (LoRA-GA) adapter re-bases the frozen base weight in place.
    from safetensors.torch import save_file

    from unsloth.models._utils import _native_from_converted

    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    layer = model.base_model.model.up_proj
    r = layer.lora_A["default"].weight.shape[0]
    A0_live = torch.randn(r, DIM)
    B0_live = torch.randn(2 * DIM, r)
    layer._unsloth_initial_lora = {"default": (A0_live, B0_live, layer.scaling["default"])}
    name = "base_model.model.up_proj"
    A = torch.cat([torch.randn(r, DIM), torch.randn(r, DIM)])  # saved A0 differs from the live one
    B = torch.cat([torch.randn(2 * DIM, r), torch.randn(2 * DIM, r)], dim = 1)
    save_file(
        {f"{name}.lora_A.weight": A, f"{name}.lora_B.weight": B},
        str(tmp_path / "adapter_model.safetensors"),
    )
    assert _memo_of(model).out is not None
    before = layer.get_base_layer().weight.clone()
    assert _native_from_converted(model, "default", str(tmp_path)) is not None
    assert not torch.equal(before, layer.get_base_layer().weight)  # the base was re-based
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    with torch.no_grad():
        want = model(x)
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "auto")
    with torch.no_grad():
        got = [model(x) for _ in range(3)]
    assert all(torch.equal(want, g) for g in got)


def test_a_new_model_profiles_its_first_step_uncached(monkeypatch):
    # A notebook that trains one QAT model, then prepares another, must not reuse the old arming / budget.
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    assert _memo_of(model).out is not None and memo._STATE["armed"]
    other = _model("int8", monkeypatch, arm = False)
    assert not memo._STATE["armed"] and not memo._BUDGET
    stores = memo.qat_weight_memo_stats()["stores"]
    for _ in range(3):
        _run(other, x)
    assert _memo_of(other).out is None
    assert memo.qat_weight_memo_stats()["stores"] == stores
    _arm()
    _run(other, x)
    assert _memo_of(other).out is not None
    assert (
        memo.install_qat_weight_memo(other) > 0 and memo._STATE["armed"]
    )  # re-installing the same model keeps its arming


def test_switching_the_memo_off_mid_run_frees_the_cache(monkeypatch):
    model = _model("int8", monkeypatch)
    x = torch.randn(4, DIM)
    for _ in range(2):
        _run(model, x)
    assert memo.qat_weight_memo_stats()["cached_bytes"] > 0
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    _run(model, x)
    assert memo.qat_weight_memo_stats()["cached_bytes"] == 0 and _memo_of(model).out is None


def _int4_quantizer(monkeypatch):
    from torchao.quantization.qat.fake_quantize_config import Int4WeightFakeQuantizeConfig
    from torchao.quantization.qat.fake_quantizer import Int4WeightFakeQuantizer

    memo._patch_quantizer_class(Int4WeightFakeQuantizer)
    quantizer = Int4WeightFakeQuantizer(
        Int4WeightFakeQuantizeConfig(group_size = 128, activation_dtype = torch.bfloat16)
    )
    quantizer.__dict__[memo._BASE_WEIGHT] = True
    rows = []
    inner = quantizer._bf16_activations_forward

    def spy(w):
        rows.append(w.shape[0])
        return inner(w)

    monkeypatch.setattr(quantizer, "_bf16_activations_forward", spy)
    return quantizer, rows


def test_int4_vocabulary_weight_quantized_in_row_blocks(monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    quantizer, rows = _int4_quantizer(monkeypatch)
    torch.manual_seed(0)
    w = torch.randn(32768 + 3, 256, dtype = torch.bfloat16)
    ref = type(quantizer).forward.__wrapped__(quantizer, w)
    rows.clear()
    out = quantizer(w)
    assert torch.equal(out, ref) and out.dtype == w.dtype
    assert len(rows) > 1 and max(rows) <= w.shape[0] // 4 and sum(rows) == w.shape[0]


def test_int4_row_blocks_skip_small_and_trainable_weights(monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    quantizer, rows = _int4_quantizer(monkeypatch)
    small = torch.randn(4096, 256, dtype = torch.bfloat16)
    quantizer(small)
    assert rows == [4096]
    rows.clear()
    trainable = torch.nn.Parameter(torch.randn(32768, 256, dtype = torch.bfloat16))
    with torch.no_grad():
        quantizer(trainable)
    assert rows == [32768]


def _saved_float32_bytes(fn):
    """Bytes of float32 tensors autograd saves for backward while fn runs."""
    saved = []

    def pack(t):
        if t.dtype == torch.float32:
            saved.append(t.untyped_storage().nbytes())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(saved)


@pytest.mark.parametrize("memo_mode", ["0", "auto"])
def test_int4_trainable_vocabulary_weight_recomputed_in_row_blocks(monkeypatch, memo_mode):
    # Full fine-tuning trains the lm_head: torchao's bf16 INT4 path saves float32 copies of the whole weight.
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", memo_mode)
    monkeypatch.setenv("UNSLOTH_QAT_TRAINABLE_RECOMPUTE", "1")
    quantizer, rows = _int4_quantizer(monkeypatch)
    quantizer.__dict__["_unsloth_qat_weight_memo"] = memo._WeightMemo()
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(32768 + 3, 256, dtype = torch.bfloat16))
    upstream = torch.randn(w.shape, dtype = torch.bfloat16)
    ref, ref_saved = _saved_float32_bytes(lambda: type(quantizer).forward.__wrapped__(quantizer, w))
    (ref_grad,) = torch.autograd.grad(ref, w, upstream)
    rows.clear()
    out, saved = _saved_float32_bytes(lambda: quantizer(w))
    assert ref_saved >= 2 * w.numel() * 4 and saved == 0
    assert torch.equal(out, ref) and out.requires_grad
    forward_rows = list(rows)
    assert (
        len(forward_rows) > 1
        and max(forward_rows) <= w.shape[0] // 4
        and sum(forward_rows) == w.shape[0]
    )
    # Disabled before backward (QAT distillation): the replay still uses the forward's quantizer state.
    quantizer.enabled = False
    (grad,) = torch.autograd.grad(out, w, upstream)
    assert torch.equal(grad, ref_grad)
    # One replay per block in backward (autograd visits them in reverse).
    assert sorted(rows[len(forward_rows) :]) == sorted(forward_rows)


def test_int4_trainable_recompute_only_when_memory_is_short(monkeypatch):
    # The replay costs a second fake quantization per step: by default only once the temporaries would not fit.
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    monkeypatch.delenv("UNSLOTH_QAT_TRAINABLE_RECOMPUTE", raising = False)
    quantizer, rows = _int4_quantizer(monkeypatch)
    w = torch.nn.Parameter(torch.randn(32768, 256, dtype = torch.bfloat16))
    need = 2 * 4 * 4 * w.numel()
    headroom = [need]
    monkeypatch.setattr(memo, "_headroom", lambda device: headroom[0])
    quantizer(w)
    assert rows == [32768]
    rows.clear()
    headroom[0] = need - 1
    quantizer(w)
    assert len(rows) > 1 and sum(rows) == w.shape[0]
    # Stays on for the rest of the run, also once the lower peak leaves room again.
    rows.clear()
    headroom[0] = 10 * need
    quantizer(w)
    assert len(rows) > 1
    monkeypatch.setenv("UNSLOTH_QAT_TRAINABLE_RECOMPUTE", "0")
    rows.clear()
    quantizer(w)
    assert rows == [32768]
