# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import inspect
import os
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _zoo_engine_path():
    explicit = os.environ.get("UNSLOTH_ZOO_DIR")
    if explicit:
        return os.path.join(explicit, "unsloth_zoo", "block_swap_layer_major.py")
    spec = importlib.util.find_spec("unsloth_zoo")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "block_swap_layer_major.py")


@pytest.fixture
def ga(monkeypatch):
    path = _zoo_engine_path()
    if path is None or not os.path.exists(path):
        pytest.skip("unsloth_zoo without block_swap_layer_major")
    spec = importlib.util.spec_from_file_location("unsloth_zoo.block_swap_layer_major", path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    # Registering the leaf engine module skips unsloth_zoo's package import and its GPU set-up.
    monkeypatch.setitem(sys.modules, "unsloth_zoo.block_swap_layer_major", engine)
    spec = importlib.util.spec_from_file_location(
        "layer_major_ga_under_test", os.path.join(_ROOT, "unsloth", "models", "_layer_major_ga.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.run_layer_major is engine.run_layer_major
    # Loading by path breaks a relative import; windows must not be sized against the host's GPU.
    monkeypatch.setattr(mod, "_usable_cuda_bytes", lambda device: 1 << 40)
    # From plain methods: an already patched Trainer would skip `mod`.
    for name in ("__init__", "training_step", "get_batch_samples", "train"):
        plain = inspect.unwrap(getattr(transformers.Trainer, name))
        if plain.__name__ == "_unsloth_get_batch_samples":
            plain = inspect.getclosurevars(plain).nonlocals["original"]
        monkeypatch.setattr(transformers.Trainer, name, plain)
    mod.patch_layer_major_gradient_accumulation(transformers.Trainer)
    assert getattr(transformers.Trainer.training_step, "_unsloth_layer_major", False)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return mod, engine


def _needs_rng_plans(mod):
    if not mod._engine_rng():
        pytest.skip("unsloth_zoo without random-draw plans")


def _needs_router_losses(engine):
    if not (getattr(engine, "MOE_ROUTER_LOSSES", False) or hasattr(engine, "_thread_forwards")):
        pytest.skip("unsloth_zoo without router losses in windows")


class _Swap:
    def __init__(self, stall = None):
        self.indices, self.total, self.log = [1, 2], 4, []
        self._tot = {"stall_ms": 0.0, "compute_ms": 0.0}
        self.stall = stall

    def hold(self, idx):
        self.log.append(("hold", idx))

    def unhold(self, idx):
        self.log.append(("unhold", idx))

    def _harvest(self):
        if self.stall is not None:
            self._tot["stall_ms"] += self.stall
            self._tot["compute_ms"] += 100.0


_MOE = {
    "Qwen3Moe": dict(
        moe_intermediate_size = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        head_dim = 16,
    ),
    "Mixtral": dict(num_local_experts = 4, num_experts_per_tok = 2),
    "GptOss": dict(
        num_local_experts = 4,
        num_experts_per_tok = 2,
        head_dim = 16,
        sliding_window = 8,
        layer_types = ["sliding_attention", "full_attention"] * 2,
    ),
}


def _model(
    dropout = 0.0,
    arch = "Llama",
    reentrant = True,
):
    torch.manual_seed(0)
    if not hasattr(transformers, f"{arch}ForCausalLM"):
        pytest.skip(f"transformers {transformers.__version__} has no {arch}ForCausalLM")
    moe = _MOE.get(arch)
    cfg = getattr(transformers, f"{arch}Config")(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = 256,
        max_position_embeddings = 256,
        **(dict(moe, output_router_logits = True, router_aux_loss_coef = 0.5) if moe else {}),
    )
    cfg._attn_implementation = "eager"
    model = getattr(transformers, f"{arch}ForCausalLM")(cfg)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            lora_dropout = dropout,
            init_lora_weights = False,
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ]
            + ([] if moe else ["gate_proj", "up_proj", "down_proj"]),
        ),
    )
    model.enable_input_require_grads()
    if moe:
        for name, p in model.named_parameters():
            if name.endswith((".gate.weight", ".router.weight", ".router.bias")):
                p.requires_grad_(True)
    return model


class _Data(torch.utils.data.Dataset):
    def __init__(self, n = 24):
        g = torch.Generator().manual_seed(1)
        self.rows = [
            torch.randint(0, 256, (8 + int(torch.randint(0, 12, (1,), generator = g)),), generator = g)
            for _ in range(n)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {"input_ids": self.rows[i]}


def _collate(rows):
    rows = [{"input_ids": torch.as_tensor(r["input_ids"])} for r in rows]
    n = max(len(r["input_ids"]) for r in rows)
    ids = torch.zeros(len(rows), n, dtype = torch.long)
    mask = torch.zeros(len(rows), n, dtype = torch.long)
    for k, r in enumerate(rows):
        ids[k, : len(r["input_ids"])] = r["input_ids"]
        mask[k, : len(r["input_ids"])] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def _train(
    mod,
    tmp_path,
    monkeypatch,
    mode,
    swap = True,
    steps = 2,
    dropout = 0.0,
    stall = None,
    trainer_base = None,
    arch = "Llama",
    collate = None,
    model_hook = None,
    reentrant = True,
    ga = 3,
    **extra_args,
):
    if mode is None:
        monkeypatch.delenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", mode)
    base = trainer_base or transformers.Trainer
    T = type("T", (base,), {})
    model = _model(dropout, arch, reentrant)
    if model_hook is not None:
        model = model_hook(model) or model
    sw = _Swap(stall)
    if swap:
        model.get_base_model().model.layers._unsloth_block_swap = sw
    args = transformers.TrainingArguments(
        output_dir = str(tmp_path / str(mode)),
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = ga,
        max_steps = steps,
        learning_rate = 1e-2,
        logging_steps = 1,
        report_to = [],
        save_strategy = extra_args.pop("save_strategy", "no"),
        use_cpu = extra_args.pop("use_cpu", True),
        seed = 0,
        dataloader_num_workers = 0,
        optim = "adamw_torch",
        lr_scheduler_type = "constant",
        disable_tqdm = True,
        **{k: v for k, v in extra_args.items() if k not in ("trainer_kwargs",)},
    )
    trainer = T(
        model = model,
        args = args,
        train_dataset = _Data(),
        data_collator = collate or _collate,
        **extra_args.get("trainer_kwargs", {}),
    )
    _LAST[:] = [trainer]
    trainer.train()
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return weights, losses, sw


_LAST = []


def _windows(engine):
    return engine.layer_major_stats()["windows"]


def test_trainer_matches_standard_accumulation_bitwise(ga, tmp_path, monkeypatch):
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0")
    assert _windows(engine) == 0
    w1, l1, sw = _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 2
    assert l0 == l1 and len(l0) == 2
    assert w0.keys() == w1.keys()
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k
    assert sw.log.count(("hold", 1)) == 2 * 2 and sw.log.count(("hold", 2)) == 2 * 2


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize("fp16", [False, True])
def test_trainer_matches_standard_accumulation_bitwise_on_cuda(ga, tmp_path, monkeypatch, fp16):
    if torch.cuda.device_count() > 1:
        pytest.skip("Trainer wraps several visible GPUs in DataParallel, which runs no windows")
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 4, use_cpu = False, fp16 = fp16)
    assert _windows(engine) == 0
    run = _train(mod, tmp_path, monkeypatch, "1", steps = 4, use_cpu = False, fp16 = fp16)
    assert _windows(engine) == 4
    _same(base, run)


def test_instance_level_training_step_wrappers_see_each_micro_batch_once(ga, tmp_path, monkeypatch):
    mod, engine = ga
    seen = []
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        inner = self.training_step

        def counting(model, inputs, *a, **k):
            seen.append(int(inputs["input_ids"].shape[1]))
            return inner(model, inputs, *a, **k)

        counting._unsloth_layer_major_observer = counting  # read-only, as UNSLOTH_BATCH_REPORT's
        self.training_step = counting

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    # Warm up graphs first: a window refuses a step that still compiles.
    _train(mod, tmp_path / "warm", monkeypatch, "0")
    seen.clear()
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 2
    first = list(seen)
    seen.clear()
    _train(mod, tmp_path, monkeypatch, "0")
    assert seen == first and len(first) == 6


def test_token_budget_is_ineligible(ga, tmp_path, monkeypatch, capsys):
    mod, engine = ga
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        # Mimics install_token_budget's state, without its splitting training_step.
        self._unsloth_token_budget_installed = True
        self._unsloth_token_budget_splits = 0

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 0
    assert "UNSLOTH_TOKEN_BUDGET" in capsys.readouterr().out


def test_token_balance_keeps_windows(ga, tmp_path, monkeypatch):
    mod, engine = ga
    spec = importlib.util.spec_from_file_location(
        "_lmga_token_budget", os.path.join(_ROOT, "unsloth", "utils", "token_budget.py")
    )
    budget = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(budget)
    monkeypatch.setenv("UNSLOTH_TOKEN_BALANCE", "exact")
    monkeypatch.delenv("UNSLOTH_TOKEN_BUDGET", raising = False)
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        budget.install_token_budget(self)
        assert "get_train_dataloader" in self.__dict__

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    engine.layer_major_stats(reset = True)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0")
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 2
    assert l0 == l1 and len(l0) == 2
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_rewritten_inputs_after_a_window_raise_instead_of_counting_twice(ga, tmp_path, monkeypatch):
    mod, engine = ga
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        inner = self.training_step
        calls = []

        def rewriting(model, inputs, *a, **k):
            calls.append(1)
            if len(calls) % 3 == 2:
                inputs = dict(inputs)
            return inner(model, inputs, *a, **k)

        rewriting._unsloth_layer_major_observer = rewriting  # claims to be read-only, but is not
        self.training_step = rewriting

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    _train(mod, tmp_path / "warm", monkeypatch, "0")
    with pytest.raises(RuntimeError, match = "already ran micro-batch 1"):
        _train(mod, tmp_path, monkeypatch, "1")


def test_no_block_swap_means_no_window(ga, tmp_path, monkeypatch):
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", swap = False)
    assert _windows(engine) == 0


def _fixed_collate(rows, length = 20):
    """One padded length gives one micro-batch signature, so random draws are learned once."""
    out = _collate(rows)
    pad = length - out["input_ids"].shape[1]
    return {
        k: torch.nn.functional.pad(v, (0, pad), value = -100 if k == "labels" else 0)
        for k, v in out.items()
    }


def _assert_bitwise(a, b):
    (w0, l0), (w1, l1) = a, b
    assert l0 == l1 and l0
    assert w0.keys() == w1.keys()
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def _attention_dropout(p):
    def hook(model):
        model.config.attention_dropout = p
        for m in model.modules():
            if hasattr(m, "attention_dropout"):
                m.attention_dropout = p

    return hook


def _head_dropout(kind, p = 0.3):
    def hook(model):
        base = model.get_base_model().model
        base.norm = torch.nn.Sequential(base.norm, getattr(torch.nn, kind)(p))

    return hook


@pytest.mark.parametrize(
    "case",
    [
        "lora_dropout",
        "attention_dropout",
        "neftune",
        "Dropout1d",
        "AlphaDropout",
        "FeatureAlphaDropout",
    ],
)
def test_random_draws_match_standard_accumulation_bitwise(ga, tmp_path, monkeypatch, capsys, case):
    mod, engine = ga
    _needs_rng_plans(mod)
    kw = {"collate": _fixed_collate, "steps": 3}
    if case == "lora_dropout":
        kw["dropout"] = 0.1
    elif case == "attention_dropout":
        kw["model_hook"] = _attention_dropout(0.1)
    elif case == "neftune":
        kw["neftune_noise_alpha"] = 5.0
    else:
        if not hasattr(torch.nn, case):
            pytest.skip(case)
        kw["model_hook"] = _head_dropout(case)
    engine.layer_major_stats(reset = True)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", **kw)
    assert _windows(engine) == 0
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", **kw)
    assert _windows(engine) == 2
    assert engine.layer_major_stats()["rng_mismatches"] == 0
    assert "learns them from this step" in capsys.readouterr().out
    _assert_bitwise((w0, l0), (w1, l1))


def test_trl_sft_trainer_with_lora_dropout_matches_standard_bitwise(ga, tmp_path, monkeypatch):
    mod, engine = ga
    _needs_rng_plans(mod)
    engine.layer_major_stats(reset = True)
    a = _sft(mod, tmp_path, monkeypatch, "0", dropout = 0.1, steps = 3, collate = _fixed_collate)
    assert _windows(engine) == 0
    b = _sft(mod, tmp_path, monkeypatch, "1", dropout = 0.1, steps = 3, collate = _fixed_collate)
    assert _windows(engine) == 2
    _assert_bitwise(a, b)


def test_new_micro_batch_shapes_with_dropout_are_learned_first(ga, tmp_path, monkeypatch):
    mod, engine = ga
    _needs_rng_plans(mod)
    engine.layer_major_stats(reset = True)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", dropout = 0.1, steps = 4)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", dropout = 0.1, steps = 4)
    assert engine.layer_major_stats()["rng_mismatches"] == 0
    assert _windows(engine) < 4
    _assert_bitwise((w0, l0), (w1, l1))


def test_a_wrong_learned_count_rolls_back_and_is_relearned(ga, tmp_path, monkeypatch):
    mod, engine = ga
    _needs_rng_plans(mod)
    kw = {"collate": _fixed_collate, "steps": 4, "dropout": 0.1}

    class Corrupt(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 1:
                mod._rng_flush(_LAST[0])
                ledger = _LAST[0].__dict__["_unsloth_layer_major_rng"]["ledger"]
                assert ledger
                for k, (count, cuda) in list(ledger.items()):
                    ledger[k] = (count + 1, cuda)

    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", **kw)
    engine.layer_major_stats(reset = True)
    w1, l1, _ = _train(
        mod, tmp_path, monkeypatch, "1", trainer_kwargs = {"callbacks": [Corrupt()]}, **kw
    )
    st = engine.layer_major_stats()
    assert st["rng_mismatches"] == 1 and st["windows"] == 2
    _assert_bitwise((w0, l0), (w1, l1))


def test_dropout_with_an_engine_without_draw_plans_stays_standard(
    ga, tmp_path, monkeypatch, capsys
):
    mod, engine = ga
    monkeypatch.setattr(mod, "_engine_rng", lambda: False)
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", dropout = 0.1)
    assert _windows(engine) == 0
    assert "too old to keep random draws" in capsys.readouterr().out


def test_trainer_overriding_compute_loss_is_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga

    class Custom(transformers.Trainer):
        def compute_loss(self, *args, **kwargs):
            return super().compute_loss(*args, **kwargs)

    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", trainer_base = Custom)
    assert _windows(engine) == 0


@pytest.mark.parametrize("stall, want", [(None, 0), (1.0, 0), (50.0, 2)])
def test_auto_turns_on_only_after_measured_stalls(ga, tmp_path, monkeypatch, stall, want):
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "auto", steps = 4, stall = stall)
    assert _windows(engine) == want


def _tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {f"t{i}": i for i in range(256)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "t0"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok, pad_token = "t0", eos_token = "t1", unk_token = "t0"
    )


def _sft(
    mod,
    tmp_path,
    monkeypatch,
    mode,
    trainer_cls = None,
    abort_once = False,
    dropout = 0.0,
    steps = 2,
    collate = None,
    arch = "Llama",
    reentrant = True,
    **extra_args,
):
    trl = pytest.importorskip("trl")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", mode)
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")  # TRL's entropy metric reads the logits
    T = trainer_cls or trl.SFTTrainer
    model = _model(dropout, arch = arch, reentrant = reentrant)
    model.get_base_model().model.layers._unsloth_block_swap = _Swap()
    data = _Data()
    try:
        import datasets
    except ImportError:
        pytest.skip("datasets")
    ds = datasets.Dataset.from_dict({"input_ids": [r.tolist() for r in data.rows]})
    args = trl.SFTConfig(
        output_dir = str(tmp_path / f"sft{mode}"),
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 3,
        max_steps = steps,
        learning_rate = 1e-2,
        logging_steps = 1,
        report_to = [],
        save_strategy = "no",
        use_cpu = True,
        seed = 0,
        dataloader_num_workers = 0,
        optim = "adamw_torch",
        lr_scheduler_type = "constant",
        disable_tqdm = True,
        dataset_kwargs = {"skip_prepare_dataset": True},
        remove_unused_columns = False,
        **extra_args,
    )
    trainer = T(
        model = model,
        args = args,
        train_dataset = ds,
        data_collator = collate or _collate,
        processing_class = _tokenizer(),
    )
    if abort_once:
        # One OOM in decoder backward, injected inside the layer: outside-package forward hooks are refused.
        armed = [True]
        mlp = model.get_base_model().model.layers[1].mlp
        real = mlp.forward

        def oom(*args, **kwargs):
            if (
                armed[0]
                and torch.is_grad_enabled()
                and mod._TLS.__dict__.get("passthrough") is None
            ):
                armed[0] = False
                raise torch.OutOfMemoryError("simulated")
            return real(*args, **kwargs)

        mlp.forward = oom
    trainer.train()
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    logs = [
        {
            k: v
            for k, v in h.items()
            if k in ("loss", "entropy", "mean_token_accuracy", "num_tokens", "aux_loss")
        }
        for h in trainer.state.log_history
        if "loss" in h
    ]
    return weights, logs


def test_trl_sft_trainer_matches_standard_accumulation_bitwise(ga, tmp_path, monkeypatch):
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    w0, l0 = _sft(mod, tmp_path, monkeypatch, "0")
    assert _windows(engine) == 0
    w1, l1 = _sft(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 2
    assert l0 == l1 and len(l0) == 2
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_sft_abort_restores_metrics_and_token_counts(ga, tmp_path, monkeypatch):
    mod, engine = ga
    w0, l0 = _sft(mod, tmp_path, monkeypatch, "0")
    engine.layer_major_stats(reset = True)
    w1, l1 = _sft(mod, tmp_path, monkeypatch, "1", abort_once = True)
    assert engine.layer_major_stats()["aborts"] == 1
    assert l0 == l1 and len(l0) == 2
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_custom_sft_subclass_override_is_ineligible(ga, tmp_path, monkeypatch):
    trl = pytest.importorskip("trl")

    class CustomSFTTrainer(trl.SFTTrainer):
        def training_step(self, *args, **kwargs):
            return super().training_step(*args, **kwargs)

    mod, engine = ga
    engine.layer_major_stats(reset = True)
    _sft(mod, tmp_path, monkeypatch, "1", trainer_cls = CustomSFTTrainer)
    assert _windows(engine) == 0


def test_unmarked_instance_wrappers_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        inner = self.training_step

        def masking(model, inputs, *a, **k):
            inputs["labels"][:, 1] = -100
            return inner(model, inputs, *a, **k)

        self.training_step = masking

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0")
    engine.layer_major_stats(reset = True)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 0
    assert l0 == l1
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_substep_callbacks_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga
    grads = []

    class Watch(transformers.TrainerCallback):
        def on_substep_end(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            grads.append(
                sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
            )

    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self.add_callback(Watch())

    monkeypatch.setattr(transformers.Trainer, "__init__", init)
    _train(mod, tmp_path, monkeypatch, "0")
    base, grads[:] = list(grads), []
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 0
    assert grads == base


def test_optimizers_that_step_inside_backward_are_ineligible(ga):
    import types

    mod, engine = ga
    model = _model()
    layers = model.get_base_model().model.layers
    stub = types.SimpleNamespace(
        args = types.SimpleNamespace(optim = "adalomo", n_gpu = 1), accelerator = None
    )
    assert "every backward" in mod.layer_major_ineligible(stub, model, layers, _Swap())
    stub.args.optim = "adamw_torch"
    assert mod.layer_major_ineligible(stub, model, layers, _Swap()) is None
    assert mod._window_blocker(stub, model, layers) is None
    p = next(p for p in model.parameters() if p.requires_grad)
    p.register_post_accumulate_grad_hook(lambda t: None)
    assert "inside backward" in mod._window_blocker(stub, model, layers)


def test_vram_budget_uses_the_capped_allocator_budget(ga, monkeypatch):
    mod, engine = ga
    model = _model()
    layers = model.get_base_model().model.layers
    samples = [{"input_ids": torch.zeros(2, 2048, dtype = torch.long)} for _ in range(3)]
    need = engine.boundary_bytes([2 * 2048] * 3, 64, len(layers), 4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mod, "_usable_cuda_bytes", lambda device: int(need / 0.6) + 1)
    assert mod._fits(model, layers, samples)[0] is True
    monkeypatch.setattr(mod, "_usable_cuda_bytes", lambda device: int(need / 0.6) - 1)
    assert mod._fits(model, layers, samples)[0] is False


def test_prefetched_batches_are_not_kept(ga, tmp_path, monkeypatch):
    import weakref

    mod, engine = ga
    refs = []
    real = transformers.Trainer.get_batch_samples

    def recording(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        refs[:] = [weakref.ref(b["input_ids"]) for b in out[0]]
        return out

    monkeypatch.setattr(transformers.Trainer, "get_batch_samples", recording)
    import gc

    for mode, swap in (("0", True), ("1", False), ("1", True)):
        _train(mod, tmp_path, monkeypatch, mode, swap = swap)
        gc.collect()
        # The trainer is still alive (_LAST): it must not hold the last step's micro-batches.
        assert _LAST and refs and all(r() is None for r in refs), (mode, swap)
    _LAST.clear()


def _with_init(monkeypatch, after):
    real_init = transformers.Trainer.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        after(self)

    monkeypatch.setattr(transformers.Trainer, "__init__", init)


def _same(a, b):
    (w0, l0, _), (w1, l1, _) = a, b
    assert l0 == l1 and w0.keys() == w1.keys()
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_compiled_models_are_ineligible(ga):
    import types

    mod, engine = ga
    stub = types.SimpleNamespace(args = types.SimpleNamespace(optim = "adamw_torch", n_gpu = 1))
    for how in ("compile", "optimized", "forward"):
        model = _model()
        base = model.get_base_model()
        layers = base.model.layers
        assert mod._window_blocker(stub, model, layers) is None
        if how == "compile":
            base.compile(backend = "eager")
        elif how == "optimized":
            model = torch.compile(model, backend = "eager")
        else:
            base.model.forward = torch.compile(base.model.forward, backend = "eager")
        assert "torch.compile" in mod._window_blocker(stub, model, layers), how
    # Only Unsloth's block compile is proven, so other compiled layers or submodules are refused.
    for how in ("layer", "submodule"):
        model = _model()
        layers = model.get_base_model().model.layers
        if how == "layer":
            layers[1].compile(backend = "eager")
        else:
            attn = layers[2].self_attn
            attn.forward = torch.compile(attn.forward, backend = "eager")
        assert "decoder layer" in mod._window_blocker(stub, model, layers), how


def test_compiled_model_trains_the_standard_way(ga, tmp_path, monkeypatch):
    mod, engine = ga
    engine.layer_major_stats(reset = True)
    _train(
        mod,
        tmp_path,
        monkeypatch,
        "1",
        steps = 1,
        model_hook = lambda m: m.get_base_model().compile(backend = "eager"),
    )
    assert _windows(engine) == 0


def test_custom_compute_loss_func_keeps_standard_accumulation(ga, tmp_path, monkeypatch):
    mod, engine = ga
    seen = []

    def make():
        trainer_ref = []

        def loss_func(
            outputs,
            labels,
            num_items_in_batch = None,
        ):
            logits = outputs.logits[..., :-1, :].float()
            loss = (
                torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels[..., 1:].reshape(-1),
                    ignore_index = -100,
                    reduction = "sum",
                )
                / num_items_in_batch
            )
            sync = trainer_ref[0].accelerator.sync_gradients
            seen.append(sync)
            if sync:
                loss = loss * 1.5
            return loss

        return trainer_ref, loss_func

    runs = []
    for mode in ("0", "1"):
        ref, fn = make()
        _with_init(monkeypatch, lambda self: ref.append(self))
        seen.clear()
        engine.layer_major_stats(reset = True)
        runs.append(
            _train(mod, tmp_path, monkeypatch, mode, trainer_kwargs = {"compute_loss_func": fn})
        )
        runs[-1] = runs[-1] + (list(seen), _windows(engine))
    (w0, l0, s0, seen0, n0), (w1, l1, s1, seen1, n1) = runs
    assert n1 == 0 and seen1 == seen0 == [False, False, True] * 2
    _same((w0, l0, s0), (w1, l1, s1))


def test_backward_hooks_installed_after_the_auto_probe_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga

    class Install(transformers.TrainerCallback):
        def on_step_begin(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            if state.global_step == 2:
                p = next(p for p in model.parameters() if p.requires_grad)
                p.register_post_accumulate_grad_hook(lambda t: None)

    _with_init(monkeypatch, lambda self: self.add_callback(Install()))
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "auto", steps = 4, stall = 50.0)
    assert _windows(engine) == 0


def test_instance_assigned_substep_callbacks_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga
    grads = []

    def watch(
        args,
        state,
        control,
        model = None,
        **kwargs,
    ):
        grads.append(
            sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
        )

    def add(self):
        callback = transformers.TrainerCallback()
        callback.on_substep_end = watch
        self.add_callback(callback)

    _with_init(monkeypatch, add)
    _train(mod, tmp_path, monkeypatch, "0")
    base, grads[:] = list(grads), []
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 0
    assert grads == base and len(base) == 4


def test_first_window_after_evaluation_runs(ga, tmp_path, monkeypatch):
    mod, engine = ga
    eval_args = dict(
        eval_strategy = "steps",
        eval_steps = 1,
        per_device_eval_batch_size = 2,
        trainer_kwargs = {"eval_dataset": _Data(4)},
    )
    a = _train(mod, tmp_path, monkeypatch, "0", steps = 3, **eval_args)
    engine.layer_major_stats(reset = True)
    b = _train(mod, tmp_path, monkeypatch, "1", steps = 3, **eval_args)
    assert _windows(engine) == 3
    _same(a, b)


def test_tokenizer_batch_encodings_are_accepted(ga, tmp_path, monkeypatch):
    mod, engine = ga

    def collate(rows):
        return transformers.BatchEncoding(_collate(rows))

    a = _train(mod, tmp_path, monkeypatch, "0", collate = collate)
    engine.layer_major_stats(reset = True)
    b = _train(mod, tmp_path, monkeypatch, "1", collate = collate)
    assert _windows(engine) == 2
    _same(a, b)


def test_standalone_training_steps_keep_no_prefetched_batch(ga, tmp_path, monkeypatch):
    import gc
    import weakref

    mod, engine = ga
    refs = []
    real = transformers.Trainer.get_batch_samples

    def recording(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        refs[:] = [weakref.ref(b["input_ids"]) for b in out[0]]
        return out

    monkeypatch.setattr(transformers.Trainer, "get_batch_samples", recording)

    class Standalone(transformers.Trainer):
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            model.train()
            loss = model(**inputs).loss / self.args.gradient_accumulation_steps
            loss.backward()
            return loss.detach()

    _train(mod, tmp_path, monkeypatch, "1", trainer_base = Standalone)
    gc.collect()
    assert _LAST and refs and all(r() is None for r in refs)
    assert "_unsloth_layer_major_batch" not in _LAST[0].__dict__
    _LAST.clear()


@pytest.mark.parametrize("mode", ["auto", "1"])
def test_decoders_outside_the_old_auto_list_engage_by_structure(
    ga, tmp_path, monkeypatch, capsys, mode
):
    mod, engine = ga
    if not hasattr(transformers, "OlmoForCausalLM"):
        pytest.skip("no Olmo in this transformers")
    if mode == "auto":
        _needs_rng_plans(mod)  # older engines keep auto to the proven decoders
    base = _train(mod, tmp_path, monkeypatch, "0", arch = "Olmo", steps = 4)
    capsys.readouterr()
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, mode, arch = "Olmo", steps = 4, stall = 50.0)
    out = capsys.readouterr().out
    assert _windows(engine) == (2 if mode == "auto" else 4)
    assert "opt-in" not in out
    _same(base, run)


def test_dense_families_pass_the_structural_checks(ga):
    mod, engine = ga
    assert not hasattr(mod, "_AUTO_LAYERS") and not hasattr(mod, "_auto_layers_ok")
    for arch in ("Llama", "Qwen2", "Mistral", "Olmo"):
        if not hasattr(transformers, f"{arch}ForCausalLM"):
            continue
        model = _model(arch = arch)
        assert mod._structural_blocker(model, model.get_base_model().model.layers) is None, arch


def test_wrapped_training_step_overrides_are_ineligible(ga, tmp_path, monkeypatch):
    """functools.wraps copies the patched method's marker onto overrides, so identity must decide."""
    import functools

    mod, engine = ga

    class Wrapped(transformers.Trainer):
        @functools.wraps(transformers.Trainer.training_step)
        def training_step(self, model, inputs, *args, **kwargs):
            inputs["input_ids"] = (inputs["input_ids"] + 1) % 256  # the same dict, rewritten
            return super().training_step(model, inputs, *args, **kwargs)

    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", trainer_base = Wrapped)
    assert _windows(engine) == 0


def test_gradient_hooks_on_trainable_parameters_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga

    def hook(model):
        p = next(p for p in model.parameters() if p.requires_grad)
        p.register_hook(lambda g: g * 1.5)

    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", model_hook = hook)
    assert _windows(engine) == 0


def test_module_backward_hooks_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga

    def hook(model):
        model.get_base_model().lm_head.register_full_backward_hook(lambda m, gi, go: None)

    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", model_hook = hook)
    assert _windows(engine) == 0


def test_class_level_compiled_forward_is_ineligible(ga):
    import types

    mod, engine = ga
    stub = types.SimpleNamespace(args = types.SimpleNamespace(optim = "adamw_torch", n_gpu = 1))
    model = _model()
    inner = model.get_base_model().model
    layers = inner.layers
    assert mod._window_blocker(stub, model, layers) is None
    cls = type(inner)
    inner.__class__ = type(
        cls.__name__, (cls,), {"forward": torch.compile(cls.forward, backend = "eager")}
    )
    assert "torch.compile" in mod._window_blocker(stub, model, layers)


def test_an_abort_does_not_outlive_its_train_call(ga, tmp_path, monkeypatch):
    mod, engine = ga
    real = mod.run_layer_major
    calls = []

    def once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return None, "simulated abort"
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "run_layer_major", once)
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 0 and len(calls) == 1
    trainer = _LAST[0]
    assert not [k for k in trainer.__dict__ if k.startswith("_unsloth_layer_major_")]
    trainer.train()
    assert _windows(engine) == 2
    _LAST.clear()


def test_prepare_inputs_overrides_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga
    seen = []

    class Prep(transformers.Trainer):
        def _prepare_inputs(self, inputs):
            sync = self.accelerator.sync_gradients
            seen.append(sync)
            inputs = super()._prepare_inputs(inputs)
            if sync:
                inputs["labels"] = inputs["labels"].clone()
                inputs["labels"][:, :2] = -100
            return inputs

    a = _train(mod, tmp_path, monkeypatch, "0", trainer_base = Prep)
    first, seen[:] = list(seen), []
    engine.layer_major_stats(reset = True)
    b = _train(mod, tmp_path, monkeypatch, "1", trainer_base = Prep)
    assert _windows(engine) == 0 and seen == first == [False, False, True] * 2
    _same(a, b)


def test_trainer_classes_are_matched_by_identity_not_name(ga, tmp_path, monkeypatch):
    mod, engine = ga

    def training_step(self, model, inputs, *args, **kwargs):
        inputs["input_ids"] = (inputs["input_ids"] + 1) % 256
        return transformers.Trainer.training_step(self, model, inputs, *args, **kwargs)

    Lookalike = type("UnslothTrainer", (transformers.Trainer,), {"training_step": training_step})
    Lookalike.__module__ = "unsloth_finetune"
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", trainer_base = Lookalike)
    assert _windows(engine) == 0


@pytest.mark.parametrize("kind", ["function_mode", "dispatch_mode", "autocast"])
def test_caller_side_modes_are_ineligible(ga, tmp_path, monkeypatch, kind):
    """These modes are thread-local, so the window's workers would run without them."""
    from torch.utils._python_dispatch import TorchDispatchMode

    mod, engine = ga

    class Passthrough(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    class FunctionPassthrough(torch.overrides.TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    class Enter(transformers.TrainerCallback):
        ctx = None

        def on_step_begin(self, args, state, control, **kwargs):
            if kind == "function_mode":
                self.ctx = FunctionPassthrough()
            elif kind == "dispatch_mode":
                self.ctx = Passthrough()
            else:
                self.ctx = torch.autocast("cpu", dtype = torch.bfloat16, enabled = True)
            self.ctx.__enter__()

        def on_step_end(self, args, state, control, **kwargs):
            self.ctx.__exit__(None, None, None)
            self.ctx = None

    cb = Enter()
    _with_init(monkeypatch, lambda self: self.add_callback(cb))
    if kind == "function_mode":
        # Dynamo tracing mask builders under a user mode is not under test here.
        monkeypatch.setattr(torch._dynamo.config, "disable", True)
    engine.layer_major_stats(reset = True)
    try:
        _train(mod, tmp_path, monkeypatch, "1", steps = 1)
    finally:
        # A step that raised skips on_step_end, and a leftover mode would decline later tests.
        if cb.ctx is not None:
            cb.ctx.__exit__(None, None, None)
    assert _windows(engine) == 0


@pytest.mark.parametrize("stall, want", [(None, 0), (1.0, 0), (50.0, 2)])
def test_default_is_auto_and_zero_stays_off(ga, tmp_path, monkeypatch, stall, want):
    mod, engine = ga
    assert mod._DEFAULT_MODE == "auto"
    for value, mode in (("", "auto"), ("0", "off"), ("off", "off"), ("1", "on"), ("auto", "auto")):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", value)
        assert mod._mode() == mode, value
    monkeypatch.delenv("UNSLOTH_OFFLOAD_LAYER_MAJOR")
    assert mod._mode() == "auto"
    engine.layer_major_stats(reset = True)
    off = _train(mod, tmp_path, monkeypatch, "0", steps = 4, stall = 50.0)
    assert _windows(engine) == 0
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, None, steps = 4, stall = stall)
    assert _windows(engine) == want
    _same(off, run)


def test_auto_measures_the_standard_step_peak_in_its_probe_step(ga, tmp_path, monkeypatch):
    mod, engine = ga
    calls, seen = [], []
    monkeypatch.setattr(
        mod, "_peak_probe_start", lambda model: calls.append("start") or {"card": 1}
    )
    monkeypatch.setattr(
        mod, "_peak_probe_end", lambda start: calls.append(("end", start)) or {"card": 7}
    )
    fits = mod._fits
    monkeypatch.setattr(
        mod, "_fits", lambda *a: seen.append(a[3] if len(a) > 3 else None) or fits(*a)
    )
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, None, steps = 4, stall = 50.0)
    assert calls == ["start", ("end", {"card": 1})]
    assert seen == [{"card": 7}, {"card": 7}] and _windows(engine) == 2


def test_auto_without_stall_stats_runs_after_the_measured_probe(ga, tmp_path, monkeypatch):
    mod, engine = ga
    monkeypatch.setattr(sys.modules[_Swap.__module__], "_TIMING", False, raising = False)
    engine.layer_major_stats(reset = True)
    off = _train(mod, tmp_path, monkeypatch, "0", steps = 4)
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, None, steps = 4)
    assert _windows(engine) == 2
    _same(off, run)


def test_peak_probe_leaves_the_process_peak_counters_alone(ga, monkeypatch):
    mod, engine = ga
    card = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod, "_cuda_devices", lambda model: [card])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: 350)

    def reset(*a, **k):
        raise AssertionError("peak counters reset")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    start = mod._peak_probe_start(None)
    assert start == {card: 100}
    assert mod._peak_probe_end(start) == {card: 250}


def test_auto_declines_when_the_inputs_do_not_fit_beside_the_step_peak(ga, monkeypatch):
    mod, engine = ga
    model = _model()
    layers = model.get_base_model().model.layers
    samples = [{"input_ids": torch.zeros(2, 2048, dtype = torch.long)} for _ in range(3)]
    need = engine.boundary_bytes([2 * 2048] * 3, 64, len(layers), 4)
    card = torch.device("cuda", 0)
    usable = int(need / 0.6) * 2  # the 60% rule alone accepts
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mod, "_usable_cuda_bytes", lambda device: usable)
    assert mod._fits(model, layers, samples)[0] is True
    assert mod._fits(model, layers, samples, {card: int(0.9 * usable) - need})[0] is True
    ok, why = mod._fits(model, layers, samples, {card: int(0.9 * usable) - need + 1})
    assert ok is False and "standard step" in why, why


def test_only_known_setup_wrappers_may_shadow_trainer_methods(ga):
    import types

    mod, engine = ga
    stub = transformers.Trainer.__new__(transformers.Trainer)
    stub.train = types.MethodType(transformers.Trainer.train, stub)
    stub._prepare_dataset = lambda *a, **k: None
    assert mod._instance_overrides(stub) is None
    stub._load_optimizer_and_scheduler = lambda *a, **k: None
    stub._save_optimizer_and_scheduler = lambda *a, **k: None
    assert mod._instance_overrides(stub) is None
    stub._prepare_inputs = types.MethodType(transformers.Trainer._prepare_inputs, stub)
    assert mod._instance_overrides(stub) == "_prepare_inputs"
    del stub._prepare_inputs
    stub.get_eval_dataloader = stub.get_test_dataloader = lambda *a, **k: None
    assert mod._instance_overrides(stub) is None
    stub.evaluate = lambda *a, **k: None
    assert mod._instance_overrides(stub) == "evaluate"
    stub.evaluate._unsloth_layer_major_safe = True
    assert mod._instance_overrides(stub) is None


@pytest.mark.parametrize("feature", ["optimizer_state", "async_checkpoint", "cpu_step"])
def test_offloaded_optimizer_and_async_checkpoints_keep_the_windows(
    ga, tmp_path, monkeypatch, feature
):
    from unsloth.models._async_checkpoint import install_async_checkpoint
    from unsloth.optimizers.cpu_offload_step import install_cpu_optimizer_step
    from unsloth.optimizers.state_offload import install_optimizer_state_offload

    mod, engine = ga
    install, env, extra = {
        "optimizer_state": (install_optimizer_state_offload, "UNSLOTH_OFFLOAD_OPTIMIZER_STATE", {}),
        "async_checkpoint": (
            install_async_checkpoint, "UNSLOTH_ASYNC_CHECKPOINT", dict(save_strategy = "steps", save_steps = 1),
        ),
        # Float32 LoRA weights: this step declines and leaves its wrapper behind.
        "cpu_step": (install_cpu_optimizer_step, "UNSLOTH_CPU_OPTIMIZER_STEP", {}),
    }[feature]  # fmt: skip
    monkeypatch.setenv(env, "1")
    installed = []
    _with_init(monkeypatch, lambda self: installed.append(install(self)))
    engine.layer_major_stats(reset = True)
    standard = _train(mod, tmp_path, monkeypatch, "0", **extra)
    assert _windows(engine) == 0
    windows = _train(mod, tmp_path, monkeypatch, "1", **extra)
    assert installed == [True, True] and _windows(engine) == 2
    _same(standard, windows)


def test_a_stop_request_keeps_the_step_standard(ga, tmp_path, monkeypatch):
    mod, engine = ga

    class Stop(transformers.TrainerCallback):
        done = False

        def on_step_begin(self, args, state, control, **kwargs):
            # Once: the next epoch's steps then carry whatever the stopped step accumulated.
            if state.global_step == 1 and not self.done:
                self.done = True
                control.should_epoch_stop = True

    _with_init(monkeypatch, lambda self: self.add_callback(Stop()))
    # 4 steps per epoch; max_steps 6 runs into the second epoch after the stop.
    a = _train(mod, tmp_path, monkeypatch, "0", steps = 6)
    engine.layer_major_stats(reset = True)
    b = _train(mod, tmp_path, monkeypatch, "1", steps = 6)
    assert _windows(engine) >= 1
    _same(a, b)


def test_optimizers_with_a_train_hook_are_ineligible(ga, tmp_path, monkeypatch):
    mod, engine = ga
    seen = []

    class Hooked(torch.optim.AdamW):
        def train(self):
            seen.append(any(p.grad is not None for g in self.param_groups for p in g["params"]))

    a = _train(
        mod,
        tmp_path,
        monkeypatch,
        "0",
        trainer_kwargs = {"optimizer_cls_and_kwargs": (Hooked, {"lr": 1e-2})},
    )
    first, seen[:] = list(seen), []
    engine.layer_major_stats(reset = True)
    b = _train(
        mod,
        tmp_path,
        monkeypatch,
        "1",
        trainer_kwargs = {"optimizer_cls_and_kwargs": (Hooked, {"lr": 1e-2})},
    )
    assert _windows(engine) == 0 and seen == first
    _same(a, b)


def test_untrusted_forward_hooks_are_ineligible(ga, tmp_path, monkeypatch, capsys):
    mod, engine = ga

    def hook(model):
        emb = model.get_base_model().model.embed_tokens
        emb.register_forward_hook(lambda module, args, out: out * (1 + 0.01 * torch.rand(())))

    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1", model_hook = hook)
    assert _windows(engine) == 0
    assert "forward hook on" in capsys.readouterr().out
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "1")
    assert _windows(engine) == 2


def test_instance_training_step_overrides_keep_no_prefetched_batch(ga, tmp_path, monkeypatch):
    import gc
    import types
    import weakref

    mod, engine = ga
    refs = []
    real = transformers.Trainer.get_batch_samples

    def recording(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        refs[:] = [weakref.ref(b["input_ids"]) for b in out[0]]
        return out

    monkeypatch.setattr(transformers.Trainer, "get_batch_samples", recording)

    def standalone(
        self,
        model,
        inputs,
        num_items_in_batch = None,
    ):
        model.train()
        loss = model(**inputs).loss / self.args.gradient_accumulation_steps
        loss.backward()
        return loss.detach()

    alive = []

    class AtEnd(transformers.TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            gc.collect()
            alive.append(sum(r() is not None for r in refs))

    def install(self):
        self.training_step = types.MethodType(standalone, self)
        self.add_callback(AtEnd())

    _with_init(monkeypatch, install)
    _train(mod, tmp_path, monkeypatch, "0")
    _train(mod, tmp_path, monkeypatch, "1")
    # Compare with standard accumulation: some transformers versions keep micro-batches in loop locals.
    assert refs and len(alive) == 2 and alive[1] == alive[0], alive
    assert "_unsloth_layer_major_batch" not in _LAST[0].__dict__
    _LAST.clear()


def test_windows_wait_until_torch_compile_has_settled(ga, tmp_path, monkeypatch, capsys):
    mod, engine = ga
    if getattr(mod, "compile_epoch", None) is None:
        pytest.skip("unsloth_zoo without compile watching")
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", steps = 4)

    def epoch():
        trainer = _LAST[0] if _LAST else None
        step = trainer.state.global_step if trainer is not None else 0
        return (min(step, 1),)

    monkeypatch.setattr(mod, "compile_epoch", epoch)
    monkeypatch.setattr(mod, "_compiled_code", lambda layers: True)
    engine.layer_major_stats(reset = True)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", steps = 4)
    assert _windows(engine) == 2
    assert "while torch.compile is still building graphs" in capsys.readouterr().out
    assert l0 == l1
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_forward_calling_a_compiled_function_is_compiled_code(ga, wrapped):
    import functools

    mod, _ = ga
    source = (
        "import torch\n"
        "def Norm_forward(self, x):\n"
        "    return x * self.weight\n"
        "class Norm(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.weight = torch.nn.Parameter(torch.ones(4))\n"
        "    def forward(self, x):\n"
        "        return Norm_forward(self, x = x)\n"
    )
    space = {"__name__": "generated_module"}
    exec(compile(source, "generated_module.py", "exec"), space)
    layers = torch.nn.ModuleList([torch.nn.Sequential(space["Norm"]())])
    assert not mod._compiled_code(layers)
    compiled = torch.compile(space["Norm_forward"])
    space["Norm_forward"] = (
        functools.wraps(space["Norm_forward"])(compiled) if wrapped else compiled
    )
    assert mod._compiled_code(layers)


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("arch", sorted(_MOE))
def test_moe_trainer_matches_standard_accumulation_bitwise(
    ga, tmp_path, monkeypatch, arch, reentrant
):
    mod, engine = ga
    _needs_router_losses(engine)
    engine.layer_major_stats(reset = True)
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", arch = arch, reentrant = reentrant)
    assert _windows(engine) == 0
    # The standard run already built compiled graphs, so the first-step compile hold is bypassed.
    monkeypatch.setattr(mod, "_compiled_code", lambda layers: False)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", arch = arch, reentrant = reentrant)
    assert _windows(engine) == 2 and engine.layer_major_stats()["aborts"] == 0
    assert l0 == l1 and len(l0) == 2
    assert w0.keys() == w1.keys() and any(
        k.endswith((".gate.weight", ".router.weight")) for k in w0
    )
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


@pytest.mark.parametrize("arch", ["Qwen3Moe", "Mixtral"])
def test_moe_trl_sft_trainer_matches_standard_accumulation_bitwise(ga, tmp_path, monkeypatch, arch):
    mod, engine = ga
    _needs_router_losses(engine)
    engine.layer_major_stats(reset = True)
    w0, l0 = _sft(mod, tmp_path, monkeypatch, "0", arch = arch, reentrant = False)
    assert _windows(engine) == 0
    # The standard run already built compiled graphs, so the first-step compile hold is bypassed.
    monkeypatch.setattr(mod, "_compiled_code", lambda layers: False)
    w1, l1 = _sft(mod, tmp_path, monkeypatch, "1", arch = arch, reentrant = False)
    assert _windows(engine) == 2
    assert l0 == l1 and len(l0) == 2
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


@pytest.mark.parametrize("source", ["trainer", "batch"])
def test_router_logits_requested_per_call_are_counted_in_the_memory_check(ga, source):
    from types import SimpleNamespace

    mod, _ = ga
    model = _model(arch = "Qwen3Moe")
    config = model.config.get_text_config()
    config.output_router_logits = False
    layers = model.get_base_model().model.layers
    samples = [{"input_ids": torch.zeros(2, 20, dtype = torch.long)} for _ in range(3)]
    _, base = mod._fits(model, layers, samples)
    trainer = SimpleNamespace(aux_loss_enabled = source == "trainer")
    if source == "batch":
        samples[0]["output_router_logits"] = True
    _, need = mod._fits(model, layers, samples, None, mod._requests_router_logits(trainer, samples))
    assert need - base == 3 * 2 * 20 * config.num_experts * len(layers) * 4


def test_a_private_generator_in_the_model_keeps_the_step_standard(
    ga, tmp_path, monkeypatch, capsys
):
    mod, engine = ga

    class PrivateNoise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gen = torch.Generator().manual_seed(1234)

        def forward(self, x):
            mask = (torch.rand(x.shape, generator = self.gen) > 0.1).to(x.dtype)
            return x * mask / 0.9

    def hook(model):
        for layer in model.get_base_model().model.layers:
            layer.mlp.act_fn = torch.nn.Sequential(layer.mlp.act_fn, PrivateNoise())

    w0, l0, _ = _train(
        mod, tmp_path, monkeypatch, "0", model_hook = hook, steps = 3, collate = _fixed_collate
    )
    engine.layer_major_stats(reset = True)
    w1, l1, _ = _train(
        mod, tmp_path, monkeypatch, "1", model_hook = hook, steps = 3, collate = _fixed_collate
    )
    assert _windows(engine) == 0
    assert "private torch.Generator" in capsys.readouterr().out
    assert l0 == l1
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


def test_an_engine_without_draw_plans_keeps_auto_to_the_proven_decoders(
    ga, tmp_path, monkeypatch, capsys
):
    mod, engine = ga
    monkeypatch.setattr(mod, "_engine_rng", lambda: False)
    engine.layer_major_stats(reset = True)
    _train(mod, tmp_path, monkeypatch, "auto", arch = "Olmo", steps = 4, stall = 50.0)
    assert _windows(engine) == 0
    assert "need a newer unsloth_zoo" in capsys.readouterr().out
    _train(mod, tmp_path, monkeypatch, "auto", arch = "Llama", steps = 4, stall = 50.0)
    assert _windows(engine) == 2


def test_cached_visual_features_count_as_images_for_deepstack(ga):
    mod, _ = ga

    class Deepstack(torch.nn.Module):
        def _deepstack_process(self, *args):
            return args[0]

    model = torch.nn.Sequential(Deepstack())
    text = {"input_ids": torch.zeros(1, 4, dtype = torch.long)}
    cached = dict(text, mm_encoder_outputs = {"image": torch.zeros(1, 2, 8), "video": None})
    assert mod._between_layers_blocker(model, [text, text]) is None
    assert "deepstack" in mod._between_layers_blocker(model, [text, cached])


def test_windows_that_always_need_a_new_graph_stop_after_a_pause(ga, tmp_path, monkeypatch, capsys):
    mod, engine = ga
    if getattr(mod, "compile_epoch", None) is None:
        pytest.skip("unsloth_zoo without compile watching")
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", steps = 8)
    calls = []

    def always_compiles(layers, fns, **kwargs):
        calls.append(len(fns))
        return None, f"{mod.COMPILED_IN_WINDOW} (decoder backward: cache miss in forward)"

    monkeypatch.setattr(mod, "run_layer_major", always_compiles)
    monkeypatch.setattr(mod, "_compile_settled", lambda trainer, layers: True)
    monkeypatch.setattr(mod, "_COMPILE_RETRY_STEPS", 2)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", steps = 8)
    # Steps 1-2 roll back, 3-4 wait, step 5 retries and rolls back, then no windows.
    assert len(calls) == 3, calls
    out = capsys.readouterr().out
    assert "windows get one more try" in out and "again after a pause" in out
    assert l0 == l1
    for k in w0:
        assert torch.equal(w0[k], w1[k]), k


@pytest.mark.parametrize(
    "backend, cuda, accel, expected",
    [
        ("xccl", False, "xpu", torch.device("xpu", 2)),
        ("hccl", False, "hpu", torch.device("hpu", 2)),
        ("xccl", False, None, torch.device("cpu")),
        ("xpu:xccl,cpu:gloo", False, "xpu", torch.device("cpu")),
        ("nccl", True, None, torch.device("cuda", 1)),
        ("gloo", True, "cuda", torch.device("cpu")),
    ],
)
def test_collective_device_follows_the_backend(ga, monkeypatch, backend, cuda, accel, expected):
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group = None: backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    fake_accel = types.SimpleNamespace(
        is_available = lambda: accel is not None,
        current_accelerator = lambda: None if accel is None else torch.device(accel),
    )
    monkeypatch.setattr(torch, "accelerator", fake_accel, raising = False)
    monkeypatch.setattr(
        torch, "get_device_module", lambda t: types.SimpleNamespace(current_device = lambda: 2)
    )
    mod, _ = ga
    assert mod._collective_device(None) == expected


@pytest.mark.parametrize(
    "window_s, windows, first_s, eval_s",
    [
        (1.3, 3, 1.0, 0.0),
        (0.9, 6, 1.0, 0.0),
        (0.5, 8, 1.0, 0.0),
        (1.3, 3, 3.0, 0.0),
        (2.0, 3, 1.0, 10.0),
    ],
)
def test_auto_keeps_windows_only_when_they_are_not_slower(
    ga, tmp_path, monkeypatch, capsys, window_s, windows, first_s, eval_s
):
    import types

    mod, engine = ga
    _needs_rng_plans(mod)
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 10)
    clock = [0.0]
    steps = [0]

    def perf_counter():
        # A step's time is added at its first training_step return; between-step work at the next start.
        state = _LAST[0].__dict__.get("_unsloth_layer_major_timing") if _LAST else None
        if sys._getframe(1).f_code.co_name == "_timing_step_begin":
            steps[0] += 1
            clock[0] += eval_s if steps[0] > 1 and steps[0] % 2 == 1 else 0.0
        elif state is not None and state["end"] is None:
            if state["kind"] == "win":
                clock[0] += window_s
            else:
                clock[0] += first_s if steps[0] == 1 else 1.0
        return clock[0]

    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter = perf_counter))
    synced = []
    monkeypatch.setattr(
        mod,
        "_timing_sync",
        lambda trainer, state: synced.append(state["decided"]),
    )
    capsys.readouterr()
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, "auto", steps = 10, stall = 50.0)
    out = capsys.readouterr().out
    assert _windows(engine) == windows, out
    assert synced and not any(synced), synced  # device syncs only while the decision is open
    assert ("layer-major steps took" in out) == (window_s > 1.0)
    _same(base, run)


@pytest.mark.parametrize("window_s, windows, off", [(0.5, 7, False), (1.3, 3, True)])
def test_auto_timing_keeps_the_first_compile_free_standard_step(
    ga, tmp_path, monkeypatch, capsys, window_s, windows, off
):
    import types

    mod, engine = ga
    _needs_rng_plans(mod)
    if getattr(mod, "compile_epoch", None) is None:
        pytest.skip("unsloth_zoo without compile watching")
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 10)

    def epoch():
        trainer = _LAST[0] if _LAST else None
        step = trainer.state.global_step if trainer is not None else 0
        return (min(step, 2),)

    monkeypatch.setattr(mod, "compile_epoch", epoch)
    monkeypatch.setattr(mod, "_compiled_code", lambda layers: True)
    clock = [0.0]

    def perf_counter():
        state = _LAST[0].__dict__.get("_unsloth_layer_major_timing") if _LAST else None
        if (
            sys._getframe(1).f_code.co_name != "_timing_step_begin"
            and state is not None
            and state["end"] is None
        ):
            clock[0] += window_s if state["kind"] == "win" else 1.0
        return clock[0]

    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter = perf_counter))
    capsys.readouterr()
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, "auto", steps = 10, stall = 50.0)
    out = capsys.readouterr().out
    assert _windows(engine) == windows, out
    assert ("layer-major steps took" in out) == off, out
    assert ("to time them against the layer-major steps" in out) == off, out
    _same(base, run)


def test_auto_timing_skips_short_remainder_steps(ga, tmp_path, monkeypatch, capsys):
    """14 rows give a one-micro-batch last step, fast enough to skew the timing if counted."""
    import types

    mod, engine = ga
    _needs_rng_plans(mod)
    monkeypatch.setattr(_Data.__init__, "__defaults__", (14,))
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 12)
    clock = [0.0]

    def perf_counter():
        state = _LAST[0].__dict__.get("_unsloth_layer_major_timing") if _LAST else None
        if (
            sys._getframe(1).f_code.co_name != "_timing_step_begin"
            and state is not None
            and state["end"] is None
        ):
            clock[0] += 0.7 if state["kind"] == "win" else (1.0 if state["full"] else 0.1)
        return clock[0]

    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter = perf_counter))
    capsys.readouterr()
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, "auto", steps = 12, stall = 50.0)
    out = capsys.readouterr().out
    assert "layer-major steps took" not in out, out
    assert _windows(engine) > 3, out
    _same(base, run)


@pytest.mark.parametrize(
    "mode, swap, stall, most",
    [("auto", False, 50.0, 0), ("0", True, 50.0, 0), ("auto", True, None, 4)],
)
def test_timing_syncs_only_while_auto_can_decide(
    ga, tmp_path, monkeypatch, mode, swap, stall, most
):
    mod, _ = ga
    synced = []
    monkeypatch.setattr(mod, "_timing_sync", lambda trainer, state: synced.append(1))
    _train(mod, tmp_path, monkeypatch, mode, swap = swap, steps = 8, stall = stall)
    assert len(synced) <= most, len(synced)


def test_timing_sync_targets_only_the_model_devices(ga, monkeypatch):
    import types

    mod, _ = ga
    calls = []
    fake = types.SimpleNamespace(synchronize = lambda device: calls.append(str(device)))
    monkeypatch.setattr(mod.torch, "cuda", fake, raising = False)
    trainer = types.SimpleNamespace(model = torch.nn.Linear(2, 2))
    state = {}
    mod._timing_sync(trainer, state)
    assert calls == [] and state["devices"] == ()
    state = {"devices": (torch.device("cuda", 1),)}
    mod._timing_sync(trainer, state)
    assert calls == ["cuda:1"]


def test_fitting_group_picks_the_largest_group_whose_inputs_fit(ga, monkeypatch):
    mod, _ = ga

    def fits_up_to(limit):
        return lambda model, layers, samples, peak = None, router = False: (
            (True, len(samples)) if len(samples) <= limit else (False, "too long")
        )

    monkeypatch.setattr(mod, "_fits", fits_up_to(2))
    assert mod._fitting_group(None, None, list(range(4)), None, False) == (2, 2)
    monkeypatch.setattr(mod, "_fits", fits_up_to(3))
    assert mod._fitting_group(None, None, list(range(4)), None, False) == (3, 3)
    monkeypatch.setattr(mod, "_fits", fits_up_to(1))
    assert mod._fitting_group(None, None, list(range(4)), None, False) is None


def test_steps_whose_inputs_do_not_fit_together_window_over_groups(
    ga, tmp_path, monkeypatch, capsys
):
    mod, engine = ga
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 2)
    real = mod._fits
    monkeypatch.setattr(
        mod,
        "_fits",
        lambda model, layers, samples, peak = None, router = False: (
            real(model, layers, samples, peak, router) if len(samples) <= 2 else (False, "too long")
        ),
    )
    engine.layer_major_stats(reset = True)
    capsys.readouterr()
    run = _train(mod, tmp_path, monkeypatch, "1", steps = 2)
    stats = engine.layer_major_stats()
    assert stats["windows"] == 2 and stats["micro_batches"] == 4, stats
    _same(base, run)


@pytest.mark.parametrize("window_s, windows", [(1.3, 3), (0.5, 8)])
def test_auto_times_groups_that_leave_a_micro_batch_over(
    ga, tmp_path, monkeypatch, capsys, window_s, windows
):
    mod, engine = ga
    _needs_rng_plans(mod)
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 10, ga = 3)
    real = mod._fits
    monkeypatch.setattr(
        mod,
        "_fits",
        lambda model, layers, samples, peak = None, router = False: (
            real(model, layers, samples, peak, router) if len(samples) <= 2 else (False, "too long")
        ),
    )
    clock = [0.0]

    def perf_counter():
        state = _LAST[0].__dict__.get("_unsloth_layer_major_timing") if _LAST else None
        begins = sys._getframe(1).f_code.co_name == "_timing_step_begin"
        if not begins and state is not None and state["calls"] == state["n"]:
            clock[0] += window_s if state["kind"] == "win" else 1.0
        return clock[0]

    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter = perf_counter))
    engine.layer_major_stats(reset = True)
    capsys.readouterr()
    run = _train(mod, tmp_path, monkeypatch, "auto", steps = 10, ga = 3, stall = 50.0)
    out = capsys.readouterr().out
    assert "groups of 2 micro-batches" in out
    assert engine.layer_major_stats()["windows"] == windows, out
    assert ("layer-major steps took" in out) == (window_s > 1.0), out
    _same(base, run)


def test_groups_with_dropout_continue_the_generators_bitwise(ga, tmp_path, monkeypatch):
    mod, engine = ga
    _needs_rng_plans(mod)
    kw = {"collate": _fixed_collate, "steps": 3, "ga": 4, "dropout": 0.1}
    w0, l0, _ = _train(mod, tmp_path, monkeypatch, "0", **kw)
    real = mod._fits
    monkeypatch.setattr(
        mod,
        "_fits",
        lambda model, layers, samples, peak = None, router = False: (
            real(model, layers, samples, peak, router) if len(samples) <= 2 else (False, "too long")
        ),
    )
    engine.layer_major_stats(reset = True)
    w1, l1, _ = _train(mod, tmp_path, monkeypatch, "1", **kw)
    stats = engine.layer_major_stats()
    assert stats["windows"] == 4 and stats["micro_batches"] == 8, stats
    assert stats["rng_mismatches"] == 0
    _assert_bitwise((w0, l0), (w1, l1))


def _later_group_rolls_back(mod, monkeypatch, why):
    monkeypatch.setattr(mod, "_fitting_group", lambda *a: (2, 0))
    real_fits = mod._fits
    monkeypatch.setattr(
        mod,
        "_fits",
        lambda model, layers, samples, peak = None, router = False: (
            real_fits(model, layers, samples, peak, router)
            if len(samples) <= 2
            else (False, "too long")
        ),
    )
    real_run = mod.run_layer_major
    calls = []

    def second_group_rolls_back(layers, fns, **kwargs):
        calls.append(len(fns))
        if len(calls) % 2 == 0:
            return None, why
        return real_run(layers, fns, **kwargs)

    monkeypatch.setattr(mod, "run_layer_major", second_group_rolls_back)
    return calls


def test_a_later_group_that_stops_windows_keeps_the_earlier_group_and_stops_later_steps(
    ga, tmp_path, monkeypatch, capsys
):
    mod, engine = ga
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 3, ga = 4)
    calls = _later_group_rolls_back(mod, monkeypatch, "a test protocol break")
    engine.layer_major_stats(reset = True)
    capsys.readouterr()
    run = _train(mod, tmp_path, monkeypatch, "1", steps = 3, ga = 4)
    assert calls == [2, 2], calls
    assert engine.layer_major_stats()["windows"] == 1
    assert "stopped (a test protocol break)" in capsys.readouterr().out
    _same(base, run)


def test_a_later_group_that_rolls_back_leaves_the_earlier_group_and_runs_the_rest_standard(
    ga, tmp_path, monkeypatch
):
    mod, engine = ga
    base = _train(mod, tmp_path, monkeypatch, "0", steps = 2, ga = 4)
    calls = _later_group_rolls_back(mod, monkeypatch, "another layer-major window is running")
    real_begin = mod._timing_step_begin
    filed = []

    def begin(trainer, samples = None):
        state = trainer.__dict__.get("_unsloth_layer_major_timing")
        if state is not None and state["t"] is not None:
            filed.append(state["full"])
        return real_begin(trainer, samples)

    monkeypatch.setattr(mod, "_timing_step_begin", begin)
    engine.layer_major_stats(reset = True)
    run = _train(mod, tmp_path, monkeypatch, "1", steps = 2, ga = 4)
    assert calls == [2, 2, 2, 2], calls
    assert engine.layer_major_stats()["windows"] == 2
    assert filed and not any(filed), filed
    _same(base, run)


def test_the_fit_counts_swapped_layers_that_are_off_the_card(ga):
    """A window after a host promotion ran out of memory: the layers a step loads ahead had just been released."""
    mod, _ = ga
    card = torch.device("cuda", 0)

    class Block:
        def __init__(
            self,
            resident,
            vram = False,
        ):
            self.resident, self.slot, self.vram = resident, 0 if resident else None, vram

        def nbytes(self):
            return 400

        def in_vram(self):
            return self.vram

    swapper = types.SimpleNamespace(
        blocks = [Block(True), Block(True), Block(False), Block(True, vram = True)]
    )
    trainer = types.SimpleNamespace()
    state = mod._auto_state(trainer)
    assert mod._peak_with_layers(trainer, swapper) is None
    state.update(peak = {card: 1000}, loaded = mod._loaded_bytes(swapper))
    assert state["loaded"] == 800
    assert mod._peak_with_layers(trainer, swapper) == {
        card: 1400
    }  # one more layer than a standard step
    for block in swapper.blocks[:2]:
        block.resident, block.slot = False, None
    assert mod._peak_with_layers(trainer, swapper) == {card: 2200}
    assert mod._peak_with_layers(trainer, types.SimpleNamespace()) == {card: 1000 + 800}
