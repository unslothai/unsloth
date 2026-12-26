# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Runs real train() steps on CPU with a tiny random model; Triton/GPU kernels are not covered."""

from __future__ import annotations

import os

# CPU-only: no compile/dynamo or mixed precision. Must be set before torch/unsloth import.
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "no")

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest


# daily-fresh-fetch collects this dir with only pytest installed.
if importlib.util.find_spec("torch") is None:
    pytest.skip(
        "torch not installed; fake CPU train needs the real runtime", allow_module_level = True
    )

# Apply the CUDA spoof before any unsloth-touching import.
_SPOOF_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SPOOF_DIR))
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()

import torch  # noqa: E402


# The generated GRPO trainer hard-decorates with @torch.compile, which reaches real CUDA via dynamo;
# make it an eager passthrough before unsloth generates the trainer.
def _eager_compile(
    model = None,
    *args,
    **kwargs,
):
    if callable(model):
        return model
    return lambda fn: fn


def _is_cuda_dev(d):
    try:
        return d is not None and torch.device(d).type == "cuda"
    except Exception:
        return False


def _fake_cpu_gpu(mp):
    """Spoofs a GPU-less box via the caller's MonkeyPatch so it reverts; import-time patching would leak."""
    mp.setattr(torch, "compile", _eager_compile)

    # Fallback: let dynamo fall back to eager and skip its stream-capture probe on GPU-less boxes.
    try:
        # Aliased: a bare `import torch._dynamo` would rebind `torch` as a local.
        import torch._dynamo as _dynamo
        mp.setattr(_dynamo.config, "suppress_errors", True)
    except Exception:
        pass
    # torch.accelerator only exists from torch 2.6 onwards.
    if hasattr(torch, "accelerator"):
        mp.setattr(torch.accelerator, "is_available", lambda *a, **k: False)

    # Redirect cuda allocations to CPU: the spoof keeps real allocators, but inductor allocates on cuda.
    # torch.device("meta") recognises factories through a set cached on first use. Built after the wrappers
    # below, it holds them instead of the real factories, so transformers 5's `torch.tensor([]).device` meta
    # probe reads cpu, runs _init_weights on the meta model, and leaves RoPE inv_freq uninitialised.
    try:
        from torch.utils._device import _device_constructors
        _device_constructors()
    except Exception:
        pass
    for _name in (
        "empty",
        "zeros",
        "ones",
        "full",
        "tensor",
        "arange",
        "randn",
        "rand",
        "randint",
        "empty_like",
        "zeros_like",
        "ones_like",
    ):
        _orig = getattr(torch, _name, None)
        if _orig is None:
            continue

        def _redir(
            *args,
            _orig = _orig,
            **kwargs,
        ):
            if _is_cuda_dev(kwargs.get("device")):
                kwargs["device"] = "cpu"
            return _orig(*args, **kwargs)

        mp.setattr(torch, _name, _redir)

    _orig_to = torch.Tensor.to

    def _to_cpu(self, *args, **kwargs):
        args = tuple("cpu" if _is_cuda_dev(a) else a for a in args)
        if _is_cuda_dev(kwargs.get("device")):
            kwargs["device"] = "cpu"
        return _orig_to(self, *args, **kwargs)

    mp.setattr(torch.Tensor, "to", _to_cpu)
    mp.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)

    # Adam's _cuda_graph_capture_health_check() probes stream capture.
    mp.setattr(torch.cuda, "is_current_stream_capturing", lambda *a, **k: False, raising = False)
    try:
        import torch.cuda.graphs as _cg
        mp.setattr(_cg, "_cuda_isCurrentStreamCapturing", lambda *a, **k: False, raising = False)
    except Exception:
        pass

    # A broken libmlx.so in shared site-packages crashes transformers' is_mlx_array probe on Linux.
    try:
        import transformers.utils.generic as _g
        mp.setattr(_g, "_is_mlx_available", False, raising = False)
    except Exception:
        pass


@pytest.fixture(scope = "module", autouse = True)
def _cpu_only_torch():
    """Module-scoped so the spoof is in place before _require_stack imports unsloth and builds trainers."""
    with pytest.MonkeyPatch.context() as mp:
        _fake_cpu_gpu(mp)
        yield mp


# Dense model on purpose: MoE routes through a CUDA-only Triton kernel.
_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _guard_finite_logits(model):
    """Bounds logits to a finite range so torch.multinomial in GRPO sampling never sees inf or nan."""

    def _finite_logits_hook(_module, _inputs, output):
        logits = getattr(output, "logits", None)
        if logits is None:
            return output
        output.logits = torch.nan_to_num(logits).clamp(-30.0, 30.0)
        return output

    model.register_forward_hook(_finite_logits_hook)
    return model


def _load_plain():
    """Tiny plain HF model + tokenizer on CPU. Skips (not fails) if the model
    cannot be fetched -- that is a network/hub issue, not an unsloth regression."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        # No dtype kwarg: `dtype=` fails at the 4.52.4 floor, `torch_dtype=` is deprecated from 4.57.6.
        tok = AutoTokenizer.from_pretrained(_MODEL)
        model = AutoModelForCausalLM.from_pretrained(_MODEL).to(torch.float32)
    except OSError as e:
        pytest.skip(f"could not fetch {_MODEL} (network/hub): {str(e)[:150]}")
    got = next(model.parameters()).dtype
    assert got == torch.float32, (
        f"the cast after load left the model in {got}, not float32. These tests compare "
        f"losses, so a silent dtype change is a silent change of what they measure."
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Unsloth's GRPO path calls model.for_training()/for_inference(), which plain HF models lack.
    if not hasattr(model, "for_training"):
        model.for_training = lambda *a, **k: model.train()
    if not hasattr(model, "for_inference"):
        model.for_inference = lambda *a, **k: model.eval()
    return model.to("cpu"), tok


@pytest.fixture(autouse = True)
def _require_stack(_cpu_only_torch):
    global torch  # the `import torch._dynamo` below would otherwise shadow it as local
    if importlib.util.find_spec("unsloth") is None or importlib.util.find_spec("trl") is None:
        pytest.skip("unsloth or trl not installed")
    import unsloth  # noqa: F401  -- patches TRL trainers to the Unsloth variants

    # `import unsloth` reinstalls the real torch.compile, so re-apply the eager passthrough and
    # flip dynamo's kill switch (inductor would crash on the spoofed device).
    _cpu_only_torch.setattr(torch, "compile", _eager_compile)
    try:
        import torch._dynamo  # noqa: E402
        _cpu_only_torch.setattr(torch._dynamo.config, "disable", True)
    except Exception:
        pass


def test_sft_trains_on_cpu(tmp_path):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    assert SFTTrainer.__name__ == "UnslothSFTTrainer", "SFT patch did not apply"
    model, tok = _load_plain()
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 8)
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft"),
        per_device_train_batch_size = 2,
        max_steps = 2,
        logging_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
    )
    SFTTrainer(model = model, processing_class = tok, args = cfg, train_dataset = ds).train()


def _skip_if_unsloth_refuses_grpo():
    # Unsloth refuses GRPO below trl 0.20.0; the floor lane runs below it.
    import trl
    from packaging.version import Version
    if Version(trl.__version__) < Version("0.20.0"):
        pytest.skip(f"unsloth refuses GRPO on trl {trl.__version__} (< 0.20.0)")


def test_grpo_trains_on_cpu(tmp_path):
    _skip_if_unsloth_refuses_grpo()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    assert GRPOTrainer.__name__ == "UnslothGRPOTrainer", "GRPO patch did not apply"
    model, tok = _load_plain()
    # Only GRPO samples, so only it needs the finite-logits guard; SFT/DPO keep raw outputs.
    _guard_finite_logits(model)
    ds = Dataset.from_list([{"prompt": "hi there"}] * 4)
    cfg = GRPOConfig(
        output_dir = str(tmp_path / "ci_grpo"),
        per_device_train_batch_size = 2,
        num_generations = 2,
        max_steps = 2,
        max_completion_length = 8,
        logging_steps = 1,
        report_to = "none",
        temperature = 1.0,
        beta = 0.0,
        save_strategy = "no",
        use_cpu = True,
        use_vllm = False,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
    )
    GRPOTrainer(
        model = model,
        processing_class = tok,
        reward_funcs = [lambda completions, **k: [float(len(c)) for c in completions]],
        args = cfg,
        train_dataset = ds,
    ).train()


def test_dpo_trains_on_cpu(tmp_path):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    assert DPOTrainer.__name__ == "UnslothDPOTrainer", "DPO patch did not apply"
    import inspect

    from trl.trainer import dpo_trainer

    # TRL 1.15 scores DPO through a fused LM head (a Triton kernel with no CPU path); skip only when
    # the installed TRL does this, so older TRL still trains here.
    if "fused_lm_head=True" in inspect.getsource(dpo_trainer):
        pytest.skip("this TRL computes DPO log-probs with a Triton GPU kernel only")
    model, tok = _load_plain()
    ds = Dataset.from_list(
        [{"prompt": "Hi", "chosen": " hello friend", "rejected": " go away"}] * 8
    )
    cfg = DPOConfig(
        output_dir = str(tmp_path / "ci_dpo"),
        per_device_train_batch_size = 2,
        max_steps = 2,
        logging_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        beta = 0.1,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
    )
    DPOTrainer(model = model, processing_class = tok, args = cfg, train_dataset = ds).train()


def test_grpo_evaluates_with_an_explicit_eval_batch_size(tmp_path):
    """Shrinking an explicit eval batch of 8 to the train batch of 2 split num_generations = 4 groups."""
    _skip_if_unsloth_refuses_grpo()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    model, tok = _load_plain()
    _guard_finite_logits(model)
    ds = Dataset.from_list([{"prompt": "hi there"}] * 8)
    cfg = GRPOConfig(
        output_dir = str(tmp_path / "ci_grpo_eval"),
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 2,
        per_device_eval_batch_size = 8,
        num_generations = 4,
        eval_strategy = "steps",
        max_completion_length = 8,
        report_to = "none",
        temperature = 1.0,
        beta = 0.0,
        save_strategy = "no",
        use_cpu = True,
        use_vllm = False,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
    )
    trainer = GRPOTrainer(
        model = model,
        processing_class = tok,
        reward_funcs = [lambda completions, **k: [float(len(c)) for c in completions]],
        args = cfg,
        train_dataset = ds,
        eval_dataset = ds,
    )
    assert trainer.args.per_device_eval_batch_size == 8
    assert "eval_loss" in trainer.evaluate()


def _group_trainer(
    algo,
    tmp_path,
    eval_strategy = "steps",
    **config,
):
    from datasets import Dataset

    import trl

    model, tok = _load_plain()
    _guard_finite_logits(model)
    ds = Dataset.from_list([{"prompt": "hi there"}] * 2)
    config = getattr(trl, f"{algo}Config")(
        output_dir = str(tmp_path / "ci_group_eval"),
        max_steps = 1,
        eval_steps = 1,
        max_completion_length = 8,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        eval_strategy = eval_strategy,
        **config,
    )
    return getattr(trl, f"{algo}Trainer")(
        model = model,
        processing_class = tok,
        reward_funcs = [lambda completions, **k: [float(len(c)) for c in completions]],
        args = config,
        train_dataset = ds,
        eval_dataset = ds,
    )


@pytest.mark.parametrize("algo", ["GRPO", "RLOO"])
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, 8),  # nothing set: 8 answers per prompt, and Unsloth's evaluation batch of 4
        ({"num_generations": 3, "per_device_train_batch_size": 3}, 6),
        ({"num_generations": 6, "per_device_eval_batch_size": 7}, 12),
        ({"num_generations": 2, "per_device_train_batch_size": 2}, 4),
    ],
    ids = ["defaults", "3", "6", "2"],
)
def test_group_trainers_evaluate_whole_groups(tmp_path, capsys, algo, config, expected):
    """TRL refuses an evaluation batch that cuts a group, and Unsloth's default of 4 did for its 8 answers."""
    if algo == "GRPO":
        _skip_if_unsloth_refuses_grpo()
    trainer = _group_trainer(algo, tmp_path, **config)
    assert trainer.args.per_device_eval_batch_size == expected
    assert ("Evaluation compares all" in capsys.readouterr().out) == (expected != 4)
    trainer.train()
    assert any("eval_loss" in log for log in trainer.state.log_history)


def test_evaluate_by_hand_gets_whole_groups_too(tmp_path):
    """Without eval_strategy nothing checks the batch: evaluate() failed on rewards.view(-1, num_generations)."""
    _skip_if_unsloth_refuses_grpo()
    trainer = _group_trainer("GRPO", tmp_path, eval_strategy = "no")
    assert "eval_loss" in trainer.evaluate()


def test_group_trainers_keep_an_evaluation_batch_for_one_answer(tmp_path):
    """num_generations_eval = 1 draws one answer per prompt: every batch size holds whole groups."""
    import inspect

    import trl

    _skip_if_unsloth_refuses_grpo()
    if "num_generations_eval" not in inspect.signature(trl.GRPOConfig.__init__).parameters:
        pytest.skip("this TRL has no num_generations_eval")
    trainer = _group_trainer("GRPO", tmp_path, num_generations_eval = 1)
    assert trainer.args.per_device_eval_batch_size == 4


def test_grpo_trains_on_cpu_through_the_patched_batch_sampler(tmp_path):
    _skip_if_unsloth_refuses_grpo()
    """The canary above proves the GRPO trainer runs. It does NOT prove Unsloth's own
    ``get_batch_samples`` runs, because ``_load_plain`` never goes through the loader that
    installs it, so ``Trainer.get_batch_samples`` stays stock transformers.

    That gap is not theoretical. unsloth-zoo#1217 rewrote a list-safe
    ``"labels" in batch_samples[0]`` into ``batch_samples[0].get("labels")``, and GRPO's
    collator is the identity, so every element of ``batch_samples`` is a list of dicts and
    every GRPO run died at step 0 with ``AttributeError: 'list' object has no attribute
    'get'``. It sat on main for a day, invisible to this file, and was found by accident.

    So install the patch the way a real run does, assert it took, and take real steps.
    """
    from datasets import Dataset
    from transformers import Trainer
    from trl import GRPOConfig, GRPOTrainer

    from unsloth.models._utils import patch_gradient_accumulation_fix

    # patch_gradient_accumulation_fix mutates Trainer, which test_trl_loss_normalization_contract.py
    # inspects in the same process; snapshot the whole class dict to restore it.
    trainer_attributes_before = dict(Trainer.__dict__)
    seen = {"calls": 0, "list_batches": 0}

    # The patch call is inside the try so a mid-patch raise cannot leave Trainer partially patched.
    try:
        patch_gradient_accumulation_fix(Trainer)
        assert Trainer.get_batch_samples.__name__ == "_unsloth_get_batch_samples", (
            "the batch sampler under test was never installed; this canary would pass "
            "against any zoo at all"
        )

        patched = Trainer.get_batch_samples

        def counting(self, epoch_iterator, num_batches, *args, **kwargs):
            seen["calls"] += 1
            result = patched(self, epoch_iterator, num_batches, *args, **kwargs)
            batch_samples = result[0] if isinstance(result, tuple) else result
            if batch_samples and isinstance(batch_samples[0], list):
                seen["list_batches"] += 1
            return result

        Trainer.get_batch_samples = counting

        model, tok = _load_plain()
        _guard_finite_logits(model)
        ds = Dataset.from_list([{"prompt": "hi there"}] * 4)
        cfg = GRPOConfig(
            output_dir = str(tmp_path / "ci_grpo_patched"),
            per_device_train_batch_size = 2,
            num_generations = 2,
            max_steps = 2,
            max_completion_length = 8,
            logging_steps = 1,
            report_to = "none",
            temperature = 1.0,
            beta = 0.0,
            save_strategy = "no",
            use_cpu = True,
            use_vllm = False,
            fp16 = False,
            bf16 = False,
            optim = "adamw_torch",
        )
        GRPOTrainer(
            model = model,
            processing_class = tok,
            reward_funcs = [lambda completions, **k: [float(len(c)) for c in completions]],
            args = cfg,
            train_dataset = ds,
        ).train()
    finally:
        for name in [n for n in Trainer.__dict__ if n not in trainer_attributes_before]:
            delattr(Trainer, name)
        for name, value in trainer_attributes_before.items():
            if Trainer.__dict__.get(name) is not value:
                setattr(Trainer, name, value)

    # `is`, not `==`: a wrapper that compares equal still counts as a leak.
    leaked = [n for n in Trainer.__dict__ if n not in trainer_attributes_before]
    not_restored = [
        n for n, v in trainer_attributes_before.items() if Trainer.__dict__.get(n) is not v
    ]
    assert not leaked and not not_restored, (
        "this canary left the Trainer class patched, so any later test in the same process "
        "that reads upstream's own methods is reading Unsloth's instead: "
        f"added {leaked}, not restored {not_restored}"
    )

    assert seen["calls"] > 0, "the patched batch sampler was never entered"
    # TRL's GRPO collator is the identity, so batches are lists of dicts.
    assert seen["list_batches"] > 0, (
        "no batch arrived as a list, so this canary is not exercising the GRPO collator "
        "shape and would not have caught unsloth-zoo#1217"
    )


def test_sft_applies_trl_router_aux_loss_coef(tmp_path):
    """The MoE forward must apply SFTConfig.router_aux_loss_coef, not the checkpoint value cached at init."""
    import inspect
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM

    if "router_aux_loss_coef" not in inspect.signature(SFTConfig).parameters:
        pytest.skip("SFTConfig has no router_aux_loss_coef before TRL 1.7")
    try:
        tok = AutoTokenizer.from_pretrained(_MODEL)
    except OSError as e:
        pytest.skip(f"could not fetch {_MODEL} (network/hub): {str(e)[:150]}")
    tok.pad_token = tok.pad_token or tok.eos_token
    config = MixtralConfig(
        vocab_size = len(tok),
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        router_aux_loss_coef = 0.02,
    )
    torch.manual_seed(0)
    model = MixtralForCausalLM(config)
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 8)
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft_moe"),
        per_device_train_batch_size = 2,
        max_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        fp16 = False,
        bf16 = False,
        router_aux_loss_coef = 0.05,
    )
    SFTTrainer(model = model, processing_class = tok, args = cfg, train_dataset = ds)
    ids = tok(["The quick brown fox jumps over the lazy dog."], return_tensors = "pt").input_ids
    model.train()
    with torch.no_grad():
        on = model(input_ids = ids, labels = ids, output_router_logits = True)
        off = model(input_ids = ids, labels = ids, output_router_logits = False)
    applied = (float(on.loss) - float(off.loss)) / float(on.aux_loss)
    assert (
        abs(applied - 0.05) < 1e-4
    ), f"applied aux coefficient {applied}, expected SFTConfig's 0.05"


@pytest.mark.parametrize(
    "repo",
    [
        "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
        "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    ],
)
def test_gkd_trains_text_only_with_a_multimodal_processor(tmp_path, repo):
    """Multimodal checkpoints (Qwen3.5 / 3.6, Gemma 3) load with a processor; GKD is text only and takes its tokenizer."""
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoProcessor

    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer
    assert GKDTrainer.__name__ == "UnslothGKDTrainer", "GKD patch did not apply"
    try:
        processor = AutoProcessor.from_pretrained(repo)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_pretrained(repo).to(torch.float32)
        teacher = AutoModelForCausalLM.from_pretrained(repo).to(torch.float32)
    except (OSError, ValueError, KeyError) as e:
        pytest.skip(f"{repo} not loadable here: {str(e)[:150]}")
    assert not hasattr(processor, "pad_token_id")
    model.for_training = lambda *a, **k: model.train()
    messages = [
        [
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello friend."},
        ],
        [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "It is 4."}],
    ]
    ds = Dataset.from_list([{"messages": m} for m in messages])
    cfg = GKDConfig(
        output_dir = str(tmp_path / "ci_gkd"),
        per_device_train_batch_size = 2,
        max_steps = 1,
        max_length = 64,
        lmbda = 0.0,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
    )
    trainer = GKDTrainer(
        model = model, teacher_model = teacher, args = cfg, train_dataset = ds, processing_class = processor
    )
    assert trainer.processing_class is processor.tokenizer
    assert trainer.generation_config.pad_token_id == processor.tokenizer.pad_token_id
    assert torch.isfinite(torch.tensor(trainer.train().training_loss))


def test_sft_eval_reaches_the_unsloth_prediction_step(tmp_path):
    """TRL >= 1.15 SFTTrainer.prediction_step skips super(), so eval bypassed Unsloth's prediction_step."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from unsloth.models._utils import EMPTY_LOGITS
    from unsloth.models.rl import _sft_prediction_step_skips_unsloth

    # Fails on the next TRL that shadows Trainer.prediction_step in a way the source edit misses.
    assert _sft_prediction_step_skips_unsloth(SFTTrainer) is None
    model, tok = _load_plain()

    # Unsloth's fused CE: labels without UNSLOTH_RETURN_LOGITS=1 give EMPTY_LOGITS. zoo's requires_grad_post_hook
    # also marks output.loss when it lands on the module that returns it (trl#8246).
    def fused_ce(module, args, kwargs, output):
        if kwargs.get("labels") is not None and os.environ.get("UNSLOTH_RETURN_LOGITS", "0") != "1":
            output.logits = EMPTY_LOGITS
        if getattr(output, "loss", None) is not None:
            output.loss.requires_grad_(True)
        return output

    model.register_forward_hook(fused_ce, with_kwargs = True)
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 4)
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft_eval"),
        per_device_eval_batch_size = 2,
        report_to = "none",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        fp16 = False,
        bf16 = False,
    )

    def make(compute_metrics = None):
        return SFTTrainer(
            model = model,
            processing_class = tok,
            args = cfg,
            train_dataset = ds,
            eval_dataset = ds,
            compute_metrics = compute_metrics,
        )

    metrics = make(lambda p: {"vocab": p.predictions.shape[-1]}).evaluate()
    assert metrics["eval_vocab"] == model.config.vocab_size
    trainer = make()
    assert trainer.predict(trainer.eval_dataset).predictions.shape[0] == 4
    assert "eval_loss" in make().evaluate()


def test_sft_predict_returns_only_the_logits_of_an_moe_output(tmp_path):
    """TRL >= 1.15 returned outputs.logits alone; Unsloth's step must not add aux_loss / router_logits."""
    import trl
    from datasets import Dataset
    from packaging.version import Version
    from transformers.modeling_outputs import MoeCausalLMOutputWithPast
    from trl import SFTConfig, SFTTrainer

    if Version(trl.__version__).release < (1, 15):
        pytest.skip(
            "before TRL 1.15 SFTTrainer used Trainer.prediction_step, which keeps every field"
        )
    model, tok = _load_plain()

    # An MoE-shaped output: loss, aux_loss, logits, router_logits, all non-ignored fields.
    def moe_output(module, args, kwargs, output):
        logits = output.logits
        return MoeCausalLMOutputWithPast(
            loss = output.loss,
            aux_loss = torch.tensor(0.5),
            logits = logits,
            router_logits = (torch.zeros(logits.shape[0] * logits.shape[1], 4),),
        )

    model.register_forward_hook(moe_output, with_kwargs = True)
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 4)
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft_moe_predict"),
        per_device_eval_batch_size = 2,
        report_to = "none",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        fp16 = False,
        bf16 = False,
    )
    trainer = SFTTrainer(
        model = model, processing_class = tok, args = cfg, train_dataset = ds, eval_dataset = ds
    )
    predictions = trainer.predict(trainer.eval_dataset).predictions
    assert not isinstance(predictions, tuple), [getattr(p, "shape", p) for p in predictions]
    assert predictions.shape[0] == 4 and predictions.shape[-1] == model.config.vocab_size


def test_sft_eval_with_empty_label_names(tmp_path):
    """TRL >= 1.15 evaluated a collated SFT batch whatever label_names said; label_names = [] must still work."""
    import trl
    from datasets import Dataset
    from packaging.version import Version
    from trl import SFTConfig, SFTTrainer

    if Version(trl.__version__).release < (1, 15):
        pytest.skip(
            "before TRL 1.15 SFTTrainer used Trainer.prediction_step, which needs label_names"
        )
    model, tok = _load_plain()
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 4)
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft_empty_label_names"),
        per_device_eval_batch_size = 2,
        report_to = "none",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        label_names = [],
        fp16 = False,
        bf16 = False,
    )
    trainer = SFTTrainer(
        model = model, processing_class = tok, args = cfg, train_dataset = ds, eval_dataset = ds
    )
    assert trainer.label_names == [] and not trainer.can_return_loss
    assert "eval_loss" in trainer.evaluate()
    out = trainer.predict(trainer.eval_dataset)
    assert out.predictions.shape[-1] == model.config.vocab_size
    assert out.label_ids is not None and out.label_ids.shape[0] == 4


def _clear_moe_backend_caches():
    # zoo caches its MoE backend per module, the unsloth_compiled_cache copy of moe_utils included.
    for module in list(sys.modules.values()):
        # Not getattr: where Triton is missing, its stand-in module has every name.
        clear = getattr(module, "__dict__", {}).get("_clear_selected_moe_backend")
        if callable(clear):
            clear()


def test_sft_router_aux_loss_keeps_its_gradient_under_gradient_checkpointing(tmp_path, monkeypatch):
    """Reentrant checkpointing records the router logits under no_grad, so the aux loss is logged but adds no
    gradient. Unsloth's config pins use_reentrant = True; with the aux loss on, a plain from_pretrained model
    must still get TRL's gradient. Oracle: the same step in float64 without checkpointing."""
    import copy
    import inspect
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM

    if "router_aux_loss_coef" not in inspect.signature(SFTConfig).parameters:
        pytest.skip("SFTConfig has no router_aux_loss_coef before TRL 1.7")
    try:
        tok = AutoTokenizer.from_pretrained(_MODEL)
    except OSError as e:
        pytest.skip(f"could not fetch {_MODEL} (network/hub): {str(e)[:150]}")
    tok.pad_token = tok.pad_token or tok.eos_token
    config = MixtralConfig(
        vocab_size = len(tok),
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        output_router_logits = True,
    )
    torch.manual_seed(0)
    model = MixtralForCausalLM(config)
    # Train in float32: the oracle is float64, and bf16 autocast would hide the aux gradient in its noise.
    model._unsloth_forced_float32 = True
    oracle = copy.deepcopy(model).to(torch.float64)
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 8)
    coef = 0.5
    cfg = SFTConfig(
        output_dir = str(tmp_path / "ci_sft_moe_gc"),
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        max_steps = 1,
        learning_rate = 0.0,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        max_length = None,
        padding_free = False,
        dataset_text_field = "text",
        fp16 = False,
        bf16 = False,
        gradient_checkpointing = True,
        router_aux_loss_coef = coef,
    )
    trainer = SFTTrainer(model = model, processing_class = tok, args = cfg, train_dataset = ds)
    # transformers 4: block_sparse_moe.gate; 5: mlp.gate.
    gates = {
        n: p
        for n, p in model.named_parameters()
        if n.endswith((".block_sparse_moe.gate.weight", ".mlp.gate.weight"))
    }
    assert gates, "no router weights found"
    grads, batch = {}, {}

    def _keep_grad(name):
        def hook(g):
            grads.setdefault(name, g.detach().double().clone())

        return hook

    for n, p in gates.items():
        p.register_hook(_keep_grad(n))

    def _keep_batch(_module, _args, kwargs):
        batch.setdefault("kwargs", {k: v for k, v in kwargs.items() if torch.is_tensor(v)})

    model.register_forward_pre_hook(_keep_batch, with_kwargs = True)
    trainer.train()
    assert set(grads) == set(gates), "the train step left a router weight without a gradient"

    kwargs = batch["kwargs"]
    oracle.train()
    oracle.router_aux_loss_coef = coef
    # torch._grouped_mm has no float64 kernel: where it exists (a GPU host, recent CPU torch) the float64
    # oracle runs the per-expert loop instead.
    with monkeypatch.context() as mp:
        mp.setenv("UNSLOTH_MOE_BACKEND", "native_torch")
        _clear_moe_backend_caches()
        out = oracle(
            input_ids = kwargs["input_ids"],
            attention_mask = kwargs.get("attention_mask"),
            labels = kwargs["labels"],
            num_items_in_batch = kwargs.get("num_items_in_batch"),
            output_router_logits = True,
            use_cache = False,
        )
        out.loss.backward()
    _clear_moe_backend_caches()
    oracle_gates = dict(oracle.named_parameters())
    for n in gates:
        want = oracle_gates[n].grad
        rel = float((grads[n] - want).norm() / want.norm())
        assert rel < 1e-4, (
            f"{n}: router gradient off by {rel:.2e} relative to the float64 oracle "
            f"(train {float(grads[n].norm()):.6e}, oracle {float(want.norm()):.6e}); "
            f"use_reentrant = {trainer.args.gradient_checkpointing_kwargs.get('use_reentrant')}"
        )
