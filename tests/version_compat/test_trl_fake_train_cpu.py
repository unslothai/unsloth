# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

from __future__ import annotations

import os

# Must be set before the torch and unsloth imports.
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "no")

import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest


# daily-fresh-fetch installs only pytest here.
if importlib.util.find_spec("torch") is None:
    pytest.skip(
        "torch not installed; fake CPU train needs the real runtime", allow_module_level = True
    )

_SPOOF_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SPOOF_DIR))
sys.path.insert(0, str(_SPOOF_DIR / "_shared"))
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402
from hub_once import from_hub  # noqa: E402

_spoof.apply()

import torch  # noqa: E402


# The generated GRPO trainer's @torch.compile would reach real CUDA.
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
    """Import-time patches would leak, so use MonkeyPatch."""
    mp.setattr(torch, "compile", _eager_compile)

    try:
        # A bare `import torch._dynamo` would make `torch` a local.
        import torch._dynamo as _dynamo
        mp.setattr(_dynamo.config, "suppress_errors", True)
    except Exception:
        pass
    if hasattr(torch, "accelerator"):
        mp.setattr(torch.accelerator, "is_available", lambda *a, **k: False)

    # Cache real factories before wrapping, or transformers 5 leaves RoPE inv_freq uninitialised.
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

    mp.setattr(torch.cuda, "is_current_stream_capturing", lambda *a, **k: False, raising = False)
    try:
        import torch.cuda.graphs as _cg
        mp.setattr(_cg, "_cuda_isCurrentStreamCapturing", lambda *a, **k: False, raising = False)
    except Exception:
        pass

    # A broken libmlx.so can crash transformers' MLX probe.
    try:
        import transformers.utils.generic as _g
        mp.setattr(_g, "_is_mlx_available", False, raising = False)
    except Exception:
        pass


@pytest.fixture(scope = "module", autouse = True)
def _cpu_only_torch():
    with pytest.MonkeyPatch.context() as mp:
        _fake_cpu_gpu(mp)
        yield mp


# MoE routes through a CUDA-only Triton kernel, so use a dense model.
_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _guard_finite_logits(model):
    def _finite_logits_hook(_module, _inputs, output):
        logits = getattr(output, "logits", None)
        if logits is None:
            return output
        output.logits = torch.nan_to_num(logits).clamp(-30.0, 30.0)
        return output

    model.register_forward_hook(_finite_logits_hook)
    return model


def _load_plain():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        # `dtype=` fails on transformers 4.52.4, and `torch_dtype=` is deprecated from 4.57.6.
        tok = from_hub(AutoTokenizer, _MODEL)
        model = from_hub(AutoModelForCausalLM, _MODEL).to(torch.float32)
    except OSError as e:
        pytest.skip(f"could not fetch {_MODEL} (network/hub): {str(e)[:150]}")
    got = next(model.parameters()).dtype
    assert got == torch.float32, (
        f"the cast after load left the model in {got}, not float32. These tests compare "
        f"losses, so a silent dtype change is a silent change of what they measure."
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not hasattr(model, "for_training"):
        model.for_training = lambda *a, **k: model.train()
    if not hasattr(model, "for_inference"):
        model.for_inference = lambda *a, **k: model.eval()
    return model.to("cpu"), tok


@pytest.fixture(autouse = True)
def _require_stack(_cpu_only_torch):
    global torch
    if importlib.util.find_spec("unsloth") is None or importlib.util.find_spec("trl") is None:
        pytest.skip("unsloth or trl not installed")
    import unsloth  # noqa: F401  -- patches TRL trainers to the Unsloth variants

    # `import unsloth` reinstalls the real torch.compile, so patch it again.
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
    import trl
    from packaging.version import Version
    if Version(trl.__version__) < Version("0.20.0"):
        pytest.skip(f"unsloth refuses GRPO on trl {trl.__version__} (< 0.20.0)")


def _skip_if_rloo_takes_policies():
    import trl
    if "num_generations" not in trl.RLOOConfig.__dataclass_fields__:
        pytest.skip("the RLOOTrainer of this TRL takes policies: no answer groups, no peft_config")


def test_grpo_trains_on_cpu(tmp_path):
    _skip_if_unsloth_refuses_grpo()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    assert GRPOTrainer.__name__ == "UnslothGRPOTrainer", "GRPO patch did not apply"
    model, tok = _load_plain()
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


def test_fastmodel_reload_keeps_grpo_lora_methods(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Trainer
    from unsloth import FastModel

    # FastModel replaces this for the whole process: put it back for the tests that read the original.
    monkeypatch.setattr(Trainer, "get_batch_samples", Trainer.get_batch_samples)
    base = str(tmp_path / "base")
    adapter = str(tmp_path / "adapter")
    config = Qwen2Config(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 0,
    )
    Qwen2ForCausalLM(config).save_pretrained(base)
    vocab = {f"t{i}": i for i in range(config.vocab_size)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "t3")),
        pad_token = "t0",
        bos_token = "t1",
        eos_token = "t2",
        unk_token = "t3",
    )
    tokenizer.save_pretrained(base)
    options = dict(
        load_in_4bit = False,
        max_seq_length = 512,
        device_map = {"": "cpu"},
        dtype = torch.bfloat16,
        local_files_only = True,
        use_gradient_checkpointing = False,
        attn_implementation = "eager",
    )
    model, tokenizer = FastModel.from_pretrained(model_name = base, **options)
    model = FastModel.get_peft_model(
        model,
        r = 8,
        target_modules = ["q_proj", "v_proj"],
        finetune_vision_layers = False,
        use_gradient_checkpointing = False,
    )
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)

    reloaded, _ = FastModel.from_pretrained(model_name = adapter, **options)
    reloaded.save_lora(str(tmp_path / "export"))
    assert (tmp_path / "export" / "adapter_model.safetensors").is_file()
    assert not hasattr(reloaded, "load_lora")


def test_dpo_trains_on_cpu(tmp_path):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    assert DPOTrainer.__name__ == "UnslothDPOTrainer", "DPO patch did not apply"
    import inspect

    from trl.trainer import dpo_trainer

    # TRL's fused LM head for DPO has no CPU path.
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


@pytest.mark.parametrize("num_generations", [2, 4])
def test_grpo_evaluates_with_an_explicit_eval_batch_size(tmp_path, num_generations):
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
        num_generations = num_generations,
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


_EVAL_OF_8 = dict(
    per_device_train_batch_size = 2,
    eval_strategy = "steps",
    report_to = "none",
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    optim = "adamw_torch",
)


def _preference_trainer(algo, args):
    import trl
    from datasets import Dataset

    model, tok = _load_plain()
    if algo in ("GRPO", "RLOO"):
        rows = [{"prompt": "hi there"}] * 8
        extra = dict(reward_funcs = [lambda completions, **k: [0.0 for _ in completions]])
    elif algo == "DPO":
        rows, extra = [{"prompt": "Hi", "chosen": " hello friend", "rejected": " go away"}] * 8, {}
    else:
        rows = [{"prompt": "Hi", "completion": " hello", "label": bool(i % 2)} for i in range(8)]
        extra = {}
    ds = Dataset.from_list(rows)
    return getattr(trl, f"{algo}Trainer")(
        model = model,
        processing_class = tok,
        args = args,
        train_dataset = ds,
        eval_dataset = ds,
        **extra,
    )


def _eval_config(algo, tmp_path, source):
    """A config whose evaluation batch is 8, from `source`. Only a hand-written Unsloth config made it a choice."""
    import dataclasses
    import warnings

    import trl
    from transformers import HfArgumentParser, TrainingArguments

    cls = getattr(trl, f"{algo}Config")
    options = dict(_EVAL_OF_8, output_dir = str(tmp_path / "eval_of_8"))
    if algo in ("GRPO", "RLOO"):
        options["num_generations"] = 2
    if source.startswith("chosen"):
        options["per_device_eval_batch_size"] = 8
        if source == "chosen_set_later":
            config = cls(**{**options, "per_device_eval_batch_size": 4})
            config.per_device_eval_batch_size = 8
            return config
        if source == "chosen_auto_find":
            config = cls(**options)
            config.auto_find_batch_size = True
            return config
        return cls(**options)
    if source == "plain":
        return cls.__mro__[1](**options)
    if source == "parser":
        names = {field.name for field in dataclasses.fields(cls)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flags = [x for k, v in options.items() if k in names for x in (f"--{k}", str(v))]
            return HfArgumentParser(cls).parse_args_into_dataclasses(flags)[0]
    if source == "subclass":
        child = dataclasses.make_dataclass("Child", [("note", str, "")], bases = (cls,))
        return child(**options)
    assert source == "training_arguments"
    options.pop("num_generations", None)
    if "train_sampling_strategy" in TrainingArguments.__dataclass_fields__:
        options["train_sampling_strategy"] = "sequential"  # KTO refuses the random default
    return TrainingArguments(**options)


def _reloaded(config, tmp_path):
    torch.save(config, tmp_path / "training_args.bin")
    return torch.load(tmp_path / "training_args.bin", weights_only = False)


@pytest.mark.parametrize("algo", ["GRPO", "RLOO", "DPO", "KTO"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("chosen", 8),
        ("chosen_set_later", 8),
        ("chosen_auto_find", 2),
        ("plain", 2),
        ("parser", 2),
        ("subclass", 2),
        ("training_arguments", 2),
    ],
)
def test_only_a_chosen_eval_batch_of_8_is_kept(tmp_path, algo, source, expected):
    """TRL's own default is 8 too: nobody chose that one, and it can run out of memory."""
    if algo == "GRPO":
        _skip_if_unsloth_refuses_grpo()
    if algo == "RLOO":
        _skip_if_rloo_takes_policies()
    if source == "training_arguments" and algo in ("GRPO", "RLOO"):
        pytest.skip("8 answers per prompt do not fit the training batch of 2")
    config = _eval_config(algo, tmp_path, source)
    assert config.per_device_eval_batch_size == 8
    reloaded = None if source == "subclass" else _reloaded(config, tmp_path)
    trainer = _preference_trainer(algo, config)
    assert trainer.args.per_device_eval_batch_size == expected
    assert _preference_trainer(algo, config).args.per_device_eval_batch_size == expected
    if reloaded is not None:
        assert _preference_trainer(algo, reloaded).args.per_device_eval_batch_size == expected


def test_tensor_parallel_and_split_groups_do_not_keep_the_eval_batch(tmp_path, monkeypatch):
    from unsloth.models.rl_config_compat import keeps_chosen_eval_batch

    _skip_if_unsloth_refuses_grpo()
    config = _eval_config("GRPO", tmp_path, "chosen")
    model = torch.nn.Linear(1, 1)
    assert keeps_chosen_eval_batch(config, model, 2)
    assert not keeps_chosen_eval_batch(config, model, 3)
    monkeypatch.setenv("UNSLOTH_TP_SIZE", "2")
    assert not keeps_chosen_eval_batch(config, model, 2)
    monkeypatch.delenv("UNSLOTH_TP_SIZE")
    model._unsloth_tp = True
    assert not keeps_chosen_eval_batch(config, model, 2)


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
        ({}, 8),  # defaults: 8 answers per prompt, eval batch 4
        ({"num_generations": 3, "per_device_train_batch_size": 3}, 6),
        ({"num_generations": 6, "per_device_eval_batch_size": 7}, 12),
        ({"num_generations": 2, "per_device_train_batch_size": 2}, 4),
    ],
    ids = ["defaults", "3", "6", "2"],
)
def test_group_trainers_evaluate_whole_groups(tmp_path, capsys, algo, config, expected):
    """Unsloth's default eval batch of 4 cut groups of 8, which TRL refuses."""
    if algo == "GRPO":
        _skip_if_unsloth_refuses_grpo()
    else:
        _skip_if_rloo_takes_policies()
    trainer = _group_trainer(algo, tmp_path, **config)
    assert trainer.args.per_device_eval_batch_size == expected
    assert ("Evaluation compares all" in capsys.readouterr().out) == (expected != 4)
    trainer.train()
    assert any("eval_loss" in log for log in trainer.state.log_history)


def test_evaluate_by_hand_gets_whole_groups_too(tmp_path):
    """Without eval_strategy nothing checks the batch size."""
    _skip_if_unsloth_refuses_grpo()
    trainer = _group_trainer("GRPO", tmp_path, eval_strategy = "no")
    assert "eval_loss" in trainer.evaluate()


def test_group_trainers_keep_an_evaluation_batch_for_one_answer(tmp_path):
    """One answer per prompt: any batch size holds whole groups."""
    import inspect

    import trl

    _skip_if_unsloth_refuses_grpo()
    if "num_generations_eval" not in inspect.signature(trl.GRPOConfig.__init__).parameters:
        pytest.skip("this TRL has no num_generations_eval")
    trainer = _group_trainer("GRPO", tmp_path, num_generations_eval = 1)
    assert trainer.args.per_device_eval_batch_size == 4


@pytest.mark.parametrize(
    ("config", "expected"),
    [({}, 8), ({"num_generations": 3}, 9), ({"num_generations": 6, "num_generations_eval": 2}, 8)],
    ids = ["defaults", "3", "eval_2"],
)
def test_sdft_evaluation_batch_holds_whole_groups(tmp_path, config, expected):
    """TRL's SDFT eval batch of 8 is not divisible by 3 answers."""
    sdft = pytest.importorskip("trl.experimental.sdft", reason = "this TRL has no SDFT")
    args = sdft.SDFTConfig(
        output_dir = str(tmp_path / "ci_sdft_eval"),
        eval_strategy = "steps",
        report_to = "none",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        **config,
    )
    assert args.per_device_eval_batch_size == expected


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

    # This mutates Trainer, which another test file inspects in the same process, so restore it.
    trainer_attributes_before = dict(Trainer.__dict__)
    seen = {"calls": 0, "list_batches": 0}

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
    assert seen["list_batches"] > 0, (
        "no batch arrived as a list, so this canary is not exercising the GRPO collator "
        "shape and would not have caught unsloth-zoo#1217"
    )


def test_sft_applies_trl_router_aux_loss_coef(tmp_path):
    import inspect
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM

    if "router_aux_loss_coef" not in inspect.signature(SFTConfig).parameters:
        pytest.skip("SFTConfig has no router_aux_loss_coef before TRL 1.7")
    try:
        tok = from_hub(AutoTokenizer, _MODEL)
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
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoProcessor

    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer
    assert GKDTrainer.__name__ == "UnslothGKDTrainer", "GKD patch did not apply"
    modeling = None
    if "Qwen3_5" in repo:
        modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    if getattr(modeling, "chunk_gated_delta_rule", None) is not None:
        pytest.skip("this transformers calls fla's kernels itself, and the card here is a fake one")
    try:
        processor = from_hub(AutoProcessor, repo)
        torch.manual_seed(0)
        model = from_hub(AutoModelForCausalLM, repo).to(torch.float32)
        teacher = from_hub(AutoModelForCausalLM, repo).to(torch.float32)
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
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from unsloth.models._utils import EMPTY_LOGITS
    from unsloth.models.rl import _sft_prediction_step_skips_unsloth

    assert _sft_prediction_step_skips_unsloth(SFTTrainer) is None
    model, tok = _load_plain()

    # Mimics Unsloth's fused CE and zoo's requires_grad_post_hook (trl#8246).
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
    for module in list(sys.modules.values()):
        # Not getattr: where Triton is missing, its stand-in module has every name.
        clear = getattr(module, "__dict__", {}).get("_clear_selected_moe_backend")
        if callable(clear):
            clear()


def test_sft_router_aux_loss_keeps_its_gradient_under_gradient_checkpointing(tmp_path, monkeypatch):
    """Reentrant checkpointing drops the MoE aux loss gradient."""
    import copy
    import inspect
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM

    if "router_aux_loss_coef" not in inspect.signature(SFTConfig).parameters:
        pytest.skip("SFTConfig has no router_aux_loss_coef before TRL 1.7")
    try:
        tok = from_hub(AutoTokenizer, _MODEL)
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
    # bf16 autocast noise would hide the aux gradient from the float64 oracle.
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
    # torch._grouped_mm has no float64 kernel.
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


def _trainer_classes(algo):
    import trl

    where = (
        trl
        if hasattr(trl, f"{algo}Trainer")
        else pytest.importorskip(f"trl.experimental.{algo.lower()}", exc_type = ImportError)
    )
    trainer = getattr(where, f"{algo}Trainer")
    if not trainer.__name__.startswith("Unsloth"):
        pytest.skip(f"Unsloth leaves {algo}Trainer of this TRL as it is")
    return getattr(where, f"{algo}Config"), trainer


def _trainer_with_peft_config(
    tmp_path,
    algo,
    prepare = lambda model: model,
    peft_config = None,
    by_position = False,
):
    import copy

    from datasets import Dataset
    from peft import LoraConfig

    if algo == "GRPO":
        _skip_if_unsloth_refuses_grpo()
    elif algo == "RLOO":
        _skip_if_rloo_takes_policies()
    Config, Trainer = _trainer_classes(algo)
    model, tokenizer = _load_plain()
    turns = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "yes"}]
    row = dict(
        prompt = "hello",
        chosen = " yes",
        rejected = " no",
        completion = " yes",
        label = True,
        text = "hello there, this is a row",
        messages = turns,
    )
    columns = dict(
        SFT = ["text"],
        KTO = ["prompt", "completion", "label"],
        BCO = ["prompt", "completion", "label"],
        GRPO = ["prompt"],
        RLOO = ["prompt"],
        GKD = ["messages"],
    ).get(algo, ["prompt", "chosen", "rejected"])
    extra = {}
    if algo in ("GRPO", "RLOO"):
        extra["reward_funcs"] = lambda completions, **k: [0.0] * len(completions)
    if algo == "GKD":
        extra["teacher_model"] = copy.deepcopy(model)
        tokenizer.chat_template = (
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        )
    if peft_config is None:
        peft_config = LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    given = dict(
        model = prepare(model),
        args = Config(
            output_dir = str(tmp_path),
            report_to = "none",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            max_steps = 1,
            save_strategy = "no",
            per_device_train_batch_size = 2,
            gradient_checkpointing = False,
        ),
        processing_class = tokenizer,
        train_dataset = Dataset.from_list([{k: row[k] for k in columns}] * 8),
        peft_config = peft_config,
        **extra,
    )
    if not by_position:
        return Trainer(**given)
    import inspect

    # The order of TRL's own trainer, up to peft_config.
    order = list(inspect.signature(Trainer.__mro__[1].__init__).parameters.items())[1:]
    names = [name for name, _ in order]
    values = [given.pop(name, order[k][1].default) for k, name in enumerate(names)]
    return Trainer(*values[: names.index("peft_config") + 1])


def _assert_trains_only_a_lora(trainer):
    trained = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
    assert trained and all("lora_" in n for n in trained), trained


_REFUSED = r"get_peft_model\(model, r = 4, .*target_modules = \['q_proj'\]"


@pytest.mark.parametrize("algo", ["SFT", "KTO", "ORPO", "GRPO", "RLOO", "Reward"])
def test_a_peft_config_without_a_lora_is_refused(tmp_path, algo):
    with pytest.raises(ValueError, match = _REFUSED):
        _trainer_with_peft_config(tmp_path, algo)


def test_dpo_builds_the_lora_or_refuses_the_peft_config(tmp_path):
    try:
        trainer = _trainer_with_peft_config(tmp_path, "DPO")
    except ValueError as error:
        assert re.search(_REFUSED, str(error)), error
    else:
        _assert_trains_only_a_lora(trainer)  # e.g. TRL 0.24


def test_gkd_still_builds_the_lora_from_a_peft_config(tmp_path):
    _assert_trains_only_a_lora(_trainer_with_peft_config(tmp_path, "GKD"))


@pytest.mark.parametrize("algo", ["SFT", "Reward"])
def test_a_peft_config_given_by_position_is_seen(tmp_path, algo):
    with pytest.raises(ValueError, match = _REFUSED):
        _trainer_with_peft_config(tmp_path, algo, by_position = True)


@pytest.mark.parametrize("algo", ["KTO", "ORPO", "CPO", "BCO"])
def test_a_peft_config_does_not_merge_the_lora_away(tmp_path, algo):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    try:
        trainer = _trainer_with_peft_config(tmp_path, algo, lambda m: get_peft_model(m, config))
    except ValueError as error:
        if "You passed a `PeftModel`" not in str(error):
            raise
        pytest.skip("this TRL itself refuses a PeftModel together with a peft_config")
    _assert_trains_only_a_lora(trainer)


@pytest.mark.parametrize("kind", ["prompt tuning", "LoHa"])
def test_a_config_other_than_a_lora_is_sent_to_pefts_get_peft_model(tmp_path, kind):
    from peft import LoHaConfig, PromptTuningConfig
    if kind == "LoHa":
        config = LoHaConfig(r = 4, target_modules = ["q_proj"])
    else:
        config = PromptTuningConfig(task_type = "CAUSAL_LM", num_virtual_tokens = 2)
    with pytest.raises(ValueError, match = r"peft\.get_peft_model\(model, peft_config\)"):
        _trainer_with_peft_config(tmp_path, "SFT", peft_config = config)


@pytest.mark.parametrize("where", ["model", "submodule"])
def test_a_model_with_a_lora_still_takes_a_peft_config(tmp_path, where):
    from peft import LoraConfig, get_peft_model

    def prepare(model):
        if where == "model":
            config = LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
            return get_peft_model(model, config)
        model.requires_grad_(False)
        model.model = get_peft_model(model.model, LoraConfig(r = 4, target_modules = ["q_proj"]))
        return model

    try:
        trainer = _trainer_with_peft_config(tmp_path, "SFT", prepare)
    except ValueError as error:
        if "You passed a `PeftModel`" not in str(error):
            raise
        pytest.skip("this TRL itself refuses a PeftModel together with a peft_config")
    trainer.train()
    _assert_trains_only_a_lora(trainer)
