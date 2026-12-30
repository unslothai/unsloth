# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exports a text classifier in 8 bits and reads its scores with plain Transformers."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as _harness  # noqa: E402
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()
# FastLanguageModel builds its rotary tables on the current device, given as a number.
_is_cuda_device = _harness._is_cuda_dev
_harness._is_cuda_dev = lambda device: type(device) is int or _is_cuda_device(device)

LABELS = {0: "low", 1: "high", 2: "none"}
KINDS = {
    "classifier": ("SequenceClassification", LABELS, "single_label_classification"),
    "reward": ("SequenceClassification", {0: "LABEL_0"}, "regression"),
    # Its head has a bias.
    "token": ("TokenClassification", LABELS, "single_label_classification"),
}


@pytest.fixture
def load(_cpu_only_torch, _require_stack, monkeypatch):  # noqa: F811
    import accelerate.utils.modeling
    import transformers
    from unsloth import FastLanguageModel, FastModel

    # The spoofed card is no device to a CPU build of torch.
    monkeypatch.setattr(accelerate.utils.modeling, "get_max_memory", lambda *_, **__: {"cpu": 1e12})

    def build(kind):
        _, labels, problem = KINDS[kind]
        fast, extra = FastLanguageModel, {}
        if kind == "token":
            fast, extra = FastModel, {"auto_model": transformers.AutoModelForTokenClassification}
        model, tokenizer = fast.from_pretrained(
            "trl-internal-testing/tiny-Qwen3ForCausalLM",
            load_in_4bit = False,
            dtype = torch.bfloat16,
            max_seq_length = 128,
            device_map = {"": "cpu"},
            num_labels = len(labels),
            id2label = labels,
            label2id = {v: k for k, v in labels.items()},
            **extra,
        )
        extra = {"task_type": "TOKEN_CLS"} if kind == "token" else {}
        model = fast.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"], **extra)
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.problem_type = problem
        # As after training: the head and the LoRA have values of their own.
        torch.manual_seed(0)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if ".score." in name or "lora_B" in name:
                    p.copy_(torch.randn(p.shape) * 0.3)
        return model, tokenizer

    return build


@pytest.mark.parametrize(
    "kind, method",
    [
        ("classifier", "torchao_int8"),
        ("classifier", "torchao_fp8"),
        ("classifier", "config"),
        ("classifier", "fp8"),
        ("reward", "torchao_int8"),
        ("token", "torchao_int8"),
        ("token", "fp8"),
    ],
)
def test_an_exported_classifier_keeps_its_head(load, tmp_path, kind, method):
    import transformers
    from transformers import AutoConfig

    needs = "llmcompressor" if method == "fp8" else "torchao"
    if importlib.util.find_spec(needs) is None:
        pytest.skip(reason = f"needs {needs}")
    model, tokenizer = load(kind)
    task, labels, problem = KINDS[kind]
    head = {
        name.rpartition(".")[2]: p.detach().float()
        for name, p in model.named_parameters()
        if ".score." in name and ".original_module." not in name
    }
    assert set(head) == ({"weight", "bias"} if kind == "token" else {"weight"})
    out = str(tmp_path / "out")
    if method == "config":
        from torchao.quantization import Int8WeightOnlyConfig
        version = {"version": 2} if "version" in Int8WeightOnlyConfig.__dataclass_fields__ else {}
        model.save_pretrained_torchao(
            out, tokenizer, torchao_config = Int8WeightOnlyConfig(**version)
        )
    else:
        model.save_pretrained_merged(out, tokenizer, save_method = method)
    (folder,) = [
        p.parent for p in tmp_path.glob("*/config.json") if "quantization_config" in p.read_text()
    ]
    config = AutoConfig.from_pretrained(folder)
    assert config.architectures == [f"Qwen3For{task}"]
    assert config.id2label == labels and config.label2id == {v: k for k, v in labels.items()}
    assert (config.pad_token_id, config.problem_type) == (tokenizer.pad_token_id, problem)
    if method == "torchao_fp8" and transformers.__version__.startswith("4."):
        return  # cannot read FP8 of TorchAO from safetensors
    got = getattr(transformers, f"AutoModelFor{task}").from_pretrained(
        str(folder), device_map = "cpu"
    )
    assert type(got).__name__ == f"Qwen3For{task}"
    for name, want in head.items():
        saved = getattr(got.score, name)
        assert type(saved) is torch.nn.Parameter, "the head was quantized"
        # Two steps of BF16.
        torch.testing.assert_close(saved.float(), want, rtol = 2**-7, atol = 0)
