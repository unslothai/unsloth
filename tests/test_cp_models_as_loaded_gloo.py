# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism on models as Unsloth's graphics card loader gives them: patched and compiled,
which the CPU loader and a model made from its config are not."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
if sys.platform == "win32" or not torch.distributed.is_available():
    pytest.skip("needs torch.distributed and gloo", allow_module_level = True)

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS))

from tests import pp_gloo_train as shared  # noqa: E402

PICTURES = ("gemma3", "gemma4", "qwen3_vl", "qwen3_5")  # their processors need torchvision

LOADER = os.path.join(TESTS, "_gpu_loader_on_cpu.py")

CHECK = r"""
import json, sys
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastModel, context_parallel as cp
from unsloth.models._utils import _head_forward, _loss_head
from unsloth.parallel_capabilities import check_layout
from unsloth.parallel_env import ParallelLayout
for family, path in json.loads(sys.argv[1]).items():
    for load in range(2):  # every load patches again
        model, _ = FastModel.from_pretrained(path, load_in_4bit = False, max_seq_length = 64, dtype = torch.float32)
        attention = cp._attention_modules(model)[0]
        layout = ParallelLayout(1, 1, 2, False, cp = 2, cp_backend = "ulysses")
        try:
            check_layout(layout, model = model, cells = False)
            cp._check_cp_model(model, 2, "ulysses")
            answer = "accepted" if attention.config._attn_implementation in ("sdpa", "eager") else "flex"
            answer = cp._shifted_targets_fault(_head_forward(_loss_head(model))) or answer
        except Exception as error:
            answer = f"{type(error).__name__}: {error}"
        print("RESULT", json.dumps([family, load, type(attention).__module__, answer]), flush = True)
"""


def _gpt_oss(path):
    from transformers import GptOssConfig, GptOssForCausalLM

    shared.checkpoint("llama", path)  # its tokenizer
    config = GptOssConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
        layer_types = ["sliding_attention", "full_attention"],
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
    )
    os.unlink(os.path.join(path, "model.safetensors"))
    GptOssForCausalLM(config).save_pretrained(path)


@pytest.mark.parametrize("float32", ["0", "1"])
def test_every_replaced_attention_is_accepted_after_the_loader(tmp_path, float32):
    paths = {}
    families = ["gemma3_text", "gemma3", "gemma2", "gpt_oss", "qwen3", "qwen3_vl", "llama"]
    if int(transformers.__version__.split(".")[0]) >= 5:
        families.append("qwen3_moe")  # refused with transformers 4, which has one module per expert
    if importlib.util.find_spec("torchvision") is None:
        families = [family for family in families if family not in PICTURES]
    for family in families:
        paths[family] = str(tmp_path / family)
        _gpt_oss(paths[family]) if family == "gpt_oss" else shared.checkpoint(family, paths[family])
    script = tmp_path / "check.py"
    script.write_text(CHECK, encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_FORCE_FLOAT32 = float32,
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
        PYTHONPATH = os.pathsep.join([shared.REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
    )
    run = subprocess.run(
        [sys.executable, LOADER, str(script), json.dumps(paths)],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    rows = [json.loads(x[7:]) for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert len(rows) == 2 * len(paths), run.stdout[-2000:] + run.stderr[-5000:]
    assert any(module.startswith("unsloth_compiled_module_") for _, _, module, _ in rows)
    assert not [row for row in rows if row[3] != "accepted"]


def _start(script, args, env, folder, log):
    with open(log, "w") as out:
        return subprocess.Popen(
            [sys.executable, LOADER, script, *args],
            env = env,
            cwd = folder,
            stdout = out,
            stderr = subprocess.STDOUT,
        )


@pytest.mark.parametrize(
    "family, packing",
    [
        ("gemma3_text", False),
        ("gemma3_text", True),
        ("gemma3", False),
        ("gemma4", False),
        ("gemma4", True),
        ("gpt_oss", False),
        ("qwen3_vl", False),
        ("qwen3_5", False),
    ],
)
def test_a_loaded_model_trains_as_one_process(tmp_path, family, packing):
    if family in PICTURES:
        pytest.importorskip("torchvision")
        pytest.importorskip(f"transformers.models.{family}")  # gemma4 and qwen3_5: Transformers 5
    path = str(tmp_path / "model")
    _gpt_oss(path) if family == "gpt_oss" else shared.checkpoint(family, path)
    more = dict(
        trainer = "sft",
        start = _start,
        args = dict(
            {"packing": True, "max_length": 32} if packing else {},
            router_aux_loss_coef = 0.0,  # context parallelism asks for that on a mixture of experts
        ),
    )
    # The loader takes flex attention here, which has no backward on a CPU; the two ranks leave it by themselves.
    plain = {"attn_implementation": "eager" if family == "gpt_oss" else "sdpa"}
    [one] = shared.train(str(tmp_path), "one", path, load = plain, **more)
    two = shared.train(str(tmp_path), "two", path, "cp=2", 2, load = {"device_map": "cpu"}, **more)
    print(
        "LOSSES", one["loss"], [rank["loss"] for rank in two], [rank["exchanges"] for rank in two]
    )
    for rank in two:
        assert rank["exchanges"] > 0
        assert rank["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        for step, want in one["grads"].items():
            shared.close(rank["grads"][step], want, 1e-3, f"gradients of step {step}")


OWN_LOSS = """
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import CausalLMOutputWithPast

def _run(self, input_ids, attention_mask, position_ids):
    hidden = self.model(input_ids = input_ids, attention_mask = attention_mask, position_ids = position_ids)[0]
    return self.lm_head(hidden).float()

def cut(self, input_ids = None, attention_mask = None, position_ids = None, labels = None, **kwargs):
    logits = _run(self, input_ids, attention_mask, position_ids)
    loss = CrossEntropyLoss(reduction = "sum")(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    return CausalLMOutputWithPast(loss = loss / kwargs["num_items_in_batch"], logits = logits)

def mean(self, input_ids = None, attention_mask = None, position_ids = None, labels = None, **kwargs):
    logits = _run(self, input_ids, attention_mask, position_ids)
    loss = CrossEntropyLoss()(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    return CausalLMOutputWithPast(loss = loss, logits = logits)

def shifted_mean(self, input_ids = None, attention_mask = None, position_ids = None, labels = None, shift_labels = None, **kwargs):
    logits = _run(self, input_ids, attention_mask, position_ids)
    loss = CrossEntropyLoss()(logits.flatten(0, 1), shift_labels.flatten())
    return CausalLMOutputWithPast(loss = loss, logits = logits)
"""


def _takes_shifted(
    self,
    logits,
    labels = None,
    shift_labels = None,
):
    return torch.nn.functional.cross_entropy(
        logits, labels if shift_labels is None else shift_labels
    )


def _takes_shifted_and_count(
    self,
    logits,
    labels = None,
    shift_labels = None,
    num_items_in_batch = None,
):
    reduction = "mean" if num_items_in_batch is None else "sum"
    return torch.nn.functional.cross_entropy(logits, shift_labels, reduction = reduction)


def _passes_all_on(
    self,
    logits,
    labels = None,
    shift_labels = None,
    **kwargs,
):
    return self.loss_function(logits.view(-1, logits.size(len(logits.shape) - 1)), labels, **kwargs)


def _sums(
    self,
    logits,
    labels = None,
    **kwargs,
):
    loss = torch.nn.functional.cross_entropy(logits, kwargs["shift_labels"], reduction = "sum")
    return loss / self.tokens


def _own_mean(
    self,
    logits,
    labels = None,
    **kwargs,
):
    return torch.nn.functional.cross_entropy(logits[:-1], labels[1:])


def test_which_losses_are_found():
    from unsloth.context_parallel import _shifted_targets_fault

    fine = (_takes_shifted_and_count, _passes_all_on, _sums, print)
    assert [_shifted_targets_fault(f) for f in fine] == [""] * len(fine)
    assert [_shifted_targets_fault(f) for f in (_takes_shifted, _own_mean)] == ["mean", "mean"]


CE = "CrossEntropyLoss()(logits, shift_labels)"
TRAINS_CORRECTLY = {
    "sum_by_position": "loss = F.cross_entropy(logits, shift_labels, None, None, -100, None, 'sum') / self.tokens",
    "sum_by_position_class": "loss = CrossEntropyLoss(None, None, -100, None, 'sum')(logits, shift_labels) / self.tokens",
    "size_average": "loss = CrossEntropyLoss(size_average = False)(logits, shift_labels) / self.tokens",
    "star": "loss = F.cross_entropy(logits, shift_labels, *self.options) / self.tokens",
    "count_by_position": "loss = self.loss_function(logits, labels, self.vocab_size, count)",
    "own_criterion_and_aux": "loss = self.criterion(logits, shift_labels) + F.cross_entropy(logits, domains)",
    "helper_and_mtp": "loss = self.token_loss(logits, shift_labels) + F.cross_entropy(logits, shift_labels)",
    "partial": "ce = partial(F.cross_entropy, reduction = 'sum'); loss = ce(logits, shift_labels) / self.tokens",
    "rescaled": f"loss = {CE} * self.here / self.tokens",
    "rescaled_later": f"loss = {CE}; loss = loss * self.here / self.tokens",
    "rescaled_in_place": f"loss = {CE}; loss *= self.here / self.tokens",
    "rescaled_by_helper": f"loss = {CE}; loss = self.rescale(loss)",
    "rescaled_by_keyword": f"loss = {CE}; loss = self.rescale(loss = loss)",
    "rescaled_with_others": f"loss = {CE}; loss, logits = self.rescale(logits)",
    "rescaled_sum": f"loss = {CE}; total = loss + aux; loss = total * self.here / self.tokens",
    "gathered": f"shift_labels = gather(shift_labels); loss = {CE}",
    "other_criterion": "ce = CrossEntropyLoss(); ce = self.focal or ce; loss = ce(logits, shift_labels)",
}
DOUBLED = {
    "module": "ce = CrossEntropyLoss(ignore_index = -100); loss = ce(logits.view(-1), shift_labels.view(-1))",
    "mean": "loss = F.cross_entropy(logits, shift_labels, reduction = 'mean')",
    "loss_function": "loss = self.loss_function(logits, labels, self.vocab_size, shift_labels = shift_labels)",
    "router": f"loss = {CE}; loss += self.coef * balance(logits).to(loss.device)",
}


def _forwards(folder, bodies):
    lines = ["import functools", ""]
    for name, body in bodies.items():
        lines += [
            f"def {name}(self, logits, labels = None, shift_labels = None, **kwargs):",
            *(f"    {line}" for line in body.split("; ")),
            "    return Output(loss = loss, logits = logits)",
            "",
        ]
    lines += [
        "def counted(forward):",
        "    @functools.wraps(forward)",
        "    def scaled(self, *args, num_items_in_batch = None, **kwargs):",
        "        return forward(self, *args, **kwargs).loss * self.here / num_items_in_batch",
        "    return scaled",
    ]
    path = folder / "written_losses.py"
    path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    spec = importlib.util.spec_from_file_location("written_losses", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_a_certain_mean_is_refused(tmp_path):
    from unsloth.context_parallel import _shifted_targets_fault

    module = _forwards(tmp_path, {**TRAINS_CORRECTLY, **DOUBLED})
    answers = {
        k: _shifted_targets_fault(getattr(module, k)) for k in {**TRAINS_CORRECTLY, **DOUBLED}
    }
    assert answers == {**dict.fromkeys(TRAINS_CORRECTLY, ""), **dict.fromkeys(DOUBLED, "mean")}


def test_a_decorator_that_uses_the_count_is_accepted(tmp_path):
    from unsloth.context_parallel import _check_shifted_targets

    module = _forwards(tmp_path, {"forward": f"loss = {CE}"})
    plain = type("OwnForCausalLM", (torch.nn.Module,), {"forward": module.forward})
    with pytest.raises(NotImplementedError, match = "divides by num_items_in_batch"):
        _check_shifted_targets(plain())
    scaled = type("OwnForCausalLM", (torch.nn.Module,), {"forward": module.counted(module.forward)})
    _check_shifted_targets(scaled())


@pytest.mark.parametrize("form", ["cut", "mean", "shifted_mean"])
def test_a_model_with_its_own_loss(tmp_path, monkeypatch, form):
    (tmp_path / "own_loss.py").write_text(OWN_LOSS, encoding = "utf-8")
    anchor = "trainer = Trainer(\n"
    assert shared.RUN.count(anchor) == 1
    put = (
        "sys.path.insert(0, os.path.dirname(path)); import own_loss\n"
        "model.get_base_model().__dict__.pop('forward', None)\n"
        f"type(model.get_base_model()).forward = own_loss.{form}\n"
    )
    monkeypatch.setattr(shared, "RUN", shared.RUN.replace(anchor, put + anchor))
    path = shared.checkpoint("llama", str(tmp_path / "model"))
    if form != "cut":  # each GPU would take its own mean: the sum of them is not the loss
        with pytest.raises(AssertionError, match = "divides by num_items_in_batch"):
            shared.train(str(tmp_path), "two", path, "cp=2", 2, trainer = "sft")
        return
    [one] = shared.train(str(tmp_path), "one", path, trainer = "sft")
    two = shared.train(str(tmp_path), "two", path, "cp=2", 2, trainer = "sft")
    said = [
        (tmp_path / f"two.{rank}.log")
        .read_text(encoding = "utf-8")
        .count("does not use shift_labels")
        for rank in range(2)
    ]
    assert said == [1, 0]
    # Each row loses at most the one target at the cut.
    for rank in two:
        assert rank["loss"] == pytest.approx(one["loss"], rel = 0.2)
        assert all(got <= want for got, want in zip(rank["loss"][:1], one["loss"]))
