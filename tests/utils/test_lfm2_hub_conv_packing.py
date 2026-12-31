# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import random
import subprocess
import sys

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import unsloth  # noqa: F401
import transformers
from unsloth.utils import packing as packing_module
from unsloth.utils.packing import patch_hybrid_linear_attention_varlen

LENGTHS = [7, 1, 1, 13, 2, 40, 3, 1, 25]
LAYERS = ["conv", "conv", "full_attention", "conv", "full_attention"]


def _hub_conv(kind):
    try:
        import importlib

        package = {"Lfm2": "lfm2", "Lfm2Moe": "lfm2_moe", "Lfm3": "lfm3"}[kind]
        modeling = importlib.import_module(f"transformers.models.{package}.modeling_{package}")
        return bool(packing_module._hub_closure(modeling.causal_conv1d_fn))
    except (ImportError, AttributeError):
        return False


KINDS = [
    pytest.param(
        kind,
        marks = pytest.mark.skipif(
            not _hub_conv(kind), reason = "this transformers has no such model with a hub conv"
        ),
    )
    for kind in ("Lfm2", "Lfm2Moe", "Lfm3")
]


def _build(kind, dtype = torch.float32):
    config = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = len(LAYERS),
        num_attention_heads = 4,
        num_key_value_heads = 2,
        layer_types = list(LAYERS),
        max_position_embeddings = 512,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 1,
        attn_implementation = "sdpa",
    )
    if kind == "Lfm2Moe":
        config.update(
            moe_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
            num_dense_layers = 1,
        )
    else:
        config.update(conv_bias = True)
    torch.manual_seed(0)
    model = getattr(transformers, f"{kind}ForCausalLM")(
        getattr(transformers, f"{kind}Config")(**config)
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() > 1:
                parameter.normal_(std = 0.15)
    return model.to(dtype)


def _documents():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(3, 128, (n,), generator = generator) for n in LENGTHS]


def _separate(model, documents):
    return torch.cat([model(input_ids = d[None], use_cache = False).logits[0] for d in documents])


def _packed(model, documents):
    return model(
        input_ids = torch.cat(documents)[None],
        position_ids = torch.cat([torch.arange(len(d)) for d in documents])[None],
        packed_seq_lengths = torch.tensor([len(d) for d in documents], dtype = torch.int32),
    ).logits[0]


def _loss_and_grads(model, run, documents):
    model.zero_grad(set_to_none = True)
    logits = run(model, documents)
    loss = sum(
        torch.nn.functional.cross_entropy(part[:-1].float(), d[1:], reduction = "sum")
        for part, d in zip(logits.split(LENGTHS), documents)
        if len(d) > 1
    )
    loss.backward()
    grads = {n: p.grad.float().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), logits.detach().float(), grads


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", KINDS)
def test_packed_row_matches_separate_documents(kind, dtype, checkpointing, compiled):
    if kind == "Lfm2Moe" and dtype != torch.float32:
        # Random weights route near ties, so bf16 rounding flips experts.
        pytest.skip("not comparable in bf16")
    model, documents = _build(kind, dtype).train(), _documents()
    loss, logits, grads = _loss_and_grads(model, _separate, documents)
    assert patch_hybrid_linear_attention_varlen(model) is True
    if checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    if compiled:
        for layer in model.model.layers:
            layer.compile(backend = "aot_eager")
        torch._dynamo.utils.counters.clear()
    packed_loss, packed_logits, packed_grads = _loss_and_grads(model, _packed, documents)
    if compiled and not checkpointing:
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > 1

    exact = dtype == torch.float32
    assert packed_loss.item() == pytest.approx(loss.item(), rel = 1e-5 if exact else 2e-2)
    error = (packed_logits - logits).abs().max() / logits.abs().max()
    assert error < (2e-5 if exact else 6e-2)
    assert packed_grads.keys() == grads.keys()
    for name, grad in grads.items():
        difference = (packed_grads[name] - grad).norm() / grad.norm().clamp_min(1e-12)
        assert difference < (2e-4 if exact else 0.25), name


@pytest.mark.parametrize("kind", KINDS)
def test_padded_batches_and_generation_are_unchanged(kind):
    model, documents = _build(kind).eval(), _documents()
    width = max(LENGTHS)

    def batch(left):
        ids = torch.zeros(len(documents), width, dtype = torch.long)
        mask = torch.zeros_like(ids)
        for row, d in enumerate(documents):
            where = slice(width - len(d), width) if left else slice(0, len(d))
            ids[row, where], mask[row, where] = d, 1
        return ids, mask

    def outputs():
        out = []
        for left in (True, False):
            ids, mask = batch(left)
            out.append(model(input_ids = ids, attention_mask = mask).logits * mask[..., None])
        ids, mask = batch(True)
        out.append(model.generate(ids, attention_mask = mask, max_new_tokens = 8, do_sample = False))
        return out

    with torch.no_grad():
        before = outputs()
        assert patch_hybrid_linear_attention_varlen(model) is True
        _packed(model, documents)  # its boundaries must not reach the calls below
        after = outputs()
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_conv_that_loses_the_boundaries_is_refused(monkeypatch):
    if not _hub_conv("Lfm2"):
        pytest.skip("this transformers has no LFM2 with a hub conv")
    from transformers.models.lfm2 import modeling_lfm2

    forward = modeling_lfm2.Lfm2ShortConv.forward
    monkeypatch.setattr(
        modeling_lfm2.Lfm2ShortConv,
        "forward",
        lambda self, hidden_states, **kwargs: forward(self, hidden_states),
    )
    assert patch_hybrid_linear_attention_varlen(_build("Lfm2")) is False


def test_unprobeable_conv_is_refused():
    if not _hub_conv("Lfm2"):
        pytest.skip("this transformers has no LFM2 with a hub conv")
    assert patch_hybrid_linear_attention_varlen(_build("Lfm2", torch.float64)) is False


def _run_on_cpu(code, cwd, *args, **extra_env):
    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "UNSLOTH_FORCE_CPU": "1", **extra_env}
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)  # conftest's: it would refuse the CPU backend
    root = os.path.dirname(os.path.dirname(here))
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", code, here, *args],
        env = env,
        cwd = str(cwd),
        capture_output = True,
        text = True,
        timeout = 600,
    )


_COMPILED_RUN = """
import importlib.machinery, sys
sys.path.insert(0, sys.argv[1])
kind, model_type, has_kernels = sys.argv[2], sys.argv[3], sys.argv[4] == "kernels"
if not has_kernels:
    find_spec = importlib.machinery.PathFinder.find_spec
    importlib.machinery.PathFinder.find_spec = staticmethod(
        lambda name, *args, **kwargs: (
            None if name.partition(".")[0] == "kernels" else find_spec(name, *args, **kwargs)
        )
    )
import unsloth, torch
import test_lfm2_hub_conv_packing as shared
from unsloth_zoo.compiler import unsloth_compile_transformers
unsloth_compile_transformers(model_type)
# `kernels` turns the hub conv into an object the compiler cannot copy: the class then calls transformers' own.
compiled = sys.modules["unsloth_compiled_module_" + model_type]
assert hasattr(compiled, "causal_conv1d_fn") is not has_kernels, "the other case ran"
model, documents = shared._build(kind).train(), shared._documents()
_, logits, grads = shared._loss_and_grads(model, shared._separate, documents)
assert shared.patch_hybrid_linear_attention_varlen(model), "refused"
_, packed, packed_grads = shared._loss_and_grads(model, shared._packed, documents)
convs = [m for m in model.modules() if "ShortConv" in type(m).__name__]
assert convs and all(m._unsloth_varlen_conv_hit for m in convs), "a conv ran without the boundaries"
assert (packed - logits).abs().max() < 2e-5 * logits.abs().max()
assert all((packed_grads[n] - g).norm() <= 2e-4 * g.norm() for n, g in grads.items())
print("COMPILED_PACKED")
"""


@pytest.mark.parametrize("kernels", ["kernels", "no kernels"])
@pytest.mark.parametrize("kind", KINDS)
def test_packs_with_unsloths_compiled_module(kind, kernels, tmp_path):
    from transformers.utils import is_kernels_available

    # Newer transformers require `kernels`, so a normal install runs both cases there.
    if kernels == "kernels" and not is_kernels_available():
        pytest.skip("kernels is not installed")
    model_type = {"Lfm2": "lfm2", "Lfm2Moe": "lfm2_moe", "Lfm3": "lfm3"}[kind]
    run = _run_on_cpu(
        _COMPILED_RUN,
        tmp_path,
        kind,
        model_type,
        kernels,
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
    )
    assert "COMPILED_PACKED" in run.stdout, run.stdout[-1500:] + run.stderr[-3000:]


@pytest.mark.parametrize("folds", [False, True])
def test_installed_causal_conv1d_keeps_its_kernel(monkeypatch, folds):
    ran = []

    def torch_function(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        return hidden_states

    def implementation(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        seq_idx = None,
    ):
        ran.append(("package", seq_idx is not None))
        return hidden_states

    applicable_params = ("hidden_states", "weight", "bias", "activation", "seq_idx")

    def hub(*args, **kwargs):
        if implementation is torch_function:
            return torch_function(*args, **kwargs)
        return implementation(*args, **{k: v for k, v in kwargs.items() if k in applicable_params})

    class OnCuda(torch.Tensor):
        is_cuda = property(lambda self: True)

    monkeypatch.setattr(packing_module, "_dynamo_folds_is_exporting", lambda: folds)
    monkeypatch.setattr(
        packing_module,
        "_zoo_seq_idx_conv",
        lambda: lambda x, *args, **kwargs: ran.append(("unsloth", True)) or x,
    )
    conv = packing_module._seq_idx_short_conv(hub)
    x, weight = torch.zeros(1, 4, 6), torch.zeros(4, 3)
    seq_idx = torch.zeros(1, 6, dtype = torch.int32)
    on_cuda = x.as_subclass(OnCuda)
    conv(on_cuda, weight, seq_idx = seq_idx)
    conv(x, weight, seq_idx = seq_idx)  # the package has no CPU kernel
    conv(x, weight)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    conv(on_cuda, weight, seq_idx = seq_idx)
    traced = ("unsloth", True) if folds else ("package", True)
    assert ran == [("package", True), ("unsloth", True), ("package", False), traced]


def test_short_convs_without_a_boundary_path_stay_refused():
    # Look-alikes: same name pattern and **kwargs forward, but no boundary path.
    for name in ("Inkling2DynamicShortConvolution", "Lfm3VlVisionShortConv"):
        cls = type(
            name,
            (torch.nn.Module,),
            {"forward": lambda self, hidden_states, **kwargs: hidden_states},
        )
        assert packing_module._stateful_mixer_kind(cls()) == "unsupported"


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{f"w{i}": i + 3 for i in range(120)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>"
    )


@pytest.mark.parametrize("flags", [{}, {"packing": True}, {"padding_free": True}])
@pytest.mark.parametrize("kind", KINDS)
def test_sft_trainer_packs(kind, flags, tmp_path):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if "padding_free" in flags and "padding_free" not in SFTConfig.__dataclass_fields__:
        pytest.skip("this TRL has no padding_free")
    if not flags and SFTTrainer.__name__ != "UnslothSFTTrainer":
        pytest.skip("the CPU backend pads by default")
    rng = random.Random(0)
    rows = [
        " ".join(f"w{rng.randrange(120)}" for _ in range(rng.choice([1, 2, 5, 9, 17, 30])))
        for _ in range(16)
    ]
    model = _build(kind)
    model.config._name_or_path = "tiny"
    trainer = SFTTrainer(
        model = model,
        args = SFTConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 4,
            max_steps = 2,
            max_length = 64,
            learning_rate = 0.0,
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            report_to = "none",
            save_strategy = "no",
            logging_steps = 1,
            **flags,
        ),
        train_dataset = Dataset.from_dict({"text": rows}),
        processing_class = _tokenizer(),
    )
    seen = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs), with_kwargs = True
    )
    trainer.train()
    losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
    print(
        "SFT",
        SFTTrainer.__name__,
        transformers.__version__,
        kind,
        flags,
        "packing",
        trainer.args.packing,
        "padding_free",
        getattr(trainer.args, "padding_free", None),
        [tuple(k["input_ids"].shape) for k in seen],
        losses,
    )
    if flags:
        assert all(getattr(trainer.args, name) for name in flags)
    fed = [k for k in seen if k["input_ids"].shape[-1] > 1 and k.get("position_ids") is not None]
    assert fed
    model.eval()
    documents = 0
    for batch in fed:
        ids, positions = batch["input_ids"], batch["position_ids"]
        names = ("input_ids", "position_ids", "packed_seq_lengths", "seq_idx")
        with torch.no_grad():
            packed = model(**{k: batch[k] for k in names if batch.get(k) is not None}).logits
            for row in range(ids.shape[0]):
                starts = (positions[row] == 0).nonzero().flatten().tolist() + [ids.shape[1]]
                documents += len(starts) - 1
                for start, end in zip(starts, starts[1:]):
                    alone = model(input_ids = ids[row : row + 1, start:end], use_cache = False)
                    error = (packed[row, start:end] - alone.logits[0]).abs().max()
                    assert error < 1e-4 * alone.logits.abs().max()
    assert documents > len(fed)


_CPU_RUN = """
import sys
sys.path.insert(0, sys.argv[1])
import unsloth, torch
import test_lfm2_hub_conv_packing as shared
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
assert SFTTrainer.__name__ != "UnslothSFTTrainer", "not the CPU backend"
trainer = SFTTrainer(
    model = shared._build("Lfm2"),
    args = SFTConfig(output_dir = sys.argv[2], per_device_train_batch_size = 2, max_steps = 1, max_length = 32,
                     packing = True, use_cpu = True, bf16 = False, fp16 = False, report_to = "none"),
    train_dataset = Dataset.from_dict({"text": ["w1 w2 w3 w4 w5", "w6", "w7 w8 w9"] * 12}),
    processing_class = shared._tokenizer(),
)
trainer.train()
assert trainer.args.packing, "packing was turned off"
assert all(m._unsloth_varlen_conv_hit for m in trainer.model.modules() if "ShortConv" in type(m).__name__)
print("CPU_PACKED")
"""


def test_cpu_backend_packs(tmp_path):
    # Regression: the CPU trainer's mixing probe used to turn packing off for LFM2.
    if not _hub_conv("Lfm2"):
        pytest.skip("this transformers has no LFM2 with a hub conv")
    run = _run_on_cpu(_CPU_RUN, tmp_path, str(tmp_path))
    assert "CPU_PACKED" in run.stdout, run.stdout[-1500:] + run.stderr[-3000:]
