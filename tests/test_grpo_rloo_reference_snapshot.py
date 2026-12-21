# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import types

import pytest
import torch

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _hooks():
    path = _ROOT / "unsloth" / "models" / "rl_replacements.py"
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    wanted = {
        "_insert_after_docstring",
        "_unsloth_dpo_reference_loadable",
        "_unsloth_dpo_copy_policy_into_reference",
        "_unsloth_resize_reference_vocab",
        "_unsloth_sync_reference_rope",
        "dpo_trainer_reference_snapshot",
    }
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    namespace = {"re": re, "textwrap": textwrap, "torch": torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(path), "exec"), namespace)
    return namespace


_NS = _hooks()
hook = _NS["dpo_trainer_reference_snapshot"]

# GRPO / RLOO TRL >= 0.26 / 0.27 (create_model_from_path) and TRL 0.20-0.25 / 0.22-0.26 (architecture).
_INIT = '''
    def __init__(self, model, reward_funcs, beta):
        """Docstring."""
        if isinstance(model, str):
            model = create_model_from_path(model)
        self.model = model
        model_id = get_config_model_id(model.config)
        self.beta = beta
        if self.beta == 0.0:
            self.ref_model = None
        elif is_peft_model(model):
            self.ref_model = None
        else:
            model_init_kwargs = {}
            RELOAD
        warnings.warn("later TRL warning")
'''
TRL_INITS = {
    "create_model_from_path": _INIT.replace(
        "RELOAD",
        "self.ref_model = create_model_from_path(get_config_model_id(self.model.config), **model_init_kwargs)",
    ),
    "architecture": _INIT.replace(
        "RELOAD",
        "architecture = _Policy\n            self.ref_model = architecture.from_pretrained(model_id, **model_init_kwargs)",
    ),
}


class _Policy(torch.nn.Module):
    config = "ckpt"

    def __init__(self, out = 2):
        super().__init__()
        torch.manual_seed(0)  # the checkpoint's weights
        self.lin = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, out)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls()


def _run(
    source,
    model,
    monkeypatch,
    beta = 0.1,
    peft = False,
    out = 2,
):
    import transformers.integrations.deepspeed as ds

    monkeypatch.setattr(ds, "is_deepspeed_zero3_enabled", lambda: False)
    namespace = {
        "_unsloth_dpo_reference_loadable": _NS["_unsloth_dpo_reference_loadable"],
        "_unsloth_dpo_copy_policy_into_reference": _NS["_unsloth_dpo_copy_policy_into_reference"],
        "_unsloth_resize_reference_vocab": _NS.get("_unsloth_resize_reference_vocab"),
        "_unsloth_sync_reference_rope": _NS.get("_unsloth_sync_reference_rope"),
        "create_model_from_path": lambda path, **kwargs: _Policy(out),
        "is_peft_model": lambda m: peft,
        "get_config_model_id": lambda config: config,
        "_Policy": type(
            "_Ckpt", (_Policy,), {"from_pretrained": classmethod(lambda c, p, **k: _Policy(out))}
        ),
        "torch": torch,
        "warnings": __import__("warnings"),
    }
    exec(textwrap.dedent(source), namespace)
    trainer = types.SimpleNamespace()
    with pytest.warns(UserWarning, match = "later TRL warning"):
        namespace["__init__"](trainer, model, [None], beta)
    return trainer.ref_model


def _trained():
    policy = _Policy()
    with torch.no_grad():
        policy.lin.weight.add_(1.0)
    return policy


@pytest.mark.parametrize("shape", sorted(TRL_INITS))
def test_reference_is_in_memory_policy(monkeypatch, shape):
    source = TRL_INITS[shape]
    policy = _trained()
    ref = _run(hook("__init__", source), policy, monkeypatch)
    assert ref is not policy and torch.equal(ref.lin.weight, policy.lin.weight)
    assert ref.lin.weight.data_ptr() != policy.lin.weight.data_ptr()
    ref = _run(hook("__init__", source), "hub/id", monkeypatch)
    assert torch.equal(ref.lin.weight, _Policy().lin.weight)


@pytest.mark.parametrize("shape", sorted(TRL_INITS))
def test_lora_and_beta_zero_build_no_reference(monkeypatch, shape):
    patched = hook("__init__", TRL_INITS[shape])
    assert _run(patched, _trained(), monkeypatch, peft = True) is None
    assert _run(patched, _trained(), monkeypatch, beta = 0.0) is None


@pytest.mark.parametrize("shape", sorted(TRL_INITS))
def test_mismatched_policy_keeps_checkpoint(monkeypatch, shape):
    with pytest.warns(UserWarning, match = "do not match its checkpoint"):
        ref = _run(hook("__init__", TRL_INITS[shape]), _trained(), monkeypatch, out = 3)
    assert torch.equal(ref.lin.weight, _Policy(3).lin.weight)


def _installed_init(kind):
    import importlib.metadata
    import importlib.util

    spec = importlib.util.find_spec("trl")
    if spec is None:
        pytest.skip("trl is not installed")
    trl = types.SimpleNamespace(__version__ = importlib.metadata.version("trl"))
    # Read the file, not the module: importing it pulls optional extras, and the attribute may be Unsloth's.
    path = pathlib.Path(spec.origin).parent / "trainer" / f"{kind.lower()}_trainer.py"
    if not path.is_file():
        pytest.skip(f"TRL {trl.__version__} has no {path.name}")
    text = path.read_text(encoding = "utf-8")
    cls = next(
        (
            n
            for n in ast.parse(text).body
            if isinstance(n, ast.ClassDef) and n.name == f"{kind}Trainer"
        ),
        None,
    )
    init = cls and next(
        (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None
    )
    if init is None or "reward_funcs" not in ast.get_source_segment(text, init):
        pytest.skip(f"TRL {trl.__version__} {kind}Trainer predates reward_funcs")
    return trl, ast.get_source_segment(text, init, padded = True)


@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_installed_trl_rewrites_and_compiles(kind):
    trl, source = _installed_init(kind)
    if "create_reference_model(model)" in source:
        pytest.skip(f"TRL {trl.__version__} {kind}Trainer already deep-copies the policy")
    patched = hook("__init__", source)
    assert "_unsloth_dpo_copy_policy_into_reference(self.ref_model" in patched, trl.__version__
    assert ".state_dict()" not in patched and hook("__init__", patched) == patched
    compile(textwrap.dedent(patched), "<patched>", "exec")


_PROBE = r"""
import json, os, sys
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2])), unsloth.__file__
import torch, trl
from unsloth import FastLanguageModel
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

out, kind, lora = sys.argv[1], sys.argv[3], sys.argv[4] == "lora"
V = 256
tiny = os.path.join(out, "tiny")
torch.manual_seed(0)
Qwen3ForCausalLM(Qwen3Config(
    vocab_size = V, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256, bos_token_id = 1, eos_token_id = 2,
    pad_token_id = 0, tie_word_embeddings = False,
)).save_pretrained(tiny)
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, V)}}
backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                        unk_token = "<unk>").save_pretrained(tiny)

model, tok = FastLanguageModel.from_pretrained(tiny, dtype = torch.float32, full_finetuning = not lora,
                                               load_in_4bit = False, max_seq_length = 128)
if lora:
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 4, target_modules = ["q_proj", "v_proj"])
checkpoint = {k: v.detach().clone() for k, v in Qwen3ForCausalLM.from_pretrained(tiny).state_dict().items()}

# SFT in the same process: the policy moves away from the checkpoint on disk.
g = torch.Generator().manual_seed(1)
words = lambda n: " ".join(str(int(i)) for i in torch.randint(4, V, (n,), generator = g))  # noqa: E731
sft = trl.SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_list(
    [{"text": words(12)} for _ in range(8)]), args = trl.SFTConfig(
    output_dir = os.path.join(out, "sft"), per_device_train_batch_size = 4, max_steps = 2, learning_rate = 5e-2,
    report_to = "none", use_cpu = True, bf16 = False, fp16 = False, disable_tqdm = True, save_strategy = "no",
    dataset_num_proc = None, optim = "adamw_torch"))
sft.train()
policy = {k: v.detach().clone() for k, v in model.state_dict().items()}

if sys.argv[5] == "generated":
    from unsloth.models.rl import _patch_trl_rl_trainers
    _patch_trl_rl_trainers(kind.lower() + "_trainer")
module = __import__("trl.trainer." + kind.lower() + "_trainer", fromlist = ["_"])
Config, Trainer = getattr(module, kind + "Config"), getattr(module, kind + "Trainer")
import dataclasses
fields = {f.name for f in dataclasses.fields(Config)}
reward = lambda completions, **kw: [float(len(c)) for c in completions]  # noqa: E731
prompts = Dataset.from_list([{"prompt": words(5)} for _ in range(8)])
result = {"trainer": Trainer.__module__ + "." + Trainer.__name__, "trl": trl.__version__}
for beta in (0.1, 0.0):
    values = dict(output_dir = os.path.join(out, "rl"), per_device_train_batch_size = 4, num_generations = 2,
                  max_completion_length = 4, beta = beta, report_to = "none", use_cpu = True, bf16 = False,
                  fp16 = False, max_steps = 1, use_vllm = False, disable_tqdm = True)
    trainer = Trainer(model = model, reward_funcs = [reward], train_dataset = prompts, processing_class = tok,
                      args = Config(**{k: v for k, v in values.items() if k in fields}))
    ref = trainer.ref_model
    entry = {"ref": ref is not None}
    if ref is not None:
        while hasattr(ref, "_orig_mod"):
            ref = ref._orig_mod
        rs = ref.state_dict()
        entry["differs_from_live"] = sum(not torch.equal(rs[k].float(), v.float()) for k, v in policy.items() if k in rs)
        entry["differs_from_checkpoint"] = sum(not torch.equal(rs[k].float(), v.float()) for k, v in checkpoint.items() if k in rs)
        entry["shared_storage"] = sum(rs[k].data_ptr() == v.data_ptr() for k, v in model.state_dict().items() if k in rs)
        entry["keys"] = len(policy)
    result[str(beta)] = entry
result["trained"] = sum(not torch.equal(policy[k], checkpoint[k]) for k in checkpoint if k in policy)
print("PROBE " + json.dumps(result))
"""


def _probe(tmp_path, kind, lora, trainer):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_", "UNSLOTH_FSDP2")
        )
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            str(tmp_path),
            str(_ROOT),
            kind,
            "lora" if lora else "full",
            trainer,
        ],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        raise AssertionError(out.stdout[-4000:] + out.stderr[-6000:])
    result = json.loads(lines[-1][6:])
    print(result)
    return result


@pytest.mark.parametrize("trainer", ["stock", "generated"])
@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_sft_then_rl_full_finetune_reference_is_live_policy(tmp_path, kind, trainer):
    result = _probe(tmp_path, kind, False, trainer)
    if trainer == "generated":
        assert "Unsloth" in result["trainer"], result
    assert result["trained"] > 0, result
    ref = result["0.1"]
    assert ref["ref"] and ref["differs_from_live"] == 0, result
    assert ref["shared_storage"] == 0, result
    assert not result["0.0"]["ref"], result


@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_sft_then_rl_lora_builds_no_reference(tmp_path, kind):
    # LoRA: the reference is the adapter-disabled policy, never a separate model.
    result = _probe(tmp_path, kind, True, "generated")
    assert not result["0.1"]["ref"] and not result["0.0"]["ref"], result
