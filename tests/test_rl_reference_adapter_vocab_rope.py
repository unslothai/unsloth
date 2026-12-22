# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Implicit references of the preference / RL trainers.

- TRL copies the policy's "default" adapter into a new "ref" adapter by matching ".default." in parameter names,
  which misses PEFT ParameterDict entries ending in ".default" (embedding LoRA, trainable token rows).
- A dense policy grown by resize_model_vocab / add_new_tokens gets a reference reloaded at the checkpoint's vocab
  size, which then indexes out of range on the new token ids.
- The precomputed DPO / KTO reference score cache is keyed on a hash of the reference's state dict, which misses
  the RoPE settings (inv_freq is a non-persistent buffer).
"""

import ast
import os
import pathlib
import re
import textwrap
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _functions(path, wanted, namespace):
    tree = ast.parse((_ROOT / path).read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(_ROOT / path), "exec"), namespace)
    return namespace


_NS = _functions(
    "unsloth/models/rl_replacements.py",
    {
        "_insert_after_docstring",
        "_unsloth_dpo_reference_loadable",
        "_unsloth_dpo_copy_policy_into_reference",
        "_unsloth_complete_reference_adapter",
        "_unsloth_resize_reference_vocab",
        "_unsloth_sync_reference_rope",
        "dpo_trainer_reference_snapshot",
        "preference_trainer_complete_reference_adapter",
    },
    {"re": re, "textwrap": textwrap, "torch": torch},
)
_snapshot = _NS["dpo_trainer_reference_snapshot"]
_complete = _NS.get("preference_trainer_complete_reference_adapter", lambda name, source: source)


def hook(name, source):
    # Both rewrites the DPO / KTO __init__ gets.
    return _complete(name, _snapshot(name, source))


# TRL 1.x DPOTrainer / KTOTrainer.__init__ around the "ref" adapter, with Unsloth's tensor parallel guard.
TRL_ADAPTER_INIT = '''
    def __init__(self, model, ref_model = None, args = None):
        """Docstring."""
        if is_peft_model(model) and ref_model is None:
            default_config = model.peft_config["default"]
            if False:
                pass
            else:
                if not _unsloth_tp_skip_ref_adapter(model, 'DPOTrainer'):
                    model.add_adapter("ref", default_config)
                    for name, param in model.named_parameters():
                        if ".default." in name:
                            ref_name = name.replace(".default.", ".ref.")
                            ref_param = model.get_parameter(ref_name)
                            ref_param.data.copy_(param.data)
        self.model = model
        self.ref_model = ref_model
'''

# TRL >= 0.29 DPOTrainer.__init__ around the default dense reference.
TRL_DENSE_INIT = '''
    def __init__(self, model, ref_model = None, args = None):
        """Docstring."""
        self.model = model
        if ref_model is None:
            ref_model_init_kwargs = dict(args or {})  # copy
            ref_model_path = get_config_model_id(self.model.config)
            self.ref_model = create_model_from_path(ref_model_path, **ref_model_init_kwargs)
        else:
            self.ref_model = ref_model
'''


def _config(vocab = 64):
    return LlamaConfig(
        vocab_size = vocab,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )


def _run_init(source, model, **names):
    namespace = {
        **{k: v for k, v in _NS.items() if k.startswith("_unsloth_")},
        "_unsloth_tp_skip_ref_adapter": lambda model, trainer: False,
        "is_peft_model": lambda m: hasattr(m, "peft_config"),
        "get_config_model_id": lambda config: config,
        "torch": torch,
        **names,
    }
    exec(textwrap.dedent(source), namespace)
    trainer = types.SimpleNamespace()
    namespace["__init__"](trainer, model)
    return trainer


@pytest.mark.parametrize("kind", ["embedding_lora", "trainable_tokens"])
def test_ref_adapter_copies_parameter_dict_entries(kind):
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    if kind == "embedding_lora":
        lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "embed_tokens"])
    else:
        lora = peft.LoraConfig(
            r = 4, lora_alpha = 8, target_modules = ["q_proj"], trainable_token_indices = [3, 5, 7]
        )
    model = peft.get_peft_model(LlamaForCausalLM(_config()), lora)
    # The adapter an SFT run hands to DPO / KTO: every "default" tensor has moved off its init.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".default") or ".default." in name:
                param.add_(0.1 * torch.randn_like(param))
    dicts = [n for n, _ in model.named_parameters() if n.endswith(".default")]
    assert dicts, "no PEFT ParameterDict entries"

    patched = hook("__init__", TRL_ADAPTER_INIT)
    assert patched.count("_unsloth_complete_reference_adapter(model)") == 1
    assert hook("__init__", patched) == patched
    _run_init(patched, model)

    params = dict(model.named_parameters())
    for name in dicts:
        assert torch.equal(params[name[: -len("default")] + "ref"], params[name]), name
    ids = torch.tensor([[1, 3, 5, 7, 9]])
    with torch.no_grad():
        model.set_adapter("default")
        policy = model(input_ids = ids).logits
        model.set_adapter("ref")
        ref = model(input_ids = ids).logits
    assert torch.equal(policy, ref)


def _dense(vocab, seed):
    torch.manual_seed(seed)
    return LlamaForCausalLM(_config(vocab))


def test_resized_dense_reference_follows_the_policy():
    policy = _dense(64, seed = 1)
    policy.resize_token_embeddings(72, mean_resizing = False)
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(0.01)  # trained in memory
    checkpoint = _dense(64, seed = 1)
    state = torch.random.get_rng_state()
    trainer = _run_init(
        hook("__init__", TRL_DENSE_INIT),
        policy,
        create_model_from_path = lambda path, **kwargs: checkpoint,
        _unsloth_dpo_model_is_instance = True,
    )
    assert torch.equal(torch.random.get_rng_state(), state)
    ref = trainer.ref_model
    assert ref is not policy and ref.get_input_embeddings().weight.shape[0] == 72
    for name, value in policy.state_dict().items():
        assert torch.equal(ref.state_dict()[name], value), name
    ids = torch.tensor([[1, 70, 71, 2]])  # new token ids
    with torch.no_grad():
        # Separately built models may round apart in the last bits; the weights above are compared exactly.
        torch.testing.assert_close(
            ref(input_ids = ids).logits, policy(input_ids = ids).logits, rtol = 0, atol = 1e-4
        )


def test_resize_leaves_other_mismatches_alone():
    policy = _dense(64, seed = 1)
    policy.resize_token_embeddings(72, mean_resizing = False)
    ref = _dense(64, seed = 1)
    ref.model.layers[0].mlp.gate_proj = torch.nn.Linear(
        32, 32, bias = False
    )  # not a vocabulary table
    resize = _NS["_unsloth_resize_reference_vocab"]
    assert not resize(
        policy, ref, torch.nn.Module.state_dict(policy), torch.nn.Module.state_dict(ref)
    )
    assert ref.get_input_embeddings().weight.shape[0] == 64
    same = _dense(64, seed = 1)
    assert not resize(same, _dense(64, seed = 2), torch.nn.Module.state_dict(same), same.state_dict())


# RoPE in the precomputed reference score cache key.

datasets = pytest.importorskip("datasets")
from datasets import Dataset  # noqa: E402
from datasets.fingerprint import Hasher  # noqa: E402


def _rl():
    import unsloth.models.rl as rl
    return rl


class _ScoreCacheTrainer:
    # TRL >= 0.29 DPOTrainer / KTOTrainer._precompute_ref_logps: one cache file per (fingerprint, weights hash).
    def __init__(self, factor):
        rope = None if factor is None else {"rope_type": "linear", "factor": factor}
        self.ref_model = None
        self.model = types.SimpleNamespace(config = LlamaConfig(rope_scaling = rope))
        self.factor = factor or 1.0
        self.args = types.SimpleNamespace()

    def _precompute_ref_logps(self, dataset, name, batch_size):
        fingerprint = Hasher.hash((dataset._fingerprint, "same-weights-hash"))
        cache_file = dataset._get_cache_file_path(fingerprint)
        if not os.path.exists(cache_file):
            scores = [-x / self.factor for x in dataset["x"]]  # RoPE scaling moves the scores
            dataset.map(
                lambda batch, idx: {"ref": [scores[i] for i in idx]},
                with_indices = True,
                batched = True,
                remove_columns = dataset.column_names,
                new_fingerprint = fingerprint,
                cache_file_name = cache_file,
            )
        return Dataset.from_file(cache_file)["ref"]


def _disk_dataset(path):
    Dataset.from_dict({"x": [1.0, 2.0, 4.0]}).save_to_disk(str(path))
    return datasets.load_from_disk(str(path))


def test_rope_settings_key_the_reference_score_cache(tmp_path):
    rl = _rl()

    class Trainer(_ScoreCacheTrainer):
        pass

    rl._wrap_dpo_precompute_cache_key(Trainer)
    dataset = _disk_dataset(tmp_path / "data")
    fingerprint = dataset._fingerprint
    assert Trainer(None)._precompute_ref_logps(dataset, "train", 2) == [-1.0, -2.0, -4.0]
    assert Trainer(2.0)._precompute_ref_logps(dataset, "train", 2) == [-0.5, -1.0, -2.0]
    assert Trainer(4.0)._precompute_ref_logps(dataset, "train", 2) == [-0.25, -0.5, -1.0]
    assert Trainer(2.0)._precompute_ref_logps(dataset, "train", 2) == [-0.5, -1.0, -2.0]
    assert dataset._fingerprint == fingerprint


def test_kto_trainer_gets_the_score_cache_key():
    source = (_ROOT / "unsloth" / "models" / "rl.py").read_text(encoding = "utf-8")
    wiring = re.search(
        r"if trainer_file (?:==|in) (?P<files>[^:]+):\n\s+try:\n\s+_wrap_dpo_precompute_cache_key\(",
        source,
    )
    assert wiring is not None
    assert "kto_trainer" in wiring["files"] and "dpo_trainer" in wiring["files"]


@pytest.mark.parametrize(
    "trainer_file, cls_name", [("dpo_trainer", "DPOTrainer"), ("kto_trainer", "KTOTrainer")]
)
def test_installed_trl_ref_adapter_copy_is_completed(trainer_file, cls_name):
    trl = pytest.importorskip("trl")
    path = pathlib.Path(trl.__file__).parent / "trainer" / f"{trainer_file}.py"
    if not path.is_file():
        pytest.skip(reason = f"TRL {trl.__version__} has no {trainer_file}.py")
    # From the file: conftest imports unsloth, which swaps in the compiled trainers.
    text = path.read_text(encoding = "utf-8")
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    source = ast.get_source_segment(text, init, padded = True)
    if not re.search(r"\.add_adapter\(\s*[\"']ref[\"']", source):
        pytest.skip(reason = f"TRL {trl.__version__} {cls_name} adds no ref adapter")
    patched = hook("__init__", source)
    assert patched.count("_unsloth_complete_reference_adapter(model)") == 1
    compile(textwrap.dedent(patched), "<patched>", "exec")


@pytest.mark.parametrize("trainer", ["dpo", "kto", "grpo", "rloo"])
def test_generated_trainers_build(trainer):
    import importlib
    import inspect

    _rl()  # imports unsloth, which swaps in the generated trainers
    module = importlib.import_module(f"trl.trainer.{trainer}_trainer")
    source = inspect.getsource(module)
    if 'add_adapter("ref"' not in source:
        pytest.skip(reason = "this TRL does not add a ref adapter")
    name = {"dpo": "DPOTrainer", "kto": "KTOTrainer", "grpo": "GRPOTrainer", "rloo": "RLOOTrainer"}[
        trainer
    ]
    cls = getattr(module, name)
    assert cls.__name__.startswith("Unsloth"), f"{cls} was not patched"
    init = inspect.getsource(cls.__mro__[1].__init__)
    assert ("_unsloth_complete_reference_adapter(model)" in init) == (trainer in ("dpo", "kto"))
