# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU training fallback: `import unsloth` with no accelerator loads the CPU backend; a GPU host never does."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from real_accelerator import has_real_rocm, has_real_unsloth_accelerator, unsloth_device_type

_ROOT = Path(__file__).resolve().parents[1]
_INIT = _ROOT / "unsloth" / "__init__.py"
_GPU_INIT = _ROOT / "unsloth" / "_gpu_init.py"

# Modules the CPU backend must never load: GPU kernels, compiled model patches, the GPU bootstrap.
_GPU_ONLY = (
    "unsloth._gpu_init",
    "unsloth.models",
    "unsloth.kernels",
    "unsloth_zoo.temporary_patches",
    "unsloth_zoo.compiler",
    "unsloth_zoo.fused_losses",
    "unsloth_zoo.gradient_checkpointing",
)
_CPU_ONLY = ("unsloth._cpu_init", "unsloth_zoo.cpu")

_PROBE = r"""
import json, sys
import unsloth
if unsloth.DEVICE_TYPE == "cpu":
    from unsloth.trainer import UnslothTrainer
mods = sorted(sys.modules)
print("PROBE " + json.dumps({
    "device_type": getattr(unsloth, "DEVICE_TYPE", None),
    "fast": [c.__name__ for c in unsloth.FastLanguageModel.__mro__],
    "modules": mods,
    "trainer_file": getattr(sys.modules.get("unsloth.trainer"), "__file__", None),
    "dataprep": [n for n in ("load_ebook_dataset", "RawTextDataLoader", "TextPreprocessor", "load_pretokenized_dataset") if hasattr(unsloth, n)],
}))
"""


def _import_unsloth(env_update):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(env_update)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:]), out
    return None, out


def _loaded(modules, prefixes):
    return [m for m in modules if any(m == p or m.startswith(p + ".") for p in prefixes)]


def _zoo_has_cpu_backend():
    import importlib.util
    spec = importlib.util.find_spec(
        "unsloth_zoo"
    )  # locates only; the package __init__ does not run
    return bool(spec and spec.submodule_search_locations) and any(
        (Path(p) / "cpu" / "loader.py").is_file() for p in spec.submodule_search_locations
    )


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_no_accelerator_loads_the_cpu_backend():
    torch = pytest.importorskip("torch")
    for name in ("xpu", "npu"):
        try:
            if getattr(torch, name).is_available():
                pytest.skip(f"{name} host: hiding CUDA leaves that accelerator selected")
        except Exception:
            pass
    # UNSLOTH_FORCE_GPU_PATH keeps an Apple Silicon host off the MLX backend.
    probe, out = _import_unsloth({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1"})
    if probe is None and "ROCm" in out.stderr:
        pytest.skip("ROCm runtime host without a ROCm torch keeps its install hint")
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    assert "FastCPUModel" in probe["fast"]
    assert _loaded(probe["modules"], _GPU_ONLY) == []
    assert _loaded(probe["modules"], _CPU_ONLY)
    assert (
        probe["trainer_file"] is None
    ), "unsloth.trainer must be the CPU shim, not unsloth/trainer.py"
    # The dataprep helpers the GPU backend exports, without loading synthetic.py.
    assert probe["dataprep"] == [
        "load_ebook_dataset",
        "RawTextDataLoader",
        "TextPreprocessor",
        "load_pretokenized_dataset",
    ]


_PICKLE_PROBE = r"""
import json, multiprocessing, pickle, sys
import unsloth
from unsloth import RawTextDataLoader, TextPreprocessor, load_ebook_dataset
objs = [TextPreprocessor(), RawTextDataLoader, load_ebook_dataset]
roundtrip = [pickle.loads(pickle.dumps(o)) is not None for o in objs]
# A spawned worker (datasets num_proc / DataLoader workers on macOS) imports the classes back fresh.
with multiprocessing.get_context("spawn").Pool(1) as pool:
    spawned = pool.apply(len, (objs,))
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "roundtrip": roundtrip,
    "spawned": spawned,
    "synthetic": "unsloth.dataprep.synthetic" in sys.modules,
}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_dataprep_exports_pickle_into_spawned_workers():
    pytest.importorskip("torch")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _PICKLE_PROBE], capture_output = True, text = True, env = env, timeout = 1200
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    assert probe["roundtrip"] == [True, True, True]
    assert probe["spawned"] == 3
    assert probe["synthetic"] is False


_TO_SHAREGPT_PROBE = r"""
import json
import unsloth
from unsloth import to_sharegpt
from datasets import Dataset
rows = to_sharegpt(Dataset.from_list([{"q": "a", "a": "b"}] * 2), merged_prompt = "{q}", output_column_name = "a")
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "conversations": rows[0]["conversations"]}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_exports_to_sharegpt():
    """`from unsloth import to_sharegpt` works on the CPU backend as it does on GPU and MLX."""
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _TO_SHAREGPT_PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    assert probe["conversations"] == [
        {"from": "human", "value": "a"},
        {"from": "gpt", "value": "b"},
    ]


def test_gpu_host_never_loads_the_cpu_backend():
    pytest.importorskip("torch")
    if not has_real_unsloth_accelerator():
        pytest.skip("needs a supported accelerator")
    probe, out = _import_unsloth({})
    assert probe is not None, out.stderr[-3000:]
    # Unsloth names ROCm "hip"; every other accelerator by its torch device type.
    assert probe["device_type"] == ("hip" if has_real_rocm() else unsloth_device_type())
    assert _loaded(probe["modules"], _CPU_ONLY) == []


def test_cpu_handoff_sits_before_any_gpu_setup():
    """_gpu_init raises the handoff right after `import unsloth_zoo` and before `import torch`."""
    tree = ast.parse(_GPU_INIT.read_text(encoding = "utf-8"))
    raises = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Raise)
        and isinstance(n.exc, ast.Call)
        and getattr(n.exc.func, "id", None) == "_CPUBackendSelected"
    ]
    assert len(raises) == 1
    zoo_import = min(
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Import) and any(a.name == "unsloth_zoo" for a in n.names)
    )
    first_torch = min(
        n.lineno
        for n in tree.body
        if isinstance(n, ast.Try)
        and any(
            isinstance(s, ast.Import) and any(a.name == "torch" for a in s.names) for s in n.body
        )
    )
    assert zoo_import < raises[0].lineno < first_torch


def test_cpu_init_only_reached_from_the_handoff():
    tree = ast.parse(_INIT.read_text(encoding = "utf-8"))
    handlers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ExceptHandler) and getattr(n.type, "id", None) == "_CPUBackendSelected"
    ]
    assert len(handlers) == 1, "unsloth/__init__.py must catch _CPUBackendSelected exactly once"
    inside = [
        n
        for n in ast.walk(handlers[0])
        if isinstance(n, ast.ImportFrom) and n.module == "_cpu_init" and n.level == 1
    ]
    everywhere = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "_cpu_init" and n.level == 1
    ]
    assert inside and len(inside) == len(everywhere), "_cpu_init must only load from the handoff"


def test_cpu_backend_query_only_reads_an_already_imported_zoo(monkeypatch):
    """unsloth.device_type asks zoo about the CPU backend without importing it: an import from there
    reorders zoo's own initialisation under harnesses that preload device_type (CUDA spoof in the
    test suite), which sent Qwen3.5's linear attention down the Triton path on CPU runners."""
    import builtins
    import types

    src = (_ROOT / "unsloth" / "device_type.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_zoo_cpu_backend"
    )
    namespace = {}
    exec(compile(ast.Module(body = [fn], type_ignores = []), "device_type.py", "exec"), namespace)
    query = namespace["_zoo_cpu_backend"]
    imports = []
    real_import = builtins.__import__
    monkeypatch.setattr(
        builtins,
        "__import__",
        lambda name, *a, **k: imports.append(name) or real_import(name, *a, **k),
    )
    monkeypatch.delitem(sys.modules, "unsloth_zoo.device_type", raising = False)
    assert query("cpu_backend_forced") is False
    assert not any(name.startswith("unsloth_zoo") for name in imports)
    monkeypatch.setitem(
        sys.modules,
        "unsloth_zoo.device_type",
        types.SimpleNamespace(cpu_backend_forced = lambda: True),
    )
    assert query("cpu_backend_forced") is True
    assert query("cpu_backend_allowed") is False  # an older zoo without the function


@pytest.mark.parametrize("entry", ["studio/backend/main.py", "studio/backend/run.py"])
def test_studio_processes_opt_out_of_the_cpu_backend_by_default(entry):
    """Both Studio entry points opt out of the CPU training backend at module level, before anything can
    import unsloth, and spawned workers inherit it. Only a training worker on a host Studio itself trains on
    CPU opts back in (studio/backend/core/training/worker.py sets UNSLOTH_FORCE_CPU=1)."""
    tree = ast.parse((_ROOT / entry).read_text(encoding = "utf-8"))
    opt_out = first_unsloth_import = None
    for node in tree.body:
        line = ast.unparse(node)
        if opt_out is None and "UNSLOTH_DISABLE_CPU_FALLBACK" in line and "'1'" in line:
            opt_out = node.lineno
        if first_unsloth_import is None and isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            if any(n == "unsloth" or n.startswith("unsloth.") for n in names):
                first_unsloth_import = node.lineno
    assert opt_out is not None, f"{entry} no longer sets UNSLOTH_DISABLE_CPU_FALLBACK=1"
    assert first_unsloth_import is None or opt_out < first_unsloth_import


_NO_TRL_PROBE = r"""
import importlib.abc, json, sys

class _NoTRL(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path = None, target = None):
        if name == "trl" or name.startswith("trl."):
            raise ImportError("No module named 'trl'")

sys.meta_path.insert(0, _NoTRL())
import unsloth
from unsloth import UnslothTrainingArguments
try:
    UnslothTrainingArguments(output_dir = "x")
    error = None
except ImportError as e:
    error = str(e)
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "error": error}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_imports_without_trl():
    """trl is not a default dependency on Apple Silicon: `import unsloth` on the CPU backend still works,
    and only building a trainer asks for it."""
    pytest.importorskip("torch")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            # Keeps an Apple Silicon host off the MLX backend, as in the test above.
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _NO_TRL_PROBE], capture_output = True, text = True, env = env, timeout = 1200
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    assert probe["error"] and "pip install trl" in probe["error"]


_EMBEDDING_LR_ROUNDING_PROBE = r"""
import json, torch
import unsloth
from unsloth.trainer import UnslothTrainer, UnslothTrainingArguments
from transformers import LlamaConfig, LlamaForCausalLM

model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
)).to(torch.bfloat16)
trainer = UnslothTrainer.__new__(UnslothTrainer)  # create_optimizer needs no dataset or tokenizer
trainer.args = UnslothTrainingArguments(output_dir = "unused", embedding_learning_rate = 1e-5, report_to = [])
trainer.model, trainer.optimizer, trainer.optimizer_cls_and_kwargs = model, None, None
optimizer = trainer.create_optimizer()
print("PROBE " + json.dumps({
    "rounding": bool(getattr(optimizer, "_unsloth_cpu_bf16_stochastic_rounding", False)),
    "lrs": sorted({group["lr"] for group in optimizer.param_groups}),
}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_embedding_lr_optimizer_keeps_bf16_stochastic_rounding():
    pytest.importorskip("trl")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_BF16_STOCHASTIC_ROUNDING",
        )
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _EMBEDDING_LR_ROUNDING_PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe == {"rounding": True, "lrs": [1e-5, 2e-5]}


_BYTE_LEVEL_PROBE = r"""
import json, sys
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(sys.argv[1], load_in_4bit = False)
ids = tokenizer(sys.argv[2], add_special_tokens = False).input_ids
print("PROBE " + json.dumps({"decoded": tokenizer.decode(ids)}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_load_keeps_spaces_of_a_byte_level_tokenizer(tmp_path):
    """A byte-level BPE declaring LlamaTokenizerFast (DeepSeek-Coder): transformers v5 loses its spaces and newlines."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    text = "def f(x):\n    return x  # code"
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    tokenizer.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tokenizer.train_from_iterator(
        [text] * 20,
        trainer = trainers.BpeTrainer(special_tokens = ["</s>"], initial_alphabet = alphabet),
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    config = {"tokenizer_class": "LlamaTokenizerFast", "eos_token": "</s>", "pad_token": "</s>"}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size = tokenizer.get_vocab_size(),
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
        )
    ).save_pretrained(tmp_path)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            # Keeps an Apple Silicon host off the MLX backend, as in the test above.
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _BYTE_LEVEL_PROBE, str(tmp_path), text],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe["decoded"] == text


_ADD_NEW_TOKENS_PROBE = r"""
import json
import unsloth
from unsloth import add_new_tokens
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

vocab = {t: i for i, t in enumerate(["<unk>", "<s>", "</s>", "hello", "world"])}
raw = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
raw.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object = raw, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>")
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = len(vocab), hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = False,
))
add_new_tokens(model, tok, new_tokens = ["<NEW_A>", "<NEW_B>"])
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "exported": unsloth.add_new_tokens is add_new_tokens,
    "tokenizer_len": len(tok),
    "embed_rows": model.get_input_embeddings().weight.shape[0],
    "head_rows": model.get_output_embeddings().weight.shape[0],
    "new_ids": tok.convert_tokens_to_ids(["<NEW_A>", "<NEW_B>"]),
}))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_exports_add_new_tokens():
    """`from unsloth import add_new_tokens` works on the CPU backend as it does on GPU."""
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "UNSLOTH_FORCE_CPU": "1",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
        }
    )
    out = subprocess.run(
        [sys.executable, "-c", _ADD_NEW_TOKENS_PROBE],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    probe = next(
        (json.loads(line[6:]) for line in out.stdout.splitlines() if line.startswith("PROBE ")),
        None,
    )
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    assert probe["exported"]
    assert probe["tokenizer_len"] == 7
    assert probe["embed_rows"] == probe["head_rows"] == 7
    assert probe["new_ids"] == [5, 6]


_AUDIO_PROBE = r"""
import io, sys, wave
import torch

real = torch.ops.load_library

def load(path):
    if "torchcodec" in str(path):
        raise OSError(f"Could not load this library: {path}")
    return real(path)

torch.ops.load_library = load
import unsloth
assert "unsloth._cpu_init" in sys.modules
from datasets import Audio, Dataset

wav = io.BytesIO()
with wave.open(wav, "wb") as out:
    out.setparams((1, 2, 16000, 0, "NONE", ""))
    out.writeframes(bytes(3200))
rows = Dataset.from_dict({"audio": [{"path": "a.wav", "bytes": wav.getvalue()}]})
print("SAMPLES", len(rows.cast_column("audio", Audio())[0]["audio"]["array"]))
"""


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_backend_decodes_audio_when_torchcodec_cannot_load():
    pytest.importorskip("soundfile")
    pytest.importorskip("torchcodec")
    env = {
        **os.environ,
        "UNSLOTH_FORCE_CPU": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_ROOT), os.environ.get("PYTHONPATH")])),
    }
    out = subprocess.run(
        [sys.executable, "-c", _AUDIO_PROBE], capture_output = True, text = True, env = env, timeout = 1200
    )
    assert "SAMPLES 1600" in out.stdout, out.stderr[-3000:]
