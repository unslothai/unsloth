# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio-vs-Core parity harness: tiny random models built offline, one fresh process per arm.

Core arm: what a Core user writes (FastLanguageModel.from_pretrained, get_peft_model, SFTTrainer,
train_on_responses_only, save_pretrained, save_pretrained_merged). Studio arm: the backend's own entry
points (core.training.worker.run_training_process, then core.export.worker.run_export_process), with
the same config dict the /api/train/start route builds. Both arms record the kwargs that reach
from_pretrained / get_peft_model and the label tokens the trainer trains on.

Run as a script: python _studio_core_parity.py <core|studio-train|studio-export> <spec.json> <out.json>
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import inspect
import json
import math
import os
import sys
import traceback
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent.parent

# The ChatML parts Core users pass to train_on_responses_only; every tiny tokenizer renders ChatML.
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] "
    "+ '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]
ROWS = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Name a primary color.", "Red is a primary color."),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("What do bees make?", "Bees make honey from nectar."),
]
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_R = 16
LORA_ALPHA = 16
MAX_SEQ_LENGTH = 256
SEED = 3407

# Tiny random configs: (model_type, config overrides, minimum transformers, needs GPU).
_COMMON = dict(
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    max_position_embeddings = 512,
    tie_word_embeddings = False,
)
CASES = {
    "llama": ("llama", dict(_COMMON)),
    "qwen3": ("qwen3", dict(_COMMON, head_dim = 16)),
    "gemma3_text": (
        "gemma3_text",
        dict(_COMMON, head_dim = 16, sliding_window = 64, layer_types = None),
    ),
    "qwen3_moe": (
        "qwen3_moe",
        dict(
            _COMMON,
            head_dim = 16,
            moe_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
            decoder_sparse_step = 1,
            mlp_only_layers = [],
        ),
    ),
    "falcon_h1": (
        "falcon_h1",
        dict(
            _COMMON,
            head_dim = 16,
            mamba_d_ssm = 64,
            mamba_n_heads = 4,
            mamba_d_head = 16,
            mamba_n_groups = 1,
            mamba_d_state = 16,
            mamba_d_conv = 4,
            mamba_expand = 2,
            mamba_chunk_size = 16,
            projectors_bias = False,
        ),
    ),
    "gpt_oss": (
        "gpt_oss",
        dict(
            _COMMON,
            head_dim = 16,
            num_local_experts = 4,
            num_experts_per_tok = 2,
            sliding_window = 64,
            layer_types = ["sliding_attention", "full_attention"],
        ),
    ),
}


def _json_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if callable(value) and not isinstance(value, type):
        return "<callable>"
    return repr(value)


def build_tokenizer(folder: Path):
    """A byte-level BPE trained in memory: no download, lossless round trip, ChatML specials."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    tokenizer.decoder = decoders.ByteLevel()
    corpus = [f"{q} {a}" for q, a in ROWS] * 4 + ["user assistant system"]
    trainer = trainers.BpeTrainer(
        vocab_size = 400,
        special_tokens = SPECIAL_TOKENS,
        initial_alphabet = pre_tokenizers.ByteLevel.alphabet(),
        show_progress = False,
    )
    tokenizer.train_from_iterator(corpus, trainer = trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        bos_token = None,
        eos_token = "<|im_end|>",
        pad_token = "<|pad|>",
        unk_token = None,
        model_max_length = MAX_SEQ_LENGTH,
    )
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(str(folder))
    # transformers 5 writes "TokenizersBackend", which Studio reads as a 5.x-only checkpoint and
    # tiers onto a sidecar; Hub checkpoints name the class every version loads.
    config_path = folder / "tokenizer_config.json"
    tokenizer_config = json.loads(config_path.read_text(encoding = "utf-8"))
    tokenizer_config["tokenizer_class"] = "PreTrainedTokenizerFast"
    config_path.write_text(json.dumps(tokenizer_config, indent = 2), encoding = "utf-8")
    return fast


def extra_cases() -> dict:
    """STUDIO_PARITY_EXTRA_CONFIGS='{"name": "dir with a tiny config.json"}' adds archs newer than CI's
    transformers (tiny_make.py output); only the config is read, weights are rebuilt here."""
    raw = os.environ.get("STUDIO_PARITY_EXTRA_CONFIGS")
    if not raw:
        return {}
    return {name: str(Path(path).resolve()) for name, path in json.loads(raw).items()}


def case_model_type(name: str) -> str:
    if name in CASES:
        return CASES[name][0]
    with open(Path(extra_cases()[name]) / "config.json", encoding = "utf-8") as f:
        return json.load(f)["model_type"]


def _set_vocab(config, tokenizer) -> None:
    for owner in (config, getattr(config, "text_config", None)):
        if owner is None:
            continue
        for key in ("vocab_size", "unpadded_vocab_size"):
            if getattr(owner, key, None) is not None:
                setattr(owner, key, len(tokenizer))
        owner.pad_token_id = tokenizer.pad_token_id
        owner.eos_token_id = tokenizer.eos_token_id
        owner.bos_token_id = None


def build_case(name: str, folder: Path) -> Path:
    """Saves a tiny random checkpoint (bf16 safetensors + tokenizer) for a case into folder."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    folder.mkdir(parents = True, exist_ok = True)
    tokenizer = build_tokenizer(folder)
    if name in CASES:
        model_type, overrides = CASES[name]
        overrides = {k: v for k, v in overrides.items() if v is not None}
        config = AutoConfig.for_model(model_type, **overrides)
    else:
        config = AutoConfig.from_pretrained(extra_cases()[name])
    _set_vocab(config, tokenizer)
    torch.manual_seed(0)
    try:
        model = AutoModelForCausalLM.from_config(config)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_config(config)
    model = model.to(torch.bfloat16)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.save_pretrained(str(folder), safe_serialization = True)
    return folder


def write_dataset(path: Path) -> Path:
    with open(path, "w", encoding = "utf-8") as f:
        for question, answer in ROWS:
            row = {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
            f.write(json.dumps(row) + "\n")
    return path


# ---------------------------------------------------------------- recording (runs in the arm process)

RECORD = {"from_pretrained": [], "get_peft_model": [], "trained_tokens": None, "losses": []}
_DEPTH = {"value": 0}
_WRAPPED_CLASSES = ("FastLanguageModel", "FastModel", "FastVisionModel", "FastTextModel")


def _signature_defaults(cls, attr) -> dict:
    """Defaults for attr across cls's MRO: the CPU loaders forward **kwargs to FastCPUModel's signature."""
    defaults = {}
    for klass in getattr(cls, "__mro__", (cls,)):
        fn = klass.__dict__.get(attr)
        if fn is None:
            continue
        fn = getattr(fn, "__func__", fn)
        fn = inspect.unwrap(fn)
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            continue
        for p in params:
            if p.default is not inspect.Parameter.empty and p.name not in defaults:
                defaults[p.name] = _json_value(p.default)
    return defaults


def _wrap(cls, attr, record_key, positional_names):
    original = cls.__dict__[attr]
    func = getattr(original, "__func__", original)
    if getattr(func, "_parity_wrapped", False):
        return

    def wrapper(*args, **kwargs):
        outer = _DEPTH["value"] == 0
        _DEPTH["value"] += 1
        try:
            if outer:
                explicit = dict(kwargs)
                for name, value in zip(positional_names, args):
                    explicit.setdefault(name, value)
                RECORD[record_key].append(
                    {
                        "callable": f"{cls.__name__}.{attr}",
                        "kwargs": {
                            k: _json_value(v) for k, v in explicit.items() if k not in ("model",)
                        },
                        "defaults": _signature_defaults(cls, attr),
                    }
                )
            result = func(*args, **kwargs)
            if outer and record_key == "get_peft_model":
                _hook_training(result)
            return result
        finally:
            _DEPTH["value"] -= 1

    wrapper._parity_wrapped = True
    # inspect.unwrap reaches the loader's own signature, so its defaults are still read.
    wrapper.__wrapped__ = func
    setattr(cls, attr, staticmethod(wrapper))


def _wrap_unsloth(module):
    # The public loaders are staticmethods; an inherited one is copied down so each class records itself.
    for name in _WRAPPED_CLASSES:
        cls = getattr(module, name, None)
        if cls is None:
            continue
        for attr, positional in (
            ("from_pretrained", ("model_name",)),
            ("get_peft_model", ("model",)),
        ):
            if not hasattr(cls, attr):
                continue
            if attr not in cls.__dict__:
                setattr(cls, attr, staticmethod(getattr(cls, attr)))
            _wrap(cls, attr, attr, positional)


class _UnslothImportHook(importlib.abc.MetaPathFinder):
    """Wraps the loaders the moment `unsloth` finishes importing, whoever imports it first."""

    def find_spec(
        self,
        fullname,
        path,
        target = None,
    ):
        if fullname != "unsloth":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec(module):
            exec_module(module)
            RECORD["unsloth_file"] = getattr(module, "__file__", None)
            _wrap_unsloth(module)

        spec.loader.exec_module = _exec
        return spec


def _hook_training(model):
    """Counts trained label tokens and losses from the batches the model actually sees."""
    import torch

    if RECORD["trained_tokens"] is None:
        RECORD["trained_tokens"] = []

    def pre_hook(module, args, kwargs):
        if not module.training:
            return
        labels = kwargs.get("labels")
        if labels is None:
            return
        ids = kwargs.get("input_ids")
        if ids is None or not torch.is_tensor(labels):
            return
        # Labels are shifted inside the loss, so a trained position names its own input token.
        mask = labels != -100
        RECORD["trained_tokens"].append(sorted(labels[mask].tolist()))

    model.register_forward_pre_hook(pre_hook, with_kwargs = True)


def _install_trainer_loss_capture():
    from transformers import TrainerCallback

    class _Losses(TrainerCallback):
        def on_log(
            self,
            args,
            state,
            control,
            logs = None,
            **kwargs,
        ):
            if logs and "loss" in logs:
                RECORD["losses"].append(float(logs["loss"]))

    import transformers.trainer as trainer_mod

    original_init = trainer_mod.Trainer.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.add_callback(_Losses())

    trainer_mod.Trainer.__init__ = __init__


# ---------------------------------------------------------------- arms


def _core_arm(spec: dict, out: dict) -> None:
    import unsloth  # noqa: F401  (before transformers / trl, as Core users do)
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    _install_trainer_loss_capture()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = spec["model_dir"],
        max_seq_length = spec["max_seq_length"],
        load_in_4bit = spec["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = LORA_R,
        target_modules = TARGET_MODULES,
        lora_alpha = LORA_ALPHA,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = SEED,
        use_rslora = False,
        loftq_config = None,
    )
    rows = [json.loads(line) for line in open(spec["dataset"], encoding = "utf-8")]
    dataset = Dataset.from_list(
        [{"text": tokenizer.apply_chat_template(r["messages"], tokenize = False)} for r in rows]
    )
    trainer = SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            dataset_text_field = "text",
            max_length = spec["max_seq_length"],
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 1,
            max_steps = 2,
            warmup_steps = 0,
            learning_rate = 2e-4,
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.001,
            lr_scheduler_type = "linear",
            seed = SEED,
            output_dir = spec["core_dir"] + "/trainer",
            report_to = "none",
            save_strategy = "no",
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part = INSTRUCTION_PART, response_part = RESPONSE_PART
    )
    trainer.train()
    lora_dir = spec["core_dir"] + "/lora"
    merged_dir = spec["core_dir"] + "/merged"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    out["lora_dir"] = lora_dir
    try:
        model.save_pretrained_merged(merged_dir, tokenizer, save_method = "merged_16bit")
        out["merged_dir"] = merged_dir
    except Exception as exc:
        # Some backends cannot merge some modes (4-bit on CPU); Studio is held to the same answer.
        out["merged_error"] = f"{type(exc).__name__}: {exc}"


def _drain(q) -> list:
    import queue
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            return events


def _inject_fault(name: str) -> None:
    """Old Studio-only behaviours the harness must catch; each patches a module attribute that the
    worker resolves at call time, so nothing heavy is imported early."""
    if name == "forced_16bit":
        import utils.transformers_version as tv

        # The pre-fix rule: every model on the latest-transformers sidecar loaded 16-bit.
        tv.latest_tier_forces_16bit = lambda *args, **kwargs: True
    elif name == "unmasked_completions":
        import utils.datasets.completion_masking as cm

        # Masking that matches no marker: every prompt token trains.
        cm.apply_completion_masking = lambda trainer, *args, **kwargs: (trainer, False)
    elif name:
        raise ValueError(f"unknown fault {name!r}")


def _studio_train_arm(spec: dict, out: dict) -> None:
    import queue

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from core.training.training import _apply_cache_pins, _build_training_worker_config
    from core.training.provenance import initialize_resource_provenance

    _inject_fault(spec.get("fault"))
    # The request the Train tab sends for a local model and an uploaded chat file, as the route maps it.
    config = _build_training_worker_config(
        {
            "model_name": spec["model_dir"],
            "training_type": "LoRA/QLoRA",
            "hf_token": "",
            "load_in_4bit": spec["load_in_4bit"],
            "max_seq_length": spec["max_seq_length"],
            "local_datasets": [spec["dataset"]],
            "format_type": "auto",
            "num_epochs": 1,
            "max_steps": 2,
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "warmup_steps": 0,
            "random_seed": SEED,
            "packing": False,
            "train_on_completions": True,
            "output_dir": spec.get("output_name", "parity_run"),
        }
    )
    _apply_cache_pins(config)
    initialize_resource_provenance(config)
    events, stops = queue.Queue(), queue.Queue()
    from core.training.worker import run_training_process

    run_training_process(event_queue = events, stop_queue = stops, config = config)
    seen = _drain(events)
    errors = [e for e in seen if e.get("type") == "error"]
    complete = [e for e in seen if e.get("type") == "complete"]
    out["warnings"] = [e.get("message") for e in seen if e.get("type") == "warning"]
    out["studio_losses"] = [
        e["loss"]
        for e in seen
        if e.get("type") == "progress"
        and (e.get("step") or 0) > 0
        and isinstance(e.get("loss"), (int, float))
    ]
    if errors or not complete or not complete[-1].get("output_dir"):
        detail = errors[-1] if errors else (complete[-1] if complete else {"error": "no event"})
        raise RuntimeError(
            f"Studio training failed: {detail.get('error')}\n{detail.get('stack', '')}"
        )
    out["lora_dir"] = complete[-1]["output_dir"]


def _studio_export_arm(spec: dict, out: dict) -> None:
    import queue

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from utils.hardware import get_device

    # The sub-config ExportOrchestrator.load_checkpoint spawns the export worker with.
    config = {
        "checkpoint_path": spec["studio_lora_dir"],
        "base_model": None,
        "adapter_free": False,
        "max_seq_length": spec["max_seq_length"],
        "load_in_4bit": spec["load_in_4bit"],
        "offload_layers": "auto",
        "trust_remote_code": False,
        "approved_remote_code_fingerprint": None,
        "subject": None,
        "hf_token": "",
        "allow_ambient": True,
        "resolved_gpu_ids": None,
        "device_backend": get_device().value,
    }
    merged_dir = spec["studio_dir"] + "/merged"
    lora_dir = spec["studio_dir"] + "/lora_export"
    cmds, resps = queue.Queue(), queue.Queue()
    cmds.put(
        {
            "type": "export",
            "export_type": "merged",
            "save_directory": merged_dir,
            "format_type": "16-bit (FP16)",
            "push_to_hub": False,
        }
    )
    cmds.put({"type": "export", "export_type": "lora", "save_directory": lora_dir})
    cmds.put({"type": "shutdown"})
    from core.export.worker import run_export_process

    run_export_process(cmd_queue = cmds, resp_queue = resps, config = config)
    seen = _drain(resps)
    loaded = [e for e in seen if e.get("type") == "loaded"]
    results = {e["type"]: e for e in seen if e.get("type", "").startswith("export_")}
    errors = [e for e in seen if e.get("type") == "error"]
    if errors or not loaded or not loaded[-1].get("success"):
        detail = errors[-1] if errors else (loaded[-1] if loaded else {})
        raise RuntimeError(
            f"Studio export load failed: {detail.get('error') or detail.get('message')}\n"
            f"{detail.get('stack', '')}"
        )
    for kind, folder in (("merged", merged_dir), ("lora", lora_dir)):
        result = results.get(f"export_{kind}_done") or {}
        if result.get("success"):
            out[f"{kind}_dir"] = result.get("output_path") or folder
        else:
            out[f"{kind}_error"] = f"{result.get('message')}\n{result.get('stack', '')}"


def _load_merged_arm(spec: dict, out: dict) -> None:
    """Plain transformers, no unsloth: the merged folder must load and run on its own."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(spec["merged_dir"], device_map = "cpu")
    with torch.no_grad():
        logits = model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits
    if not torch.isfinite(logits.float()).all():
        raise RuntimeError(f"non-finite logits from {spec['merged_dir']}")
    out["model_class"] = type(model).__name__


ARMS = {
    "core": _core_arm,
    "studio-train": _studio_train_arm,
    "studio-export": _studio_export_arm,
    "load-merged": _load_merged_arm,
}


def main(argv) -> int:
    arm, spec_path, out_path = argv[1], argv[2], argv[3]
    spec = json.loads(Path(spec_path).read_text())
    sys.meta_path.insert(0, _UnslothImportHook())
    out = {"arm": arm, "ok": False}
    try:
        ARMS[arm](spec, out)
        out["ok"] = True
    except BaseException as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit = 30)
    losses = RECORD["losses"] or out.get("studio_losses") or []
    out.update(
        from_pretrained = RECORD["from_pretrained"],
        get_peft_model = RECORD["get_peft_model"],
        trained_tokens = RECORD["trained_tokens"],
        losses = [x if math.isfinite(x) else repr(x) for x in losses],
        unsloth_file = RECORD.get("unsloth_file"),
    )
    try:
        import transformers, peft, torch
        out["versions"] = {
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
        }
        # The sidecar a Studio worker activated, so the merged folder is loaded with the same version.
        out["transformers_root"] = str(Path(transformers.__file__).resolve().parent.parent)
    except Exception:
        pass
    Path(out_path).write_text(json.dumps(out, indent = 1, default = repr))
    sys.stdout.flush()
    sys.stderr.flush()
    # Worker threads (stop pollers, log readers) are daemons; skip interpreter teardown.
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv)
