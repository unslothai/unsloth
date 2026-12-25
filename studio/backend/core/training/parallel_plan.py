# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Picks a Studio training run's multi-GPU layout before anything loads.

`plan(request, host, model)` is pure (host / model facts come in as dicts). Layouts Unsloth's capability table
refuses are refused here, with Unsloth's reason, before any VRAM moves.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import re
import sys
import threading
import time
import types
from typing import Any, Optional

from core.training.offload_default import checkpointing_is_off

__all__ = [
    "MODES",
    "MULTI_PROCESS_MODES",
    "ParallelPlanError",
    "plan",
    "detect_host",
    "model_facts",
    "capabilities",
    "plan_for_request",
]

AUTO, SINGLE, LAYER_SPLIT, CUSTOM = "auto", "single", "layer_split", "custom"
DDP, FSDP2, TP, PP, CP, EP = "ddp", "fsdp2", "tp", "pp", "cp", "ep"
MODES = (AUTO, SINGLE, LAYER_SPLIT, DDP, FSDP2, TP, PP, CP, EP, CUSTOM)
MULTI_PROCESS_MODES = (DDP, FSDP2, TP, PP, CP, EP, CUSTOM)
_AXIS_OF_MODE = {DDP: "dp", FSDP2: "dp", TP: "tp", PP: "pp", CP: "cp", EP: "ep"}
_LABEL = {
    SINGLE: "one GPU",
    LAYER_SPLIT: "layers split across GPUs",
    DDP: "data parallel (DDP)",
    FSDP2: "sharded data parallel (FSDP2)",
    TP: "tensor parallel",
    PP: "pipeline parallel",
    CP: "context parallel",
    EP: "expert parallel",
    CUSTOM: "custom layout",
}
# Same headroom Core's UNSLOTH_PARALLEL=auto keeps.
_FIT_MARGIN = 0.9


class ParallelPlanError(ValueError):
    def __init__(
        self,
        code: str,
        mode: Optional[str],
        message: str,
        alternative: Optional[str] = None,
    ):
        super().__init__(message)
        self.payload = {"code": code, "mode": mode, "message": message, "alternative": alternative}


# --------------------------------------------------------------------------------------------- host


def _package_file(package: str, *parts: str) -> Optional[str]:
    """Found without importing the package (that patches torch)."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        path = os.path.join(root, *parts)
        if os.path.isfile(path):
            return path
    return None


def _core_file(*parts: str) -> Optional[str]:
    return _package_file("unsloth", *parts)


_CORE_MODULES: dict = {}


def _core_module(name: str, package: str = "unsloth"):
    if name in _CORE_MODULES:
        return _CORE_MODULES[name]
    module = None
    file = f"{name}.py"
    path = _core_file(file) if package == "unsloth" else _package_file(package, file)
    if path is not None:
        try:
            spec = importlib.util.spec_from_file_location(f"_studio_unsloth_{name}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = (
                module  # dataclasses resolves the module of its classes by name
            )
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001 -- an unreadable module only narrows what Studio offers
            sys.modules.pop(f"_studio_unsloth_{name}", None)
            module = None
    _CORE_MODULES[name] = module
    return module


def core_axes() -> dict:
    env = _core_module("parallel_env")
    has_env = env is not None
    reserved = getattr(env, "_RESERVED", {}) if has_env else {}
    return {
        DDP: has_env,
        FSDP2: has_env and _core_file("models", "fsdp2_native.py") is not None,
        TP: has_env and _core_file("models", "tp_native.py") is not None,
        PP: has_env and _core_file("models", "pp_native.py") is not None,
        CP: has_env and _core_file("context_parallel.py") is not None,
        EP: has_env and "ep" not in reserved and _core_file("models", "ep_native.py") is not None,
    }


def _distributed_backend(device: str) -> tuple[Optional[str], Optional[str]]:
    if sys.platform == "win32":
        return None, (
            "Windows has no NCCL, so multi-process training (DDP, FSDP2, tensor / pipeline / context / expert "
            "parallel) runs on Linux only. On Windows, Layer split trains one model across several GPUs."
        )
    if sys.platform == "darwin":
        return None, "Apple Silicon trains on one device."
    if device not in ("cuda", "rocm"):
        return (
            None,
            f"Multi-process training needs NVIDIA or AMD GPUs (this host trains on {device}).",
        )
    try:
        import torch.distributed as dist
        if not dist.is_available() or not dist.is_nccl_available():
            return None, (
                "This PyTorch build has no NCCL / RCCL, which multi-process training needs. "
                "Layer split still trains one model across several GPUs."
            )
    except Exception as exc:  # noqa: BLE001
        return None, f"torch.distributed is unavailable ({exc})."
    return ("rccl" if device == "rocm" else "nccl"), None


def _gpu_rows() -> list:
    from utils.hardware import hardware as hw

    rows = []
    try:
        utilization = hw.get_visible_gpu_utilization()
    except Exception:  # noqa: BLE001
        utilization = {}
    names: list = []
    devices = utilization.get("devices", []) or []
    if any(not d.get("name") for d in devices):
        try:
            from utils.hardware import nvidia

            # nvidia-smi: no CUDA context in the server.
            names = [row[3] if row else None for row in (nvidia.get_cuda_device_info() or [])]
        except Exception:  # noqa: BLE001
            names = []
    try:
        # ROCm cards torch has no kernels for, dropped as the legacy auto selection does.
        uncovered = (
            set(hw.rocm_gpu_ids_without_torch_kernels()) if getattr(hw, "IS_ROCM", False) else set()
        )
    except Exception:  # noqa: BLE001
        uncovered = set()
    try:
        from utils.hardware import nvidia
        capabilities = {} if getattr(hw, "IS_ROCM", False) else nvidia.get_compute_capabilities()
    except Exception:  # noqa: BLE001
        capabilities = {}
    for ordinal, device in enumerate(devices):
        total = device.get("vram_total_gb")
        used = device.get("vram_used_gb")
        if device.get("index") is None or total is None or device["index"] in uncovered:
            continue
        visible = device.get("visible_ordinal")
        visible = ordinal if visible is None else visible
        index = int(device["index"])
        rows.append(
            {
                "index": index,
                "name": device.get("name")
                or device.get("gpu_name")
                or (names[visible] if 0 <= visible < len(names) else None)
                or "GPU",
                "total_gb": round(float(total), 2),
                "free_gb": round(max(float(total) - float(used or 0.0), 0.0), 2),
                "sm": (capabilities.get(index) or (None,))[0],
            }
        )
    return rows


_HOST_CACHE: dict = {"at": 0.0, "value": None}
_HOST_LOCK = threading.Lock()


def detect_host(max_age_s: float = 5.0) -> dict:
    with _HOST_LOCK:
        cached = _HOST_CACHE["value"]
        if cached is not None and time.monotonic() - _HOST_CACHE["at"] < max_age_s:
            return cached
    from utils.hardware import hardware as hw

    device_type = hw.get_device()
    device = getattr(device_type, "value", str(device_type)).lower()
    if device == "cuda" and getattr(hw, "IS_ROCM", False):
        device = "rocm"
    backend, reason = _distributed_backend(device)
    gpus = _gpu_rows() if device in ("cuda", "rocm", "xpu") else []
    host = {
        "platform": {"win32": "windows", "darwin": "darwin"}.get(sys.platform, "linux"),
        "device": device,
        "distributed_backend": backend,
        "multi_process_reason": reason,
        "gpus": gpus,
        "core": core_axes(),
        # False on a UUID / MIG mask: /start refuses a plan that pins a subset of it.
        "pins_gpu_ids": _mask_takes_gpu_ids(),
        "transformers": _transformers_version(),
        "torch": _torch_version(),
        "host_available_gb": _host_available_gb(),
        "bnb_steps_cpu": _bnb_steps_cpu(),
    }
    with _HOST_LOCK:
        _HOST_CACHE.update(at = time.monotonic(), value = host)
    return host


def _mask_takes_gpu_ids() -> bool:
    try:
        from utils.hardware import hardware as hw
        return bool(hw._get_parent_visible_gpu_spec().get("supports_explicit_gpu_ids", True))
    except Exception:  # noqa: BLE001 -- the same default as the /start check
        return True


def _host_available_gb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.virtual_memory().available / (1024**3), 2)
    except Exception:  # noqa: BLE001 -- unknown host RAM keeps a streamed DDP run off
        return None


def _torch_version() -> tuple:
    torch = sys.modules.get("torch")
    try:
        major, minor = str(torch.__version__).split("+")[0].split(".")[:2]
        return (int(major), int(minor))
    except Exception:  # noqa: BLE001
        return (0, 0)


def _bnb_steps_cpu() -> bool:
    """bitsandbytes 0.50+ steps 8-bit Adam on CPU tensors (Core's fsdp2_bnb_optim.bnb_steps_cpu_tensors)."""
    try:
        from importlib.metadata import version
        major, minor = version("bitsandbytes").split(".")[:2]
        return (int(major), int("".join(ch for ch in minor if ch.isdigit()) or 0)) >= (0, 50)
    except Exception:  # noqa: BLE001
        return False


def _transformers_version() -> tuple:
    try:
        from importlib.metadata import version
        major, minor = version("transformers").split(".")[:2]
        return (int(major), int("".join(ch for ch in minor if ch.isdigit()) or 0))
    except Exception:  # noqa: BLE001
        return (0, 0)


def _sm(gpus: list) -> Optional[int]:
    majors = [g.get("sm") for g in gpus if g.get("sm") is not None]
    return min(majors) if majors else None


# -------------------------------------------------------------------------------------------- model


def _is_moe(config) -> bool:
    for owner in (config, getattr(config, "text_config", None)):
        if owner is None:
            continue
        for key in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            value = getattr(owner, key, None)
            if isinstance(value, int) and value > 1:
                return True
    return False


def model_facts(
    model_name: str,
    *,
    hf_token: Optional[str] = None,
    training_type: str = "LoRA/QLoRA",
    load_in_4bit: bool = True,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    lora_rank: int = 16,
    target_modules: Optional[list] = None,
    gradient_checkpointing: str = "unsloth",
    optimizer: str = "adamw_8bit",
    gguf_file: Optional[str] = None,
) -> dict:
    from utils.hardware import hardware as hw

    if gguf_file:
        return _gguf_facts(
            gguf_file, batch_size, max_seq_length, lora_rank, optimizer, gradient_checkpointing
        )
    facts: dict = {
        "required_gb": None,
        "per_gpu_gb": {},
        "is_moe": False,
        "family": "",
        "multimodal": False,
        "hybrid": False,
        "windowed": False,
        "mode": "full"
        if training_type == "Full Finetuning"
        else ("qlora" if load_in_4bit else "lora"),
        "trainer": "sft",
        "expert_gb": None,
        "prequantized": False,
        "quant_method": None,
        "adapter": False,
        "safetensors": None,
        "weights_gb": None,
    }
    try:
        required_gb, meta = hw.estimate_required_model_memory_gb(
            model_name,
            hf_token = hf_token,
            training_type = training_type,
            load_in_4bit = load_in_4bit,
            batch_size = batch_size,
            max_seq_length = max_seq_length,
            lora_rank = lora_rank,
            target_modules = target_modules,
            gradient_checkpointing = gradient_checkpointing,
            optimizer = optimizer,
        )
    except Exception:  # noqa: BLE001 -- an unestimable model plans without a size
        required_gb, meta = None, {}
    facts["required_gb"] = None if required_gb is None else round(float(required_gb), 2)
    weights_gb = (meta.get("vram_breakdown") or {}).get("model_weights_gb")
    if isinstance(weights_gb, (int, float)) and weights_gb > 0:
        facts["weights_gb"] = float(weights_gb)
    for key, value in (meta.get("vram_breakdown") or {}).items():
        if key.startswith("min_per_gpu_") and value is not None:
            facts["per_gpu_gb"][int(key.rsplit("_", 1)[1])] = float(value)
    try:
        estimate_model = hw._resolve_model_identifier_for_gpu_estimate(
            model_name, hf_token = hf_token
        )
        facts["adapter"] = estimate_model != model_name and _is_lora(model_name, hf_token)
        config = hw._load_config_for_gpu_estimate(estimate_model, hf_token = hf_token)
    except Exception:  # noqa: BLE001
        config = None
    if config is not None:
        facts["is_moe"] = _is_moe(config)
        facts["family"] = str(getattr(config, "model_type", "") or "")
        facts["multimodal"] = getattr(config, "vision_config", None) is not None
        facts.update(_config_traits(config))
        # The estimate reads the raw config.json as a namespace: a multimodal MoE keeps its counts in text_config.
        text = (
            config.get_text_config()
            if callable(getattr(config, "get_text_config", None))
            else getattr(config, "text_config", None) or config
        )
        experts = next(
            (
                getattr(text, key)
                for key in (
                    "num_local_experts",
                    "num_experts",
                    "n_routed_experts",
                    "moe_num_experts",
                )
                if isinstance(getattr(text, key, None), int) and getattr(text, key)
            ),
            None,
        )
        if isinstance(experts, int):
            facts["num_experts"] = experts
        facts["quant_method"] = _quant_method(config)
        facts["prequantized"] = facts["quant_method"] is not None
        if facts["is_moe"]:
            facts["expert_gb"] = _routed_expert_gb(
                config, facts["mode"] == "qlora" or facts["quant_method"] == "bitsandbytes"
            )
            facts["safetensors"] = _has_safetensors(estimate_model, hf_token)
    return facts


def _has_safetensors(model_name: str, hf_token: Optional[str]) -> bool:
    """Whether the checkpoint ships safetensors: expert parallel's sharded load reads nothing else
    (models/tp_native.py _checkpoint_files) and otherwise loads the whole model on every rank."""
    if os.path.isdir(model_name):
        try:
            return any(
                f.endswith(".safetensors") and not f.startswith("adapter_model")
                for f in os.listdir(model_name)
            )
        except OSError:
            return False
    try:
        from huggingface_hub import try_to_load_from_cache
        for f in ("model.safetensors.index.json", "model.safetensors"):
            if isinstance(try_to_load_from_cache(model_name, f), str):
                return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from utils.utils import hf_env_offline

        if hf_env_offline():
            return False
        from huggingface_hub import model_info
        from hub.utils.hf_tokens import call_hub_with_anonymous_retry

        info = call_hub_with_anonymous_retry(model_info, hf_token, model_name)
        return any(
            str(getattr(s, "rfilename", "")).endswith(".safetensors")
            and not str(getattr(s, "rfilename", "")).startswith("adapter_model")
            for s in getattr(info, "siblings", None) or []
        )
    except Exception:  # noqa: BLE001 -- unknown keeps Automatic off expert parallel
        return False


def _is_lora(model_name: str, hf_token: Optional[str]) -> bool:
    try:
        from utils.models.model_config import ModelConfig
        config = ModelConfig.from_identifier(model_name, hf_token = hf_token)
        return bool(config and config.is_lora)
    except Exception:  # noqa: BLE001 -- unknown counts as an adapter: Automatic keeps off expert parallel
        return True


def _quant_method(config) -> Optional[str]:
    qc = getattr(config, "quantization_config", None)
    if qc is None:
        return None
    method = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
    method = getattr(method, "value", method)
    return str(method).lower() if method else "unknown"


def _routed_expert_gb(config, four_bit: bool) -> Optional[float]:
    """Routed expert weight GB (4-bit size on a 4-bit load, no router), so the ep saving is never overstated."""
    try:
        from utils.hardware import vram_estimation as ve

        arch = ve.extract_arch_config(config)
        if arch is None or not arch.num_experts or arch.num_experts < 2:
            return None
        moe_layers = max(arch.num_hidden_layers - arch.num_dense_layers, 0)
        elements = arch.hidden_size * ve._get_mlp_size(arch) * 3 * arch.num_experts * moe_layers
        per_element = 2 / arch.quant_4bit_factor if four_bit else 2
        return round(elements * per_element / (1024**3), 3) if elements > 0 else None
    except Exception:  # noqa: BLE001 -- no figure keeps Automatic off expert parallel
        return None


# F32 / F16 / BF16: the packed load casts them to the load dtype (Core's _UNPACKED_TYPES).
_GGUF_UNPACKED_TYPES = frozenset({0, 1, 30})
_GGUF_BLOCK = re.compile(r"blk\.\d+\.")
_GGUF_EXPERTS = re.compile(r"blk\.\d+\.ffn_(?:gate|up|down|gate_up)_exps\.")
_GGUF_LORA_LINEAR = re.compile(
    r"blk\.\d+\.(?:attn_(?:q|k|v|output|q_a|q_b|kv|output_a|output_b|compressor_kv|compressor_gate|qkv|gate|qkv_gate)|ssm_out|ffn_(?:gate|up|down|gate_up)(?:_exps|_shexp)?)\.weight$"
)
_GGUF_GATE_EXPS = re.compile(r"(blk\.\d+\.)ffn_gate_exps\.weight$")
_GGUF_SIZES: dict = {}


def _gguf_dense_blocks(tensors: dict) -> set:
    """Block tensors the packed load makes dense (Core's gguf_layer_bytes): gate / up expert stacks of differing
    types (merged into one gate_up_proj) and 2-D weights with a folded F32 `.scale`."""
    dense = set()
    for name, (elements, _n_bytes, ggml_type, _rank) in tensors.items():
        if name.endswith(".ffn_gate_exps.weight"):
            up = tensors.get(name.replace(".ffn_gate_exps.", ".ffn_up_exps."))
            if (
                up is not None
                and up[2] != ggml_type
                and not {up[2], ggml_type} <= _GGUF_UNPACKED_TYPES
            ):
                dense |= {name, name.replace(".ffn_gate_exps.", ".ffn_up_exps.")}
        elif name.endswith(".scale") and ggml_type == 0 and elements == 1:
            weight = tensors.get(name[: -len(".scale")] + ".weight")
            if weight is not None and weight[3] == 2:
                dense.add(name[: -len(".scale")] + ".weight")
    return dense


# Core's GGUF_ARCH_LOAD_HOOKS tables: left in the GGUF and bound to a FrozenTableStore (host RAM / disk / GPU).
_GGUF_FROZEN_TABLES = {
    "deepseek41": ("per_layer_token_embd.weight",),
    "qwen4exp": ("per_layer_token_embd.weight",),
}
# Auto's on-GPU size threshold; mirrors unsloth_zoo's frozen_table_store._SMALL_TABLE_BYTES.
_SMALL_TABLE_BYTES = 256 << 20


def _frozen_table_mode() -> str:
    return os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()


def _gguf_table_slices(architecture: Optional[str], path: str, n_bytes: int) -> list:
    """Packed bytes of each FrozenTableStore the load binds: DeepSeek-V4.1 binds one per engram layer's rows."""
    if architecture != "deepseek41":
        return [n_bytes]
    from utils.models.gguf_metadata import read_gguf_ints

    prefix = "deepseek41.ple."
    kv = read_gguf_ints(
        path, [prefix + k for k in ("layers", "ngram_size", "heads_per_ngram", "head_vocab_sizes")]
    )
    try:
        layers, sizes = len(kv[prefix + "layers"]), kv[prefix + "head_vocab_sizes"]
        per_layer = (kv[prefix + "ngram_size"] - 1) * kv[prefix + "heads_per_ngram"]
    except (KeyError, TypeError):
        return [n_bytes]
    total = sum(sizes)
    if not layers or per_layer <= 0 or len(sizes) != per_layer * layers or not total:
        return [n_bytes]
    return [
        n_bytes * sum(sizes[i * per_layer : (i + 1) * per_layer]) // total for i in range(layers)
    ]


def _gguf_table_gpu_bytes(architecture: Optional[str], path: str, tensors: dict) -> dict:
    """{table tensor: packed bytes its stores put on the GPU}. Auto's under-5%-of-free-VRAM rule is unknowable
    here, so such a store counts as off the GPU, as in Studio's HF estimate."""
    mode = _frozen_table_mode()
    placement = {}
    for name in _GGUF_FROZEN_TABLES.get(architecture or "", ()):
        if name in tensors:
            slices = _gguf_table_slices(architecture, path, tensors[name][1])
            placement[name] = sum(
                b for b in slices if mode == "gpu" or (mode == "auto" and b <= _SMALL_TABLE_BYTES)
            )
    return placement


def gguf_packed_sizes(gguf_file: str) -> Optional[dict]:
    """Bytes a gguf_packed load holds, from the header of every shard, by Core's gguf_layer_bytes rule:
    quantized block tensors stay packed, the rest (embeddings, lm_head, F32 / F16 / BF16) costs at least 16 bit.
    A frozen n-gram / engram table costs its packed bytes on the GPU, nothing when the store keeps it off the GPU,
    and is not counted as model parameters."""
    from pathlib import Path

    from utils.models.model_config import colocated_split_shards

    shards, complete = colocated_split_shards(Path(gguf_file))
    if not complete or not shards:
        return None
    try:
        key = (
            tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in shards),
            _frozen_table_mode(),
        )
    except OSError:
        return None
    if key in _GGUF_SIZES:
        return _GGUF_SIZES[key]
    sizes: Optional[dict] = {
        "held_bytes": 0,
        "elements": 0,
        "is_moe": False,
        "vocab": 0,
        "lora_in_out": 0,
        "architecture": None,
        "experts": None,
        "expert_bytes": 0,
    }
    try:
        from gguf.constants import GGML_QUANT_SIZES

        from hub.utils.gguf_header_delta import _MAX_HEADER_BYTES, _layout_of_local

        # Not gguf.GGUFReader: it decodes every tokenizer KV (~7 s on an 8B).
        tensors = {}
        dims_of = {}
        for shard in shards:
            for raw_name, dims, ggml_type, _offset in _layout_of_local(
                shard, _MAX_HEADER_BYTES
            ).tensors:
                elements = 1
                for dim in dims:
                    elements *= int(dim)
                block, type_size = GGML_QUANT_SIZES[ggml_type]
                dims_of[raw_name.decode("utf-8", "replace")] = tuple(dims)
                tensors[raw_name.decode("utf-8", "replace")] = (
                    elements,
                    elements // block * type_size,
                    ggml_type,
                    len(dims),
                )
        dense = _gguf_dense_blocks(tensors)
        from utils.models.gguf_metadata import read_gguf_architecture

        sizes["architecture"] = read_gguf_architecture(str(shards[0]))
        tables = _gguf_table_gpu_bytes(sizes["architecture"], str(shards[0]), tensors)
        stacks = set()
        for name, (elements, n_bytes, ggml_type, _rank) in tensors.items():
            if name in tables:
                sizes["held_bytes"] += tables[name]
                continue
            packed = (
                _GGUF_BLOCK.match(name)
                and ggml_type not in _GGUF_UNPACKED_TYPES
                and name not in dense
            )
            held = n_bytes if packed else max(n_bytes, elements * 2)
            sizes["held_bytes"] += held
            sizes["elements"] += elements
            if name.endswith("_exps.weight") and len(dims_of[name]) == 3:
                stacks.add(int(dims_of[name][2]))
                sizes["expert_bytes"] += held
            sizes["is_moe"] = sizes["is_moe"] or bool(_GGUF_EXPERTS.match(name))
            if name == "token_embd.weight" and dims_of.get(name):
                sizes["vocab"] = int(dims_of[name][-1])
            elif _GGUF_LORA_LINEAR.match(name) and len(dims_of.get(name, ())) in (2, 3):
                dims = dims_of[name]
                sizes["lora_in_out"] += (int(dims[2]) if len(dims) == 3 else 1) * (
                    int(dims[0]) + int(dims[1])
                )
        if len(stacks) == 1:
            sizes["experts"] = stacks.pop()
        # The loader concatenates ffn_gate_exps and ffn_up_exps into one gate_up_proj: one adapter input, not two.
        for name in tensors:
            # The loader splits a fused attn_qkv_gate into in_proj_qkv and in_proj_z: two adapter inputs.
            if name.endswith(".attn_qkv_gate.weight") and len(dims_of.get(name, ())) == 2:
                sizes["lora_in_out"] += int(dims_of[name][0])
            gate = _GGUF_GATE_EXPS.match(name)
            up = gate and f"{gate.group(1)}ffn_up_exps.weight"
            if gate and len(dims_of.get(name, ())) == 3 and len(dims_of.get(up, ())) == 3:
                sizes["lora_in_out"] -= int(dims_of[name][2]) * int(dims_of[name][0])
    except Exception:  # noqa: BLE001 -- unreadable header or unknown quant type: plan without a size
        sizes = None
    if sizes is not None and not sizes["elements"]:
        sizes = None
    _GGUF_SIZES[key] = sizes
    return sizes


def gguf_required_gb(
    gguf_file: str,
    batch_size: int,
    max_seq_length: int,
    lora_rank: int = 16,
    optimizer: str = "adamw_8bit",
    gradient_checkpointing: Any = "unsloth",
) -> Optional[float]:
    """GiB a GGUF LoRA run needs on the card, from the file's own header; None when it cannot be read."""
    return _gguf_facts(
        gguf_file, batch_size, max_seq_length, lora_rank, optimizer, gradient_checkpointing
    )["required_gb"]


@functools.lru_cache(maxsize = 1)
def _zoo_training_reserve():
    """unsloth_zoo's reserve estimate, as offload_layers = "auto" plans with, so the GGUF price matches the planner."""
    alone = (
        getattr(_core_module("block_swap", "unsloth_zoo"), "estimate_training_reserve_bytes", None),
        getattr(_core_module("device_map_planner", "unsloth_zoo"), "_lora_training_bytes", None),
    )
    if all(alone):
        return alone
    # A zoo whose files do not load on their own: import it.
    previous = os.environ.get("UNSLOTH_IS_PRESENT")
    os.environ["UNSLOTH_IS_PRESENT"] = "1"
    try:
        from unsloth_zoo.block_swap import estimate_training_reserve_bytes
        from unsloth_zoo.device_map_planner import _lora_training_bytes
    except Exception:  # noqa: BLE001
        return None
    finally:
        if previous is None:
            os.environ.pop("UNSLOTH_IS_PRESENT", None)
        else:
            os.environ["UNSLOTH_IS_PRESENT"] = previous
    return estimate_training_reserve_bytes, _lora_training_bytes


def _gguf_reserve_bytes(
    gguf_file: str,
    sizes: dict,
    batch_size: int,
    max_seq_length: int,
    lora_rank: int = 16,
    optimizer: str = "adamw_8bit",
    gradient_checkpointing: Any = "unsloth",
):
    zoo = _zoo_training_reserve()
    if zoo is None:
        return None
    estimate, lora_bytes = zoo
    from utils.models.gguf_metadata import _parse_gguf_arch_uints

    dims = (
        _parse_gguf_arch_uints(
            gguf_file,
            frozenset(
                {
                    "embedding_length",
                    "attention.head_count",
                    "attention.key_length",
                    "hyper_connection.count",
                    "hyper_connection.sinkhorn_iterations",
                    "hyper_connection.low_rank",
                    "block_count",
                }
            ),
        )
        or {}
    )
    hidden = dims.get("embedding_length")
    if not hidden:
        return None
    config = types.SimpleNamespace(
        hidden_size = hidden,
        vocab_size = sizes.get("vocab") or 0,
        num_attention_heads = dims.get("attention.head_count") or 0,
        head_dim = dims.get("attention.key_length"),
        # As the packed loader sets them, so the zoo's residual_streams sees the hyper-connection streams.
        hc_count = dims.get("hyper_connection.count"),
        hc_mult = dims.get("hyper_connection.count"),
        hc_sinkhorn_iters = dims.get("hyper_connection.sinkhorn_iterations"),
        hc_lowrank = dims.get("hyper_connection.low_rank"),
    )
    params = lora_rank * sizes.get("lora_in_out", 0)
    # 32-bit AdamW: fp32 weight + grad + two fp32 moments + the foreach temp (unsloth's _optimizer_state_bytes_per_param).
    extra = lora_bytes(params) if "8bit" in str(optimizer or "adamw_8bit").lower() else params * 20
    if checkpointing_is_off(gradient_checkpointing):
        # Every layer keeps its activations: 34 B per token x hidden per layer at 16 bit (flash attention, no s^2 term).
        extra += (
            int(batch_size) * int(max_seq_length) * hidden * 34 * int(dims.get("block_count") or 0)
        )
    try:
        # No GPU picked yet: price sm80+ attention; a zoo predating that term raises TypeError, caught below.
        return estimate(config, max_seq_length, batch_size, extra_bytes = extra, flash_attention = True)
    except TypeError:
        return estimate(config, max_seq_length, batch_size, extra_bytes = extra)


def _gguf_facts(
    gguf_file: str,
    batch_size: int,
    max_seq_length: int,
    lora_rank: int = 16,
    optimizer: str = "adamw_8bit",
    gradient_checkpointing: Any = "unsloth",
) -> dict:
    facts: dict = {
        "required_gb": None,
        "per_gpu_gb": {},  # FSDP2 keeps packed blocks replicated, so no sharded figure
        "is_moe": False,
        "family": "",
        "multimodal": False,
        "hybrid": False,
        "windowed": False,
        "mode": "lora",
        "trainer": "sft",
        "expert_gb": None,
        "prequantized": False,
        "quant_method": None,
        "adapter": False,
        "safetensors": False,
    }
    sizes = gguf_packed_sizes(gguf_file)
    if sizes is None:
        return facts
    facts["is_moe"] = sizes["is_moe"]
    # Core's own table: the packed MoE files expert parallel is proven on, and the family each loads as.
    family = getattr(_core_module("parallel_auto"), "_EP_AUTO_GGUF", {}).get(
        sizes.get("architecture")
    )
    if family and sizes.get("experts"):
        facts.update(
            family = family,
            num_experts = sizes["experts"],
            expert_gb = round(sizes["expert_bytes"] / 1024**3, 3),
            gguf = True,
        )
    reserve = _gguf_reserve_bytes(
        gguf_file,
        sizes,
        batch_size,
        max_seq_length,
        int(lora_rank or 16),
        optimizer,
        gradient_checkpointing,
    )
    if reserve is None:
        dense = sizes["elements"] * 2
        reserve = dense * 0.04 + dense * 0.15 * (batch_size / 4) * (max_seq_length / 2048)
    from utils.hardware.vram_estimation import CUDA_OVERHEAD_BYTES

    facts["required_gb"] = round((sizes["held_bytes"] + reserve + CUDA_OVERHEAD_BYTES) / 1024**3, 2)
    return facts


def _config_traits(config) -> dict:
    """Core's own model traits (family, hybrid, multimodal, windowed) from a config, so its refusals apply."""
    caps = _core_module("parallel_capabilities")
    traits = getattr(caps, "_model_traits", None)
    if traits is None:
        return {}
    try:
        family, hybrid, multimodal, windowed = traits(types.SimpleNamespace(config = config))
    except Exception:  # noqa: BLE001
        return {}
    return {
        "family": str(family or ""),
        "hybrid": bool(hybrid),
        "multimodal": bool(multimodal),
        "windowed": bool(windowed),
    }


# --------------------------------------------------------------------------------------------- plan

_SINGLE_PROCESS_FEATURES = (
    ("is_embedding", "embedding models"),
    ("is_decision", "decision models"),
    ("batch_members", "batched multi-LoRA runs"),
    ("drafter", "drafter training"),
    ("is_dataset_audio", "audio datasets"),
)


def _single_process_feature(request: dict) -> Optional[str]:
    for key, label in _SINGLE_PROCESS_FEATURES:
        if request.get(key):
            return label
    return None


_OFFLOAD_LABEL = "Offload layers (block swap)"
# The axis each mode cuts the model along (_offload_refusal); the other modes stream as one process does.
_OFFLOAD_AXIS_OF_MODE = {FSDP2: "fsdp", TP: "tp", PP: "pp", CP: "cp", EP: "ep"}


def _offload_layers(request: dict):
    """The run's offload_layers ("auto" or a layer count), None when off."""
    offload = request.get("offload_layers")
    if offload in (None, 0, "0", "", False):
        return None
    if isinstance(offload, str) and offload.strip().isdigit():
        return int(offload.strip())
    return offload


def _offload_resolves_off(request: dict, host: dict, model: dict) -> bool:
    """True when the run trains without Offload layers, unset included where offload_default resolves to 0."""
    offload = request.get("offload_layers")
    if offload is not None:
        return _offload_layers(request) is None
    return bool(
        model.get("mode") == "full"
        or checkpointing_is_off(request.get("gradient_checkpointing", "unsloth"))
        or request.get("is_dataset_audio")
        or request.get("is_decision")
        or request.get("is_embedding")
        or request.get("batch_members")
        # Auto block swap needs a discrete NVIDIA card; ROCm and XPU default to off.
        or host.get("device") != "cuda"
    )


def _core_offload_axes() -> list:
    """Every axis the installed Core streams layers under (parallel_capabilities.SWAP_AXES); DDP alone before it."""
    swaps = getattr(_core_module("parallel_capabilities"), "SWAP_AXES", None) or ("dp",)
    return sorted("fsdp" if axis == "fsdp2" else axis for axis in swaps)


def _zoo_keeps_shards() -> bool:
    """Core refuses offload layers under tensor parallel with an unsloth_zoo before block_swap._KeepShards."""
    return _zoo_source_has("class _KeepShards", "block_swap.py")


def offload_axes() -> list:
    """The axes of a layout this install can train with offload layers."""
    return [a for a in _core_offload_axes() if a != "tp" or _zoo_keeps_shards()]


def _offload_refusal(mode: str, sizes: Optional[dict] = None) -> Optional[str]:
    """Why `mode` cannot stream layers from host RAM with the installed Core and unsloth_zoo, else None."""
    if mode == CUSTOM and sizes is not None:
        used = {a for a in ("tp", "pp", "cp", "ep") if int(sizes.get(a) or 1) > 1}
        used |= {"fsdp"} if sizes.get("fsdp") else set()
    else:
        used = {_OFFLOAD_AXIS_OF_MODE.get(mode)} - {None}
    if used <= set(offload_axes()):
        return None
    if used <= set(_core_offload_axes()):
        return (
            f"{_OFFLOAD_LABEL} under tensor parallel needs a newer unsloth_zoo: run `pip install --upgrade "
            "unsloth_zoo`, or use DDP."
        )
    return f"{_OFFLOAD_LABEL} trains in one process or with DDP; use One GPU, Layer split or DDP."


_BARE_FLAGS = ("fsdp", "fsdp2")


def _normalize_spec(raw: Optional[str]) -> str:
    """A bare switch ("fsdp,cp=2") reads as fsdp=1; Core takes only key=value parts. A bare size ("tp") stays
    as written, so Core refuses it instead of it meaning 1."""
    parts = [p.strip() for p in str(raw or "").replace(";", ",").split(",")]
    return ",".join(f"{p}=1" if p.lower() in _BARE_FLAGS else p for p in parts if p)


def _ep_size(
    world: int,
    experts: Optional[int] = None,
    min_per_rank: int = 2,
) -> int:
    """Largest ep dividing the world and the expert count with >= `min_per_rank` experts per rank; else the
    world. Below Core's floor (models/tp_native.py min_local_experts) ranks hold zero padding experts."""
    if not isinstance(experts, int) or isinstance(experts, bool) or experts < 2:
        return world
    sizes = [
        ep
        for ep in range(2, world + 1)
        if world % ep == 0 and experts % ep == 0 and experts // ep >= max(int(min_per_rank), 1)
    ]
    return max(sizes) if sizes else world


_ONE_EXPERT_SHARD_ENV = "UNSLOTH_EP_ONE_EXPERT_SHARD"


def _zoo_source_has(text: str, *parts: str) -> bool:
    """Whether a file of the installed unsloth_zoo contains `text`, read without importing it."""
    try:
        spec = importlib.util.find_spec("unsloth_zoo")
        origin = spec.origin if spec is not None else None
    except (ImportError, ValueError):
        origin = None
    if not origin:
        return False
    try:
        with open(os.path.join(os.path.dirname(origin), *parts), encoding = "utf-8") as f:
            return text in f.read()
    except OSError:
        return False


def _zoo_one_expert_shards() -> bool:
    return _zoo_source_has("def _is_one_expert_stack(", "temporary_patches", "moe_utils.py")


def _ep_min_per_rank(model: dict, request: dict) -> int:
    """Core's experts per rank floor: 2 for 4-bit / prequantized stacks, the kill switch or an older zoo, else 1."""
    four_bit = (
        model.get("mode") == "qlora"
        or bool(model.get("prequantized"))
        or (
            model.get("mode") != "full"
            and "bnb-4bit" in str(request.get("model_name") or "").lower()
        )
    )
    if four_bit:
        return 2
    if os.environ.get(_ONE_EXPERT_SHARD_ENV, "1").strip().lower() in _FALSY:
        return 2
    return 1 if _zoo_one_expert_shards() else 2


def _spec_for(
    mode: str,
    world: int,
    custom: Optional[str],
    experts: Optional[int] = None,
    min_per_rank: int = 2,
) -> str:
    if mode == DDP:
        return f"dp={world}"
    if mode == FSDP2:
        return f"dp={world},fsdp=1"
    if mode == EP:
        return f"ep={_ep_size(world, experts, min_per_rank)}"
    if mode in (TP, PP, CP):
        return f"{_AXIS_OF_MODE[mode]}={world}"
    return _normalize_spec(custom)


def _spec_example(world: int) -> str:
    """dp over every GPU: a hint every run accepts (a tp axis is refused for some models)."""
    return f"dp={max(world, 1)}"


def _parse_spec(raw: str, world: int) -> dict:
    env = _core_module("parallel_env")
    if env is None:
        raise ParallelPlanError(
            "parallel_mode_unavailable", CUSTOM, "This Unsloth version has no parallel launcher."
        )
    if not raw:
        raise ParallelPlanError(
            "parallel_bad_spec",
            CUSTOM,
            f'Custom layout needs a layout such as "{_spec_example(world)}".',
        )
    ep_requested = any(
        part.split("=", 1)[0].strip().lower() in ("ep", "ep_size")
        for part in raw.replace(";", ",").split(",")
    )
    raw = _normalize_spec(raw)
    try:
        spec = env.parse_parallel_spec(raw, source = "parallel_spec")
    except ValueError as exc:
        code = "parallel_mode_unavailable" if ep_requested else "parallel_bad_spec"
        raise ParallelPlanError(code, CUSTOM, str(exc)) from None
    if spec.get("auto"):
        raise ParallelPlanError(
            "parallel_bad_spec", CUSTOM, 'Use parallel_mode "auto" instead of the spec "auto".'
        )
    if not spec:
        raise ParallelPlanError(
            "parallel_bad_spec",
            CUSTOM,
            f'Custom layout needs a layout such as "{_spec_example(world)}".',
        )
    sizes = {k: int(spec.get(k, 1)) for k in ("tp", "pp", "cp")}
    sizes["ep"] = int(spec.get("ep", 1)) if not isinstance(spec.get("ep"), bool) else 1
    model_ranks = sizes["tp"] * sizes["pp"] * sizes["cp"]
    if world % model_ranks:
        raise ParallelPlanError(
            "parallel_world_mismatch",
            CUSTOM,
            f"The layout {raw!r} needs a multiple of {model_ranks} GPUs; this run has {world}.",
        )
    dp = int(
        spec.get("dp") or spec.get("dp_shard") or spec.get("dp_replicate") or world // model_ranks
    )
    if dp * model_ranks != world:
        raise ParallelPlanError(
            "parallel_world_mismatch",
            CUSTOM,
            f"The layout {raw!r} uses {dp * model_ranks} GPUs; this run has {world}.",
        )
    sizes["dp"] = dp
    translate = getattr(env, "translate", None)
    if translate is not None and sizes["ep"] > 1:
        # Core's launch-time ep divisibility check, so the run is refused before any spawn. Its other refusals
        # (ep x tp / pp / fsdp) are left to _core_check, which names them parallel_unsupported with a hint.
        try:
            translate(spec, environ = {"WORLD_SIZE": str(world)})
        except ValueError as exc:
            if "must divide" in str(exc):
                raise ParallelPlanError(
                    "parallel_world_mismatch",
                    CUSTOM,
                    f"The layout {raw!r} splits the experts over ep={sizes['ep']} GPUs, which must divide the "
                    f"{dp * sizes['cp']} data-parallel GPUs; this run has {world}.",
                ) from None
    sizes["fsdp"] = bool(spec.get("fsdp")) or int(spec.get("dp_shard", 1) or 1) > 1
    sizes["cp_backend"] = spec.get("cp_backend")
    sizes["pp_schedule"] = spec.get("pp_schedule")
    if (
        sizes["pp"] > 1
        and sizes["pp_schedule"] in _multi_stage_schedules()
        and not spec.get("pp_microbatches")
    ):
        raise ParallelPlanError(
            "parallel_bad_spec",
            CUSTOM,
            f"The {sizes['pp_schedule']} pipeline schedule needs a micro-batch count that divides the batch size, "
            f'such as "{raw},pp_microbatches=2".',
        )
    return sizes


_EXPERT_LORA_TARGETS = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))
_MULTI_STAGE_PP_SCHEDULES = ("interleaved1f1b",)


def _expert_lora(model: dict, request: dict) -> bool:
    if not model.get("is_moe") or model.get("mode") == "full":
        return False
    targets = request.get("target_modules")
    if isinstance(targets, str):
        targets = [targets]
    # Studio's trainer turns an empty list into its default targets (MLP included) and drops "all-linear" beside others.
    if not targets or list(targets) == ["all-linear"]:
        return True
    # Core maps only bare leaf names onto the experts; a dotted path (mlp.shared_expert.down_proj) stays put.
    return any(t in _EXPERT_LORA_TARGETS for t in targets)


def _multi_stage_schedules() -> tuple:
    env = _core_module("parallel_env")
    return tuple(getattr(env, "_MULTI_STAGE_SCHEDULES", None) or _MULTI_STAGE_PP_SCHEDULES)


def _core_check(
    sizes: dict,
    model: dict,
    host: dict,
    request: dict,
    gpus: Optional[list] = None,
) -> None:
    caps = _core_module("parallel_capabilities")
    if caps is None or not hasattr(caps, "Query"):
        return
    fields = getattr(caps.Query, "__dataclass_fields__", {})
    cp_backend = sizes.get("cp_backend")
    if cp_backend == "auto":
        cp_backend = None
    sm = _sm(gpus or []) if any(g.get("sm") is not None for g in gpus or []) else host.get("sm")
    ep = int(sizes.get("ep") or 1)
    ep_blocker = model.get("ep_blocker")
    four_bit_lists = model.get("mode") == "qlora" or (
        model.get("mode") != "full" and "bnb-4bit" in str(request.get("model_name") or "").lower()
    )
    if ep_blocker is None and ep > 1 and callable(getattr(caps, "_ep_blocker", None)):
        # Only the model_type is known here: Core's table of families expert parallel cannot shard.
        family = str(model.get("family") or "")
        four_bit = four_bit_lists
        try:
            ep_blocker = caps._ep_blocker(
                family, ep, load_in_4bit = four_bit, experts = model.get("num_experts")
            )
        except TypeError:  # a Core before the load_in_4bit / experts arguments
            try:
                ep_blocker = caps._ep_blocker(family, ep, load_in_4bit = four_bit)
            except TypeError:
                ep_blocker = caps._ep_blocker(family, ep)
    values = {
        "trainer": model.get("trainer", "sft"),
        "family": model.get("family", ""),
        "multimodal": bool(model.get("multimodal")),
        "hybrid": bool(model.get("hybrid")),
        "windowed": bool(model.get("windowed")),
        "mode": model.get("mode", "lora"),
        "packing": bool(request.get("packing")),
        "torch": tuple(host.get("torch") or (0, 0)),
        "sm": sm,
        "dp": sizes["dp"],
        "tp": sizes["tp"],
        "pp": sizes["pp"],
        "cp": sizes["cp"],
        "ep": ep,
        "ep_blocker": ep_blocker,
        "fsdp2": bool(sizes["fsdp"]),
        "moe": bool(model.get("is_moe")),
        "optim": str(request.get("optim") or "").lower(),
        "cp_backend": cp_backend,
        "pp_schedule": sizes.get("pp_schedule"),
        "expert_lora": _expert_lora(model, request),
        "ep_stacks": not (
            four_bit_lists
            and str(model.get("family") or "") in getattr(caps, "_EP_EVEN_4BIT_FAMILIES", {})
        ),
        "block_swap": _offload_layers(request) is not None,
    }
    query = caps.Query(**{k: v for k, v in values.items() if k in fields and v is not None})
    try:
        # Core's rules only: its cell gate reads what the load knows (attention, compile, traits, router aux
        # loss) and runs at load, where Studio rewords its refusal (plain_training_error).
        caps.check(query, cells = False)
    except NotImplementedError as exc:
        text = str(exc)
        message, _, alternative = text.partition(" Instead: ")
        layout = text.rsplit(" (layout ", 1)[1] if " (layout " in text else ""
        alternative = alternative.rsplit(" (layout", 1)[0].strip().rstrip(".") or None
        if _REASON_BELOW in message:
            # Core names the model's own reason only in its layout tail ("...; models/tp_native.py: <why>)").
            tail = layout[:-1] if layout.endswith(")") else layout
            detail = tail.rsplit("; ", 1)[-1].partition(": ")[2].strip()
            if not detail and ep > 1 and ep_blocker and message.startswith("Unsloth: ep x model:"):
                detail = str(ep_blocker).strip().rstrip(".")
            message = message.split(": models/", 1)[0] + (f": {detail}." if detail else ".")
        raise ParallelPlanError(
            "parallel_unsupported",
            request.get("parallel_mode"),
            _plain_core_message(message),
            alternative,
        )


# Core's cell gate (parallel_capabilities.check, at load): a layout it has no parity / engagement evidence for.
_UNVERIFIED = "has no numeric parity / engagement / compile evidence"
_AXIS_WORDS = (
    ("ep", "expert parallel"),
    ("tp", "tensor parallel"),
    ("pp", "pipeline parallel"),
    ("cp", "context parallel"),
)


def plain_training_error(text: str) -> str:
    """A training error as the Train page shows it: Core's cell-gate refusal names test cells and internal tooling,
    so it is reworded from its layout and model family."""
    if not (isinstance(text, str) and _UNVERIFIED in text):
        return text
    layout = re.search(r"\(layout ([^)]*)\)", text)
    family = re.search(r", model ([^\s;]+)", layout.group(1) if layout else "")
    sizes = dict(re.findall(r"\b(ep|tp|pp|cp) (\d+)", layout.group(1) if layout else ""))
    words = " with ".join(label for axis, label in _AXIS_WORDS if int(sizes.get(axis, 1)) > 1)
    subject = (words or "this multi-GPU layout") + (f" for {family.group(1)}" if family else "")
    return (
        f"Unsloth has not verified {subject} with these settings yet, so it refuses to train it. "
        "Use DDP or FSDP2."
    )


_REASON_BELOW = "(its reason follows the layout below)"
# Core's rule prefix ("Unsloth: pp x packing: ..."), dropped from the Train page message.
_CORE_RULE_PREFIX = re.compile(r"^(?:Unsloth:\s*)?(?:[a-z0-9_]+(?: x [a-z0-9_]+)+:\s*)?")


def _plain_core_message(message: str) -> str:
    text = _CORE_RULE_PREFIX.sub("", message.strip(), count = 1)
    return text[:1].upper() + text[1:] if text else message.strip()


def _too_big(need: float, largest: dict, host: dict) -> str:
    """Why a run that DDP could not take is sharded, claiming only what was checked: the freest card."""
    if not _fits(need, [largest]):
        return "more than any one GPU has room for"
    if not host.get("pins_gpu_ids", True):
        return "and not every GPU has room for a full copy, while this GPU mask cannot keep a run to one card"
    return "and not every GPU has room for a full copy"


def _fits(need_gb: Optional[float], gpus: list) -> bool:
    if need_gb is None:
        return False
    return all(g["free_gb"] * _FIT_MARGIN >= need_gb for g in gpus)


_FALSY = ("0", "false", "off", "no")


def _auto_ep_fit(model: dict, host: dict, gpus: list, min_per_rank: int) -> tuple:
    """(ep, GB per GPU) when Automatic may train this MoE expert parallel, as Core's parallel_auto._ep_probe
    admits it, else (None, None). A rank is charged the whole model minus (1 - 1/ep) of the expert weights."""
    experts, expert_gb, need = (
        model.get("num_experts"),
        model.get("expert_gb"),
        model.get("required_gb"),
    )
    if not (
        model.get("is_moe")
        and model.get("mode") != "full"
        and isinstance(experts, int)
        and not isinstance(experts, bool)
        and isinstance(expert_gb, (int, float))
        and expert_gb > 0
        and isinstance(need, (int, float))
    ):
        return None, None
    if str(os.environ.get("UNSLOTH_PARALLEL_AUTO_EP", "")).strip().lower() in _FALSY:
        return None, None
    # Core's auto sizes 16-bit and bitsandbytes safetensors experts and packed GGUF ones, and refuses adapters,
    # which load whole per rank (parallel_auto._ep_checkpoint_refusal, _ep_load_refusal).
    if (
        model.get("adapter")
        or not (model.get("safetensors") is True or model.get("gguf"))
        or model.get("quant_method") not in (None, "bitsandbytes")
    ):
        return None, None
    families = getattr(_core_module("parallel_auto"), "_EP_AUTO_FAMILIES", ())
    # A packed GGUF has its own table in Core, read by _gguf_facts ("gguf" is set only for a file of that table).
    if not model.get("gguf") and str(model.get("family") or "") not in families:
        return None, None
    if tuple(host.get("transformers") or (0, 0))[0] < 5:
        return None, None
    world = len(gpus)
    ep = _ep_size(world, experts, min_per_rank)
    if ep < 2 or world % ep or experts % ep or experts // ep < max(min_per_rank, 1):
        return None, None
    ep_need = need - min(expert_gb, need) * (1 - 1 / ep)
    return (ep, round(ep_need, 2)) if _fits(ep_need, gpus) else (None, None)


# Core's parallel_auto streamed-DDP limits.
_OFFLOAD_MAX_SHARE = 0.5
_OFFLOAD_HOST_FACTOR = 1.5
_OFFLOAD_HOST_RESERVE_GB = 4.0


# Core's native FSDP2 auto CPU offload (models/fsdp2_perf.py _offload_budget_bytes): the planned shards fill this
# share of each GPU's free memory, the trailing blocks over it stay in host RAM.
_FSDP2_OFFLOAD_FRACTION = 0.6
_FSDP2_OFFLOAD_UNITS_ENV = "UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS"


def _fsdp2_offload_fraction() -> float:
    try:
        value = float(os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD_FRACTION", _FSDP2_OFFLOAD_FRACTION))
    except ValueError:
        return _FSDP2_OFFLOAD_FRACTION
    return min(max(value, 0.0), 1.0)


# Mirrors Core's fsdp2_native._BNB_LOCAL_SHARD_OPTIMS; test_local_shard_optimizers_mirror_core checks they match.
_BNB_LOCAL_OPTIMS = (
    "adamw_8bit",
    "adamw_bnb_8bit",
    "paged_adamw_8bit",
    "paged_adamw_32bit",
    "lion_8bit",
    "lion_32bit",
    "paged_lion_8bit",
    "paged_lion_32bit",
    "ademamix",
    "ademamix_8bit",
    "paged_ademamix_32bit",
    "paged_ademamix_8bit",
)


def _fsdp2_cpu_offload_fit(
    model: dict, host: dict, gpus: list, optim: Optional[str]
) -> Optional[dict]:
    """{"host_gb", "gpu_gb"} when a full fine-tune whose FSDP2 shards do not fit fits with Core's auto CPU offload
    units, else None. Host RAM is gated like Core's parallel_auto._offload_plan streamed layers."""
    if model.get("mode") != "full":
        return None
    flag = str(os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD", "")).strip().lower()
    # The launcher keeps a server-set UNITS, so an explicit 0 there would leave the shards on the GPU.
    if flag in _FALSY or str(os.environ.get(_FSDP2_OFFLOAD_UNITS_ENV, "")).strip() == "0":
        return None
    name = str(optim or "adamw_8bit").strip().lower()
    if (
        "8bit" in name or "bnb" in name or name.startswith("paged_") or name in _BNB_LOCAL_OPTIMS
    ) and not (
        name in _BNB_LOCAL_OPTIMS
        and host.get("bnb_steps_cpu") is True
        and str(os.environ.get("UNSLOTH_FSDP2_BNB_LOCAL", "1")).strip().lower() not in _FALSY
    ):
        # Core moves CPU shards to fp32 torch AdamW (~4x the 8-bit state estimated here) and refuses Lion/AdEMAMix.
        return None
    world = len(gpus)
    need = model.get("required_gb")
    shard = (model.get("per_gpu_gb") or {}).get(world)
    ram = host.get("host_available_gb")
    if world < 2 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in (need, shard, ram)
    ):
        return None
    if _fits(shard, gpus):
        return None
    if need <= sum(g["free_gb"] for g in gpus) * _FIT_MARGIN:
        # Layer split holds it with every step on the GPU, measured far faster than offloaded blocks.
        return None
    # need = S + F and shard = S / world + F, so the sharded bytes per GPU are (need - shard) / (world - 1).
    states = (need - shard) / (world - 1)
    fixed = shard - states
    if states <= 0 or fixed < 0:
        return None
    sm = _sm(gpus) if any(g.get("sm") is not None for g in gpus) else host.get("sm")
    if host.get("device") != "rocm" and (sm is None or sm < 8):
        # No bfloat16: Core upcasts full fine-tuning to float32 and the offloaded blocks step on the host (2x T4,
        # 2.5B: Layer split 3.75 s/step vs about 450 s/step).
        return None
    free = min(g["free_gb"] for g in gpus)
    budget = _fsdp2_offload_fraction() * free
    held = states - budget
    if held <= 0 or fixed + budget > free * _FIT_MARGIN:
        return None
    if ram < world * (_OFFLOAD_HOST_FACTOR * held + _OFFLOAD_HOST_RESERVE_GB):
        return None
    return {"host_gb": round(held, 2), "gpu_gb": round(fixed + budget, 2)}


def _usable_gpus(host: dict, gpu_ids: Optional[list]) -> list:
    rows = list(host.get("gpus") or [])
    if not gpu_ids:
        return rows
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ParallelPlanError(
            "parallel_gpu_ids", None, f"gpu_ids {list(gpu_ids)} names a GPU twice."
        )
    by_index = {g["index"]: g for g in rows}
    missing = [i for i in gpu_ids if i not in by_index]
    if missing:
        raise ParallelPlanError(
            "parallel_gpu_ids",
            None,
            f"GPU(s) {missing} are not visible to Studio; visible: {sorted(by_index)}.",
        )
    return [by_index[i] for i in gpu_ids]


def _mode_rows(host: dict, model: Optional[dict], request: dict, gpus: list) -> list:
    n_gpus = len(gpus)
    rows = []
    multi_reason = host.get("multi_process_reason")
    feature = _single_process_feature(request)
    min_per_rank = _ep_min_per_rank(model or {}, request)
    offload = _offload_layers(request)
    for mode in MODES:
        reason = None
        if mode == LAYER_SPLIT and host.get("device") not in ("cuda", "rocm", "xpu"):
            reason = "Layer split needs several CUDA, ROCm or XPU GPUs."
        elif mode in MULTI_PROCESS_MODES:
            if multi_reason:
                reason = multi_reason
            elif mode != CUSTOM and not (host.get("core") or {}).get(mode, False):
                reason = (
                    "This Unsloth version has no expert parallel yet."
                    if mode == EP
                    else f"This Unsloth version has no {_LABEL[mode]}."
                )
            elif feature:
                reason = f"{feature} train in one process; use One GPU or Layer split."
            elif offload is not None and mode != CUSTOM and _offload_refusal(mode):
                reason = _offload_refusal(mode)
            elif mode == EP and model is not None and not model.get("is_moe"):
                reason = "Expert parallel needs a mixture-of-experts model."
        min_gpus = 1 if mode in (AUTO, SINGLE) else 2
        if reason is None and min_gpus > 1 and n_gpus < min_gpus:
            reason = f"Needs at least {min_gpus} GPUs; {n_gpus} usable."
        if (
            reason is None
            and model is not None
            and mode in (DDP, TP, PP, CP, EP, FSDP2)
            and n_gpus >= 2
        ):
            try:
                _core_check(
                    _sizes_for(mode, n_gpus, model.get("num_experts"), min_per_rank),
                    model,
                    host,
                    {**request, "parallel_mode": mode},
                    gpus,
                )
            except ParallelPlanError as exc:
                reason = exc.payload["message"]
        rows.append(
            {"mode": mode, "available": reason is None, "reason": reason, "min_gpus": min_gpus}
        )
    return rows


def _sizes_for(
    mode: str,
    world: int,
    experts: Optional[int] = None,
    min_per_rank: int = 2,
) -> dict:
    sizes = {"dp": 1, "tp": 1, "pp": 1, "cp": 1, "ep": 1, "fsdp": False}
    if mode in (DDP, FSDP2):
        sizes["dp"] = world
        sizes["fsdp"] = mode == FSDP2
    elif mode == EP:
        sizes["dp"] = world
        sizes["ep"] = _ep_size(world, experts, min_per_rank)
    else:
        sizes[_AXIS_OF_MODE[mode]] = world
    return sizes


def _estimate_row(model: dict, n: int) -> dict:
    single = model.get("required_gb")
    sharded = (model.get("per_gpu_gb") or {}).get(max(n, 1))
    return {"single": single, "ddp": single, "fsdp2": sharded, "layer_split": sharded}


def _gpus_differ(gpus: list) -> bool:
    return len({(g["name"], round(g["total_gb"])) for g in gpus}) > 1


def _mixed_gpu_note(mode: str) -> str:
    if mode in (DDP, FSDP2, EP):
        return "These GPUs differ; data parallel runs at the pace of the slowest."
    return "These GPUs differ; every GPU holds an equal share, so the slowest and smallest set the pace and the limit."


def plan(request: dict, host: dict, model: Optional[dict]) -> dict:
    requested = request.get("parallel_mode") or None
    if requested is not None and requested not in MODES:
        raise ParallelPlanError(
            "parallel_bad_spec",
            requested,
            f"Unknown parallel_mode {requested!r}; one of {', '.join(MODES)}.",
        )
    custom = request.get("parallel_spec")
    if custom and requested != CUSTOM:
        raise ParallelPlanError(
            "parallel_bad_spec",
            requested,
            'parallel_spec is only read with parallel_mode "custom".',
        )
    gpu_ids = list(request.get("gpu_ids") or [])
    gpus = _usable_gpus(host, gpu_ids)
    model = model or {}
    warnings: list = []
    notes: list = []  # host facts, shown muted; warnings are risks of this run
    feature = _single_process_feature(request)
    min_per_rank = _ep_min_per_rank(model, request)
    offload = _offload_layers(request)
    multi_reason = host.get("multi_process_reason") or (
        f"{feature} train in one process." if feature else None
    )
    need = model.get("required_gb")

    def _result(
        mode: str,
        chosen: list,
        reason: str,
        spec: Optional[str] = None,
        cpu_offload: Optional[dict] = None,
        offload_off: bool = False,
    ) -> dict:
        multi = mode in MULTI_PROCESS_MODES
        n = len(chosen)
        if multi and _gpus_differ(chosen):
            notes.append(_mixed_gpu_note(mode))
        env: dict = {}
        sizes = None
        if mode == FSDP2:
            sizes = {"fsdp": True}
        elif mode == CUSTOM and spec:
            try:
                sizes = _parse_spec(spec, n)
            except ParallelPlanError:
                sizes = None
        if sizes and sizes.get("fsdp") and need is not None and chosen and not _fits(need, chosen):
            # Core keeps FSDP2 blocks gathered when the weights alone fit a card, ignoring optimizer state.
            env["UNSLOTH_FSDP2_LAYOUT"] = "sharded"
        if cpu_offload is not None:
            env[_FSDP2_OFFLOAD_UNITS_ENV] = "auto"
            notes.append(
                f"FSDP2 keeps about {cpu_offload['host_gb']:.1f} GB of each GPU's share (its last decoder "
                "blocks, their gradients and optimizer state) in host RAM and copies them in every step; "
                "Unsloth picks how many blocks when the model loads."
            )
        if (
            sizes
            and sizes.get("pp", 1) > 1
            and sizes.get("pp_schedule") in _multi_stage_schedules()
        ):
            # A multi-stage schedule has no whole-model replica; Core refuses it unless told to drop the replica.
            env["UNSLOTH_PP_KEEP_REPLICA"] = "0"
        if multi and sizes and sizes.get("fsdp") and model.get("is_moe"):
            warnings.append(
                "FSDP2 trains mixture-of-experts models many times slower than DDP; use DDP when the model fits "
                "each GPU."
            )
        if (
            mode == SINGLE
            and need is not None
            and _offload_resolves_off(request, host, model)
            and host.get("device") in ("cuda", "rocm", "xpu")
        ):
            pool = chosen[:1] or gpus
            best = max(pool, key = lambda g: g["free_gb"]) if pool else None
            if best is not None and need > best["free_gb"] * _FIT_MARGIN:
                fix = (
                    "lower the batch size, LoRA rank or sequence length"
                    if model.get("mode") == "full"
                    else (
                        "turn on gradient checkpointing and set Offload layers to Auto, or lower the batch "
                        "size, LoRA rank or sequence length"
                        if checkpointing_is_off(request.get("gradient_checkpointing", "unsloth"))
                        else "set Offload layers to Auto, or lower the batch size, LoRA rank or sequence length"
                    )
                )
                warnings.append(
                    f"This run needs about {need:.1f} GB and the GPU has {best['free_gb']:.1f} GB free. "
                    "The overflow goes to system RAM (Windows pages it over PCIe, many times slower) or "
                    f"runs out of memory; {fix}."
                )
        per_gpu = _estimate_row(model, n or 1)
        if cpu_offload is not None:
            per_gpu["fsdp2"] = cpu_offload["gpu_gb"]
        if mode == LAYER_SPLIT and not n:
            per_gpu["layer_split"] = (
                None  # unpinned: the start-time selection picks the cards, so no count yet
            )
        return {
            "requested_mode": requested or AUTO,
            "mode": mode,
            "world_size": n if multi else 1,
            "gpu_ids": [g["index"] for g in chosen] if chosen else (gpu_ids or None),
            "spec": spec if multi else None,
            "launcher": "multi_process" if multi else "single_process",
            "distributed_backend": host.get("distributed_backend") if multi else None,
            "reason": reason,
            "estimate": {"required_gb": need, "per_gpu_gb": per_gpu},
            "is_moe": bool(model.get("is_moe")),
            "warnings": warnings,
            "notes": notes,
            "modes": _mode_rows(host, model or None, request, gpus),
            "error": None,
            "env": env if multi else {},
            # 0 where Auto has nothing to stream; /start trains with it.
            **({"offload_layers": 0} if offload_off else {}),
        }

    def _legacy(why: str) -> dict:
        # Pre-parallel behaviour: without explicit gpu_ids the start-time auto selection still picks.
        chosen = gpus if gpu_ids else []
        if gpu_ids and len(gpu_ids) > 1:
            return _result(LAYER_SPLIT, chosen, why + " Layers are split across the chosen GPUs.")
        freest = sorted(gpus, key = lambda g: -g["free_gb"])[:1]
        if len(gpus) <= 1 or gpu_ids or (need is not None and _fits(need, freest)):
            return _result(SINGLE, chosen[:1], why)
        return _result(
            LAYER_SPLIT,
            chosen,
            why + " The model does not fit one GPU, so its layers are split across them.",
        )

    if requested in (None, AUTO):
        if host.get("device") not in ("cuda", "rocm", "xpu") or len(gpus) <= 1:
            return _result(SINGLE, gpus[:1] if gpu_ids else [], "One device: single-GPU training.")
        if multi_reason:
            return _legacy(multi_reason)
        core = host.get("core") or {}
        if need is None:
            return _legacy("The model size could not be estimated, so Studio keeps one process.")
        world = len(gpus)
        largest = max(gpus, key = lambda g: (g["free_gb"], -g["index"]))
        if offload is not None:
            # Mirrors Core's parallel_auto._offload_plan; otherwise one process, as before.
            ddp = bool(core.get(DDP)) and model.get("mode") != "full"
            if ddp:
                try:
                    _core_check(
                        _sizes_for(DDP, world), model, host, {**request, "parallel_mode": DDP}, gpus
                    )
                except ParallelPlanError:
                    ddp = False
            if ddp and _fits(need, gpus):
                return _result(
                    DDP,
                    gpus,
                    f"The model needs about {need:.1f} GB per GPU and every GPU has room, so each GPU trains a "
                    "full copy (DDP), offloading layers only as you asked.",
                    _spec_for(DDP, world, None),
                )
            # Core loads only dense / bitsandbytes layers to host (parallel_auto._checkpoint_block_swap_refusal).
            streams = model.get("quant_method") in (None, "bitsandbytes") and not (
                model.get("quant_method") == "bitsandbytes"
                and "falcon_h1" in str(model.get("family") or "")
            )
            if ddp and streams and isinstance(offload, int) and not isinstance(offload, bool):
                return _result(
                    DDP,
                    gpus,
                    f"Offload layers keeps the same {offload} decoder layers in host RAM on every GPU, so each "
                    "GPU trains a copy (DDP).",
                    _spec_for(DDP, world, None),
                )
            if ddp and streams and not (host.get("pins_gpu_ids", True) and _fits(need, [largest])):
                over = need - min(g["free_gb"] for g in gpus) * _FIT_MARGIN
                weights = model.get("weights_gb")
                ram = host.get("host_available_gb")
                if (
                    isinstance(weights, (int, float))
                    and 0 < over <= _OFFLOAD_MAX_SHARE * weights
                    and isinstance(ram, (int, float))
                    and ram >= world * (_OFFLOAD_HOST_FACTOR * over + _OFFLOAD_HOST_RESERVE_GB)
                ):
                    return _result(
                        DDP,
                        gpus,
                        f"The model needs about {need:.1f} GB, {_too_big(need, largest, host)}; each GPU "
                        f"streams about {max(over, 0.1):.1f} GB of layers from host RAM and trains a copy (DDP with "
                        "offload layers).",
                        _spec_for(DDP, world, None),
                    )
            return _legacy(f"{_OFFLOAD_LABEL} keeps this run in one process.")
        # DDP first: it has no per-layer all-to-all (OLMoE-1B-7B, 2 GPUs: DDP 240 s, ep 570 s).
        if _fits(need, gpus) and core.get(DDP):
            try:
                _core_check(
                    _sizes_for(DDP, len(gpus)), model, host, {**request, "parallel_mode": DDP}, gpus
                )
                return _result(
                    DDP,
                    gpus,
                    f"The model needs about {need:.1f} GB per GPU and every GPU has room, so each GPU trains a full copy (DDP).",
                    _spec_for(DDP, len(gpus), None),
                )
            except ParallelPlanError:
                pass
        # Multi-process layouts give equal shares, so the smallest card caps them: train on the largest alone.
        if host.get("pins_gpu_ids", True) and _fits(need, [largest]):
            return _result(
                SINGLE,
                [largest],
                f"The model needs about {need:.1f} GB"
                + ("" if _fits(need, gpus) else ", and not every GPU has room for a full copy")
                + f"; GPU {largest['index']} ({largest['name']}) holds it whole, so it trains there alone.",
            )
        # Core's auto order: expert parallel before FSDP2, which trains a MoE many times slower.
        ep_size, ep_need = _auto_ep_fit(model, host, gpus, min_per_rank)
        if ep_size and core.get(EP):
            experts = model["num_experts"]
            try:
                _core_check(
                    _sizes_for(EP, world, experts, min_per_rank),
                    model,
                    host,
                    {**request, "parallel_mode": EP},
                    gpus,
                )
            except ParallelPlanError:
                ep_size = None
                optim = str(request.get("optim") or "").lower()
                if "muon" in optim:
                    # Blame Muon only when AdamW 8-bit passes the same check.
                    try:
                        _core_check(
                            _sizes_for(EP, world, experts, min_per_rank),
                            model,
                            host,
                            {**request, "parallel_mode": EP, "optim": "adamw_8bit"},
                            gpus,
                        )
                    except ParallelPlanError:
                        pass
                    else:
                        notes.append(
                            f"Expert parallel is off because {optim} cannot train routed experts split across "
                            "GPUs. AdamW 8-bit would train this model expert parallel, which is faster for a MoE."
                        )
            if ep_size:
                if ep_size < world:
                    notes.append(
                        f"{experts} routed experts: expert parallel over {ep_size} GPUs x {world // ep_size} "
                        "replicas."
                    )
                return _result(
                    EP,
                    gpus,
                    f"The model needs about {need:.1f} GB, {_too_big(need, largest, host)}; expert parallel keeps "
                    f"{experts // ep_size} of its {experts} routed experts on each GPU, about {ep_need:.1f} GB "
                    "each.",
                    _spec_for(EP, world, None, experts, min_per_rank),
                )
        shard = (model.get("per_gpu_gb") or {}).get(len(gpus))
        if core.get(FSDP2) and shard is not None and _fits(shard, gpus):
            try:
                _core_check(
                    _sizes_for(FSDP2, len(gpus)),
                    model,
                    host,
                    {**request, "parallel_mode": FSDP2},
                    gpus,
                )
                return _result(
                    FSDP2,
                    gpus,
                    f"The model needs about {need:.1f} GB, {_too_big(need, largest, host)}; sharded over "
                    f"{len(gpus)} GPUs it needs about {shard:.1f} GB each (FSDP2).",
                    _spec_for(FSDP2, len(gpus), None),
                )
            except ParallelPlanError:
                pass
        offload_fit = (
            _fsdp2_cpu_offload_fit(model, host, gpus, request.get("optim"))
            if core.get(FSDP2) and not _fits(need, [largest])
            else None
        )
        if offload_fit is not None:
            try:
                _core_check(
                    _sizes_for(FSDP2, world),
                    model,
                    host,
                    {**request, "parallel_mode": FSDP2},
                    gpus,
                )
                return _result(
                    FSDP2,
                    gpus,
                    f"The model needs about {need:.1f} GB, {_too_big(need, largest, host)}, and its shards do not "
                    f"fit either; FSDP2 over {world} GPUs keeps about {offload_fit['host_gb']:.1f} GB per GPU in "
                    "host RAM (CPU offload).",
                    _spec_for(FSDP2, world, None),
                    cpu_offload = offload_fit,
                )
            except ParallelPlanError:
                pass
        return _legacy(
            f"The model needs about {need:.1f} GB and does not fit each GPU whole or sharded."
        )

    if requested == SINGLE:
        if len(gpu_ids) > 1:
            raise ParallelPlanError(
                "parallel_gpu_ids", SINGLE, "One GPU mode takes exactly one GPU id."
            )
        chosen = gpus[:1] if gpus else []
        if not gpu_ids and len(gpus) > 1:
            chosen = [max(gpus, key = lambda g: (g["free_gb"], -g["index"]))]
        return _result(SINGLE, chosen, "Single-GPU training, as requested.")

    if requested == LAYER_SPLIT:
        if host.get("device") not in ("cuda", "rocm", "xpu"):
            raise ParallelPlanError(
                "parallel_platform",
                LAYER_SPLIT,
                "Layer split needs several CUDA, ROCm or XPU GPUs.",
            )
        if len(gpus) < 2:
            raise ParallelPlanError(
                "parallel_gpu_ids",
                LAYER_SPLIT,
                f"Layer split needs at least 2 GPUs; {len(gpus)} usable.",
            )
        return _result(
            LAYER_SPLIT, gpus, f"Layers split across {len(gpus)} GPUs in one process, as requested."
        )

    if host.get("multi_process_reason"):
        code = (
            "parallel_no_backend"
            if "NCCL" in host["multi_process_reason"] and host.get("platform") == "linux"
            else "parallel_platform"
        )
        raise ParallelPlanError(
            code, requested, host["multi_process_reason"], 'parallel_mode "layer_split" or "single"'
        )
    if feature:
        raise ParallelPlanError(
            "parallel_feature",
            requested,
            f"{feature} train in one process.",
            'parallel_mode "single" or "layer_split"',
        )
    if len(gpus) < 2:
        raise ParallelPlanError(
            "parallel_not_enough_gpus",
            requested,
            f"{_LABEL[requested].capitalize()} needs at least 2 GPUs; {len(gpus)} usable.",
        )
    if requested != CUSTOM and not (host.get("core") or {}).get(requested):
        msg = (
            "This Unsloth version has no expert parallel yet."
            if requested == EP
            else f"This Unsloth version has no {_LABEL[requested]}."
        )
        raise ParallelPlanError(
            "parallel_mode_unavailable", requested, msg, 'parallel_mode "ddp" or "fsdp2"'
        )
    if requested == EP and not model.get("is_moe", True):
        raise ParallelPlanError(
            "parallel_unsupported",
            EP,
            "Expert parallel needs a mixture-of-experts model.",
            'parallel_mode "ddp" or "fsdp2"',
        )
    world = len(gpus)
    experts = model.get("num_experts")
    spec = _spec_for(requested, world, custom, experts, min_per_rank)
    sizes = (
        _parse_spec(spec, world)
        if requested == CUSTOM
        else _sizes_for(requested, world, experts, min_per_rank)
    )
    if offload is not None and _offload_refusal(requested, sizes):
        raise ParallelPlanError(
            "parallel_feature",
            requested,
            _offload_refusal(requested, sizes),
            'parallel_mode "ddp", "single" or "layer_split"',
        )
    if requested == CUSTOM:
        core = host.get("core") or {}
        for axis, mode in (("ep", EP), ("tp", TP), ("pp", PP), ("cp", CP)):
            if sizes.get(axis, 1) > 1 and not core.get(mode):
                msg = (
                    "This Unsloth version has no expert parallel yet."
                    if mode == EP
                    else f"This Unsloth version has no {_LABEL[mode]}."
                )
                raise ParallelPlanError("parallel_mode_unavailable", CUSTOM, msg)
        if sizes.get("fsdp") and not core.get(FSDP2):
            raise ParallelPlanError(
                "parallel_mode_unavailable", CUSTOM, f"This Unsloth version has no {_LABEL[FSDP2]}."
            )
    _core_check(sizes, model, host, request, gpus)
    if requested == EP and sizes["ep"] < world:
        notes.append(
            f"{experts} routed experts: expert parallel over {sizes['ep']} GPUs ({experts // sizes['ep']} experts "
            f"each) x {world // sizes['ep']} replicas, so no GPU holds only padding experts."
        )
    if requested == DDP and need is not None and not _fits(need, gpus) and offload is None:
        warnings.append(
            f"The model needs about {need:.1f} GB per GPU, which may not fit; FSDP2 shards it."
        )
    # An FSDP2 request whose shards do not fit gets the CPU offload Automatic would plan.
    offload_fit = (
        _fsdp2_cpu_offload_fit(model, host, gpus, request.get("optim"))
        if requested == FSDP2 and (offload is None or model.get("mode") == "full")
        else None
    )
    # Auto streams only what does not fit, and FSDP2 can shard frozen weights instead of streaming them.
    # A GGUF has no sharded estimate, but one that fits whole has nothing to stream either.
    shard = (model.get("per_gpu_gb") or {}).get(sizes["dp"], need)
    # The worker applies a VRAM budget only with Auto, so 0 would drop it.
    budget = request.get("offload_vram_gb") or any(request.get("offload_vram_gb_per_device") or [])
    return _result(
        requested,
        gpus,
        f"{_LABEL[requested].capitalize()} on {world} GPUs, as requested.",
        spec,
        cpu_offload = offload_fit,
        offload_off = offload == "auto"
        and not budget
        and bool(sizes.get("fsdp"))
        and _fits(shard, gpus),
    )


# ----------------------------------------------------------------------------------------- wrappers


def capabilities(host: Optional[dict] = None) -> dict:
    host = host or detect_host()
    gpus = host.get("gpus") or []
    return {
        "platform": host.get("platform"),
        "device": host.get("device"),
        "distributed_backend": host.get("distributed_backend"),
        "multi_process": host.get("multi_process_reason") is None,
        "multi_process_reason": host.get("multi_process_reason"),
        "gpus": gpus,
        "identical_gpus": len({(g["name"], round(g["total_gb"])) for g in gpus}) <= 1,
        "core": dict(host.get("core") or {}),
        "offload_axes": offload_axes(),
        "modes": _mode_rows(host, None, {}, gpus),
    }


def plan_for_request(
    request: dict,
    *,
    hf_token: Optional[str] = None,
    host: Optional[dict] = None,
    inline_error: bool = False,
) -> dict:
    """With inline_error a refusal comes back in `error` beside the auto plan instead of raising."""
    host = host or detect_host()
    model = None
    if request.get("model_name"):
        model = model_facts(
            request["model_name"],
            hf_token = hf_token,
            training_type = request.get("training_type") or "LoRA/QLoRA",
            load_in_4bit = bool(request.get("load_in_4bit", True)),
            batch_size = int(request.get("batch_size") or 4),
            max_seq_length = int(request.get("max_seq_length") or 2048),
            lora_rank = int(request.get("lora_r") or 16),
            target_modules = request.get("target_modules"),
            gradient_checkpointing = request.get("gradient_checkpointing") or "unsloth",
            optimizer = request.get("optim") or "adamw_8bit",
            gguf_file = request.get("gguf_file"),
        )
    try:
        return plan(request, host, model)
    except ParallelPlanError as exc:
        if not inline_error:
            raise
        fallback = {**request, "parallel_mode": AUTO, "parallel_spec": None}
        try:
            result = plan(fallback, host, model)
        except ParallelPlanError:
            result = plan({**fallback, "gpu_ids": None}, host, model)
        return {**result, "requested_mode": request.get("parallel_mode"), "error": exc.payload}
