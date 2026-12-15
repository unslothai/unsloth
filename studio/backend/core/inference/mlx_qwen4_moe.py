# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import types
from dataclasses import dataclass
from functools import wraps
from itertools import accumulate
from pathlib import Path

__all__ = ["patch_qwen4_moe", "QWEN4_MOE_MODEL_TYPES", "FUSED_ENV", "fused_qwen4_enabled"]

QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
_ATTENTION_LAYER_TYPES = ("full_attention", "indexed_attention")
_LAYER_TYPES = ("linear_attention",) + _ATTENTION_LAYER_TYPES
_TOKENIZER_COMPAT_DIR = "tokenizer-compat"
_TEXT_DEFAULTS = {
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 256,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [],
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "hc_count": 4,
}
_VISION_TYPES = ("qwen4_moe", "qwen4_moe_vision")
_LM_MODULE = "mlx_lm.models.qwen4_moe"
_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
# Outside the language model (vision tower, MTP head): the layout checks skip them and conversions pass them through.
_PASSTHROUGH_PREFIXES = ("vision_tower.", "model.visual.", "model.vision_tower.", "mtp.")


def _normalize_text_config(text_config: dict) -> dict:
    text_config = dict(text_config)
    for key, value in _TEXT_DEFAULTS.items():
        text_config.setdefault(key, value)
    text_config.setdefault("ple_embed_dim", text_config.get("hidden_size"))
    if int(text_config.get("num_experts") or 0) <= 0:
        raise ValueError("Unsloth: Qwen4 MoE needs num_experts > 0")
    if text_config.get("norm_topk_prob", True) is False:
        # qwen4_exp renormalizes the top-k router weights.
        raise ValueError("Unsloth: Qwen4 MoE with norm_topk_prob=False is not supported on MLX")
    layer_types = text_config.get("layer_types")
    if layer_types:
        unknown = sorted(set(layer_types) - set(_LAYER_TYPES))
        if unknown:
            raise ValueError(f"Unsloth: Qwen4 MoE layer types {unknown} are not supported on MLX")
        text_config["layer_types"] = [
            "full_attention" if t in _ATTENTION_LAYER_TYPES else t for t in layer_types
        ]
    return text_config


def _trunk_keys(weights):
    return (k for k in weights if not k.startswith(_PASSTHROUGH_PREFIXES))


def _is_raw_flat_hf_checkpoint(weights) -> bool:
    has_flat = any(k.startswith("model.layers.") for k in weights)
    has_nested = any(k.startswith(("model.language_model.", "language_model.")) for k in weights)
    hf_only = any(
        ".mlp.experts." in k or ".ngram_embedding.shard_" in k or ".block_inject_weight." in k
        for k in _trunk_keys(weights)
    )
    return has_flat and not has_nested and hf_only


def _stack_experts(weights):
    groups: dict = {}
    for key in weights:
        m = _EXPERT_RE.match(key)
        if m:
            groups.setdefault(m.group(1), {}).setdefault(m.group(3), {})[int(m.group(2))] = key
    if not groups:
        return weights
    import mlx.core as mx

    weights = dict(weights)
    for base, projs in groups.items():
        if set(projs) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Unsloth: incomplete expert tensors under {base}")
        n = len(projs["down_proj"])
        stack = {p: mx.stack([weights.pop(projs[p][e]) for e in range(n)]) for p in projs}
        weights[base + ".gate_up_proj"] = mx.concatenate(
            [stack["gate_proj"], stack["up_proj"]], axis = 1
        )
        weights[base + ".down_proj"] = stack["down_proj"]
    return weights


def _wrap_load_config(fn):
    if getattr(fn, "_unsloth_qwen4_moe", False):
        return fn

    @wraps(fn)
    def load_config(model_path, *args, **kwargs):
        config = fn(model_path, *args, **kwargs)
        if (
            isinstance(config, dict)
            and config.get("model_type") == "qwen4_moe_text"
            and "text_config" not in config
        ):
            # mlx-lm overwrites eos_token_id from generation_config.json; the n-gram embedding wants the model's.
            try:
                with open(
                    os.path.join(os.fspath(model_path), "config.json"), encoding = "utf-8"
                ) as f:
                    raw = json.load(f)
            except Exception:  # noqa: BLE001
                raw = None
            if isinstance(raw, dict) and "eos_token_id" in raw:
                config = dict(config, text_config = dict(config, eos_token_id = raw["eos_token_id"]))
        return config

    load_config._unsloth_qwen4_moe = True
    return load_config


def _build_mlx_lm_module() -> types.ModuleType:
    from mlx_lm.models import qwen4_exp

    @dataclass
    class ModelArgs(qwen4_exp.ModelArgs):
        @classmethod
        def from_dict(cls, params):
            params = dict(params)
            text_config = params.get("text_config")
            if text_config is None:
                text_config = {k: v for k, v in params.items() if k != "text_config"}
            params["text_config"] = _normalize_text_config(text_config)
            return super().from_dict(params)

    class Model(qwen4_exp.Model):
        def sanitize(self, weights):
            weights = _stack_experts(weights)
            if _is_raw_flat_hf_checkpoint(weights):
                weights = {
                    (
                        "model.language_model." + k[len("model.") :]
                        if k.startswith("model.")
                        else k
                    ): v
                    for k, v in weights.items()
                }
            return super().sanitize(weights)

    ModelArgs.__module__ = Model.__module__ = _LM_MODULE
    module = types.ModuleType(
        _LM_MODULE, "Qwen4 MoE on mlx_lm.models.qwen4_exp (installed by Unsloth)."
    )
    # find_spec() on a sys.modules entry reads __spec__; support checks use it.
    module.__spec__ = importlib.machinery.ModuleSpec(_LM_MODULE, None)
    module.Model, module.ModelArgs = Model, ModelArgs
    module._unsloth_qwen4_moe = True
    return module


def _root_tokenizer_needs_remote_code(path) -> bool:
    # Re-quants keep the base repo's remote-code tokenizer (needs xgrammar) beside a root tokenizer.json.
    try:
        with open(os.path.join(path, "tokenizer_config.json"), encoding = "utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    auto_map = config.get("auto_map") if isinstance(config, dict) else None
    return isinstance(auto_map, dict) and "AutoTokenizer" in auto_map


def _compat_tokenizer_path(model_path):
    try:
        path = os.fspath(model_path)
    except TypeError:
        return model_path
    compat = os.path.join(path, _TOKENIZER_COMPAT_DIR)
    if (
        os.path.isdir(path)
        and os.path.exists(os.path.join(compat, "tokenizer.json"))
        and (
            not os.path.exists(os.path.join(path, "tokenizer.json"))
            or _root_tokenizer_needs_remote_code(path)
        )
    ):
        return compat if isinstance(model_path, str) else type(model_path)(compat)
    return model_path


def _wrap_tokenizer_loader(fn):
    if getattr(fn, "_unsloth_qwen4_compat", False):
        return fn

    @wraps(fn)
    def load(model_path, *args, **kwargs):
        return fn(_compat_tokenizer_path(model_path), *args, **kwargs)

    load._unsloth_qwen4_compat = True
    return load


def _patch_mlx_lm() -> bool:
    try:
        import mlx_lm.models
        import mlx_lm.tokenizer_utils as tok_utils
        import mlx_lm.utils as lm_utils

        importlib.import_module("mlx_lm.models.qwen4_exp")
    except Exception:  # noqa: BLE001
        return False
    existing = sys.modules.get(_LM_MODULE)
    if existing is None:
        try:
            importlib.import_module("mlx_lm.models.qwen4_moe")
            return True
        except ImportError:
            existing = _build_mlx_lm_module()
            sys.modules[_LM_MODULE] = existing
            mlx_lm.models.qwen4_moe = existing
    elif not getattr(existing, "_unsloth_qwen4_moe", False):
        return True
    remap = getattr(lm_utils, "MODEL_REMAPPING", None)
    if isinstance(remap, dict):
        remap.setdefault("qwen4_moe_text", "qwen4_moe")
    if hasattr(lm_utils, "load_config"):
        lm_utils.load_config = _wrap_load_config(lm_utils.load_config)
    if hasattr(tok_utils, "load"):
        tok_utils.load = _wrap_tokenizer_loader(tok_utils.load)
    if hasattr(lm_utils, "_load_tokenizer"):
        lm_utils._load_tokenizer = _wrap_tokenizer_loader(lm_utils._load_tokenizer)
    return True


def _build_vlm_processor_class():
    from mlx_vlm.models.qwen3_vl import processing_qwen3_vl as P

    class Qwen4MoeProcessor(P.Qwen3VLProcessor):
        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
            compat = _compat_tokenizer_path(pretrained_model_name_or_path)
            if compat is pretrained_model_name_or_path:
                return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
            # Root tokenizer/processor configs name tiktoken remote code; tokenizer-compat does not.
            from transformers import AutoTokenizer

            kwargs.pop("use_fast", None)
            kwargs["trust_remote_code"] = False
            tokenizer = AutoTokenizer.from_pretrained(compat, **kwargs)
            path = pretrained_model_name_or_path
            return cls(
                image_processor = P.Qwen3VLImageProcessor(
                    **P._qwen_vl_image_kwargs(path, default_patch_size = 16)
                ),
                tokenizer = tokenizer,
                video_processor = P.Qwen3VLVideoProcessor(
                    **P._qwen_vl_video_kwargs(path, default_patch_size = 16)
                ),
                chat_template = getattr(tokenizer, "chat_template", None),
            )

    Qwen4MoeProcessor._unsloth_qwen4_moe = True
    return Qwen4MoeProcessor


_VLM_PROCESSOR_PATCHED: set = set()


def _patch_vlm_processor() -> None:
    import transformers

    if id(transformers.AutoProcessor) in _VLM_PROCESSOR_PATCHED:
        return
    from mlx_vlm.models.base import install_auto_processor_patch

    install_auto_processor_patch(list(QWEN4_MOE_MODEL_TYPES), _build_vlm_processor_class())
    _VLM_PROCESSOR_PATCHED.add(id(transformers.AutoProcessor))


def _patch_vlm_text_config(cfg_mod) -> None:
    TextConfig = getattr(cfg_mod, "TextConfig", None)
    if TextConfig is None or getattr(TextConfig, "_unsloth_qwen4_moe", False):
        return
    original = TextConfig.__post_init__

    @wraps(original)
    def __post_init__(self, *args, **kwargs):
        # mlx-vlm <= 0.8.1 qwen4_exp rejects indexed_attention and output_gate_type=None that transformers writes.
        if str(getattr(self, "model_type", "") or "").lower() in QWEN4_MOE_MODEL_TYPES:
            if self.layer_types:
                self.layer_types = [
                    "full_attention" if t == "indexed_attention" else t for t in self.layer_types
                ]
            if getattr(self, "output_gate_type", "") is None:
                self.output_gate_type = getattr(self, "hidden_act", None) or "silu"
        return original(self, *args, **kwargs)

    TextConfig.__post_init__ = __post_init__
    TextConfig._unsloth_qwen4_moe = True


# mlx-lm's qwen4_exp stores these norms folded as `1 + w`; mlx-vlm keeps `w` and adds 1 in float32.
_LM_FOLDED_NORMS = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
_NGRAM_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def _is_mlx_lm_layout(weights) -> bool:
    # mlx-lm drops the language_model prefix and merges block_inject_weight into input_mix_weight_down.
    return (
        any(k.startswith("model.layers.") for k in weights)
        and not any(k.startswith(("language_model.", "model.language_model.")) for k in weights)
        and not any(".block_inject_weight." in k for k in _trunk_keys(weights))
    )


_LM_NGRAM_HEAD_RE = re.compile(r"\.ngram_embedding\.(\d+)\.")


def _from_mlx_lm_layout(model, weights):
    """Renames, unfolds and splits mlx-lm's qwen4_exp layout into mlx-vlm's, the n-gram tables staying one per head."""
    import mlx.core as mx

    out, derived = {}, []
    for k, v in weights.items():
        if k.startswith(_PASSTHROUGH_PREFIXES):
            # Not in mlx-lm's layout; mlx-vlm maps or drops these itself. Mapped here as mlx-vlm 0.8.5 maps them,
            # since converting first hides them from it: the tower mlx-lm nests under model, dropped without one.
            if k.startswith("mtp."):
                out[k] = v
            elif hasattr(model, "vision_tower"):
                out[k.removeprefix("model.") if k.startswith("model.vision_tower.") else k] = v
            continue
        if k.endswith(_LM_FOLDED_NORMS):
            v = v.astype(mx.float32) - 1
            derived.append(v)
        out["language_model." + _LM_NGRAM_HEAD_RE.sub(r".ngram_embedding.shards.\1.", k)] = v
    for name, module in model.language_model.named_modules():
        path = "language_model." + name
        if "block_inject_weight" in module and "input_mix_weight_down" in module:
            rows = module.input_mix_weight_down.weight.shape[0]
            down = f"{path}.input_mix_weight_down"
            if out[f"{down}.weight"].shape[0] != rows + module.block_inject_weight.weight.shape[0]:
                raise ValueError(f"Unsloth: {down} does not hold the merged block_inject_weight")
            for part in ("weight", "scales", "biases"):
                if (merged := out.pop(f"{down}.{part}", None)) is not None:
                    out[f"{down}.{part}"] = merged[:rows]
                    out[f"{path}.block_inject_weight.{part}"] = merged[rows:]
                    derived += (out[f"{down}.{part}"], out[f"{path}.block_inject_weight.{part}"])
        if name.endswith("ple_embedding"):
            # mlx-lm dropped these after checking them against the config they are built from.
            for constant in _NGRAM_CONSTANTS:
                out[f"{path}.{constant}"] = getattr(module, constant)
    # Left lazy, these kernels wait in one command buffer on reads of the whole checkpoint, which on a cold page cache
    # outlasts the Metal watchdog; evaluated now, each reads only its own few rows.
    mx.eval(derived)
    return out


def _bind_per_head_ngram_tables(model, weights, required: bool) -> bool:
    """Sizes the n-gram shards as the checkpoint's one table per head (mlx-lm's layout, or a model loaded from it and
    saved again), so no table is copied. Returns whether any table was bound."""
    import mlx.nn as nn

    bound = False
    for name, module in model.language_model.named_modules():
        table = module.get("ngram_embedding") if name.endswith("ple_embedding") else None
        if table is None or not hasattr(table, "shard_offsets"):
            continue
        prefix = f"language_model.{name}.ngram_embedding.shards."
        sizes = module.ngram_heads_vocab_sizes.tolist()
        count = sum(k.startswith(prefix) and k.endswith(".weight") for k in weights)
        heads = [weights.get(f"{prefix}{h}.weight") for h in range(len(sizes))]
        if count != len(sizes) or any(t is None or t.shape[0] != s for t, s in zip(heads, sizes)):
            if required:
                raise ValueError(
                    f"Unsloth: language_model.{name} n-gram tables do not match the configured head sizes"
                )
            continue
        bound = True
        # Idempotent: unsloth-zoo replays sanitize on a loaded model, whose tables are already bound and loaded.
        if table.shard_sizes == tuple(sizes):
            continue
        table.shard_sizes = tuple(sizes)
        table.shards = [nn.Embedding(size, table.dims) for size in sizes]
        table.shard_offsets = tuple(accumulate(sizes, initial = 0))
    return bound


def _packed_like_mix_down(weights) -> set:
    """block_inject_weight modules packed exactly as their input_mix_weight_down, as when split from mlx-lm's merged
    tensor; a native checkpoint may quantize the two apart."""
    found = set()
    for key in weights:
        if not key.endswith(".block_inject_weight.scales"):
            continue
        inject = key[: -len(".scales")]
        down = inject[: -len("block_inject_weight")] + "input_mix_weight_down"
        if (
            all(
                f"{down}.{part}" in weights
                and weights[f"{inject}.{part}"].shape[-1] == weights[f"{down}.{part}"].shape[-1]
                for part in ("weight", "scales")
            )
            # Same widths can still be two modes (affine vs mxfp4): those differ in biases and scale dtype.
            and (f"{inject}.biases" in weights) == (f"{down}.biases" in weights)
            and weights[f"{inject}.scales"].dtype == weights[f"{down}.scales"].dtype
        ):
            found.add(inject)
    return found


def _mlx_lm_quantization_paths(path: str, injects: set, bound: bool) -> tuple:
    """mlx-lm's quantization key for a module it merged (block_inject_weight, into input_mix_weight_down) or stored
    per head (n-gram shards)."""
    short = path.removeprefix("language_model.")
    head, sep, index = short.rpartition(".ngram_embedding.shards.")
    if path in injects:
        alias = short[: -len("block_inject_weight")] + "input_mix_weight_down"
    elif sep and bound:
        alias = f"{head}.ngram_embedding.{index}"
    else:
        return ()
    return alias, "language_model." + alias


def _patch_vlm_sanitize(model_cls) -> None:
    original = model_cls.sanitize
    if getattr(original, "_unsloth_qwen4_moe", False):
        return

    @wraps(original)
    def sanitize(self, weights):
        bound = False
        # unsloth-zoo also replays sanitize on stand-ins without the model's modules; those only rename.
        if (
            str(getattr(self.config, "model_type", "") or "").lower() in QWEN4_MOE_MODEL_TYPES
            and getattr(self, "language_model", None) is not None
        ):
            # The MTP head (mtp.*) is the drafter's, read from the checkpoint by its own loader; mlx-vlm drops it too.
            weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
            # unsloth-zoo's GGUF export replays sanitize to measure norm offsets; unfolding norms there reads as one.
            lm_layout = _is_mlx_lm_layout(weights) and not getattr(
                self, "_unsloth_measuring_norm_offsets", False
            )
            if lm_layout:
                weights = _from_mlx_lm_layout(self, weights)
            bound = _bind_per_head_ngram_tables(self, weights, required = lm_layout)
            injects = _packed_like_mix_down(weights)
            # mlx-vlm reads per-module quantization through this hook; keep the model's own aliases first. Decided by
            # the tensors, not the layout: a model loaded from mlx-lm's layout and saved again keeps mlx-lm's keys.
            self.__dict__.pop("quantization_path_aliases", None)
            upstream = getattr(self, "quantization_path_aliases", None)
            self.quantization_path_aliases = lambda path: (
                *(upstream(path) if upstream else ()),
                *_mlx_lm_quantization_paths(path, injects, bound),
            )
        if not (bound and getattr(self.config, "model_path", None)):
            return original(self, weights)
        # mlx-vlm >= 0.8.3 reads float n-gram tables back from disk by the names given here, not per-head tables' names.
        model_path, self.config.model_path = self.config.model_path, None
        try:
            return original(self, weights)
        finally:
            self.config.model_path = model_path

    sanitize._unsloth_qwen4_moe = True
    model_cls.sanitize = sanitize


# oMLX's fused Qwen4 runtime (Metal hyper-connection / attention kernels, compiled decode, packed n-gram table,
# NAX prefill where the GPU has NAX), vendored under studio/backend/vendor/omlx_qwen4_exp and served as mlx_vlm.models.qwen4_exp.
FUSED_ENV = "UNSLOTH_MLX_QWEN4_FUSED"
_VLM_PACKAGE = "mlx_vlm.models.qwen4_exp"
_FUSED_DIR = Path(__file__).resolve().parents[2] / "vendor" / "omlx_qwen4_exp"
_VLM_PACKAGES: dict = {}


def fused_qwen4_enabled(default: bool = True) -> bool:
    value = os.environ.get(FUSED_ENV)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _is_fused(module) -> bool:
    return getattr(module, "_unsloth_omlx_fused", False)


def _take_vlm_package() -> dict:
    return {
        name: sys.modules.pop(name)
        for name in [
            n for n in sys.modules if n == _VLM_PACKAGE or n.startswith(_VLM_PACKAGE + ".")
        ]
    }


def _put_vlm_package(modules: dict) -> None:
    import mlx_vlm.models
    sys.modules.update(modules)
    mlx_vlm.models.qwen4_exp = modules[_VLM_PACKAGE]


def _import_fused_package():
    spec = importlib.util.spec_from_file_location(
        _VLM_PACKAGE,
        _FUSED_DIR / "__init__.py",
        submodule_search_locations = [str(_FUSED_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    module._unsloth_omlx_fused = True
    sys.modules[_VLM_PACKAGE] = module
    spec.loader.exec_module(module)
    return module


def _select_vlm_qwen4_exp(fused: bool) -> bool:
    """Serves the vendored (fused) or mlx-vlm's own qwen4_exp under mlx_vlm.models.qwen4_exp, keeping the other
    loaded for a later switch. Returns whether the requested one is served; on any failure mlx-vlm's stays."""
    import mlx_vlm.models

    current = sys.modules.get(_VLM_PACKAGE)
    if current is not None and _is_fused(current) == fused:
        return True
    if current is not None:
        _VLM_PACKAGES[_is_fused(current)] = _take_vlm_package()
    if fused in _VLM_PACKAGES:
        _put_vlm_package(_VLM_PACKAGES.pop(fused))
        return True
    try:
        module = _import_fused_package() if fused else importlib.import_module(_VLM_PACKAGE)
        mlx_vlm.models.qwen4_exp = module
        # Its import put Qwen3VLProcessor on AutoProcessor; Studio's tokenizer-compat processor goes back on top.
        _VLM_PROCESSOR_PATCHED.clear()
        return True
    except Exception as exc:  # noqa: BLE001
        _take_vlm_package()
        if fused and False in _VLM_PACKAGES:
            _put_vlm_package(_VLM_PACKAGES.pop(False))
        elif fused:
            sys.modules.pop(_VLM_PACKAGE, None)
            try:
                importlib.import_module(_VLM_PACKAGE)
            except Exception:  # noqa: BLE001
                pass
        _log_fused_failure(exc)
        return False


def _log_fused_failure(exc) -> None:
    try:
        import structlog
        structlog.get_logger(__name__).warning(
            "Unsloth: fused Qwen4 MLX runtime unavailable, using mlx-vlm's qwen4_exp",
            error = repr(exc),
        )
    except Exception:  # noqa: BLE001
        pass


def _log_mtp_failure(exc) -> None:
    try:
        import structlog
        structlog.get_logger(__name__).warning(
            "Unsloth: Qwen4 MTP drafter not registered; Qwen4 MLX loads will not speculate",
            error = repr(exc),
        )
    except Exception:  # noqa: BLE001
        pass


def _wrap_get_model_and_args(fn):
    if getattr(fn, "_unsloth_qwen4_fused", False):
        return fn

    @wraps(fn)
    def get_model_and_args(config, *args, **kwargs):
        result = fn(config, *args, **kwargs)
        arch = result[0] if isinstance(result, tuple) and result else None
        model_path = kwargs.get("model_path", args[0] if args else None)
        if _is_fused(arch) and model_path is not None:
            # Binds the checkpoint before the model is built: an mlx-lm-layout pack keeps one n-gram table per head.
            # Resident PLE only; oMLX's SSD-backed PLE offload is not used by Studio.
            language = importlib.import_module(_VLM_PACKAGE + ".language")
            language.configure_ple_runtime(model_path, mode = "resident")
            language.configure_mtp_runtime(model_path, enabled = False)
            if language._ROW_EXACT_VERIFY:
                # Before any generation scope resolves its QuantizedLinear contract, so none sees the call change.
                importlib.import_module(_VLM_PACKAGE + "._omlx.shims").install_row_exact_linear()
        return result

    get_model_and_args._unsloth_qwen4_fused = True
    return get_model_and_args


def _verify_spans(length: int, block: int) -> list:
    """``(start, rows)`` of a verify block split into as few chunks of at most ``block`` rows as mlx-vlm's split, but
    balanced: 9 rows as 5 + 4, 17 as 6 + 6 + 5, where mlx-vlm's 8-row stride leaves a one-row tail."""
    chunks = -(-length // block)
    base, extra = divmod(length, chunks)
    spans, start = [], 0
    for index in range(chunks):
        rows = base + (index < extra)
        spans.append((start, rows))
        start += rows
    return spans


def _wrap_verify_forward(fn):
    """Splits a fused-model verify block wider than ``DECODE_BLOCK_SIZE`` evenly, every chunk two rows or more:
    mlx-vlm's 8-row stride leaves a one-row tail that skips the row-exact verify and flipped greedy picks on Metal."""
    if getattr(fn, "_unsloth_qwen4_fused", False):
        return fn
    common = sys.modules[fn.__module__]

    @wraps(fn)
    def verify_forward(model, inputs, cache, **kwargs):
        block = getattr(common, "DECODE_BLOCK_SIZE", None)
        length = inputs.shape[1] if getattr(inputs, "ndim", 0) == 2 else 0
        if (
            block is None
            or length <= block
            or type(model).__module__ != _VLM_PACKAGE + ".language"
            or not _is_fused(sys.modules.get(_VLM_PACKAGE))
        ):
            return fn(model, inputs, cache, **kwargs)
        transaction = common.start_speculative_cache(cache, length)
        try:
            outputs = [
                model(inputs[:, start : start + rows], cache = cache, **kwargs)
                for start, rows in _verify_spans(length, block)
            ]
            hidden = outputs[0].hidden_states
            return (
                common.LanguageModelOutput(
                    logits = None
                    if outputs[0].logits is None
                    else common.mx.concatenate([out.logits for out in outputs], axis = 1),
                    hidden_states = None
                    if hidden is None
                    else [
                        common.mx.concatenate(parts, axis = 1)
                        for parts in zip(*(out.hidden_states for out in outputs))
                    ],
                    shared_kv_states = outputs[-1].shared_kv_states,
                ),
                transaction,
            )
        except BaseException:
            transaction.abort()
            raise

    verify_forward._unsloth_qwen4_fused = True
    return verify_forward


def _patch_vlm_verify_forward() -> None:
    try:
        common = importlib.import_module("mlx_vlm.speculative.common")
    except Exception:  # noqa: BLE001
        return
    if all(
        hasattr(common, name)
        for name in ("verify_forward", "start_speculative_cache", "LanguageModelOutput", "mx")
    ):
        common.verify_forward = _wrap_verify_forward(common.verify_forward)


# mlx-vlm's drafter for Qwen4's native MTP head (mtp.* tensors), which unsloth-zoo's native_mtp_drafter builds.
_MTP_DRAFTER = "mlx_vlm.speculative.drafters.qwen4_exp_mtp"


def _patch_vlm_mtp_registration() -> None:
    """Lets mlx-vlm's qwen4_exp MTP drafter serve qwen4_moe checkpoints (upstream: Neywa-Labs/mlx-vlm#2911)."""
    from mlx_vlm.speculative.drafters import mtp_split

    splitters = getattr(mtp_split, "MTP_SPLITTERS", None)
    if isinstance(splitters, dict) and "qwen4_exp" in splitters:
        for model_type in QWEN4_MOE_MODEL_TYPES:
            splitters.setdefault(model_type, splitters["qwen4_exp"])
    draft_cls = importlib.import_module(_MTP_DRAFTER + ".qwen4_exp_mtp").Qwen4ExpMTPDraftModel
    original = draft_cls.validate_target_compatibility
    if getattr(original, "_unsloth_qwen4_moe", False):
        return

    @wraps(original)
    def validate_target_compatibility(self, target_model):
        args = getattr(getattr(target_model, "language_model", target_model), "args", None)
        if str(getattr(args, "model_type", "")).startswith(QWEN4_MOE_MODEL_TYPES):
            if getattr(args, "hc_count", None) != self.args.hc_count:
                raise ValueError("Qwen4-Exp target and MTP hc_count do not match.")
            return
        return original(self, target_model)

    validate_target_compatibility._unsloth_qwen4_moe = True
    draft_cls.validate_target_compatibility = validate_target_compatibility
    _patch_vlm_mtp_quantization()


_MTP_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.")


def _remap_mtp_quantization(quantization):
    """Drafter-relative copies of a pack's mtp.* per-module quantization entries; the drafter builds its modules
    without the prefix, so on mlx-vlm without the upstream remap a head quantized apart from the pack's default would
    be built at the default bits and fail to load (upstream: Neywa-Labs/mlx-vlm cc939cce)."""
    if not isinstance(quantization, dict):
        return quantization
    remapped = {}
    for key, value in quantization.items():
        for prefix in _MTP_PREFIXES:
            if key.startswith(prefix):
                remapped[key[len(prefix) :]] = value
                break
    return {**quantization, **remapped}


def _patch_vlm_mtp_quantization() -> None:
    split = importlib.import_module(_MTP_DRAFTER + ".split")
    if hasattr(split, "_remap_mtp_quantization"):
        return
    splitter = split.Qwen4ExpMTPSplitter
    original = splitter.quantization_from_source
    if getattr(original, "_unsloth_qwen4_moe", False):
        return

    @wraps(original)
    def quantization_from_source(self, tensors, source_config):
        return _remap_mtp_quantization(original(self, tensors, source_config))

    quantization_from_source._unsloth_qwen4_moe = True
    splitter.quantization_from_source = quantization_from_source


def _mtp_drafter_modules() -> list:
    return [n for n in sys.modules if n == _MTP_DRAFTER or n.startswith(_MTP_DRAFTER + ".")]


def _mtp_drafter_on_stock() -> bool:
    drafter = sys.modules.get(_MTP_DRAFTER + ".qwen4_exp_mtp")
    split = sys.modules.get(_MTP_DRAFTER + ".split")
    served = sys.modules.get(_VLM_PACKAGE + ".language")
    stock = (
        served
        if not _is_fused(sys.modules.get(_VLM_PACKAGE))
        else _VLM_PACKAGES.get(False, {}).get(_VLM_PACKAGE + ".language")
    )
    return (
        drafter is not None
        and split is not None
        and stock is not None
        and getattr(drafter, "QSAKVCache", None) is stock.QSAKVCache
    )


def _patch_vlm_mtp() -> None:
    """Builds the MTP drafter on mlx-vlm's own qwen4_exp modules, under either runtime: the drafter subclasses its
    decoder layer, cache and norms by name at import, and its splitter imports qwen4_exp.fp8, which the vendored
    package does not ship. The fused target still serves the hidden states and logits it drafts from."""
    if _mtp_drafter_on_stock():
        _patch_vlm_mtp_registration()
        return
    fused = _is_fused(sys.modules.get(_VLM_PACKAGE))
    if fused and not _select_vlm_qwen4_exp(False):
        return
    try:
        _patch_vlm_text_config(importlib.import_module(_VLM_PACKAGE + ".config"))
        for name in _mtp_drafter_modules():
            # Bound to the vendored package by an earlier import.
            sys.modules.pop(name)
        importlib.import_module(_MTP_DRAFTER + ".split")
        _patch_vlm_mtp_registration()
    finally:
        if fused:
            _select_vlm_qwen4_exp(True)


# mlx-vlm >= 0.8.3: these subclass qwen4_exp's classes at import and import ple_storage from it lazily.
_NATIVE_MODULES = ("mlx_vlm.models.qwen4_moe", "mlx_vlm.models.qwen4_moe_text")
_STOCK_LAZY_MODULES = (_VLM_PACKAGE + ".ple_storage",)


def _has_native_qwen4_moe() -> bool:
    if sys.modules.get(_NATIVE_MODULES[0]) is not None:
        return True
    try:
        return importlib.util.find_spec(_NATIVE_MODULES[0]) is not None
    except Exception:  # noqa: BLE001
        return False


def _import_native_on_stock() -> list:
    names = _NATIVE_MODULES + _STOCK_LAZY_MODULES
    fused = _is_fused(sys.modules.get(_VLM_PACKAGE))
    if all(n in sys.modules for n in names) or (fused and not _select_vlm_qwen4_exp(False)):
        return [sys.modules[n] for n in names if n in sys.modules]
    try:
        modules = []
        for name in names:
            try:
                modules.append(importlib.import_module(name))
            except ImportError:
                pass
        return modules
    finally:
        if fused:
            _select_vlm_qwen4_exp(True)


def _keep_stock_only_modules() -> None:
    vendored = {p.stem for p in _FUSED_DIR.iterdir()}
    for name, module in _VLM_PACKAGES.get(False, {}).items():
        if name.startswith(_VLM_PACKAGE + ".") and name.split(".")[3] not in vendored:
            sys.modules.setdefault(name, module)


def _patch_mlx_vlm(fused_default: bool = True) -> bool:
    try:
        import mlx_vlm.utils as vlm_utils
    except Exception:  # noqa: BLE001
        return False
    has_native = _has_native_qwen4_moe()
    if fused_qwen4_enabled(fused_default):
        try:
            _patch_vlm_mtp()
        except Exception as exc:  # noqa: BLE001
            _log_mtp_failure(exc)
        if has_native:
            _import_native_on_stock()
    fused = fused_qwen4_enabled(fused_default) and _select_vlm_qwen4_exp(True)
    if fused and has_native:
        _keep_stock_only_modules()
    if not fused:
        _select_vlm_qwen4_exp(False)
    elif hasattr(vlm_utils, "get_model_and_args"):
        vlm_utils.get_model_and_args = _wrap_get_model_and_args(vlm_utils.get_model_and_args)
        _patch_vlm_verify_forward()
    try:
        cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    except Exception:  # noqa: BLE001
        return False
    try:
        _patch_vlm_processor()
    except Exception:  # noqa: BLE001
        pass
    remap = getattr(vlm_utils, "MODEL_REMAPPING", None)
    if has_native:
        for module in _import_native_on_stock():
            if (model_cls := getattr(module, "Model", None)) is not None:
                _patch_vlm_sanitize(model_cls)
        if not fused:
            if isinstance(remap, dict) and remap.get("qwen4_moe") == "qwen4_exp":
                del remap["qwen4_moe"]
            return True
    if not isinstance(remap, dict):
        return False
    remap.setdefault("qwen4_moe", "qwen4_exp")
    _patch_vlm_text_config(cfg_mod)
    if not fused:
        try:
            _patch_vlm_mtp()
        except Exception as exc:  # noqa: BLE001
            _log_mtp_failure(exc)
        # The vendored model reads mlx-lm's layout itself (its _from_mlx_lm_layout).
        _patch_vlm_sanitize(importlib.import_module("mlx_vlm.models.qwen4_exp").Model)
    VisionConfig = getattr(cfg_mod, "VisionConfig", None)
    if VisionConfig is not None and not getattr(VisionConfig, "_unsloth_qwen4_moe", False):
        original = VisionConfig.__post_init__

        @wraps(original)
        def __post_init__(self, *args, **kwargs):
            # The Qwen3-VL tower allowlists qwen4_exp_vision; the qwen4_moe tower is the same ViT.
            if str(getattr(self, "model_type", "") or "").lower() in _VISION_TYPES:
                self.model_type = "qwen4_exp_vision"
            return original(self, *args, **kwargs)

        VisionConfig.__post_init__ = __post_init__
        VisionConfig._unsloth_qwen4_moe = True
    return True


def patch_qwen4_moe(fused_default: bool = True) -> dict:
    return {"mlx_lm": _patch_mlx_lm(), "mlx_vlm": _patch_mlx_vlm(fused_default)}
