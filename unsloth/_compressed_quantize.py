# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Run by file path: importing unsloth patches attention, and llm-compressor needs an unpatched forward."""

import argparse
import contextlib
import glob
import json
import os
import re
import sys

# As a script, sys.path[0] is unsloth/: transformers >= 5.25 would import our kernels folder as `kernels`.
if sys.path and os.path.realpath(sys.path[0]) in (
    os.path.dirname(os.path.realpath(__file__)),
    os.path.realpath(os.path.dirname(__file__)),
):
    del sys.path[0]


# Exit code: the export does not fit on the card, start it again with --cpu.
NO_ROOM_ON_THE_CARD = 86


def _is_moe(config):
    """True if the model config looks like a sparse Mixture-of-Experts model."""
    if config is None:
        return False
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int) and v > 1:
                return True
    return "moe" in (getattr(config, "model_type", "") or "").lower()


def _has_mtp(config):
    """True if the model carries MTP / speculative-decoding layers (e.g. Qwen3-Next, DeepSeek)."""
    if config is None:
        return False
    mt = (getattr(config, "model_type", "") or "").lower()
    if "qwen3_next" in mt or "mtp" in mt:
        return True
    for attr in ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_layers"):
        v = getattr(config, attr, None)
        if isinstance(v, int) and v > 0:
            return True
    return False


_TOWERS = (
    "visual visual_tokenizer vision_tower vision_model vision_encoder vision_adapter vision_projection vision_embed_tokens "
    "audio_tower embed_vision embed_audio projector multi_modal_projector mm_projector connector aligner merger mlp_AR "
    "resampler_model"
).split()


def compressed_ignore_patterns(config):
    """A re: prefix is re.match on the qualified name, else an exact name or parent class."""
    ignore = ["lm_head", "re:.*\\.lm_head$"]
    # Skip what RedHatAI/NVIDIA skip for Qwen3.5 / Qwen3-Next: shapes not divisible by group_size.
    ignore += ["re:.*\\.linear_attn\\..*", "re:.*mtp.*"]
    # Calibration on text never runs image and audio parts: llm-compressor would write their weights as zeros.
    ignore.append(f"re:(?:.*\\.)?(?:{'|'.join(_TOWERS)})(?:\\..*)?$")
    if _is_moe(config):
        ignore += ["re:.*\\.gate$", "re:.*\\.shared_expert_gate$"]
    return ignore


def layers_text_skips(config):
    # Llama 3.2 Vision has layers for the image between its text layers.
    looking = getattr(getattr(config, "text_config", None), "cross_attention_layers", None)
    return [f"re:.*\\.layers\\.{i}\\..*" for i in looking or ()]


def linears_beside_the_text_model(model):
    import torch

    config = getattr(model, "config", None)
    if getattr(config, "vision_config", None) is None:
        return []
    if getattr(config, "is_encoder_decoder", False):  # its text encoder is not in `get_decoder()`
        return []
    try:
        text = {id(module) for module in model.get_decoder().modules()}
    except (AttributeError, NotImplementedError):
        return []
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and id(module) not in text
    ]


TASK_CLASSES = (
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
    "ForMultipleChoice",
)


def task_head(model):
    import torch

    if not type(model).__name__.endswith(TASK_CLASSES) or not hasattr(model, "named_children"):
        return []
    text = getattr(model, getattr(model, "base_model_prefix", None) or "", None)
    return [
        name
        for name, part in model.named_children()
        if any(isinstance(x, torch.nn.Linear) for x in part.modules())
        and (
            name in ("score", "classifier", "classification_head", "qa_outputs")
            if text is None
            else part is not text
        )
    ]


def _ignored_layers(config, model, scheme):
    """Also ignores layers whose rows don't divide into the scheme's groups, else llm-compressor refuses export."""
    import torch

    ignore = compressed_ignore_patterns(config)
    try:
        from compressed_tensors.quantization import preset_name_to_scheme
        layout = preset_name_to_scheme(scheme, ["Linear"]) if isinstance(scheme, str) else scheme
        size = layout.weights.group_size
    except Exception:
        size = None
    ignore += _shards().own_linears(model)
    ignore += [rf"re:{name}(?:\..*)?$" for name in task_head(model)]
    kept = lambda name: name in ignore or any(
        re.match(x[3:], name) for x in ignore if x.startswith("re:")
    )
    ignore += [name for name in linears_beside_the_text_model(model) if not kept(name)]
    odd = [
        name
        for name, module in model.named_modules()
        if size
        and isinstance(module, torch.nn.Linear)
        and module.in_features % size
        and not kept(name)
    ]
    if odd:
        print(
            f"Unsloth: {len(odd)} layers stay in 16 bits, their width is no multiple of {size}: {', '.join(odd[:3])}",
            flush = True,
        )
    return ignore + odd


def gpt_oss_needs_its_stacks(model_type, transformers_version):
    """True where llm-compressor's `oneshot` writes one matrix per expert for GPT-OSS, which does not load."""
    return model_type == "gpt_oss" and int(transformers_version.split(".")[0]) >= 5


GPT_OSS_WITH_SAMPLES = (
    "Unsloth: this format cannot be written for GPT-OSS under Transformers 5: the file would not load. Use "
    'save_method = "merged_16bit", or `save_pretrained_gguf`, which writes GPT-OSS\'s own 4-bit format.'
)


# Models Transformers lacks, or has only with images: (file in unsloth/models, function that registers the class).
_OWN_MODELS = {
    "deepseek_v41": ("deepseek_v41", "register_deepseek_v41"),
    "deepseek_v41_text": ("deepseek_v41", "register_deepseek_v41"),
    "glm5_next_text": ("gguf_packed_archs", "glm5_next_causal_lm"),
    "longcat_flash_lsa": ("longcat_lsa", "register_longcat_lsa"),
    "muse_glimmer_text": ("muse_glimmer", "muse_glimmer_causal_lm"),
}


def _register_own_model(folder):
    """Registers a text model class that Unsloth brings; True if so. An empty package holds it: `import unsloth` patches."""
    import importlib
    import types

    try:
        with open(os.path.join(folder, "config.json"), encoding = "utf-8") as file:
            model_type = json.load(file).get("model_type")
    except (OSError, ValueError):
        return False
    if model_type not in _OWN_MODELS:
        return False
    path = os.path.dirname(os.path.abspath(__file__))
    for name, place in (("_unsloth_files", path), ("_unsloth_files.models", f"{path}/models")):
        package = sys.modules.setdefault(name, types.ModuleType(name))
        package.__path__ = [place]
    module, register = _OWN_MODELS[model_type]
    getattr(importlib.import_module(f"_unsloth_files.models.{module}"), register)()
    return True


def refuse_unloadable_experts(model, with_samples = True):
    """`oneshot` writes one matrix per expert; where Transformers 5 only loads stacks, the experts would then be random."""
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5 or not hasattr(model, "named_modules"):
        return
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if gpt_oss_needs_its_stacks(model_type, transformers.__version__):
        raise RuntimeError(GPT_OSS_WITH_SAMPLES)
    if _shards().experts_that_stay(model):
        other = (
            '"nvfp4a16" or "fp8", which leave the experts in 16 bits, or ' if with_samples else ""
        )
        raise RuntimeError(
            f"Unsloth: this format cannot be written for {model_type} under Transformers 5: the experts in the file would "
            f'not load. Use save_method = {other}"merged_16bit".'
        )


def _guard_fsspec_references():
    """By path, as this file: `import unsloth` would patch the model code."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fsspec_reference_guard.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsspec_reference_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install()


def _build_calibration_dataset(tokenizer, kind, value, num_samples, max_seq_length):
    _guard_fsspec_references()
    from datasets import DatasetDict, load_dataset, load_from_disk

    _tok = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer

    if kind == "none":
        print(
            f"Unsloth: NVFP4 needs calibration data. Defaulting to {num_samples} samples of "
            "HuggingFaceH4/ultrachat_200k. For best accuracy pass your own training data via "
            "`calibration_dataset=...`.",
            flush = True,
        )
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split = f"train_sft[:{num_samples}]")
        ds = ds.shuffle(seed = 42)
    elif kind == "hfid":
        # Not every dataset has a "train" split (e.g. train_sft only); fall back to the first one.
        try:
            ds = load_dataset(value, split = f"train[:{num_samples}]")
        except (ValueError, KeyError):
            from datasets import get_dataset_split_names
            try:
                split = get_dataset_split_names(value)[0]
                ds = load_dataset(value, split = f"{split}[:{num_samples}]")
            except Exception:
                # Last resort: materialize, then subselect (preserves the original behavior).
                ds = load_dataset(value)
                if isinstance(ds, DatasetDict):
                    ds = ds[next(iter(ds.keys()))]
                if num_samples and len(ds) > num_samples:
                    ds = ds.select(range(num_samples))
        ds = ds.shuffle(seed = 42)
    elif kind == "disk":
        ds = load_from_disk(value)
        if isinstance(ds, DatasetDict):
            if "train" in ds:
                ds = ds["train"]
            elif len(ds) == 1:
                ds = next(iter(ds.values()))
            else:
                raise RuntimeError(
                    "Unsloth: disk calibration_dataset is a DatasetDict with multiple splits; "
                    "pass a single split, e.g. calibration_dataset=dataset['train']."
                )
        if num_samples and len(ds) > num_samples:
            ds = ds.shuffle(seed = 42).select(range(num_samples))
    else:
        raise ValueError(f"Unknown calibration-dataset-kind: {kind}")

    try:
        if len(ds) == 0:
            raise RuntimeError(
                "Unsloth: the calibration dataset is empty after loading/subsampling; "
                "pass a non-empty calibration_dataset."
            )
    except TypeError:
        pass  # streaming / iterable datasets have no len(); let llm-compressor handle them

    cols = set(ds.column_names)
    if "input_ids" in cols:
        # Drop non-input columns so llm-compressor's collator does not try to batch them.
        keep = {"input_ids", "attention_mask", "labels", "position_ids"}
        extra = [c for c in ds.column_names if c not in keep]
        if extra:
            ds = ds.remove_columns(extra)
        return ds
    if "messages" in cols:
        # Base tokenizers have no chat template, so concatenate message contents instead.
        has_chat_template = bool(getattr(_tok, "chat_template", None))

        def _content_to_text(content):
            # content may be a str, None, or a multimodal list of parts (str or {"text": ...}).
            if content is None:
                return ""
            if isinstance(content, str):
                return content
            if isinstance(content, (list, tuple)):
                parts = []
                for part in content:
                    if isinstance(part, str):
                        parts.append(part)
                    elif isinstance(part, dict):
                        text = part.get("text") or part.get("content")
                        if isinstance(text, str):
                            parts.append(text)
                return " ".join(parts)
            return str(content)

        def _prep(ex):
            msgs = ex["messages"] or []
            if has_chat_template:
                return {"text": _tok.apply_chat_template(msgs, tokenize = False)}
            return {"text": "\n".join(_content_to_text(m.get("content")) for m in msgs)}

        ds = ds.map(_prep)
    elif "text" not in cols:
        raise RuntimeError(
            "Unsloth: calibration_dataset must contain a 'messages', 'text', or 'input_ids' "
            f"column (got: {sorted(cols)})."
        )

    def _tokenize(sample):
        return _tok(
            sample["text"],
            padding = False,
            max_length = max_seq_length,
            truncation = True,
            add_special_tokens = False,
        )

    return ds.map(_tokenize, remove_columns = ds.column_names)


def _use_the_cpu_without_a_card():
    """Without an accelerator, some compressed-tensors versions find no device or cannot read RAM on Windows."""
    import torch

    try:
        from compressed_tensors.offload import dispatch
        dispatch.get_device_memory
    except (ImportError, AttributeError):
        return False
    accelerator = getattr(torch, "accelerator", None)
    if torch.cuda.is_available() or (accelerator is not None and accelerator.is_available()):
        return False
    try:
        if dispatch.get_device_memory():
            return False
    except Exception:
        pass
    import psutil

    memory = psutil.virtual_memory().total
    dispatch.get_device_memory = lambda: {torch.device("cpu"): memory}
    return True


def _from_pretrained(auto_model, model_path, trust_remote_code):
    import torch

    # transformers renamed torch_dtype -> dtype; support both.
    try:
        return auto_model.from_pretrained(
            model_path,
            device_map = "auto",
            low_cpu_mem_usage = True,
            trust_remote_code = trust_remote_code,
            dtype = torch.bfloat16,
        )
    except TypeError:
        return auto_model.from_pretrained(
            model_path,
            device_map = "auto",
            low_cpu_mem_usage = True,
            trust_remote_code = trust_remote_code,
            torch_dtype = torch.bfloat16,
        )


def _fp4_piece(x):
    return 1 << 19 if x.device.type == "cpu" else max(1, x.numel())


def _cast_to_fp4(x):
    """`x` rounded to the nearest of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 with its sign, ties to the even code."""
    import torch

    values = x.reshape(-1)
    out = torch.empty_like(values)
    piece = _fp4_piece(x)
    for start in range(0, values.numel(), piece):
        part = values[start : start + piece]
        size = part.abs()
        step = (size >= 2).to(x.dtype).add_(size >= 4).exp2_().mul_(0.5)
        size = size.div_(step).round_().mul_(step).clamp_(max = 6.0)
        out[start : start + piece] = size.mul_(part.sign())
    return out.reshape(x.shape)


def _pack_fp4_to_uint8(x):
    import torch

    rows, cols = x.shape
    if cols % 2 != 0:
        raise ValueError("tensor must have an even number of columns for nvfp4 compression")
    out = torch.empty((rows, cols // 2), dtype = torch.uint8, device = x.device)
    step = _fp4_piece(x) // max(1, cols) or 1
    for start in range(0, rows, step):
        # The exponent and the first mantissa bit of a float32 count the values up, from 252 for 0.5 and 254 for 1.
        bits = x[start : start + step].float().view(torch.int32)
        code = ((bits >> 22) & 0x1FF).sub_(252)
        code = torch.where((code > 0) & (code < 8), code, (code == 0).int())
        code |= (bits >> 28) & 8
        out[start : start + step] = code[:, ::2] | (code[:, 1::2] << 4)
    return out


def _search_scales_in_pieces():
    """Searches CPU weight scales in per-thread pieces, only where all candidates are tried; True if swapped in."""
    import inspect
    from concurrent.futures import ThreadPoolExecutor

    import torch

    try:
        from llmcompressor.observers import mse

        search = getattr(mse._grid_search_observer, "whole", mse._grid_search_observer)
        signature = inspect.signature(search)
        if not {"observed", "args", "patience"} <= set(signature.parameters):
            return False
    except (ImportError, AttributeError):
        return False

    def in_pieces(*args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        weight, threads = call["observed"], torch.get_num_threads()
        if (
            weight.device.type != "cpu"
            or call["patience"] != 0
            or weight.dim() < 3
            or call.get("importance_weights") is not None
        ):
            return search(*args, **kwargs)
        step = max(1, (1 << 17) * weight.shape[1] // max(1, weight.numel()))
        if step >= weight.shape[1]:
            return search(*args, **kwargs)

        def piece(start):
            # The search changes its arguments for a moment, so each piece has a copy.
            own = {"observed": weight[:, start : start + step], "args": call["args"].model_copy()}
            return search(**{**call, **own})

        with ThreadPoolExecutor(threads, initializer = torch.set_num_threads, initargs = (1,)) as pool:
            found = list(pool.map(piece, range(0, weight.shape[1], step)))
        return tuple(torch.cat(part) for part in zip(*found))

    in_pieces.whole = search
    mse._grid_search_observer = in_pieces
    return True


def _use_plain_fp4_helpers():
    """Swap in plain FP4 rounding and packing: same bytes, faster; True if swapped, for the versions compared."""
    if os.environ.get("UNSLOTH_FAST_FP4_EXPORT", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return False
    import importlib
    from importlib.metadata import version

    try:
        release = tuple(int(x) for x in version("compressed-tensors").split(".")[:2])
        if not (0, 10) <= release < (0, 22):
            return False
        from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA

        if release >= (0, 18):
            # It has kernels of its own for a card.
            own = FP4_E2M1_DATA.cast_to_fp4
            FP4_E2M1_DATA.cast_to_fp4 = staticmethod(
                lambda x: _cast_to_fp4(x) if x.device.type == "cpu" else own(x)
            )
            _search_scales_in_pieces()
            return True

        packers = []
        for name in (
            "compressors.nvfp4.base",
            "compressors.quantized_compressors.fp4_quantized",
            "compressors.quantized_compressors.nvfp4_quantized",
        ):
            try:
                module = importlib.import_module("compressed_tensors." + name)
            except ImportError:
                continue
            if hasattr(module, "pack_fp4_to_uint8"):
                packers.append(module)
        if not packers or not hasattr(FP4_E2M1_DATA, "cast_to_fp4"):
            return False
    except Exception:
        return False
    FP4_E2M1_DATA.cast_to_fp4 = staticmethod(_cast_to_fp4)
    for module in packers:
        module.pack_fp4_to_uint8 = _pack_fp4_to_uint8
    return True


def _card_bytes_needed(folder, scheme):
    """10 (FP8) and 54 (NVFP4) are measured bytes per weight of the largest layer."""
    total = largest = 0
    try:
        with open(os.path.join(folder, "config.json"), encoding = "utf-8") as file:
            config = json.load(file)
        words = {(x or {}).get("vocab_size") for x in (config, config.get("text_config"))}
    except (OSError, ValueError):
        words = set()
    for path in glob.glob(os.path.join(folder, "*.safetensors")):
        with open(path, "rb") as file:
            header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            size = entry["data_offsets"][1] - entry["data_offsets"][0]
            total += size
            # Embeddings and the head stay as they are.
            shape = entry["shape"]
            if len(shape) == 2 and shape[0] not in words and "embed" not in name:
                largest = max(largest, size // 2)
    return total + largest * (64 if "FP4" in scheme.upper() else 16) + (256 << 20)


def _no_room(folder, scheme):
    """(needed, free) bytes when the card is too full for this export, else None."""
    import torch

    try:
        if not torch.cuda.is_available():
            return None
        needed = _card_bytes_needed(folder, scheme)
        free = sum(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
    except Exception:
        return None
    return (needed, free) if needed > free else None


def _out_of_memory(error):
    """True if `error`, or what it came from, is a card out of memory."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower():
            return True
        error = error.__cause__ or error.__context__
    return False


def _lora_rounding():
    # By file: importing the unsloth package would patch the transformers this process quantizes with.
    import importlib.util

    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "lora_rounding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_lora_rounding", source)
    rounding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rounding)
    return rounding


def _shards():
    # By file, for the same reason.
    import importlib.util

    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_compressed_shards.py")
    spec = importlib.util.spec_from_file_location("_unsloth_compressed_shards", source)
    shards = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shards)
    return shards


def _grid(module, rounding):
    """(scale per weight, grid) of a module's quantized weight, or None for a format not known here."""
    import torch
    from compressed_tensors.quantization.lifecycle.forward import dequantize

    args = module.quantization_scheme.weights
    kind, bits = str(getattr(args.type, "value", args.type)), int(args.num_bits)
    if not args.symmetric:
        return None
    if kind == "float" and bits == 8:
        grid = rounding.FP8_GRID
    elif kind == "float" and bits == 4:
        grid = rounding.FP4_GRID
    elif kind == "int":
        grid = rounding.int_grid(bits)
    else:
        return None
    weight = module.weight
    if (
        module.weight_scale.shape == (len(weight), 1)
        and getattr(module, "weight_global_scale", None) is None
    ):
        return module.weight_scale.float(), grid  # one scale per row
    # What a code of 1 decodes to is the scale, whatever the layout of the scales.
    scale = dequantize(
        torch.ones_like(weight, dtype = torch.float32),
        module.weight_scale.float(),
        None,
        args = args,
        global_scale = getattr(module, "weight_global_scale", None),
    )
    return scale, grid


def _pack_when_saving():
    """Leaves the weights unpacked until they are saved: `_keep_lora` rounds them before that."""
    try:
        from llmcompressor.args import DatasetArguments
        known = "layerwise_compression" in DatasetArguments.__dataclass_fields__
    except Exception:
        return {}
    return {"layerwise_compression": False} if known else {}


def _lora_rows(
    name,
    weight,
    factors,
    sample = False,
):
    A, B = (factors.get_tensor(f"{name}.lora_{x}").to(weight.device) for x in "AB")
    if weight.shape[1] != A.shape[1] or len(weight) != (min(64, len(B)) if sample else len(B)):
        return None
    return lambda start, stop: B[start:stop] @ A


def _base_groups(samples, factors, ignore):
    import torch
    from collections import Counter
    from compressed_tensors.quantization import preset_name_to_scheme

    rounding = _lora_rounding()
    if not rounding.keep_lora_enabled():
        return None
    layout = preset_name_to_scheme("W4A16", ["Linear"])
    found = Counter()
    names = set(factors.keys()) if factors is not None else set()
    with torch.no_grad():
        for name, rows in samples:
            if (
                rows.is_meta
                or not rows.numel()
                or name in ignore
                or any(re.match(x[3:], name) for x in ignore if x.startswith("re:"))
            ):
                continue
            delta = None
            if f"{name}.lora_A" in names:
                lora = _lora_rows(name, rows, factors, sample = True)
                if lora is None:
                    continue
                delta = lora(0, len(rows))
            for size in (128, 64, 32):
                if rows.shape[1] % size:
                    continue
                scales = rounding.int4_scales(rows, delta, size)
                if (scales > 0).sum() > 9 * scales.isnan().sum():
                    found[size] += 1
                    break
    size = max(found, key = found.get, default = layout.weights.group_size)
    if size == layout.weights.group_size:
        return None
    layout.weights.group_size = size
    return layout


def _recipe(args, model, samples, factors, ignored):
    from llmcompressor.modifiers.quantization import QuantizationModifier

    config = getattr(model, "config", None)
    if args.scheme == "W4A16":
        groups = _base_groups(samples, factors, compressed_ignore_patterns(config))
        if groups is not None:
            return QuantizationModifier(
                config_groups = {"group_0": groups}, ignore = ignored(config, model, groups)
            )
    ignore = ignored(config, model, args.scheme)
    if args.needs_calibration:
        ignore += layers_text_skips(config)
    return QuantizationModifier(targets = "Linear", scheme = args.scheme, ignore = ignore)


def _rounded_for_lora(name, module, factors, rounding):
    from compressed_tensors.utils import update_offload_parameter

    args = module.quantization_scheme.weights
    int4 = args.num_bits == 4 and args.type == "int" and args.symmetric and args.group_size
    if not int4 and factors is None:
        return None
    weight = module.weight
    lora = _lora_rows(name, weight, factors) if factors is not None else None
    if factors is not None and lora is None:
        return None
    if int4 and rounding.keep_lora_enabled() and weight.shape[1] % args.group_size == 0:
        scale = module.weight_scale
        if scale.shape == (len(weight), weight.shape[1] // args.group_size):
            kept = rounding.keep_int4_scales(weight.data, lora, scale.data)
            if kept is not None:
                update_offload_parameter(module, "weight_scale", kept)
    grid = _grid(module, rounding) if lora else None
    if grid is None:
        return None
    scale, grid = grid
    return rounding.round_merged_on_grid(weight.data, lora, scale, grid, name)


def _keep_lora(model, path):
    import torch
    from compressed_tensors.utils import update_offload_parameter
    from safetensors import safe_open

    rounding = _lora_rounding()
    done = 0
    with safe_open(path, "pt") if path else contextlib.nullcontext() as factors, torch.no_grad():
        names = set(factors.keys()) if factors is not None else set()
        for name, module in model.named_modules():
            has_lora = f"{name}.lora_A" in names
            if not has_lora and not isinstance(module, torch.nn.Linear):
                continue
            if (
                getattr(module, "weight_scale", None) is None
                or getattr(getattr(module, "quantization_scheme", None), "weights", None) is None
            ):
                continue
            rounded = _rounded_for_lora(name, module, factors if has_lora else None, rounding)
            if rounded is not None:
                if type(module._parameters) is dict and not hasattr(module, "_hf_hook"):
                    # Not a copy into the old weight, whose pages are those of the checkpoint file.
                    module.weight.data = rounded
                else:
                    # An offloaded layer hands out a copy of its weight: writing into that would be lost.
                    update_offload_parameter(module, "weight", rounded)
                done += 1
    return done


def _export_from_files(args, auto_model):
    """Export without building the model: True if done, False if this checkpoint has to be loaded."""
    if args.needs_calibration or os.environ.get(
        "UNSLOTH_COMPRESSED_EXPORT_FROM_FILES", "1"
    ).strip().lower() in ("0", "false", "off", "no"):
        return False
    shards = _shards()
    names, opened = set(), contextlib.nullcontext()
    rounding = _lora_rounding() if args.lora or args.scheme == "W4A16" else None
    if args.lora:
        from safetensors import safe_open
        opened = safe_open(args.lora, "pt")
    with opened as factors:
        if factors is not None:
            names = {key[: -len(".lora_A")] for key in factors.keys() if key.endswith(".lora_A")}

        def keep_lora(name, module):
            if name not in names and args.scheme != "W4A16":
                return 0
            rounded = _rounded_for_lora(name, module, factors if name in names else None, rounding)
            if rounded is None:
                return 0
            module.weight.data = rounded
            return 1

        try:
            kept = shards.export(
                auto_model,
                args.model,
                args.out,
                lambda model, samples: _recipe(args, model, samples, factors, _ignored_layers),
                keep_lora,
                _out_of_memory,
                trust_remote_code = args.trust_remote_code,
                variant = args.variant,
                max_shard_size = args.max_shard_size,
                folder_is_temporary = args.model_is_temporary,
            )
        except OSError:
            raise
        except Exception as e:
            why = str(e) if isinstance(e, shards.CannotStream) else f"{type(e).__name__}: {e}"
            print(
                f"Unsloth: loading the whole model for this export instead of reading it layer by layer: {why}",
                flush = True,
            )
            return False
    _say_kept(kept)
    return True


def _say_kept(kept):
    if kept:
        print(
            f"Unsloth: {kept} layers already were in this format before training; rounded them so that the LoRA is kept.",
            flush = True,
        )


def _tell_the_caller(error):
    kind = type(error).__name__
    text = str(error).strip() or kind
    if kind != "RuntimeError" or not text.startswith("Unsloth"):
        text = f"{kind}: {text}"
    try:
        with open(os.environ["UNSLOTH_EXPORT_ERROR_FILE"], "w", encoding = "utf-8") as file:
            file.write(text[:2000])
    except (KeyError, OSError):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True, help = "merged 16bit HF checkpoint dir")
    ap.add_argument("--scheme", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--needs-calibration", action = "store_true")
    ap.add_argument("--calibration-dataset-kind", default = "none", choices = ["none", "hfid", "disk"])
    ap.add_argument("--calibration-dataset", default = "")
    ap.add_argument("--num-calibration-samples", type = int, default = 512)
    ap.add_argument("--max-seq-length", type = int, default = 2048)
    ap.add_argument("--is-vlm", action = "store_true")
    ap.add_argument(
        "--classifier",
        choices = [f"AutoModel{name}" for name in TASK_CLASSES],
        help = "the auto class of a classifier: as a text model it would lose its head",
    )
    ap.add_argument("--trust-remote-code", action = "store_true")
    ap.add_argument("--trust-remote-code-tokenizer", action = "store_true")
    ap.add_argument("--lora", default = "", help = "safetensors with the merged LoRA's factors")
    ap.add_argument("--variant", default = "", help = "weight-filename variant for the output shards")
    ap.add_argument(
        "--max-shard-size", type = int, default = 5 * 10**9, help = "bytes per weight file, at most"
    )
    ap.add_argument(
        "--model-is-temporary",
        action = "store_true",
        help = "files of --model may be deleted once read, if the disk is too full to keep them",
    )
    ap.add_argument("--cpu", action = "store_true", help = "leave the card alone")
    ap.add_argument(
        "--or-cpu",
        action = "store_true",
        help = f"exit with {NO_ROOM_ON_THE_CARD} when the card is too full: the caller then starts it with --cpu",
    )
    args = ap.parse_args()

    if args.cpu:
        # Before torch is imported. -1 is no device, for ROCm too. Intel XPU has no such value: its selector leaves Level Zero out.
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"
    try:
        _export(args)
    except Exception as e:
        # By name: `_shards` loads its module anew each time.
        if args.cpu or type(e).__name__ == "MergeIsGone" or not _out_of_memory(e):
            _tell_the_caller(e)
            raise
        if args.or_cpu:
            print(
                "Unsloth: the card ran out of memory. Quantizing on the CPU instead.",
                flush = True,
            )
            sys.exit(NO_ROOM_ON_THE_CARD)
        advice = (
            "Unsloth: the card ran out of memory during the export. Close other programs that use the card and export "
            "again"
            + (
                ', or use save_method = "nvfp4a16" or "fp8": they need no calibration samples and can run on the CPU.'
                if args.needs_calibration
                else ". The CPU was not used because there is too little free RAM for this model."
            )
        )
        print(advice, flush = True)
        _tell_the_caller(RuntimeError(advice))
        raise


def _export(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "FP4" in args.scheme.upper():
        _use_plain_fp4_helpers()

    # Some transformers versions lack the VLM auto-class; the text path must not fail over it.
    if args.is_vlm:
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as _VLMModel
        except ImportError:
            try:
                from transformers import AutoModelForVision2Seq as _VLMModel
            except ImportError as e:
                raise RuntimeError(
                    "Unsloth: this transformers version has no VLM auto-model class for "
                    "compressed multimodal export. Please upgrade transformers."
                ) from e
        auto_model, auto_proc = _VLMModel, AutoProcessor
    else:
        auto_model, auto_proc = AutoModelForCausalLM, AutoTokenizer
    if args.classifier:
        import transformers
        auto_model = getattr(transformers, args.classifier)
    elif _register_own_model(args.model):
        auto_model, auto_proc = AutoModelForCausalLM, AutoTokenizer

    empty = _empty_model(args, auto_model)
    if _export_from_files(args, auto_model):
        try:
            tokenizer = auto_proc.from_pretrained(
                args.model, trust_remote_code = args.trust_remote_code_tokenizer
            )
        except Exception:
            tokenizer = None
    else:
        tokenizer = _export_loaded(args, auto_model, auto_proc, empty)
    if empty is not None:
        _refuse_lost_experts(empty, args.out)
    if tokenizer is not None:
        tokenizer.save_pretrained(args.out)

    cfg_path = os.path.join(args.out, "config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding = "utf-8") as f:
            cfg = json.load(f)
    if "quantization_config" not in cfg:
        print(f"Unsloth: ERROR - no quantization_config written to {cfg_path}", flush = True)
        sys.exit(2)
    shards = glob.glob(os.path.join(args.out, "*.safetensors"))
    qfmt = cfg["quantization_config"].get("format")
    print(
        f"[compressed-quantize] OK scheme={args.scheme} format={qfmt} "
        f"shards={len(shards)} -> {args.out}",
        flush = True,
    )


def _empty_model(args, auto_model):
    import torch
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        return None
    try:
        config = transformers.AutoConfig.from_pretrained(
            args.model, trust_remote_code = args.trust_remote_code
        )
        with torch.device("meta"):
            model = auto_model.from_config(config, trust_remote_code = args.trust_remote_code)
    except Exception:
        return None
    _shards().transforms(model)  # llm-compressor changes the table later
    return model


def _refuse_lost_experts(model, out):
    lost = _shards().lost_experts(model, out)
    if lost:
        for path in _shards().model_files(out):
            os.remove(path)
        raise RuntimeError(
            f"Unsloth: Transformers would not find {len(lost)} expert weights in this export, for example {lost[0]}, and "
            'would fill them with random numbers. The files are deleted. Use save_method = "merged_16bit".'
        )


def _export_loaded(
    args,
    auto_model,
    auto_proc,
    empty = None,
):
    """Export with llm-compressor's `oneshot`, which holds the whole model. Returns the tokenizer or processor."""
    import transformers
    from llmcompressor import oneshot

    try:
        with open(os.path.join(args.model, "config.json"), encoding = "utf-8") as file:
            model_type = json.load(file).get("model_type")
    except (OSError, ValueError):
        model_type = None
    if gpt_oss_needs_its_stacks(model_type, transformers.__version__):
        raise RuntimeError(GPT_OSS_WITH_SAMPLES)
    if empty is not None:
        refuse_unloadable_experts(empty, args.needs_calibration)
    full = _no_room(args.model, args.scheme) if args.or_cpu else None
    if full:
        print(
            f"Unsloth: this export needs about {full[0] / 1e9:.1f} GB on the card and {full[1] / 1e9:.1f} GB are "
            "free. Quantizing on the CPU instead.",
            flush = True,
        )
        sys.exit(NO_ROOM_ON_THE_CARD)
    _use_the_cpu_without_a_card()
    model = _from_pretrained(auto_model, args.model, args.trust_remote_code)
    model.eval()
    # A tokenizer may be absent if the caller saved it separately; only calibration needs one.
    try:
        # The tokenizer/processor has its own trust flag: consent for one component must not let the other's custom code run.
        tokenizer = auto_proc.from_pretrained(
            args.model, trust_remote_code = args.trust_remote_code_tokenizer
        )
    except Exception:
        if args.needs_calibration:
            raise RuntimeError(
                f"Unsloth: calibration export needs a tokenizer but none was found in {args.model}. "
                "Pass tokenizer=... to save_pretrained_merged."
            )
        tokenizer = None

    # MoE models keep the router/gate unquantized and calibrate every expert, even ones the samples never route to.
    config = getattr(model, "config", None)
    is_moe = _is_moe(config)
    moe_kwargs = {"moe_calibrate_all_experts": True} if is_moe else {}
    restore = args.scheme == "W4A16" and _lora_rounding().keep_lora_enabled()
    keep_weights = _pack_when_saving() if args.lora or restore else {}

    def _make_recipe():
        import torch
        from safetensors import safe_open

        samples = (
            (name, module.weight[:64])
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
        )
        with (
            safe_open(args.lora, "pt")
            if restore and args.lora
            else contextlib.nullcontext() as factors
        ):
            return _recipe(args, model, samples, factors, _ignored_layers)

    if args.needs_calibration:
        ds = _build_calibration_dataset(
            tokenizer,
            args.calibration_dataset_kind,
            args.calibration_dataset,
            args.num_calibration_samples,
            args.max_seq_length,
        )
        # Sequential tracing needs no Unsloth attention patches; else basic (memory-hungry).
        try:
            oneshot(
                model = model,
                dataset = ds,
                recipe = _make_recipe(),
                max_seq_length = args.max_seq_length,
                num_calibration_samples = args.num_calibration_samples,
                pipeline = "sequential",
                **moe_kwargs,
                **keep_weights,
            )
        except Exception as e:
            print(
                f"Unsloth: sequential calibration pipeline failed ({type(e).__name__}: {e}); "
                "retrying with the 'basic' pipeline (needs the full model to fit in memory).",
                flush = True,
            )
            # llm-compressor keeps the model in a global session after a failure, so free it before reloading.
            import gc as _gc
            import torch as _torch

            try:
                from llmcompressor.core import reset_session
                reset_session()
            except Exception:
                pass
            e = None
            del model
            _gc.collect()
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
            model = _from_pretrained(auto_model, args.model, args.trust_remote_code)
            model.eval()
            oneshot(
                model = model,
                dataset = ds,
                recipe = _make_recipe(),
                max_seq_length = args.max_seq_length,
                num_calibration_samples = args.num_calibration_samples,
                pipeline = "basic",
                **moe_kwargs,
                **keep_weights,
            )
    else:
        # Without a processor, oneshot loads the tokenizer a second time.
        oneshot(model = model, recipe = _make_recipe(), processor = tokenizer, **keep_weights)

    if args.lora or restore:
        try:
            kept = _keep_lora(model, args.lora)
        except Exception as e:
            if args.or_cpu and _out_of_memory(e):
                raise
            kept = 0
            print(
                f"Unsloth: could not preserve the original quantization grid ({type(e).__name__}: {e}).",
                flush = True,
            )
        _say_kept(kept)

    os.makedirs(args.out, exist_ok = True)
    save_kwargs = {"variant": args.variant} if args.variant else {}
    save_kwargs["max_shard_size"] = args.max_shard_size
    model.save_pretrained(args.out, save_compressed = True, **save_kwargs)
    if empty is not None:
        _shards().names_of_the_source(empty, args.model, args.out)
    _shards().complete_ignore(model if empty is None else empty, args.model, args.out)
    if _has_mtp(getattr(model, "config", None)):
        print(
            "Unsloth: WARNING - this model has MTP / speculative-decoding tensors that are not "
            "included in the compressed export (only the main model is quantized and saved). Use "
            "the non-compressed save path if you need the MTP weights.",
            flush = True,
        )
    return tokenizer


if __name__ == "__main__":
    main()
