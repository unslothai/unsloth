# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Standalone llm-compressor runner for Unsloth's FP8/FP4 export.

Launched as a subprocess by file path (not `python -m`) so the Unsloth package, which patches
transformers attention, is not imported here; llm-compressor needs an unpatched forward for
calibration (e.g. NVFP4). Reads a merged 16bit checkpoint, writes a compressed-tensors one.
"""

import argparse
import glob
import json
import os
import sys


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


def compressed_ignore_patterns(config):
    """Unquantized modules; stdlib-only, run by file path so save.py shares them. A re: prefix is
    re.match on qualified name, else exact or parent class (compressed-tensors is_match)."""
    ignore = ["lm_head"]
    # Skip what RedHatAI/NVIDIA skip for Qwen3.5 / Qwen3-Next: shapes not divisible by group_size.
    ignore += ["re:.*\\.linear_attn\\..*", "re:.*\\.visual\\..*", "re:.*mtp.*"]
    if _is_moe(config):
        ignore += ["re:.*\\.gate$", "re:.*\\.shared_expert_gate$"]
    return ignore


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
    """llm-compressor asks compressed-tensors for the memory of every device. Without an accelerator some versions find no
    device at all, and the others read the RAM in a way Windows does not have. True if the CPU was filled in."""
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
        if not (0, 10) <= release < (0, 18):
            return False
        from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA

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
    """Card memory the export of the 16-bit checkpoint in `folder` takes: its weights stay there, and the largest layer is
    rounded and packed on top. Measured: 10 bytes per weight of that layer for FP8, 54 for NVFP4."""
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


def _linear_layers(model, path):
    """(name, module, weight, LoRA rows) of the merged model's Linear layers: rows start to stop of the LoRA merged into the
    weight, or None for a layer without one. `path`: the factors of that LoRA, if any."""
    import contextlib
    import torch
    from safetensors import safe_open

    with safe_open(path, "pt") if path else contextlib.nullcontext({}) as factors:
        names = set(factors.keys())
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            weight, lora = module.weight, None
            if f"{name}.lora_A" in names:
                A, B = (factors.get_tensor(f"{name}.lora_{x}").to(weight.device) for x in "AB")
                if tuple(weight.shape) != (B.shape[0], A.shape[1]):
                    continue
                lora = lambda start, stop, A = A, B = B: B[start:stop] @ A
            yield name, module, weight, lora


def _is_int4(args):
    return (
        str(getattr(args.type, "value", args.type)) == "int"
        and args.num_bits == 4
        and args.symmetric
    )


def _base_groups(model, path, scheme):
    """`scheme` with the groups of a base that was stored in INT4 with smaller groups, else None. Gemma 4 QAT has a scale for
    every 32 weights, the W4A16 preset one for 128: no scale of 128 weights gives those back."""
    import torch
    from collections import Counter
    from compressed_tensors.quantization import preset_name_to_scheme

    layout, rounding = preset_name_to_scheme(scheme, ["Linear"]), _lora_rounding()
    size, found = layout.weights.group_size, Counter()
    if not (_is_int4(layout.weights) and rounding.keep_lora_enabled()):
        return None
    with torch.no_grad():
        for _, _, weight, lora in _linear_layers(model, path):
            if weight.is_meta:
                continue
            rows = weight[:64]
            delta = lora(0, len(rows)) if lora else None
            for groups in (size, size // 2, size // 4):
                if rows.shape[1] % groups:
                    continue
                if rounding.int4_scales(rows, delta, groups).isnan().float().mean() <= 0.1:
                    found[groups] += 1
                    break
    kept = max(found, key = found.get, default = size)
    if kept == size:
        return None
    print(
        f"Unsloth: this model came with a scale for every {kept} weights: kept in the export.",
        flush = True,
    )
    layout.weights.group_size = kept
    return layout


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


def _keep_lora(model, path):
    """Round the merged weights of a base that already sat on the export's grid so that the LoRA in `path` survives.
    Returns how many layers were rounded here; the quantizer then finds them on its grid and writes them as they are.
    INT4 layers first get the scales of their base back, with or without a LoRA."""
    import torch
    from compressed_tensors.utils import update_offload_parameter

    rounding = _lora_rounding()
    layers = [m for m in model.modules() if getattr(m, "weight_scale", None) is not None]
    int4 = any(_is_int4(m.quantization_scheme.weights) for m in layers)
    if not (rounding.keep_lora_enabled() and (path or int4)):
        return 0
    done = 0
    with torch.no_grad():
        for name, module, weight, lora in _linear_layers(model, path):
            scale = getattr(module, "weight_scale", None)
            if scale is None:
                continue
            args = module.quantization_scheme.weights
            groups = weight.shape[1] // (args.group_size or weight.shape[1])
            if _is_int4(args) and scale.shape == (len(weight), groups):
                scale = rounding.keep_int4_scales(weight.data, lora, scale.data)
                if scale is not None:
                    update_offload_parameter(module, "weight_scale", scale)
            grid = _grid(module, rounding) if lora else None
            if grid is None:
                continue
            scale, grid = grid
            rounded = rounding.round_merged_on_grid(weight.data, lora, scale, grid, name)
            if rounded is not None:
                if type(module._parameters) is dict and not hasattr(module, "_hf_hook"):
                    # Not a copy into the old weight, whose pages are those of the checkpoint file.
                    weight.data = rounded
                else:
                    # An offloaded layer hands out a copy of its weight: writing into that would be lost.
                    update_offload_parameter(module, "weight", rounded)
                done += 1
    return done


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
    ap.add_argument("--trust-remote-code", action = "store_true")
    ap.add_argument("--trust-remote-code-tokenizer", action = "store_true")
    ap.add_argument("--lora", default = "", help = "safetensors with the merged LoRA's factors")
    ap.add_argument("--variant", default = "", help = "weight-filename variant for the output shards")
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
    elif args.or_cpu:
        full = _no_room(args.model, args.scheme)
        if full:
            print(
                f"Unsloth: this export needs about {full[0] / 1e9:.1f} GB on the card and {full[1] / 1e9:.1f} GB are "
                "free. Quantizing on the CPU instead.",
                flush = True,
            )
            sys.exit(NO_ROOM_ON_THE_CARD)
    try:
        _export(args)
    except Exception as e:
        if args.cpu or not _out_of_memory(e):
            raise
        if args.or_cpu:
            print(
                "Unsloth: the card ran out of memory. Quantizing on the CPU instead.",
                flush = True,
            )
            sys.exit(NO_ROOM_ON_THE_CARD)
        print(
            "Unsloth: the card ran out of memory during the export. Close other programs that use the card and export "
            "again"
            + (
                ', or use save_method = "nvfp4a16" or "fp8": they need no calibration samples and can run on the CPU.'
                if args.needs_calibration
                else ". The CPU was not used because there is too little free RAM for this model."
            ),
            flush = True,
        )
        raise


def _export(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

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
    ignore = compressed_ignore_patterns(config)
    moe_kwargs = {"moe_calibrate_all_experts": True} if is_moe else {}

    try:
        groups = _base_groups(model, args.lora, args.scheme)
    except Exception as e:
        if args.or_cpu and _out_of_memory(e):
            raise
        groups = None
        print(
            f"Unsloth: could not look for the groups of an INT4 model ({type(e).__name__}: {e}); "
            f"the export uses those of {args.scheme}.",
            flush = True,
        )

    def _make_recipe():
        if groups is not None:
            return QuantizationModifier(config_groups = {"group_0": groups}, ignore = ignore)
        return QuantizationModifier(targets = "Linear", scheme = args.scheme, ignore = ignore)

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
            )
    else:
        # Without a processor, oneshot loads the tokenizer a second time.
        oneshot(model = model, recipe = _make_recipe(), processor = tokenizer)

    try:
        kept = _keep_lora(model, args.lora)
    except Exception as e:
        if args.or_cpu and _out_of_memory(e):
            raise
        kept = 0
        print(
            f"Unsloth: could not round for the LoRA ({type(e).__name__}: {e}); a small LoRA can be rounded away "
            "when the model was trained on weights of this same format."
            if args.lora
            else f"Unsloth: could not keep the scales of an INT4 model ({type(e).__name__}: {e}); it gets new ones.",
            flush = True,
        )
    if kept:
        print(
            f"Unsloth: {kept} layers already were in this format before training; rounded them so that the LoRA is kept.",
            flush = True,
        )

    os.makedirs(args.out, exist_ok = True)
    save_kwargs = {"variant": args.variant} if args.variant else {}
    model.save_pretrained(args.out, save_compressed = True, **save_kwargs)
    if tokenizer is not None:
        tokenizer.save_pretrained(args.out)

    if _has_mtp(getattr(model, "config", None)):
        print(
            "Unsloth: WARNING - this model has MTP / speculative-decoding tensors that are not "
            "included in the compressed export (only the main model is quantized and saved). Use "
            "the non-compressed save path if you need the MTP weights.",
            flush = True,
        )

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


if __name__ == "__main__":
    main()
