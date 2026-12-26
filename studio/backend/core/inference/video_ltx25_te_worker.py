# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 Gemma 4 encoder worker; prepends .venv_t5_510 to sys.path before any transformers import;
must import nothing heavy at module level"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import traceback
from typing import Any, Optional

_BACKEND_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _version_tuple(text: str) -> tuple[int, ...]:
    out = []
    for part in str(text).split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _activate_sidecar(venv_dir: str) -> None:
    # Already-imported transformers shadow the sidecar; the version check names the problem.
    if not venv_dir or not os.path.isdir(venv_dir):
        raise RuntimeError(f"the transformers 5.10 sidecar is missing at '{venv_dir}'")
    if venv_dir not in sys.path:
        sys.path.insert(0, venv_dir)
    pythonpath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = venv_dir + (os.pathsep + pythonpath if pythonpath else "")


def _single_file_folder(config: dict) -> str:
    """A scratch folder that reads like a transformers checkpoint for the single-file release's encoder: its embedded
    config and tokenizer written out, the weights linked in (renamed at load by ``key_mapping``)."""
    import json
    import tempfile

    from safetensors import safe_open

    repo, name = config["repo"], config["single_file"]
    if os.path.isdir(os.path.expanduser(repo)):
        path = os.path.join(os.path.expanduser(repo), name)
        if not os.path.isfile(path):
            raise RuntimeError(f"'{name}' is missing from '{repo}'")
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo,
            name,
            **({"revision": config["revision"]} if config.get("revision") else {}),
            token = config.get("hf_token") or None,
            cache_dir = config.get("cache_dir") or None,
            local_files_only = bool(config.get("local_files_only")),
        )
    weights = os.path.realpath(path)
    folder = tempfile.mkdtemp(prefix = "unsloth_ltx25_te_")
    try:
        _link_weights(weights, os.path.join(folder, "model.safetensors"))
    except OSError:
        # The temp dir is on another volume than the weights, so no hard link: the scratch folder goes beside them.
        os.rmdir(folder)
        folder = tempfile.mkdtemp(prefix = ".unsloth_ltx25_te_", dir = os.path.dirname(weights))
        try:
            _link_weights(weights, os.path.join(folder, "model.safetensors"))
        except OSError as exc:
            os.rmdir(folder)
            raise RuntimeError(
                f"could not link '{name}' into a scratch checkpoint folder without copying it: {exc}"
            ) from exc
    try:
        with safe_open(path, framework = "pt", device = "cpu") as handle:
            meta = handle.metadata() or {}
            if "gemma_config" not in meta:
                raise RuntimeError(f"'{name}' has no embedded encoder config")
            with open(os.path.join(folder, "config.json"), "w", encoding = "utf-8") as fh:
                json.dump(json.loads(meta["gemma_config"]), fh)
            keys = set(handle.keys())
            for tensor_name, file_name in (
                ("tokenizer_json", "tokenizer.json"),
                ("hf_asset__tokenizer_config.json", "tokenizer_config.json"),
            ):
                if tensor_name not in keys:
                    raise RuntimeError(f"'{name}' has no embedded {file_name}")
                with open(os.path.join(folder, file_name), "wb") as fh:
                    fh.write(handle.get_tensor(tensor_name).numpy().tobytes())
    except BaseException:
        import shutil
        shutil.rmtree(folder, ignore_errors = True)
        raise
    return folder


def _link_weights(src: str, dst: str) -> None:
    """Link ``src`` at ``dst`` without copying the 24 GB file: a symlink, else a hard link. Windows refuses symlinks
    without Developer Mode or administrator rights (WinError 1314); a hard link needs neither, only the same volume."""
    try:
        os.symlink(src, dst)
    except OSError:
        os.link(src, dst)


def _cached_tokenizer_dir(repo: str, common: dict) -> Optional[str]:
    """Offline, a Hub id with subfolder="tokenizer" raises on the missing tokenizer/config.json (transformers 5.13),
    so load the cached snapshot folder instead."""
    if os.path.isdir(os.path.expanduser(repo)):
        return None
    try:
        from huggingface_hub import constants, snapshot_download
        if not (common.get("local_files_only") or constants.HF_HUB_OFFLINE):
            return None
        snapshot = snapshot_download(
            repo,
            allow_patterns = ["tokenizer/*"],
            cache_dir = common.get("cache_dir"),
            token = common.get("token"),
            local_files_only = True,
            **({"revision": common["revision"]} if common.get("revision") else {}),
        )
    except Exception:  # noqa: BLE001
        return None
    folder = os.path.join(snapshot, "tokenizer")
    return folder if os.path.isfile(os.path.join(folder, "tokenizer_config.json")) else None


def _load(config: dict) -> tuple[Any, Any]:
    from utils.lean_media_imports import install_lean_media_imports

    install_lean_media_imports()
    import torch
    import transformers

    from utils.torch_native_fallback import install as _keep_torch_bmm_working

    _keep_torch_bmm_working()
    if str(config.get("device") or "").startswith("cuda"):
        from utils.rocm_blas_env import protect_torch_matmuls
        protect_torch_matmuls(torch)
    minimum = config.get("min_transformers") or "5.10.1"
    if _version_tuple(transformers.__version__) < _version_tuple(minimum):
        raise RuntimeError(
            f"the sidecar provides transformers {transformers.__version__}, but LTX-2.5's Gemma 4 encoder needs "
            f">= {minimum}"
        )
    model_cls = getattr(transformers, "Gemma4UnifiedForConditionalGeneration", None)
    if model_cls is None:
        raise RuntimeError(
            f"transformers {transformers.__version__} in the sidecar has no Gemma4UnifiedForConditionalGeneration"
        )
    # The sidecar's transformers predates the upstream guard: a Hub 429 in its Mistral regex probe must not fail a
    # cached Gemma 4 tokenizer load.
    from core.inference.tokenizer_hub_probe import install as _guard_tokenizer_hub_probe

    _guard_tokenizer_hub_probe()

    dtype = getattr(torch, str(config.get("dtype") or "bfloat16"))
    common = {
        "token": config.get("hf_token") or None,
        "cache_dir": config.get("cache_dir") or None,
        "local_files_only": bool(config.get("local_files_only")),
        # The load plan's commit for the base, when it pinned one.
        **({"revision": config["revision"]} if config.get("revision") else {}),
    }
    if config.get("single_file"):
        import shutil
        folder = _single_file_folder(config)
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
            model = model_cls.from_pretrained(
                folder, torch_dtype = dtype, key_mapping = config.get("key_mapping") or None
            )
        finally:
            shutil.rmtree(folder, ignore_errors = True)
    else:
        repo = config["repo"]
        cached_tokenizer = _cached_tokenizer_dir(repo, common)
        if cached_tokenizer is not None:
            tokenizer = transformers.AutoTokenizer.from_pretrained(cached_tokenizer)
        else:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                repo, subfolder = "tokenizer", **common
            )
        model = None
        if config.get("te_quant") == TE_QUANT_INT8_CONVROT and config.get("te_prequant"):
            try:
                model = _load_hosted(config, model_cls, dtype, common)
                config["_te_source"] = "hosted"
            except Exception as exc:  # noqa: BLE001 -- the dense encoder quantized at load is the same build
                from core.inference.diffusion_batched import raise_if_host_memory_error

                raise_if_host_memory_error(exc, "LTX-2.5", "text encoder")
                if config.get("hosted_only"):
                    raise RuntimeError(
                        f"The int8 text encoder file could not be loaded ({exc}), and {_this_device()} does not have the "
                        "memory to build it from the full-size encoder. Load the model again to fetch the file."
                    ) from exc
                _require_room_for_dense(config, exc)
                print(
                    f"video.ltx25_te: hosted int8 ConvRot encoder unavailable ({exc}); quantizing the dense "
                    "encoder at load",
                    file = sys.stderr,
                    flush = True,
                )
                model = None
        if model is None:
            model = _load_dense(config, model_cls, dtype, common)
    model.eval()
    model.requires_grad_(False)
    _truncate_dead_tail(tokenizer, model)
    _widen_shared_table(model, dtype)
    if config.get("te_quant") == TE_QUANT_INT8_CONVROT:
        if config.get("_te_source") != "hosted":
            quantize_int8_convrot_(
                model, config.get("device") or "cpu", bool(config.get("resident"))
            )
            config["_te_source"] = "quantized_at_load"
    elif config.get("te_quant"):
        raise RuntimeError(f"unsupported text encoder precision '{config.get('te_quant')}'")
    if config.get("resident"):
        from core.inference.diffusion_fast_load import mapped_upload
        with mapped_upload([model], config["device"], logger = _StderrLog()):
            model.to(config["device"])
    else:
        # ROCm: each onload from the checkpoint's private mapping would leave an anonymous copy of the encoder.
        from core.inference.rocm_shared_mapping import share_mapped_weights
        share_mapped_weights([model], _StderrLog(), "video.ltx25_te")
    return tokenizer, model


class _StderrLog:
    def info(self, msg: str, *args: Any) -> None:
        print(msg % args if args else msg, file = sys.stderr, flush = True)

    warning = info


# Matches ComfyUI's gemma4 int8-convrot encoder.
TE_QUANT_INT8_CONVROT = "int8"
CONVROT_GROUP = 256
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _available_host_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", encoding = "utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


_DTYPE_SCALE_VS_BF16 = {"float32": 2.0, "float": 2.0, "float64": 4.0, "double": 4.0}


def _dense_scale_vs_bf16(dtype: Any) -> float:
    return _DTYPE_SCALE_VS_BF16.get(
        str(dtype or "bfloat16").replace("torch.", "").strip().lower(), 1.0
    )


def _require_room_for_dense(config: dict, exc: Exception) -> None:
    """Refuses the dense fallback when free memory cannot hold it (an OS kill mid-read otherwise); ``dense_te_gb`` is bf16."""
    need = (
        float(config.get("dense_te_gb") or 0.0)
        * 1000**3
        * _dense_scale_vs_bf16(config.get("dtype"))
    )
    free = _available_host_bytes()
    if need and free is not None and free < need:
        raise RuntimeError(
            f"The hosted int8 text encoder could not be loaded ({exc}), and quantizing the dense encoder at load "
            f"needs about {need / 1000**3:.1f} GB of free memory ({free / 1000**3:.1f} GB free)."
        ) from exc


def _load_dense(config: dict, model_cls: Any, dtype: Any, common: dict) -> Any:
    """Retries the pack's Hub id when a scoped snapshot dropped the dense shards the hosted file replaced."""
    repo, hub_repo = config["repo"], config.get("hub_repo")
    try:
        return model_cls.from_pretrained(
            repo, subfolder = "text_encoder", torch_dtype = dtype, **common
        )
    except Exception as exc:
        from core.inference.diffusion_batched import is_host_memory_error
        if not hub_repo or hub_repo == repo or is_host_memory_error(exc):
            raise
    return model_cls.from_pretrained(
        hub_repo, subfolder = "text_encoder", torch_dtype = dtype, **common
    )


def _hosted_path(spec: dict, common: dict) -> str:
    mirror = spec.get("mirror_path")
    if mirror and os.path.isfile(mirror):
        return mirror
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    # The base repo's revision never applies to the hosted file's own repo.
    kwargs = {k: v for k, v in common.items() if k != "revision"}
    # Resolve the cache as the server stages it (reuse_other_cache_root), else a local_files_only load misses the file.
    if kwargs.get("cache_dir"):
        try:
            here = try_to_load_from_cache(
                spec["repo"], spec["filename"], cache_dir = kwargs["cache_dir"]
            )
            if not isinstance(here, str):
                fallback = spec.get("fallback_cache_dir")
                elsewhere = try_to_load_from_cache(
                    spec["repo"], spec["filename"], cache_dir = fallback
                )
                if isinstance(elsewhere, str) and os.path.isfile(elsewhere):
                    kwargs["cache_dir"] = fallback
        except Exception:  # noqa: BLE001
            pass
    return hf_hub_download(spec["repo"], spec["filename"], **kwargs)


def _load_hosted(config: dict, model_cls: Any, dtype: Any, common: dict) -> Any:
    """Loads the hosted int8 ConvRot file strictly into a meta skeleton; raises on mismatch. The tied lm_head is the one key it lacks."""
    import torch
    import transformers
    from accelerate import init_empty_weights
    from torch import nn

    from core.inference.prequant_safetensors import load_plain_prequant_safetensors
    from core.inference.video_ltx25 import LTX25_TE_HOSTED_FORMAT
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class, _meta_tensor_names

    spec = config["te_prequant"]
    ckpt = load_plain_prequant_safetensors(_hosted_path(spec, common))
    if ckpt.get("format") != LTX25_TE_HOSTED_FORMAT:
        raise ValueError(f"not an LTX-2.5 int8 ConvRot encoder (format {ckpt.get('format')!r})")
    meta = ckpt.get("metadata") or {}
    quant = meta.get("quant") or {}
    if str(meta.get("base_model_id") or "").lower() != str(spec.get("base") or "").lower():
        raise ValueError(f"built from {meta.get('base_model_id')!r}, not {spec.get('base')!r}")
    if meta.get("scheme") != "int8" or quant.get("group_size") != CONVROT_GROUP:
        raise ValueError(
            f"unexpected scheme {meta.get('scheme')!r} / group {quant.get('group_size')!r}"
        )
    state_dict = ckpt["state_dict"]
    narrow_table = _embed_table_stays_narrow(config, dtype)
    kept: dict = {}
    for key, tensor in list(state_dict.items()):
        # Scales stay fp32 and int8 codes are not floating; other floats follow the load dtype, as from_pretrained.
        if (
            tensor.is_floating_point()
            and not key.endswith(".weight_scale")
            and tensor.dtype != dtype
        ):
            if narrow_table and key.endswith("embed_tokens.weight"):
                from core.inference.diffusion_te_embed_host import file_mapped
                if file_mapped(tensor):
                    kept[key] = tensor
                    continue
            state_dict[key] = tensor.to(dtype)
    repo, hub_repo = config["repo"], config.get("hub_repo")
    try:
        cfg = transformers.AutoConfig.from_pretrained(repo, subfolder = "text_encoder", **common)
    except Exception:
        if not hub_repo or hub_repo == repo:
            raise
        cfg = transformers.AutoConfig.from_pretrained(hub_repo, subfolder = "text_encoder", **common)
    previous = torch.get_default_dtype()
    # Matches from_pretrained(torch_dtype = dtype), which builds its buffers under this default.
    torch.set_default_dtype(dtype)
    try:
        with init_empty_weights(include_buffers = False):
            model = model_cls(cfg)
    finally:
        torch.set_default_dtype(previous)
    cls = _int8_convrot_linear_class()
    for layer in _decoder_layers(model):
        for parent in (getattr(layer, "self_attn", None), getattr(layer, "mlp", None)):
            if parent is None:
                continue
            for name in _PROJECTIONS:
                linear = getattr(parent, name, None)
                if isinstance(linear, nn.Linear):
                    setattr(
                        parent,
                        name,
                        cls(
                            linear.in_features,
                            linear.out_features,
                            linear.bias is not None,
                            CONVROT_GROUP,
                        ),
                    )
    result = model.load_state_dict(state_dict, strict = False, assign = True)
    tied = {"lm_head.weight"} if getattr(cfg, "tie_word_embeddings", False) else set()
    missing = set(result.missing_keys) - tied
    if missing or result.unexpected_keys:
        raise ValueError(
            f"hosted encoder does not match the model: missing {sorted(missing)[:3]}, "
            f"unexpected {sorted(result.unexpected_keys)[:3]}"
        )
    tie = getattr(model, "tie_weights", None)
    if callable(tie):
        tie()
    stranded = _meta_tensor_names(model)
    if stranded:
        raise ValueError(f"{len(stranded)} tensor(s) still on the meta device, e.g. {stranded[0]}")
    swapped = sum(1 for m in model.modules() if isinstance(m, cls))
    if swapped != int(quant.get("linears") or -1):
        raise ValueError(
            f"{swapped} projections swapped, the file quantized {quant.get('linears')}"
        )
    _widen_kept_tables(model, kept, dtype)
    return model


def _embed_table_stays_narrow(config: dict, dtype: Any) -> bool:
    import torch

    if dtype is not torch.float32 or config.get("resident"):
        return False
    if not sys.platform.startswith("linux"):
        return False
    from core.inference.diffusion_te_embed_host import enabled

    return enabled() and _discrete_card(config.get("device") or "")


def _widen_kept_tables(model: Any, kept: dict, dtype: Any) -> None:
    """Widens kept tables now, except an input embedding that widens its gathered rows (bit-identical: bf16 to float32 is exact)."""
    if not kept:
        return
    import torch

    from core.inference.diffusion_te_embed_host import widen_rows

    try:
        emb = model.get_input_embeddings()
    except Exception:  # noqa: BLE001
        emb = None
    with torch.no_grad():
        for key, tensor in kept.items():
            param = model.get_parameter(key)
            if (
                emb is not None
                and param is getattr(emb, "weight", None)
                and param.data_ptr() == tensor.data_ptr()
                and widen_rows(emb, dtype)
            ):
                continue
            param.data = param.data.to(dtype)


def _widen_shared_table(model: Any, dtype: Any) -> None:
    """Widen a narrow input embedding back when a tied lm_head still reads it: that head multiplies by the whole table."""
    from core.inference.diffusion_te_embed_host import unwiden_rows, widens_rows

    try:
        emb = model.get_input_embeddings()
    except Exception:  # noqa: BLE001
        return
    if not widens_rows(emb):
        return
    weight = emb.weight
    if any(p is weight for m in model.modules() if m is not emb for p in m._parameters.values()):
        unwiden_rows(emb, dtype)


def _decoder_layers(model: Any) -> Any:
    inner = getattr(model, "model", model)
    language = getattr(inner, "language_model", inner)
    layers = getattr(language, "layers", None)
    if layers is None:
        raise RuntimeError("the Gemma 4 encoder has no language_model.layers to quantize")
    return layers


_MADV_DONTNEED = 4


def _file_mapping_holds(start: int, end: int) -> bool:
    """Whether ``[start, end)`` lies in one file-backed mapping; no suffix test, since Hub blobs have none."""
    try:
        with open("/proc/self/maps", "r", encoding = "utf-8", errors = "replace") as fh:
            for line in fh:
                fields = line.split(None, 5)
                if len(fields) < 6:
                    continue
                lo, _, hi = fields[0].partition("-")
                if int(lo, 16) <= start and end <= int(hi, 16):
                    return fields[4] != "0" and fields[5].strip().startswith("/")
    except (OSError, ValueError):
        return False
    return False


def _release_mapped_pages(tensor: Any) -> bool:
    """MADV_DONTNEED file-mapped pages only (DONTNEED zeroes anonymous memory); whether it did."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        import mmap

        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            return False
        start = int(tensor.data_ptr())
        end = start + tensor.numel() * tensor.element_size()
        if end <= start or not _file_mapping_holds(start, end):
            return False
        page = mmap.PAGESIZE
        lo = (start + page - 1) // page * page
        hi = end // page * page
        if hi <= lo:
            return True
        libc = ctypes.CDLL(None, use_errno = True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        libc.madvise.restype = ctypes.c_int
        return libc.madvise(lo, hi - lo, _MADV_DONTNEED) == 0
    except Exception:  # noqa: BLE001
        return False


def _empty_device_cache(device: Any) -> None:
    import torch
    empty = getattr(getattr(torch, device.type, None), "empty_cache", None)
    if callable(empty):
        empty()


def _quantize_off_card(weight: Any, work: Any) -> tuple[Any, Any, Any]:
    import torch

    from core.inference.diffusion_convrot import quantize_convrot_int8_weight

    if work.type != "cpu":
        oom = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
        try:
            return (*quantize_convrot_int8_weight(weight.detach().to(work), CONVROT_GROUP), work)
        except oom:
            pass
        # Outside the handler: the failed attempt's tensors are unreferenced by now.
        _empty_device_cache(work)
        work = torch.device("cpu")
    return (*quantize_convrot_int8_weight(weight.detach(), CONVROT_GROUP), work)


def quantize_int8_convrot_(
    model: Any,
    device: Any = "cpu",
    resident: bool = False,
) -> int:
    import torch
    from torch import nn

    from core.inference.diffusion_convrot import quantize_convrot_int8_weight
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class

    cls = _int8_convrot_linear_class()
    work = torch.device(str(device))
    if work.type not in ("cuda", "xpu") or not getattr(torch, work.type).is_available():
        work = torch.device("cpu")
    on_card = resident and work.type != "cpu"
    swapped = 0
    released_all = True
    quantized: set = set()
    for layer in _decoder_layers(model):
        if on_card:
            layer.to(work)
        for parent in (getattr(layer, "self_attn", None), getattr(layer, "mlp", None)):
            if parent is None:
                continue
            for name in _PROJECTIONS:
                linear = getattr(parent, name, None)
                if not isinstance(linear, nn.Linear):
                    continue
                home = linear.weight.device
                if on_card:
                    codes, scale = quantize_convrot_int8_weight(
                        linear.weight.detach().to(work), CONVROT_GROUP
                    )
                else:
                    codes, scale, work = _quantize_off_card(linear.weight, work)
                if not on_card:
                    released_all = _release_mapped_pages(linear.weight) and released_all
                new = cls(
                    linear.in_features, linear.out_features, linear.bias is not None, CONVROT_GROUP
                )
                new.weight = codes.to(home)
                new.weight_scale = scale.to(home)
                if linear.bias is not None:
                    new.bias = linear.bias.detach().to(device = home, dtype = torch.bfloat16)
                setattr(parent, name, new)
                quantized.add(id(new))
                swapped += 1
                del linear, codes, scale
    if swapped == 0:
        raise RuntimeError("no Gemma 4 decoder projection could be quantized")
    if not on_card and work.type != "cpu":
        # The plan never priced this transient.
        _empty_device_cache(work)
    if not on_card and not released_all:
        with torch.no_grad():
            for module in model.modules():
                if id(module) in quantized:
                    continue
                for table in (module._parameters, module._buffers):
                    for key, tensor in table.items():
                        if tensor is not None and tensor.device.type == "cpu":
                            tensor.data = tensor.data.clone()
    return swapped


# Beyond the weights: the stacked hidden states (~0.4 GB a prompt, twice while stacking) and the forward's activations.
ENCODE_MARGIN_MIB = 4096
WORKER_CONTEXT_MIB = 768


def _weights_mib(model: Any) -> int:
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        total += tensor.numel() * tensor.element_size()
    widened = _widened_table_bytes(model)
    if widened:
        # priced as the float32 copy the load used to hold, so placement decides as before
        weight = model.get_input_embeddings().weight
        total += widened - weight.numel() * weight.element_size()
    return total >> 20


def _weights_mib_or_none(model: Any) -> Optional[int]:
    try:
        return _weights_mib(model)
    except Exception:  # noqa: BLE001
        return None


def _encode_device(
    config: dict,
    model: Any,
    server_reserved_mib: Optional[int] = None,
) -> str:
    """The configured accelerator when it has room for the weights plus the margin, else the CPU. The plan never budgeted
    this encoder on the card, so that room is also capped by the budget left after the server's reservation."""
    device = str(config["device"])
    kind = device.split(":", 1)[0]
    # MPS shares host memory, so there is no card to keep the encoder off.
    if config.get("resident") or kind not in ("cuda", "xpu"):
        return device
    need = _weights_mib(model) + ENCODE_MARGIN_MIB
    room = _encode_room_mib(config, server_reserved_mib)
    if room is None:
        return device if kind == "cuda" else "cpu"
    return device if room >= need else "cpu"


def _encode_room_mib(config: dict, server_reserved_mib: Optional[int] = None) -> Optional[int]:
    import torch

    device = str(config["device"])
    kind = device.split(":", 1)[0]
    room: Optional[int] = None
    try:
        free, total = getattr(torch, kind).mem_get_info(torch.device(device))
        share = float(config.get("vram_reserve_share") or 0.0)
        room = (int(free) - int(int(total) * share)) >> 20
    except Exception:  # noqa: BLE001
        pass
    budget = config.get("budget_mib")
    if budget is not None and server_reserved_mib is not None:
        allowed = int(budget) - int(server_reserved_mib) - WORKER_CONTEXT_MIB
        room = allowed if room is None else min(room, allowed)
    return room


_TOWER_TOKENS = ("visual", "vision", "audio")


def _tensor_tables(module: Any) -> tuple:
    return (module._parameters, module._buffers)


def _stream_parts(model: Any) -> Optional[tuple[list, list, list]]:
    """``(resident, containers, layers)`` for a streamable encoder, else None: a module overriding ``_apply`` may keep tensors outside its tables."""
    import torch

    from core.inference.diffusion_te_truncate import is_passthrough

    try:
        stack = _decoder_layers(model)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(model, torch.nn.Module) or not isinstance(stack, torch.nn.ModuleList):
        return None
    layers = [m for m in stack if not is_passthrough(m)]
    if not layers:
        return None
    resident: list = []
    containers: list = []

    def walk(module: Any) -> None:
        containers.append(module)
        for name, child in module.named_children():
            if child is stack or any(token in name.lower() for token in _TOWER_TOKENS):
                continue
            if any(m is stack for m in child.modules()):
                walk(child)
            else:
                resident.append(child)

    walk(model)
    for module in [*containers, *[s for m in (*resident, *layers) for s in m.modules()]]:
        if type(module)._apply is not torch.nn.Module._apply:
            return None
    return resident, containers, layers


def _tensors_mib(
    modules: list,
    recurse: bool = True,
    skip_host_embedding: bool = False,
) -> int:
    from core.inference.diffusion_te_embed_host import is_host_embedding

    seen: set = set()
    total = 0
    for module in modules:
        for sub in module.modules() if recurse else (module,):
            if skip_host_embedding and is_host_embedding(sub):
                continue  # never onloaded: the streamed encode gathers its rows on the host
            for table in _tensor_tables(sub):
                for tensor in table.values():
                    if tensor is None or id(tensor) in seen:
                        continue
                    seen.add(id(tensor))
                    total += _priced_bytes(sub, tensor)
    return total >> 20


def _priced_bytes(module: Any, tensor: Any) -> int:
    from core.inference.diffusion_te_embed_host import WIDEN_ATTR

    widened = getattr(module, "__dict__", {}).get(WIDEN_ATTR)
    if widened is not None and tensor is module._parameters.get("weight"):
        import torch
        return tensor.numel() * torch.empty((), dtype = widened).element_size()
    return tensor.numel() * tensor.element_size()


def _stream_need_mib(parts: tuple[list, list, list]) -> int:
    """Resident modules + two layers (allocator may still hold the last) + the encode margin."""
    resident, containers, layers = parts
    biggest = max(_tensors_mib([layer]) for layer in layers)
    return (
        _tensors_mib(resident)
        + _tensors_mib(containers, recurse = False)
        + 2 * biggest
        + ENCODE_MARGIN_MIB
    )


# The streamed encode's own peak: the stacked hidden states and one layer's activations, without the whole-onload
# forward's. Measured 1.3-2.2 GB reserved for the resident modules, two layers and this (L4 / T4 / A100, max_len 1024).
STREAM_ENCODE_FIT_MARGIN_MIB = 2048
STREAM_FIT_ENV = "UNSLOTH_LTX25_TE_STREAM_FIT"


def _stream_fit_need_mib(parts: tuple[list, list, list]) -> int:
    """``_stream_need_mib`` priced at what a streamed encode holds: an input embedding kept on the host stays off the
    card, and the margin is the streamed encode's (an OOM still retries without the lookahead, then on the CPU)."""
    resident, containers, layers = parts
    biggest = max(_tensors_mib([layer]) for layer in layers)
    return (
        _tensors_mib(resident, skip_host_embedding = True)
        + _tensors_mib(containers, recurse = False, skip_host_embedding = True)
        + 2 * biggest
        + STREAM_ENCODE_FIT_MARGIN_MIB
    )


# "0": the fit tier keeps only a Linux file-view table on the host (Windows 8 GB cards then encode on the CPU).
FIT_HOST_TABLE_ENV = "UNSLOTH_LTX25_TE_FIT_HOST_TABLE"


def _hold_embedding_on_host(config: dict, model: Any, device: str) -> None:
    """What ``_run_encode`` does before a card encode, done before the plan prices the streamed need. The fit tier makes
    no host copy, so a table that is not a file view (every table on Windows) may stay on the host too."""
    if "_embed_host_bytes" in config or not _discrete_card(device) or not _onloads_whole(model):
        return
    from core.inference.diffusion_te_embed_host import keep_on_host

    held = keep_on_host(model)
    if not held and (os.environ.get(FIT_HOST_TABLE_ENV) or "").strip() != "0":
        held = keep_on_host(model, mapped_only = False)
    config["_embed_host_bytes"] = held


def _this_device() -> str:
    return "this Mac" if sys.platform == "darwin" else "this device"


def _shares_ram(device: Any) -> bool:
    if str(device).split(":", 1)[0] != "cuda":
        return False
    from core.inference.host_pinning import rocm_is_integrated
    return bool(rocm_is_integrated(device))


def _staged_from_file(config: dict) -> bool:
    """Only ``video_ltx25.stage_encoder_on_apple`` loads a non-resident encoder on MPS, and only ``stage_encoder_on_linux``
    a ``hosted_only`` one on CUDA."""
    kind = str(config.get("device")).split(":", 1)[0]
    return not config.get("resident") and (
        kind == "mps" or (kind == "cuda" and bool(config.get("hosted_only")))
    )


def _staged_parts(config: dict, model: Any) -> Optional[tuple[list, list, list]]:
    if (os.environ.get(STREAM_ENCODE_ENV) or "").strip() == "0":
        return None
    try:
        parts = _stream_parts(model)
        if parts is not None and "_embed_host_bytes" not in config and _onloads_whole(model):
            from core.inference.diffusion_te_embed_host import keep_on_host
            config["_embed_host_bytes"] = keep_on_host(model, mapped_only = False)
        return parts
    except Exception:  # noqa: BLE001 - whole onload instead
        return None


def _encode_plan(
    config: dict,
    model: Any,
    server_reserved_mib: Optional[int] = None,
) -> tuple[str, Optional[tuple[list, list, list]]]:
    """``(device, parts)``: an encoder too big to onload whole streams its layers (``parts`` set) instead of CPU.
    A card short of the conservative streamed need streams at the measured need before it falls back to the CPU
    (8 GB cards: a 500 s CPU encode against about 20 s streamed)."""
    config.pop("_plan", None)
    if _staged_from_file(config):
        return str(config["device"]), _staged_parts(config, model)
    device = _encode_device(config, model, server_reserved_mib)
    configured = str(config["device"])
    if device != "cpu" or configured.split(":", 1)[0] not in ("cuda", "xpu"):
        return device, None
    if config.get("resident") or (os.environ.get(STREAM_ENCODE_ENV) or "").strip() == "0":
        return device, None
    try:
        parts = _stream_parts(model)
        if parts is None:
            return device, None
        room = _encode_room_mib(config, server_reserved_mib)
        if room is None:
            return device, None
        need = _stream_need_mib(parts)
        if room >= need:
            return configured, parts
        plan: dict = {"room_mib": int(room), "stream_need_mib": int(need)}
        config["_plan"] = plan
        if (os.environ.get(STREAM_FIT_ENV) or "").strip() == "0":
            return device, None
        _hold_embedding_on_host(config, model, configured)
        fit = _stream_fit_need_mib(parts)
        plan["stream_fit_need_mib"] = int(fit)
        if room < fit:
            return device, None
        plan["stream_fit"] = True
    except Exception:  # noqa: BLE001
        return device, None
    return configured, parts


def _stream_need_mib_or_none(config: dict, model: Any) -> Optional[int]:
    if config.get("resident") or (os.environ.get(STREAM_ENCODE_ENV) or "").strip() == "0":
        return None
    if str(config.get("device") or "").split(":", 1)[0] not in ("cuda", "xpu"):
        return None
    try:
        parts = _stream_parts(model)
        return None if parts is None else _stream_need_mib(parts)
    except Exception:  # noqa: BLE001
        return None


def _stream_fit_need_mib_or_none(config: dict, model: Any) -> Optional[int]:
    """The fit tier's price for ``video_ltx25.lend_resident_dit_for_encode``: a room this large streams without the
    companions parked. Before the first card encode holds the input table on the host this still counts it (an upper
    bound of what ``_encode_plan`` asks); None when the tier is off."""
    if (os.environ.get(STREAM_FIT_ENV) or "").strip() == "0":
        return None
    if _stream_need_mib_or_none(config, model) is None:
        return None
    try:
        parts = _stream_parts(model)
        return None if parts is None else _stream_fit_need_mib(parts)
    except Exception:  # noqa: BLE001
        return None


STREAM_ENCODE_ENV = "UNSLOTH_LTX25_TE_STREAM"


def _to_device(tensor: Any, device: Any) -> Any:
    """Device copy; non-blocking from pinned memory (same-stream reader, host copy never written)."""
    try:
        pinned = tensor.device.type == "cpu" and tensor.is_pinned()
    except Exception:  # noqa: BLE001
        pinned = False
    return tensor.to(device, copy = True, non_blocking = pinned)


# ROCm's direct copy from file-backed pages stalls on a short host, so mapped weights bounce through a small buffer.
ROCM_BOUNCE_ENV = "UNSLOTH_LTX25_TE_ROCM_BOUNCE"
_BOUNCE_BYTES = 64 << 20
_BOUNCE = {"on": False}
_BOUNCED = {"bytes": 0}


def _bounce_for_encode(model: Any, device: Any) -> bool:
    if not _rocm_bounce_wanted(device):
        return False
    if (os.environ.get(ROCM_BOUNCE_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
        "force",
    ):
        return True
    try:
        # Mapped tensors count (unlike _owned_tensors); MemAvailable counts cached file pages as free, so two copies.
        return not _host_fits(_onload_host_tensors(model), copies = 2, floor_only = True)
    except Exception:  # noqa: BLE001
        return True


def _onload_host_tensors(model: Any) -> list:
    from core.inference.diffusion_te_embed_host import is_host_embedding

    seen: set = set()
    out: list = []
    for module in model.modules():
        if is_host_embedding(module):
            continue
        for tensor in (*module._parameters.values(), *module._buffers.values()):
            if tensor is None or tensor.device.type != "cpu" or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            out.append(tensor)
    return out


def _rocm_bounce_wanted(device: Any) -> bool:
    if (os.environ.get(ROCM_BOUNCE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if not sys.platform.startswith("linux") or str(device).split(":", 1)[0] != "cuda":
        return False
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
        return is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


def _file_backed_spans(maps_path: str = "/proc/self/maps") -> list:
    spans = []
    try:
        with open(maps_path, "r", encoding = "utf-8", errors = "replace") as fh:
            for line in fh:
                fields = line.split(None, 5)
                if len(fields) < 6 or fields[4] == "0" or not fields[5].strip().startswith("/"):
                    continue
                lo, _, hi = fields[0].partition("-")
                spans.append((int(lo, 16), int(hi, 16)))
    except (OSError, ValueError):
        return []
    spans.sort()
    return spans


def _in_spans(spans: list, address: int) -> bool:
    import bisect
    i = bisect.bisect_right(spans, (address, float("inf"))) - 1
    return i >= 0 and spans[i][0] <= address < spans[i][1]


_FILE: dict = {"reader": None, "pace": None}


def _host_tensors(model: Any) -> Any:
    yield from _onload_host_tensors(model)


@contextlib.contextmanager
def _file_reads(model: Any, wanted: bool) -> Any:
    """Cold mapped weights are read from the file during the encode; the pace it learns carries to the next one."""
    reader = None
    if wanted:
        from core.inference.pinned_file_read import pinned_file_reader

        # Through a generator: a model that cannot be listed encodes without the reader.
        reader = pinned_file_reader(_host_tensors(model), _FILE["pace"])
    _FILE["reader"] = reader
    try:
        yield
    finally:
        _FILE["reader"] = None
        if reader is not None:
            _FILE["pace"] = reader.pace
            reader.close()


def _file_copy(tensor: Any) -> Any:
    reader = _FILE["reader"]
    return reader.copy(tensor) if reader is not None else None


def _bounced_to_device(tensor: Any, device: Any, bounce: Any) -> Any:
    import torch

    out = torch.empty_like(tensor, device = device)
    src = tensor.reshape(-1).view(torch.uint8)
    dst = out.reshape(-1).view(torch.uint8)
    step = bounce.numel()
    for start in range(0, src.numel(), step):
        part = src[start : start + step]
        stage = bounce[: part.numel()]
        reader = _FILE["reader"]
        if reader is None or not reader.fill(stage, part):
            stage.copy_(part)
        # Pageable source: the copy returns once the card has the bytes, so the buffer is reusable.
        dst[start : start + part.numel()].copy_(stage)
    _BOUNCED["bytes"] += src.numel()
    return out


def _onloads_whole(model: Any) -> bool:
    import torch
    try:
        return all(type(m)._apply is torch.nn.Module._apply for m in model.modules())
    except Exception:  # noqa: BLE001
        return False


def _discrete_card(device: Any) -> bool:
    """A CUDA card with its own memory; on unified memory (Apple, Jetson, Strix Halo) a kept host copy would hold the encoder twice."""
    if str(device).split(":", 1)[0] != "cuda":
        return False
    try:
        from core.inference.host_pinning import host_pinning_allowed
        return bool(host_pinning_allowed(device))
    except Exception:  # noqa: BLE001
        return False


PIN_HOST_ENV = "UNSLOTH_LTX25_TE_PIN"


def _pin_host_copy(model: Any, config: dict) -> int:
    if config.get("resident") or (os.environ.get(PIN_HOST_ENV) or "").strip() == "0":
        return 0
    device = str(config.get("device") or "")
    if not device.startswith("cuda"):
        return 0
    try:
        from core.inference.diffusion_memory import (
            _exact_pin_supported,
            _named_buffers,
            _pin_host_weights,
            wsl2_pins_for,
        )

        wsl2_pins_for(video = True)  # the server's switch does not reach this process
        if not _exact_pin_supported(device):
            return 0
        from core.inference.diffusion_te_embed_host import is_host_embedding

        skip = {
            f"{prefix}.{name}" if prefix else name
            for prefix, sub in model.named_modules()
            if is_host_embedding(sub)
            for name, _ in sub.named_parameters(recurse = False)
        }
        host = {
            name: p.data
            for name, p in model.named_parameters()
            if p.device.type == "cpu" and name not in skip
        }
        buffers = {name: b for name, b in _named_buffers(model) if b.device.type == "cpu"}
        if not _pin_fits_twice(
            list(host.values()) + list(buffers.values()), _widened_table_bytes(model)
        ):
            return 0
        return int(
            _pin_host_weights(model, host, None, buffer_host = buffers, exact = True, device = device)
            or 0
        )
    except Exception as exc:  # noqa: BLE001
        print(f"video.ltx25_te: host copy left pageable ({exc})", file = sys.stderr, flush = True)
        return 0


# ``0``: own the host copy only when all of it fits above the floor (a short host then rereads the file every prompt).
OWN_PARTIAL_ENV = "UNSLOTH_LTX25_TE_OWN_PARTIAL"
ROCM_OWN_HOST_ENV = "UNSLOTH_LTX25_TE_ROCM_OWN_HOST"
# A smaller remainder above the floor is not worth a pass over the weights.
_OWN_PARTIAL_MIN_BYTES = 256 << 20
# Server anon-RSS share (a baked LoRA: unevictable, still growing) past which a partial copy keeps the full pin reserve.
_SERVER_ANON_HEAVY_SHARE = 0.25
_SERVER_ANON_MIB: list = [None]
# On the model: data_ptr -> bytes of each host tensor this process owns (a clone made here).
_OWNED_ATTR = "_unsloth_ltx25_owned_host"


def _own_partial_enabled() -> bool:
    return (os.environ.get(OWN_PARTIAL_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _rocm_own_host_forced() -> bool:
    return (os.environ.get(ROCM_OWN_HOST_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
        "force",
    )


def _keep_shared_mappings() -> bool:
    if _rocm_own_host_forced():
        return False
    try:
        from core.inference.rocm_shared_mapping import shared_mapping_wanted
        return bool(shared_mapping_wanted())
    except Exception:  # noqa: BLE001
        return False


def _shared_file_maps(maps_path: str = "/proc/self/maps") -> list[tuple[int, int]]:
    raw: list[tuple[int, int, int, str, int]] = []
    try:
        with open(maps_path, "r", encoding = "utf-8", errors = "replace", newline = "\n") as fh:
            for line in fh:
                fields = line.split(None, 5)
                if len(fields) < 6:
                    continue
                perms, path = fields[1], fields[5].rstrip("\n")
                if (
                    len(perms) < 4
                    or perms[3] != "s"
                    or not path.startswith("/")
                    or fields[4] == "0"
                    or path.endswith(" (deleted)")
                ):
                    continue
                lo, _, hi = fields[0].partition("-")
                raw.append((int(lo, 16), int(hi, 16), int(fields[2], 16), path, int(fields[4])))
    except (OSError, ValueError):
        return []
    if not raw:
        return []
    raw.sort()
    merged: list[list[Any]] = [list(raw[0])]
    for lo, hi, offset, path, inode in raw[1:]:
        prev = merged[-1]
        if (
            prev[1] == lo
            and prev[3] == path
            and prev[4] == inode
            and prev[2] + (prev[1] - prev[0]) == offset
        ):
            prev[1] = hi
        else:
            merged.append([lo, hi, offset, path, inode])
    return [(int(entry[0]), int(entry[1])) for entry in merged]


def _in_shared_file_map(tensor: Any, shared_maps: list[tuple[int, int]]) -> bool:
    if not shared_maps:
        return False
    try:
        import bisect

        from core.inference.rocm_shared_mapping import _plain, _span_bytes

        data = _plain(tensor)
        if data.device.type != "cpu":
            return False
        span = _span_bytes(data)
        if span <= 0:
            return False
        start = int(data.data_ptr())
        end = start + span
        idx = bisect.bisect_right(shared_maps, (start, float("inf"))) - 1
        return idx >= 0 and shared_maps[idx][0] <= start and end <= shared_maps[idx][1]
    except Exception:  # noqa: BLE001
        return False


def _shared_bytes(model: Any) -> int:
    shared_maps = _shared_file_maps()
    seen: set = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.device.type != "cpu" or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        if _in_shared_file_map(tensor, shared_maps):
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


def _owned_map(model: Any) -> dict:
    state = getattr(model, "__dict__", None)
    if not isinstance(state, dict):
        return {}
    return state.setdefault(_OWNED_ATTR, {})


def _owned_bytes(model: Any) -> int:
    return int(sum(_owned_map(model).values()))


def _server_anon_heavy(server_anon_mib: Optional[int]) -> bool:
    if server_anon_mib is None:
        return False
    from core.inference.diffusion_memory import _host_ram_capacity_mib

    total = _host_ram_capacity_mib()
    return bool(total) and int(server_anon_mib) >= int(total) * _SERVER_ANON_HEAVY_SHARE


_STOP: dict = {"upto": None, "id": 0}


class _Stopped(BaseException):
    """Raised for a server Stop. Not an Exception, so no fallback below can swallow it."""


def _check_stop(*_hook_args: Any) -> None:
    upto = _STOP["upto"]
    if upto is not None and upto.value >= _STOP["id"]:
        raise _Stopped


def _stop_checks() -> Any:
    if _STOP["upto"] is None:
        return _no_context()
    from torch.nn.modules.module import register_module_forward_pre_hook
    return register_module_forward_pre_hook(_check_stop)


def _own_host_copy(model: Any, server_anon_mib: Optional[int] = None) -> bool:
    """Copy host weights off the checkpoint's file mapping before the card encodes: kept mapped, the server's pins
    evict the pages and each onload re-reads 23 GB. A short host copies what fits above its pin reserve and later calls
    copy more; True once every host tensor is owned."""
    import torch

    from core.inference.diffusion_te_embed_host import is_host_embedding

    if server_anon_mib is None:
        server_anon_mib = _SERVER_ANON_MIB[0]
    owned = _owned_map(model)
    widened = _widened_table_bytes(model)
    pending = [t for t in _owned_tensors(model) if t.data_ptr() not in owned]
    if not pending:
        return True
    pending_ids = {id(t) for t in pending}
    budget: Optional[int] = None
    if not _host_fits(pending, copies = 1, floor_only = True, widened_bytes = widened):
        room = _host_room_bytes(
            floor_only = not _server_anon_heavy(server_anon_mib), widened_bytes = widened
        )
        if not _own_partial_enabled() or room is None or room < _OWN_PARTIAL_MIN_BYTES:
            return False
        budget = int(room)
    try:
        done: dict = {}
        spent = 0
        with torch.no_grad():
            for module in model.modules():
                if is_host_embedding(module):
                    continue
                for table in (module._parameters, module._buffers):
                    for key, tensor in list(table.items()):
                        if tensor is None or tensor.device.type != "cpu":
                            continue
                        if id(tensor) in done:
                            if not isinstance(tensor, torch.nn.Parameter):
                                table[key] = done[id(tensor)]
                            continue
                        if id(tensor) not in pending_ids or tensor.data_ptr() in owned:
                            continue
                        size = int(tensor.numel()) * int(tensor.element_size())
                        if budget is not None and spent + size > budget:
                            continue
                        _check_stop()
                        spent += size
                        if isinstance(tensor, torch.nn.Parameter):
                            done[id(tensor)] = tensor
                            fresh = _file_copy(tensor.data)
                            tensor.data = tensor.data.clone() if fresh is None else fresh
                            owned[tensor.data_ptr()] = size
                            continue
                        fresh = _file_copy(tensor)
                        done[id(tensor)] = tensor.clone() if fresh is None else fresh
                        owned[done[id(tensor)].data_ptr()] = size
                        table[key] = done[id(tensor)]
        return budget is None or all(t.data_ptr() in owned for t in _owned_tensors(model))
    except Exception as exc:  # noqa: BLE001
        print(f"video.ltx25_te: host copy left mapped ({exc})", file = sys.stderr, flush = True)
        return False


def _owned_tensors(model: Any) -> list:
    from core.inference.diffusion_te_embed_host import is_host_embedding

    shared_maps = _shared_file_maps() if _keep_shared_mappings() else []
    seen: set = set()
    out: list = []
    if not callable(getattr(model, "modules", None)):
        tables = [list(model.parameters()) + list(model.buffers())]
    else:
        tables = [
            list(module._parameters.values()) + list(module._buffers.values())
            for module in model.modules()
            if not is_host_embedding(module)
        ]
    for table in tables:
        for tensor in table:
            if tensor is None or tensor.device.type != "cpu" or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            if shared_maps and _in_shared_file_map(tensor, shared_maps):
                continue
            out.append(tensor)
    return out


def _pin_fits_twice(tensors: list, widened_bytes: int = 0) -> bool:
    """Whether host RAM holds a second copy above the pin reserve: the pinned chunks fill before the pageable copy frees
    (24.9 -> 42.7 GB on an A100 host), and without that room encodes took 70-80 s instead of 22 s."""
    return _host_fits(tensors, copies = 2, widened_bytes = widened_bytes)


def _widened_table_bytes(model: Any) -> int:
    import torch

    from core.inference.diffusion_te_embed_host import WIDEN_ATTR
    try:
        emb = model.get_input_embeddings()
        dtype = getattr(emb, "__dict__", {}).get(WIDEN_ATTR)
        if dtype is None:
            return 0
        return int(emb.weight.numel()) * torch.empty((), dtype = dtype).element_size()
    except Exception:  # noqa: BLE001
        return 0


def _host_headroom(floor_only: bool) -> Optional[tuple[int, int]]:
    """(usable host bytes, reserve bytes), or None when host RAM cannot be read."""
    from core.inference.diffusion_memory import (
        _PIN_RESERVE_FRACTION,
        _PIN_RESERVE_MIN_BYTES,
        _available_system_memory_mib,
        _host_ram_capacity_mib,
        _windows_commit_headroom_mib,
    )

    available, total = _available_system_memory_mib(), _host_ram_capacity_mib()
    if available is None or total is None:
        return None
    if sys.platform == "win32":
        # Private weight clones charge Windows commit, which physical available RAM does not see (#13432).
        commit = _windows_commit_headroom_mib()
        if commit is None:
            return None
        available = min(int(available), int(commit))
    reserve = (
        _PIN_RESERVE_MIN_BYTES
        if floor_only
        else max(_PIN_RESERVE_MIN_BYTES, int((int(total) << 20) * _PIN_RESERVE_FRACTION))
    )
    return int(available) << 20, int(reserve)


def _host_fits(
    tensors: list,
    copies: int,
    floor_only: bool = False,
    widened_bytes: int = 0,
) -> bool:
    """Whether host RAM holds ``copies`` more copies above the pin reserve. ``floor_only`` keeps only the fixed floor: mapped
    pages are dropped first under pressure and refault at disk IOPS (24-54 s an encode vs 4 s owned on a 52 GB L4 host)."""
    headroom = _host_headroom(floor_only)
    if headroom is None:
        return False
    available, reserve = headroom
    need = sum(int(t.numel()) * int(t.element_size()) for t in tensors)
    held = int(widened_bytes)
    return available - held - int(copies) * (need + held) >= reserve


def _host_room_bytes(floor_only: bool, widened_bytes: int = 0) -> Optional[int]:
    """The largest single copy ``_host_fits(..., copies = 1)`` admits, or None when host RAM cannot be read."""
    headroom = _host_headroom(floor_only)
    if headroom is None:
        return None
    available, reserve = headroom
    held = int(widened_bytes)
    return available - 2 * held - reserve


class _Onload:
    """Moves modules' tensors to a device and back: parameters keep identity (``.data`` swaps, a tied weight moves once);
    host tensors are restored, not copied back."""

    def __init__(
        self,
        device: Any,
        ready: Optional[dict] = None,
    ) -> None:
        self.device = device
        self.saved: list = []
        self.moved: dict = {}
        # id(tensor) -> (host data_ptr, device copy); a moved host storage falls back to a plain copy.
        self.ready = ready or {}
        self._spans: Optional[list] = None
        self._bounce: Any = None

    def _mapped_source(self, tensor: Any) -> bool:
        if self._spans is None:
            self._spans = _file_backed_spans() if _BOUNCE["on"] else []
        if not self._spans:
            return False
        try:
            if tensor.device.type != "cpu" or tensor.is_pinned() or not tensor.is_contiguous():
                return False
            return tensor.numel() > 0 and _in_spans(self._spans, int(tensor.data_ptr()))
        except Exception:  # noqa: BLE001
            return False

    def _copy(self, key: int, tensor: Any) -> Any:
        _check_stop()
        hit = self.ready.get(key)
        if hit is not None and hit[0] == tensor.data_ptr():
            return hit[1]
        reader = _FILE["reader"]
        # Bounded buffer: a whole second copy of an embedding does not fit a short host.
        if self._mapped_source(tensor) or (reader is not None and reader.wants(tensor)):
            import torch
            if self._bounce is None:
                self._bounce = torch.empty(_BOUNCE_BYTES, dtype = torch.uint8)
            return _bounced_to_device(tensor, self.device, self._bounce)
        return _to_device(tensor, self.device)

    def add(
        self,
        modules: list,
        recurse: bool = True,
    ) -> None:
        import torch
        from core.inference.diffusion_te_embed_host import is_host_embedding
        for module in modules:
            for sub in module.modules() if recurse else (module,):
                if is_host_embedding(sub):
                    continue
                for table in _tensor_tables(sub):
                    for key, tensor in list(table.items()):
                        if tensor is None:
                            continue
                        if isinstance(tensor, torch.nn.Parameter):
                            if id(tensor) not in self.moved:
                                self.moved[id(tensor)] = tensor
                                self.saved.append((tensor, None, None, tensor.data))
                                tensor.data = self._copy(id(tensor), tensor.data)
                            continue
                        moved = self.moved.get(id(tensor))
                        if moved is None:
                            moved = self._copy(id(tensor), tensor)
                            self.moved[id(tensor)] = moved
                        self.saved.append((None, table, key, tensor))
                        table[key] = moved

    def restore(self) -> None:
        while self.saved:
            param, table, key, original = self.saved.pop()
            if param is not None:
                param.data = original
            else:
                table[key] = original
        self.moved.clear()


PREFETCH_ENV = "UNSLOTH_LTX25_TE_PREFETCH"


def _host_sources(module: Any) -> Optional[list]:
    """``(id, host data)`` per tensor ``_Onload`` moves, or None unless all are pinned (only pinned copies async)."""
    import torch

    seen: set = set()
    sources: list = []
    for sub in module.modules():
        for table in _tensor_tables(sub):
            for tensor in table.values():
                if tensor is None or id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                data = tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor
                if data.device.type != "cpu" or not data.is_pinned():
                    return None
                sources.append((id(tensor), data))
    return sources or None


class _CudaUploads:
    def __init__(self, device: Any) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self._stream: Any = None

    @property
    def stream(self) -> Any:
        if self._stream is None:
            self._stream = self.torch.cuda.Stream(device = self.device)
        return self._stream

    def _compute(self) -> Any:
        return self.torch.cuda.current_stream(self.device)

    def fence(self, events: list) -> None:
        for event in events:
            self.stream.wait_event(event)

    def upload(self, sources: list) -> tuple[dict, Any]:
        torch = self.torch
        with torch.cuda.stream(self.stream):
            copies = {
                key: (data.data_ptr(), data.to(self.device, non_blocking = True))
                for key, data in sources
            }
            ready = torch.cuda.Event()
            ready.record(self.stream)
        return copies, ready

    def wait_ready(self, ready: Any) -> None:
        self._compute().wait_event(ready)

    def done(self) -> Any:
        event = self.torch.cuda.Event()
        event.record(self._compute())
        return event

    def drain(self) -> None:
        if self._stream is None:
            return
        self._stream.wait_stream(self._compute())
        self._stream.synchronize()


def _lookahead_ops(device: str) -> Any:
    if (os.environ.get(PREFETCH_ENV) or "").strip() == "0":
        return None
    if str(device).split(":", 1)[0] != "cuda":
        return None
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return None
        return _CudaUploads(device)
    except Exception:  # noqa: BLE001
        return None


class _Lookahead:
    """Layer i+1 uploads while layer i computes; at most two layers are resident (priced by ``_stream_need_mib``).
    A layer's buffers free only after the copy stream waits on its compute, so the allocator cannot reuse them early."""

    def __init__(self, layers: list, ops: Any) -> None:
        self.ops = ops
        self.order = {id(layer): i for i, layer in enumerate(layers)}
        self.sources = [_host_sources(layer) for layer in layers]
        self.pending: dict = {}
        self.retired: list = []
        self.layers = 0

    def issue(self, index: int) -> None:
        if index >= len(self.sources) or self.pending or self.sources[index] is None:
            return
        self.ops.fence([done for done, _copies in self.retired])
        self.retired.clear()
        self.pending[index] = self.ops.upload(self.sources[index])
        self.layers += 1

    def take(self, module: Any) -> Optional[dict]:
        index = self.order.get(id(module))
        entry = self.pending.pop(index, None) if index is not None else None
        # An out-of-order layer's upload is dropped, never read.
        self.pending.clear()
        if entry is not None:
            self.ops.wait_ready(entry[1])
        if index is not None:
            self.issue(index + 1)
        return entry[0] if entry is not None else None

    def retire(self, copies: dict) -> None:
        self.retired.append((self.ops.done(), copies))

    def close(self) -> None:
        self.ops.drain()
        self.pending.clear()
        self.retired.clear()


def _streamed(
    parts: tuple[list, list, list],
    device: str,
    stats: Optional[dict] = None,
    share: int = 1,
) -> Any:
    """Context: resident modules on ``device`` for the encode, each decoder layer only while it runs; ``share`` passes reuse one upload."""
    import contextlib

    resident, containers, layers = parts
    share = max(1, int(share))

    @contextlib.contextmanager
    def _ctx():
        base = _Onload(device)
        handles: list = []
        live: dict = {}
        ahead: Optional[_Lookahead] = None
        try:
            base.add(resident)
            base.add(containers, recurse = False)
            ops = _lookahead_ops(device) if stats is None or not stats.get("no_prefetch") else None
            if ops is not None:
                ahead = _Lookahead(layers, ops)
                if all(s is None for s in ahead.sources):
                    ahead = None
                else:
                    ahead.issue(0)

            passes: dict = {}

            def before(module: Any, _args: Any) -> None:
                if id(module) in live:
                    return  # a shared layer still on the card for the next row
                copies = ahead.take(module) if ahead is not None else None
                onload = _Onload(device, copies)
                live[id(module)] = onload
                onload.add([module])
                if stats is not None:
                    stats["layer_onloads"] = stats.get("layer_onloads", 0) + 1

            def after(module: Any, _args: Any, _output: Any) -> None:
                if id(module) not in live:
                    return
                passes[id(module)] = passes.get(id(module), 0) + 1
                if passes[id(module)] < share:
                    return
                passes.pop(id(module), None)
                onload = live.pop(id(module))
                onload.restore()
                if ahead is not None and onload.ready:
                    ahead.retire(onload.ready)

            for layer in layers:
                handles.append(layer.register_forward_pre_hook(before))
                handles.append(layer.register_forward_hook(after, always_call = True))
            yield
        finally:
            for handle in handles:
                handle.remove()
            for onload in live.values():
                onload.restore()
            try:
                if ahead is not None:
                    ahead.close()
                    if stats is not None:
                        stats["prefetched_layers"] = ahead.layers
            finally:
                base.restore()

    return _ctx()


def _memory_stats(device: str) -> dict:
    stats: dict = {}
    try:
        import torch
        if str(device).startswith("cuda") and torch.cuda.is_available():
            dev = torch.device(device)
            stats["gpu_peak_allocated_mib"] = torch.cuda.max_memory_allocated(dev) >> 20
            stats["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved(dev) >> 20
            stats["gpu_allocated_mib"] = torch.cuda.memory_allocated(dev) >> 20
            torch.cuda.reset_peak_memory_stats(dev)
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        stats["host_rss_mib"] = info.rss >> 20
        if getattr(info, "peak_wset", None):
            stats["host_peak_rss_mib"] = info.peak_wset >> 20
    except Exception:  # noqa: BLE001
        pass
    try:
        import resource

        # ru_maxrss is KiB on Linux but bytes on macOS.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["host_peak_rss_mib"] = peak >> (20 if sys.platform == "darwin" else 10)
        if "host_rss_mib" not in stats:
            with open("/proc/self/statm", encoding = "ascii") as fh:
                stats["host_rss_mib"] = (
                    int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                ) >> 20
    except Exception:  # noqa: BLE001
        pass
    return stats


def _compute_dtype(model: Any) -> Any:
    """Compute dtype: ``model.dtype`` is the input embedding's, which a float32 load may leave narrow (rows widened)."""
    from core.inference.diffusion_te_embed_host import WIDEN_ATTR

    try:
        widened = getattr(model.get_input_embeddings(), "__dict__", {}).get(WIDEN_ATTR)
    except Exception:  # noqa: BLE001
        widened = None
    return widened if widened is not None else model.dtype


def _pack_hidden_states(model: Any, ids: Any, mask: Any) -> Any:
    """Matches ``LTX2Pipeline._get_gemma_prompt_embeds``; ``use_cache = False`` skips a DynamicCache nothing reads."""
    import torch

    out = model(input_ids = ids, attention_mask = mask, output_hidden_states = True, use_cache = False)
    return torch.stack(out.hidden_states, dim = -1).flatten(2, 3).to(dtype = _compute_dtype(model))


def compact_valid_rows(embeds: Any, mask: Any) -> Any:
    """``[B, L, D]`` -> ``[valid rows, D]``, row-major over ``(B, L)`` as ``masked_scatter_`` refills it."""
    return embeds[mask.to(device = embeds.device).bool()]


def _truncate_dead_tail(tokenizer: Any, model: Any) -> dict:
    """All hidden states are read, so only the unused 262k-vocab logits head goes."""
    from core.inference.diffusion_te_truncate import truncate_text_encoders

    class _Probe:
        text_encoder = model

        @staticmethod
        def encode_prompt(prompt: str, device: Any = None) -> Any:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            inputs = tokenizer(
                [prompt],
                padding = "max_length",
                max_length = 32,
                truncation = True,
                add_special_tokens = True,
                return_tensors = "pt",
            )
            return _pack_hidden_states(
                model, inputs.input_ids.to(device), inputs.attention_mask.to(device)
            )

    return truncate_text_encoders(_Probe())


# ``0``: tokenize as Diffusers' LTX-2 pipelines do, where Gemma 4 prompts start without ``<bos>``.
BOS_ENV = "UNSLOTH_LTX25_TE_BOS"


def _bos_enabled() -> bool:
    return (os.environ.get(BOS_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def tokenize_prompts(tokenizer: Any, texts: list, max_len: int) -> Any:
    """Left-padded ``max_len`` ids and mask for ``texts``, each prompt starting with ``<bos>`` as ltx-core's
    ``LTXGemmaTokenizer`` does: Gemma 3's tokenizer adds it, Gemma 4's (LTX-2.5) does not, and without it every
    prompt token sits one position off the one the DiT was trained on. A tokenizer that already starts each prompt
    with ``<bos>`` gets the stock call (same ids)."""
    texts = [str(p).strip() for p in texts]

    def stock() -> Any:
        return tokenizer(
            texts,
            padding = "max_length",
            max_length = int(max_len),
            truncation = True,
            add_special_tokens = True,
            return_tensors = "pt",
        )

    bos = getattr(tokenizer, "bos_token_id", None)
    if not _bos_enabled() or bos is None:
        return stock()
    rows = tokenizer(
        texts, padding = False, truncation = True, max_length = int(max_len), add_special_tokens = True
    )["input_ids"]
    ids = [list(row) if row and row[0] == bos else [bos, *row][: int(max_len)] for row in rows]
    if all(list(a) == b for a, b in zip(rows, ids)):
        return stock()
    return tokenizer.pad(
        {"input_ids": ids},
        padding = "max_length",
        max_length = int(max_len),
        return_tensors = "pt",
        return_attention_mask = True,
    )


def _encode(
    tokenizer: Any, model: Any, config: dict, prompts: list, max_len: int
) -> tuple[Any, Any]:
    embeds, mask, _device = _encode_on(tokenizer, model, config, prompts, max_len)
    return embeds, mask


def _encode_on(
    tokenizer: Any,
    model: Any,
    config: dict,
    prompts: list,
    max_len: int,
    server_reserved_mib: Optional[int] = None,
    rows: bool = False,
) -> tuple[Any, Any, str]:
    """``rows``: each prompt is its own batch-1 forward under one onload; embeds and masks come back as lists."""
    resident = bool(config.get("resident"))
    _BOUNCED["bytes"] = 0
    device, stream = _encode_plan(config, model, server_reserved_mib)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _tokenize(texts: list) -> Any:
        return tokenize_prompts(tokenizer, texts, max_len)

    inputs = [_tokenize([p]) for p in prompts] if rows else _tokenize(prompts)
    config["_streamed"] = stream is not None
    config["_stream_stats"] = {}
    oom: Optional[str] = None
    try:
        embeds_host, mask_host = _run_encode(model, config, inputs, device, stream)
    except Exception as exc:
        if resident or device == "cpu" or not _is_out_of_memory(exc):
            raise
        oom = str(exc)
    if oom is not None and config["_stream_stats"].get("prefetched_layers"):
        _empty_accelerator_cache(device)
        print(
            f"video.ltx25_te: out of memory with the layer lookahead on {device} ({oom}); retrying without it",
            file = sys.stderr,
            flush = True,
        )
        config["_stream_stats"] = {"no_prefetch": True}
        oom = None
        try:
            embeds_host, mask_host = _run_encode(model, config, inputs, device, stream)
        except Exception as exc:
            if not _is_out_of_memory(exc):
                raise
            oom = str(exc)
    if oom is not None:
        # Outside the handler so the failed attempt's card tensors are freed; the server plans its denoise against the card.
        _empty_accelerator_cache(device)
        print(
            f"video.ltx25_te: out of memory encoding on {device} ({oom}); encoding on the CPU",
            file = sys.stderr,
            flush = True,
        )
        device, config["_streamed"] = "cpu", False
        embeds_host, mask_host = _run_encode(model, config, inputs, device, None)
    return embeds_host, mask_host, device


def _own_card_state(config: dict, value: int) -> None:
    """Tells the server whether the next prompt after the first render is encoded on the second card."""
    state = config.get("_own_state")
    if state is not None:
        state.value = value


def _drop_ahead(config: dict, refused: bool = False) -> None:
    ahead = config.pop("_own_ahead", None)
    _own_card_state(config, 0)
    if refused:
        config["_own_refused"] = True
    if ahead is not None:
        ahead["ready"].clear()
        _empty_accelerator_cache(ahead["card"])


def _copy_ahead(
    config: dict,
    model: Any,
    want: Optional[dict],
    paused: Any = None,
) -> None:
    """Copy the encoder to ``want``'s card, one tensor after the other, while the model still encodes from the host.
    ``paused()`` ends the pass, the next one goes on from there. A card without the room, or one that ran out of it, is
    not tried again: the encoder then runs beside the denoiser, as without a second card."""
    if want is None or config.get("_own_refused") or config.get("resident"):
        return  # resident: also while the card is held
    ahead = config.get("_own_ahead")
    if ahead is None:
        index = _card_index(want.get("device"), want.get("uuid"))
        card = f"cuda:{index}"
        if not _discrete_card(card) or not _onloads_whole(model):
            config["_own_refused"] = True
            return
        from core.inference.diffusion_te_embed_host import keep_on_host

        if not config.get("_embed_host_bytes"):
            config["_embed_host_bytes"] = keep_on_host(model, mapped_only = False)
        need = _tensors_mib([model], skip_host_embedding = True)
        room = _encode_room_mib(
            {"device": card, "vram_reserve_share": config.get("vram_reserve_share")}
        )
        fits = room is not None and room >= need + STREAM_ENCODE_FIT_MARGIN_MIB
        print(
            f"video.ltx25_te: {card} is free: the encoder {'moves to it' if fits else 'does not fit'} "
            f"(needs {need + STREAM_ENCODE_FIT_MARGIN_MIB} MiB, room {room} MiB)",
            file = sys.stderr,
            flush = True,
        )
        if not fits:
            _drop_ahead(config, refused = True)
            return
        ahead = {
            "card": card,
            "index": index,
            "need": need,
            "ready": {},
            "bytes": 0,
            "whole": False,
        }
        config["_own_ahead"] = ahead
    copier, ready = _Onload(ahead["card"]), ahead["ready"]
    try:
        with _file_reads(model, True):
            for tensor in _onload_host_tensors(model):
                data = tensor.data
                size = data.numel() * data.element_size()
                hit = ready.get(id(tensor))
                if hit is not None and hit[0] == data.data_ptr():
                    continue
                if paused is not None and paused():
                    return
                if hit is not None:
                    # An encode in between gave the host tensor a new home: never both copies on the card.
                    del ready[id(tensor)]
                    hit = None
                    ahead["bytes"] -= size
                ready[id(tensor)] = (data.data_ptr(), copier._copy(id(tensor), data))
                ahead["bytes"] += size
                if ahead["bytes"] >> 19 >= ahead["need"]:
                    _own_card_state(config, 1)
        ahead["whole"] = True
        _own_card_state(config, 1)
    except Exception as exc:
        if not _is_out_of_memory(exc):
            raise
        oom = True
    else:
        oom = False
    if oom:
        # Outside the handler: its traceback holds the copy that failed.
        _drop_ahead(config, refused = True)


def _settle_on_own_card(
    config: dict,
    model: Any,
    want: Optional[dict],
    now: bool = True,
) -> None:
    """Hold the encoder on ``want``'s card between prompts, or give that card back when the server stops asking for it.

    ``now`` is False in the first render after a load: its prompts are encoded beside the denoiser, and
    ``_copy_ahead`` moves the encoder afterwards. Later prompts wait for the rest of a move that is half done.
    The hold is one whole onload left open: the host keeps its file view, so leaving copies nothing."""
    if want is None:
        if config.get("_own_hold") is not None:
            _leave_own_card(config)
        elif config.get("_own_ahead") is not None:
            _drop_ahead(config)
        return
    ahead = config.get("_own_ahead")
    if config.get("_own_hold") is not None or not now or ahead is None:
        return
    if ahead["bytes"] >> 19 < ahead["need"]:
        return
    _copy_ahead(config, model, want)
    if config.get("_own_ahead") is None:
        return
    import torch

    card, hold = ahead["card"], _Onload(ahead["card"], ahead["ready"])
    try:
        hold.add([model])
    except BaseException as exc:
        hold.restore()
        if not _is_out_of_memory(exc):
            raise
        hold = None
    if hold is None:
        _drop_ahead(config, refused = True)
        return
    config.pop("_own_ahead")
    hold.ready = {}
    config["_own_home"] = {k: config.get(k) for k in ("device", "resident", "budget_mib")}
    config.update(_own_hold = hold, device = card, resident = True, budget_mib = None)
    torch.cuda.set_device(ahead["index"])
    print(f"video.ltx25_te: the encoder stays on {card}", file = sys.stderr, flush = True)


def _leave_own_card(config: dict) -> None:
    import torch

    hold, card = config.pop("_own_hold"), config["device"]
    config.update(config.pop("_own_home"))
    _own_card_state(config, 0)
    hold.restore()
    _empty_accelerator_cache(card)
    torch.cuda.set_device(torch.device(config["device"]).index or 0)
    print(f"video.ltx25_te: the encoder left {card}", file = sys.stderr, flush = True)


class _OwnCardLost(Exception):
    """The denoiser made no room for this prompt, and the second card cannot take it."""


def _encode_settled(
    config: dict,
    model: Any,
    want: Optional[dict],
    encode: Any,
    now: bool = True,
    only: bool = False,
) -> Any:
    """``encode()`` after ``_settle_on_own_card``; a card that has filled up since is given back and the prompt encoded
    beside the denoiser. With ``only`` the server has to make room there first."""
    _settle_on_own_card(config, model, want, now)
    if config.get("_own_hold") is not None:
        try:
            return encode()
        except Exception as exc:
            if not _is_out_of_memory(exc):
                raise
        config["_own_refused"] = True
        _leave_own_card(config)
    if only:
        raise _OwnCardLost
    return encode()


def _move_while_idle(config: dict, model: Any, want: dict, cmd_queue: Any) -> None:
    """The copies of ``_copy_ahead`` between two requests: a new request, or the end of the worker, waits for one tensor."""
    _STOP["id"] = sys.maxsize  # a Stop belongs to a request
    began = time.monotonic()
    before = (config.get("_own_ahead") or {}).get("bytes", 0)
    failed = None
    try:
        _copy_ahead(config, model, want, lambda: not cmd_queue.empty())
    except Exception as exc:  # noqa: BLE001 -- the encoder still runs beside the denoiser
        failed = str(exc)
    if failed is not None:
        _drop_ahead(config, refused = True)
        print(f"video.ltx25_te: the encoder does not move ({failed})", file = sys.stderr, flush = True)
    ahead = config.get("_own_ahead")
    if ahead is not None and ahead["bytes"] > before:
        print(
            f"video.ltx25_te: {ahead['bytes'] >> 20} of {ahead['need']} MiB on {ahead['card']} after "
            f"{time.monotonic() - began:.1f} s",
            file = sys.stderr,
            flush = True,
        )


# "0": the worker keeps its cached Metal memory between prompts, as before.
MPS_EMPTY_CACHE_ENV = "UNSLOTH_LTX25_TE_MPS_EMPTY_CACHE"


def _empty_accelerator_cache(device: Any) -> None:
    import torch

    kind = str(device).split(":", 1)[0]
    if kind == "mps":
        # Only this process can hand back its Metal heaps: the server's denoise and decode never reuse them.
        if (os.environ.get(MPS_EMPTY_CACHE_ENV) or "").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return
        from core.inference.diffusion_device import mps_synchronize

        mps_synchronize()
        torch.mps.empty_cache()
        return
    accel = getattr(torch, kind, None) if kind in ("cuda", "xpu") else None
    if accel is not None and accel.is_available():
        accel.empty_cache()


def _is_out_of_memory(exc: BaseException) -> bool:
    import torch
    kinds = tuple(
        k
        for k in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(k, type)
    )
    return (bool(kinds) and isinstance(exc, kinds)) or "out of memory" in str(exc).lower()


def _run_encode(model: Any, config: dict, inputs: Any, device: str, stream: Any) -> tuple[Any, Any]:
    with _file_reads(model, not config.get("resident") and device != "cpu"):
        return _run_encode_on(model, config, inputs, device, stream)


def _run_encode_on(
    model: Any, config: dict, inputs: Any, device: str, stream: Any
) -> tuple[Any, Any]:
    import torch

    resident = bool(config.get("resident"))
    onloaded = not resident and device != "cpu" and stream is None
    _BOUNCE["on"] = not resident and device != "cpu" and _bounce_for_encode(model, device)
    if not resident and device != "cpu" and _discrete_card(device):
        if "_embed_host_bytes" not in config and _onloads_whole(model):
            from core.inference.diffusion_te_embed_host import keep_on_host

            # Before the copies below, while the table is still the checkpoint's file view.
            config["_embed_host_bytes"] = keep_on_host(model)
        # The fit tier is a host as short as its card: no pinned or owned copy, the weights stay a reclaimable file
        # view (an owned copy took an 8 GB card's 30 GB host to its cgroup OOM killer on the second prompt).
        fit_tier = bool((config.get("_plan") or {}).get("stream_fit"))
        if config.get("_pin_host") and "_pinned_bytes" not in config and not fit_tier:
            config["_pinned_bytes"] = _pin_host_copy(model, config)
        if (
            not fit_tier
            and not config.get("_pinned_bytes")
            and not config.get("_owned_host")
            and not config.get("_shared_host")
        ):
            owned_done = _own_host_copy(model)
            owned_bytes = _owned_bytes(model)
            config["_owned_host"] = bool(owned_done and owned_bytes > 0)
            config["_owned_host_bytes"] = owned_bytes
            if owned_done and owned_bytes == 0:
                config["_shared_host"] = True
            if not config.get("_shared_logged") and _keep_shared_mappings():
                config["_shared_logged"] = True
                shared = _shared_bytes(model)
                if shared:
                    print(
                        f"video.ltx25_te: {shared >> 20} MiB of host weights stay on read-only shared "
                        f"mappings, no anonymous copy ({owned_bytes >> 20} MiB owned)",
                        file = sys.stderr,
                        flush = True,
                    )
    if config.get("_embed_host_bytes"):
        from core.inference.diffusion_te_embed_host import set_device
        set_device(model, device)
    # Onload copies host tensors up and restores by repointing: no 23 GB device-to-host copy per prompt.
    # Unified memory too: Module.to("cpu") would replace the file view with a private copy.
    repoints = _discrete_card(device) or _staged_from_file(config) or _shares_ram(device)
    whole = _Onload(device) if onloaded and repoints and _onloads_whole(model) else None
    try:
        if whole is None and onloaded:
            # Inside the try: a Module.to failing part way must still move every weight home for the CPU retry.
            model.to(device)
        if whole is not None:
            whole.add([model])
        stats = config.setdefault("_stream_stats", {})
        batched = (
            stream is not None
            and isinstance(inputs, list)
            and len(inputs) > 1
            and (os.environ.get(STREAM_ROWS_ENV) or "").strip() != "0"
        )
        for by_layer in (True, False) if batched else (False,):
            try:
                with (
                    _streamed(stream, device, stats, share = len(inputs) if by_layer else 1)
                    if stream is not None
                    else _no_context(),
                    torch.inference_mode(),
                ):
                    if by_layer:
                        rows = _forward_rows_streamed(model, config, inputs, device, stream[2])
                        stats["stream_rows"] = len(inputs)
                    elif isinstance(inputs, list):
                        rows = [_forward_to_host(model, config, row, device) for row in inputs]
                    else:
                        embeds_host, mask_host = _forward_to_host(model, config, inputs, device)
                break
            except _RowsDeclined as exc:
                print(
                    f"video.ltx25_te: layer-shared row encode declined ({exc}); one streamed pass per prompt",
                    file = sys.stderr,
                    flush = True,
                )
                stats.pop("layer_onloads", None)
    finally:
        if whole is not None:
            whole.restore()
        elif onloaded:
            model.to("cpu")
        # Give cached card memory back before the denoise; a resident worker otherwise holds ~1.7 GB through it.
        _empty_accelerator_cache(device)
    if isinstance(inputs, list):
        return [e for e, _m in rows], [m for _e, m in rows]
    return embeds_host, mask_host


STREAM_ROWS_ENV = "UNSLOTH_LTX25_TE_STREAM_BATCH"


class _RowsDeclined(RuntimeError):
    """The layer-shared row encode cannot reproduce ``_pack_hidden_states`` for this model; the caller reruns it."""


class _Aborted(BaseException):
    """Another row failed: unwinds a row parked between layers."""


class _Turns:
    """Rows take turns round robin at each streamed layer, so ``_streamed(share = rows)`` uploads each layer once."""

    def __init__(self, count: int) -> None:
        import threading

        self.cond = threading.Condition()
        self.turn = 0
        self.done = [False] * count
        self.error: Optional[BaseException] = None

    def _pass_on(self, row: int) -> None:
        count = len(self.done)
        self.turn = -1
        for step in range(1, count + 1):
            if not self.done[(row + step) % count]:
                self.turn = (row + step) % count
                break
        self.cond.notify_all()

    def _wait(self, row: int) -> None:
        self.cond.wait_for(lambda: self.turn == row or self.error is not None)
        if self.error is not None:
            raise _Aborted()

    def start(self, row: int) -> None:
        with self.cond:
            self._wait(row)

    def switch(self, row: int) -> None:
        with self.cond:
            self._pass_on(row)
            self._wait(row)

    def finish(self, row: int, error: Optional[BaseException]) -> None:
        with self.cond:
            self.done[row] = True
            if error is not None and not isinstance(error, _Aborted) and self.error is None:
                self.error = error
            self._pass_on(row)


def _forward_rows_streamed(
    model: Any, config: dict, inputs: list, device: str, layers: list
) -> list:
    """``[_forward_to_host(row) for row in inputs]`` under ``_streamed(share = len(inputs))``, outer loop by layer: rows park
    at each streamed layer, and states are stacked on the host exactly as ``_pack_hidden_states``, bit for bit."""
    import threading

    import torch

    stack = list(_decoder_layers(model))
    inner = getattr(model, "model", model)
    language = getattr(inner, "language_model", inner)
    turns = _Turns(len(inputs))
    local = threading.local()
    cuda_index = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        cuda_index = torch.cuda.current_device() if index is None else index

    def park(module: Any, _args: Any) -> None:
        row = getattr(local, "row", None)
        if row is not None:
            turns.switch(row)

    def record(module: Any, args: Any, kwargs: Any, output: Any) -> None:
        states = getattr(local, "states", None)
        if states is None:
            return
        if not states:
            states.append(local.keep(args[0] if args else kwargs["hidden_states"]))
        states.append(local.keep(output[0] if isinstance(output, tuple) else output))

    def record_last(module: Any, _args: Any, output: Any) -> None:
        # transformers ties hidden_states[-1] to the text model's last_hidden_state (after its final norm).
        if getattr(local, "states", None) is not None:
            local.last = getattr(output, "last_hidden_state", None)

    def run(row: int, results: list) -> None:
        error: Optional[BaseException] = None
        try:
            if cuda_index is not None:
                torch.cuda.set_device(cuda_index)
            turns.start(row)
            with torch.inference_mode():
                inputs_row = inputs[row]
                ids = inputs_row.input_ids.to(device)
                mask = inputs_row.attention_mask.to(device)
                compact = bool(config.get("_compact"))
                valid = mask.bool() if compact else None

                def keep(state: Any) -> Any:
                    return (state[valid] if compact else state).to("cpu")

                local.row, local.states, local.keep, local.last = row, [], keep, None
                out = model(
                    input_ids = ids, attention_mask = mask, output_hidden_states = False, use_cache = False
                )
                states, local.states, local.row = local.states, None, None
                last = (
                    local.last
                    if local.last is not None
                    else getattr(out, "last_hidden_state", None)
                )
                local.last = None
                if (
                    getattr(out, "hidden_states", None) is not None
                    or last is None
                    or len(states) != len(stack) + 1
                ):
                    raise _RowsDeclined(
                        f"{len(states)} recorded states for {len(stack)} layers, "
                        f"last_hidden_state {'missing' if last is None else 'present'}"
                    )
                states[-1] = keep(last)
                packed = torch.stack(states, dim = -1)
                packed = packed.flatten(1, 2) if compact else packed.flatten(2, 3)
                results[row] = (packed.to(dtype = _compute_dtype(model)), mask.to("cpu"))
        except BaseException as exc:  # noqa: BLE001 -- handed to the caller's thread
            error = exc
        finally:
            local.row = local.states = local.last = None
            turns.finish(row, error)
            error = None  # the traceback holds this frame: no cycle, so its card tensors free without gc

    results: list = [None] * len(inputs)
    handles = [layer.register_forward_pre_hook(park, prepend = True) for layer in layers]
    handles += [m.register_forward_hook(record, with_kwargs = True) for m in stack]
    if isinstance(language, torch.nn.Module) and language is not model:
        handles.append(language.register_forward_hook(record_last))
    threads = [
        threading.Thread(target = run, args = (row, results), name = f"ltx25-te-row-{row}", daemon = True)
        for row in range(len(inputs))
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        for handle in handles:
            handle.remove()
    error, turns.error = turns.error, None
    if error is not None:
        try:
            raise error
        finally:
            del error
    return results


def _forward_to_host(model: Any, config: dict, inputs: Any, device: str) -> tuple[Any, Any]:
    ids = inputs.input_ids.to(device)
    mask = inputs.attention_mask.to(device)
    embeds = _pack_hidden_states(model, ids, mask)
    if config.get("_compact"):
        # Valid rows only: the connectors zero padded rows before mixing tokens.
        embeds = compact_valid_rows(embeds, mask)
    embeds_host = embeds.to("cpu")
    mask_host = mask.to("cpu")
    del embeds
    return embeds_host, mask_host


def _no_context() -> Any:
    import contextlib
    return contextlib.nullcontext()


def _bind_device(config: dict) -> None:
    """Make the configured card current (not cuda:0), re-resolving the ordinal by the server's card UUID."""
    device = str(config.get("device") or "")
    if not config.get("bind_device") or not device.startswith("cuda"):
        return
    import torch

    index = _card_index(device, config.get("device_uuid"))
    config["device"] = f"cuda:{index}"
    torch.cuda.set_device(index)


def _card_index(device: Any, uuid: Optional[str]) -> int:
    import torch
    if uuid:
        for i in range(torch.cuda.device_count()):
            if str(torch.cuda.get_device_properties(i).uuid) == uuid:
                return i
    return torch.device(device).index or 0


def _resend_unshared_replies(queue: Any) -> None:
    """Send a reply as plain bytes when torch cannot share its tensors (a long temporary folder path leaves no room for
    a socket name). That fails in the queue's own thread and drops the reply. Call before the first ``put``."""
    report = getattr(queue, "_on_queue_feeder_error", None)

    def resend(exc: BaseException, reply: Any) -> None:
        if isinstance(reply, dict) and reply.get("type") == "embeds" and "inline_rows" not in reply:
            print(
                f"video.ltx25_te: the prompt's tensors could not be shared ({exc}); sending them as bytes from now on",
                file = sys.stderr,
                flush = True,
            )
            # Each failed share leaks a descriptor that keeps the tensor in /dev/shm: do not try again.
            queue._unsloth_inline_only = True
            try:
                _send_inline(queue, reply, _reply_rows(reply))
            except Exception as failed:  # noqa: BLE001 -- raising here ends the queue's thread
                error = f"LTX-2.5 text encoder could not send its result: {failed}"
                queue.put({"type": "error", "id": reply.get("id"), "error": error})
        elif report is not None:
            report(exc, reply)

    queue._on_queue_feeder_error = resend


def _reply_rows(reply: dict) -> list:
    return reply["rows"] if "rows" in reply else [(reply["embeds"], reply["mask"])]


def _send_conditioning(queue: Any, reply: dict) -> None:
    """Keep oversized replies off /dev/shm: torch's feeder-thread shm sharing drops them silently when it fails."""
    if getattr(queue, "_unsloth_inline_only", False) is True:
        _send_inline(queue, reply, _reply_rows(reply))
        return
    if sys.platform == "linux" and os.environ.get("UNSLOTH_LTX25_SHM_GUARD", "").strip() != "0":
        try:
            fs = os.statvfs("/dev/shm")
        except OSError:
            pass
        else:
            rows = _reply_rows(reply)
            unit = max(1, fs.f_frsize)
            blocks = sum(-(-t.untyped_storage().nbytes() // unit) for row in rows for t in row)
            if blocks + 1 > fs.f_bavail:
                _send_inline(queue, reply, rows)
                return
    queue.put(reply)


def _send_inline(queue: Any, reply: dict, rows: list) -> None:
    import torch

    chunk = 4 << 20
    for pair in rows:
        for t in pair:
            data = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            for start in range(0, max(1, data.size), chunk):
                queue.put(
                    {
                        "type": "conditioning_bytes",
                        "id": reply["id"],
                        "shape": tuple(t.shape),
                        "dtype": t.dtype,
                        "offset": start,
                        "data": data[start : start + chunk],
                    }
                )
    end = {k: v for k, v in reply.items() if k not in ("embeds", "mask", "rows")}
    queue.put(dict(end, inline_rows = len(rows) if "rows" in reply else 0))


def run_text_encoder_worker(*, cmd_queue: Any, resp_queue: Any, config: dict) -> None:
    if _BACKEND_PATH not in sys.path:
        sys.path.insert(0, _BACKEND_PATH)
    _resend_unshared_replies(resp_queue)
    try:
        _activate_sidecar(config.get("venv_dir") or "")
        _bind_device(config)
        from core._rocm_wide_head_sdpa import install_rocm_wide_head_sdpa_guard

        install_rocm_wide_head_sdpa_guard()
        tokenizer, model = _load(config)
        import transformers

        resp_queue.put(
            {
                "type": "ready",
                "transformers": transformers.__version__,
                "model_type": getattr(model.config, "model_type", None),
                "hidden_size": getattr(
                    getattr(model.config, "text_config", model.config), "hidden_size", None
                ),
                "resident": bool(config.get("resident")),
                "te_quant": config.get("te_quant") or None,
                # "hosted" (the unsloth file), "quantized_at_load" (built from the dense encoder) or None (bf16).
                "te_source": config.get("_te_source"),
                "weights_mib": _weights_mib_or_none(model),
                # video_ltx25.lend_resident_dit_for_encode lends resident denoiser blocks up to this.
                "stream_need_mib": _stream_need_mib_or_none(config, model),
                "stream_fit_need_mib": _stream_fit_need_mib_or_none(config, model),
                **_memory_stats(config.get("device") or ""),
            }
        )
    except Exception as exc:  # noqa: BLE001 -- every failure goes back to the server as a message
        resp_queue.put(
            {
                "type": "error",
                "error": f"LTX-2.5 text encoder failed to load: {exc}",
                "cache_miss": isinstance(exc, OSError) or isinstance(exc.__cause__, OSError),
                "stack": traceback.format_exc(limit = 20),
            }
        )
        return
    want: Optional[dict] = None
    while True:
        if want is not None:
            _move_while_idle(config, model, want, cmd_queue)
        msg = cmd_queue.get()
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "shutdown" or kind is None:
            return
        if kind != "encode":
            continue
        _STOP.update(upto = config.get("_stop_upto"), id = msg.get("id") or 0)
        want = msg.get("own_card")
        stopped = False
        try:
            config["_pin_host"] = bool(msg.get("pin_host"))
            anon = msg.get("server_anon_mib")
            _SERVER_ANON_MIB[0] = int(anon) if anon is not None else None
            config["_compact"] = bool(msg.get("compact"))
            rows = bool(msg.get("rows"))
            with _stop_checks():
                _check_stop()
                embeds, mask, device = _encode_settled(
                    config,
                    model,
                    msg.get("own_card"),
                    lambda: _encode_on(
                        tokenizer,
                        model,
                        config,
                        msg["prompts"],
                        msg.get("max_sequence_length") or 1024,
                        msg.get("server_reserved_mib"),
                        **({"rows": True} if rows else {}),
                    ),
                    now = bool(msg.get("own_card_now")),
                    only = bool(msg.get("own_card_only")),
                )
            _send_conditioning(
                resp_queue,
                {
                    "type": "embeds",
                    "id": msg.get("id"),
                    **(
                        {"rows": list(zip(embeds, mask))}
                        if rows
                        else {"embeds": embeds, "mask": mask}
                    ),
                    "compact": bool(config.get("_compact")),
                    "device": device,
                    "streamed": bool(config.get("_streamed")),
                    "own_card": config.get("_own_hold") is not None,
                    "prefetched_layers": int(
                        (config.get("_stream_stats") or {}).get("prefetched_layers") or 0
                    ),
                    "layer_onloads": int(
                        (config.get("_stream_stats") or {}).get("layer_onloads") or 0
                    ),
                    "stream_rows": int((config.get("_stream_stats") or {}).get("stream_rows") or 0),
                    "pinned_mib": int(config.get("_pinned_bytes") or 0) >> 20,
                    "owned_host": bool(config.get("_owned_host")),
                    "owned_host_mib": int(config.get("_owned_host_bytes") or 0) >> 20,
                    "embed_host_mib": int(config.get("_embed_host_bytes") or 0) >> 20,
                    "bounced_mib": int(_BOUNCED["bytes"]) >> 20,
                    **{f"plan_{k}": v for k, v in (config.get("_plan") or {}).items()},
                    **_memory_stats(config.get("device") or ""),
                },
            )
        except _Stopped:
            stopped = True
        except _OwnCardLost:
            resp_queue.put({"type": "own_card_lost", "id": msg.get("id")})
        except Exception as exc:  # noqa: BLE001 -- report, keep serving
            resp_queue.put(
                {
                    "type": "error",
                    "id": msg.get("id"),
                    "error": f"LTX-2.5 text encoder failed: {exc}",
                    "stack": traceback.format_exc(limit = 20),
                }
            )
        if stopped:
            # Outside the handler: its traceback held the stopped forward's card tensors.
            _empty_accelerator_cache(config.get("device") or "")
            resp_queue.put({"type": "stopped", "id": msg.get("id")})
