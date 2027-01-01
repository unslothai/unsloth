# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

KRON_ATTR = "_unsloth_kron_adapters"
# Adapters whose file held only LoKR modules, so diffusers has no PEFT adapter of that name.
KRON_ONLY_ATTR = "_unsloth_kron_only"
# Marks base weights to re-enable grad on unload: PEFT leaves them frozen, which changes torch.matmul's kernel.
REQUIRES_GRAD_ATTR = "_unsloth_lora_requires_grad"
_PREFIXES = ("diffusion_model.", "model.diffusion_model.", "transformer.")
_COMPONENT = re.compile(r"^(?:unet|text_encoder(?:_2)?)\.")
# Kohya / SimpleTuner keys write the layer path's dots as underscores.
_KOHYA_PREFIXES = ("lora_unet_", "lycoris_")
_LOKR_SUFFIXES = (
    "lokr_w1",
    "lokr_w2",
    "lokr_w1_a",
    "lokr_w1_b",
    "lokr_w2_a",
    "lokr_w2_b",
    "lokr_t2",
)
NORMALIZED_FAMILIES = ("anima", "krea-2", "moss-image")
QWEN21_FAMILY = "qwen-image-2.1"
# ai-toolkit fuses [gate; up] rows in img_mlp.gate_up; PEFT would drop them with only a log line.
_QWEN21_GATE_UP_KEY = re.compile(r"\.img_mlp\.gate_up\.(?:lora_(?:A|B|down|up)\.|alpha$)")
_QWEN21_GATE_UP = re.compile(
    r"^(.*\.img_mlp\.)gate_up\.(lora_[AB]\.(?:weight|bias)|lora_magnitude_vector(?:\.weight)?|dora_scale)$"
)
ZIMAGE_FAMILY = "z-image"
# diffusers leaves a native fused qkv unsplit (so PEFT drops it), and diffusers raises on a native out.
ZIMAGE_NATIVE_LORA_ENV = "UNSLOTH_DIFFUSION_ZIMAGE_NATIVE_LORA"
_ZIMAGE_NATIVE = re.compile(
    r"^(?:diffusion_model\.|model\.diffusion_model\.|transformer\.)"
    r"((?:layers|noise_refiner|context_refiner)\.\d+\.attention\.)(qkv|out)\.(lora_(?:A|B|down|up)\.weight)$"
)
_ZIMAGE_SPLIT = re.compile(
    r"^(?:diffusion_model\.|model\.diffusion_model\.|transformer\.)?"
    r"((?:layers|noise_refiner|context_refiner)\.\d+\.attention\.)(to_[qkv]|to_out)[._]"
)
IDEOGRAM4_FAMILY = "ideogram-4"
# The fused qkv / o mark the layout: diffusers' own names share feed_forward / adaln_modulation.
_IDEOGRAM4_NATIVE = re.compile(
    r"(layers\.\d+\.(?:attention\.(?:qkv|o)|feed_forward\.w[123]|adaln_modulation))\.(.+)"
)
_IDEOGRAM4_FUSED = re.compile(r"layers\.\d+\.attention\.(?:qkv|o)\..+")
_IDEOGRAM4_KOHYA = re.compile(
    r"lora_unet_layers_(\d+)_(attention_qkv|attention_o|feed_forward_w[123]|adaln_modulation)\.(.+)"
)
_IDEOGRAM4_KOHYA_PATHS = {
    "attention_qkv": "attention.qkv",
    "attention_o": "attention.o",
    "feed_forward_w1": "feed_forward.w1",
    "feed_forward_w2": "feed_forward.w2",
    "feed_forward_w3": "feed_forward.w3",
    "adaln_modulation": "adaln_modulation",
}


def _stays_as_it_is(path: str) -> bool:
    """A Hub blob never changes under its name; Windows cannot delete a mapped file."""
    from .page_read_ahead import on_network_drive

    if sys.platform == "win32":
        return False
    blob = Path(path).resolve()
    repo = blob.parent.parent
    if blob.parent.name != "blobs" or not repo.name.startswith("models--"):
        return False
    # The user's own link to a blob is not enough: a save through it rewrites the blob.
    snapshot = any(
        p.name == "snapshots" and p.parent.name == repo.name
        for p in Path(os.path.abspath(path)).parents
    )
    # A file deleted on the server ends the process at the next read of its mapping (SIGBUS).
    return snapshot and not on_network_drive(str(blob))


def read_lora_file(path: str) -> dict:
    """Mapped only from the Hub cache: an adapter in RAM must not follow a file that the next checkpoint overwrites."""
    from safetensors.torch import load_file

    from .safetensors_pread import shared_memory_backend

    backend = shared_memory_backend()
    state = load_file(str(path), **backend)
    if backend or _stays_as_it_is(path):
        return state
    return {k: v.clone() for k, v in state.items()}


# "0": a rewritten file ignores its diffusers lora_adapter_metadata.
REWRITE_METADATA_ENV = "UNSLOTH_DIFFUSION_LORA_REWRITE_METADATA"
_METADATA_KEY = "lora_adapter_metadata"  # diffusers' LORA_ADAPTER_METADATA_KEY


def read_lora_metadata(path: str, prefix: str = "transformer.") -> Optional[dict]:
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework = "pt") as handle:
            metadata = handle.metadata()
    except Exception:  # unreadable header: no metadata, as diffusers treats it
        return None
    return component_lora_config(metadata, prefix)


def component_lora_config(metadata: Optional[dict], prefix: str) -> Optional[dict]:
    import json

    try:
        saved = json.loads((metadata or {}).get(_METADATA_KEY) or "null")
    except ValueError:
        return None
    if not isinstance(saved, dict):
        return None
    config = {k[len(prefix) :]: v for k, v in saved.items() if k.startswith(prefix)}
    return config if "lora_alpha" in config else None


# safetensors' own cap on the JSON header it will parse.
_MAX_HEADER_BYTES = 100_000_000


def _is_unset(value: Any) -> bool:
    """True when dropping a newer PEFT's config field changes nothing."""
    return value is None or value is False or (isinstance(value, (dict, list, str)) and not value)


def _lora_config_fields() -> Optional[frozenset]:
    import dataclasses
    try:
        from peft import LoraConfig
        return frozenset(field.name for field in dataclasses.fields(LoraConfig))
    except Exception:  # no PEFT (or not a dataclass): leave the header to diffusers
        return None


def _read_header(path: str) -> Optional[dict]:
    import json
    import struct

    try:
        size = os.path.getsize(str(path))
        with open(str(path), "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            (length,) = struct.unpack("<Q", prefix)
            if length > _MAX_HEADER_BYTES or 8 + length > size:
                return None
            header = json.loads(handle.read(length))
    except Exception:  # unreadable header: the plain load reports it itself
        return None
    return header if isinstance(header, dict) else None


def compatible_lora_header(path: str) -> Optional[dict]:
    """Drops unset fields this PEFT lacks, which diffusers' LoraConfig(**metadata) would fail on."""
    import json

    fields = _lora_config_fields()
    if fields is None:
        return None
    header = _read_header(path)
    if header is None:
        return None
    try:
        metadata = json.loads(header["__metadata__"][_METADATA_KEY])
    except Exception:  # no metadata: nothing for LoraConfig to reject
        return None
    if not isinstance(metadata, dict):
        return None
    dropped = [
        key
        for key, value in metadata.items()
        if "." in key and key.split(".", 1)[1] not in fields and _is_unset(value)
    ]
    if not dropped:
        return None
    logger.info(
        "diffusion.lora: %s ignores unset LoRA options this PEFT lacks: %s",
        os.path.basename(str(path)),
        ", ".join(sorted(dropped)),
    )
    header["__metadata__"][_METADATA_KEY] = json.dumps(
        {k: v for k, v in metadata.items() if k not in dropped}, indent = 2, sort_keys = True
    )
    return header


def _write_with_header(path: str, out: str, header: dict) -> None:
    """Data offsets count from the header's end, so only the header changes."""
    import json
    import shutil
    import struct

    blob = json.dumps(header, separators = (",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    with open(str(path), "rb") as src, open(out, "wb") as dst:
        (length,) = struct.unpack("<Q", src.read(8))
        src.seek(8 + length)
        dst.write(struct.pack("<Q", len(blob)))
        dst.write(blob)
        shutil.copyfileobj(src, dst, 16 << 20)


@contextlib.contextmanager
def _native_layers_as_linears(root: Any) -> Iterator[None]:
    """PEFT wraps only nn.Linear, so int8 layers get stand-ins while it injects."""
    import torch
    from .diffusion_native_quant import is_native_linear

    held: dict = {}
    for name, module in list(root.named_modules()) if isinstance(root, torch.nn.Module) else ():
        if not is_native_linear(module):
            continue
        stand_in = torch.nn.Linear(1, 1, bias = False)
        stand_in.in_features, stand_in.out_features = module.in_features, module.out_features
        one = torch.zeros(1, 1, dtype = module.compute_dtype, device = module.weight_q.device)
        stand_in.weight = torch.nn.Parameter(
            one.expand(module.out_features, module.in_features), requires_grad = False
        )
        stand_in.bias = module.bias
        parent = root.get_submodule(name.rpartition(".")[0])
        setattr(parent, name.rpartition(".")[2], stand_in)
        held[stand_in] = module
    try:
        yield
    finally:
        for parent in list(root.modules()) if held else ():
            for attr, child in list(parent.named_children()):
                if child in held:
                    setattr(parent, attr, held[child])


class LoraFileError(ValueError):
    """Names the exact fault in the file already, so load_adapter keeps its text."""


def _source_keys(source: Any) -> list:
    if isinstance(source, dict):
        return list(source)
    try:
        return _lora_keys(str(source))
    except Exception:  # not a safetensors file: diffusers' loader reports it
        return []


def _warn_dora_scale(source: Any, name: str) -> None:
    if any(key.endswith(".dora_scale") for key in _source_keys(source)):
        logger.warning(
            "diffusion.lora: %s is a DoRA file whose strengths are saved as dora_scale; they are not applied, so it "
            "runs as a plain LoRA and its pictures differ from the ones it was trained for",
            name,
        )


def _unusable_kind(path: str, exc: BaseException) -> Optional[str]:
    unquantizable = isinstance(exc, NotImplementedError) and "unimplemented operator" in str(exc)
    if not (unquantizable or isinstance(exc, (ValueError, KeyError, AttributeError))):
        return None
    keys = _source_keys(path)
    if any(".hada_" in key for key in keys):
        return "is a LoHa file. Studio cannot apply LoHa to this model. Pick a plain LoRA."
    # LoKr and dotted lora_down files load on some models, so only a failure they cause gets their words.
    if unquantizable and any(".lokr_" in key for key in keys):
        return (
            "is a LoKr file that Studio cannot apply to this quantized model. Load the model with Precision set to "
            "Off, or pick a plain LoRA."
        )
    if isinstance(exc, LoraFileError) or not isinstance(exc, ValueError):
        return None
    if any(".lokr_" in key for key in keys):
        return (
            "is a LoKr file that Studio cannot apply to this model: it was made for another model, or it names the "
            "layers in a way that is not known here. Pick a plain LoRA."
        )
    if any(
        key.endswith(".lora_down.weight") and "." in key[: -len(".lora_down.weight")]
        for key in keys
    ):
        return (
            "names its layers in a way Studio cannot read for this model (lora_down after dotted layer names), or it "
            "was made for another model. Pick a version with lora_A / lora_B names."
        )
    return None


_DOWN_HALF = re.compile(r"\.(lora_A|lora_down|lora\.down)(\.[^.]+)?\.weight$")
_UP_HALF = re.compile(r"\.(lora_B|lora_up|lora\.up)(\.[^.]+)?\.weight$")


def _half_layers(keys: list) -> set:
    """The layers that have only one of LoRA's two matrices."""
    down = {k[: m.start()] for k in keys if (m := _DOWN_HALF.search(k))}
    up = {k[: m.start()] for k in keys if (m := _UP_HALF.search(k))}
    return down ^ up


def _without_half_layers(source: Any, name: str) -> Optional[dict]:
    """None when every layer is whole.

    PEFT leaves a missing matrix on the meta device; a product with it is random memory.
    """
    half = _half_layers(_source_keys(source))
    if not half:
        return None
    parts = tuple(f"{stem}.{part}" for stem in half for part in ("lora", "alpha", "dora"))
    state = source if isinstance(source, dict) else read_lora_file(str(source))
    kept = {k: v for k, v in state.items() if not k.startswith(parts)}
    if not any(_DOWN_HALF.search(k) for k in kept):
        raise LoraFileError(
            f"{name} is incomplete: every layer in it lacks one of its two matrices"
        )
    logger.warning(
        "diffusion.lora: %s has only one of the two matrices for %d layer(s), which are left out",
        name,
        len(half),
    )
    return kept


@contextlib.contextmanager
def _file_read_into_memory(pipe: Any) -> Iterator[None]:
    """diffusers maps a LoRA it gets by path; only a path keeps the file's metadata."""
    import torch

    read = getattr(pipe, "lora_state_dict", None)
    if read is None:
        yield
        return

    def own(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: own(v) for k, v in value.items()}
        return value.clone() if isinstance(value, torch.Tensor) else value

    def in_memory(*args: Any, **kwargs: Any) -> Any:
        found = read(*args, **kwargs)
        return tuple(map(own, found)) if isinstance(found, tuple) else own(found)

    pipe.lora_state_dict = in_memory
    try:
        yield
    finally:
        del pipe.lora_state_dict


def _load_lora_weights(pipe: Any, source: Any, name: str) -> None:
    _warn_dora_scale(source, name)
    is_path = isinstance(source, (str, os.PathLike))
    header = compatible_lora_header(source) if is_path else None
    whole = _without_half_layers(source, name)
    if whole is not None and not is_path:
        source, whole = whole, None
    with _native_layers_as_linears(getattr(pipe, "transformer", None)):
        if header is None and whole is None:
            with _file_read_into_memory(pipe) if is_path else contextlib.nullcontext():
                pipe.load_lora_weights(source, adapter_name = name)
            return
        import tempfile
        with tempfile.TemporaryDirectory(prefix = "unsloth_lora_") as tmp:
            copy = os.path.join(tmp, os.path.basename(str(source)))
            if whole is None:
                _write_with_header(str(source), copy, header)
            else:
                from safetensors.torch import save_file
                kept = header or _read_header(source) or {}
                save_file(whole, copy, metadata = kept.get("__metadata__"))
            with _file_read_into_memory(pipe):
                pipe.load_lora_weights(copy, adapter_name = name)


def _pattern_value(patterns: Any, stem: str, default: Any) -> Any:
    """PEFT's get_pattern_key rule: the first matching key wins."""
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", stem):
            return value
    return default


def _metadata_scale(metadata: dict, stem: str, rank: int) -> float:
    import math
    alpha = float(_pattern_value(metadata.get("alpha_pattern"), stem, metadata["lora_alpha"]))
    return alpha / (math.sqrt(rank) if metadata.get("use_rslora") else rank)


def _strip(key: str) -> str:
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _lokr_stem(key: str) -> Optional[str]:
    for suffix in _LOKR_SUFFIXES:
        if key.endswith("." + suffix):
            return key[: -len(suffix) - 1]
    return None


def split_lokr(state: dict) -> tuple[dict, dict]:
    lokr: dict[str, dict] = {}
    for key, value in state.items():
        stem = _lokr_stem(key)
        if stem is not None:
            lokr.setdefault(stem, {})[key[len(stem) + 1 :]] = value
    rest = {}
    for key, value in state.items():
        if _lokr_stem(key) is not None:
            continue
        stem, _, suffix = key.rpartition(".")
        if suffix in ("alpha", "dora_scale") and stem in lokr:
            lokr[stem][suffix] = value
            continue
        rest[key] = value
    return lokr, rest


def normalize_lora(
    state: dict,
    family: Optional[str],
    metadata: Optional[dict] = None,
) -> dict:
    """.alpha, or else metadata's scale, is folded into lora_B."""
    import torch

    renamed: dict = {}
    alphas: dict = {}
    for key, value in state.items():
        if key.endswith(".alpha"):
            alphas[key[: -len(".alpha")]] = value
            continue
        key = key.replace(".lora_down.", ".lora_A.").replace(".lora_up.", ".lora_B.")
        renamed[key] = value
    scales: dict = {}
    for stem, alpha in alphas.items():
        a = renamed.get(stem + ".lora_A.weight")
        if a is not None:
            rank = int(a.shape[0])
            scales[stem] = (float(alpha) or rank) / rank  # kohya reads alpha 0 as alpha = rank
    # DoRA too: its norm reads W + scaling * B @ A, so folding scaling into B is equivalent.
    if metadata is not None:
        for key, a in renamed.items():
            if key.endswith(".lora_A.weight") and key[: -len(".lora_A.weight")] not in scales:
                stem = key[: -len(".lora_A.weight")]
                scales[stem] = _metadata_scale(
                    metadata, _strip(_COMPONENT.sub("", stem)), int(a.shape[0])
                )
    for stem, scale in scales.items():
        if renamed.get(stem + ".lora_B.weight") is None:
            continue
        if scale != 1.0:
            # PEFT scales the whole lora_B output, its bias included
            for key in (stem + ".lora_B.weight", stem + ".lora_B.bias"):
                t = renamed.get(key)
                if t is not None:
                    renamed[key] = (t.to(torch.float32) * scale).to(t.dtype)
    if family == "anima":
        renamed = _anima_embedding(renamed)
    elif family == "moss-image":
        renamed = _moss_fused_qkv(renamed)
    return renamed


def _anima_embedding(state: dict) -> dict:
    """PEFT's embedding LoRA computes (B' @ A').T, so A' = B.T and B' = A.T."""
    out = dict(state)
    for key in [k for k in state if ".llm_adapter.embed.lora_A.weight" in k]:
        stem = key[: -len(".lora_A.weight")]
        a, b = out.pop(stem + ".lora_A.weight"), out.pop(stem + ".lora_B.weight", None)
        if b is None:
            continue
        out[stem + ".lora_embedding_A"] = b.T.contiguous()
        out[stem + ".lora_embedding_B"] = a.T.contiguous()
    return out


_MOSS_QKV = re.compile(r"^(.*\.proj\.)qkv\.(lora_[AB])\.weight$")
# SimpleTuner fuses to_q / to_k / to_v as rows q, k, v; under grouped-query attention k and v are narrower.
_KREA2_QKV = ("to_q", "to_k", "to_v")
_KREA2_FUSED_QKV = re.compile(r"^(.*\.attn\.)to_qkv\.(.+)$")
_KREA2_FUSED_STEM = re.compile(r"^(.*\.attn\.)to_qkv$")
_MAGNITUDE_SUFFIXES = ("dora_scale", "lora_magnitude_vector", "lora_magnitude_vector.weight")
_FACTOR_SUFFIXES = (
    "lora_A.weight",
    "lora_B.weight",
    "lora_down.weight",
    "lora_up.weight",
) + _LOKR_SUFFIXES


def _moss_fused_qkv(state: dict) -> dict:
    out: dict = {}
    for key, value in state.items():
        match = _MOSS_QKV.match(key)
        if match is None:
            out[key] = value
            continue
        stem, part = match.groups()
        if part == "lora_A":
            for name in ("q", "k", "v"):
                out[f"{stem}{name}.lora_A.weight"] = value
        else:
            rows = int(value.shape[0]) // 3
            for i, name in enumerate(("q", "k", "v")):
                out[f"{stem}{name}.lora_B.weight"] = value[i * rows : (i + 1) * rows].contiguous()
    return out


def _krea2_module(root: Any, key: str) -> Any:
    from .diffusion_single_file_converters import krea2_checkpoint_to_diffusers
    try:
        name = next(iter(krea2_checkpoint_to_diffusers({key + ".weight": None})))[: -len(".weight")]
    except ValueError:
        name = key
    return root.get_submodule(name)


def _krea2_is_reference_path(key: str) -> bool:
    from .diffusion_single_file_converters import krea2_checkpoint_to_diffusers
    try:
        krea2_checkpoint_to_diffusers({key + ".weight": None})
    except ValueError:
        return False
    return True


def _krea2_qkv_widths(root: Any, attn: str) -> tuple[int, ...]:
    return tuple(
        int(_base_layer(root.get_submodule(attn + name)).weight.shape[0]) for name in _KREA2_QKV
    )


def _dora_magnitude_is_initial(root: Any, stem: str, magnitude: Any) -> bool:
    """Initial magnitude: base weight norm per output row (PEFT) or input column (LyCORIS wd_on_out=False)."""
    if root is None:
        return False
    from . import diffusion_lora_quant_merge as quant

    try:
        layer = _base_layer(_krea2_module(root, _strip(stem)))
        kind = quant._weight_kind(layer.weight)
    except (AttributeError, ValueError):
        return False
    if kind is None:
        return False
    # An int8 weight has no norm of its own, and a rotated one the wrong column norms.
    w = quant._dequant(layer, kind, quant._group(layer), layer.weight.device).flatten(1)
    m = magnitude.detach().float().flatten()
    for norm in (w.norm(dim = 1), w.norm(dim = 0)):
        if m.numel() == norm.numel() and bool(
            ((m - norm.to(m.device)).abs() <= 1e-2 * norm.abs().to(m.device) + 1e-6).all()
        ):
            return True
    return False


def _is_untrained(
    state: dict,
    stem: str,
    root: Any = None,
) -> bool:
    """A trained DoRA magnitude rescales the layer even with a zero B @ A."""
    own = {k[len(stem) + 1 :]: v for k, v in state.items() if k.startswith(stem + ".")}
    factors = [v for k, v in own.items() if k in _FACTOR_SUFFIXES]
    if not factors or all(bool(t.any()) for t in factors):
        return False
    if any(k.endswith(".bias") and bool(v.any()) for k, v in own.items()):
        return False
    return all(
        _dora_magnitude_is_initial(root, stem, v)
        for k, v in own.items()
        if k in _MAGNITUDE_SUFFIXES
    )


def krea2_drop_unused_projections(state: dict, root: Any = None) -> dict:
    """Fusing trainers also save unused separate projections; a trained one beside a fused one is refused."""
    fused = {m.group(1) for m in map(_KREA2_FUSED_QKV.match, state) if m is not None}
    if not fused:
        return state
    drop: set = set()
    for attn in fused:
        for name in _KREA2_QKV:
            stem = attn + name
            keys = [k for k in state if k.startswith(stem + ".")]
            if not keys:
                continue
            if not _is_untrained(state, stem, root):
                raise ValueError(
                    f"{stem} is trained beside the fused {attn}to_qkv; the file holds two deltas for one layer"
                )
            drop.update(keys)
    return {k: v for k, v in state.items() if k not in drop}


def krea2_fused_qkv(root: Any, state: dict) -> dict:
    """lora_A and alpha are shared; lora_B, its bias and a DoRA magnitude split by rows."""
    import torch

    out: dict = {}
    for key, value in state.items():
        match = _KREA2_FUSED_QKV.match(key)
        if match is None:
            out[key] = value
            continue
        attn, suffix = match.groups()
        if suffix in ("lora_A.weight", "alpha"):
            for name in _KREA2_QKV:
                out[f"{attn}{name}.{suffix}"] = value
            continue
        if suffix == "dora_scale":
            # diffusers' Krea-2 loader filters every dora_scale key, so a split one would load as plain LoRA.
            raise ValueError(
                f"{key}: a fused q/k/v DoRA saved as dora_scale is not supported (the magnitudes would be dropped)"
            )
        if suffix not in ("lora_B.weight", "lora_B.bias") + _MAGNITUDE_SUFFIXES:
            raise ValueError(f"{key}: a fused q/k/v tensor this loader cannot split")
        widths = _krea2_qkv_widths(root, _strip(attn))
        if value.dim() == 0 or int(value.shape[0]) != sum(widths):
            raise ValueError(
                f"{key} has {int(value.shape[0]) if value.dim() else 0} rows, but q / k / v here are {widths}"
            )
        for name, piece in zip(_KREA2_QKV, torch.split(value, list(widths))):
            out[f"{attn}{name}.{suffix}"] = piece.contiguous()
    return out


def _qwen21_split_gate_up(state: dict) -> dict:
    """Both halves share the input factor A."""
    out: dict = {}
    for key, value in state.items():
        match = _QWEN21_GATE_UP.match(key)
        if match is None:
            out[key] = value
            continue
        stem, suffix = match.groups()
        if suffix == "dora_scale":
            raise LoraFileError(
                f"{key}: a fused gate_up DoRA saved as dora_scale is not supported (the magnitudes would be dropped)"
            )
        if suffix.startswith("lora_A."):
            for name in ("gate_layer", "proj"):
                out[f"{stem}{name}.{suffix}"] = value
            continue
        if value.dim() == 0:
            raise LoraFileError(f"{key}: a fused gate_up tensor must have an output-row dimension")
        rows = int(value.shape[0])
        if rows % 2:
            raise LoraFileError(
                f"{key}: a fused gate_up LoRA with an odd row count ({rows}) cannot be split into gate_layer and proj"
            )
        half = rows // 2
        out[f"{stem}gate_layer.{suffix}"] = value[:half].contiguous()
        out[f"{stem}proj.{suffix}"] = value[half:].contiguous()
    return out


def _module_names(root: Any) -> set:
    return {n for n, _ in root.named_modules(remove_duplicate = False) if n}


def _qwen21_kohya_rename(pipe: Any, raw: dict) -> Optional[dict]:
    """diffusers mis-splits some underscores, so each name is looked up among the model's module paths."""
    if not any(k.startswith("lora_unet_") for k in raw):
        return None
    import torch

    try:
        from diffusers.loaders.lora_conversion_utils import (
            _convert_non_diffusers_qwen_lora_to_diffusers,
        )
    except ImportError:
        return None

    names = _module_names(pipe.transformer)
    probe = {
        k: torch.ones(()) if k.endswith(".alpha") else torch.zeros(1, 1)
        for k in raw
        if k.startswith("lora_unet_")
    }
    try:
        mapped = _convert_non_diffusers_qwen_lora_to_diffusers(probe)
        stems = {k[len("transformer.") :].rsplit(".lora_", 1)[0] for k in mapped}
        if stems <= names:
            return None
    except Exception:  # its converter refuses the names: resolve them here
        pass
    flat: dict = {}
    for module in names:
        flat.setdefault(module.replace(".", "_"), set()).add(module)
    out: dict = {}
    for key, value in raw.items():
        if not key.startswith("lora_unet_"):
            out[key] = value
            continue
        stem, _, suffix = key[len("lora_unet_") :].partition(".")
        hits = flat.get(stem, ())
        if len(hits) != 1:
            raise LoraFileError(
                f"LoRA key {key} names no single layer of this Qwen-Image-2.1 model"
            )
        out[f"diffusion_model.{next(iter(hits))}.{suffix}"] = value
    return out


def _load_qwen21(
    pipe: Any,
    path: str,
    name: str,
    layers: Optional[dict] = None,
) -> None:
    raw = read_lora_file(path) if layers is None else layers
    if layers is None and not any(_QWEN21_GATE_UP_KEY.search(k) for k in raw):
        # A zero alpha is kohya's alpha = rank; diffusers would scale by 0.
        filled = _one_spelling(path, QWEN21_FAMILY)
        if filled is None:
            filled = _fill_missing_alphas(path)
        if filled is not None:
            raw = filled
        renamed = _qwen21_kohya_rename(pipe, raw)
        source = renamed if renamed is not None else (path if filled is None else raw)
        _load_lora_weights(pipe, source, name)
        _require_loaded(pipe, name)
        return
    normalized = normalize_lora(raw, QWEN21_FAMILY, _rewrite_metadata(path))
    fused = sum(1 for k in normalized if k.endswith(".img_mlp.gate_up.lora_A.weight"))
    _load_lora_weights(pipe, _qwen21_split_gate_up(normalized), name)
    if not _adapter_loaded(pipe, name):
        raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")
    logger.info(
        "diffusion.lora: %s splits %d fused img_mlp.gate_up module(s) into gate_layer + proj",
        name,
        fused,
    )


def _kron_delta(x: Any, w1: Any, w2: Any, rows: Optional[tuple[int, int]]) -> Any:
    """Row i * b1 + k, column j * b2 + l of kron(w1, w2) is w1[i, j] * w2[k, l]."""
    a1, a2 = w1.shape
    b1, b2 = w2.shape
    lead = x.shape[:-1]
    t = x.reshape(*lead, a2, b2) @ w2.T  # (..., a2, b1)
    y = (w1 @ t).reshape(*lead, a1 * b1)  # (..., a1, b1) -> rows i * b1 + k
    return y if rows is None else y[..., rows[0] : rows[1]]


def _module_class():
    from torch import nn
    class KronLinear(nn.Module):
        """A module, not a hook: fused int8 paths and compiled forwards skip hooks."""

        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer
            self.slots: list = []

        @property
        def weight(self):
            return self.base_layer.weight

        @property
        def bias(self):
            return self.base_layer.bias

        def get_base_layer(self):
            base = self.base_layer
            get = getattr(base, "get_base_layer", None)
            return get() if callable(get) else base

        def forward(self, x, *args, **kwargs):
            out = self.base_layer(x, *args, **kwargs)
            for prefix, rows in self.slots:
                w1 = getattr(self, prefix + "_w1").to(x.dtype)
                w2 = getattr(self, prefix + "_w2").to(x.dtype)
                out = out + _kron_delta(x, w1, w2, rows) * getattr(self, prefix + "_scale").to(
                    out.dtype
                )
            return out

    return KronLinear


_KRON_CLASS = None


def kron_linear_class():
    global _KRON_CLASS
    if _KRON_CLASS is None:
        _KRON_CLASS = _module_class()
    return _KRON_CLASS


def _parent_of(root: Any, module: Any) -> tuple[Any, str]:
    for name, child in root.named_modules():
        for attr, sub in child.named_children():
            if sub is module:
                return child, attr
    raise ValueError("the LoKR target is not a submodule of its component")


class KronAdapter:
    def __init__(
        self,
        root: Any,
        module: Any,
        w1: Any,
        w2: Any,
        alpha_scale: float,
        rows: Optional[tuple[int, int]] = None,
    ):
        import torch

        cls = kron_linear_class()
        base = _base_layer(module)
        device = _device_of(base)
        dtype = _dtype_of(base)
        self.alpha_scale = float(alpha_scale)
        # Allocated before the layer is swapped, so a failure (OOM) leaves the model as it was.
        buffers = (
            w1.to(device = device, dtype = dtype),
            w2.to(device = device, dtype = dtype),
            torch.tensor(self.alpha_scale, dtype = torch.float32, device = device),
        )
        if not isinstance(module, cls):
            parent, attr = _parent_of(root, module)
            wrapper = cls(module)
            setattr(parent, attr, wrapper)
            module = wrapper
        self.wrapper = module
        self.root = root
        self.prefix = f"kron{len(module.slots)}"
        for suffix, tensor in zip(("_w1", "_w2", "_scale"), buffers):
            module.register_buffer(self.prefix + suffix, tensor, persistent = False)
        module.slots.append((self.prefix, rows))

    def set_weight(self, weight: float) -> None:
        import torch
        with torch.no_grad():
            getattr(self.wrapper, self.prefix + "_scale").fill_(float(weight) * self.alpha_scale)

    def remove(self) -> None:
        wrapper = self.wrapper
        wrapper.slots = [slot for slot in wrapper.slots if slot[0] != self.prefix]
        for suffix in ("_w1", "_w2", "_scale"):
            wrapper._buffers.pop(self.prefix + suffix, None)
        if not wrapper.slots:
            parent, attr = _parent_of(self.root, wrapper)
            setattr(parent, attr, wrapper.base_layer)


# Caps a malformed low-rank pair: a tiny file can otherwise ask for tens of GB.
_MAX_KRON_FACTOR_ELEMENTS = 1 << 28


def _low_rank_product(a: Any, b: Any, stem: str) -> Any:
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"LoKR factors {stem}_a / {stem}_b do not multiply")
    if int(a.shape[0]) * int(b.shape[1]) > _MAX_KRON_FACTOR_ELEMENTS:
        raise ValueError(
            f"LoKR factor {stem} is {int(a.shape[0])} x {int(b.shape[1])}, larger than any layer"
        )
    return a.float() @ b.float()


def _kron_factors(parts: dict) -> tuple[Any, Any, float]:
    """alpha / rank applies only when a factor is stored as a low-rank pair."""
    import torch

    dim = None
    w1 = parts.get("lokr_w1")
    if w1 is None:
        w1 = _low_rank_product(parts["lokr_w1_a"], parts["lokr_w1_b"], "lokr_w1")
        dim = int(parts["lokr_w1_b"].shape[0])
    w2 = parts.get("lokr_w2")
    if w2 is None:
        if "lokr_t2" in parts:
            raise ValueError("a LoKR convolution (lokr_t2) cannot apply to a Linear layer")
        w2 = _low_rank_product(parts["lokr_w2_a"], parts["lokr_w2_b"], "lokr_w2")
        dim = int(parts["lokr_w2_b"].shape[0])
    if w1.dim() != 2 or w2.dim() != 2:
        raise ValueError("only Linear LoKR modules are supported")
    if "dora_scale" in parts:
        raise ValueError("LoKR modules trained with DoRA (dora_scale) are not supported")
    alpha = parts.get("alpha")
    scale = float(alpha) / dim if alpha is not None and dim else 1.0
    return w1.to(torch.float32), w2.to(torch.float32), scale


def _device_of(module: Any) -> Any:
    weight = getattr(module, "weight", None)
    return weight.device if weight is not None and weight.device.type != "meta" else None


def _dtype_of(module: Any) -> Any:
    """A quantized weight reports its storage dtype, so fall back to its bias or bf16."""
    import torch

    for name in ("weight", "bias"):
        tensor = getattr(module, name, None)
        if tensor is not None and tensor.is_floating_point() and tensor.element_size() >= 2:
            return tensor.dtype
    return torch.bfloat16


def _base_layer(module: Any) -> Any:
    get_base = getattr(module, "get_base_layer", None)
    return get_base() if callable(get_base) else module


def _lokr_targets(
    pipe: Any, stem: str, family: Optional[str]
) -> list[tuple[Any, Any, Optional[tuple[int, int]]]]:
    key = _strip(stem)
    if family == "krea-2":
        root = pipe.transformer
        match = _KREA2_FUSED_STEM.match(key)
        if match is None:
            return [(root, _krea2_module(root, key), None)]
        modules = [root.get_submodule(match.group(1) + n) for n in _KREA2_QKV]
        widths = _krea2_qkv_widths(root, match.group(1))
        starts = [sum(widths[:i]) for i in range(len(widths))]
        return [(root, m, (s, s + w)) for m, s, w in zip(modules, starts, widths)]
    if family == "moss-image":
        root = pipe.transformer
        match = re.match(r"^(.*\.proj\.)qkv$", key)
        if match is None:
            return [(root, root.get_submodule(key), None)]
        modules = [root.get_submodule(match.group(1) + n) for n in ("q", "k", "v")]
        width = int(_base_layer(modules[0]).weight.shape[0])
        return [(root, m, (i * width, (i + 1) * width)) for i, m in enumerate(modules)]
    if family == "anima":
        from diffusers.loaders.lora_conversion_utils import (
            _convert_non_diffusers_anima_lora_to_diffusers,
        )

        name = next(
            iter(
                _convert_non_diffusers_anima_lora_to_diffusers(
                    {"diffusion_model." + key + ".x": None}
                )
            )
        )
        component, _, path = name[: -len(".x")].partition(".")
        root = getattr(pipe, component)
        return [(root, root.get_submodule(path), None)]
    raise ValueError(f"LoKR adapters are not supported for {family or 'this model'}")


def _attach_lokr(pipe: Any, name: str, lokr: dict, family: Optional[str]) -> int:
    from torch import nn

    adapters: list[KronAdapter] = []
    try:
        for stem, parts in lokr.items():
            w1, w2, scale = _kron_factors(parts)
            targets = _lokr_targets(pipe, stem, family)
            spans = [rows for _, _, rows in targets if rows is not None]
            if spans and int(w1.shape[0] * w2.shape[0]) != max(end for _, end in spans):
                # The per-target check below sees slices only: a fused adapter of another height would pass.
                raise ValueError(
                    f"LoKR module {_strip(stem)} has {int(w1.shape[0] * w2.shape[0])} rows, but the fused "
                    f"projection it splits into here has {max(end for _, end in spans)}"
                )
            for root, module, rows in targets:
                base = _base_layer(module)
                if isinstance(base, nn.Embedding):  # 2-D like a Linear, but its input is token ids
                    raise ValueError(
                        f"LoKR module {_strip(stem)} targets an embedding table; only Linear LoKR modules are supported"
                    )
                out_f, in_f = (
                    (int(d) for d in base.weight.shape) if base.weight.dim() == 2 else (0, 0)
                )
                full = int(w1.shape[0] * w2.shape[0])
                width = rows[1] - rows[0] if rows else full
                if in_f != int(w1.shape[1] * w2.shape[1]) or out_f != width:
                    raise ValueError(
                        f"LoKR module {_strip(stem)} is {full} x {int(w1.shape[1] * w2.shape[1])}, "
                        f"but the layer it targets is {out_f} x {in_f}"
                    )
                adapters.append(KronAdapter(root, module, w1, w2, scale, rows))
    except Exception:
        for adapter in adapters:
            adapter.remove()
        raise
    registry = pipe.__dict__.setdefault(KRON_ATTR, {})
    registry[name] = adapters
    return len(adapters)


def _anima_unreachable(pipe: Any, paths: list, names: dict) -> set:
    """Splits whose Anima rename hits no registered module; on an output collision none are ruled out."""
    import torch

    try:
        from diffusers.loaders.lora_conversion_utils import (
            _convert_non_diffusers_anima_lora_to_diffusers,
        )
    except ImportError:
        return set()

    keys = ["diffusion_model." + _strip(path) + ".x" for path in paths]
    renamed = list(_convert_non_diffusers_anima_lora_to_diffusers(dict.fromkeys(keys)))
    if len(renamed) != len(keys):
        return set()
    out = set()
    for path, name in zip(paths, renamed):
        component, _, sub = name[: -len(".x")].partition(".")
        if component not in names:
            root = getattr(pipe, component, None)
            names[component] = (
                {n for n, _ in root.named_modules(remove_duplicate = False)}
                if isinstance(root, torch.nn.Module)
                else None
            )
        known = names[component]
        if known is not None and sub not in known:
            out.add(path)
    return out


def _resolve_kohya_stem(
    pipe: Any,
    stem: str,
    family: Optional[str],
    names: Optional[dict] = None,
) -> str:
    tokens = stem.split("_")
    if len(tokens) > 16:
        raise ValueError(f"LoRA key {stem} names no layer of this model")
    paths = [
        tokens[0]
        + "".join(("." if mask >> i & 1 else "_") + token for i, token in enumerate(tokens[1:]))
        for mask in range(1 << (len(tokens) - 1))
    ]
    skip = (
        _anima_unreachable(pipe, paths, {} if names is None else names) if family == "anima" else ()
    )
    found = []
    for path in paths:
        if path in skip:
            continue
        try:
            _lokr_targets(pipe, path, family)
        except Exception:  # this split names no layer
            continue
        found.append(path)
    if len(found) != 1:
        raise ValueError(f"LoRA key {stem} names no single layer of this model")
    return found[0]


def _dotted_kohya_keys(pipe: Any, state: dict, family: Optional[str]) -> dict:
    out: dict = {}
    paths: dict = {}
    names: dict = {}
    for key, value in state.items():
        prefix = next((p for p in _KOHYA_PREFIXES if key.startswith(p)), None)
        if prefix is None:
            out[key] = value
            continue
        stem, _, suffix = key[len(prefix) :].partition(".")
        if stem not in paths:
            paths[stem] = _resolve_kohya_stem(pipe, stem, family, names)
        path = paths[stem]
        # diffusers converts only reference-layout names under diffusion_model.
        lead = (
            "transformer."
            if family == "krea-2" and not _krea2_is_reference_path(path)
            else "diffusion_model."
        )
        out[f"{lead}{path}.{suffix}"] = value
    return out


def _adapter_loaded(pipe: Any, name: str) -> bool:
    return any(name in names for names in (pipe.get_list_adapters() or {}).values())


def _require_loaded(pipe: Any, name: str) -> None:
    """diffusers silently drops keys outside the components it loads into; refuse a file that attached nothing."""
    if callable(getattr(pipe, "get_list_adapters", None)) and not _adapter_loaded(pipe, name):
        raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")


def _ideogram4_renames(keys: list) -> dict:
    """Maps kohya keys, and transformer.-prefixed ones in a fused qkv / o file, to diffusion_model. names."""
    fused = any(
        k.startswith("transformer.") and _IDEOGRAM4_FUSED.fullmatch(k[len("transformer.") :])
        for k in keys
    )
    out: dict = {}
    for key in keys:
        kohya = _IDEOGRAM4_KOHYA.fullmatch(key)
        if kohya is not None:
            index, module, suffix = kohya.groups()
            out[key] = f"diffusion_model.layers.{index}.{_IDEOGRAM4_KOHYA_PATHS[module]}.{suffix}"
        elif fused and key.startswith("transformer."):
            native = _IDEOGRAM4_NATIVE.fullmatch(key[len("transformer.") :])
            if native is not None:
                out[key] = "diffusion_model." + native.group(0)
    return out


def ideogram4_native_lora(state: dict, metadata: Optional[dict] = None) -> Optional[dict]:
    renames = _ideogram4_renames(list(state))
    if not renames:
        return None
    return normalize_lora(
        {renames.get(k, k): v for k, v in state.items()}, IDEOGRAM4_FAMILY, metadata
    )


def _lora_keys(path: str) -> list:
    from safetensors import safe_open
    with safe_open(str(path), framework = "pt") as handle:
        return list(handle.keys())


def _load_ideogram4(pipe: Any, path: str, name: str) -> None:
    """diffusers raises on ``transformer.`` names and loads no kohya ones, so rename both."""
    source: Any = path
    if _ideogram4_renames(_lora_keys(path)):
        source = ideogram4_native_lora(read_lora_file(path), _rewrite_metadata(path))
    else:
        filled = _one_spelling(path, IDEOGRAM4_FAMILY)
        if filled is None:
            filled = _fill_missing_alphas(path)
        if filled is not None:
            source = filled
    _load_lora_weights(pipe, source, name)
    if not _adapter_loaded(pipe, name):
        raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")


_FLUX2_OWN = re.compile(
    r"(?:single_)?transformer_blocks\.|x_embedder\.|context_embedder\.|time_guidance_embed\.|proj_out\.|norm_out\."
    r"|(?:double_stream_modulation_(?:img|txt)|single_stream_modulation)\.linear\."
)
_FLUX2_NATIVE = re.compile(
    r"(?:double|single)_blocks\.|(?:img|txt|time|guidance)_in\.|final_layer\."
    r"|(?:double_stream_modulation_(?:img|txt)|single_stream_modulation)\.lin\."
)


_FLUX2_LAST_NORM = "diffusion_model.final_layer.adaLN_modulation."


def _flux2_prefixed(key: str) -> str:
    name = key.removeprefix("base_model.model.")
    if _FLUX2_OWN.match(name):
        return "transformer." + name
    return "diffusion_model." + name if _FLUX2_NATIVE.match(name) else key


def _flux2_names(path: str, family: Optional[str], layers: Optional[dict]) -> Optional[dict]:
    """None when diffusers reads the file: its converter takes one prefix, and neither bare names nor alphas."""
    from .diffusion_lora_changes import FLUX2_FAMILIES

    if family not in FLUX2_FAMILIES:
        return None
    keys = _source_keys(path if layers is None else layers)
    if any("lokr_" in k or "hada_" in k for k in keys):
        return None  # those carry their alphas to their own converter
    named = [_flux2_prefixed(k) for k in keys]
    native = [k for k in named if k.startswith("diffusion_model.")]
    if not (
        named != list(keys)
        or (native and any(k.startswith("transformer.") for k in named))
        # native lora_down keys are converted here, not left to _fill_missing_alphas
        or any(k.endswith(".alpha") or ".lora_down." in k for k in native)
        # saved settings name the layers as the file does: diffusers finds none of them after it renamed the layers
        or (native and _rewrite_metadata(path))
        or any(k.startswith(_FLUX2_LAST_NORM) for k in native)
    ):
        return None
    import torch
    from diffusers.loaders.lora_conversion_utils import (
        _convert_non_diffusers_flux2_lora_to_diffusers,
    )

    state = _down_up_names(read_lora_file(path)) if layers is None else layers
    prefixed = {_flux2_prefixed(k): v for k, v in state.items()}
    if len(prefixed) != len(state):
        raise LoraFileError("two of its LoRA keys name the same layer")
    state = normalize_lora(prefixed, family, _rewrite_metadata(path))
    converted = {k: state.pop(k) for k in list(state) if k.startswith("diffusion_model.")}
    if converted:
        converted = _convert_non_diffusers_flux2_lora_to_diffusers(converted)
        # its loader of whole models swaps these halves, its LoRA converter does not
        for key in ("transformer.norm_out.linear.lora_B.weight", "norm_out.linear.lora_B.weight"):
            if key in converted:
                converted[key] = torch.cat(converted[key].chunk(2)[::-1])
    twice = sorted(state.keys() & converted.keys())
    if twice:
        raise LoraFileError(f"LoRA key {twice[0]} names a layer another key already adapts")
    return {**converted, **state}


_FLUX1_NATIVE = re.compile(
    r"(?:diffusion_model\.|base_model\.model\.)?"
    r"((?:double|single)_blocks\.|(?:img|txt|time|vector|guidance)_in\.|final_layer\.)"
)
_FLUX1_KOHYA_OUTER = re.compile(
    r"lora_unet_(?:(?:img|txt|time|vector|guidance)_in|final_layer)[._]"
)


def _flux1_names(pipe: Any, path: str, family: Optional[str], name: str) -> Optional[dict]:
    """FLUX.1 layer names renamed for diffusers, since its converter drops outer layers; None when diffusers reads it."""
    if family not in _ALPHA_READ_FAMILIES:
        return None
    keys = _source_keys(path)
    if any(
        "lokr_" in k or "hada_" in k or "_norm.scale" in k or k.startswith("transformer.")
        for k in keys
    ):
        return None
    native = [k for k in keys if ".lora" in k and _FLUX1_NATIVE.match(k)]
    if not (
        any(".lora_down." not in k and ".lora_up." not in k for k in native)
        or any(not k.startswith("diffusion_model.") for k in native)
        or any(_FLUX1_KOHYA_OUTER.match(k) for k in keys)
        or any("_blocks." not in k for k in native)
        or (
            any(
                k.endswith(".alpha") and (k.startswith("lora_unet_") or _FLUX1_NATIVE.match(k))
                for k in keys
            )
            and _rewrite_metadata(path)
        )
    ):
        return None
    from diffusers.loaders.lora_conversion_utils import _convert_kohya_flux_lora_to_diffusers

    state = {}
    for key, value in read_lora_file(path).items():
        m = _FLUX1_NATIVE.match(key)
        key = "diffusion_model." + key[m.start(1) :] if m else key
        if key in state:
            raise LoraFileError(f"two of its LoRA keys name the layer of {key}")
        state[key] = value
    state = normalize_lora(_down_up_names(state), family, _rewrite_metadata(path))
    # diffusers strips dora_scale itself; the log line about it reads the keys handed over
    dora = {k: state.pop(k) for k in list(state) if k.endswith(".dora_scale")}
    converted = _convert_kohya_flux_lora_to_diffusers(
        {
            k.replace(".lora_A.", ".lora_down.").replace(".lora_B.", ".lora_up."): v
            for k, v in state.items()
        }
    )
    out = {
        k if k.startswith(("transformer.", "text_encoder.")) else f"transformer.{k}": v
        for k, v in converted.items()
    }
    return {**_without_foreign_outer_layers(pipe, out, name), **dora}


def _without_foreign_outer_layers(pipe: Any, state: dict, name: str) -> dict:
    layers = {n.replace("_orig_mod.", ""): m for n, m in pipe.transformer.named_modules()}
    left_out = set()
    for key, down in state.items():
        stem = key.removeprefix("transformer.").removesuffix(".lora_A.weight")
        if not key.endswith(".lora_A.weight") or "_blocks." in stem or key.startswith("text_"):
            continue
        up = state.get(f"transformer.{stem}.lora_B.weight")
        layer = layers.get(stem)
        size = (getattr(layer, "in_features", None), getattr(layer, "out_features", None))
        if up is None or (int(down.shape[1]), int(up.shape[0])) != size:
            left_out.add(f"transformer.{stem}")
    if left_out:
        logger.warning(
            "diffusion.lora: %s: left out %s, which this model does not have in that size",
            name,
            ", ".join(sorted(left_out)),
        )
    return {k: v for k, v in state.items() if k.split(".lora_")[0] not in left_out}


def _zimage_native_blocks(keys: list) -> Optional[set]:
    """None when a block has both native and split to_* names, which would be two deltas."""
    native = {m.group(1) for m in map(_ZIMAGE_NATIVE.match, keys) if m is not None}
    if not native:
        return None
    split = {m.group(1) for m in map(_ZIMAGE_SPLIT.match, keys) if m is not None}
    return None if native & split else native


def zimage_native_lora(state: dict, metadata: Optional[dict] = None) -> dict:
    normalized = normalize_lora(state, ZIMAGE_FAMILY, metadata)
    out: dict = {}
    for key, value in normalized.items():
        stem = "diffusion_model." + _strip(key) if key.startswith(_PREFIXES) else key
        match = re.match(r"^(.*\.attention\.)(qkv|out)\.(lora_[AB]\.(?:weight|bias))$", stem)
        if match is None:
            if re.search(r"\.attention\.(?:qkv|out)\.", stem) and not stem.endswith(".alpha"):
                raise LoraFileError(
                    f"{key}: a fused Z-Image attention tensor this loader cannot split"
                )
            out[stem] = value
            continue
        attn, module, suffix = match.groups()
        if module == "out":
            out[f"{attn}to_out.0.{suffix}"] = value
        elif suffix.startswith("lora_A."):
            for name in ("to_q", "to_k", "to_v"):
                out[f"{attn}{name}.{suffix}"] = value
        else:
            rows = int(value.shape[0]) if value.dim() else 0
            if rows == 0 or rows % 3:
                raise LoraFileError(
                    f"{key}: a fused qkv LoRA with {rows} rows cannot be split into q / k / v"
                )
            for name, piece in zip(("to_q", "to_k", "to_v"), value.chunk(3, dim = 0)):
                out[f"{attn}{name}.{suffix}"] = piece.contiguous()
    return out


def _load_zimage(pipe: Any, path: str, name: str) -> bool:
    if (os.environ.get(ZIMAGE_NATIVE_LORA_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return False
    try:
        keys = _lora_keys(path)
    except Exception:  # not safetensors: diffusers reports the error
        return False
    blocks = _zimage_native_blocks(keys)
    if blocks is None:
        return False
    _load_lora_weights(
        pipe, zimage_native_lora(read_lora_file(path), _rewrite_metadata(path)), name
    )
    _require_loaded(pipe, name)
    logger.info(
        "diffusion.lora: %s maps fused attention qkv / out to to_q / to_k / to_v / to_out.0 in %d block(s)",
        name,
        len(blocks),
    )
    return True


def _lora_components(pipe: Any) -> list:
    import torch

    names = getattr(pipe, "_lora_loadable_modules", None) or ("transformer", "unet")
    roots = [getattr(pipe, name, None) for name in names]
    return list({id(m): m for m in roots if isinstance(m, torch.nn.Module)}.values())


def _remember_requires_grad(pipe: Any) -> None:
    for root in _lora_components(pipe):
        for param in root.parameters():
            if param.requires_grad:
                setattr(param, REQUIRES_GRAD_ATTR, True)


def _restore_requires_grad(pipe: Any) -> None:
    for root in _lora_components(pipe):
        for param in root.parameters():
            wanted = param.__dict__.pop(REQUIRES_GRAD_ATTR, False)
            if wanted and param.is_leaf and not param.is_inference():
                param.requires_grad_(True)


def _rewrite_metadata(path: str, prefix: str = "transformer.") -> Optional[dict]:
    if (os.environ.get(REWRITE_METADATA_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    return read_lora_metadata(path, prefix)


def check_alphas(path: str, name: str) -> None:
    """diffusers' converters loop forever on a negative ``.alpha``, so refuse it first."""
    import math

    from safetensors import safe_open

    try:
        handle = safe_open(str(path), framework = "pt")
    except Exception:  # not a safetensors file: diffusers' loader reports it as before
        return
    with handle:
        for key in handle.keys():
            if not key.endswith(".alpha"):
                continue
            values = handle.get_tensor(key).float().flatten().tolist()
            bad = next((v for v in values if not (math.isfinite(v) and v >= 0)), None)
            if not values or bad is not None:
                raise LoraFileError(
                    f"{name}: {key} is {bad if values else 'empty'}; a LoRA alpha must be a positive number "
                    "(the adapter is scaled by alpha / rank)"
                )


def _fill_missing_alphas(path: str) -> Optional[dict]:
    """Converters KeyError on a missing alpha and zero the LoRA on alpha 0, so both become the rank."""
    import torch

    from safetensors import safe_open

    try:
        with safe_open(str(path), framework = "pt") as handle:
            keys = list(handle.keys())
            has_metadata = _METADATA_KEY in (handle.metadata() or {})
            zero = {
                k
                for k in keys
                if k.endswith(".alpha") and not handle.get_tensor(k).float().abs().max().item() > 0
            }
    except Exception:  # not a safetensors file: diffusers' loader reports it as before
        return None
    present = set(keys) - zero
    fill = {}
    for k in keys:
        for down in (".lora_down.weight", ".lora_A.weight", ".lora.down.weight"):
            stem = k[: -len(down)]
            # a PEFT-style module with no alpha is left to its metadata / the converter default
            if k.endswith(down) and stem + ".alpha" not in present:
                if down == ".lora_down.weight" or stem + ".alpha" in zero:
                    fill[stem] = k
    if not fill or has_metadata:
        return None
    state = read_lora_file(path)
    for stem, down in fill.items():
        state[stem + ".alpha"] = torch.tensor(float(state[down].shape[0]))
    return state


def _diffusers_misreads(keys: list) -> bool:
    """Whether diffusers refuses or silently drops layers over their spelling; ``keys`` in load_file's order.

    If the first key says lora_A, it skips every ``.lora.down`` layer.
    """
    own = [k for k in keys if k.startswith(("transformer.", "diffusion_model.", "unet."))]
    if any(".lora_down." in k and not k.startswith("diffusion_model.") for k in own):
        return True
    if not any(".lora.down." in k for k in own):
        return False
    if any(".lora_down." in k for k in own) or "lora_A" in own[0]:
        return True
    return any(".lora_A." in k for k in own) and any(k.endswith(".alpha") for k in own)


def _down_up_names(state: dict) -> dict:
    return {
        k.replace(".lora.down.", ".lora_down.").replace(".lora.up.", ".lora_up."): v
        for k, v in state.items()
    }


# diffusers applies a ``.alpha`` beside its own layer names in these families itself.
_ALPHA_READ_FAMILIES = ("flux.1", "flux.1-kontext", "chroma")
_DIFFUSERS_ROOTS = ("transformer.", "text_encoder.", "text_encoder_2.")
_DIFFUSERS_PARTS = (".lora_A.weight", ".lora_B.weight", ".lora.down.weight", ".lora.up.weight")


def _alpha_spills_over(keys: list) -> bool:
    """PEFT gives a layer without an alpha the commonest one of the file, and ``proj_out``'s to every ``*.proj_out``."""
    present = set(keys)
    layers = {k[: m.start()] for k in keys if (m := _DOWN_HALF.search(k))}
    return "transformer.proj_out.alpha" in present or any(
        f"{s}.alpha" not in present for s in layers
    )


def _alpha_misread(keys: list, family: Optional[str]) -> bool:
    """diffusers converts its own layer names twice, or refuses the file, when ``.alpha`` keys sit beside them."""
    if not any(k.endswith(".alpha") for k in keys):
        return False
    if family in _ALPHA_READ_FAMILIES and not _alpha_spills_over(keys):
        return False
    own = {k for k in keys if not k.startswith(("text_encoder.", "text_encoder_2."))}
    if not all(k.startswith(("transformer.", "unet.")) for k in own):
        return False
    # an alpha of no layer would be dropped without a word; _without_half_layers reports half a layer
    stems = [k[: -len(".alpha")] for k in own if k.endswith(".alpha")]
    return all(any(s + part in own for part in _DIFFUSERS_PARTS) for s in stems)


def _one_spelling(path: str, family: Optional[str]) -> Optional[dict]:
    """The weights as ``.lora_A`` / ``.lora_B`` with their strength folded in; None when diffusers reads the file."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework = "pt") as handle:
            keys = list(getattr(handle, "offset_keys", handle.keys)())
            saved = _METADATA_KEY in (handle.metadata() or {})
    except Exception:  # not a safetensors file: diffusers' loader reports it as before
        return None
    both = (
        saved
        and family in _ALPHA_READ_FAMILIES
        and any(k.endswith(".alpha") and k.startswith(_DIFFUSERS_ROOTS) for k in keys)
    )
    if not both and not _diffusers_misreads(keys) and not _alpha_misread(keys, family):
        return None
    state = _down_up_names(read_lora_file(path))
    encoders: dict = {}
    for root in ("text_encoder.", "text_encoder_2."):
        part = {
            k.replace(".lora_linear_layer.down.", ".lora_A.").replace(
                ".lora_linear_layer.up.", ".lora_B."
            ): state.pop(k)
            for k in list(state)
            if k.startswith(root)
        }
        encoders |= normalize_lora(part, None, _rewrite_metadata(path, root))
    root = "unet." if family == "sdxl" else "transformer."
    return {**normalize_lora(state, family, _rewrite_metadata(path, root)), **encoders}


FLUX3_FAMILIES = ("flux.3-klein", "flux.3-klein-base")
# Mirrors diffusers' single-file converter; its LoRA converter renames only the block projections.
_FLUX3_EXACT = {
    "time_in.in_layer": "timestep_embedder.linear_1",
    "time_in.out_layer": "timestep_embedder.linear_2",
    "ref_time_in.in_layer": "target_timestep_embedder.linear_1",
    "ref_time_in.out_layer": "target_timestep_embedder.linear_2",
    "final_layer.image.linear": "proj_out",
    "final_layer.image.adaLN_modulation.1": "norm_out.linear",
}
# The checkpoint's final adaLN rows are [shift; scale], diffusers' norm_out [scale; shift].
_FLUX3_SWAPPED = "final_layer.image.adaLN_modulation.1"
_FLUX3_PREFIXES = (
    ("emb_in.", "x_embedders."),
    ("txt_in.", "context_embedder."),
    ("content_mode_blocks.", "mode_blocks."),
    ("single_blocks.", "single_transformer_blocks."),
)
_FLUX3_LEAVES = (
    ("q_proj", "attn.to_q"),
    ("k_proj", "attn.to_k"),
    ("v_proj", "attn.to_v"),
    ("attn_out", "attn.to_out.0"),
    ("mlp_in", "ff.linear_in"),
    ("mlp_out", "ff.linear_out"),
)
_LORA_SUFFIXES = (
    "lora_A.weight",
    "lora_B.weight",
    "lora_B.bias",
    "lora_down.weight",
    "lora_up.weight",
    "alpha",
)


def flux3_module_name(stem: str) -> tuple[str, bool]:
    if stem in _FLUX3_EXACT:
        return _FLUX3_EXACT[stem], stem == _FLUX3_SWAPPED
    name = stem
    for old, new in _FLUX3_PREFIXES:
        if name == old[:-1]:
            name = new[:-1]
            break
        if name.startswith(old):
            name = new + name[len(old) :]
            break
    if name.endswith(".lin"):
        name = name[: -len(".lin")] + ".linear"
    for old, new in _FLUX3_LEAVES:
        if name.endswith("." + old):
            name = name[: -len(old)] + new
            break
    return name, False


def _flux3_kohya_stem(flat: str, names: set) -> tuple[str, bool]:
    tokens = flat.split("_")
    if len(tokens) > 16:
        raise LoraFileError(f"LoRA key {flat} names no layer of this FLUX.3 model")
    found = set()
    for mask in range(1 << (len(tokens) - 1)):
        path = tokens[0] + "".join(
            ("." if mask >> i & 1 else "_") + token for i, token in enumerate(tokens[1:])
        )
        target = flux3_module_name(path)
        if target[0] in names:
            found.add(target)
    if len(found) != 1:
        raise LoraFileError(f"LoRA key {flat} names no single layer of this FLUX.3 model")
    return next(iter(found))


def _flux3_split(key: str) -> Optional[tuple[str, str, str]]:
    suffix = next((s for s in _LORA_SUFFIXES if key.endswith("." + s)), None)
    if suffix is None:
        return None
    stem = key[: -len(suffix) - 1]
    for prefix, layout in (
        ("lora_unet_", "kohya"),
        ("model.diffusion_model.", "bfl-model"),
        ("diffusion_model.", "bfl"),
        ("transformer.", "diffusers"),
    ):
        if stem.startswith(prefix):
            return layout, stem[len(prefix) :], suffix
    return None


def _flux3_split_qkv(raw: dict) -> dict:
    if not any(".qkv." in key or "_qkv." in key for key in raw):
        return raw
    out: dict = {}
    for key, value in raw.items():
        found = _flux3_split(key)
        if found is None or not found[1].endswith((".qkv", "_qkv")):
            out[key] = value
            continue
        suffix = found[2]
        parts = (value,) * 3
        if suffix.startswith(("lora_B.", "lora_up.")):
            rows = int(value.shape[0]) if value.dim() else 0
            if rows == 0 or rows % 3:
                raise LoraFileError(
                    f"{key}: a fused qkv LoRA with {rows} rows cannot be split into q / k / v"
                )
            parts = value.chunk(3)
        stem = key[: -len(f"qkv.{suffix}")]
        for name, part in zip("qkv", parts):
            split = f"{stem}{name}_proj.{suffix}"
            if split in raw:
                raise LoraFileError(f"LoRA key {key} names a layer {split} already adapts")
            out[split] = part
    return out


def _flux3_renamed_patterns(raw: dict, metadata: Optional[dict]) -> Optional[dict]:
    """``alpha_pattern`` may use the file's own layer names, which are gone once the layers are renamed."""
    patterns = (metadata or {}).get("alpha_pattern")
    renamed: dict = {}
    for layout, module, _ in filter(None, map(_flux3_split, raw)) if patterns else ():
        alpha = _pattern_value(patterns, module, None) if layout in ("bfl", "bfl-model") else None
        if alpha is not None:
            stem = module.removesuffix("qkv")
            for name in [module] if stem == module else [f"{stem}{c}_proj" for c in "qkv"]:
                renamed[re.escape(flux3_module_name(name)[0])] = alpha
    return {**metadata, "alpha_pattern": {**renamed, **patterns}} if renamed else metadata


def _flux3_native_lora(pipe: Any, raw: dict, path: str) -> Optional[dict]:
    """None when diffusers' own loader already reads the whole file."""
    import torch

    saved = _rewrite_metadata(path)
    metadata = _flux3_renamed_patterns(raw, saved)
    whole, raw = raw, _flux3_split_qkv(raw)
    split = {key: _flux3_split(key) for key in raw}
    if any(v is None for v in split.values()):
        return None  # DoRA scales, full deltas and unknown prefixes are left to diffusers' loader.
    names = _module_names(pipe.transformer)

    def plain_bfl(module: str) -> bool:
        target, swap = flux3_module_name(module)
        if swap or target not in names:
            return False
        try:
            from diffusers.loaders.lora_conversion_utils import (
                _convert_non_diffusers_flux3_lora_to_diffusers,
            )
        except ImportError:
            return False
        (converted,) = _convert_non_diffusers_flux3_lora_to_diffusers(
            {f"diffusion_model.{module}.lora_A.weight": None}
        )
        return converted == f"transformer.{target}.lora_A.weight"

    if (
        raw is whole
        and metadata is saved
        and all(
            suffix in ("lora_A.weight", "lora_B.weight", "lora_B.bias")
            # diffusers converts only ``diffusion_model.`` keys, not ``model.diffusion_model.`` ones.
            and (layout == "diffusers" or (layout == "bfl" and plain_bfl(module)))
            for layout, module, suffix in split.values()
        )
    ):
        return None
    renamed: dict = {}
    swapped: set = set()
    resolved: dict = {}
    for key, (layout, module, suffix) in split.items():
        if (layout, module) not in resolved:
            if layout == "kohya":
                target = _flux3_kohya_stem(module, names)
            else:
                target = flux3_module_name(module)
                if target[0] not in names:
                    raise LoraFileError(f"LoRA key {key} names no layer of this FLUX.3 model")
            resolved[(layout, module)] = target
        target, swap = resolved[(layout, module)]
        if swap:
            swapped.add(target)
        suffix = suffix.replace("lora_down.", "lora_A.").replace("lora_up.", "lora_B.")
        out_key = f"transformer.{target}.{suffix}"
        if out_key in renamed:
            raise LoraFileError(
                f"LoRA key {key} names a layer another key already adapts ({target})"
            )
        renamed[out_key] = raw[key]
    normalized = normalize_lora(renamed, FLUX3_FAMILIES[0], metadata)
    for target in swapped:
        for key in (f"transformer.{target}.lora_B.weight", f"transformer.{target}.lora_B.bias"):
            t = normalized.get(key)
            if t is not None:
                shift, scale = t.chunk(2, dim = 0)
                normalized[key] = torch.cat((scale, shift), dim = 0).contiguous()
    return normalized


def _load_flux3(pipe: Any, path: str, name: str) -> None:
    try:
        raw = read_lora_file(path)
    except Exception:  # not a safetensors file: diffusers' loader reports it as before
        raw = None
    if raw is not None and _diffusers_misreads(list(raw)):
        raw = _down_up_names(raw)
    native = None if raw is None else _flux3_native_lora(pipe, raw, path)
    if native is None:
        native = _one_spelling(path, FLUX3_FAMILIES[0])
    _load_lora_weights(pipe, path if native is None else native, name)
    _require_loaded(pipe, name)


def _drop_dropout(roots: Any, name: str) -> None:
    """PEFT adds the dropout a file was trained with in training mode, also to a model in eval mode."""
    import torch
    for root in roots:
        for layer in root.modules():
            drops = getattr(layer, "lora_dropout", None)
            if isinstance(drops, torch.nn.ModuleDict) and name in drops:
                # Not eval(): the fused LoRA paths and two-GPU renders take only Identity.
                drops[name] = torch.nn.Identity()


def _own_factors(roots: Any, name: str) -> None:
    """A split QKV file gives Q, K and V one matrix. Kept in RAM it stays one, and the next LoRA is written over it three times."""
    seen: set = set()
    for root in roots:
        for layer in root.modules():
            factors = getattr(layer, "lora_A", None)
            if not hasattr(factors, "keys") or name not in factors:
                continue
            weight = getattr(factors[name], "weight", None)
            if weight is None or weight.is_meta:
                continue
            if weight.data_ptr() in seen:
                weight.data = weight.data.clone()
            seen.add(weight.data_ptr())


def load_adapter(pipe: Any, path: str, name: str, family: Optional[str]) -> None:
    from . import diffusion_lora_dora as dora
    from .damaged_files import damaged_file_reason
    from .diffusion_lora import LoraSelectionError

    try:
        patched = dora.install()
        _load_adapter(pipe, path, name, family)
        roots = _lora_components(pipe)
        _drop_dropout(roots, name)
        _own_factors(roots, name)
        if patched and dora.prepare(roots, name):
            _refresh_group_offload(roots)
    except LoraSelectionError:
        raise
    except Exception as exc:
        damaged = damaged_file_reason(path)
        if damaged:
            raise LoraSelectionError(damaged) from exc
        # these families read LoKr and LoRA names themselves and say what is wrong
        why = None if family in NORMALIZED_FAMILIES else _unusable_kind(path, exc)
        if why is None:
            raise
        logger.warning("diffusion.lora: %s did not load: %s: %s", name, type(exc).__name__, exc)
        raise LoraSelectionError(f"{name} {why}") from exc


def _split_changes(
    pipe: Any, path: str, name: str, family: Optional[str]
) -> tuple[dict, Optional[dict]]:
    from . import diffusion_lora_changes as lora_changes

    if family not in lora_changes.FAMILIES or not any(
        map(lora_changes.is_change, _source_keys(path))
    ):
        return {}, None
    changes, layers = lora_changes.split(pipe.transformer, read_lora_file(path), name, family)
    return changes, _down_up_names(layers)


def _load_adapter(pipe: Any, path: str, name: str, family: Optional[str]) -> None:
    from . import diffusion_lora_changes as lora_changes

    changes, layers = _split_changes(pipe, path, name, family)
    _load_layers(pipe, path, name, family, layers)
    if changes:
        lora_changes.attach(pipe, name, changes)


def _load_layers(
    pipe: Any, path: str, name: str, family: Optional[str], layers: Optional[dict]
) -> None:
    """``layers``: the file without its norm and bias changes, or None to read ``path``."""
    from . import diffusion_lora_changes as lora_changes
    from .diffusion_lora_addmm import install as _install_lora_addmm
    from .diffusion_lora_addmm import prepare as _prepare_lora_sum

    _install_lora_addmm()
    _prepare_lora_sum()
    _remember_requires_grad(pipe)
    if family not in NORMALIZED_FAMILIES:
        check_alphas(path, name)  # the normalised families fold alpha themselves
    if family == IDEOGRAM4_FAMILY:
        _load_ideogram4(pipe, path, name)
        return
    if family == QWEN21_FAMILY:
        _load_qwen21(pipe, path, name, layers)
        return
    if family in FLUX3_FAMILIES:
        _load_flux3(pipe, path, name)
        return
    if family == ZIMAGE_FAMILY and _load_zimage(pipe, path, name):
        return
    if family not in NORMALIZED_FAMILIES:
        state = _flux2_names(path, family, layers)
        if state is None:
            state = _flux1_names(pipe, path, family, name)
        if state is None and layers is not None:
            state = normalize_lora(layers, family, _rewrite_metadata(path))
        if state is None:
            state = _one_spelling(path, family)
        if state is None:
            state = _fill_missing_alphas(path)
        _load_lora_weights(pipe, path if state is None else state, name)
        _require_loaded(pipe, name)
        return
    whole = read_lora_file(path) if layers is None else layers
    raw = _down_up_names(whole) if _diffusers_misreads(list(whole)) else whole
    raw = lora_changes.drop_unread_factors(raw, family, name)
    dotted = _dotted_kohya_keys(pipe, raw, family)
    if family == "krea-2":
        dotted = krea2_drop_unused_projections(dotted, pipe.transformer)
    lokr, rest = split_lokr(dotted)

    def normalized(metadata: Optional[dict] = None) -> dict:
        out = normalize_lora(rest, family, metadata)
        return krea2_fused_qkv(pipe.transformer, out) if family == "krea-2" else out

    plain = normalized()
    if not any(".lora_" in k for k in plain):
        plain = {}
    if plain:
        # A file needing no rewrite loads by path: diffusers reads lora_alpha / rank from its metadata, not a dict.
        unchanged = not lokr and plain.keys() == raw.keys() and all(plain[k] is raw[k] for k in raw)
        unchanged = unchanged and layers is None and raw is whole
        if not unchanged and (os.environ.get(REWRITE_METADATA_ENV) or "").strip().lower() not in (
            "0",
            "off",
            "false",
            "no",
        ):
            metadata = read_lora_metadata(path)
            if metadata is not None:
                plain = normalized(metadata)
        # PEFT injects only into bare Linears: unwrap LoKR while it runs, then rewrap what sits there now.
        wrappers = _unwrap_kron(pipe)
        try:
            _load_lora_weights(pipe, path if unchanged else plain, name)
        finally:
            _rewrap_kron(wrappers)
            if wrappers:
                _refresh_group_offload(_kron_roots(pipe))
        if not _adapter_loaded(pipe, name):
            raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")
    if lokr:
        attached = _attach_lokr(pipe, name, lokr, family)
        _refresh_group_offload(_kron_roots(pipe))
        if not plain:
            pipe.__dict__.setdefault(KRON_ONLY_ATTR, set()).add(name)
        logger.info("diffusion.lora: %s applies %d LoKR module(s)", name, attached)
    if not plain and not lokr:
        raise ValueError(f"{name} holds no LoRA or LoKR weights this loader recognises")


def _kron_roots(pipe: Any) -> list:
    roots = {
        id(adapter.root): adapter.root
        for adapters in pipe.__dict__.get(KRON_ATTR, {}).values()
        for adapter in adapters
    }
    return list(roots.values())


def _refresh_group_offload(roots: list) -> None:
    """Group offloading lists tensors when applied, so re-apply it after LoKR buffers change."""
    if not roots:
        return
    from diffusers.hooks.group_offloading import _maybe_remove_and_reapply_group_offloading

    for root in roots:
        _maybe_remove_and_reapply_group_offloading(root)


def _unwrap_kron(pipe: Any) -> list:
    out = []
    seen: set = set()
    for adapters in pipe.__dict__.get(KRON_ATTR, {}).values():
        for adapter in adapters:
            wrapper = adapter.wrapper
            if id(wrapper) in seen:
                continue
            seen.add(id(wrapper))
            parent, attr = _parent_of(adapter.root, wrapper)
            setattr(parent, attr, wrapper.base_layer)
            out.append((parent, attr, wrapper))
    return out


def _rewrap_kron(wrappers: list) -> None:
    for parent, attr, wrapper in wrappers:
        wrapper.base_layer = getattr(parent, attr)
        setattr(parent, attr, wrapper)


def kron_names(pipe: Any) -> tuple[str, ...]:
    return tuple(pipe.__dict__.get(KRON_ATTR, {}))


def set_adapter_weights(pipe: Any, names: list, weights: list) -> None:
    set_kron_weights(pipe, dict(zip(names, weights)))
    kron_only = pipe.__dict__.get(KRON_ONLY_ATTR, set())
    pairs = [(n, w) for n, w in zip(names, weights) if n not in kron_only]
    if pairs or not kron_only:
        import torch

        # A streamed render leaves inference tensors, on which PEFT may set requires_grad only in this mode.
        streamed = any(p.is_inference() for r in _lora_components(pipe) for p in r.parameters())
        with torch.inference_mode(streamed):
            pipe.set_adapters([n for n, _w in pairs], adapter_weights = [w for _n, w in pairs])


def kron_only_selection(pipe: Any) -> bool:
    names = [entry[0] for entry in getattr(pipe, "_unsloth_loras", ()) or ()]
    kron_only = pipe.__dict__.get(KRON_ONLY_ATTR, set())
    return bool(names) and all(name in kron_only for name in names)


def set_kron_weights(pipe: Any, weights: dict) -> None:
    from . import diffusion_lora_changes as lora_changes
    lora_changes.set_weights(pipe, weights)
    for adapter_name, adapters in pipe.__dict__.get(KRON_ATTR, {}).items():
        for adapter in adapters:
            adapter.set_weight(float(weights.get(adapter_name, 0.0)))


def unload_adapters(pipe: Any, *, keep_changes: bool = False) -> None:
    """``keep_changes``: the layers were merged, the norm and bias changes stay applied."""
    from .diffusion_lora_placement import keep_placement
    with keep_placement(pipe):
        _unload_adapters(pipe, keep_changes)


def _unload_adapters(pipe: Any, keep_changes: bool) -> None:
    from . import diffusion_lora_changes as lora_changes

    if not keep_changes:
        lora_changes.remove(pipe)
    roots = _kron_roots(pipe)
    for adapters in pipe.__dict__.pop(KRON_ATTR, {}).values():
        for adapter in adapters:
            adapter.remove()
    pipe.__dict__.pop(KRON_ONLY_ATTR, None)
    try:
        pipe.unload_lora_weights()
    finally:
        # Without this an attach + detach does not reproduce the render before it.
        _restore_requires_grad(pipe)
    _refresh_group_offload(roots)
