# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA and LyCORIS LoKR files on Anima, Krea 2 and MOSS-Image, plus Ideogram 4's key layouts. LoKR runs as
``KronLinear`` slots sharing PEFT's adapter names: :func:`set_adapter_weights` / :func:`unload_adapters` replace
diffusers' adapter calls."""

from __future__ import annotations

import contextlib
import os
import re
from typing import Any, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

KRON_ATTR = "_unsloth_kron_adapters"
# Adapter names whose file held LoKR modules only: diffusers has no PEFT adapter of that name to set.
KRON_ONLY_ATTR = "_unsloth_kron_only"
# Set on each base weight that required grad before an adapter loaded; unloading gives the flag back.
# PEFT freezes the base weights it injects into and unloading leaves them frozen, while torch.matmul picks its kernel
# from requires_grad even under no_grad (a non-contiguous 3-D input folds into mm, else runs bmm: other bits on CUDA).
# On the weight itself: an id can be reused by a later weight, and torch.utils.swap_tensors (group offload of torchao
# weights) refuses a weight that has a weakref.
REQUIRES_GRAD_ATTR = "_unsloth_lora_requires_grad"
_PREFIXES = ("diffusion_model.", "model.diffusion_model.", "transformer.")
# Kohya / SimpleTuner keys: the reference layer path with its dots written as underscores.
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
# ai-toolkit keeps Qwen-Image-2.1's SwiGLU input as one ``img_mlp.gate_up`` ([gate; up] rows); diffusers has
# ``gate_layer`` and ``proj``, so PEFT would drop both halves with only a log line.
_QWEN21_GATE_UP_KEY = re.compile(r"\.img_mlp\.gate_up\.(?:lora_(?:A|B|down|up)\.|alpha$)")
_QWEN21_GATE_UP = re.compile(
    r"^(.*\.img_mlp\.)gate_up\.(lora_[AB]\.(?:weight|bias)|lora_magnitude_vector(?:\.weight)?|dora_scale)$"
)
ZIMAGE_FAMILY = "z-image"
# Native Z-Image LoRAs fuse qkv/out: diffusers keeps qkv unsplit (PEFT drops it), raises on out as lora_A/B + .alpha.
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
# Ideogram 4's checkpoint module names, which diffusers' converter reads under ``diffusion_model.`` only. The fused
# ``attention.qkv`` / ``attention.o`` mark the layout: diffusers' own names share ``feed_forward`` / ``adaln_modulation``.
_IDEOGRAM4_NATIVE = re.compile(
    r"(layers\.\d+\.(?:attention\.(?:qkv|o)|feed_forward\.w[123]|adaln_modulation))\.(.+)"
)
_IDEOGRAM4_FUSED = re.compile(r"layers\.\d+\.attention\.(?:qkv|o)\..+")
# musubi-tuner's kohya spelling: the same path with underscores, under ``lora_unet_``.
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


def read_lora_file(path: str) -> dict:
    from safetensors.torch import load_file
    return load_file(str(path))


# "0": a rewritten file ignores its diffusers lora_adapter_metadata (every module at scale 1, as before).
REWRITE_METADATA_ENV = "UNSLOTH_DIFFUSION_LORA_REWRITE_METADATA"
_METADATA_KEY = "lora_adapter_metadata"  # diffusers' LORA_ADAPTER_METADATA_KEY


def read_lora_metadata(path: str) -> Optional[dict]:
    """The transformer's ``LoraConfig`` kwargs diffusers reads from the header on a path load, or None."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework = "pt") as handle:
            metadata = handle.metadata()
    except Exception:  # noqa: BLE001 - unreadable header: no metadata, as diffusers treats it
        return None
    # Every normalised family loads under the "transformer" prefix, so diffusers keeps only those keys.
    return component_lora_config(metadata, "transformer.")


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
    """A newer PEFT's value for a config field left off: dropping the field then changes nothing."""
    return value is None or value is False or (isinstance(value, (dict, list, str)) and not value)


def _lora_config_fields() -> Optional[frozenset]:
    import dataclasses
    try:
        from peft import LoraConfig
        return frozenset(field.name for field in dataclasses.fields(LoraConfig))
    except Exception:  # noqa: BLE001 - no PEFT (or not a dataclass): leave the header to diffusers
        return None


def _read_header(path: str) -> Optional[dict]:
    """The safetensors JSON header, or None when it is unreadable or its declared length is implausible."""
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
    except Exception:  # noqa: BLE001 - unreadable header: the plain load reports it itself
        return None
    return header if isinstance(header, dict) else None


def compatible_lora_header(path: str) -> Optional[dict]:
    """Header minus unset metadata fields this PEFT's ``LoraConfig`` lacks (else diffusers' ``LoraConfig(**metadata)``
    fails on newer-PEFT files, e.g. Qwen-Image-2.1-Lightning); None when nothing to drop. Other keys stay untouched."""
    import json

    fields = _lora_config_fields()
    if fields is None:
        return None
    header = _read_header(path)
    if header is None:
        return None
    try:
        metadata = json.loads(header["__metadata__"][_METADATA_KEY])
    except Exception:  # noqa: BLE001 - no metadata: nothing for LoraConfig to reject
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
    """``path``'s tensors under ``header``: data offsets count from the header's end, so only the header changes."""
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
    """PEFT wraps an ``nn.Linear`` only, so Studio's own int8 layers (the hosted file on a Radeon) stand aside for one
    while it looks: same sizes, dtype and device, one element of memory. Then each goes back, inside its wrapper."""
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


def _load_lora_weights(pipe: Any, source: Any, name: str) -> None:
    """``pipe.load_lora_weights``, through a copy whose adapter metadata this PEFT can instantiate when needed."""
    header = compatible_lora_header(source) if isinstance(source, (str, os.PathLike)) else None
    with _native_layers_as_linears(getattr(pipe, "transformer", None)):
        if header is None:
            pipe.load_lora_weights(source, adapter_name = name)
            return
        import tempfile
        with tempfile.TemporaryDirectory(prefix = "unsloth_lora_") as tmp:
            copy = os.path.join(tmp, os.path.basename(str(source)))
            _write_with_header(str(source), copy, header)
            pipe.load_lora_weights(copy, adapter_name = name)


def _pattern_value(patterns: Any, stem: str, default: Any) -> Any:
    """PEFT's ``get_pattern_key`` rule: the first key that matches the end of ``stem`` on a dot boundary."""
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", stem):
            return value
    return default


def _metadata_scale(metadata: dict, stem: str, rank: int) -> float:
    """PEFT's ``scaling`` for module ``stem`` under this config."""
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
    """``(lokr, rest)``: LoKR tensors by module stem (each with its ``.alpha``), and every other tensor."""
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
    """Plain LoRA tensors as ``lora_A`` / ``lora_B``, ``.alpha`` (else ``metadata``'s scale) folded into ``lora_B``."""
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
    # DoRA too: its norm reads W + scaling * B @ A, so scaling folded into B at scaling 1 is the same layer.
    if metadata is not None:
        for key, a in renamed.items():
            if key.endswith(".lora_A.weight") and key[: -len(".lora_A.weight")] not in scales:
                stem = key[: -len(".lora_A.weight")]
                scales[stem] = _metadata_scale(metadata, _strip(stem), int(a.shape[0]))
    for stem, scale in scales.items():
        if renamed.get(stem + ".lora_B.weight") is None:
            continue  # an alpha with no low-rank pair (some converters write it for every module)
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
    """An ``llm_adapter.embed`` pair is a Linear delta ``B @ A`` on the ``[vocab, dim]`` embedding
    table; PEFT's embedding LoRA computes ``(B' @ A').T``, so ``A' = B.T`` and ``B' = A.T``."""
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
# SimpleTuner trains Krea-2 with ``attn.to_q`` / ``to_k`` / ``to_v`` fused into one ``attn.to_qkv`` (rows q, k, v);
# the in-tree model keeps the three apart, with k and v narrower than q under grouped-query attention.
_KREA2_QKV = ("to_q", "to_k", "to_v")
_KREA2_FUSED_QKV = re.compile(r"^(.*\.attn\.)to_qkv\.(.+)$")
_KREA2_FUSED_STEM = re.compile(r"^(.*\.attn\.)to_qkv$")
_MAGNITUDE_SUFFIXES = ("dora_scale", "lora_magnitude_vector", "lora_magnitude_vector.weight")
# The tensors a module's delta is the product of: one that is all zero leaves the layer untouched.
_FACTOR_SUFFIXES = (
    "lora_A.weight",
    "lora_B.weight",
    "lora_down.weight",
    "lora_up.weight",
) + _LOKR_SUFFIXES


def _moss_fused_qkv(state: dict) -> dict:
    """The fused ``proj.qkv`` as the in-tree ``proj.q`` / ``k`` / ``v``: ``A`` is shared, ``B``'s rows split."""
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
    """The layer a Krea-2 path names: the reference layout (``blocks.0.attn.wq``) or the diffusers one
    (``transformer_blocks.0.attn.to_q``, what SimpleTuner and LyCORIS on the diffusers model write)."""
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
    """Rows of ``attn``'s q, k and v projections in this model, the order they sit in a fused ``to_qkv``."""
    return tuple(
        int(_base_layer(root.get_submodule(attn + name)).weight.shape[0]) for name in _KREA2_QKV
    )


def _dora_magnitude_is_initial(root: Any, stem: str, magnitude: Any) -> bool:
    """True when a DoRA magnitude is still what DoRA starts from: the base weight's norm per output row (PEFT) or per
    input column (LyCORIS ``wd_on_out=False``). With a zero ``B @ A`` that layer is then the base layer."""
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
    """True when ``stem`` leaves its layer untouched: one of its factors is all zero (so ``B @ A`` is zero), every bias
    it carries is zero, and any DoRA magnitude is still the base weight's norm (a trained one rescales the layer even
    with a zero ``B @ A``)."""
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
    """A trainer that fuses q / k / v still saves the separate ``to_q`` / ``to_k`` / ``to_v`` it never ran, untrained
    (a zero factor, zero bias, initial DoRA magnitude): drop them so the fused delta is the only one on those layers.
    A trained one beside a fused one has no single meaning, so it is refused. ``root`` (the transformer) prices a
    DoRA magnitude; without it a sibling carrying one counts as trained."""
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
    """A fused ``attn.to_qkv`` as the model's ``to_q`` / ``to_k`` / ``to_v``: ``lora_A`` (and ``alpha``) is shared,
    ``lora_B``, its bias and a DoRA magnitude split by rows. Row ``i`` of the fused delta ``B @ A`` is row ``i`` of
    ``B`` times ``A``, and a DoRA magnitude scales whole rows, so each piece is exactly that projection's delta."""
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
            # diffusers' Krea-2 loader filters every ``dora_scale`` key, so a split one would load as plain LoRA.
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
    """Split fused gate/up rows, including DoRA magnitudes; the input factor A is shared."""
    out: dict = {}
    for key, value in state.items():
        match = _QWEN21_GATE_UP.match(key)
        if match is None:
            out[key] = value
            continue
        stem, suffix = match.groups()
        if suffix == "dora_scale":
            raise ValueError(
                f"{key}: a fused gate_up DoRA saved as dora_scale is not supported (the magnitudes would be dropped)"
            )
        if suffix.startswith("lora_A."):
            for name in ("gate_layer", "proj"):
                out[f"{stem}{name}.{suffix}"] = value
            continue
        if value.dim() == 0:
            raise ValueError(f"{key}: a fused gate_up tensor must have an output-row dimension")
        rows = int(value.shape[0])
        if rows % 2:
            raise ValueError(
                f"{key}: a fused gate_up LoRA with an odd row count ({rows}) cannot be split into gate_layer and proj"
            )
        half = rows // 2
        out[f"{stem}gate_layer.{suffix}"] = value[:half].contiguous()
        out[f"{stem}proj.{suffix}"] = value[half:].contiguous()
    return out


def _module_names(root: Any) -> set:
    return {n for n, _ in root.named_modules(remove_duplicate = False) if n}


def _qwen21_kohya_rename(pipe: Any, raw: dict) -> Optional[dict]:
    """musubi-tuner / kohya ``lora_unet_`` keys as ``diffusion_model.`` dotted ones, when diffusers' own split of the
    underscores misses a layer (``img_mlp_gate_layer`` becomes ``img_mlp.gate.layer``); None when it maps every one.
    Each flattened name is looked up whole among this model's module paths, so no underscore is guessed."""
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
    # Names only: the converter reads a rank from each down weight and an alpha's value, nothing else.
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
    except Exception:  # noqa: BLE001 - its converter refuses the names: resolve them here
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
            raise ValueError(f"LoRA key {key} names no single layer of this Qwen-Image-2.1 model")
        out[f"diffusion_model.{next(iter(hits))}.{suffix}"] = value
    return out


def _load_qwen21(pipe: Any, path: str, name: str) -> None:
    """Renames the kohya names diffusers mis-splits; a fused ``gate_up`` file is normalized and split instead."""
    raw = read_lora_file(path)
    if not any(_QWEN21_GATE_UP_KEY.search(k) for k in raw):
        # a zero alpha is kohya's alpha = rank, as on every other family; diffusers would scale by 0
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
    """``x @ kron(w1, w2)[rows].T`` without the dense product: row ``i * b1 + k`` and column ``j * b2 + l`` of the
    Kronecker product is ``w1[i, j] * w2[k, l]``, so two small matmuls on a reshaped input give it."""
    a1, a2 = w1.shape
    b1, b2 = w2.shape
    lead = x.shape[:-1]
    t = x.reshape(*lead, a2, b2) @ w2.T  # (..., a2, b1)
    y = (w1 @ t).reshape(*lead, a1 * b1)  # (..., a1, b1) -> rows i * b1 + k
    return y if rows is None else y[..., rows[0] : rows[1]]


def _module_class():
    from torch import nn
    class KronLinear(nn.Module):
        """A Linear plus LoKR deltas, a module rather than a hook (fused int8 paths and compiled forwards skip hooks).
        Each 0-d ``scale`` buffer is filled in place, so compiled code and CUDA graphs need no retrace."""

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


# A Kronecker factor is never larger than the layer it builds (16384 x 16384), so a low-rank pair whose product is
# bigger is malformed: refuse it before multiplying, as a ~400 KB pair can otherwise ask for tens of GB.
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
    """``(w1, w2, alpha_scale)`` like the reference runtime: a factor stored as a low-rank pair is its product, and
    ``alpha / rank`` applies only when one is (rank = that pair's inner size)."""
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
    """The compute dtype of a layer: a quantized weight reports its storage dtype, so fall back to its bias or bf16."""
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
                # The per-target check below only sees each slice: a fused adapter of another height would pass it.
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
    """Splits whose Anima rename names no registered submodule: ``_lokr_targets`` would raise for each.
    One batched rename; an output collision returns nothing ruled out (every split is then tried)."""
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
    """The one dotted path, of every way to re-split ``stem``'s underscores, that names a layer of this model."""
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
        except Exception:  # noqa: BLE001 -- this split names no layer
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
        # diffusers converts only reference-layout names under ``diffusion_model.``; its own layout goes as is.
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
    """diffusers drops keys outside the components it loads into without an error: refuse a file that attached
    nothing. A pipeline that cannot list its adapters is taken at its word."""
    if callable(getattr(pipe, "get_list_adapters", None)) and not _adapter_loaded(pipe, name):
        raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")


def _ideogram4_renames(keys: list) -> dict:
    """``key -> diffusion_model. key`` for an Ideogram 4 file naming the checkpoint modules another way: musubi-tuner's
    ``lora_unet_layers_0_attention_qkv.lora_down.weight``, or a ``transformer.`` prefix on the fused names (its
    convert_lora.py with ``--diffusers_prefix transformer``). Empty when nothing needs renaming."""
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
    """The ``diffusion_model.`` layout diffusers' Ideogram 4 converter splits into ``to_q`` / ``to_k`` / ``to_v``, with
    ``.alpha`` (else ``metadata``'s scale) folded into ``lora_B``; None when no key needs renaming."""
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
    """diffusers converts only the ``diffusion_model.`` spelling of the checkpoint names: it raises on the
    ``transformer.`` one and loads none of the kohya one, so both are renamed first."""
    source: Any = path
    if _ideogram4_renames(_lora_keys(path)):
        source = ideogram4_native_lora(read_lora_file(path), _rewrite_metadata(path))
    else:
        filled = _fill_missing_alphas(path)
        if filled is not None:
            source = filled
    _load_lora_weights(pipe, source, name)
    # diffusers drops keys outside the components it loads into without an error.
    if not _adapter_loaded(pipe, name):
        raise ValueError(f"{name}: none of its LoRA keys name a layer of this model")


def _zimage_native_blocks(keys: list) -> Optional[set]:
    """Blocks with native qkv / out pairs; None if there are none or a block also has split to_* names (two deltas)."""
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
                raise ValueError(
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
                raise ValueError(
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
    except Exception:  # noqa: BLE001 - not safetensors: diffusers reports the error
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
            if param.__dict__.pop(REQUIRES_GRAD_ATTR, False) and param.is_leaf:
                param.requires_grad_(True)


def _rewrite_metadata(path: str) -> Optional[dict]:
    if (os.environ.get(REWRITE_METADATA_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    return read_lora_metadata(path)


def check_alphas(path: str, name: str) -> None:
    """Refuse a negative or non-finite ``.alpha`` before diffusers' converters see it: they split ``alpha / rank``
    by halving until it settles, which never ends for a negative value (a hung worker). A zero alpha is kohya's
    "alpha = rank" and is filled in by ``_fill_missing_alphas``."""
    import math

    from safetensors import safe_open

    try:
        handle = safe_open(str(path), framework = "pt")
    except Exception:  # noqa: BLE001 - not a safetensors file: diffusers' loader reports it as before
        return
    with handle:
        for key in handle.keys():
            if not key.endswith(".alpha"):
                continue
            values = handle.get_tensor(key).float().flatten().tolist()
            bad = next((v for v in values if not (math.isfinite(v) and v >= 0)), None)
            if not values or bad is not None:
                raise ValueError(
                    f"{name}: {key} is {bad if values else 'empty'}; a LoRA alpha must be a positive number "
                    "(the adapter is scaled by alpha / rank)"
                )


def _fill_missing_alphas(path: str) -> Optional[dict]:
    """Alpha = rank for lora_down lacking one and for alpha 0: converters KeyError on the first, zero on the second."""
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
    except Exception:  # noqa: BLE001 - not a safetensors file: diffusers' loader reports it as before
        return None
    present = set(keys) - zero
    fill = {}
    for k in keys:
        for down in (".lora_down.weight", ".lora_A.weight"):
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


FLUX3_FAMILIES = ("flux.3-klein", "flux.3-klein-base")
# The FLUX.3 checkpoint's own module names (what BFL-layout and kohya trainers save) -> diffusers', as diffusers'
# single-file converter renames the weights. Its LoRA converter renames only the block projections.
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
    """``(diffusers module, rows swapped)`` for a FLUX.3 checkpoint module path; a diffusers path maps to itself."""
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
    """The one module, of every way to put dots back into a kohya name, this model has."""
    tokens = flat.split("_")
    if len(tokens) > 16:
        raise ValueError(f"LoRA key {flat} names no layer of this FLUX.3 model")
    found = set()
    for mask in range(1 << (len(tokens) - 1)):
        path = tokens[0] + "".join(
            ("." if mask >> i & 1 else "_") + token for i, token in enumerate(tokens[1:])
        )
        target = flux3_module_name(path)
        if target[0] in names:
            found.add(target)
    if len(found) != 1:
        raise ValueError(f"LoRA key {flat} names no single layer of this FLUX.3 model")
    return next(iter(found))


def _flux3_split(key: str) -> Optional[tuple[str, str, str]]:
    """``(layout, module, suffix)`` of a FLUX.3 LoRA key, else None (left to diffusers)."""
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


def _flux3_native_lora(pipe: Any, raw: dict, path: str) -> Optional[dict]:
    """A FLUX.3 file in BFL / kohya layout as diffusers-named ``lora_A`` / ``lora_B`` (``.alpha`` folded, norm_out rows
    swapped), or None when diffusers' own loader already reads it whole: diffusers-named, or BFL names its converter
    renames onto this model with no ``lora_down`` / ``.alpha`` / norm_out among them."""
    import torch

    split = {key: _flux3_split(key) for key in raw}
    if any(v is None for v in split.values()):
        return None  # DoRA scales, full deltas, unknown prefixes: diffusers' loader reports them as before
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

    if all(
        suffix in ("lora_A.weight", "lora_B.weight", "lora_B.bias")
        # diffusers converts only ``diffusion_model.`` keys, so ``model.diffusion_model.`` ones are renamed here
        and (layout == "diffusers" or (layout == "bfl" and plain_bfl(module)))
        for layout, module, suffix in split.values()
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
                    raise ValueError(f"LoRA key {key} names no layer of this FLUX.3 model")
            resolved[(layout, module)] = target
        target, swap = resolved[(layout, module)]
        if swap:
            swapped.add(target)
        out_key = f"transformer.{target}.{suffix}"
        if out_key in renamed:
            raise ValueError(f"LoRA key {key} names a layer another key already adapts ({target})")
        renamed[out_key] = raw[key]
    normalized = normalize_lora(renamed, FLUX3_FAMILIES[0], _rewrite_metadata(path))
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
    except Exception:  # noqa: BLE001 - not a safetensors file: diffusers' loader reports it as before
        raw = None
    native = None if raw is None else _flux3_native_lora(pipe, raw, path)
    _load_lora_weights(pipe, path if native is None else native, name)
    _require_loaded(pipe, name)


def load_adapter(pipe: Any, path: str, name: str, family: Optional[str]) -> None:
    """One file under ``name``: plain LoRA via ``pipe.load_lora_weights``, LoKR modules as ``KronLinear`` slots."""
    from .diffusion_lora_addmm import install as _install_lora_addmm
    from .diffusion_lora_addmm import prepare as _prepare_lora_sum

    _install_lora_addmm()  # unfolded adapters add their delta in the B GEMM's epilogue
    _prepare_lora_sum()
    _remember_requires_grad(pipe)
    if family not in NORMALIZED_FAMILIES:
        check_alphas(path, name)  # the normalised families fold alpha themselves
    if family == IDEOGRAM4_FAMILY:
        _load_ideogram4(pipe, path, name)
        return
    if family == QWEN21_FAMILY:
        _load_qwen21(pipe, path, name)
        return
    if family in FLUX3_FAMILIES:
        _load_flux3(pipe, path, name)
        return
    if family == ZIMAGE_FAMILY and _load_zimage(pipe, path, name):
        return
    if family not in NORMALIZED_FAMILIES:
        filled = _fill_missing_alphas(path)
        _load_lora_weights(pipe, path if filled is None else filled, name)
        _require_loaded(pipe, name)
        return
    raw = read_lora_file(path)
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
        if not unchanged and (os.environ.get(REWRITE_METADATA_ENV) or "").strip().lower() not in (
            "0",
            "off",
            "false",
            "no",
        ):
            metadata = read_lora_metadata(path)
            if metadata is not None:
                plain = normalized(metadata)
        # PEFT injects only into bare Linears: unwrap LoKR while it runs, then rewrap whatever sits there now.
        wrappers = _unwrap_kron(pipe)
        try:
            _load_lora_weights(pipe, path if unchanged else plain, name)
        finally:
            _rewrap_kron(wrappers)
            if wrappers:
                _refresh_group_offload(_kron_roots(pipe))
        # diffusers drops keys outside the components it loads into without an error.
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
    """Re-apply group offloading on ``roots`` (as diffusers does after PEFT injection): groups list their tensors when
    applied, so LoKR buffers added or dropped since would be missed."""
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
    """``pipe.set_adapters`` for both kinds; a LoKR-only name has no PEFT adapter to set."""
    set_kron_weights(pipe, dict(zip(names, weights)))
    kron_only = pipe.__dict__.get(KRON_ONLY_ATTR, set())
    pairs = [(n, w) for n, w in zip(names, weights) if n not in kron_only]
    if pairs or not kron_only:
        pipe.set_adapters([n for n, _w in pairs], adapter_weights = [w for _n, w in pairs])


def kron_only_selection(pipe: Any) -> bool:
    names = [entry[0] for entry in getattr(pipe, "_unsloth_loras", ()) or ()]
    kron_only = pipe.__dict__.get(KRON_ONLY_ATTR, set())
    return bool(names) and all(name in kron_only for name in names)


def set_kron_weights(pipe: Any, weights: dict) -> None:
    """Every LoKR adapter's weight (name -> weight; an omitted name is 0, as a pinned PEFT scale is)."""
    for adapter_name, adapters in pipe.__dict__.get(KRON_ATTR, {}).items():
        for adapter in adapters:
            adapter.set_weight(float(weights.get(adapter_name, 0.0)))


def unload_adapters(pipe: Any) -> None:
    roots = _kron_roots(pipe)
    for adapters in pipe.__dict__.pop(KRON_ATTR, {}).values():
        for adapter in adapters:
            adapter.remove()
    pipe.__dict__.pop(KRON_ONLY_ATTR, None)
    try:
        pipe.unload_lora_weights()
    finally:
        # Without this an attach + detach does not reproduce the render before it (HiDream-I1's to_out).
        _restore_requires_grad(pipe)
    _refresh_group_offload(roots)
