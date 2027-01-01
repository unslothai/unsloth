# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Converts the released DeepSeek-V4.1 checkpoint for transformers versions that cannot load it directly."""

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import PurePosixPath, PureWindowsPath

import torch

__all__ = [
    "keep_fp4_experts_packed",
    "native_key",
    "convert_released_checkpoint",
    "released_needs_conversion",
    "saved_needs_conversion",
]

_RENAMES = [
    (r"^layers\.(\d+)\.engram\.embed\.weight$", r"engram_tables.\1.weight"),
    (r"^layers\.(\d+)\.engram\.embed\.scale$", r"engram_tables.\1.weight_scale_inv"),
    (r"\.attn\.", ".self_attn."),
    (r"\.ffn\.", ".mlp."),
    (r"^embed\.weight$", "embed_tokens.weight"),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_attn_fn$", ".attn_hc.fn"),
    (r"\.hc_attn_base$", ".attn_hc.base"),
    (r"\.hc_attn_scale$", ".attn_hc.scale"),
    (r"\.hc_ffn_fn$", ".ffn_hc.fn"),
    (r"\.hc_ffn_base$", ".ffn_hc.base"),
    (r"\.hc_ffn_scale$", ".ffn_hc.scale"),
    (r"\.attn_sink$", ".sinks"),
    (r"\.wq_a\.", ".q_a_proj."),
    (r"\.q_norm\.", ".q_a_norm."),
    (r"\.wq_b\.", ".q_b_proj."),
    (r"\.self_attn\.wkv\.", ".self_attn.kv_proj."),
    (r"\.compressor\.wkv\.", ".compressor.kv_proj."),
    (r"\.compressor\.wgate\.", ".compressor.gate_proj."),
    (r"\.compressor\.norm\.", ".compressor.kv_norm."),
    (r"\.indexer\.wk\.", ".indexer.k_proj."),
    (r"\.wo_a\.", ".o_a_proj."),
    (r"\.wo_b\.", ".o_b_proj."),
    (r"\.gate\.bias_vl$", ".gate.e_score_correction_bias_vl"),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.shared_experts\.w1\.", ".shared_experts.gate_proj."),
    (r"\.shared_experts\.w2\.", ".shared_experts.down_proj."),
    (r"\.shared_experts\.w3\.", ".shared_experts.up_proj."),
]
_DROPPED = re.compile(r"^(mtp\.|vision\.|aligner\.|image_(start|end|newline)$)")
_EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
# FP8/INT8 expert scales and zero points are folded in here, not left for transformers.
_EXPERT_WEIGHT_SCALE = re.compile(
    r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight_(scale|zero_point)$"
)
_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def native_key(name):
    """Released tensor name to state-dict name; None for tensors the text model does not hold."""
    if _DROPPED.match(name):
        return None
    if name in ("head.weight", "lm_head.weight"):
        return "lm_head.weight"
    for pattern, target in _RENAMES:
        name = re.sub(pattern, target, name)
    return "model." + name


def _dequant_fp8(weight, scale):
    out_dim, in_dim = weight.shape
    bo, bi = out_dim // scale.shape[0], in_dim // scale.shape[1]
    w = weight.float().view(out_dim // bo, bo, in_dim // bi, bi) * scale.float()[:, None, :, None]
    return w.view(out_dim, in_dim).to(torch.bfloat16)


def _export_scale(scale):
    if scale.dtype == torch.uint8:  # MXFP8: the exponent of a power of two
        scale = (scale.float() - 127).exp2()
    return scale if scale.dim() == 2 else scale.reshape(-1, 1)


def _dequant_fp4(
    packed,
    scale,
    block = 32,
):
    """inference/convert.py:28-36: two e2m1 values per byte, low nibble first, times the e8m0 scale per 32."""
    lut = torch.tensor(_FP4, dtype = torch.float32)
    u = packed.view(torch.uint8)
    x = torch.stack([lut[(u & 15).long()], lut[(u >> 4).long()]], dim = -1).flatten(-2)
    rows = x.shape[0]
    x = x.view(rows, -1, block) * scale.float().view(rows, -1, 1)
    return x.view(rows, -1).to(torch.bfloat16)


def keep_fp4_experts_packed():
    """Packed unless UNSLOTH_DSV41_FP4_EXPERTS=bf16/0; full finetuning needs bf16 (packed uint8 cannot train)."""
    requested = os.environ.get("UNSLOTH_DSV41_FP4_EXPERTS")
    full_finetuning = os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
    if requested is None or not requested.strip():
        return not full_finetuning
    packed = requested.strip().lower() not in ("bf16", "0", "dense")
    if packed and full_finetuning:
        raise RuntimeError(
            f"Unsloth: full finetuning DeepSeek-V4.1 trains the routed experts, which cannot stay MXFP4-packed "
            f"(UNSLOTH_DSV41_FP4_EXPERTS={requested}). Unset UNSLOTH_DSV41_FP4_EXPERTS (full finetuning then "
            "dequantizes them to bf16), or train LoRA on the packed experts instead."
        )
    return packed


def _e8m0_bytes(scale):
    """The release's per-32 e8m0 scales as uint8 biased exponents (2^(b - 127)), the MXFP4 scale encoding."""
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None and scale.dtype == e8m0:
        return scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        return scale
    s = scale.float()
    exponent = torch.log2(s)
    if not torch.equal(exponent, exponent.round()):
        raise ValueError("Unsloth: DeepSeek-V4.1 fp4 expert scales are not powers of two")
    return (exponent.round() + 127).clamp(0, 254).to(torch.uint8)


def _pack_fp4(
    packed,
    scale,
    block = 32,
):
    """int8 [out, in / 2] and scale [out, in / 32] -> blocks [out, in / 32, 16], uint8 scales [out, in / 32]"""
    u = packed.view(torch.uint8)
    rows = u.shape[0]
    return u.reshape(rows, -1, block // 2).contiguous(), _e8m0_bytes(scale).reshape(
        rows, -1
    ).contiguous()


def _transformers_major():
    try:
        import transformers
        return int(transformers.__version__.split(".")[0])
    except Exception:
        return 0


def _checked_shard(name):
    """Shard must be relative and inside the dir; lexical check so symlinked Hub blobs work."""
    bad = not isinstance(name, str) or not name
    if not bad:
        for pure in (PurePosixPath(name), PureWindowsPath(name)):
            if pure.is_absolute() or pure.drive or pure.anchor or ".." in pure.parts:
                bad = True
                break
    if bad:
        raise ValueError(
            f"Unsloth: DeepSeek-V4.1 checkpoint index names an unsafe shard path {name!r}"
        )
    return name


def _released_name(name):
    """transformers 5 saves a loaded release under its own names with the prefix of the model, except for `head`."""
    return name.removeprefix("model.")


def _read_index(src):
    index = os.path.join(src, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding = "utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        for shard in weight_map.values():
            _checked_shard(shard)
        return weight_map
    from safetensors import safe_open

    single = os.path.join(src, "model.safetensors")
    with safe_open(single, "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def released_needs_conversion():
    """True when transformers itself cannot load the release; UNSLOTH_DSV41_CONVERT=1 / 0 forces it."""
    forced = os.environ.get("UNSLOTH_DSV41_CONVERT")
    if forced in ("0", "1"):
        return forced == "1"
    try:
        import transformers.core_model_loading as core
        if not hasattr(core, "WeightConverter"):
            return True
    except Exception:
        return True
    try:
        import inspect
        from transformers import FineGrainedFP8Config

        params = inspect.signature(FineGrainedFP8Config.__init__).parameters
        return not ("expert_dtype" in params and "scale_fmt" in params)
    except Exception:
        return True


def saved_needs_conversion(names):
    """The same for a save by transformers 5, whose released names carry the prefix of the model."""
    if not released_needs_conversion():
        return False
    try:
        from transformers.core_model_loading import WeightRenaming
    except Exception:
        return True
    if os.environ.get("UNSLOTH_DSV41_CONVERT") == "1":
        return True
    if any(re.search(r"\.(attn|ffn)\..*\.scale$", name) for name in names):
        return True  # still quantized as released
    # Without a scope, `^embed` and `^head` do not match behind the prefix.
    return "model.embed.weight" in names and not hasattr(WeightRenaming("a", "b"), "scope_prefix")


def _looks_local(path):
    """True for strings that cannot be a Hub repo id."""
    if os.path.isabs(path) or path.startswith((".", "~")):
        return True
    return "\\" in path or path.count("/") > 1


def _source_dir(
    path,
    subfolder = None,
    **hub_kwargs,
):
    sub = str(subfolder or "").replace("\\", "/").strip("/")
    if sub:
        _checked_shard(sub)
    local = os.path.expanduser(os.fspath(path))
    if os.path.isdir(local):
        base = local
    elif _looks_local(local):
        # A Hub id is "name" or "namespace/name"; anything else is a local path that does not exist.
        raise FileNotFoundError(
            f"Unsloth: DeepSeek-V4.1 checkpoint directory {local!r} does not exist (or is not a directory)."
        )
    else:
        from huggingface_hub import snapshot_download

        allowed = {
            k: v
            for k, v in hub_kwargs.items()
            if k in ("cache_dir", "token", "revision", "local_files_only")
        }
        patterns = ["*.safetensors", "*.json", "tokenizer*", "*.jinja"]
        if sub:
            patterns = [sub + "/" + p for p in patterns]
        base = snapshot_download(str(path), allow_patterns = patterns, **allowed)
    return os.path.join(base, *sub.split("/")) if sub else base


def _has_nvfp4_experts(weight_map):
    return any(name.endswith(".weight_scale_2") for name in weight_map)


def _has_scaled_fp8_experts(weight_map):
    return any(
        name.endswith(".weight_scale")
        and _EXPERT_WEIGHT_SCALE.match(_released_name(name))
        and name[: -len("_scale")] in weight_map
        for name in weight_map
    )


def _usable_copy(src, done):
    """An empty marker on these files came from a version that copied packed bytes or unscaled FP8 numbers as weights."""
    if not os.path.isfile(done):
        return False
    if os.path.getsize(done) > 0:
        return True
    index = _read_index(src)
    return not (_has_nvfp4_experts(index) or _has_scaled_fp8_experts(index))


def _target_dir(src):
    root = os.environ.get("UNSLOTH_DSV41_CONVERTED_DIR")
    if not root:
        home = os.environ.get("HF_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        root = os.path.join(home, "unsloth_converted", "deepseek_v41")
    stamp = []
    for f in sorted(os.listdir(src)):
        if f.endswith((".safetensors", ".json")):
            st = os.stat(os.path.join(src, f))
            stamp.append(f"{f}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}")
    mode = "fp4packed" if keep_fp4_experts_packed() else "bf16"
    digest = hashlib.sha256(
        (os.path.realpath(src) + "|" + "|".join(stamp) + "|" + mode).encode()
    ).hexdigest()[:16]
    return os.path.join(root, digest)


@contextlib.contextmanager
def _dst_lock(dst):
    """Inter-process lock guarding the completion check, conversion and publication of ``dst``."""
    lock_path = dst + ".lock"
    try:
        from filelock import FileLock
    except Exception:
        FileLock = None
    if FileLock is not None:
        with FileLock(lock_path):
            yield
        return
    try:
        import fcntl
    except Exception:
        fcntl = None
    if fcntl is None:
        yield
        return
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _drop_lock_file(dst):
    """Unlink dst.lock after publish; waiters re-read only the never-removed completion marker."""
    try:
        os.unlink(dst + ".lock")
    except OSError:
        pass


def convert_released_checkpoint(path, **hub_kwargs):
    src = _source_dir(path, **hub_kwargs)
    dst = _target_dir(src)
    if _transformers_major() < 5:
        print(
            "Unsloth: recent transformers 5.x releases load the release directly (fp8 linears and fp4 experts stay "
            "quantized, no converted copy on disk). `pip install -U transformers` is recommended for DeepSeek-V4.1."
        )
    parent = os.path.dirname(dst)
    os.makedirs(parent, exist_ok = True)
    done = os.path.join(dst, ".unsloth_converted")
    with _dst_lock(dst):
        if not os.path.islink(dst) and _usable_copy(src, done):
            _drop_lock_file(dst)
            return dst
        # Private unpredictable staging dir, published by one atomic rename under the lock.
        tmp = tempfile.mkdtemp(prefix = os.path.basename(dst) + ".partial-", dir = parent)
        published = False
        try:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(
                tmp, 0o777 & ~umask
            )  # published with the usual permissions, not mkdtemp's 0700
            _convert_into(src, tmp, dst)
            if os.path.islink(dst):
                os.unlink(dst)
            elif os.path.isdir(dst):
                shutil.rmtree(dst)
            os.replace(tmp, dst)
            published = True
            _drop_lock_file(dst)
        finally:
            if not published:
                shutil.rmtree(tmp, ignore_errors = True)
    return dst


def _convert_into(src, tmp, dst):
    from safetensors import safe_open
    from safetensors.torch import save_file

    index = _read_index(src)
    stored_as = {_released_name(name): name for name in index}
    weight_map = {name: index[stored] for name, stored in stored_as.items()}
    prefixed = any(name.startswith("model.") for name in index)
    handles = {}

    def get(name):
        f = weight_map[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, _checked_shard(f)), "pt")
        return handles[f].get_tensor(stored_as[name])

    nvfp4 = _has_nvfp4_experts(weight_map)
    if nvfp4:
        from ..nvfp4_experts_as_mxfp4 import _View, as_mxfp4_experts

        for f in set(weight_map.values()) - set(handles):
            handles[f] = safe_open(os.path.join(src, _checked_shard(f)), "pt")
        stored, read = (
            as_mxfp4_experts(
                {n: handles[f].get_slice(stored_as[n]) for n, f in weight_map.items()}
            ),
            get,
        )
        weight_map = dict.fromkeys(stored) | {n: f for n, f in weight_map.items() if n in stored}

        def get(name):
            return stored[name][...] if isinstance(stored[name], _View) else read(name)

    scaled_fp8 = not nvfp4 and _has_scaled_fp8_experts(weight_map)
    pack_fp4 = keep_fp4_experts_packed()
    has_fp4 = any(
        _EXPERT.match(n) and n.endswith(".scale") and n[: -len("scale")] + "weight" in weight_map
        for n in weight_map
    )
    print(
        f"Unsloth: converting {'the released DeepSeek-V4.1 checkpoint' if index.keys() == weight_map.keys() else src} "
        "once into Unsloth's layout"
        + (
            "; fp4 experts stay MXFP4-packed, fp8 linears become bf16"
            if pack_fp4 and has_fp4
            else "; fp4 / fp8 weights become bf16"
        )
        + f" ({dst})."
    )
    packed_experts = False
    groups = {}
    for name in weight_map:
        m = re.match(r"^layers\.(\d+)\.", name)
        groups.setdefault(int(m.group(1)) if m else -1, []).append(name)
    new_map = {}
    try:
        for gi, (group, names) in enumerate(sorted(groups.items())):
            out, experts = {}, {}
            for name in names:
                if name.endswith(".scale") and ".engram.embed." not in name:
                    continue  # consumed with its weight
                if (
                    scaled_fp8
                    and _EXPERT_WEIGHT_SCALE.match(name)
                    and re.sub("_(scale|zero_point)$", "", name) in weight_map
                ):
                    continue
                em = _EXPERT.match(name)
                if em:
                    if em.group(4) == "scale":
                        continue
                    layer, e, which = int(em.group(1)), int(em.group(2)), em.group(3)
                    w = get(name)
                    scale_name = name[: -len("weight")] + "scale"
                    if w.dtype == torch.int8 and scale_name in weight_map and pack_fp4:
                        experts.setdefault(layer, {})[(e, which)] = _pack_fp4(w, get(scale_name))
                        continue
                    if w.dtype == torch.int8 and scale_name in weight_map:
                        w = _dequant_fp4(w, get(scale_name))
                    elif w.dtype == torch.float8_e4m3fn and scale_name in weight_map:
                        w = _dequant_fp8(w, get(scale_name))
                    elif (
                        w.dtype in (torch.float8_e4m3fn, torch.int8)
                        and name + "_scale" in weight_map
                    ):
                        if name + "_zero_point" in weight_map:
                            zero = get(name + "_zero_point").float()
                            w = w.float() - (zero if zero.dim() == 2 else zero.reshape(-1, 1))
                        w = _dequant_fp8(w, _export_scale(get(name + "_scale")))
                    experts.setdefault(layer, {})[(e, which)] = w
                    continue
                key = native_key(name)
                if key is None:
                    continue
                if prefixed and stored_as.get(name) == name and key != "lm_head.weight":
                    key = name  # not under the model: a weight that a subclass added
                t = get(name)
                scale_name = name[: -len("weight")] + "scale" if name.endswith(".weight") else None
                if (
                    t.dtype == torch.float8_e4m3fn
                    and scale_name in weight_map
                    and ".engram.embed." not in name
                ):
                    t = _dequant_fp8(t, get(scale_name))
                elif t.dtype == getattr(torch, "float8_e8m0fnu", None):
                    # transformers 4.57 safetensors lacks F8_E8M0; 2^k is exact in fp32.
                    t = t.float()
                out[key] = t.contiguous()
            for layer, parts in experts.items():
                n = 1 + max(e for e, _ in parts)
                if isinstance(parts[(0, "w1")], tuple):
                    # MXFP4 stacks: rows [w1; w3] per expert, like the bf16 gate_up_proj
                    packed_experts = True
                    prefix = f"model.layers.{layer}.mlp.experts."
                    for kind, idx in (("blocks", 0), ("scales", 1)):
                        out[prefix + f"gate_up_{kind}"] = torch.stack(
                            [
                                torch.cat([parts[(e, "w1")][idx], parts[(e, "w3")][idx]], 0)
                                for e in range(n)
                            ]
                        )
                        out[prefix + f"down_{kind}"] = torch.stack(
                            [parts[(e, "w2")][idx] for e in range(n)]
                        )
                    continue
                gate_up = torch.stack(
                    [torch.cat([parts[(e, "w1")], parts[(e, "w3")]], 0) for e in range(n)]
                )
                down = torch.stack([parts[(e, "w2")] for e in range(n)])
                out[f"model.layers.{layer}.mlp.experts.gate_up_proj"] = gate_up
                out[f"model.layers.{layer}.mlp.experts.down_proj"] = down
            if out:
                fname = f"model-{gi:05d}.safetensors"
                save_file(out, os.path.join(tmp, fname), metadata = {"format": "pt"})
                new_map.update({k: fname for k in out})
    finally:
        handles.clear()
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding = "utf-8") as f:
        json.dump({"metadata": {}, "weight_map": new_map}, f)
    with open(os.path.join(src, "config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    kept = (
        "bitsandbytes",
        "compressed-tensors",
    )  # only experts are decoded above; the rest stays quantized
    if (config.get("quantization_config") or {}).get("quant_method") not in kept:
        config.pop("quantization_config", None)
    if packed_experts:
        config["unsloth_experts_format"] = "mxfp4"
        if isinstance(config.get("text_config"), dict):
            config["text_config"]["unsloth_experts_format"] = "mxfp4"
    with open(os.path.join(tmp, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 1)
    for f in os.listdir(src):
        if (
            f.startswith("tokenizer")
            or f.endswith(".jinja")
            or f in ("generation_config.json", "special_tokens_map.json")
        ):
            shutil.copy(os.path.join(src, f), os.path.join(tmp, f))
    with open(os.path.join(tmp, ".unsloth_converted"), "w", encoding = "utf-8") as f:
        f.write("nvfp4" if nvfp4 else "fp8" if scaled_fp8 else "")
