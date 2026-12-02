# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`from_pretrained(..., gguf_file = ...)` checks shared by the GPU, CPU and MLX entry points.

No torch / transformers import at module level: the MLX branch of `unsloth/__init__.py` uses this too.
"""

import importlib.util
import os

__all__ = [
    "is_gguf_path",
    "require_gguf_package",
    "refuse_gguf_on_mlx",
    "refuse_gguf_fast_inference",
    "refuse_gguf_packed_on_cpu",
    "has_tokenizer_files",
    "gguf_only_base_hint",
    "adapter_base",
    "load_gguf_tokenizer_if_missing",
]

# transformers' own floor for reading GGUF files.
GGUF_MIN_VERSION = "0.10.0"

# Files a tokenizer builds its vocabulary from. tokenizer_config.json alone is not one: transformers 5 then
# builds an empty tokenizer (vocab 1).
_TOKENIZER_VOCAB_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "vocab.json",
    "vocab.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tekken.json",
)


def is_gguf_path(model_name):
    return isinstance(model_name, (str, os.PathLike)) and os.fspath(model_name).lower().endswith(
        ".gguf"
    )


def _gguf_version():
    try:
        from importlib.metadata import version
        return version("gguf")
    except Exception:
        return None


def require_gguf_package(gguf_file):
    """transformers needs the `gguf` package to read a GGUF file, and Unsloth does not install it by default.
    Raise one clear error before anything downloads instead of transformers' ImportError after the weights."""
    if not gguf_file:
        return
    installed = _gguf_version() if importlib.util.find_spec("gguf") is not None else None
    if installed is not None:
        try:
            from packaging.version import Version
            if Version(installed) >= Version(GGUF_MIN_VERSION):
                return
        except Exception:
            return
    found = "is not installed" if installed is None else f"is {installed}, which is too old"
    raise ImportError(
        f"Unsloth: loading `gguf_file = {gguf_file!r}` needs the `gguf` package (>= {GGUF_MIN_VERSION}), "
        f'which {found}. Install it with `pip install "gguf>={GGUF_MIN_VERSION}"` '
        f'(or `pip install "unsloth[gguf]"`), then load again.'
    )


def refuse_gguf_on_mlx(model_name, gguf_file):
    """Apple Silicon's MLX loader (mlx-lm) reads safetensors only. Without this it drops `gguf_file`: a GGUF-only
    repo fails with "No safetensors found", a .gguf path with NotADirectoryError, and a repo holding both silently
    loads and 4-bit quantizes the safetensors instead of the GGUF that was asked for."""
    if not gguf_file and not is_gguf_path(model_name):
        return
    asked = f"gguf_file = {gguf_file!r}" if gguf_file else f"{os.fspath(model_name)!r}"
    raise NotImplementedError(
        f"Unsloth: the MLX backend on Apple Silicon cannot load GGUF files ({asked}): mlx-lm reads "
        "safetensors checkpoints only. Options:\n"
        "  1. Load the original safetensors model without `gguf_file` (for example `unsloth/Qwen3-0.6B` instead of "
        "`unsloth/Qwen3-0.6B-GGUF`). MLX quantizes it to 4-bit at load with `load_in_4bit = True`.\n"
        "  2. To fine-tune the GGUF's own weights, use Unsloth's PyTorch CPU backend: set "
        "`UNSLOTH_FORCE_GPU_PATH=1` and `UNSLOTH_FORCE_CPU=1` before `import unsloth`, `pip install gguf`, and "
        'pass the repo or folder as `model_name` with `gguf_file = "<file>.gguf"`. The GGUF is dequantized to '
        "16-bit at load.\n"
        "  3. To only run the GGUF, use llama.cpp or Unsloth Studio."
    )


def refuse_gguf_fast_inference(model_name, gguf_file, fast_inference):
    """`fast_inference = True` hands vLLM only the repo or folder name: it has no `gguf_file` argument, so vLLM would
    load the safetensors beside the GGUF (a different checkpoint) or fail on a GGUF-only repo, and the training model
    shares vLLM's weights, which Unsloth cannot read back from vLLM's GGUF-quantized layers. Refuse the pair before
    anything loads instead of training on weights that are not the GGUF that was asked for."""
    if not fast_inference or (not gguf_file and not is_gguf_path(model_name)):
        return
    asked = f"gguf_file = {gguf_file!r}" if gguf_file else f"{os.fspath(model_name)!r}"
    raise NotImplementedError(
        f"Unsloth: `fast_inference = True` (vLLM) cannot load a GGUF file ({asked}): vLLM would read the "
        "repo's safetensors weights (or fail on a GGUF-only repo) instead of the GGUF. Options:\n"
        "  1. Load without `fast_inference`: the GGUF is dequantized to 16-bit (or kept packed with "
        "`gguf_packed = True`) and `model.generate` uses Unsloth's own inference.\n"
        "  2. To generate with vLLM, load the GGUF once without `fast_inference`, save it with "
        '`model.save_pretrained_merged(folder, tokenizer, save_method = "merged_16bit")`, and load that folder '
        "with `fast_inference = True`."
    )


def refuse_gguf_packed_on_cpu(kwargs):
    """The CPU backend loads a GGUF through transformers' dequantizing loader only; `gguf_packed` would reach
    transformers as an unknown keyword and be dropped silently, so the model would load 16-bit while the caller
    asked for packed blocks. Refuse it with the alternatives instead."""
    if not kwargs.get("gguf_packed"):
        kwargs.pop("gguf_packed", None)
        return
    raise NotImplementedError(
        "Unsloth: `gguf_packed = True` keeps GGUF blocks packed for LoRA on CUDA GPUs; the CPU backend cannot "
        "train on packed GGUF weights. Drop `gguf_packed` to load the GGUF dequantized to 16-bit on CPU "
        f"(`gguf_file = {kwargs.get('gguf_file')!r}`), or run on a CUDA GPU."
    )


def has_tokenizer_files(
    model_name,
    revision = None,
    token = None,
    cache_dir = None,
    subfolder = None,
    local_files_only = False,
):
    """Whether a local folder or Hub repo ships a tokenizer vocabulary. GGUF repos often ship only config.json
    next to the .gguf files, whose metadata holds the tokenizer."""
    names = [os.path.join(subfolder, f) if subfolder else f for f in _TOKENIZER_VOCAB_FILES]
    if os.path.isdir(model_name):
        return any(os.path.isfile(os.path.join(model_name, n)) for n in names)
    offline = local_files_only or os.environ.get("HF_HUB_OFFLINE", "0") not in (
        "0",
        "",
        "false",
        "False",
    )
    if not offline:
        try:
            from huggingface_hub import HfApi
            files = set(HfApi().list_repo_files(model_name, revision = revision, token = token))
            return any(n.replace(os.sep, "/") in files for n in names)
        except Exception:
            pass
    # Offline or the Hub is unreachable: what the cache holds.
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return True
    for name in names:
        try:
            found = try_to_load_from_cache(model_name, name, cache_dir = cache_dir, revision = revision)
        except Exception:
            continue
        if isinstance(found, str):
            return True
    return False


def _is_network_share(path):
    try:
        from unsloth_zoo.vision_utils import _is_network_share as is_share
        return bool(is_share(path))
    except ImportError:  # an older unsloth_zoo: plain UNC paths only, as the loader's own guard
        p = path.replace("\\", "/")
        host = p[2:].split("/", 1)[0].lower()
        return (
            os.name == "nt"
            and p.startswith("//")
            and host not in ("", ".", "?", "localhost", "127.0.0.1", "wsl$", "wsl.localhost")
        )


def adapter_base(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """The `base_model_name_or_path` of the PEFT adapter `model_name` names (a folder, or a Hub repo at `revision`),
    else None. A Hub adapter's base on a network share is None: the loader refuses it, and nothing here may touch it."""
    import json

    path = os.path.join(model_name, "adapter_config.json")
    local = os.path.isdir(model_name)
    try:
        if not local:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                model_name,
                "adapter_config.json",
                token = token,
                revision = revision,
                cache_dir = cache_dir,
                local_files_only = bool(local_files_only),
            )
        with open(path, encoding = "utf-8") as f:
            base = json.load(f).get("base_model_name_or_path")
    except Exception:
        return None
    if not isinstance(base, str) or not base or (not local and _is_network_share(base)):
        return None
    return base


def gguf_only_base_hint(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """What to pass when `model_name`, or the base of the adapter it names, holds only GGUF weights; else None. Without
    `gguf_file` such a load fails deep inside a download with a message about the network connection."""
    adapter = adapter_base(model_name, token, revision, cache_dir, local_files_only)
    base = adapter or model_name
    try:
        if os.path.isdir(base):
            files = os.listdir(base)
        else:
            from huggingface_hub import HfApi

            # `revision` is the adapter's when `model_name` is an adapter; else it is this repo's.
            files = HfApi().list_repo_files(
                base, token = token, revision = None if adapter else revision
            )
    except Exception:
        return None
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower())
    if not ggufs or any(f.endswith((".safetensors", ".bin")) for f in files):
        return None
    listed = ", ".join(ggufs[:4]) + (", ..." if len(ggufs) > 4 else "")
    if base != model_name:
        return (
            f"Unsloth: the adapter {model_name} was trained on {base}, which holds only GGUF weights. Pass the file it "
            f'was trained on: from_pretrained({model_name!r}, gguf_file = "...", gguf_packed = True). It has: {listed}.'
        )
    return (
        f'Unsloth: {model_name} holds only GGUF weights. Pick a file with gguf_file = "...", and add gguf_packed = '
        f"True to train a LoRA on its packed weights (without it the file is dequantized to 16-bit). It has: {listed}."
    )


def load_gguf_tokenizer_if_missing(
    model_name,
    gguf_file,
    revision = None,
    token = None,
    cache_dir = None,
    subfolder = None,
    local_files_only = False,
    **tokenizer_kwargs,
):
    """The tokenizer read from the GGUF's metadata when the repo has no tokenizer files of its own, else None
    (load the repo's tokenizer as usual). Without `gguf_file` the tokenizer load ignores the GGUF: transformers 5
    returns an empty tokenizer (vocab 1, so every forward fails on 0 tokens) and 4.57 raises."""
    if not gguf_file or not isinstance(model_name, str):
        return None
    hub_kwargs = dict(revision = revision, token = token, cache_dir = cache_dir, subfolder = subfolder)
    if has_tokenizer_files(model_name, local_files_only = local_files_only, **hub_kwargs):
        return None
    from transformers import AutoTokenizer

    print(
        f"Unsloth: {model_name} has no tokenizer files, so the tokenizer is read from {gguf_file}."
    )
    hub_kwargs = {k: v for k, v in hub_kwargs.items() if v is not None}
    if local_files_only:
        hub_kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, gguf_file = gguf_file, **hub_kwargs, **tokenizer_kwargs
    )
    return _drop_tokens_outside_the_gguf(tokenizer)


def _drop_tokens_outside_the_gguf(tokenizer):
    """transformers' GGUF tokenizer adds its class defaults (GPT-2's `<|endoftext|>` on Llama 3) as new tokens past
    the file's vocabulary. The embedding is then resized for them, and every LoRA save carries a full copy of it that
    llama.cpp's converter refuses. Drop the added tokens past the file's own vocabulary that the tokenizer does not
    use as a special token (a caller's `extra_special_tokens` stay)."""
    import json

    try:
        backend = tokenizer.backend_tokenizer
        size = backend.get_vocab_size(with_added_tokens = False)
        state = json.loads(backend.to_str())
        special = set(getattr(tokenizer, "all_special_tokens", None) or ())
        drop = {t["content"] for t in state["added_tokens"] if t["id"] >= size} - special
        if not drop:
            return tokenizer
        state["added_tokens"] = [t for t in state["added_tokens"] if t["content"] not in drop]
        tokenizer._tokenizer = type(backend).from_str(json.dumps(state))
    except Exception:
        pass
    return tokenizer
