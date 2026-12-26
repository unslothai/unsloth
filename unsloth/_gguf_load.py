# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`from_pretrained(..., gguf_file = ...)` checks shared by the GPU, CPU and MLX entry points.

No torch / transformers import at module level: the MLX branch of `unsloth/__init__.py` uses this too.
"""

import functools
import importlib.util
import os
import sys

__all__ = [
    "is_gguf_path",
    "require_gguf_package",
    "drop_padded_dims",
    "read_padded_ggufs",
    "refuse_gguf_on_mlx",
    "refuse_gguf_fast_inference",
    "has_tokenizer_files",
    "gguf_only_base_hint",
    "adapter_base",
    "adapter_gguf_load_kwargs",
    "recorded_gguf_retry_kwargs",
    "ADAPTER_GGUF_FILE_KEY",
    "ADAPTER_GGUF_RECORD",
    "cache_original_tokenizer",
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
                read_padded_ggufs()
                return
        except Exception:
            return
    found = "is not installed" if installed is None else f"is {installed}, which is too old"
    raise ImportError(
        f"Unsloth: loading `gguf_file = {gguf_file!r}` needs the `gguf` package (>= {GGUF_MIN_VERSION}), "
        f'which {found}. Install it with `pip install "gguf>={GGUF_MIN_VERSION}"` '
        f'(or `pip install "unsloth[gguf]"`), then load again.'
    )


# GGML_MAX_DIMS: since December 2026 llama.cpp (llama-quantize, llama-gguf-split) writes this many dimensions for
# every tensor, so a weight of (4096, 2048) is stored as (4096, 2048, 1, 1). It used to leave the ones out.
_GGML_MAX_DIMS = 4


def drop_padded_dims(shapes):
    """One file's tensor shapes, ggml order (columns first), without the ones llama.cpp pads them with. A file with
    any shorter shape was not written that way and is returned as it is."""
    shapes = [tuple(int(d) for d in shape) for shape in shapes]
    if any(len(shape) != _GGML_MAX_DIMS for shape in shapes):
        return shapes
    dropped = []
    for shape in shapes:
        while len(shape) > 1 and shape[-1] == 1:
            shape = shape[:-1]
        dropped.append(shape)
    return dropped


def _reads_padded_dims(original, patched):
    functools.update_wrapper(patched, original)
    patched._unsloth_padded_dims = True
    return patched


def _patch_gguf_package_reader(reader_class):
    original = reader_class._build_tensors
    if getattr(original, "_unsloth_padded_dims", False):
        return

    def _build_tensors(self, *args, **kwargs):
        original(self, *args, **kwargs)
        shapes = drop_padded_dims([tensor.shape for tensor in self.tensors])
        self.tensors = [
            tensor
            if len(shape) == len(tensor.shape)
            else tensor._replace(
                shape = tensor.shape[: len(shape)],
                data = tensor.data.reshape(tensor.data.shape[_GGML_MAX_DIMS - len(shape) :]),
            )
            for tensor, shape in zip(self.tensors, shapes)
        ]

    reader_class._build_tensors = _reads_padded_dims(original, _build_tensors)


def _patch_transformers_reader(module):
    original = module._read_tensor_table
    if getattr(original, "_unsloth_padded_dims", False):
        return

    def _read_tensor_table(*args, **kwargs):
        entries, end = original(*args, **kwargs)
        shapes = drop_padded_dims([entry[1][::-1] for entry in entries])  # transformers: rows first
        return [(entry[0], shape[::-1], *entry[2:]) for entry, shape in zip(entries, shapes)], end

    module._read_tensor_table = _reads_padded_dims(original, _read_tensor_table)


def read_padded_ggufs():
    """transformers and the `gguf` package take the padded shapes literally, so a GGUF quantized by a current llama.cpp
    fails to load ("cannot reshape array", size mismatches). Make both read it like every older file."""
    try:
        from gguf.gguf_reader import GGUFReader
        _patch_gguf_package_reader(GGUFReader)
    except Exception:
        pass
    try:
        from transformers.integrations.gguf import reader  # transformers >= 5.18
        _patch_transformers_reader(reader)
    except Exception:
        pass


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


def _gpu_loader_utils():
    """loader_utils if the GPU loader is in use, else None. Never imported here: the CPU loader works without Triton."""
    module = sys.modules.get("unsloth.models.loader_utils")
    return module if hasattr(module, "_share_transformers_model_info") else None


def _known_repo_files(repo_id, revision, token):
    utils = _gpu_loader_utils()
    return None if utils is None else utils._load_repo_files(repo_id, revision, token)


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

            files = _known_repo_files(model_name, revision, token)
            if files is None:
                files = HfApi().list_repo_files(model_name, revision = revision, token = token)
            files = set(files)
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


# Separate file: PEFT warns about unknown keys inside adapter_config.json. Studio writes an absolute path there instead.
ADAPTER_GGUF_RECORD = "unsloth_gguf.json"
ADAPTER_GGUF_FILE_KEY = "unsloth_gguf_file"


def _adapter_config(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
    filename = "adapter_config.json",
):
    """(the adapter's `filename` as a dict, is the adapter local), or (None, local)."""
    import json

    path = os.path.join(model_name, filename)
    local = os.path.isdir(model_name)
    try:
        if not local:
            from huggingface_hub import hf_hub_download

            utils = _gpu_loader_utils()
            if utils is not None:
                revision = utils._confirmed_revision(
                    model_name, revision, token, local_files_only, cache_dir
                )
                if utils._cached_as_missing(model_name, filename, revision, cache_dir):
                    return None, local
            path = hf_hub_download(
                model_name,
                filename,
                token = token,
                revision = revision,
                cache_dir = cache_dir,
                local_files_only = bool(local_files_only),
            )
        with open(path, encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return None, local
    return (config if isinstance(config, dict) else None), local


def adapter_base(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """The adapter's `base_model_name_or_path`, else None (also for a Hub adapter's network-share base)."""
    config, local = _adapter_config(model_name, token, revision, cache_dir, local_files_only)
    base = (config or {}).get("base_model_name_or_path")
    if not isinstance(base, str) or not base or (not local and _is_network_share(base)):
        return None
    return base


def adapter_gguf_load_kwargs(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """{"gguf_file", "gguf_packed"} the adapter was trained on (ADAPTER_GGUF_RECORD, else Studio's key), else None.
    Studio's absolute path becomes the path inside the base folder or Hub snapshot."""
    where = (model_name, token, revision, cache_dir, local_files_only)
    record, _ = _adapter_config(*where, filename = ADAPTER_GGUF_RECORD)
    config, _ = _adapter_config(*where)
    if record:
        gguf_file, packed = record.get("gguf_file"), record.get("gguf_packed")
    else:
        gguf_file, packed = (config or {}).get(ADAPTER_GGUF_FILE_KEY), None
    if not isinstance(gguf_file, str) or not gguf_file.lower().endswith(".gguf"):
        return None
    if os.path.isabs(gguf_file):
        base = (config or {}).get("base_model_name_or_path")
        path = gguf_file.replace("\\", "/")
        if isinstance(base, str) and os.path.isdir(base):
            try:
                relative = os.path.relpath(gguf_file, base)
            except ValueError:  # Windows: another drive
                return None
            if relative.startswith(".."):
                return None
            gguf_file = relative.replace("\\", "/")
        elif "/snapshots/" in path:
            # .../models--org--name/snapshots/<revision>/<file in the repo>
            gguf_file = path.split("/snapshots/", 1)[1].split("/", 1)[-1]
        else:
            return None
        # Studio trains GGUFs only packed.
        packed = True if packed is None else packed
    return {"gguf_file": gguf_file, "gguf_packed": bool(packed)}


def _recorded_gguf_on_disk(
    base,
    gguf_file,
    cache_dir = None,
):
    if os.path.isdir(base):
        return os.path.isfile(os.path.join(base, gguf_file))
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(base, gguf_file, cache_dir = cache_dir), str)
    except Exception:
        return False


def recorded_gguf_retry_kwargs(model_name, kwargs):
    """`kwargs` + the recorded `gguf_file` / `gguf_packed` when `model_name` is an adapter trained on a GGUF of a
    GGUF-only base (or, offline, the recorded file is already on disk), else None. An explicit `gguf_packed` wins."""
    if not isinstance(model_name, (str, os.PathLike)):
        return None
    where = (
        os.fspath(model_name),
        kwargs.get("token"),
        kwargs.get("revision"),
        kwargs.get("cache_dir"),
        bool(kwargs.get("local_files_only")),
    )
    base = adapter_base(*where)
    recorded = adapter_gguf_load_kwargs(*where) if base else None
    if recorded is None:
        return None
    if gguf_only_base_hint(*where) is None and not _recorded_gguf_on_disk(
        base, recorded["gguf_file"], where[3]
    ):
        return None
    print(
        f"Unsloth: {where[0]} was trained on the GGUF `{recorded['gguf_file']}`; loading its base from that file "
        f"(gguf_packed = {recorded['gguf_packed']})."
    )
    packed = kwargs.get("gguf_packed")
    return {
        **kwargs,
        "gguf_file": recorded["gguf_file"],
        # None, not a recorded False: only the user's own False refuses a GGUF that now loads packed.
        "gguf_packed": (recorded["gguf_packed"] or None) if packed is None else packed,
    }


def gguf_only_base_hint(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """A message naming `gguf_file` when `model_name`, or its adapter's base, holds only GGUF weights; else None."""
    adapter = adapter_base(model_name, token, revision, cache_dir, local_files_only)
    base = adapter or model_name
    # `revision` is the adapter's when `model_name` is an adapter; else it is this repo's.
    base_revision = None if adapter else revision
    try:
        folder = base if os.path.isdir(base) else None
        if folder is None and local_files_only:
            from huggingface_hub import snapshot_download
            folder = snapshot_download(
                base, revision = base_revision, cache_dir = cache_dir, local_files_only = True
            )
        if folder is not None:
            # Recursive like the Hub listing: quantizations often sit in subfolders (UD-IQ1_S/...).
            files = []
            for root, dirs, names in os.walk(folder):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                files += [os.path.relpath(os.path.join(root, f), folder) for f in names]
        else:
            from huggingface_hub import HfApi
            files = _known_repo_files(base, base_revision, token)
            if files is None:
                files = HfApi().list_repo_files(base, token = token, revision = base_revision)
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
    try:
        with _gguf_tokenizer_scope(model_name, token, local_files_only, cache_dir):
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, gguf_file = gguf_file, **hub_kwargs, **tokenizer_kwargs
            )
    except Exception as error:
        # Packed-only architectures (qwen4exp) read only inside the packed loader's config scope; Studio asks first.
        # transformers' own reader also builds configs its model class refuses (Gemma 4 E2B: per-layer feed forward
        # widths become a list intermediate_size), which the packed scope's mapping reads: retry there once.
        packed_only = _packed_only_arch(error)
        scope = _packed_config_scope()
        if scope is None:
            raise
        try:
            with scope, _gguf_tokenizer_scope(model_name, token, local_files_only, cache_dir):
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name, gguf_file = gguf_file, **hub_kwargs, **tokenizer_kwargs
                )
        except Exception:
            if packed_only:
                raise
        else:
            return _finish_gguf_tokenizer(tokenizer, model_name, gguf_file, hub_kwargs)
        # Bare raise keeps the first error's cause chain (offline detection walks it).
        raise
    return _finish_gguf_tokenizer(tokenizer, model_name, gguf_file, hub_kwargs)


def cache_original_tokenizer(gguf_path, token = None):
    """Before a local-files-only load of `gguf_path`, caches the original tokenizer.json it may need; errors are ignored."""
    try:
        _gguf_packed()._cache_original_tokenizer(gguf_path, token)
    except Exception:
        pass


def _gguf_tokenizer_scope(
    repo,
    token,
    local_files_only,
    cache_dir = None,
):
    import contextlib

    scope = contextlib.ExitStack()
    try:
        gguf_packed = _gguf_packed()
        scope.enter_context(
            gguf_packed._gguf_tokenizer_hub(repo, token, local_files_only, cache_dir)
        )
        scope.enter_context(gguf_packed._extra_gguf_tokenizer_overrides())
        # Both transformers readers and the overrides above ask for the metadata: parse it once, arrays whole.
        scope.enter_context(gguf_packed._gguf_metadata_memo())
    except Exception:
        pass
    return scope


def _finish_gguf_tokenizer(tokenizer, model_name, gguf_file, hub_kwargs):
    tokenizer = _drop_tokens_outside_the_gguf(tokenizer)
    try:
        gguf_packed = _gguf_packed()
        options = {**hub_kwargs, "local_files_only": True}
        path = gguf_packed._gguf_first_shard(model_name, gguf_file, options)
        gguf_packed._set_gguf_sentencepiece_source(tokenizer, path)
    except Exception:
        pass
    return tokenizer


def _gguf_packed():
    # The CPU backend imports it without Triton (unsloth.models' __init__ needs Triton).
    import sys

    cpu_init = sys.modules.get(f"{__package__}._cpu_init")
    if cpu_init is not None:
        return cpu_init._gguf_packed_module()
    from .models import gguf_packed

    return gguf_packed


def _packed_config_scope():
    """The packed loader's GGUF config scope, or None on a transformers it cannot use."""
    try:
        gguf_packed = _gguf_packed()
        if gguf_packed.gguf_packed_supported() is not None:
            return None
    except Exception:
        return None
    return gguf_packed._extra_gguf_config_archs()


def _packed_only_arch(error):
    try:
        gguf_packed = _gguf_packed()
    except Exception:
        return False
    return gguf_packed.packed_only_gguf_arch(error) is not None


def _drop_tokens_outside_the_gguf(tokenizer):
    """Drop non-special added tokens past the GGUF's vocabulary (GPT-2's `<|endoftext|>` on Llama 3): they resize the
    embedding, so every LoRA save carries a full copy that llama.cpp's converter refuses."""
    import json

    try:
        backend = tokenizer.backend_tokenizer
        size = backend.get_vocab_size(with_added_tokens = False)
        unknown = tokenizer.unk_token
        if unknown is not None and tokenizer.unk_token_id >= size:
            # Phi-4's GGUF spells its unknown token U+FFFD; the vocabulary holds it byte by byte.
            from transformers.convert_slow_tokenizer import bytes_to_unicode
            spelled = "".join(map(bytes_to_unicode().get, unknown.encode("utf-8")))
            if backend.token_to_id(spelled) is not None:
                tokenizer.unk_token = spelled
        state = json.loads(backend.to_str())
        special = set(getattr(tokenizer, "all_special_tokens", None) or ())
        drop = {t["content"] for t in state["added_tokens"] if t["id"] >= size} - special
        if not drop:
            return tokenizer
        state["added_tokens"] = [t for t in state["added_tokens"] if t["content"] not in drop]
        # tokenizers' own from_str: transformers may wrap the backend in an object without one.
        from tokenizers import Tokenizer

        tokenizer._tokenizer = Tokenizer.from_str(json.dumps(state))
    except Exception:
        pass
    return tokenizer
