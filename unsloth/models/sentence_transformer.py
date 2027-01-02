# Copyright 2025 electroglyph. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .._no_network import loads_without_network
from .._lora_init_seed import seed_default_lora_init
from .._rope_buffers import keep_rope_out_of_ddp
import logging
import copy

from .loader import (
    FastModel,
    DISABLE_SDPA_MODEL_NAMES,
    _refuse_network_share_raw_adapter_base,
)
from .loader_utils import (
    DEFAULT_DEVICE_MAP,
    _PLANNED_DEVICE_MAPS,
    _tokenizer_revision,
    _tokenizer_wants_local_only,
    is_distributed,
    repos_loaded_instead,
    requested_device_map,
    unmarked_device_map,
)
from ..device_type import DEVICE_TYPE, xpu_keeps_explicit_bf16
from ..tokenizers_compat import has_rust_backend
from ._utils import (
    config_return_dict,
    is_bfloat16_supported,
    resolve_model_class,
    resolve_encoder_attention_implementation,
    maybe_prefetch_hf_snapshot,
    _mark_full_finetuning,
    check_mixed_gpu_placement,
    _trainer_amp_bf16,
    _trainer_replicas,
    _gpu_lacks_bf16,
)
import inspect
import json
import os
import posixpath
import importlib.abc
import sys
import threading
import types
from huggingface_hub import hf_hub_download
from typing import Optional
import torch
from transformers.modeling_outputs import BaseModelOutput
from collections import OrderedDict
from transformers.models.distilbert import modeling_distilbert
from unsloth.models._attn_mask_compat import _prepare_4d_attention_mask_for_sdpa
import transformers
from packaging.version import Version
import re
from transformers import AutoModel, AutoConfig
import tempfile
from huggingface_hub import HfApi, get_token
# Deferred import to avoid an import cycle with unsloth.save (tests/test_cold_import_order.py).


def unsloth_save_pretrained_torchao(*args, **kwargs):
    from ..save import unsloth_save_pretrained_torchao as _impl
    return _impl(*args, **kwargs)


def unsloth_save_pretrained_gguf(*args, **kwargs):
    from ..save import unsloth_save_pretrained_gguf as _impl
    return _impl(*args, **kwargs)


# How unsloth/save.py tells its own shims from functions someone else put here.
unsloth_save_pretrained_torchao._unsloth_deferred_shim = True
unsloth_save_pretrained_gguf._unsloth_deferred_shim = True


import contextlib
import functools
import shutil


_CREATE_TRANSFORMER_MODULE_LOCK = threading.RLock()


@contextlib.contextmanager
def fsdp2_st_usage_snippet(model):
    """Collective: every rank must enter, since the card's usage snippet runs a forward of the sharded model."""
    card = getattr(model, "model_card_data", None)
    run = getattr(card, "run_usage_snippet", None)
    if not callable(run) or "run_usage_snippet" in getattr(card, "__dict__", {}):
        yield
        return
    from .fsdp2_native import native_fsdp2_unsharded

    model.__dict__["to"] = lambda *args, **kwargs: model
    # encode() switches the model to eval mode; a save must not change training mode.
    modes = [(module, module.training) for module in model.modules()]
    try:
        # Older sentence-transformers' encode calls self.forward, which skips the root unit's FSDP2 hooks.
        with native_fsdp2_unsharded(model):
            run()
    except Exception as exc:
        print(f"Unsloth: FSDP2 save: model card usage snippet not computed ({exc}).")
    finally:
        model.__dict__.pop("to", None)
        # Int4PackedLinear and PreTrainedModel act in train(); the flags then fix children shared by two parents.
        for module, training in modes:
            module.train(training)
        for module, training in modes:
            module.training = training
    card.__dict__["run_usage_snippet"] = lambda *args, **kwargs: None
    try:
        yield
    finally:
        card.__dict__.pop("run_usage_snippet", None)


def _save_creates_model_card(save, model, args, kwargs):
    try:
        bound = inspect.signature(save).bind_partial(model, *args, **kwargs)
    except (TypeError, ValueError):
        return kwargs.get("create_model_card", True) is not False
    return bound.arguments.get("create_model_card", True) is not False


# These keys run repo code or reach outside it, so a repo's config may not set them; callers can.
_ST_CONFIG_REFUSED_ARGS = frozenset(
    {
        "weights_only",
        "allow_all_kernels",
        "use_kernels",
        "kernel_config",
        "offload_folder",
        "code_revision",
    }
)
_ST_PLAIN_ATTN = re.compile(r"[A-Za-z0-9_|]+")


def _st_config_path_escapes(value):
    if not isinstance(value, str):
        return False
    norm = value.replace("\\", "/")
    return (
        norm.startswith("/") or re.match(r"[A-Za-z]:", norm) is not None or ".." in norm.split("/")
    )


def _scrub_st_config_load_args(config):
    if not isinstance(config, dict):
        return config
    dropped = []
    for section in ("model_args", "config_args", "tokenizer_args"):
        args = config.get(section)
        if not isinstance(args, dict):
            continue
        for key in list(args):
            value = args[key]
            if (
                key in _ST_CONFIG_REFUSED_ARGS
                or (key == "use_safetensors" and value is not True)
                or (
                    key in ("attn_implementation", "_attn_implementation")
                    and not (isinstance(value, str) and _ST_PLAIN_ATTN.fullmatch(value))
                )
            ):
                args.pop(key)
                dropped.append(f"{section}.{key}")
    if _st_config_path_escapes(config.get("tokenizer_name_or_path")):
        config.pop("tokenizer_name_or_path")
        dropped.append("tokenizer_name_or_path")
    if dropped:
        logging.getLogger(__name__).warning(
            "Unsloth: ignoring loader arguments set by the model's own sentence-transformers config: %s",
            ", ".join(dropped),
        )
    return config


def _install_st_config_load_args_guard():
    """Idempotent: scrubs the load arguments a repo sets for itself, also in nested modules."""
    targets = []
    for module_name, class_name in (
        ("sentence_transformers.models", "Transformer"),
        ("sentence_transformers.sparse_encoder.models", "MLMTransformer"),
    ):
        try:
            targets.append(getattr(importlib.import_module(module_name), class_name))
        except Exception:
            continue
    for cls in targets:
        original = vars(cls).get("load_config")
        if not isinstance(original, classmethod):
            continue
        func = original.__func__
        if getattr(func, "_unsloth_scrubs_load_args", False):
            continue

        def load_config(
            klass,
            *args,
            _original = func,
            **kwargs,
        ):
            return _scrub_st_config_load_args(_original(klass, *args, **kwargs))

        load_config._unsloth_scrubs_load_args = True
        load_config.__wrapped__ = func
        cls.load_config = classmethod(load_config)


def _install_fsdp2_collective_st_save(SentenceTransformer):
    """Under native FSDP2 every rank must call save: shards are gathered to rank 0, which writes."""
    original = getattr(SentenceTransformer, "save", None)
    if original is None or getattr(original, "_unsloth_fsdp2_collective", False):
        return

    def plainly_named(self, args, kwargs):
        # Card prints class names: use the plain ones, not FSDP2's FSDP<Name> subclasses.
        renamed = []
        for module in self.modules():
            cls = type(module)
            if cls.__name__.startswith("FSDP") and "_get_name" not in module.__dict__:
                plain = next((c for c in cls.__mro__[1:] if not c.__name__.startswith("FSDP")), cls)
                module.__dict__["_get_name"] = lambda name = plain.__name__: name
                renamed.append(module)
        try:
            return original(self, *args, **kwargs)
        finally:
            for module in renamed:
                module.__dict__.pop("_get_name", None)

    @functools.wraps(original)
    def save(self, *args, **kwargs):
        from .fsdp2_save import fsdp2_gather_active, fsdp2_gathered, fsdp2_units

        if not fsdp2_units(self):
            return original(self, *args, **kwargs)
        if fsdp2_gather_active():
            # Gather already made the writer; Trainer.save_model ran the snippet on each rank.
            return plainly_named(self, args, kwargs)
        # No card: skip the snippet's unshard + forward.
        snippet = (
            fsdp2_st_usage_snippet(self)
            if _save_creates_model_card(original, self, args, kwargs)
            else contextlib.nullcontext()
        )
        # All parameters, not only trainable ones: ST writes its other modules (Dense) too.
        with snippet, fsdp2_gathered(self) as writer:
            if writer is False:
                return None
            return plainly_named(self, args, kwargs)

    save._unsloth_fsdp2_collective = True
    SentenceTransformer.save = save


def _checkpoint_padding_side(text_tokenizer, model_name, subfolder, **hub_kwargs):
    """The padding side the tokenizer was saved with; tries its own source before `model_name`, which can differ."""
    from transformers.models.auto.tokenization_auto import get_tokenizer_config

    # FastModel's offline window has closed; a cache-only load must not reach the Hub.
    hub_kwargs["local_files_only"] = _tokenizer_wants_local_only(text_tokenizer)
    # The ref FastModel loaded this tokenizer at (unstamped = default branch), not the weights' revision.
    loaded = {**hub_kwargs, "revision": _tokenizer_revision(text_tokenizer)}
    sources = []
    source = getattr(text_tokenizer, "name_or_path", None)
    if isinstance(source, (str, os.PathLike)) and str(source) and str(source) != str(model_name):
        sources.append((str(source), "", loaded))
        sources.append((model_name, subfolder, hub_kwargs))
    else:
        sources.append((model_name, subfolder, loaded))
    default = getattr(type(text_tokenizer), "padding_side", None)
    for name, folder, kwargs in sources:
        try:
            config = get_tokenizer_config(name, subfolder = folder, **kwargs)
            side = config.get("padding_side")
            if side is None and has_rust_backend(text_tokenizer):
                side = _tokenizer_json_padding_side(name, folder, **kwargs)
        except Exception as exception:
            logging.debug("Unsloth: Could not read the saved tokenizer padding side: %s", exception)
            continue
        if side in ("left", "right"):
            return side
        if config or side == "":
            # The tokenizer's own files set no side: like stock, its default applies, not the weights'.
            return default
    return default


def _tokenizer_json_padding_side(name, subfolder, **hub_kwargs):
    from transformers.utils import cached_file

    path = cached_file(
        name,
        "tokenizer.json",
        subfolder = subfolder,
        _raise_exceptions_for_missing_entries = False,
        _raise_exceptions_for_connection_errors = False,
        **hub_kwargs,
    )
    if path is None:
        return None
    with open(path, encoding = "utf-8") as file:
        padding = json.load(file).get("padding")
    # "" = the file exists but serializes no direction.
    return str(padding.get("direction") or "").lower() if isinstance(padding, dict) else ""


def _ensure_sentence_attention_masks(model):
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "gemma3_text" or "flash" not in str(
        getattr(config, "_attn_implementation", "")
    ):
        return False
    # Gemma3 keeps FP32 Q/K, needs SDPA masks; Flash omits them, so flattened rows lose bounds.
    patched = any(
        getattr(module.forward, "__module__", "").startswith("unsloth_zoo.temporary_patches.gemma")
        for module in model.modules()
        if type(module).__name__ == "Gemma3Attention"
    )
    if patched:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("sdpa")
        else:
            config._attn_implementation = "sdpa"
        logging.warning(
            "Unsloth: Using SDPA for patched Gemma3 sentence attention to preserve "
            "padding, sequence boundaries and bidirectional window masks."
        )
        return True
    return False


def _encoder_gc_use_reentrant():
    # Reentrant checkpointing fires a LoRA weight's DDP hook per checkpoint call, which DDP rejects (#4680).
    return not is_distributed()


def _is_force_float32_config(config):
    """Must mirror the loader's FORCE_FLOAT32 match, for paths that skip FastModel."""
    if config is None:
        return False
    from .loader import FORCE_FLOAT32

    try:
        from unsloth_zoo.compiler import get_transformers_model_type
        model_types = list(get_transformers_model_type(config))
    except Exception:
        model_types = [getattr(config, "model_type", "") or ""]
    model_types_all = ",".join(model_types).lower() + ","
    normalised = {t.lower().replace("-", "").replace("_", "") for t in model_types}
    return any(
        name.lower().replace("-", "").replace("_", "") in normalised
        or name.lower() in model_types_all
        for name in FORCE_FLOAT32
    )


def _maybe_upcast_force_float32_inference(st_model):
    inner = getattr(st_model[0], "auto_model", None)
    if inner is None or not _is_force_float32_config(getattr(inner, "config", None)):
        return False
    params = list(st_model.parameters())
    SUPPORTS_BFLOAT16 = is_bfloat16_supported() and not any(
        _gpu_lacks_bf16(p.device) for p in params
    )
    if SUPPORTS_BFLOAT16:
        if any(p.dtype == torch.float16 for p in params):
            print(f"Unsloth: {inner.config.model_type} does not support float16. Using bfloat16.")
            st_model.to(torch.bfloat16)
            return True
        return False
    low = sum(p.numel() for p in params if p.dtype in (torch.bfloat16, torch.float16))
    if low == 0:
        return False
    device = params[0].device
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        # Each 16-bit weight grows by 2 bytes; keep half the free memory for activations.
        if low * 2 > 0.5 * free:
            print(
                f"Unsloth: {inner.config.model_type} does not support float16 and this GPU has no "
                "bfloat16, but float32 weights do not fit. Keeping bfloat16 (emulated, slower). "
                "Pass dtype = torch.float32 to force it."
            )
            return False
    print(
        f"Unsloth: {inner.config.model_type} does not support float16 and this GPU has no "
        "bfloat16. Using float32."
    )
    st_model.to(torch.float32)
    return True


def _apply_max_seq_length(st_model, max_seq_length):
    if max_seq_length is None:
        return
    limits = []
    for module in st_model[0].modules():
        embeddings = getattr(getattr(module, "auto_model", None), "embeddings", None)
        position_embeddings = getattr(embeddings, "position_embeddings", None)
        if isinstance(position_embeddings, torch.nn.Embedding):
            # RoBERTa-style positions start after padding_idx, so 514 rows hold 512 tokens.
            padding_idx = position_embeddings.padding_idx
            limits.append(
                position_embeddings.num_embeddings - (0 if padding_idx is None else padding_idx + 1)
            )
    if limits and max_seq_length > (limit := min(limits)):
        print(
            f"Unsloth: max_seq_length = {max_seq_length} is longer than this model supports. "
            f"Using {limit}."
        )
        max_seq_length = limit
    st_model.max_seq_length = max_seq_length


def _normalize_save_method(save_method):
    if isinstance(save_method, str):
        # strip before replacing spaces so " lora " does not become "_lora_" and bypass the adapter guard.
        return save_method.strip().lower().replace(" ", "_")
    return save_method


def _copy_sentence_encoder_for_merge(model, dtype):
    """Merge an independent encoder; never unload the training model's adapters."""
    from peft import PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    model = copy.deepcopy(getattr(model, "_orig_mod", model))
    adapter_names = None
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        # bnb LoRA merges requantize; merge into a dequantized base instead.
        adapters = []
        if isinstance(model, PeftModel):
            adapter_names = list(model.active_adapters)
            adapters = [
                (name, model.peft_config[name], get_peft_model_state_dict(model, adapter_name = name))
                for name in adapter_names
            ]
            model = model.unload()
        model = model.dequantize()
        model.is_loaded_in_4bit = False
        model.is_loaded_in_8bit = False
        model.to(dtype = dtype)
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        # Fresh adapter layers draw from the global RNG; keep the live run's stream untouched.
        with torch.random.fork_rng(devices = devices):
            for name, config, state in adapters:
                # Residual initializers (OLoRA, PiSSA, LoftQ) already rewrote the base; rerunning one subtracts it twice.
                config = copy.deepcopy(config)
                config.init_lora_weights = False
                if isinstance(model, PeftModel):
                    model.add_adapter(name, config)
                else:
                    model = get_peft_model(model, config, adapter_name = name)
                set_peft_model_state_dict(model, state, adapter_name = name)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload(safe_merge = True, adapter_names = adapter_names)
    return model.to(dtype = dtype)


def _encoder_dir(self, save_directory):
    # sentence-transformers before 3.1 has no save_in_root and puts a Transformer in the root.
    if getattr(self[0], "save_in_root", type(self[0]).__name__ == "Transformer"):
        return str(save_directory)
    return os.path.join(str(save_directory), "0_" + type(self[0]).__name__)


def _encoder_folder_without_lora(self, save_directory):
    from ..save import _is_main_rank, _move_aside_lora_adapter

    encoder_dir = _encoder_dir(self, save_directory)
    if _is_main_rank():
        _move_aside_lora_adapter(encoder_dir)
    return encoder_dir


@contextlib.contextmanager
def _encoder_saves_only_its_config(encoder):
    """Writes only the config: a full copy would cost disk, and a loader would take it before the merged shards."""

    def save_pretrained(save_directory, *args, **kwargs):
        os.makedirs(save_directory, exist_ok = True)
        encoder.config.save_pretrained(save_directory)

    own = encoder.__dict__.get("save_pretrained")
    encoder.__dict__["save_pretrained"] = save_pretrained
    try:
        yield
    finally:
        if own is None:
            del encoder.__dict__["save_pretrained"]
        else:
            encoder.__dict__["save_pretrained"] = own


def _remove_lora_files(folder):
    """Drop LoRA files beside merged weights: Transformers 5 re-applies them, Transformers 4 may load the base."""
    from ..save import _LORA_ADAPTER_FILES, _is_main_rank

    # An older adapter was moved aside, so a config here is of this save. Without one, the files are the user's.
    if not _is_main_rank() or not os.path.isfile(os.path.join(folder, "adapter_config.json")):
        return
    for name in _LORA_ADAPTER_FILES:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            os.remove(path)


def _one_process_writes(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        from ..save import _ddp_export_once
        return _ddp_export_once(fn.__name__.lstrip("_"))(fn)(self, *args, **kwargs)

    return wrapper


def _create_repo_before_export(api, repo_id, private):
    """A refusal stops the push now; another failure may be over after the export, and a mirror may lack this call."""
    try:
        api.create_repo(repo_id = repo_id, private = private, exist_ok = True, repo_type = "model")
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403) or (status == 404 and not api.repo_exists(repo_id)):
            raise
        print(f"Unsloth Warning: Could not create repo: {e}")


def _upload_sentence_model(
    self,
    repo_id,
    write,
    token = None,
    private = None,
    commit_message = "Upload model",
    commit_description = None,
    create_pr = False,
    revision = None,
):
    """`write(folder)` saves the whole sentence model, which is then uploaded from a temporary folder."""
    from ..save import (
        _keep_hub_model_card,
        _names_in,
        _refuse_private_push_to_public_repo,
        _say_what_stays_on_the_hub,
        _temporary_merge_parent,
    )

    token = token or get_token()
    if token is None:
        raise ValueError(
            "No HF token provided. Please provide a token or login with `hf auth login`"
        )
    api = HfApi(token = token)
    if "/" not in repo_id:
        repo_id = f"{api.whoami()['name']}/{repo_id}"
    _create_repo_before_export(api, repo_id, private)
    _refuse_private_push_to_public_repo(repo_id, private, api = api)
    with tempfile.TemporaryDirectory(
        prefix = ".unsloth-merged-", dir = _temporary_merge_parent()
    ) as temp_dir:
        write(temp_dir)
        written = _names_in(_encoder_dir(self, temp_dir))
        commit = api.upload_folder(
            folder_path = temp_dir,
            repo_id = repo_id,
            commit_message = commit_message,
            commit_description = commit_description,
            create_pr = create_pr,
            revision = revision,
            ignore_patterns = (
                ["README.md"] if _keep_hub_model_card(api, repo_id, revision) else None
            ),
        )
    revision = getattr(commit, "pr_revision", None) or revision
    _say_what_stays_on_the_hub(repo_id, written, token, _encoder_dir(self, ""), revision)
    print(f"Unsloth: Pushed to https://huggingface.co/{repo_id}")


@_one_process_writes
def _push_to_hub_merged(
    self,
    repo_id,
    tokenizer = None,
    save_method = "merged_16bit",
    **kwargs,
):
    kwargs.pop("push_to_hub", None)
    upload = {
        name: kwargs.pop(name)
        for name in ("private", "commit_message", "commit_description", "create_pr", "revision")
        if name in kwargs
    }
    _upload_sentence_model(
        self,
        str(repo_id),
        lambda folder: self.save_pretrained_merged(folder, tokenizer, save_method, **kwargs),
        token = kwargs.get("token"),
        **upload,
    )


@_one_process_writes
def _save_pretrained_torchao(
    self,
    save_directory,
    tokenizer = None,
    torchao_config = None,
    push_to_hub = False,
    token = None,
    private = None,
):
    if push_to_hub:
        return _upload_sentence_model(
            self,
            str(save_directory),
            lambda folder: self.save_pretrained_torchao(folder, tokenizer, torchao_config),
            token = token,
            private = private,
        )
    encoder_dir = _encoder_folder_without_lora(self, save_directory)
    self.save_pretrained(save_directory)

    inner_model = self[0].auto_model
    if hasattr(inner_model, "_orig_mod"):
        inner_model = inner_model._orig_mod

    if hasattr(inner_model, "merge_and_unload"):
        inner_model = inner_model.merge_and_unload()

    if tokenizer is None:
        tokenizer = self.tokenizer

    @contextlib.contextmanager
    def patch_unsloth_save():
        original_causal = transformers.AutoModelForCausalLM
        # unsloth_save_pretrained_torchao expects AutoModelForCausalLM.
        transformers.AutoModelForCausalLM = transformers.AutoModel
        try:
            yield
        finally:
            transformers.AutoModelForCausalLM = original_causal

    transformer_dir = os.path.abspath(encoder_dir)
    # It writes to "<folder>-torchao", which beside the export could be another export of the user.
    parent = os.path.dirname(transformer_dir)
    os.makedirs(parent, exist_ok = True)
    temporary = tempfile.mkdtemp(prefix = ".unsloth-torchao-", dir = parent)
    try:
        written = os.path.join(temporary, "model")
        with patch_unsloth_save():
            unsloth_save_pretrained_torchao(
                inner_model,
                written,
                tokenizer = tokenizer,
                torchao_config = torchao_config,
                token = token,
            )
        written = next((d for d in (written + "-torchao", written) if os.path.isdir(d)), None)
        if written is not None:
            shutil.copytree(written, transformer_dir, dirs_exist_ok = True)
            for name in ("model.safetensors", "model.safetensors.index.json"):
                stale = os.path.join(transformer_dir, name)
                if os.path.exists(stale) and not os.path.exists(os.path.join(written, name)):
                    os.remove(stale)
            _remove_lora_files(encoder_dir)
    finally:
        shutil.rmtree(temporary, ignore_errors = True)

    try:
        FastSentenceTransformer._add_unsloth_branding(save_directory)
    except:
        pass
    print(
        "Unsloth: `encode()` of this quantized model needs sentence-transformers 6.2.0 or newer. "
        "With an older version, put `import unsloth` at the top of your script (needs a GPU)."
    )


def _reads_config_as_complete_model():
    return Version(transformers.__version__) >= Version("5.4.0")


def _is_adapter_only_folder(folder):
    try:
        files = os.listdir(folder)
    except (OSError, TypeError, ValueError):
        return False
    return "adapter_config.json" in files and not any(
        name.startswith(("model", "pytorch_model"))
        and name.endswith((".safetensors", ".bin", ".index.json"))
        for name in files
    )


def _adapter_base(config_file):
    with open(config_file, "r", encoding = "utf-8") as f:
        return json.load(f).get("base_model_name_or_path")


def _adapter_repo_base(model_name, **hub_kwargs):
    from transformers.utils import find_adapter_config_file

    if os.path.isdir(model_name) and not _is_adapter_only_folder(model_name):
        return None
    _refuse_network_share_raw_adapter_base(model_name, **hub_kwargs)
    config_file = find_adapter_config_file(model_name, **hub_kwargs)
    return _adapter_base(config_file) if config_file else None


# Overlapping loads would restore each other's patch and leave it installed.
_ADAPTER_LOADER_LOCK = threading.RLock()


@contextlib.contextmanager
def _adapter_base_loader(
    model_name,
    trainable = False,
    **hub_kwargs,
):
    from peft import PeftModel
    from transformers.utils import find_adapter_config_file
    from .loader import _adapter_token_rows, _adapter_vocab_rows, _grow_vocab_for_adapter

    with _ADAPTER_LOADER_LOCK:
        original, left_out = AutoModel.from_pretrained, []
        # These versions match no key of a PEFT adapter and leave it untrained, with only a load report.
        drops_adapter = Version("5.0.0") <= Version(transformers.__version__) < Version("5.6.0")

        owner = threading.get_ident()

        def ours(name):
            return name == model_name and threading.get_ident() == owner

        def _adapter_rows(name):
            return _adapter_vocab_rows(name, **hub_kwargs) or _adapter_token_rows(
                name, **hub_kwargs
            )

        def load(name, *args, **kwargs):
            config_file = None
            if ours(name):
                adapter, wanted = True, trainable or drops_adapter
                if os.path.isdir(name):
                    adapter = _is_adapter_only_folder(name)
                    wanted = wanted or (
                        _reads_config_as_complete_model()
                        and os.path.isfile(os.path.join(name, "config.json"))
                    )
                config_file = find_adapter_config_file(name, **hub_kwargs) if adapter else None
                # Transformers injects an adapter with added tokens into the base's smaller table, which fails.
                if config_file and not (wanted or _adapter_rows(name)):
                    config_file = None
            base = _adapter_base(config_file) if config_file else None
            if not base:
                return original(name, *args, **kwargs)
            kwargs.pop("revision", None)
            model = original(base, *args, **kwargs)
            if _grow_vocab_for_adapter(model, name, **hub_kwargs):
                model._need_to_train_embeddings = True
            if trainable:
                left_out.append(name)
            else:
                # Injects in place; the encoder stays unwrapped, as AutoModel leaves it.
                PeftModel.from_pretrained(model, name, autocast_adapter_dtype = False, **hub_kwargs)
                model._hf_peft_config_loaded = True
            return model

        original_config = AutoConfig.from_pretrained

        def load_config(name, *args, **kwargs):
            try:
                return original_config(name, *args, **kwargs)
            except Exception:
                base = _adapter_repo_base(name, **hub_kwargs) if ours(name) else None
                if not base:
                    raise
                kwargs.pop("revision", None)
                return original_config(base, *args, **kwargs)

        AutoModel.from_pretrained, AutoConfig.from_pretrained = load, load_config
        try:
            yield left_out
        finally:
            AutoModel.from_pretrained, AutoConfig.from_pretrained = original, original_config


def _set_encoder(transformer_module, model):
    # sentence-transformers >= 5.4: auto_model is a read-only property over self.model.
    if isinstance(getattr(type(transformer_module), "auto_model", None), property):
        transformer_module.model = model
    else:
        transformer_module.auto_model = model


def _apply_lean_lora(peft_model):
    if os.environ.get("UNSLOTH_ST_LEAN_LORA", "1") != "0":
        from ._lean_lora import apply_lean_lora
        apply_lean_lora(peft_model)


def _prepare_encoder_lora(peft_model):
    from ._utils import _mark_unsloth_disable_data_parallel, _train_embedding_in_float32
    from .llama import ModulesToSaveWrapper, _keep_input_dtype, _unfreeze_modules_to_save

    _apply_lean_lora(peft_model)
    # float16 modules_to_save copies must train in float32 or GradScaler refuses to unscale them (#1200).
    _unfreeze_modules_to_save(peft_model)
    # encode() runs without autocast, and an encoder has float16 layers behind such a copy.
    for module in peft_model.modules():
        if isinstance(module, ModulesToSaveWrapper):
            for copy in module.modules_to_save.values():
                if not isinstance(copy, torch.nn.Embedding):
                    _keep_input_dtype(copy)
    _train_embedding_in_float32(peft_model)
    _mark_unsloth_disable_data_parallel(peft_model)


def _attach_adapter(st_model, model_name, **hub_kwargs):
    from peft import PeftModel, load_peft_weights, set_peft_model_state_dict
    from peft.utils.other import ModulesToSaveWrapper

    peft_model = PeftModel.from_pretrained(
        st_model[0].auto_model, model_name, is_trainable = True, **hub_kwargs
    )
    base = peft_model.get_base_model()
    wrappers = {n: m for n, m in base.named_modules() if isinstance(m, ModulesToSaveWrapper)}
    saved = None
    if any(
        p.dtype in (torch.float16, torch.bfloat16)
        for m in wrappers.values()
        for p in m.original_module.parameters()
    ):
        saved = load_peft_weights(model_name, device = "cpu", **hub_kwargs)
        table = base.get_input_embeddings()
        for name, module in wrappers.items():
            weight = saved.get(f"base_model.model.{name}.weight")
            if module is table and weight is not None and weight.dtype == torch.float32:
                base._need_to_train_embeddings = True
    _prepare_encoder_lora(peft_model)
    if saved:
        # PEFT rounded the trained float32 copies to the base's 16 bits.
        set_peft_model_state_dict(peft_model, saved)
    _set_encoder(st_model[0], peft_model)


def _bare_encoder(transformer_module):
    from peft import PeftModel
    from peft.utils.other import ModulesToSaveWrapper

    encoder = getattr(transformer_module.auto_model, "_orig_mod", transformer_module.auto_model)
    if isinstance(encoder, PeftModel):
        modules = encoder.get_base_model().named_modules()
        frozen = {n: m.original_module for n, m in modules if isinstance(m, ModulesToSaveWrapper)}
        encoder = encoder.unload()
        # PEFT < 0.22 leaves the trained float32 copies in the model, which 16-bit layers refuse.
        for name, module in frozen.items():
            encoder.set_submodule(name, module)
        encoder.__dict__.pop("peft_config", None)
        _set_encoder(transformer_module, encoder)
    return encoder


def _lora_scaling(peft_model, adapter_name):
    scaling = {n: getattr(m, "scaling", None) for n, m in peft_model.named_modules()}
    return {
        n: v[adapter_name] for n, v in scaling.items() if isinstance(v, dict) and adapter_name in v
    }


def _continue_from_adapter(get_peft_model):
    signature = inspect.signature(get_peft_model)

    @functools.wraps(get_peft_model)
    def wrapper(*args, **kwargs):
        from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
        from sentence_transformers import SentenceTransformer

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        wanted = bound.arguments
        model = wanted["model"]
        encoder = model[0].auto_model if isinstance(model, SentenceTransformer) else None
        encoder = getattr(encoder, "_orig_mod", encoder)
        if not isinstance(encoder, PeftModel):
            return get_peft_model(*args, **kwargs)

        name = encoder.active_adapter
        if len(encoder.peft_config) != 1:
            _refuse_other_lora(f"it holds several adapters, {list(encoder.peft_config)}")
        config = copy.deepcopy(encoder.peft_config[name])
        for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "use_dora"):
            if (getattr(config, key, None) or None) != (wanted[key] or None):
                _refuse_other_lora(f"{key} is {getattr(config, key, None)}, not {wanted[key]}")
        if wanted["modules_to_save"] is None:
            # Not named, so new tokens added it; a vocabulary with spare rows did not grow at load.
            table = getattr(encoder.get_input_embeddings(), "modules_to_save", ())
            if name in table:
                encoder.get_base_model()._need_to_train_embeddings = True
        state = get_peft_model_state_dict(encoder, adapter_name = name)
        state = {k: v.detach().clone() for k, v in state.items()}
        dtypes = {n: p.dtype for n, p in encoder.named_parameters()}
        scaling = _lora_scaling(encoder, name)
        if any(getattr(m, "merged", False) is True for m in encoder.modules()):
            encoder.unmerge_adapter()
        # The other initializers would rewrite the base again; saves still need the original one and its factors.
        initializer = config.init_lora_weights
        initial = {
            n: m._unsloth_initial_lora
            for n, m in encoder.named_modules()
            if hasattr(m, "_unsloth_initial_lora")
        }
        converts_on_save = getattr(encoder, "_unsloth_residual_save", False)

        def restore(peft_model):
            adapter_name = peft_model.active_adapter
            set_peft_model_state_dict(peft_model, state, adapter_name = adapter_name)
            peft_model.peft_config[adapter_name].init_lora_weights = initializer
            for n, factors in initial.items():
                peft_model.get_submodule(n)._unsloth_initial_lora = factors
            if converts_on_save and not getattr(peft_model, "_unsloth_residual_save", False):
                from ._utils import save_lora_relative_to_original_base
                save_lora_relative_to_original_base(peft_model)

        wanted["init_lora_weights"] = config.init_lora_weights = True
        _bare_encoder(model[0])
        try:
            result = get_peft_model(*bound.args, **bound.kwargs)
            fresh = get_peft_model_state_dict(model[0].auto_model)
            if {k: v.shape for k, v in fresh.items()} != {k: v.shape for k, v in state.items()}:
                _refuse_other_lora(
                    f"other modules are targeted, for example {sorted(set(fresh) ^ set(state))[:2]}"
                )
            if _lora_scaling(model[0].auto_model, model[0].auto_model.active_adapter) != scaling:
                _refuse_other_lora("alpha_pattern scales some modules differently")
            restore(model[0].auto_model)
        except BaseException:
            # Inject into the old wrapper: a new one lacks the save methods the loader put on it.
            encoder.peft_config[name] = config
            encoder.base_model.inject_adapter(_bare_encoder(model[0]), name)
            # Injected in the base's dtype: float16 LoRA weights turn NaN in training.
            for n, p in encoder.named_parameters():
                if p.dtype != dtypes.get(n, p.dtype):
                    p.data = p.data.to(dtypes[n])
            restore(encoder)
            if getattr(model, "_unsloth_fast_encoder", False):
                _prepare_encoder_lora(encoder)
            _set_encoder(model[0], encoder)
            raise
        print("Unsloth: Already have LoRA adapters! Training continues from them.")
        return result

    return wrapper


def _refuse_other_lora(reason):
    raise TypeError(
        f"Unsloth: Your model already has LoRA adapters. Your new parameters are different: {reason}. "
        "Load the base model for new adapters."
    )


def _folder_file_stamps(folder):
    stamps = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            rel = os.path.relpath(path, folder).replace(os.sep, "/")
            stamps[rel] = (st.st_mtime_ns, st.st_size)
    return stamps


def _files_written_since(folder, before):
    """Glob-escape paths: upload_folder allow_patterns are globs."""
    import glob

    after = _folder_file_stamps(folder)
    return sorted(glob.escape(rel) for rel, stamp in after.items() if before.get(rel) != stamp)


@_one_process_writes
def _save_pretrained_gguf(
    self,
    save_directory,
    tokenizer = None,
    quantization_method = "fast_quantized",
    first_conversion = None,
    push_to_hub = False,
    token = None,
    max_shard_size = "5GB",
    temporary_location = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage = 0.85,
    imatrix_file = None,
    **kwargs,
):
    # save_directory is also the repo id: snapshot so earlier exports stay out of the push.
    before_export = _folder_file_stamps(save_directory) if push_to_hub else None
    self.save_pretrained(save_directory)

    # PEFT merge is handled by the gguf saver.
    inner_model = self[0].auto_model
    if hasattr(inner_model, "_orig_mod"):
        inner_model = inner_model._orig_mod
    architectures = getattr(getattr(inner_model, "config", None), "architectures", None) or ()
    if (
        getattr(self, "_unsloth_fast_encoder", False)
        and hasattr(inner_model, "merge_and_unload")
        and any(name.endswith("ForMaskedLM") for name in architectures)
    ):
        # The saver's merge copies the base's config: llama.cpp converts RobertaModel, not RobertaForMaskedLM.
        dtype = self._dtype if isinstance(self._dtype, torch.dtype) else torch.float16
        inner_model = _copy_sentence_encoder_for_merge(inner_model, dtype)
    # The GGUF saver reads the load's remote-code consent off the model it converts.
    if getattr(self, "_unsloth_trust_remote_code", False) is True:
        try:
            inner_model._unsloth_trust_remote_code = True
        except Exception:
            pass

    transformer_path = "0_Transformer"
    modules_path = os.path.join(save_directory, "modules.json")
    if os.path.exists(modules_path):
        try:
            with open(modules_path, "r", encoding = "utf-8") as f:
                modules = json.load(f)
            for m in modules:
                if m.get("type", "").endswith("Transformer"):
                    transformer_path = m.get("path", "")
                    break
        except:
            pass

    # Absolute for the later commonpath comparison.
    transformer_dir = os.path.join(save_directory, transformer_path)
    transformer_dir = os.path.abspath(transformer_dir)

    if tokenizer is None:
        tokenizer = self.tokenizer

    # No rmtree guard: the merge cleanup that deletes save_directory is gated on push_to_hub, False below.
    result = unsloth_save_pretrained_gguf(
        inner_model,
        save_directory = transformer_dir,
        tokenizer = tokenizer,
        quantization_method = quantization_method,
        first_conversion = first_conversion,
        push_to_hub = False,
        token = token,
        max_shard_size = max_shard_size,
        temporary_location = temporary_location,
        maximum_memory_usage = maximum_memory_usage,
        # transformer_dir is the ST's own module: reclaiming it would leave a folder that no longer loads.
        merge_is_disposable = False,
        imatrix_file = imatrix_file,
    )

    gguf_files = result.get("gguf_files", [])

    new_gguf_locations = []

    for gguf_file in gguf_files:
        if os.path.exists(gguf_file):
            filename = os.path.basename(gguf_file)
            dest_path = os.path.join(save_directory, filename)

            abs_gguf_file = os.path.abspath(gguf_file)

            try:
                is_subpath = os.path.commonpath([abs_gguf_file, transformer_dir]) == transformer_dir
            except ValueError:
                # Windows different-drive commonpath raises.
                is_subpath = False

            if is_subpath:
                shutil.move(gguf_file, dest_path)
                new_gguf_locations.append(dest_path)
            else:
                if os.path.abspath(dest_path) != abs_gguf_file:
                    shutil.move(gguf_file, dest_path)
                new_gguf_locations.append(dest_path)

    result["gguf_files"] = new_gguf_locations

    try:
        FastSentenceTransformer._add_unsloth_branding(save_directory)

        readme_path = os.path.join(save_directory, "README.md")
        if os.path.exists(readme_path):
            with open(readme_path, "a", encoding = "utf-8") as f:
                f.write("\n## GGUF Quantization\n")
                f.write(
                    f"This model contains GGUF quantized versions in: {', '.join([os.path.basename(f) for f in new_gguf_locations])}\n"
                )
    except:
        pass

    if push_to_hub:
        if token is None:
            token = get_token()

        api = HfApi(token = token)
        repo_id = save_directory

        print(f"Unsloth: Uploading to {repo_id}...")
        try:
            api.create_repo(repo_id = repo_id, exist_ok = True, private = kwargs.get("private", False))
        except Exception as e:
            print(f"Unsloth: Upload failed: {e}")
            return result
        from ..save import _keep_hub_model_card, _refuse_private_push_to_public_repo

        # Outside the try below: a refusal must stop the upload, not print as a failed one.
        _refuse_private_push_to_public_repo(repo_id, kwargs.get("private", False), api = api)
        try:
            api.upload_folder(
                folder_path = save_directory,
                repo_id = repo_id,
                commit_message = "Upload GGUF and SentenceTransformer model",
                allow_patterns = _files_written_since(save_directory, before_export),
                ignore_patterns = ["README.md"] if _keep_hub_model_card(api, repo_id) else None,
            )
            print(f"Unsloth: Uploaded to https://huggingface.co/{repo_id}")
        except Exception as e:
            print(f"Unsloth: Upload failed: {e}")

    return result


def _push_to_hub_gguf(
    self,
    repo_id,
    tokenizer = None,
    quantization_method = "fast_quantized",
    first_conversion = None,
    token = None,
    private = None,
    commit_message = "Upload GGUF SentenceTransformer model trained with Unsloth",
    commit_description = "Upload GGUF model trained with Unsloth 2x faster",
    max_shard_size = "5GB",
    temporary_location = "_unsloth_temporary_saved_buffers",
    maximum_memory_usage = 0.85,
    create_pr = False,
    revision = None,
    tags = None,
    imatrix_file = None,
    **kwargs,
):
    """Converts to GGUF and pushes to the Hub; `quantization_method` may be a list. Returns the full repo ID."""
    if token is None:
        token = get_token()
    if token is None:
        raise ValueError(
            "No HF token provided. Please provide a token or login with `huggingface-cli login`"
        )

    api = HfApi(token = token)

    if "/" not in repo_id:
        username = api.whoami()["name"]
        full_repo_id = f"{username}/{repo_id}"
    else:
        full_repo_id = repo_id

    model_name = full_repo_id.split("/")[-1]

    _create_repo_before_export(api, full_repo_id, private)
    from ..save import (
        _hub_model_card_with,
        _keep_hub_model_card,
        _refuse_private_push_to_public_repo,
        _temporary_merge_parent,
    )

    from ..disk_utils import gguf_folder_name

    _refuse_private_push_to_public_repo(full_repo_id, private, api = api)

    with tempfile.TemporaryDirectory(
        prefix = "unsloth_st_gguf_", dir = _temporary_merge_parent()
    ) as temp_root:
        temp_dir = os.path.join(temp_root, gguf_folder_name(full_repo_id))
        os.mkdir(temp_dir)
        print(f"Unsloth: Converting SentenceTransformer to GGUF format...")

        result = _save_pretrained_gguf(
            self,
            save_directory = temp_dir,
            tokenizer = tokenizer,
            quantization_method = quantization_method,
            first_conversion = first_conversion,
            push_to_hub = False,
            token = token,
            max_shard_size = max_shard_size,
            temporary_location = temporary_location,
            maximum_memory_usage = maximum_memory_usage,
            imatrix_file = imatrix_file,
        )

        gguf_files = result.get("gguf_files", [])
        modelfile_location = result.get("modelfile_location", None)
        is_vlm = result.get("is_vlm", False)
        fix_bos_token = result.get("fix_bos_token", False)

        print(f"Unsloth: Uploading GGUF to https://huggingface.co/{full_repo_id}...")

        for file_location in gguf_files:
            if os.path.exists(file_location):
                filename = os.path.basename(file_location)
                print(f"  Uploading {filename}...")
                api.upload_file(
                    path_or_fileobj = file_location,
                    path_in_repo = filename,
                    repo_id = full_repo_id,
                    repo_type = "model",
                    commit_message = commit_message,
                    commit_description = commit_description,
                    create_pr = create_pr,
                    revision = revision,
                )

        if modelfile_location and os.path.exists(modelfile_location):
            print("  Uploading Ollama Modelfile...")
            api.upload_file(
                path_or_fileobj = modelfile_location,
                path_in_repo = "Modelfile",
                repo_id = full_repo_id,
                repo_type = "model",
                commit_message = f"{commit_message} - Ollama Modelfile",
                create_pr = create_pr,
                revision = revision,
            )

        config_path = os.path.join(temp_dir, "config.json")
        if os.path.exists(config_path):
            print("  Uploading config.json...")
            api.upload_file(
                path_or_fileobj = config_path,
                path_in_repo = "config.json",
                repo_id = full_repo_id,
                repo_type = "model",
                commit_message = f"{commit_message} - config",
                create_pr = create_pr,
                revision = revision,
            )

        gguf_basenames = [os.path.basename(f) for f in gguf_files if os.path.exists(f)]
        if isinstance(tags, str):
            tags = [tags]
        card_tags = ["gguf", "llama.cpp", "llama-cpp", "unsloth", "sentence-transformers"]
        if is_vlm:
            card_tags.append("vision-language-model")
        tags_yaml = "".join(
            f"- {json.dumps(t)}\n" for t in dict.fromkeys(card_tags + list(tags or []))
        )
        readme_content = f"""---
tags:
{tags_yaml}---

# {model_name} - GGUF

This sentence-transformers model was finetuned and converted to GGUF format using [Unsloth](https://github.com/unslothai/unsloth).

## Available Model files:
"""
        for fname in gguf_basenames:
            readme_content += f"- `{fname}`\n"

        if modelfile_location and os.path.exists(modelfile_location):
            readme_content += "\n## Ollama\n"
            readme_content += "An Ollama Modelfile is included for easy deployment.\n"

        if fix_bos_token:
            readme_content += "\n## Note\n"
            readme_content += (
                "The model's BOS token behavior was adjusted for GGUF compatibility.\n"
            )

        readme_content += (
            "\nThis was trained 2x faster with [Unsloth](https://github.com/unslothai/unsloth)\n"
            '[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)\n'
        )

        if _keep_hub_model_card(api, full_repo_id, revision):
            readme_content = _hub_model_card_with(api, full_repo_id, revision, tags, None)
        if readme_content is not None:
            api.upload_file(
                path_or_fileobj = readme_content.encode("utf-8"),
                path_in_repo = "README.md",
                repo_id = full_repo_id,
                repo_type = "model",
                commit_message = "Add README",
                create_pr = create_pr,
                revision = revision,
            )

    print(f"Unsloth: Successfully uploaded GGUF to https://huggingface.co/{full_repo_id}")
    return full_repo_id


class FastSentenceTransformer(FastModel):
    @staticmethod
    def _save_base_config_for_processor_resume(config, output_path):
        """Pre-5.4 Transformers needs base config.json beside adapter_config.json for AutoProcessor."""
        if config is None or not getattr(config, "model_type", None):
            return
        if _reads_config_as_complete_model() and _is_adapter_only_folder(output_path):
            return
        if hasattr(config, "save_pretrained"):
            config.save_pretrained(output_path)
        elif hasattr(config, "to_json_file"):
            config_path = os.path.join(output_path, "config.json")
            config.to_json_file(config_path)

    @staticmethod
    def _patch_transformer_module_save_config(transformer_module, base_config = None):
        transformer_module._unsloth_st_managed = True
        if base_config is not None and getattr(base_config, "model_type", None):
            transformer_module._unsloth_base_config = base_config

        if getattr(transformer_module, "_unsloth_save_config_patched", False):
            return transformer_module

        original_save = transformer_module.save

        def _save_with_base_config(self, output_path, *args, **kwargs):
            original_save(output_path, *args, **kwargs)
            FastSentenceTransformer._save_base_config_for_processor_resume(
                getattr(self, "_unsloth_base_config", None), output_path
            )

        transformer_module.save = types.MethodType(_save_with_base_config, transformer_module)
        transformer_module._unsloth_save_config_patched = True
        return transformer_module

    @staticmethod
    def _read_pooling_mode(
        model_name,
        token,
        cache_dir = None,
        revision = None,
    ):
        try:
            if os.path.exists(model_name) and os.path.exists(
                os.path.join(model_name, "modules.json")
            ):
                modules_json_path = os.path.join(model_name, "modules.json")
            else:
                modules_json_path = hf_hub_download(
                    model_name,
                    "modules.json",
                    token = token,
                    cache_dir = cache_dir,
                    revision = revision,
                )

            with open(modules_json_path, "r", encoding = "utf-8") as f:
                modules_config = json.load(f)

            pooling_config_path = None
            for module in modules_config:
                if module.get("type", "") == "sentence_transformers.models.Pooling":
                    pooling_path = module.get("path", "")
                    if pooling_path:
                        if os.path.exists(model_name) and os.path.exists(
                            os.path.join(model_name, pooling_path, "config.json")
                        ):
                            pooling_config_path = os.path.join(
                                model_name, pooling_path, "config.json"
                            )
                        else:
                            pooling_config_path = hf_hub_download(
                                model_name,
                                os.path.join(pooling_path, "config.json"),
                                token = token,
                                cache_dir = cache_dir,
                                revision = revision,
                            )
                        break

            if pooling_config_path:
                with open(pooling_config_path, "r", encoding = "utf-8") as f:
                    pooling_config = json.load(f)
                    # From sentence-transformers models/Pooling.py#L43
                    pooling_map = {
                        "pooling_mode_cls_token": "cls",
                        "pooling_mode_mean_tokens": "mean",
                        "pooling_mode_max_tokens": "max",
                        "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len",
                        "pooling_mode_weightedmean_tokens": "weightedmean",
                        "pooling_mode_lasttoken": "lasttoken",
                    }
                    for config_key, mode in pooling_map.items():
                        if pooling_config.get(config_key):
                            if mode != "mean":
                                print(f"Pooling mode detected as {mode}, updating...")
                            return mode

        except Exception as e:
            print(
                f"Failed to detect pooling mode, not a sentence-transformers model. Using default pooling mode 'mean', this may or may not work."
            )
            return "mean"

    @staticmethod
    def _patch_mpnet_v4():
        from transformers.models.mpnet import modeling_mpnet

        modeling_mpnet.MPNetModel.supports_gradient_checkpointing = True
        use_reentrant = _encoder_gc_use_reentrant()

        def _set_gradient_checkpointing(
            self,
            module = None,
            value = True,
        ):
            if module is None:
                module = self.encoder
            if isinstance(module, modeling_mpnet.MPNetEncoder):
                module.gradient_checkpointing = value

        modeling_mpnet.MPNetModel._set_gradient_checkpointing = _set_gradient_checkpointing

        # Based on transformers v4.57.3 modeling_mpnet.py#L321 and modeling_distilbert.py#L666.
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            output_hidden_states: bool = False,
            return_dict: bool = False,
            **kwargs,
        ):
            position_bias = self.compute_position_bias(hidden_states)
            all_hidden_states = () if output_hidden_states else None
            all_attentions = () if output_attentions else None

            for i, layer_module in enumerate(self.layer):
                if output_hidden_states:
                    all_hidden_states = all_hidden_states + (hidden_states,)

                if getattr(self, "gradient_checkpointing", False) and self.training:

                    def create_custom_forward(module):
                        def custom_forward(*inputs):
                            return module(*inputs, output_attentions = output_attentions)

                        return custom_forward

                    layer_outputs = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(layer_module),
                        hidden_states,
                        attention_mask,
                        head_mask[i] if head_mask is not None else None,
                        position_bias,
                        use_reentrant = use_reentrant,
                    )
                else:
                    layer_outputs = layer_module(
                        hidden_states,
                        attention_mask,
                        head_mask[i] if head_mask is not None else None,
                        position_bias,
                        output_attentions = output_attentions,
                        **kwargs,
                    )

                hidden_states = layer_outputs[0]

                if output_attentions:
                    all_attentions = all_attentions + (layer_outputs[1],)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            if not return_dict:
                return tuple(
                    v for v in [hidden_states, all_hidden_states, all_attentions] if v is not None
                )
            return BaseModelOutput(
                last_hidden_state = hidden_states,
                hidden_states = all_hidden_states,
                attentions = all_attentions,
            )

        modeling_mpnet.MPNetEncoder.forward = forward

    @staticmethod
    def _patch_mpnet_v5():
        from transformers.models.mpnet import modeling_mpnet

        modeling_mpnet.MPNetModel.supports_gradient_checkpointing = True
        use_reentrant = _encoder_gc_use_reentrant()

        def _set_gradient_checkpointing(
            self,
            module = None,
            value = True,
        ):
            if module is None:
                module = self.encoder
            if isinstance(module, modeling_mpnet.MPNetEncoder):
                module.gradient_checkpointing = value

        modeling_mpnet.MPNetModel._set_gradient_checkpointing = _set_gradient_checkpointing

        # Based on transformers v5.0.0rc1 models/mpnet/modeling_mpnet.py#L284.
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            output_hidden_states: bool = False,
            return_dict: bool = False,
            **kwargs,
        ):
            position_bias = self.compute_position_bias(hidden_states)
            all_hidden_states = () if output_hidden_states else None
            all_attentions = () if output_attentions else None

            for i, layer_module in enumerate(self.layer):
                if output_hidden_states:
                    all_hidden_states = all_hidden_states + (hidden_states,)

                if getattr(self, "gradient_checkpointing", False) and self.training:

                    def create_custom_forward(module):
                        def custom_forward(*inputs):
                            return module(*inputs, output_attentions = output_attentions)

                        return custom_forward

                    layer_outputs = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(layer_module),
                        hidden_states,
                        attention_mask,
                        position_bias,
                        use_reentrant = use_reentrant,  # explicit: required for torch >= 2.9
                    )
                else:
                    layer_outputs = layer_module(
                        hidden_states,
                        attention_mask,
                        position_bias,
                        output_attentions,
                        **kwargs,
                    )

                hidden_states = layer_outputs[0]

                if output_attentions:
                    all_attentions = all_attentions + (layer_outputs[1],)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            if not return_dict:
                return tuple(
                    v for v in [hidden_states, all_hidden_states, all_attentions] if v is not None
                )
            return BaseModelOutput(
                last_hidden_state = hidden_states,
                hidden_states = all_hidden_states,
                attentions = all_attentions,
            )

        modeling_mpnet.MPNetEncoder.forward = forward

    @staticmethod
    def _patch_distilbert_v4():
        # Positional args for peft_utils; based on transformers v4.57.3 modeling_distilbert.py#L666.

        def forward(
            self,
            input_ids: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
        ):
            output_attentions = (
                output_attentions
                if output_attentions is not None
                else self.config.output_attentions
            )
            output_hidden_states = (
                output_hidden_states
                if output_hidden_states is not None
                else self.config.output_hidden_states
            )
            return_dict = (
                return_dict if return_dict is not None else config_return_dict(self.config)
            )

            if input_ids is not None and inputs_embeds is not None:
                raise ValueError(
                    "You cannot specify both input_ids and inputs_embeds at the same time"
                )
            elif input_ids is not None:
                self.warn_if_padding_and_no_attention_mask(input_ids, attention_mask)
                input_shape = input_ids.size()
            elif inputs_embeds is not None:
                input_shape = inputs_embeds.size()[:-1]
            else:
                raise ValueError("You have to specify either input_ids or inputs_embeds")

            device = input_ids.device if input_ids is not None else inputs_embeds.device

            head_mask_is_none = head_mask is None
            head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

            embeddings = self.embeddings(input_ids, inputs_embeds)  # (bs, seq_length, dim)

            if self.config._attn_implementation == "flash_attention_2":
                attention_mask = (
                    attention_mask if (attention_mask is not None and 0 in attention_mask) else None
                )
            else:
                if attention_mask is None:
                    attention_mask = torch.ones(input_shape, device = device)  # (bs, seq_length)

                if (
                    self.config._attn_implementation == "sdpa"
                    and head_mask_is_none
                    and not output_attentions
                ):
                    attention_mask = _prepare_4d_attention_mask_for_sdpa(
                        attention_mask, embeddings.dtype, tgt_len = input_shape[1]
                    )
            # Unsloth's gradient checkpointing hook needs positional arguments.
            return self.transformer(
                embeddings,
                attention_mask,
                head_mask,
                output_attentions,
                output_hidden_states,
                return_dict,
            )

        modeling_distilbert.DistilBertModel.forward = forward

    @staticmethod
    def _has_add_pooling_layer(
        config,
        auto_model_class = None,
        **hub_kwargs,
    ):
        try:
            if auto_model_class is None:
                auto_model_class = AutoModel
            model_class = resolve_model_class(auto_model_class, config, **hub_kwargs)

            if model_class:
                sig = inspect.signature(model_class.__init__)
                return "add_pooling_layer" in sig.parameters
        except:
            pass

        return False

    @staticmethod
    def _patch_distilbert_v5():
        # Based on transformers v5.0.0rc1 models/distilbert/modeling_distilbert.py#L386
        from transformers.masking_utils import create_bidirectional_mask
        def forward(
            self,
            input_ids: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            embeddings = self.embeddings(input_ids, inputs_embeds, position_ids)

            attention_mask = create_bidirectional_mask(
                config = self.config,
                input_embeds = embeddings,
                attention_mask = attention_mask,
            )

            # Unsloth's gradient checkpointing hook needs positional arguments.
            return self.transformer(
                embeddings,
                attention_mask,
                **kwargs,
            )

        modeling_distilbert.DistilBertModel.forward = forward

    @staticmethod
    def _add_unsloth_branding(save_directory):
        readme_path = os.path.join(save_directory, "README.md")
        if not os.path.exists(readme_path):
            return

        with open(readme_path, "r", encoding = "utf-8") as f:
            content = f.read()

        if "---\ntags:\n" in content:
            content = content.replace("---\ntags:\n", "---\ntags:\n- unsloth\n")
        else:
            pattern = r"(^tags:\s*\n)"
            if re.search(pattern, content, re.MULTILINE):
                content = re.sub(pattern, r"\1- unsloth\n", content, count = 1, flags = re.MULTILINE)

        branding = (
            "\n\nThis model was finetuned with [Unsloth](https://github.com/unslothai/unsloth).\n\n"
            '[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)\n'
        )

        if "# SentenceTransformer" in content:
            parts = content.split("# SentenceTransformer", 1)
            content = parts[0] + "# SentenceTransformer" + branding + parts[1]
        else:
            content += branding

        with open(readme_path, "w", encoding = "utf-8") as f:
            f.write(content)

    @staticmethod
    def _module_path(
        model_name,
        token = None,
        cache_dir = None,
        revision = None,
    ):
        try:
            if os.path.exists(model_name) and os.path.isdir(model_name):
                path = os.path.join(model_name, "modules.json")
                return path if os.path.exists(path) else None
            else:
                try:
                    return hf_hub_download(
                        model_name,
                        "modules.json",
                        token = token,
                        cache_dir = cache_dir,
                        revision = revision,
                    )
                except:
                    return None
        except:
            return None

    @staticmethod
    def _apply_pooling_mode(st_model, pooling_mode, model_name, **hub_kwargs):
        """SentenceTransformer pools a model without modules.json by mean, whatever was asked."""
        if pooling_mode == "mean":
            return
        from sentence_transformers.models import Pooling

        own = FastSentenceTransformer._module_path(model_name, **hub_kwargs)
        for i, module in enumerate(st_model):
            if not isinstance(module, Pooling):
                continue
            # sentence-transformers 6 renamed word_embedding_dimension and get_pooling_mode_str.
            if not own:
                st_model[i] = Pooling(module.pooling_output_dimension, pooling_mode = pooling_mode)
            elif pooling_mode != (
                getattr(module, "pooling_mode", None) or module.get_pooling_mode_str()
            ):
                print(
                    f"Unsloth: pooling_mode = {pooling_mode!r} is ignored, {model_name} sets its own "
                    "pooling in modules.json."
                )

    @staticmethod
    def _create_transformer_module(
        model_name,
        model,
        tokenizer,
        max_seq_length,
        trust_remote_code,
        token = None,
        cache_dir = None,
        revision = None,
        module_subfolder = "",
        transformer_class = None,
        local_files_only = False,
    ):
        from sentence_transformers.models import Transformer

        if transformer_class is not None:
            Transformer = transformer_class

        # Avoid loading the model twice, and make Transformer.__init__ pick up our pre-fixed tokenizer.
        from transformers import AutoProcessor, AutoTokenizer

        def is_requested_model_name(args, kwargs):
            requested = None
            if args:
                requested = args[0]
            else:
                requested = kwargs.get("pretrained_model_name_or_path")
                if requested is None:
                    requested = kwargs.get("model_name_or_path")
            if requested is None:
                return False

            try:
                requested = os.fspath(requested)
                expected = os.fspath(model_name)
            except (TypeError, ValueError) as exception:
                logging.debug(
                    "Unsloth: Could not normalize SentenceTransformer model path: %s",
                    exception,
                )
                return False
            if requested == expected:
                return True

            try:
                if os.path.exists(requested) or os.path.exists(expected):
                    return os.path.abspath(requested) == os.path.abspath(expected)
            except (OSError, TypeError, ValueError) as exception:
                logging.debug(
                    "Unsloth: Could not compare SentenceTransformer model paths: %s",
                    exception,
                )
            return False

        with _CREATE_TRANSFORMER_MODULE_LOCK:
            original_model_from_pretrained = AutoModel.from_pretrained
            original_processor_from_pretrained = AutoProcessor.from_pretrained
            original_tokenizer_from_pretrained = AutoTokenizer.from_pretrained

            def return_existing_model(*args, **kwargs):
                if is_requested_model_name(args, kwargs):
                    return model
                return original_model_from_pretrained(*args, **kwargs)

            def return_existing_tokenizer(*args, **kwargs):
                if is_requested_model_name(args, kwargs):
                    return tokenizer
                return original_tokenizer_from_pretrained(*args, **kwargs)

            trained_length = None

            def return_existing_processor(*args, **kwargs):
                nonlocal trained_length
                if is_requested_model_name(args, kwargs):
                    # Sentence Transformers 6 hands the saved length to the tokenizer instead of keeping it.
                    trained_length = kwargs.get("model_max_length")
                    return tokenizer
                return original_processor_from_pretrained(*args, **kwargs)

            try:
                AutoModel.from_pretrained = return_existing_model
                AutoProcessor.from_pretrained = return_existing_processor
                AutoTokenizer.from_pretrained = return_existing_tokenizer

                transformer_init_params = inspect.signature(Transformer.__init__).parameters
                trust_remote_code_kwargs = {"trust_remote_code": trust_remote_code}
                do_lower_case = getattr(tokenizer, "do_lower_case", False)
                transformer_kwargs = {"max_seq_length": max_seq_length}
                if "do_lower_case" in transformer_init_params:
                    transformer_kwargs["do_lower_case"] = do_lower_case
                if "model_kwargs" in transformer_init_params:
                    transformer_kwargs["model_kwargs"] = trust_remote_code_kwargs.copy()
                    transformer_kwargs["config_kwargs"] = trust_remote_code_kwargs.copy()
                else:
                    transformer_kwargs["model_args"] = trust_remote_code_kwargs.copy()
                    transformer_kwargs["config_args"] = trust_remote_code_kwargs.copy()
                if "processor_kwargs" in transformer_init_params:
                    transformer_kwargs["processor_kwargs"] = trust_remote_code_kwargs.copy()
                elif "tokenizer_args" in transformer_init_params:
                    transformer_kwargs["tokenizer_args"] = trust_remote_code_kwargs.copy()

                # ST 5.x: plain Transformer(...) ignores modality_config, degrading chat-template models' embeddings (#6881).
                transformer_module = None
                transformer_load = getattr(Transformer, "load", None)
                has_modules_json = (
                    FastSentenceTransformer._module_path(
                        model_name, token, cache_dir = cache_dir, revision = revision
                    )
                    is not None
                )
                if callable(transformer_load) and has_modules_json:
                    load_params = inspect.signature(transformer_load).parameters
                    accepts_var_kw = any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in load_params.values()
                    )
                    hub_capable = accepts_var_kw or any(
                        key in load_params for key in ("token", "cache_folder", "revision")
                    )
                    if hub_capable:
                        load_kwargs = {
                            "token": token,
                            "cache_folder": cache_dir,
                            "revision": revision,
                            "trust_remote_code": trust_remote_code,
                            **transformer_kwargs,
                        }
                        # Like stock ST, resolve config/tokenizer from the module's saved subfolder.
                        if module_subfolder:
                            load_kwargs["subfolder"] = module_subfolder
                        if not accepts_var_kw:
                            load_kwargs = {k: v for k, v in load_kwargs.items() if k in load_params}
                        transformer_module = Transformer.load(model_name, **load_kwargs)
                if transformer_module is None:
                    lookups = (
                        transformer_kwargs.get("config_kwargs") or transformer_kwargs["config_args"]
                    )
                    if local_files_only:
                        lookups["local_files_only"] = True
                    if cache_dir is not None:
                        # sentence-transformers >= 5.4 has no cache_dir of its own and looks up the config only.
                        own = "cache_dir" in transformer_init_params
                        (transformer_kwargs if own else lookups)["cache_dir"] = cache_dir
                    transformer_module = Transformer(model_name, **transformer_kwargs)
            finally:
                AutoModel.from_pretrained = original_model_from_pretrained
                AutoProcessor.from_pretrained = original_processor_from_pretrained
                AutoTokenizer.from_pretrained = original_tokenizer_from_pretrained

        # On sentence-transformers >= 5.4 tokenizer is a read-only property backed by self.processor.
        if not isinstance(getattr(type(transformer_module), "tokenizer", None), property):
            transformer_module.tokenizer = tokenizer
        transformer_module.do_lower_case = getattr(tokenizer, "do_lower_case", False)

        # FastModel left-pads for generation; CLS pooling and absolute positions need the checkpoint's side.
        text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        padding_side = _checkpoint_padding_side(
            text_tokenizer,
            model_name,
            module_subfolder,
            cache_dir = cache_dir,
            token = token,
            revision = revision,
        )
        if padding_side in ("left", "right"):
            text_tokenizer.padding_side = padding_side
            text_tokenizer._unsloth_keep_padding_side = True

        # sentence-transformers only passes along known keys to model.forward.
        preinit_model_forward_params = getattr(transformer_module, "model_forward_params", set())
        model_forward_params = list(inspect.signature(model.forward).parameters)
        transformer_module.model_forward_params = set(model_forward_params) | {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "inputs_embeds",
            "return_dict",
        }
        if preinit_model_forward_params is None:
            # ST 6 uses None to allow arbitrary **kwargs.
            transformer_module.model_forward_params = None
        else:
            transformer_module.model_forward_params |= preinit_model_forward_params

        if max_seq_length is None:
            if hasattr(model, "config") and hasattr(model.config, "max_position_embeddings"):
                max_seq_length = model.config.max_position_embeddings
            elif hasattr(tokenizer, "model_max_length"):
                max_seq_length = tokenizer.model_max_length
            else:
                max_seq_length = 512

            # Cap the default at the trained length: the decoder's context may far exceed it.
            if has_modules_json:
                length = trained_length or getattr(transformer_module, "max_seq_length", None)
                if type(length) is int and length > 0:
                    max_seq_length = min(length, max_seq_length or length)

        transformer_module.max_seq_length = max_seq_length
        config_keys = list(getattr(transformer_module, "config_keys", []) or [])
        for config_key in ("max_seq_length", "do_lower_case"):
            if config_key not in config_keys:
                config_keys.append(config_key)
        transformer_module.config_keys = config_keys
        transformer_module.save_in_root = True
        FastSentenceTransformer._patch_transformer_module_save_config(
            transformer_module, getattr(model, "config", None)
        )

        if hasattr(model, "config"):
            model.config.tokenizer_class = tokenizer.__class__.__name__

        return transformer_module

    @staticmethod
    def _resolve_module_class(
        class_ref,
        model_name,
        trust_remote_code,
        token = None,
        cache_dir = None,
        revision = None,
    ):
        """modules.json is untrusted and resolving a type runs its code: mirrors the ST 6.0 gate (its #3801)."""
        from sentence_transformers.util import import_from_string

        if not isinstance(class_ref, str):
            raise ValueError(
                f"Unsloth: modules.json of {model_name} declares a module type that is not a string "
                f"({class_ref!r}). Refusing to resolve it."
            )

        if class_ref.startswith("sentence_transformers."):
            resolved = FastSentenceTransformer._import_sentence_transformers_class(
                class_ref, model_name
            )
            if not trust_remote_code:
                FastSentenceTransformer._refuse_whole_model_class(resolved, class_ref, model_name)
            return resolved

        if not trust_remote_code:
            # Not transformers' resolve_trust_remote_code: it appends a hf.co URL that is bogus for local dirs.
            is_local_dir = isinstance(model_name, (str, os.PathLike)) and os.path.isdir(model_name)
            location = (
                os.path.abspath(model_name) if is_local_dir else f"https://hf.co/{model_name}"
            )
            raise ValueError(
                f"Unsloth: The model {model_name} references the module class {class_ref!r}, which is not "
                f"part of Sentence Transformers. Importing it executes third-party code. You can inspect the "
                f"repository content at {location}.\n"
                f"Please pass the argument `trust_remote_code=True` to allow custom code to be run."
            )

        # Consented: prefer the repo's own modeling file over a same-named installed package, like stock ST >= 6.
        try:
            from sentence_transformers.util import import_module_class
        except ImportError:
            # sentence-transformers < 6 has no dynamic-module resolver; the gate above still applies.
            return import_from_string(class_ref)

        return import_module_class(
            class_ref,
            model_name_or_path = model_name,
            trust_remote_code = True,
            revision = revision,
            token = token,
            cache_folder = cache_dir,
        )

    @staticmethod
    def _import_sentence_transformers_class(class_ref, model_name):
        """Prefix pins the package, not the class: any attribute gets .load() called on it."""
        from sentence_transformers.util import import_from_string

        if not class_ref.split(".")[-1] or not all(
            part.isidentifier() for part in class_ref.split(".")
        ):
            raise ValueError(
                f"Unsloth: The model {model_name} declares the module type {class_ref!r}, which is "
                f"not a dotted class path. Refusing to resolve it."
            )

        resolved = import_from_string(class_ref)
        module_name = getattr(resolved, "__module__", "") or ""
        if not (
            isinstance(resolved, type)
            and issubclass(resolved, torch.nn.Module)
            and module_name.split(".")[0] == "sentence_transformers"
            and hasattr(resolved, "load")
        ):
            raise ValueError(
                f"Unsloth: The model {model_name} declares the module type {class_ref!r}, which "
                f"resolves to {resolved!r} rather than a sentence-transformers module class. "
                f"Refusing to load it."
            )
        return resolved

    # Whole models: their modules.json is unread here; below 6.0 load() imports what it names.
    _WHOLE_MODEL_CLASS_NAMES = frozenset(
        {"SentenceTransformer", "CrossEncoder", "SparseEncoder", "BaseModel"}
    )

    @staticmethod
    def _refuse_whole_model_class(resolved, class_ref, model_name):
        for ancestor in getattr(resolved, "__mro__", ()):
            module_name = getattr(ancestor, "__module__", "") or ""
            if (
                module_name.split(".")[0] == "sentence_transformers"
                and getattr(ancestor, "__name__", "")
                in FastSentenceTransformer._WHOLE_MODEL_CLASS_NAMES
            ):
                raise ValueError(
                    f"Unsloth: The model {model_name} declares a whole model ({class_ref!r}) "
                    f"as one of its modules. Its loader reads a second, unchecked set of "
                    f"modules. Please pass the argument `trust_remote_code=True` to allow "
                    f"custom code to be run."
                )

    # Router routes can hold further Routers; a "" route is the same folder again.
    _MAX_SUB_MODULE_DEPTH = 8

    @staticmethod
    def _folder_escapes_model(folder):
        """Rooted, drive, UNC, or above-model folders escape the model once normalized."""
        if not isinstance(folder, str):
            return False
        normalized = posixpath.normpath(folder.replace("\\", "/"))
        return (
            os.path.isabs(folder)
            or folder.startswith(("/", "\\"))
            or folder[1:2] == ":"
            or normalized == ".."
            or normalized.startswith("../")
        )

    @staticmethod
    def _is_transformer_module_ref(class_ref):
        """Matches by name: importing would run refused code; issubclass checks the rest."""
        if not isinstance(class_ref, str):
            return False

        return class_ref in {
            "sentence_transformers.models.Transformer",
            "sentence_transformers.models.transformer.Transformer",
            "sentence_transformers.base.modules.transformer.Transformer",
        }

    # Match dotted-path keys per loader class, not key name (SpladePooling is literal); keep Asym pre-5.0
    _MODULE_CONFIG_CLASS_REFS = {
        "Dense": (("activation_function", "torch."),),
        "WordEmbeddings": (("tokenizer_class", "sentence_transformers."),),
        "Router": (("types", "sentence_transformers."),),
        "Asym": (("types", "sentence_transformers."),),
    }

    @staticmethod
    def _class_ref_rules(module_class):
        rules = []
        for ancestor in getattr(module_class, "__mro__", (module_class,)):
            for rule in FastSentenceTransformer._MODULE_CONFIG_CLASS_REFS.get(
                getattr(ancestor, "__name__", ""), ()
            ):
                if rule not in rules:
                    rules.append(rule)
        return tuple(rules)

    # config_file_name only exists from 5: on 3.x/4.x these classes open their file by name.
    _LEGACY_MODULE_CONFIG_FILES = {
        "WordEmbeddings": "wordembedding_config.json",
        "Router": "router_config.json",
        "Asym": "router_config.json",
        "CNN": "cnn_config.json",
        "LSTM": "lstm_config.json",
    }

    @staticmethod
    def _check_module_config_class_refs(
        load_path,
        class_ref,
        model_name,
        trust_remote_code,
        module_class,
        descend = None,
        depth = 0,
    ):
        if trust_remote_code:
            return

        # Only classes that resolve dotted paths from their own config need this; others would be wrongly refused.
        rules = FastSentenceTransformer._class_ref_rules(module_class)
        if not rules:
            return

        # Read the file the loader will read; hard-coding config.json would skip Router and WordEmbeddings.
        config_names = []
        config_file_name = getattr(module_class, "config_file_name", None)
        if isinstance(config_file_name, str):
            config_names.append(config_file_name)
        legacy = FastSentenceTransformer._LEGACY_MODULE_CONFIG_FILES.get(
            getattr(module_class, "__name__", "")
        )
        if legacy is not None:
            config_names.append(legacy)
        config_names.append("config.json")

        refs = []
        routes = []
        for config_name in dict.fromkeys(config_names):
            config_path = os.path.join(load_path, config_name)
            if not os.path.isfile(config_path):
                continue
            try:
                with open(config_path, encoding = "utf8") as f:
                    config = json.load(f)
            except (OSError, ValueError) as exception:
                # Present but unreadable is not absent: the loader may read it next, so refuse.
                import sentence_transformers

                if Version(sentence_transformers.__version__).major < 6:
                    raise ValueError(
                        f"Unsloth: Could not read {config_path} to check the class the "
                        f"module {class_ref} of {model_name} names "
                        f"({type(exception).__name__}: {exception}). The installed "
                        f"sentence-transformers "
                        f"({getattr(sentence_transformers, '__version__', 'unknown')}) "
                        f"resolves that name without checking it, so this refuses rather "
                        f"than loading unchecked. Retry, or pass the argument "
                        f"`trust_remote_code=True` to allow custom code to be run."
                    ) from exception
                logging.debug(
                    "Unsloth: Could not read module config %s: %s", config_path, exception
                )
                continue
            if not isinstance(config, dict):
                continue

            for key, prefix in rules:
                if key == "types":
                    types = config.get("types")
                    if isinstance(types, dict):
                        refs += [
                            ("types", value, prefix)
                            for value in types.values()
                            if isinstance(value, str)
                        ]
                        routes += [
                            (route, value)
                            for route, value in types.items()
                            if isinstance(route, str) and isinstance(value, str)
                        ]
                elif isinstance(config.get(key), str):
                    refs.append((key, config[key], prefix))

            # Upstream falls back only when its own file parses falsey, so never union both files.
            if config:
                break

        for key, value, prefix in refs:
            if not value.startswith(prefix):
                raise ValueError(
                    f"Unsloth: The model {model_name} declares the module {class_ref} whose config "
                    f"{key} is {value!r}, a class outside {prefix}*. Importing it executes third-party "
                    f"code. Please pass the argument `trust_remote_code=True` to allow custom code to "
                    f"be run."
                )
            if key == "tokenizer_class":
                # WordEmbeddings.load calls tokenizer_class.load(folder), so only a word tokenizer is allowed.
                FastSentenceTransformer._require_word_tokenizer(value, class_ref, model_name)

        # Router.load runs unchecked loaders per route; each route is checked where it is read.
        try:
            is_local = os.path.isdir(model_name)
        except (OSError, TypeError, ValueError):
            is_local = False
        for route, value in routes:
            # A Hub repo's UNC / rooted route would reach a host the repo chose (SMB, NTLM on Windows).
            if not is_local and FastSentenceTransformer._folder_escapes_model(route):
                raise ValueError(
                    f"Unsloth: {model_name} names the {class_ref} route folder {route!r}, which is "
                    f"outside the model. Module folders must stay inside the model folder."
                )
            if depth >= FastSentenceTransformer._MAX_SUB_MODULE_DEPTH:
                raise ValueError(
                    f"Unsloth: The model {model_name} nests its {class_ref} modules more than "
                    f"{FastSentenceTransformer._MAX_SUB_MODULE_DEPTH} levels deep. Please pass "
                    f"the argument `trust_remote_code=True` to allow custom code to be run."
                )
            sub_class = FastSentenceTransformer._import_sentence_transformers_class(
                value, model_name
            )
            FastSentenceTransformer._refuse_whole_model_class(sub_class, value, model_name)
            if descend is not None:
                descend(route, value, sub_class, depth + 1)
            else:
                FastSentenceTransformer._check_module_config_class_refs(
                    os.path.join(load_path, route),
                    value,
                    model_name,
                    False,
                    sub_class,
                    depth = depth + 1,
                )

    @staticmethod
    def _require_word_tokenizer(class_ref, module_ref, model_name):
        from sentence_transformers.util import import_from_string

        resolved = None
        if all(part.isidentifier() for part in class_ref.split(".")):
            try:
                resolved = import_from_string(class_ref)
            except Exception:
                resolved = None
        names = {
            getattr(ancestor, "__name__", "")
            for ancestor in getattr(resolved, "__mro__", ())
            if (getattr(ancestor, "__module__", "") or "").split(".")[0] == "sentence_transformers"
        }
        if "WordTokenizer" not in names:
            raise ValueError(
                f"Unsloth: The model {model_name} declares the module {module_ref} whose "
                f"tokenizer_class is {class_ref!r}, which is not a sentence-transformers word "
                f"tokenizer. Please pass the argument `trust_remote_code=True` to allow custom "
                f"code to be run."
            )

    @staticmethod
    def _is_commit(revision):
        if not isinstance(revision, str) or len(revision) != 40:
            return False
        return all(c in "0123456789abcdef" for c in revision.lower())

    @staticmethod
    def _commit_of_response(exception):
        """The x-repo-commit of a hub error's response, or "" (leave the load unpinned) when it is absent."""
        response = getattr(exception, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None:
            return ""
        try:
            sha = headers.get("x-repo-commit") or headers.get("X-Repo-Commit") or ""
        except Exception:
            return ""
        if isinstance(sha, str) and len(sha) == 40:
            lowered = sha.lower()
            if all(c in "0123456789abcdef" for c in lowered):
                return lowered
        return ""

    @staticmethod
    def _snapshot_revision(path):
        """The commit in a hub cache path (snapshots/<sha>/<file>), or "" meaning do not pin."""
        if not isinstance(path, str):
            return ""
        parts = path.replace("\\", "/").split("/")
        for index in range(len(parts) - 2, -1, -1):
            if parts[index] != "snapshots":
                continue
            candidate = parts[index + 1]
            if len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate.lower()):
                return candidate.lower()
            return ""
        return ""

    @staticmethod
    def _modules_json_for_gating(
        model_name,
        token,
        cache_dir = None,
        revision = None,
        resolved = None,
    ):
        """Return the modules.json path, or None if confirmedly absent; raise when neither can be established."""
        path = FastSentenceTransformer._module_path(
            model_name, token, cache_dir = cache_dir, revision = revision
        )
        if path:
            if resolved is not None:
                # Pin the load to the snapshot that was checked.
                resolved["revision"] = FastSentenceTransformer._snapshot_revision(path)
            return path

        try:
            if os.path.isdir(model_name):
                return None
        except (OSError, TypeError, ValueError):
            pass

        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        def _cached_answer():
            try:
                # None: HUGGINGFACE_HUB_CACHE is legacy and does not follow HF_HUB_CACHE.
                return try_to_load_from_cache(
                    model_name,
                    "modules.json",
                    cache_dir = cache_dir,
                    revision = revision,
                )
            except Exception:
                return None

        # Cached absence may be stale: not checked before download, still used when offline.
        try:
            downloaded = hf_hub_download(
                model_name,
                "modules.json",
                token = token,
                cache_dir = cache_dir,
                revision = revision,
            )
            if resolved is not None:
                resolved["revision"] = FastSentenceTransformer._snapshot_revision(downloaded)
            return downloaded
        except LocalEntryNotFoundError as exception:
            # Before EntryNotFoundError, which it subclasses: unreachable is not absent.
            cached = _cached_answer()
            if isinstance(cached, str):
                if resolved is not None:
                    resolved["revision"] = FastSentenceTransformer._snapshot_revision(cached)
                return cached
            if cached is not None:
                # Unreachable with cached absence: pin the cached commit, not a newer branch.
                snapshot_commit = ""
                for probe in (
                    "config.json",
                    "config_sentence_transformers.json",
                    "tokenizer_config.json",
                    "README.md",
                ):
                    try:
                        hit = try_to_load_from_cache(
                            model_name,
                            probe,
                            cache_dir = cache_dir,
                            revision = revision,
                        )
                    except Exception:
                        continue
                    if isinstance(hit, str):
                        snapshot_commit = FastSentenceTransformer._snapshot_revision(hit)
                        if snapshot_commit:
                            break
                if snapshot_commit:
                    if resolved is not None:
                        resolved["revision"] = snapshot_commit
                    return None
                # No commit to pin: fail closed below 6.0.
                import sentence_transformers

                if Version(sentence_transformers.__version__).major >= 6:
                    logging.debug(
                        "Unsloth: %s is unreachable and its cached absence names no "
                        "commit; sentence-transformers gates the module class itself on "
                        "this version.",
                        model_name,
                    )
                    return None
                raise ValueError(
                    f"Unsloth: Could not reach {model_name} to check its module classes, "
                    f"and the cached answer names no commit to load instead "
                    f"({type(exception).__name__}: {exception}). The installed "
                    f"sentence-transformers "
                    f"({getattr(sentence_transformers, '__version__', 'unknown')}) imports "
                    f"a module class named in modules.json without checking it, so this "
                    f"refuses rather than loading whatever the retry returns. Retry, or "
                    f"pass the argument `trust_remote_code=True` to allow custom code to "
                    f"be run."
                ) from exception
            unverifiable = exception
        except EntryNotFoundError as exception:
            # Pin even a true absence: a branch may gain modules.json before the load.
            if resolved is not None:
                sha = FastSentenceTransformer._commit_of_response(exception)
                if not sha and FastSentenceTransformer._is_commit(revision):
                    # A caller-supplied commit SHA is immutable, so the 404 already applies to it.
                    sha = revision.lower()
                if sha:
                    resolved["revision"] = sha
                else:
                    import sentence_transformers
                    if Version(sentence_transformers.__version__).major < 6:
                        raise ValueError(
                            f"Unsloth: {model_name} reports no modules.json at "
                            f"{revision or 'the default revision'}, and the response named "
                            f"no commit, so the load cannot be pinned to the revision that "
                            f"was checked. The installed sentence-transformers "
                            f"({getattr(sentence_transformers, '__version__', 'unknown')}) "
                            f"imports a module class named in modules.json without checking "
                            f"it, so this refuses rather than loading whatever the next "
                            f"request returns. Pass an explicit `revision` naming a commit, "
                            f"or pass the argument `trust_remote_code=True` to allow custom "
                            f"code to be run."
                        ) from exception
                    logging.debug(
                        "Unsloth: the 404 for %s carried no commit; sentence-transformers "
                        "gates the module class itself on this version.",
                        model_name,
                    )
            return None
        except Exception as exception:
            unverifiable = exception

        import sentence_transformers

        if Version(sentence_transformers.__version__).major >= 6:
            logging.debug(
                "Unsloth: Could not read modules.json of %s (%s); sentence-transformers gates the "
                "module class itself on this version.",
                model_name,
                unverifiable,
            )
            return None
        raise ValueError(
            f"Unsloth: Could not read modules.json of {model_name} to check its module classes "
            f"({type(unverifiable).__name__}: {unverifiable}). The installed sentence-transformers "
            f"({getattr(sentence_transformers, '__version__', 'unknown')}) imports a module class "
            f"named there without checking it, so this refuses rather than loading unchecked. "
            f"Retry, or pass the argument `trust_remote_code=True` to allow custom code to be run."
        ) from unverifiable

    @staticmethod
    def _check_modules_json_types(
        model_name,
        token,
        trust_remote_code,
        cache_dir = None,
        revision = None,
    ):
        """Validate only; return the checked commit so the caller can pin the load to it, or "" if there is none."""
        # Consent means the code may run; resolving would also break a repo-local class below 6.
        if trust_remote_code:
            return ""

        # hf_hub_download ignores SENTENCE_TRANSFORMERS_HOME, so resolve the cache here.
        cache_dir = cache_dir or os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        resolved = {}
        modules_json_path = FastSentenceTransformer._modules_json_for_gating(
            model_name, token, cache_dir = cache_dir, revision = revision, resolved = resolved
        )
        validated = resolved.get("revision", "")
        # Read configs from modules.json snapshot, not the caller revision; mixed commits go unchecked
        config_revision = validated or revision
        if not modules_json_path:
            return validated
        try:
            with open(modules_json_path, encoding = "utf8") as f:
                modules_config = json.load(f)
        except (OSError, ValueError) as exception:
            # Fail closed below 6.0: the loader opens the same path next.
            import sentence_transformers
            if Version(sentence_transformers.__version__).major >= 6:
                logging.debug(
                    "Unsloth: Could not read %s to gate its module types (%s); "
                    "sentence-transformers gates the module class itself on this version.",
                    modules_json_path,
                    exception,
                )
                return validated
            raise ValueError(
                f"Unsloth: Could not read the modules.json of {model_name} that was just "
                f"fetched, to check its module classes ({type(exception).__name__}: "
                f"{exception}). The installed sentence-transformers "
                f"({getattr(sentence_transformers, '__version__', 'unknown')}) imports a "
                f"module class named there without checking it, so this refuses rather "
                f"than loading unchecked. Retry, or pass the argument "
                f"`trust_remote_code=True` to allow custom code to be run."
            ) from exception
        if not isinstance(modules_config, list):
            # Not a refusal: a non-list modules.json names no modules, so the loader builds none either.
            return validated

        for module_config in modules_config:
            if not isinstance(module_config, dict):
                continue
            folder = module_config.get("path")
            if FastSentenceTransformer._folder_escapes_model(folder):
                raise ValueError(
                    f"Unsloth: {model_name} names the module folder {folder!r}, which is "
                    f"outside the model. Module folders must stay inside the model folder."
                )
            class_ref = module_config.get("type")
            if FastSentenceTransformer._is_transformer_module_ref(class_ref):
                continue
            module_class = FastSentenceTransformer._resolve_module_class(
                class_ref,
                model_name,
                trust_remote_code,
                token = token,
                cache_dir = cache_dir,
                revision = config_revision,
            )
            FastSentenceTransformer._check_delegated_module_config(
                model_name,
                module_config,
                class_ref,
                module_class,
                token = token,
                cache_dir = cache_dir,
                revision = config_revision,
            )

        return validated

    # Classes whose loader imports a dotted path from their config.
    _CONFIG_REF_MODULE_CLASSES = frozenset({"Asym", "Dense", "Router", "WordEmbeddings"})

    @staticmethod
    def _check_delegated_module_config(
        model_name,
        module_config,
        class_ref,
        module_class,
        token = None,
        cache_dir = None,
        revision = None,
        depth = 0,
    ):
        """Check the dotted class paths in a module's config, which sentence-transformers below 6 imports ungated."""
        if getattr(module_class, "__name__", "") not in (
            FastSentenceTransformer._CONFIG_REF_MODULE_CLASSES
        ):
            return

        import sentence_transformers

        if Version(sentence_transformers.__version__).major >= 6:
            # The version, not hasattr(import_module_class): 5.5 exports it while still resolving ungated.
            return

        folder = module_config.get("path")
        if not isinstance(folder, str):
            return
        # A rooted path is a local folder (Path(model, "/x") is "/x"); check that folder.
        rooted = folder.startswith("/") or os.path.isabs(folder)
        # An empty path is the repository root, whose config.json is loaded, so it must be checked too.
        folder = folder.rstrip("/") if rooted else folder.strip("/")

        config_names = []
        config_file_name = getattr(module_class, "config_file_name", None)
        if isinstance(config_file_name, str):
            config_names.append(config_file_name)
        else:
            # 3.x/4.x WordEmbeddings opens wordembedding_config.json, which names tokenizer_class.
            legacy = FastSentenceTransformer._LEGACY_MODULE_CONFIG_FILES.get(
                getattr(module_class, "__name__", "")
            )
            if legacy is not None:
                config_names.append(legacy)
            config_names.append("config.json")
        # Only Router and Asym fall back to config.json; asking for unused files can fail offline.
        if (
            getattr(module_class, "__name__", "") in ("Asym", "Router")
            and "config.json" not in config_names
        ):
            config_names.append("config.json")

        try:
            is_local = os.path.isdir(model_name)
        except (OSError, TypeError, ValueError):
            is_local = False

        folders = []
        if rooted:
            folders.append(folder or "/")
        elif is_local:
            folders.append(os.path.join(model_name, *folder.split("/")) if folder else model_name)
        else:
            from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
            for config_name in dict.fromkeys(config_names):
                try:
                    downloaded = hf_hub_download(
                        model_name,
                        f"{folder}/{config_name}" if folder else config_name,
                        token = token,
                        cache_dir = cache_dir,
                        revision = revision,
                    )
                except LocalEntryNotFoundError as exception:
                    # Check LocalEntryNotFoundError first: it subclasses EntryNotFoundError; unreachable is not absent
                    raise ValueError(
                        f"Unsloth: Could not read {config_name} of the module {class_ref} in "
                        f"{model_name} to check the class it names "
                        f"({type(exception).__name__}: {exception}). Loading would resolve that "
                        f"name on this sentence-transformers, so this refuses rather than "
                        f"loading unchecked. Retry, or pass the argument "
                        f"`trust_remote_code=True` to allow custom code to be run."
                    ) from exception
                except EntryNotFoundError:
                    # A genuine 404 means the module ships no such config, so there is no class ref to check.
                    continue
                except Exception as exception:
                    raise ValueError(
                        f"Unsloth: Could not read {config_name} of the module {class_ref} in "
                        f"{model_name} to check the class it names "
                        f"({type(exception).__name__}: {exception}). Loading would resolve that "
                        f"name on this sentence-transformers, so this refuses rather than "
                        f"loading unchecked. Retry, or pass the argument "
                        f"`trust_remote_code=True` to allow custom code to be run."
                    ) from exception
                folders.append(os.path.dirname(downloaded))
                # Router.load falls back to config.json when router_config.json is empty, so keep walking.
                try:
                    with open(downloaded, encoding = "utf8") as handle:
                        content = json.load(handle)
                except (OSError, ValueError):
                    # Unreadable is not "checked": fetch the fallback too and let the reader below refuse.
                    content = None
                if content:
                    break

        def descend(route, sub_ref, sub_class, sub_depth):
            # Router.load joins routes onto the subfolder and fetches them from the same repo.
            sub_folder = (
                route
                if route.startswith("/") or os.path.isabs(route)
                else (f"{folder}/{route}" if folder else route)
            )
            FastSentenceTransformer._check_delegated_module_config(
                model_name,
                {"path": sub_folder},
                sub_ref,
                sub_class,
                token = token,
                cache_dir = cache_dir,
                revision = revision,
                depth = sub_depth,
            )

        for load_path in dict.fromkeys(folders):
            FastSentenceTransformer._check_module_config_class_refs(
                load_path,
                class_ref,
                model_name,
                False,
                module_class,
                descend = descend,
                depth = depth,
            )

    @staticmethod
    def _load_modules(
        model_name,
        token,
        model,
        tokenizer,
        max_seq_length,
        pooling_mode,
        trust_remote_code = False,
        cache_dir = None,
        revision = None,
        local_files_only = False,
    ) -> tuple[OrderedDict, bool]:
        """Load modules from modules.json, else hard-coded ones; returns (modules, no_modules_json)."""
        from sentence_transformers.util import load_dir_path
        from sentence_transformers.models import Pooling, Normalize, Transformer

        modules = OrderedDict()
        modules_json_path = FastSentenceTransformer._module_path(
            model_name, token, cache_dir = cache_dir, revision = revision
        )

        if modules_json_path:
            with open(modules_json_path, encoding = "utf8") as f:
                modules_config = json.load(f)

            for module_config in modules_config:
                class_ref = module_config["type"]
                name = module_config.get("name", str(module_config.get("idx", len(modules))))

                # Gate before any download: a refused type must fail the load, not hit the download skip below.
                module_class = None
                if FastSentenceTransformer._is_transformer_module_ref(class_ref):
                    is_transformer_module = True
                else:
                    module_class = FastSentenceTransformer._resolve_module_class(
                        class_ref,
                        model_name,
                        trust_remote_code,
                        token = token,
                        cache_dir = cache_dir,
                        revision = revision,
                    )
                    # Stock load() would re-read the weights unpatched; a subclass's own load() may restore its state.
                    is_transformer_module = (
                        isinstance(module_class, type)
                        and issubclass(module_class, Transformer)
                        and inspect.getattr_static(module_class, "load", None)
                        is inspect.getattr_static(Transformer, "load", None)
                    )

                if is_transformer_module:
                    transformer_module = FastSentenceTransformer._create_transformer_module(
                        model_name,
                        model,
                        tokenizer,
                        max_seq_length,
                        trust_remote_code,
                        token,
                        cache_dir,
                        revision,
                        module_subfolder = module_config.get("path") or "",
                        transformer_class = module_class,
                    )
                    modules[name] = transformer_module
                else:
                    module_path = module_config["path"]
                    if os.path.isdir(model_name):
                        load_path = os.path.join(model_name, module_path)
                    else:
                        try:
                            load_path = load_dir_path(
                                model_name,
                                module_path,
                                token = token,
                                cache_folder = cache_dir,
                                revision = revision,
                            )
                        except Exception as e:
                            if module_class is not Normalize:
                                print(
                                    f"Unsloth Warning: Could not download module {module_path}: {e}"
                                )
                                continue
                            load_path = None

                    # Older Normalize modules saved no files. A missing relative path looks like a Hub ID.
                    if module_class is Normalize and (
                        load_path is None or not os.path.isdir(load_path)
                    ):
                        modules[name] = Normalize()
                        continue

                    FastSentenceTransformer._check_module_config_class_refs(
                        load_path, class_ref, model_name, trust_remote_code, module_class
                    )

                    try:
                        module = module_class.load(load_path)
                        modules[name] = module
                    except Exception as e:
                        print(f"Unsloth Warning: Failed to load module {name} ({class_ref}): {e}")

            return modules, False

        print(
            "Unsloth: No modules.json found, falling back to [Transformer, Pooling, Normalize]. This may or may not work."
        )

        transformer_module = FastSentenceTransformer._create_transformer_module(
            model_name,
            model,
            tokenizer,
            max_seq_length,
            trust_remote_code,
            token,
            cache_dir,
            revision,
            local_files_only = local_files_only,
        )
        modules["0"] = transformer_module

        hidden_size = getattr(model.config, "hidden_size", 768)

        if pooling_mode == "mean":
            pooling_mode = FastSentenceTransformer._read_pooling_mode(
                model_name, token, cache_dir = cache_dir, revision = revision
            )

        modules["1"] = Pooling(word_embedding_dimension = hidden_size, pooling_mode = pooling_mode)
        modules["2"] = Normalize()

        return modules, True

    # Encoder model types that use native torch.compile, not Unsloth patching.
    ENCODER_MODEL_TYPES = {
        "mpnet",
        "bert",
        "distilbert",
        "modernbert",
        "roberta",
        "xlm-roberta",
        "albert",
        "electra",
    }

    @staticmethod
    def _estimate_compile_threshold(
        model,
        batch_size = None,
        grad_accum = None,
        max_seq_length = None,
    ):
        """Estimate the minimum training steps for torch.compile to pay off, from empirical benchmarks."""
        if hasattr(model, "__getitem__"):
            try:
                inner = model[0].auto_model
                params = sum(p.numel() for p in inner.parameters())
            except:
                params = 100_000_000
        else:
            params = sum(p.numel() for p in model.parameters())

        model_type = None
        try:
            if "inner" in locals():
                model_type = getattr(getattr(inner, "config", None), "model_type", None)
        except Exception:
            model_type = None
        if isinstance(model_type, str):
            model_type = model_type.lower()

        params_m = params / 1e6

        # Empirical fit from benchmarks with batch_size=2, grad_accum=4; small models have high fixed overhead.
        if params_m < 50:
            estimated_warmup = 35 + params_m * 0.3
            base_speedup = 1.35
        elif params_m < 200:
            estimated_warmup = 12 + params_m * 0.03
            base_speedup = 1.75
        else:
            estimated_warmup = 15 + params_m * 0.04
            base_speedup = 1.60

        naive_ms = 50 + params_m * 1.0
        compiled_ms = naive_ms / base_speedup
        time_saved_per_step_s = (naive_ms - compiled_ms) / 1000

        if time_saved_per_step_s > 0:
            breakeven = estimated_warmup / time_saved_per_step_s
        else:
            breakeven = float("inf")

        threshold = breakeven * 1.2

        generic_scale = 1.0
        fast_scale = 1.0
        if batch_size is not None or grad_accum is not None or max_seq_length is not None:
            try:
                bs = int(batch_size) if batch_size is not None else 2
                ga = int(grad_accum) if grad_accum is not None else 4
                seq = int(max_seq_length) if max_seq_length is not None else 512
            except Exception:
                bs, ga, seq = 2, 4, 512

            bs = max(1, bs)
            ga = max(1, ga)
            # tokenizer.model_max_length may be unbounded.
            seq = max(64, min(seq, 8192))

            ref_bs, ref_ga, ref_seq = 2, 4, 512

            ga_scale = (ref_ga / ga) ** 1.0
            bs_seq_scale = ((ref_bs * ref_seq) / (bs * seq)) ** 0.15
            generic_scale = 0.35 * ga_scale * bs_seq_scale
            generic_scale = max(0.05, min(generic_scale, 5.0))

            fast_ga_scale = (ref_ga / ga) ** 1.5
            fast_bs_seq_scale = ((ref_bs * ref_seq) / (bs * seq)) ** 0.25
            fast_scale = 0.2 * fast_ga_scale * fast_bs_seq_scale
            fast_scale = max(0.05, min(fast_scale, 5.0))

        generic_threshold = threshold * generic_scale * 1.25

        is_fast_type = (
            isinstance(model_type, str)
            and model_type in FastSentenceTransformer.ENCODER_MODEL_TYPES
        )
        if is_fast_type:
            fast_threshold = threshold * fast_scale * 1.5
            final_threshold = min(generic_threshold, fast_threshold)
        else:
            final_threshold = generic_threshold

        # The estimate runs high for mpnet.
        if model_type == "mpnet":
            final_threshold *= 0.7

        return int(max(20, final_threshold))

    @staticmethod
    def _enable_unpadding(st_model, use_unpadding):
        if not use_unpadding:
            return
        from ._sentence_transformer_unpadding import enable_sentence_transformer_unpadding
        if not enable_sentence_transformer_unpadding(st_model, auto = use_unpadding == "auto"):
            print(
                "Unsloth: use_unpadding needs Transformers 5, a BERT / RoBERTa encoder, "
                "mean pooling and flash-attn, or xformers for a model without attention dropout; "
                "training stays padded."
            )

    @staticmethod
    def _apply_torch_compile(model, mode = "default"):
        if os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") == "1":
            print("Unsloth: UNSLOTH_COMPILE_DISABLE=1, so skipping torch.compile of the encoder.")
            return model
        if getattr(model, "_unsloth_unpadding_installed", False):
            from ._sentence_transformer_unpadding import disable_sentence_transformer_unpadding
            disable_sentence_transformer_unpadding(model)
        if hasattr(model, "__getitem__"):
            inner_model = model[0].auto_model
            compiled = torch.compile(inner_model, mode = mode)
            if isinstance(getattr(type(model[0]), "auto_model", None), property):
                model[0].model = compiled
            else:
                model[0].auto_model = compiled
            # accelerate's unwrap_model reads model.__dict__["_orig_mod"] when the inner model is compiled.
            model.__dict__["_orig_mod"] = model
        else:
            model = torch.compile(model, mode = mode)
        return model

    @staticmethod
    @loads_without_network(also = repos_loaded_instead)
    def from_pretrained(
        model_name,
        max_seq_length = None,
        dtype = None,
        load_in_4bit = False,  # 4-bit is slow for encoders.
        load_in_8bit = False,
        load_in_16bit = True,
        full_finetuning = False,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        rope_scaling = None,
        fix_tokenizer = True,
        trust_remote_code = False,
        use_gradient_checkpointing = False,  # Conflicts with torch.compile.
        resize_model_vocab = None,
        revision = None,
        use_exact_model_name = False,
        offload_embedding = False,
        random_state = 3407,
        max_lora_rank = 64,
        disable_log_stats = True,
        qat_scheme = None,
        unsloth_tiled_mlp = False,
        pooling_mode = "mean",
        for_inference = False,
        use_unpadding = False,
        **kwargs,
    ):
        # "auto" packs eligible batches with >= 8192 padded slots; True packs every eligible batch.
        if use_unpadding not in (False, True, "auto") or type(use_unpadding) not in (bool, str):
            raise ValueError('use_unpadding must be "auto", True, or False')
        try:
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.models import Transformer, Pooling, Normalize

            _install_fsdp2_collective_st_save(SentenceTransformer)
            _install_st_config_load_args_guard()
        except ImportError:
            raise ImportError(
                "Unsloth: To use `FastSentenceTransformer`, you must install `sentence-transformers`.\n"
                "Run `pip install sentence-transformers` to install it."
            )

        SUPPORTS_BFLOAT16 = is_bfloat16_supported()
        # Remote-class probes must use this load's trust, revision and hub options.
        _remote_class_probe_kwargs = dict(
            trust_remote_code = trust_remote_code,
            revision = revision,
            token = token,
            cache_dir = kwargs.get("cache_folder", kwargs.get("cache_dir", None)),
            local_files_only = kwargs.get("local_files_only", None),
            proxies = kwargs.get("proxies", None),
        )

        # SentenceTransformer ends in self.to(device), which rejects "unsloth" and would collapse a split model.
        device_map = requested_device_map(device_map)
        # Always "sequential": the st_device blocks do not normalise "balanced", which .to() rejects.
        if isinstance(device_map, str) and device_map in _PLANNED_DEVICE_MAPS:
            print(
                "Unsloth: Not planning a device map; SentenceTransformer moves the assembled "
                "model onto a single device. Using `sequential`."
            )
            device_map = "sequential"

        # Validate load modes before the prefetch so a bad config fails without downloading weights.
        if not for_inference:
            if full_finetuning and (load_in_4bit or load_in_8bit):
                print(
                    "Unsloth: You selected full finetuning support, but 4bit / 8bit is enabled - disabling LoRA / QLoRA."
                )
                load_in_4bit = False
                load_in_8bit = False
                load_in_fp8 = False
                load_in_16bit = False

            if int(load_in_4bit) + int(load_in_8bit) + int(load_in_16bit) >= 2:
                raise RuntimeError(
                    "Unsloth: Can only load in 4bit or 8bit or 16bit, not a combination!\n"
                    "Also, we by default set `load_in_16bit = True`.\n"
                    "If you want 4bit LoRA finetuning, set `load_in_16bit = False` and `load_in_4bit = True`\n"
                    "If you want 8bit finetuning, set both `load_in_16bit = False` and `load_in_8bit = True`"
                )

        # weights_at_root stays False: ST component weights live in per-module subfolders.
        _st_prefetched = maybe_prefetch_hf_snapshot(
            model_name,
            token = token,
            revision = revision,
            cache_dir = kwargs.get("cache_dir")
            or kwargs.get("cache_folder")
            or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
            local_files_only = kwargs.get("local_files_only", False),
            # Force the refresh in the killable child; it is cleared below so the ST load reuses the cache.
            force_download = kwargs.get("force_download", False),
        )
        if _st_prefetched and kwargs.get("force_download", False):
            kwargs["force_download"] = False

        # For inference, skip Unsloth optimizations to avoid torch.compile issues.
        if for_inference:
            st_device = device_map
            if isinstance(st_device, dict) or (
                isinstance(st_device, str) and st_device in ["auto", "sequential"]
            ):
                st_device = None

            # Pass dtype through model_kwargs, else inference defaults to float32.
            model_kwargs = kwargs.get("model_kwargs", {})
            model_kwargs["dtype"] = dtype if dtype is not None else "auto"

            st_kwargs = {
                "device": st_device,
                "trust_remote_code": trust_remote_code,
                "token": token,
                "revision": revision,
                "model_kwargs": model_kwargs,
            }

            known_keys = [
                "cache_folder",
                "truncate_dim",
                "tokenizer_kwargs",
                "config_kwargs",
            ]
            for k in known_keys:
                if k in kwargs:
                    st_kwargs[k] = kwargs[k]

            # SentenceTransformer takes cache_folder, not cache_dir; None lets it honor SENTENCE_TRANSFORMERS_HOME.
            _st_cache = kwargs.get("cache_dir") or kwargs.get("cache_folder")
            if _st_cache is not None:
                st_kwargs["cache_folder"] = _st_cache

            _validated = FastSentenceTransformer._check_modules_json_types(
                model_name,
                token,
                trust_remote_code,
                cache_dir = st_kwargs.get("cache_folder"),
                revision = revision,
            )
            # pin the validated commit so a moving branch cannot change between checking and loading.
            if _validated:
                st_kwargs["revision"] = _validated
            _adapter_kwargs = {
                "token": token,
                "revision": st_kwargs.get("revision"),
                # hf_hub_download ignores SENTENCE_TRANSFORMERS_HOME; SentenceTransformer reads it.
                "cache_dir": st_kwargs.get("cache_folder")
                or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
            }
            _refuse_network_share_raw_adapter_base(model_name, **_adapter_kwargs)
            with _adapter_base_loader(model_name, **_adapter_kwargs):
                st_model = SentenceTransformer(model_name, **st_kwargs)
                check_mixed_gpu_placement(getattr(st_model[0], "auto_model", st_model), dtype)
            FastSentenceTransformer._apply_pooling_mode(
                st_model, pooling_mode, model_name, **_adapter_kwargs
            )
            # float16 can yield non-finite activations; the model's card may lack bf16 even if the current one has it.
            if (
                dtype is None
                and (
                    not SUPPORTS_BFLOAT16
                    or any(_gpu_lacks_bf16(p.device) for p in st_model.parameters())
                )
            ) or dtype == torch.float16:
                _maybe_upcast_force_float32_inference(st_model)
            if _ensure_sentence_attention_masks(
                getattr(st_model[0], "auto_model", None)
            ) and hasattr(st_model[0], "unpad_inputs"):
                # refresh ST cached backend capability after attention-mask patching.
                st_model[0].unpad_inputs = st_model[0].unpad_inputs
            _apply_max_seq_length(st_model, max_seq_length)
            st_model._unsloth_trust_remote_code = trust_remote_code
            keep_rope_out_of_ddp(st_model)
            return st_model

        if "auto_model" not in kwargs:
            kwargs["auto_model"] = AutoModel

        transformers4 = Version(transformers.__version__).major < 5
        # config_kwargs must reach the config, not the model constructor.
        config_kwargs = kwargs.pop("config_kwargs", None) or {}
        model_type = ""
        config = kwargs.get("config", None)
        if config is not None:
            model_type = getattr(config, "model_type", "")
        else:
            # merge caller config last to avoid duplicates and reuse the weight revision and cache.
            _config_load_kwargs = {
                "token": token,
                "trust_remote_code": trust_remote_code,
                "revision": revision,
                "cache_dir": kwargs.get("cache_dir")
                or kwargs.get("cache_folder")
                or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
                "local_files_only": kwargs.get("local_files_only", False),
                **config_kwargs,
            }
            try:
                _hub_keys = ("token", "revision", "cache_dir", "local_files_only")
                with _adapter_base_loader(
                    model_name, **{k: _config_load_kwargs[k] for k in _hub_keys}
                ):
                    config = AutoConfig.from_pretrained(model_name, **_config_load_kwargs)
                model_type = getattr(config, "model_type", "")
            except:
                if config_kwargs:
                    raise
            if config_kwargs and config is not None:
                kwargs["config"] = config

        # Unsloth's @torch.compiler.disable decorators error for encoders on torch 2.9+, so use native compile.
        is_encoder_model = model_type.lower() in FastSentenceTransformer.ENCODER_MODEL_TYPES
        # Only the fallback loader forwards load_in_8bit; UNSLOTH_COMPILE_DISABLE=1 kept 8-bit encoders there.
        keep_8bit = load_in_8bit and os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") == "1"
        if is_encoder_model and not keep_8bit:
            # "reduce-overhead" uses CUDA Graphs, which are incompatible with PEFT.
            compile_mode = "default"

            if dtype is None:
                if load_in_16bit:
                    dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16
                else:
                    dtype = torch.float32
            # XPU runs an explicit bf16 request, emulated if need be.
            elif (
                dtype == torch.bfloat16 and not SUPPORTS_BFLOAT16 and not xpu_keeps_explicit_bf16()
            ):
                print("Unsloth: Device does not support bfloat16. Using float16 instead.")
                dtype = torch.float16
            if full_finetuning and dtype == torch.float16:
                # As FastModel does: fp16 = True refuses float16 gradients, and AdamW underflows in them.
                print(
                    "Unsloth: Float16 full finetuning uses more memory since we upcast weights to float32."
                )
                dtype = torch.float32

            st_device = device_map
            if isinstance(st_device, dict) or (
                isinstance(st_device, str) and st_device in ["auto", "sequential"]
            ):
                st_device = None

            model_kwargs = {"torch_dtype": dtype}

            encoder_attn_impl = resolve_encoder_attention_implementation(
                kwargs.get("auto_model", AutoModel),
                config,
                model_type = model_type,
                disable_sdpa_model_names = DISABLE_SDPA_MODEL_NAMES,
                **_remote_class_probe_kwargs,
            )
            if (
                encoder_attn_impl == "sdpa"
                and model_type.lower() == "modernbert"
                and Version(transformers.__version__).major < 5
            ):
                # transformers 4 ModernBERT self-selects FA2 and skips padding; forcing SDPA is slower.
                encoder_attn_impl = None
            supports_sdpa = encoder_attn_impl == "sdpa"
            if encoder_attn_impl is not None:
                model_kwargs["attn_implementation"] = encoder_attn_impl

            sdpa_str = " + SDPA" if supports_sdpa else ""
            if load_in_4bit:
                print(
                    f"Unsloth: Using fast encoder path for {model_type} with 4-bit quantization{sdpa_str}"
                )
            else:
                print(
                    f"Unsloth: Using fast encoder path for {model_type} (torch.compile{sdpa_str})"
                )

            # When quantizing, accelerate must handle the device.
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit = True,
                    bnb_4bit_compute_dtype = dtype,
                    bnb_4bit_quant_type = "nf4",
                    bnb_4bit_use_double_quant = True,
                )
                model_kwargs["quantization_config"] = bnb_config
                st_device = None

            _use_gc = use_gradient_checkpointing
            if _use_gc and _use_gc != False:
                print("Unsloth Warning: Gradient checkpointing is incompatible with torch.compile.")
                print("Disabling torch.compile to enable gradient checkpointing.")
                compile_mode = None

                is_mpnet = "mpnet" == model_type.lower()

                if is_mpnet and transformers4:
                    FastSentenceTransformer._patch_mpnet_v4()
                elif is_mpnet:
                    FastSentenceTransformer._patch_mpnet_v5()

            # ST takes cache_folder, not cache_dir: map cache_dir onto it so this load hits the warm cache.
            _validated = FastSentenceTransformer._check_modules_json_types(
                model_name,
                token,
                trust_remote_code,
                cache_dir = kwargs.get("cache_dir") or kwargs.get("cache_folder"),
                revision = revision,
            )
            _adapter_kwargs = {
                "token": token,
                "revision": _validated or revision,
                "cache_dir": kwargs.get("cache_dir")
                or kwargs.get("cache_folder")
                or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
            }
            _refuse_network_share_raw_adapter_base(model_name, **_adapter_kwargs)
            with _adapter_base_loader(model_name, trainable = True, **_adapter_kwargs) as _adapter:
                st_model = SentenceTransformer(
                    model_name,
                    device = st_device,
                    trust_remote_code = trust_remote_code,
                    token = token,
                    revision = _validated or revision,
                    model_kwargs = model_kwargs,
                    cache_folder = kwargs.get("cache_dir") or kwargs.get("cache_folder"),
                    **({"config_kwargs": config_kwargs} if config_kwargs else {}),
                )
                if _adapter:
                    _attach_adapter(st_model, model_name, **_adapter_kwargs)
                check_mixed_gpu_placement(getattr(st_model[0], "auto_model", st_model), dtype)
            FastSentenceTransformer._apply_pooling_mode(
                st_model, pooling_mode, model_name, **_adapter_kwargs
            )

            st_model._unsloth_fast_encoder = True
            keep_rope_out_of_ddp(st_model)
            _apply_max_seq_length(st_model, max_seq_length)
            _mark_full_finetuning(st_model[0].auto_model, full_finetuning)
            st_model._compile_mode = compile_mode
            st_model._dtype = dtype
            st_model._load_in_4bit = load_in_4bit
            st_model.no_modules = False
            FastSentenceTransformer._enable_unpadding(st_model, use_unpadding)
            FastSentenceTransformer._patch_transformer_module_save_config(
                st_model[0], getattr(st_model[0].auto_model, "config", None)
            )

            @_one_process_writes
            def _save_pretrained_merged(
                self,
                save_directory,
                tokenizer = None,
                save_method = "merged_16bit",
                **save_kwargs,
            ):
                # tokenizer and save_method are positional to match FastLanguageModel.save_pretrained_merged.
                if save_kwargs.pop("push_to_hub", False):
                    return self.push_to_hub_merged(
                        save_directory, tokenizer, save_method, **save_kwargs
                    )
                save_method = _normalize_save_method(save_method)
                if save_method not in ("merged_16bit", None):
                    # This path always merges, so accepting "lora" would write full weights for an adapter request.
                    raise NotImplementedError(
                        f"Unsloth: save_method = {save_method!r} is not "
                        f"supported for this SentenceTransformer; only "
                        f"'merged_16bit' is."
                    )
                # Keep the load dtype; quantized weights dequantize into it.
                dtype = self._dtype if isinstance(self._dtype, torch.dtype) else torch.float16
                merged = _copy_sentence_encoder_for_merge(self[0].auto_model, dtype)
                exported = copy.deepcopy(self, {id(self[0].auto_model): merged})
                transformer = exported[0]
                # The adapter-save hook is bound to the live module; it would write its adapter config.
                if getattr(transformer, "_unsloth_save_config_patched", False):
                    del transformer.save
                _encoder_folder_without_lora(self, save_directory)
                exported.save_pretrained(save_directory)
                if tokenizer is None:
                    tokenizer = save_kwargs.pop("tokenizer", self.tokenizer)
                else:
                    save_kwargs.pop("tokenizer", None)
                if tokenizer is not None:
                    tokenizer.save_pretrained(save_directory)
                FastSentenceTransformer._add_unsloth_branding(save_directory)

            st_model.save_pretrained_merged = types.MethodType(_save_pretrained_merged, st_model)

            st_model.save_pretrained_torchao = types.MethodType(_save_pretrained_torchao, st_model)

            st_model.save_pretrained_gguf = types.MethodType(_save_pretrained_gguf, st_model)

            st_model.push_to_hub_gguf = types.MethodType(_push_to_hub_gguf, st_model)

            st_model.push_to_hub_merged = types.MethodType(_push_to_hub_merged, st_model)

            st_model._unsloth_trust_remote_code = trust_remote_code
            keep_rope_out_of_ddp(st_model)
            return st_model

        if is_encoder_model and load_in_4bit:
            print("Unsloth Warning: 4-bit quantization adds ~2.3x overhead for encoder models.")
            print("Consider using load_in_16bit=True for better performance.")

        if "add_pooling_layer" not in kwargs:
            supported = FastSentenceTransformer._has_add_pooling_layer(
                config, kwargs.get("auto_model", AutoModel), **_remote_class_probe_kwargs
            )
            if supported:
                kwargs["add_pooling_layer"] = False

        fp8 = kwargs.pop("load_in_fp8", None)
        if fp8:
            logging.info("Unsloth: Disabling fp8 for model")
        load_in_fp8 = False

        # snowflake-arctic-embed-l-v2.0 has unused pooler weights; UNSLOTH_WARN_UNINITIALIZED=1 makes unsloth throw.
        old_environ = os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1")
        os.environ["UNSLOTH_WARN_UNINITIALIZED"] = "0"

        is_distilbert = "distilbert" == model_type.lower()
        is_mpnet = "mpnet" == model_type.lower()

        if is_distilbert and transformers4:
            FastSentenceTransformer._patch_distilbert_v4()
        elif is_distilbert:
            FastSentenceTransformer._patch_distilbert_v5()
        elif is_mpnet and transformers4:
            FastSentenceTransformer._patch_mpnet_v4()
        elif is_mpnet:
            FastSentenceTransformer._patch_mpnet_v5()

        # hf_hub_download ignores SENTENCE_TRANSFORMERS_HOME, so pass it as cache_dir.
        has_modules_json = (
            FastSentenceTransformer._module_path(
                model_name,
                token,
                cache_dir = kwargs.get("cache_dir")
                or kwargs.get("cache_folder")
                or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
                revision = revision,
            )
            is not None
        )

        if not has_modules_json and load_in_4bit:
            print(
                "Unsloth: No modules.json found. This is not a sentence-transformers model.\n"
                "Forcing 16-bit loading to simplify merged model saving."
            )
            load_in_4bit = False
            load_in_16bit = True

        # FastModel reads HF cache_dir, not ST's cache_folder or SENTENCE_TRANSFORMERS_HOME.
        _st_cache_dir = kwargs.pop("cache_folder", None) or os.environ.get(
            "SENTENCE_TRANSFORMERS_HOME"
        )
        if _st_cache_dir is not None and kwargs.get("cache_dir") is None:
            kwargs["cache_dir"] = _st_cache_dir

        # Strip the marker, or FastModel re-upgrades the device map under UNSLOTH_AUTO_DEVICE_MAP.
        device_map = unmarked_device_map(device_map)
        try:
            model, tokenizer = FastModel.from_pretrained(
                model_name = model_name,
                max_seq_length = max_seq_length,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_16bit = load_in_16bit,
                full_finetuning = full_finetuning,
                token = token,
                device_map = device_map,
                rope_scaling = rope_scaling,
                fix_tokenizer = fix_tokenizer,
                trust_remote_code = trust_remote_code,
                use_gradient_checkpointing = use_gradient_checkpointing,
                resize_model_vocab = resize_model_vocab,
                revision = revision,
                return_logits = False,
                use_exact_model_name = use_exact_model_name,
                offload_embedding = offload_embedding,
                random_state = random_state,
                max_lora_rank = max_lora_rank,
                disable_log_stats = disable_log_stats,
                qat_scheme = qat_scheme,
                load_in_fp8 = load_in_fp8,
                unsloth_tiled_mlp = unsloth_tiled_mlp,
                **kwargs,
            )
        finally:
            os.environ["UNSLOTH_WARN_UNINITIALIZED"] = old_environ

        _ensure_sentence_attention_masks(model)

        from sentence_transformers import SentenceTransformer

        modules, no_modules = FastSentenceTransformer._load_modules(
            model_name,
            token,
            model,
            tokenizer,
            max_seq_length,
            pooling_mode,
            trust_remote_code = trust_remote_code,
            cache_dir = kwargs.get("cache_dir")
            or kwargs.get("cache_folder")
            or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
            revision = revision,
            local_files_only = bool(kwargs.get("local_files_only")),
        )

        st_device = device_map
        if isinstance(st_device, dict) or (
            isinstance(st_device, str) and st_device in ["auto", "sequential"]
        ):
            st_device = None

        st_model = SentenceTransformer(modules = modules, device = st_device)
        st_model.no_modules = no_modules
        FastSentenceTransformer._apply_pooling_mode(
            st_model,
            pooling_mode,
            model_name,
            token = token,
            cache_dir = kwargs.get("cache_dir")
            or kwargs.get("cache_folder")
            or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
            revision = revision,
        )

        from sentence_transformers.util import load_file_path

        # sentence-transformers 2.x has no local_files_only parameter, so only pass it when set.
        _local_only = {"local_files_only": True} if kwargs.get("local_files_only") else {}
        # sentence-transformers >= 6 re-raises some Hub errors here; the weights already loaded, so only warn.
        try:
            st_config_path = load_file_path(
                model_name,
                "config_sentence_transformers.json",
                token = token,
                cache_folder = kwargs.get("cache_dir")
                or kwargs.get("cache_folder")
                or os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
                revision = revision,
                **_local_only,
            )
        except Exception as e:
            print(
                f"Unsloth: Could not read config_sentence_transformers.json for {model_name} ({e}). "
                "Saved prompts and similarity_fn_name were not restored."
            )
            st_config_path = None
        if st_config_path is not None:
            with open(st_config_path, encoding = "utf8") as f:
                st_config = json.load(f)
            st_model.prompts.update(st_config.get("prompts") or {})
            st_model.default_prompt_name = st_config.get("default_prompt_name")
            st_model.similarity_fn_name = st_config.get("similarity_fn_name")

        @_one_process_writes
        def _save_pretrained_merged(
            self,
            save_directory,
            tokenizer = None,
            save_method = "merged_16bit",
            **kwargs,
        ):
            # tokenizer and save_method are positional to match FastLanguageModel.save_pretrained_merged.
            if kwargs.pop("push_to_hub", False):
                return self.push_to_hub_merged(save_directory, tokenizer, save_method, **kwargs)
            save_method = _normalize_save_method(save_method)
            if self.no_modules and save_method not in ("merged_16bit", None):
                raise NotImplementedError(
                    f"Unsloth: save_method = {save_method!r} is not supported "
                    f"for this SentenceTransformer: no modules.json was found, "
                    f"so only 'merged_16bit' is."
                )
            # Imported here to avoid an import cycle (tests/test_cold_import_order.py).
            from ..save import _is_adapter_save_method

            if _is_adapter_save_method(save_method):
                # Nothing here writes base weights: the result would be modules.json plus an orphan adapter.
                raise NotImplementedError(
                    f"Unsloth: save_method = {save_method!r} is not supported for a "
                    f"SentenceTransformer: `save_pretrained_merged` writes a loadable "
                    f"SentenceTransformer, and an adapter-only save has no base weights "
                    f"for one. Use `save_pretrained_merged(..., save_method = "
                    f"'merged_16bit')` for a loadable model, or save the adapter on its "
                    f"own with `model[0].auto_model.save_pretrained(save_directory)`."
                )
            if save_method is not None:
                kwargs.setdefault("save_method", save_method)
            encoder_dir = _encoder_folder_without_lora(self, save_directory)
            replaces_encoder = save_method in ("merged_16bit", None) and not kwargs.get("variant")
            with (
                _encoder_saves_only_its_config(self[0].auto_model)
                if replaces_encoder
                else contextlib.nullcontext()
            ):
                self.save_pretrained(save_directory)
            _remove_lora_files(encoder_dir)

            if tokenizer is None:
                tokenizer = kwargs.pop("tokenizer", self.tokenizer)
            else:
                kwargs.pop("tokenizer", None)
            self[0].auto_model.save_pretrained_merged(encoder_dir, tokenizer = tokenizer, **kwargs)

            try:
                FastSentenceTransformer._add_unsloth_branding(save_directory)
            except Exception as e:
                print(f"Unsloth Warning: Failed to add branding to README: {e}")

        st_model.save_pretrained_merged = types.MethodType(_save_pretrained_merged, st_model)

        st_model.save_pretrained_torchao = types.MethodType(_save_pretrained_torchao, st_model)

        st_model.save_pretrained_gguf = types.MethodType(_save_pretrained_gguf, st_model)

        st_model.push_to_hub_gguf = types.MethodType(_push_to_hub_gguf, st_model)

        st_model.push_to_hub_merged = types.MethodType(_push_to_hub_merged, st_model)
        st_model._unsloth_trust_remote_code = trust_remote_code
        from ._sentence_transformer_unpadding import enable_sentence_transformer_decoder_packing

        enable_sentence_transformer_decoder_packing(st_model)
        FastSentenceTransformer._enable_unpadding(st_model, use_unpadding)
        return st_model

    @staticmethod
    @seed_default_lora_init
    @_continue_from_adapter
    def get_peft_model(
        model,
        r = 16,
        target_modules = [
            "query",
            "key",
            "value",
            "dense",
        ],
        lora_alpha = 16,
        lora_dropout = 0.0,
        bias = "none",
        layers_to_transform = None,
        layers_pattern = None,
        use_gradient_checkpointing = False,  # Conflicts with torch.compile
        # None keeps the caller's RNG (#14327); pass an int for a fixed LoRA init.
        random_state = None,
        max_seq_length = 2048,
        use_rslora = False,
        use_dora = False,
        modules_to_save = None,
        init_lora_weights = True,
        loftq_config = {},
        **kwargs,
    ):
        from sentence_transformers import SentenceTransformer
        from peft import LoraConfig, get_peft_model as peft_get_peft_model

        _install_fsdp2_collective_st_save(SentenceTransformer)

        if "task_type" not in kwargs:
            kwargs["task_type"] = "FEATURE_EXTRACTION"
            print("Setting task_type to FEATURE_EXTRACTION")

        if isinstance(model, SentenceTransformer):
            is_fast_encoder = getattr(model, "_unsloth_fast_encoder", False)

            if is_fast_encoder:
                transformer_module = model[0]
                inner_model = transformer_module.auto_model

                from ._utils import reject_alora

                reject_alora(inner_model, kwargs.get("alora_invocation_tokens"))

                is_quantized = (
                    getattr(inner_model, "is_quantized", False)
                    or getattr(inner_model.config, "quantization_config", None) is not None
                )

                gc_enabled = False

                # Needed when from_pretrained was called without gradient checkpointing but get_peft_model requests it.
                if use_gradient_checkpointing and use_gradient_checkpointing != False:
                    import transformers
                    from packaging.version import Version

                    transformers4 = Version(transformers.__version__).major < 5
                    model_type = getattr(inner_model.config, "model_type", "").lower()

                    if model_type == "mpnet" and transformers4:
                        FastSentenceTransformer._patch_mpnet_v4()
                    elif model_type == "mpnet":
                        FastSentenceTransformer._patch_mpnet_v5()

                if is_quantized:
                    from ._utils import prepare_model_for_kbit_training
                    _gc_for_kbit = (
                        use_gradient_checkpointing if use_gradient_checkpointing else False
                    )
                    try:
                        inner_model = prepare_model_for_kbit_training(
                            inner_model,
                            use_gradient_checkpointing = _gc_for_kbit,
                        )
                        print("Unsloth: Prepared quantized model for k-bit training")
                        gc_enabled = bool(_gc_for_kbit)
                    except ValueError as e:
                        if "does not support gradient checkpointing" in str(e):
                            print(
                                f"Unsloth Warning: {inner_model.__class__.__name__} does not support gradient checkpointing. Skipping."
                            )
                            inner_model = prepare_model_for_kbit_training(
                                inner_model,
                                use_gradient_checkpointing = False,
                            )
                            print(
                                "Unsloth: Prepared quantized model for k-bit training (without gradient checkpointing)"
                            )
                        else:
                            raise

                # prepare_model_for_kbit_training handles gradient checkpointing for quantized models.
                elif use_gradient_checkpointing and use_gradient_checkpointing != False:
                    if hasattr(inner_model, "gradient_checkpointing_enable"):
                        try:
                            # Single GPU keeps the transformers default.
                            inner_model.gradient_checkpointing_enable(
                                **(
                                    {}
                                    if _encoder_gc_use_reentrant()
                                    else {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
                                )
                            )
                            print("Unsloth: Enabled gradient checkpointing")
                            gc_enabled = True
                        except ValueError as e:
                            if "does not support gradient checkpointing" in str(e):
                                print(
                                    f"Unsloth Warning: {inner_model.__class__.__name__} does not support gradient checkpointing. Skipping."
                                )

                # Seed before the LoRA init, as FastModel.get_peft_model does.
                if random_state is not None:
                    from transformers import set_seed as transformers_set_seed
                    transformers_set_seed(random_state)
                from ._utils import _save_new_tokens

                modules_to_save = _save_new_tokens(
                    inner_model, modules_to_save, kwargs.get("trainable_token_indices")
                )
                lora_options = inspect.signature(LoraConfig).parameters
                lora_config = LoraConfig(
                    r = r,
                    lora_alpha = lora_alpha,
                    target_modules = target_modules,
                    lora_dropout = lora_dropout,
                    bias = bias,
                    layers_to_transform = layers_to_transform,
                    layers_pattern = layers_pattern,
                    use_rslora = use_rslora,
                    use_dora = use_dora,
                    modules_to_save = modules_to_save,
                    init_lora_weights = init_lora_weights,
                    loftq_config = loftq_config or {},
                    **{k: v for k, v in kwargs.items() if k in lora_options},
                )

                peft_model = peft_get_peft_model(inner_model, lora_config)
                _prepare_encoder_lora(peft_model)

                qat_scheme = kwargs.get("qat_scheme", None)
                if qat_scheme is not None:
                    from ._utils import _prepare_model_for_qat
                    peft_model = _prepare_model_for_qat(peft_model, qat_scheme)

                compile_mode = getattr(model, "_compile_mode", "default")
                if compile_mode is None and not gc_enabled:
                    compile_mode = "default"
                    print(
                        "Unsloth: Re-enabling torch.compile since gradient checkpointing is not supported"
                    )

                _set_encoder(transformer_module, peft_model)
                FastSentenceTransformer._patch_transformer_module_save_config(
                    transformer_module, getattr(inner_model, "config", None)
                )

                # torch.compile is deferred until training starts so max_steps can be checked.
                if compile_mode is not None:
                    model._compile_mode = compile_mode
                    model._compile_threshold = FastSentenceTransformer._estimate_compile_threshold(
                        model
                    )
                    model._compile_pending = True
                    print(
                        f"Unsloth: torch.compile will be applied automatically if max_steps > {model._compile_threshold}"
                    )
                else:
                    model._compile_mode = None
                    model._compile_pending = False
                    print("Unsloth: torch.compile disabled (gradient checkpointing enabled)")

                return model

            transformer_module = model[0]
            inner_model = transformer_module.auto_model

            # Text batches never run the towers: adapting them adds dead adapters and DDP unused-parameter errors.
            if any(
                getattr(inner_model, name, None) is not None
                for name in ("vision_tower", "audio_tower")
            ):
                kwargs.setdefault("finetune_vision_layers", False)
                kwargs.setdefault("finetune_audio_layers", False)

            peft_model = FastModel.get_peft_model(
                model = inner_model,
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                lora_dropout = lora_dropout,
                bias = bias,
                layers_to_transform = layers_to_transform,
                layers_pattern = layers_pattern,
                use_gradient_checkpointing = use_gradient_checkpointing,
                random_state = random_state,
                max_seq_length = max_seq_length,
                use_rslora = use_rslora,
                use_dora = use_dora,
                modules_to_save = modules_to_save,
                init_lora_weights = init_lora_weights,
                loftq_config = loftq_config,
                **kwargs,
            )

            _set_encoder(transformer_module, peft_model)
            FastSentenceTransformer._patch_transformer_module_save_config(
                transformer_module, getattr(inner_model, "config", None)
            )
            return model
        else:
            return FastModel.get_peft_model(
                model = model,
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                lora_dropout = lora_dropout,
                bias = bias,
                layers_to_transform = layers_to_transform,
                layers_pattern = layers_pattern,
                use_gradient_checkpointing = use_gradient_checkpointing,
                random_state = random_state,
                max_seq_length = max_seq_length,
                use_rslora = use_rslora,
                use_dora = use_dora,
                modules_to_save = modules_to_save,
                init_lora_weights = init_lora_weights,
                loftq_config = loftq_config,
                **kwargs,
            )


def _patch_sentence_transformer_trainer():
    try:
        from sentence_transformers import SentenceTransformerTrainer
    except ImportError:
        return

    if getattr(SentenceTransformerTrainer, "_unsloth_auto_compile_patched", False):
        return

    from functools import wraps

    _original_init = SentenceTransformerTrainer.__init__
    _original_train = SentenceTransformerTrainer.train

    def _check_live_placement(trainer):
        # A CPU-loaded model reaches its card only here: check before the deferred compile's first forward.
        try:
            check_mixed_gpu_placement(
                getattr(trainer, "model", None),
                live = True,
                amp_bf16 = _trainer_amp_bf16(trainer),
                replicas = _trainer_replicas(trainer),
            )
        except Exception as e:
            if type(e).__name__ == "UnsupportedBf16PlacementError":
                raise

    @wraps(_original_init)
    def _patched_init(self, *args, **kwargs):
        model = kwargs.get("model") or (args[0] if args else None)
        training_args = kwargs.get("args") or (args[1] if len(args) > 1 else None)

        if (
            model is not None
            and training_args is not None
            and getattr(model, "_compile_pending", False)
        ):
            max_steps = getattr(training_args, "max_steps", -1)
            compile_mode = getattr(model, "_compile_mode", "default")

            batch_size = getattr(training_args, "per_device_train_batch_size", None)
            grad_accum = getattr(training_args, "gradient_accumulation_steps", None)
            max_seq_length = getattr(model, "max_seq_length", None)
            if max_seq_length is None and hasattr(model, "__getitem__"):
                try:
                    max_seq_length = getattr(model[0], "max_seq_length", None)
                except Exception:
                    max_seq_length = None
            if max_seq_length is None:
                tokenizer = getattr(model, "tokenizer", None)
                max_seq_length = (
                    getattr(tokenizer, "model_max_length", None) if tokenizer is not None else None
                )

            threshold = FastSentenceTransformer._estimate_compile_threshold(
                model,
                batch_size = batch_size,
                grad_accum = grad_accum,
                max_seq_length = max_seq_length,
            )
            model._compile_threshold = threshold

            if max_steps > 0 and max_steps >= threshold:
                print(f"Unsloth: Auto-compiling model ({max_steps} steps >= {threshold} threshold)")
                FastSentenceTransformer._apply_torch_compile(model, mode = compile_mode)
                model._compile_pending = False
            elif max_steps > 0:
                print(
                    f"Unsloth: Skipping torch.compile ({max_steps} steps < {threshold} threshold)"
                )
                model._compile_pending = False

        _original_init(self, *args, **kwargs)
        _check_live_placement(self)

        # Read from the model: UNSLOTH_FORCE_FLOAT32 is process wide and the fast encoder route never resets it.
        from ._utils import _model_forced_float32

        if _model_forced_float32(getattr(self, "model", None)):
            if hasattr(self, "args") and self.args is not None:
                if self.args.fp16 or self.args.bf16:
                    print(
                        "Unsloth: Switching to float32 training since model cannot work with float16"
                    )
                    self.args.fp16 = False
                    self.args.bf16 = False
                    if hasattr(self.args, "bf16_full_eval"):
                        self.args.bf16_full_eval = False
                    if hasattr(self.args, "fp16_full_eval"):
                        self.args.fp16_full_eval = False

        if os.environ.get("UNSLOTH_LOG_MFU", "0") == "1":
            try:
                from ..utils.mfu import add_mfu_callback
                add_mfu_callback(self)
            except Exception as exc:
                print(f"Unsloth: could not enable MFU logging ({exc}).")

    @wraps(_original_train)
    def _patched_train(self, *args, **kwargs):
        _check_live_placement(self)
        return _original_train(self, *args, **kwargs)

    SentenceTransformerTrainer.__init__ = _patched_init
    SentenceTransformerTrainer.train = _patched_train
    SentenceTransformerTrainer._unsloth_auto_compile_patched = True
    from ._sentence_transformer_prefetch import patch_train_dataloader

    patch_train_dataloader(SentenceTransformerTrainer)


def _takes_state_of(module, fresh):
    """Has weights, and they are all that can differ from `fresh`."""
    shapes, settings = (
        [{k: v.shape for k, v in m.state_dict().items()} for m in (module, fresh)],
        [getattr(m, "get_config_dict", dict)() for m in (module, fresh)],
    )
    return bool(shapes[0]) and shapes[0] == shapes[1] and settings[0] == settings[1]


def _patch_st_trainer_load_from_checkpoint():
    try:
        from sentence_transformers import SentenceTransformerTrainer
    except ImportError:
        return
    if getattr(SentenceTransformerTrainer, "_unsloth_load_from_checkpoint_patched", False):
        return
    if not hasattr(SentenceTransformerTrainer, "_load_from_checkpoint"):
        return

    _original = SentenceTransformerTrainer._load_from_checkpoint

    def _unsloth_load_from_checkpoint(self, checkpoint_path):
        try:
            from peft import PeftModel, load_peft_weights, set_peft_model_state_dict
        except ImportError:
            return _original(self, checkpoint_path)

        try:
            mod0 = self.model[0]
        except (IndexError, TypeError):
            return _original(self, checkpoint_path)

        if isinstance(getattr(type(mod0), "auto_model", None), property):
            inner = getattr(mod0, "model", None)
        else:
            inner = getattr(mod0, "auto_model", None)
        inner = getattr(inner, "_orig_mod", inner)

        if not isinstance(inner, PeftModel):
            return _original(self, checkpoint_path)
        if not getattr(mod0, "_unsloth_st_managed", False):
            return _original(self, checkpoint_path)

        if not any(
            os.path.isfile(os.path.join(checkpoint_path, fn))
            for fn in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            return _original(self, checkpoint_path)

        adapter_name = getattr(inner, "active_adapter", None)
        if adapter_name is None and callable(getattr(inner, "active_adapters", None)):
            adapter_name = inner.active_adapters()
        if isinstance(adapter_name, (list, tuple, set)):
            if len(adapter_name) != 1:
                raise RuntimeError("Unsloth: Cannot resume multiple active PEFT adapters.")
            adapter_name = next(iter(adapter_name))
        adapter_name = adapter_name or "default"
        if adapter_name not in getattr(inner, "peft_config", {}):
            raise RuntimeError(f"Unsloth: PEFT adapter {adapter_name!r} is not loaded.")

        load_result = set_peft_model_state_dict(
            inner, load_peft_weights(checkpoint_path), adapter_name = adapter_name
        )
        unexpected = getattr(load_result, "unexpected_keys", []) or []
        missing = [
            x
            for x in (getattr(load_result, "missing_keys", []) or [])
            if f".{adapter_name}." in x or x.endswith(f".{adapter_name}")
        ]
        if unexpected or missing:
            raise RuntimeError(
                "Unsloth: PEFT checkpoint does not match the active adapter "
                f"(missing={missing[:8]}, unexpected={unexpected[:8]})."
            )

        modules_json = os.path.join(checkpoint_path, "modules.json")
        if not os.path.isfile(modules_json):
            raise RuntimeError("Unsloth: PEFT checkpoint is missing modules.json.")
        try:
            with open(modules_json, "r", encoding = "utf-8") as f:
                module_configs = json.load(f)
        except Exception as e:
            raise RuntimeError("Unsloth: Cannot parse checkpoint modules.json.") from e

        root = os.path.abspath(os.fspath(checkpoint_path))
        restored = set()
        for entry in module_configs:
            idx = int(entry.get("idx", -1))
            if idx == 0:
                continue
            if idx < 0 or idx >= len(self.model):
                raise RuntimeError(f"Unsloth: Bad module index in modules.json: {idx}.")
            module = self.model[idx]
            module_cls = type(module)
            saved_type = entry.get("type", "")
            if saved_type and not saved_type.endswith(f".{module_cls.__name__}"):
                raise RuntimeError(f"Unsloth: Checkpoint module {idx} type mismatch.")
            module_path = entry.get("path")
            module_dir = os.path.abspath(os.path.join(root, os.fspath(module_path or "")))
            try:
                inside_root = os.path.commonpath([root, module_dir]) == root
            except ValueError:
                inside_root = False
            if not module_path or not inside_root or not os.path.isdir(module_dir):
                raise RuntimeError(f"Unsloth: Bad checkpoint module path for index {idx}.")
            if not hasattr(module_cls, "load"):
                raise RuntimeError(f"Unsloth: Module {idx} cannot be reloaded.")
            # load() reads the checkpoint's configs, and some versions import dotted paths out of them.
            FastSentenceTransformer._check_module_config_class_refs(
                module_dir,
                saved_type or module_cls.__name__,
                root,
                # The consent the model was loaded with, not False, which would block resuming such models
                getattr(self.model, "_unsloth_trust_remote_code", False),
                module_cls,
            )
            fresh = module_cls.load(module_dir)
            if not isinstance(fresh, module_cls):
                raise RuntimeError(f"Unsloth: Module {idx} reload returned wrong type.")
            # A second train() keeps its optimizer, which holds the parameters of the module that is there.
            if _takes_state_of(module, fresh):
                module.load_state_dict(fresh.state_dict())
                restored.add(idx)
                continue
            # Parameterless modules (Pooling, Normalize) make next(module.parameters()) raise StopIteration.
            try:
                fresh.to(self.model.device)
            except AttributeError:
                pass
            self.model[idx] = fresh
            restored.add(idx)
        missing_idx = sorted(set(range(1, len(self.model))) - restored)
        if missing_idx:
            raise RuntimeError(
                f"Unsloth: Checkpoint modules.json is incomplete (missing idx={missing_idx[:8]})."
            )

    SentenceTransformerTrainer._load_from_checkpoint = _unsloth_load_from_checkpoint
    SentenceTransformerTrainer._unsloth_load_from_checkpoint_patched = True


def _patch_pooling_float16_accumulation():
    """Pool float16 embeddings in float32: float16 sums pass 65504, go inf, then NaN in Normalize."""
    try:
        from sentence_transformers.models import Pooling
    except Exception:
        return
    if getattr(Pooling, "_unsloth_float16_pooling", False):
        return
    _original_forward = Pooling.forward

    def forward(self, features, *args, **kwargs):
        # encode() hands over a BatchEncoding (a UserDict, not a dict), so test for the mapping API.
        token_embeddings = (
            features.get("token_embeddings", None) if hasattr(features, "get") else None
        )
        if not (torch.is_tensor(token_embeddings) and token_embeddings.dtype == torch.float16):
            return _original_forward(self, features, *args, **kwargs)
        features["token_embeddings"] = token_embeddings.float()
        try:
            return _original_forward(self, features, *args, **kwargs)
        finally:
            features["token_embeddings"] = token_embeddings

    forward.__wrapped__ = _original_forward
    Pooling.forward = forward
    Pooling._unsloth_float16_pooling = True


def _patch_dense_input_dtype():
    """Cast Dense input to weight dtype: F.linear rejects float32 input on float16 weights."""
    try:
        from sentence_transformers.models import Dense
    except Exception:
        return
    if getattr(Dense, "_unsloth_input_dtype", False):
        return
    _original_forward = Dense.forward

    def forward(self, features, *args, **kwargs):
        key = getattr(self, "module_input_name", "sentence_embedding")
        weight = getattr(getattr(self, "linear", None), "weight", None)
        x = features.get(key, None) if hasattr(features, "get") else None
        if not (
            torch.is_tensor(x)
            and torch.is_tensor(weight)
            and x.is_floating_point()
            and x.dtype != weight.dtype
            and not torch.is_autocast_enabled(x.device.type)
        ):
            return _original_forward(self, features, *args, **kwargs)
        features[key] = x.to(weight.dtype)
        try:
            return _original_forward(self, features, *args, **kwargs)
        finally:
            if getattr(self, "module_output_name", key) != key:
                features[key] = x

    forward.__wrapped__ = _original_forward
    Dense.forward = forward
    Dense._unsloth_input_dtype = True


def _has_torchao_weights(model):
    # A plain loop: every encode() asks, and parameters() takes six times as long.
    modules = [model]
    for module in modules:
        if module is None:
            continue
        if module._parameters:
            for param in module._parameters.values():
                if type(param) is not torch.nn.Parameter and type(param).__module__.startswith(
                    "torchao."
                ):
                    return True
        if module._modules:
            modules.extend(module._modules.values())
    return False


def _patch_moves_of_torchao_models():
    """encode() before sentence-transformers 6.2 moves the model in inference mode, where torch cannot swap torchao tensors."""
    from sentence_transformers import SentenceTransformer

    if getattr(SentenceTransformer.to, "_unsloth_leaves_inference_mode", False):
        return
    original = SentenceTransformer.to

    @functools.wraps(original)
    def to(self, *args, **kwargs):
        if torch.is_inference_mode_enabled() and _has_torchao_weights(self):
            with torch.inference_mode(False):
                return original(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    to._unsloth_leaves_inference_mode = True
    SentenceTransformer.to = to


def _apply_sentence_transformers_patches():
    _patch_sentence_transformer_trainer()
    _patch_st_trainer_load_from_checkpoint()
    _patch_pooling_float16_accumulation()
    _patch_dense_input_dtype()
    _patch_moves_of_torchao_models()


class _PatchAfterImportLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        # Resource / is_package lookups made while the package's __init__ runs.
        if name == "_loader":  # copy / pickle build the object without __init__
            raise AttributeError(name)
        return getattr(self._loader, name)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        module.__loader__ = self._loader
        if getattr(module, "__spec__", None) is not None:
            module.__spec__.loader = self._loader
        try:
            _apply_sentence_transformers_patches()
        except Exception as error:
            # A failed patch must not make `import sentence_transformers` itself fail.
            logging.getLogger(__name__).warning(
                f"Unsloth: could not patch sentence_transformers: {error}"
            )


class _SentenceTransformersFinder(importlib.abc.MetaPathFinder):
    # Found by marker, not isinstance: a re-executed module defines a new class.
    _unsloth_st_finder = True

    def __init__(self):
        self._busy = threading.local()

    def find_spec(
        self,
        fullname,
        path,
        target = None,
    ):
        if fullname != "sentence_transformers" or fullname in sys.modules:
            return None
        # Another finder that also walks sys.meta_path would otherwise call back into this one forever.
        if getattr(self._busy, "active", False):
            return None
        self._busy.active = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception:
                    continue
                if spec is None:
                    continue
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _PatchAfterImportLoader(spec.loader)
                return spec
            return None
        finally:
            self._busy.active = False


# sentence_transformers is heavy and only embedding fine-tuning needs it: patch on first import.
if "sentence_transformers" in sys.modules:
    _apply_sentence_transformers_patches()
elif not any(getattr(f, "_unsloth_st_finder", False) for f in sys.meta_path):
    sys.meta_path.insert(0, _SentenceTransformersFinder())
