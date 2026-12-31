# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""DDP defaults for Unsloth trainers; under reentrant checkpointing find_unused_parameters=True crashes."""

import functools
import os

import torch

__all__ = [
    "unsloth_default_ddp_find_unused_parameters",
    "install_unsloth_ddp_comm_defaults",
    "install_ddp_skip_anchor",
    "install_layer_skip_scaler_guard",
]

_AUTO_FLAG = "_unsloth_auto_ddp_find_unused_parameters"
_LORA_PARAM_MARKERS = (".lora_A.", ".lora_B.", ".lora_magnitude_vector.")
# Modules a step can skip, or read by weight in fused loss/embedding code, bypassing LoRA.
_SKIPPABLE_NAME_MARKERS = (
    "expert",
    "vision",
    "visual",
    "audio",
    "image",
    "projector",
    "mtp",
    "lm_head",
    "embed",
    # Decoder-only Bart / ProphetNet models keep their cross-attention without running it.
    "encoder_attn",
    "cross_attn",
)
# PEFT's SEQ_CLS modules_to_save default; PEFT >= 0.22 adds DistilBERT's pre_classifier.
_CLASSIFIER_HEADS = ("score", "classifier", "pre_classifier")
_SUBMODEL_CONFIG_KEYS = ("vision_config", "audio_config", "vision_tower", "speech_config")
_MOE_CONFIG_KEYS = (
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "moe_num_experts",
    "num_experts_per_tok",
)


def _is_distributed():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size() > 1
    except Exception:
        pass
    try:
        return int(os.environ.get("WORLD_SIZE", "1")) > 1
    except ValueError:
        return False


def _configs(config):
    seen = []
    stack = [config]
    while stack:
        c = stack.pop()
        if c is None or any(c is s for s in seen):
            continue
        seen.append(c)
        # encoder / decoder: composite configs (SpeechEncoderDecoder, VisionEncoderDecoder).
        for key in ("text_config", "language_config", "llm_config", "encoder", "decoder"):
            value = getattr(c, key, None)
            if value is not None and not isinstance(
                value, (str, bool, int, float, list, tuple, dict)
            ):
                stack.append(value)
    return seen


def _config_may_skip(config):
    for c in _configs(config):
        for key in _SUBMODEL_CONFIG_KEYS:
            if getattr(c, key, None) is not None:
                return True
        for key in _MOE_CONFIG_KEYS:
            value = getattr(c, key, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return True
    return _config_skips_layers(config)


def _config_skips_layers(config):
    for c in _configs(config):
        if getattr(c, "add_cross_attention", False) and not getattr(c, "is_encoder_decoder", False):
            return True
        if getattr(c, "cross_attention_layers", None):
            return True
        for key, value in getattr(c, "__dict__", {}).items():
            if (
                "layerdrop" in key
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                return True
    return False


def _gradient_checkpointing_on(args, model):
    """Checks args and model: Trainer turns checkpointing on only in train()."""
    if getattr(args, "gradient_checkpointing", False):
        return True
    try:
        return any(getattr(m, "gradient_checkpointing", False) for m in model.modules())
    except Exception:
        return True


def _trainable_lora_config(model):
    """Config of the active adapter owning every trainable LoRA tensor; a frozen extra (DPO "ref") does not count."""
    peft_config = getattr(model, "peft_config", None)
    if not isinstance(peft_config, dict) or not peft_config:
        return None
    if len(peft_config) == 1:
        return next(iter(peft_config.values()))
    owners = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            for marker in _LORA_PARAM_MARKERS:
                if marker in name:
                    owners.add(name.split(marker, 1)[1].split(".", 1)[0])
    active = getattr(model, "active_adapter", None)
    if isinstance(active, (list, tuple)):
        active = active[0] if len(active) == 1 else None
    if owners != {active}:
        return None
    return peft_config.get(active)


def _token_row_ids(base):
    """Active adapter's token rows: PEFT adds them on every forward, even without those tokens."""
    try:
        from peft.utils.other import TrainableTokensWrapper
    except ImportError:
        return set()

    ids = set()
    for module in (base.get_input_embeddings(), base.get_output_embeddings()):
        if not isinstance(module, TrainableTokensWrapper) or module.disable_adapters:
            continue
        rows = module.token_adapter
        active = rows.active_adapters
        if not (rows.disable_adapters or rows.merged) and len(active) == 1:
            if active == module.active_adapters:
                ids.add(id(rows.trainable_tokens_delta[active[0]]))
    return ids


def _lora_uses_every_trainable_param(model):
    """True only when we can show that each forward runs every trainable tensor."""
    from transformers import PreTrainedModel

    if isinstance(model, PreTrainedModel):
        # transformers already decides for these (False under gradient checkpointing).
        return False
    cfg = _trainable_lora_config(model)
    if cfg is None:
        return False
    if (
        str(getattr(getattr(cfg, "peft_type", None), "value", getattr(cfg, "peft_type", "")))
        != "LORA"
    ):
        return False
    base = getattr(model, "get_base_model", lambda: None)()
    classifier = type(base).__name__.endswith("ForSequenceClassification")
    if getattr(cfg, "target_parameters", None):
        return False
    config = getattr(base, "config", None) or getattr(model, "config", None)
    # Decoder-only causal LMs only: encoder-decoder and speech models can leave adapters idle.
    if getattr(config, "is_encoder_decoder", False) or not (
        classifier or type(base).__name__.endswith(("ForCausalLM", "LMHeadModel"))
    ):
        return False
    if _config_may_skip(config):
        return False
    # The output head under any name (output, output_layer, embed_out): fused losses read its weight.
    head_params = _module_param_ids(base, "get_output_embeddings")
    embedding_copies = _modules_to_save_copy_ids(
        base, ("get_input_embeddings", "get_output_embeddings")
    )
    if getattr(cfg, "trainable_token_indices", None):
        token_rows = _token_row_ids(base)
        if not token_rows:
            return False
        embedding_copies |= token_rows
    norm_copies = _norm_copy_ids(base)
    n_trainable = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        n_trainable += 1
        if id(param) in embedding_copies:
            continue
        if id(param) in head_params:
            return False
        used = id(param) in norm_copies or any(m in name for m in _LORA_PARAM_MARKERS)
        if not used and not (
            classifier
            and ".modules_to_save." in name
            and any(f".{h}.modules_to_save." in f".{name}" for h in _CLASSIFIER_HEADS)
        ):
            return False
        lowered = name.lower()
        if any(m in lowered for m in _SKIPPABLE_NAME_MARKERS):
            return False
    return n_trainable > 0


def _module_param_ids(base, getter):
    try:
        module = getattr(base, getter)()
        return {id(p) for p in module.parameters()} if module is not None else set()
    except Exception:
        return set()


def _modules_to_save_copy_ids(base, getters):
    ids = set()
    for getter in getters:
        try:
            module = getattr(base, getter)()
        except Exception:
            continue
        ids |= _copy_ids(module)
    return ids


def _copy_ids(module):
    copies = getattr(module, "modules_to_save", None)
    if not isinstance(copies, torch.nn.ModuleDict):
        return set()
    return {id(p) for copy in copies.values() for p in copy.parameters()}


def _norm_copy_ids(base):
    """Trained norms that every step runs: those of the decoder layers and around them."""
    ids, reused = set(), ()
    for name, module in base.named_modules():
        if getattr(module, "is_kv_shared_layer", False) is True:
            # Older transformers versions keep the unused K / V norms of a layer that reuses an earlier one's.
            reused += (f"{name}.k_norm", f"{name}.v_norm")
        # A second index is a list inside a layer (experts, branches), which a step may skip.
        if (
            "Norm" in type(getattr(module, "original_module", None)).__name__
            and sum(part.isdigit() for part in name.split(".")) < 2
            and name not in reused
        ):
            ids |= _copy_ids(module)
    return ids


# Towers a text-only batch never runs.
_TOWER_NAME_MARKERS = ("vision", "visual", "audio", "image", "projector")
# vision.py forces these back to reentrant checkpointing, where True fails ("marked ready twice").
_REENTRANT_VLM_MODEL_TYPES = ("gemma3n", "gemma4")


def _unwrapped_models(model):
    out = []
    while model is not None and not any(model is m for m in out):
        out.append(model)
        model = getattr(model, "module", None)
    if out:
        get_base = getattr(out[-1], "get_base_model", None)
        if callable(get_base):
            base = get_base()
            if base is not None and not any(base is m for m in out):
                out.append(base)
    return out


def _checkpoint_forced_non_reentrant():
    # vision.py's DDP wrapper (marked _unsloth_original) forces every checkpoint call non-reentrant.
    try:
        import torch.utils.checkpoint as torch_checkpoint
    except Exception:
        return False
    return getattr(torch_checkpoint.checkpoint, "_unsloth_original", None) is not None


def _vlm_tower_needs_unused_search(args, model):
    """Trainable tower a text-only batch skips, under ``_unsloth_vlm_gc_non_reentrant``."""
    models = _unwrapped_models(model)
    if not any(getattr(m, "_unsloth_vlm_gc_non_reentrant", False) is True for m in models):
        return False
    kwargs = getattr(args, "gradient_checkpointing_kwargs", None) or {}
    # Unsloth's generated configs pin use_reentrant = True; under the DDP wrapper that pin is not what runs.
    if (
        isinstance(kwargs, dict)
        and kwargs.get("use_reentrant") is True
        and not _checkpoint_forced_non_reentrant()
    ):
        return False
    config = getattr(models[-1], "config", None)
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if any(t in model_type for t in _REENTRANT_VLM_MODEL_TYPES):
        return False
    if not any(
        getattr(c, key, None) is not None for c in _configs(config) for key in _SUBMODEL_CONFIG_KEYS
    ):
        return False
    return any(
        p.requires_grad and any(m in name.lower() for m in _TOWER_NAME_MARKERS)
        for name, p in model.named_parameters()
    )


def _reentrant_vlm_text_lora(model):
    """Dense Gemma 4 text LoRA needs find_unused_parameters=False: True crashes under reentrant checkpointing."""
    from transformers import PreTrainedModel

    if isinstance(model, PreTrainedModel):
        return False
    models = _unwrapped_models(model)
    config = getattr(models[-1], "config", None)
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if not model_type.startswith("gemma4"):
        return False
    cfg = _trainable_lora_config(model)
    if cfg is None:
        return False
    if (
        str(getattr(getattr(cfg, "peft_type", None), "value", getattr(cfg, "peft_type", "")))
        != "LORA"
    ):
        return False
    for attr in ("modules_to_save", "target_parameters", "trainable_token_indices"):
        if getattr(cfg, attr, None):
            return False
    for c in _configs(config):
        if getattr(c, "enable_moe_block", False) is True:
            return False
        for key in _MOE_CONFIG_KEYS:
            value = getattr(c, key, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return False
    towers_synced = os.environ.get("UNSLOTH_DDP_TOWER_SYNC", "1") != "0"
    n_trainable = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not any(m in name for m in _LORA_PARAM_MARKERS):
            return False
        lowered = name.lower()
        if towers_synced and any(m in lowered for m in _TOWER_NAME_MARKERS):
            continue
        n_trainable += 1
        if any(m in lowered for m in _SKIPPABLE_NAME_MARKERS):
            return False
    return n_trainable > 0


def unsloth_default_ddp_find_unused_parameters(args, model):
    """Set args.ddp_find_unused_parameters under DDP with checkpointing when the user left it None; return it."""
    if args is None or not hasattr(args, "ddp_find_unused_parameters"):
        return None
    auto = getattr(args, _AUTO_FLAG, None)
    if isinstance(auto, tuple):
        # Reused args object: our earlier value is not a user choice, but a value set since then wins.
        if args.ddp_find_unused_parameters is auto[0]:
            args.ddp_find_unused_parameters = None
        object.__setattr__(args, _AUTO_FLAG, None)
    if args.ddp_find_unused_parameters is not None:
        return args.ddp_find_unused_parameters
    if os.environ.get("UNSLOTH_DDP_FIND_UNUSED_PARAMETERS_AUTO", "1") == "0":
        return None
    if not _is_distributed():
        return None
    try:
        gc_on = _gradient_checkpointing_on(args, model)
        safe = gc_on and (
            _lora_uses_every_trainable_param(model) or _reentrant_vlm_text_lora(model)
        )
        tower = gc_on and not safe and _vlm_tower_needs_unused_search(args, model)
    except Exception:
        safe = tower = False
    if safe or tower:
        args.ddp_find_unused_parameters = not safe
        object.__setattr__(args, _AUTO_FLAG, (not safe,))
    return args.ddp_find_unused_parameters


_COMM_HOOKS = ("bf16", "fp16")
_COMM_PRINTED = set()


def _note(key, message):
    if key not in _COMM_PRINTED:
        _COMM_PRINTED.add(key)
        print(message)


def _plain_ddp(accelerator):
    """True when accelerate would wrap the model in torch DDP (not FSDP / DeepSpeed / Megatron / XLA)."""
    distributed_type = str(getattr(getattr(accelerator, "distributed_type", None), "value", ""))
    if not distributed_type.startswith("MULTI_"):
        return False
    state = getattr(accelerator, "state", None)
    for plugin in ("fsdp_plugin", "deepspeed_plugin", "megatron_lm_plugin"):
        if (
            getattr(state, plugin, None) is not None
            or getattr(accelerator, plugin, None) is not None
        ):
            return False
    return True


def _is_full_finetune(model):
    if model is None or getattr(model, "peft_config", None) is not None:
        return False
    return any(p.requires_grad for p in model.parameters())


# r = 16 on Qwen3-30B-A3B's experts is 2.4 GiB of gradients. Smaller LoRAs keep torch's default.
_LARGE_LORA_GRAD_BYTES = 1 << 30
_LAYOUT_MARKS = ("_unsloth_tp", "_unsloth_pp", "_unsloth_ep", "_unsloth_fsdp2_native")


def _cut_by_a_layout(model):
    return any(vars(m).get(mark) for m in model.modules() for mark in _LAYOUT_MARKS)


def _has_large_lora(model):
    if getattr(model, "peft_config", None) is None or _cut_by_a_layout(model):
        return False
    skipped = set(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or ())
    size = sum(
        p.numel() * p.element_size()
        for name, p in model.named_parameters()
        if p.requires_grad and name not in skipped
    )
    return size >= _LARGE_LORA_GRAD_BYTES


def _tower_params(model):
    config = getattr(_unwrapped_models(model)[-1], "config", None)
    if not any(
        getattr(c, key, None) is not None for c in _configs(config) for key in _SUBMODEL_CONFIG_KEYS
    ):
        return [], []
    names, params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad and any(m in name.lower() for m in _TOWER_NAME_MARKERS):
            names.append(name)
            params.append(p)
    return names, params


# Only pick the experts of a token (DeepSeek-V4.1, NemoChonk, Trinity), so they never get a gradient.
_ROUTER_BIASES = (".e_score_correction_bias", ".e_score_correction_bias_vl", ".expert_bias")


def _token_selector_params(model):
    """Weights without a gradient: top-k indexers, router biases, unused K / V of layers that reuse an earlier one's."""
    skipped = tuple(
        f"{name}.{part}."
        for name, module in model.named_modules()
        if getattr(module, "is_kv_shared_layer", False) is True
        for part in ("k_proj", "v_proj", "k_norm", "v_norm")
    )
    named = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad
        and (".indexer." in name or name.endswith(_ROUTER_BIASES) or name.startswith(skipped))
    ]
    return [name for name, _ in named], [p for _, p in named]


def _only_towers_train(model):
    """Then a batch without a picture or sound reaches no weight of DDP: even its unused-parameter search hangs."""
    towers, _ = _tower_params(model)
    if not towers:
        return False
    skipped = {*towers, *_token_selector_params(model)[0]}
    skipped.update(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or ())
    return all(n in skipped for n, p in model.named_parameters() if p.requires_grad)


_DDP_PLACEHOLDER = "_unsloth_ddp_placeholder"


def _host_weights(model):
    """Trainable weights and buffers in host RAM beside a GPU model (Qwen4's n-gram table): DDP refuses the mix."""
    if {p.device.type for p in model.parameters()} - {"meta"} in (set(), {"cpu"}):
        return [], []
    named = [(n, p) for n, p in model.named_parameters() if p.device.type == "cpu"]
    named = [(n, p) for n, p in named if p.requires_grad]
    buffers = [n for n, b in model.named_buffers() if b.device.type == "cpu"]
    return named, buffers


def _exclude_towers_from_ddp(model, towers = True):
    """Reentrant checkpointing rules out unused-parameter search, so skipped towers and indexers stay out of DDP."""
    names, params, n_towers = [], [], 0
    if towers and os.environ.get("UNSLOTH_DDP_TOWER_SYNC", "1") != "0":
        names, params = _tower_params(model)
        selector_names, selector_params = _token_selector_params(model)
        n_towers = len(params)
        names, params = names + selector_names, params + selector_params
    host, host_buffers = _host_weights(model)
    known = set(names)
    host = [(n, p) for n, p in host if n not in known]
    names = names + [n for n, _ in host] + host_buffers
    params = params + [p for _, p in host]
    if not names:
        return False
    from torch.nn.parallel import DistributedDataParallel

    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    seen = set(ignored)
    added = [n for n in names if n not in seen]
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored + added)
    vars(model).setdefault("_unsloth_ddp_excluded_names", set()).update(added)
    if not params:
        return True
    model._unsloth_ddp_tower_params = params
    seen.update(added)
    if not any(p.requires_grad and n not in seen for n, p in model.named_parameters()):
        # DDP refuses a model with nothing to reduce; this unused weight never starts a reduction.
        model.register_parameter(
            _DDP_PLACEHOLDER, torch.nn.Parameter(torch.zeros(1, device = params[0].device))
        )
    if n_towers:
        _note(
            "tower",
            f"Unsloth: DDP averages {n_towers} vision / audio tower weights itself "
            "(a text-only batch leaves them unused).",
        )
    return True


def _restore_trainable_ddp_params(model):
    vars(model).pop("_unsloth_ddp_tower_params", None)
    ours = vars(model).get("_unsloth_ddp_excluded_names")
    if not ours:
        return
    ignored = getattr(model, "_ddp_params_and_buffers_to_ignore", None) or ()
    if not ours.issubset(ignored):
        ours.clear()
        return
    active = {n: p for n, p in model.named_parameters() if p.requires_grad and n in ours}
    if not active:
        return
    ours.difference_update(active)
    drop, kept = set(active), []
    for n in ignored:
        if n in drop:
            drop.remove(n)  # once: a second entry is the user's
        else:
            kept.append(n)
    model._ddp_params_and_buffers_to_ignore = kept
    for n in set(active).difference(kept):
        if hasattr(active[n], "_ddp_ignored"):
            del active[n]._ddp_ignored


def _exclude_frozen_from_ddp(model):
    """DDP broadcast buckets every param (2nd copy, OOM on T4); skip frozen LoRA (no gradient)."""
    if os.environ.get("UNSLOTH_DDP_SYNC_FROZEN", "0") == "1":
        return 0
    if getattr(model, "peft_config", None) is None:
        return 0
    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    seen = set(ignored)
    added = [
        name for name, p in model.named_parameters() if not p.requires_grad and name not in seen
    ]
    if not added:
        return 0
    from torch.nn.parallel import DistributedDataParallel

    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored + added)
    vars(model).setdefault("_unsloth_ddp_excluded_names", set()).update(added)
    return len(added)


def _no_dynamo_ddp_graph_split():
    """DDP graph split breaks non-reentrant recompute; UNSLOTH_DDP_GRAPH_SPLIT=1 keeps it."""
    if os.environ.get("UNSLOTH_DDP_GRAPH_SPLIT", "0") == "1":
        return False
    try:
        import torch._dynamo
    except Exception:
        return False
    config = torch._dynamo.config
    if getattr(config, "optimize_ddp", False) in (False, "no_optimization"):
        return False
    config.optimize_ddp = False
    _note(
        "graph_split",
        "Unsloth: torch.compile does not split graphs at DDP buckets (gradient checkpointing).",
    )
    return True


DDP_SKIP_ANCHOR_STATS = {"installed": 0, "anchored": 0}


def _reaches_any(tensor, wanted):
    """Breadth first, so a normal step stops at the last layer's adapter."""
    from collections import deque

    if id(tensor) in wanted:
        return True
    fn = tensor.grad_fn
    if fn is None:
        return False
    seen = {fn}
    queue = deque((fn,))
    while queue:
        node = queue.popleft()
        variable = getattr(node, "variable", None)
        if variable is not None and id(variable) in wanted:
            return True
        for nxt, _ in node.next_functions:
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


class _UndefinedGradAnchor(torch.autograd.Function):
    """Backward returns None: DDP's hook fires but grad stays None, so AdamW does not step the anchor."""

    @staticmethod
    def forward(ctx, anchor):
        return anchor.new_zeros(())

    @staticmethod
    def backward(ctx, grad):
        return None


def install_ddp_skip_anchor(model):
    """A loss reaching no reduced parameter never finalizes DDP's reducer, so tie an exact zero to one."""
    if os.environ.get("UNSLOTH_DDP_SKIP_ANCHOR", "1") == "0" or model is None:
        return False
    if getattr(model, "_unsloth_ddp_skip_anchor", None) is not None:
        return False
    try:
        if not _config_skips_layers(getattr(model, "config", None)):
            return False
    except Exception:
        return False
    from torch.nn.parallel import DistributedDataParallel

    active = getattr(DistributedDataParallel, "_get_active_ddp_module", None)
    if active is None:
        return False

    def _anchor_hook(module, args, output):
        if not module.training or not torch.is_grad_enabled() or torch.compiler.is_compiling():
            return output
        ddp = active()
        if (
            ddp is None
            or ddp.module is not module
            or not getattr(ddp, "find_unused_parameters", False)
            or getattr(ddp, "static_graph", False)
        ):
            return output
        params = ddp.__dict__.get("_unsloth_skip_anchor_params")
        if params is None:
            ignored = set(getattr(ddp, "parameters_to_ignore", None) or ())
            params = [
                p for n, p in module.named_parameters() if p.requires_grad and n not in ignored
            ]
            params = (params[0], frozenset(id(p) for p in params)) if params else ()
            ddp.__dict__["_unsloth_skip_anchor_params"] = params
        if not params:
            return output
        anchor, wanted = params
        for key in ("loss", "logits"):
            try:
                value = output[key] if isinstance(output, dict) else getattr(output, key, None)
            except (KeyError, IndexError, TypeError):
                value = None
            if not torch.is_tensor(value) or not value.is_floating_point():
                continue
            if _reaches_any(value, wanted):
                return output
            output[key] = value + _UndefinedGradAnchor.apply(anchor).to(value.dtype)
            DDP_SKIP_ANCHOR_STATS["anchored"] += 1
            return output
        return output

    model._unsloth_ddp_skip_anchor = model.register_forward_hook(_anchor_hook)
    DDP_SKIP_ANCHOR_STATS["installed"] += 1
    return True


LAYER_SKIP_SCALER_STATS = {"installed": 0, "empty_steps": 0}


def install_layer_skip_scaler_guard(trainer):
    """float16: GradScaler asserts when no parameter got a gradient (layers skipped); record a finite inf check."""
    if os.environ.get("UNSLOTH_LAYER_SKIP_SCALER_GUARD", "1") == "0":
        return False
    scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
    unscale_grads = getattr(scaler, "_unscale_grads_", None)
    if not callable(unscale_grads):
        return False
    if getattr(unscale_grads, "_unsloth_layer_skip_guard", False):
        return True
    try:
        if not _config_skips_layers(getattr(getattr(trainer, "model", None), "config", None)):
            return False
    except Exception:
        return False

    def _unscale_grads_(optimizer, inv_scale, found_inf, allow_fp16):
        per_device = unscale_grads(optimizer, inv_scale, found_inf, allow_fp16)
        if isinstance(per_device, dict) and not per_device and torch.is_tensor(found_inf):
            per_device[found_inf.device] = found_inf
            LAYER_SKIP_SCALER_STATS["empty_steps"] += 1
        return per_device

    _unscale_grads_._unsloth_layer_skip_guard = True
    scaler._unscale_grads_ = _unscale_grads_
    LAYER_SKIP_SCALER_STATS["installed"] += 1
    return True


def _over_ranks(tensor, group, op):
    """NCCL carries no CPU tensors: a weight in host RAM, or its gradient, goes over the GPU in slices."""
    import torch.distributed as dist
    if tensor.device.type == "cpu" and "gloo" != str(dist.get_backend(group)).lower():
        # Absolute: _cpu_init.py loads this file by its path (its processes talk over gloo).
        from unsloth.models.tp_native import _collective
        _collective(tensor, group, op)
    else:
        op(tensor)


def _all_reduce_tower_grads(params, group = None):
    """Average like DDP: a weight no rank used keeps grad = None; ranks that did not use it contribute zeros."""
    import torch
    import torch.distributed as dist

    world = dist.get_world_size(group)
    used = torch.tensor(
        [p.grad is not None for p in params], dtype = torch.int32, device = params[0].device
    )
    _over_ranks(used, group, lambda t: dist.all_reduce(t, group = group))
    buckets, size = [[]], 0
    for p, u in zip(params, used.tolist()):
        if not u:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        last = buckets[-1][-1] if buckets[-1] else p.grad
        if size > (1 << 26) or last.dtype != p.grad.dtype or last.device != p.grad.device:
            buckets.append([])
            size = 0
        buckets[-1].append(p.grad)
        size += p.grad.numel()
    for grads in buckets:
        if not grads:
            continue
        flat = torch._utils._flatten_dense_tensors(grads)
        flat.div_(world)  # before the sum, like DDP: fp16 tower grads would overflow summed first
        _over_ranks(flat, group, lambda t: dist.all_reduce(t, group = group))
        for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s)
    _TOWER_SYNC_COUNT[0] += 1


_TOWER_SYNC_COUNT = [0]


def _broadcast_tower_params(params, group = None):
    """DDP broadcasts the parameters it owns from rank 0 at construction; the excluded towers need the same."""
    import torch.distributed as dist

    src = dist.get_global_rank(group, 0) if group is not None else 0
    for p in params:
        _over_ranks(p.data, group, lambda t: dist.broadcast(t, src = src, group = group))


def _install_tower_grad_sync(accelerator, ddp_model):
    # Kept on the wrapper: a later Trainer replaces the model's list.
    params = ddp_model._unsloth_ddp_tower_params = ddp_model.module._unsloth_ddp_tower_params
    _broadcast_tower_params(params, ddp_model.process_group)
    wrapped = getattr(accelerator, "_unsloth_tower_ddp", None)
    if wrapped is None:
        wrapped = accelerator._unsloth_tower_ddp = []
    wrapped.append(ddp_model)
    backward = accelerator.backward
    if getattr(backward, "_unsloth_tower_sync", False):
        return

    def _backward_tower_sync(*args, **kwargs):
        out = backward(*args, **kwargs)
        for m in accelerator._unsloth_tower_ddp:
            # Inside no_sync (gradient accumulation) DDP defers its all-reduce; so do the towers.
            if getattr(m, "require_backward_grad_sync", False):
                _all_reduce_tower_grads(m._unsloth_ddp_tower_params, m.process_group)
        return out

    _backward_tower_sync._unsloth_tower_sync = True
    _backward_tower_sync.__wrapped__ = backward
    accelerator.backward = _backward_tower_sync


_LAZY_KWARG = "lazy_bucket_allocation"
_LAZY_HANDLER_CLASSES = {}


def _ddp_has_lazy_buckets():
    """None when this torch's DDP takes lazy_bucket_allocation (torch >= 2.15), else why not."""
    import inspect

    try:
        parameters = inspect.signature(
            torch.nn.parallel.DistributedDataParallel.__init__
        ).parameters
    except (TypeError, ValueError):
        return "torch DDP signature unavailable"
    if _LAZY_KWARG not in parameters:
        return f"torch {torch.__version__} DDP has no {_LAZY_KWARG} (torch >= 2.15)"
    return None


def _ddp_lazy_buckets_reason(
    full_finetune = True,
    grad_accum = 1,
    grpo_peft = False,
):
    """Why DDP must not get lazy_bucket_allocation = True, or None when it should."""
    mode = os.environ.get("UNSLOTH_DDP_LAZY_BUCKETS", "").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return "off"
    if mode not in ("1", "true", "on", "yes"):
        if not full_finetune:
            # GRPO scores through the unwrapped model and averages gradients itself.
            # With expert LoRA the unused reducer buckets can span several GiB.
            return None if grpo_peft and _ddp_has_lazy_buckets() is None else "off"
        try:
            grad_accum = int(grad_accum or 1)
        except (TypeError, ValueError):
            grad_accum = 1
        if grad_accum < 2:
            # One micro-batch: the bucket-view gradients are the buckets, nothing to free.
            return "off"
        if os.environ.get("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "1") == "0":
            return "off"
        # Unsupported torch is silent by default; a forced =1 says why it did not apply.
        return "off" if _ddp_has_lazy_buckets() is not None else None
    return _ddp_has_lazy_buckets()


def _grad_accum_steps(trainer, accelerator):
    for source in (getattr(trainer, "args", None), accelerator):
        value = getattr(source, "gradient_accumulation_steps", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 1


def _handler_sets_lazy_buckets(handler):
    """A user's own handler class that names lazy_bucket_allocation keeps its value; UNSLOTH_DDP_LAZY_BUCKETS=1 wins."""
    from accelerate.utils import DistributedDataParallelKwargs

    if os.environ.get("UNSLOTH_DDP_LAZY_BUCKETS", "").strip().lower() in ("1", "true", "on", "yes"):
        return False
    return _LAZY_KWARG in handler.to_kwargs() or (
        _LAZY_KWARG in type(handler).__dataclass_fields__
        and _LAZY_KWARG not in DistributedDataParallelKwargs.__dataclass_fields__
    )


def _lazy_buckets_handler(handler):
    """accelerate's DDP kwargs dataclass has no lazy_bucket_allocation field, so a to_kwargs subclass adds it."""
    from accelerate.utils import DistributedDataParallelKwargs

    if not isinstance(handler, DistributedDataParallelKwargs):
        return handler
    if _LAZY_KWARG in getattr(type(handler), "__dataclass_fields__", {}):
        setattr(handler, _LAZY_KWARG, True)
        return handler
    cls = type(handler)
    if getattr(cls, "_unsloth_lazy_buckets", False):
        return handler
    subclass = _LAZY_HANDLER_CLASSES.get(cls)
    if subclass is None:

        def to_kwargs(self):
            kwargs = super(subclass, self).to_kwargs()
            kwargs[_LAZY_KWARG] = True
            return kwargs

        subclass = type(
            cls.__name__,
            (cls,),
            {"to_kwargs": to_kwargs, "_unsloth_lazy_buckets": True, "__module__": cls.__module__},
        )
        _LAZY_HANDLER_CLASSES[cls] = subclass
    handler.__class__ = subclass
    return handler


def _prepare_ddp_handler(
    accelerator,
    model,
    grad_accum = 1,
    grpo_peft = False,
):
    from accelerate.utils import DDPCommunicationHookType, DistributedDataParallelKwargs

    handler = accelerator.ddp_handler
    if handler is None:
        handler = DistributedDataParallelKwargs()
    if not isinstance(handler, DistributedDataParallelKwargs):
        return
    _restore_trainable_ddp_params(model)
    _exclude_towers_from_ddp(
        model, towers = not handler.find_unused_parameters or _only_towers_train(model)
    )
    _exclude_frozen_from_ddp(model)
    _no_dynamo_ddp_graph_split()
    changed = False
    # Full finetuning and large LoRAs: gradients become bucket views, one copy instead of two.
    if (
        os.environ.get("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "1") != "0"
        and not handler.gradient_as_bucket_view
    ):
        what = None
        if _is_full_finetune(model):
            what = "full finetuning"
        elif not grpo_peft and _has_large_lora(model):
            what = "large LoRA"
        if what is not None:
            handler.gradient_as_bucket_view = True
            changed = True
            _note("view", f"Unsloth: DDP gradient_as_bucket_view = True ({what}).")
    # Opt-in: rounds gradients before the average.
    hook = os.environ.get("UNSLOTH_DDP_COMM_HOOK", "").strip().lower()
    if hook in _COMM_HOOKS and handler.comm_hook == DDPCommunicationHookType.NO:
        handler.comm_hook = (
            DDPCommunicationHookType.BF16 if hook == "bf16" else DDPCommunicationHookType.FP16
        )
        changed = True
        _note("hook", f"Unsloth: DDP gradient all-reduce in {hook} (UNSLOTH_DDP_COMM_HOOK={hook}).")
    elif hook and hook not in _COMM_HOOKS and hook not in ("0", "none", "off"):
        _note("hook_bad", f"Unsloth: UNSLOTH_DDP_COMM_HOOK={hook} ignored (use bf16 or fp16).")
    # torch >= 2.15: lazy buckets are freed after backward, not held beside the next micro-batch's gradients.
    lazy = _ddp_lazy_buckets_reason(_is_full_finetune(model), grad_accum, grpo_peft)
    if lazy is None and _handler_sets_lazy_buckets(handler):
        lazy = "off"
    if lazy is None:
        handler = _lazy_buckets_handler(handler)
        changed = True
        _note(
            "lazy",
            f"Unsloth: DDP lazy_bucket_allocation = True (gradient accumulation {grad_accum}; "
            "UNSLOTH_DDP_LAZY_BUCKETS=0 to disable).",
        )
    elif lazy != "off":
        _note("lazy_bad", f"Unsloth: DDP lazy_bucket_allocation = False ({lazy}).")
    if changed:
        accelerator.ddp_handler = handler


def _undo_evaluation_prepare(trainer):
    """evaluate() before the first train() leaves the bare model marked as prepared (compiled, with torch_compile).
    accelerate then never puts it in DDP, and each rank trains on its own gradients."""
    from torch.nn.parallel import DistributedDataParallel

    accelerator, model = trainer.accelerator, trainer.model
    wrapped = trainer.model_wrapped
    if (
        not _plain_ddp(accelerator)
        or isinstance(getattr(wrapped, "_orig_mod", wrapped), DistributedDataParallel)
        or (wrapped is model and not getattr(model, "_is_accelerate_prepared", False))
        # Layouts that do not use DDP.
        or getattr(trainer, "is_distributed_loading_by_transformers", False)
        or getattr(trainer, "is_tp_enabled", False)
        or len(set((getattr(model, "hf_device_map", None) or {}).values())) > 1
        or any(
            vars(m).get(mark)
            for m in model.modules()
            for mark in ("_unsloth_tp", "_unsloth_pp", "_unsloth_fsdp2_native")
        )
    ):
        return
    # Absolute: _cpu_init.py loads this file by its path.
    from unsloth._accelerate_amp_scope import _STASH, strip_accelerate_amp_forward

    # The prepare for training puts autocast on again.
    if strip_accelerate_amp_forward(model):
        del vars(model)[_STASH]
    model._is_accelerate_prepared = False
    models = accelerator._models
    models[:] = [m for m in models if m is not model and m is not wrapped]
    trainer.model_wrapped = model


def patch_trainer_evaluation_before_train(Trainer):
    """`_wrap_model` runs once at the start of train() with `model_wrapped`."""
    original = getattr(Trainer, "_wrap_model", None)
    if original is None or getattr(original, "_unsloth_evaluation_before_train", False):
        return

    @functools.wraps(original)
    def _wrap_model(
        self,
        model,
        training = True,
        *args,
        **kwargs,
    ):
        if training and model is getattr(self, "model_wrapped", None):
            _undo_evaluation_prepare(self)
            model = self.model_wrapped
        return original(self, model, training, *args, **kwargs)

    _wrap_model._unsloth_evaluation_before_train = True
    Trainer._wrap_model = _wrap_model


def install_unsloth_ddp_comm_defaults(trainer):
    """Wrap accelerator.prepare_model: transformers 4.x replaces ddp_handler in _wrap_model."""
    accelerator = getattr(trainer, "accelerator", None)
    try:
        if accelerator is None or not _plain_ddp(accelerator):
            return False
        prepare_model = accelerator.prepare_model
        if getattr(prepare_model, "_unsloth_ddp_comm_defaults", False):
            return True

        def _prepare_model_ddp_defaults(*args, **kwargs):
            model = args[0] if args else kwargs.get("model")
            # Native FSDP2 shards in Trainer.__init__; accelerate never builds DDP for it.
            if getattr(model, "_unsloth_fsdp2_native", False) is not True:
                try:
                    _prepare_ddp_handler(
                        accelerator,
                        model,
                        _grad_accum_steps(trainer, accelerator),
                        grpo_peft = getattr(model, "peft_config", None) is not None
                        and getattr(
                            getattr(trainer, "training_step", None),
                            "_unsloth_grpo_ddp_sync_wrapped",
                            False,
                        ),
                    )
                except Exception as e:
                    _note("err_pre", f"Unsloth: DDP defaults skipped ({e}).")
            try:
                out = prepare_model(*args, **kwargs)
            finally:
                getattr(model, "_parameters", {}).pop(_DDP_PLACEHOLDER, None)
            ddp = getattr(out, "_orig_mod", out)
            try:
                install_ddp_skip_anchor(getattr(ddp, "module", None))
            except Exception as e:
                _note("err_anchor", f"Unsloth: DDP layer-skip anchor skipped ({e}).")
            if (
                getattr(model, "_unsloth_ddp_tower_params", None)
                and getattr(ddp, "module", None) is model
            ):
                _install_tower_grad_sync(accelerator, ddp)
            return out

        _prepare_model_ddp_defaults._unsloth_ddp_comm_defaults = True
        _prepare_model_ddp_defaults.__wrapped__ = prepare_model
        accelerator.prepare_model = _prepare_model_ddp_defaults
        return True
    except Exception as e:
        _note("err", f"Unsloth: DDP defaults skipped ({e}).")
        return False
