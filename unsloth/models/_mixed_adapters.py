# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Mixed-adapter batches skip compiled blocks and recorded graphs: they ignore hooks added later."""

import contextlib
import functools
import os
import threading
import weakref

import torch

__all__ = ["patch_peft_mixed_batches"]

# A mixed decode step costs PEFT's per-row routing in every LoRA layer, a split one a fast step per adapter.
# Every split step reads the whole model, so a large one wins with fewer adapters: (adapters, new tokens for each).
SMALL_MODEL, LARGE_MODEL, LARGE_BYTES = (8, 4), (4, 8), 3e9
# A LoRA on fewer layers costs a mixed batch less, but a split step still reads the whole model.
LAYER_SHARE, WEIGHT_SHARE = 0.5, 0.7
# Our default LoRA has 0.51 of Qwen3.5's layers, and splitting took up to 1.37 times as long there.
# Not its MoE: PEFT refuses a mixed batch with a LoRA on fused experts, so there only splitting works.
HYBRID_LAYER_SHARE, HYBRID_TYPES = 0.6, ("qwen3_5", "qwen3_5_text")
STATS = {"split": 0, "mixed": 0}
_ROW_INPUTS = ("input_ids", "inputs", "attention_mask", "token_type_ids")
_OTHER_INPUTS = ("generation_config", "tokenizer", "logits_to_keep", "num_logits_to_keep")
# Settings whose output or stopping looks at the whole batch.
_WHOLE_BATCH = (
    "output_scores", "output_logits", "output_attentions", "output_hidden_states", "return_dict_in_generate",
    "synced_gpus", "prompt_lookup_num_tokens", "assistant_early_exit", "use_mtp", "token_healing", "max_time",
    "stop_strings",
)  # fmt: skip
_PEFT_REFUSALS = ("Length of `adapter_names`", "does not support mixed adapter batches")
_LOCKS, _NEW_LOCK = weakref.WeakKeyDictionary(), threading.Lock()


def _switching(tuner):
    """One call at a time switches a model's adapters, else two overlapping ones put back each other's."""
    with _NEW_LOCK:
        return _LOCKS.setdefault(tuner, threading.RLock())


def _uncompiled():
    try:
        from unsloth_zoo.temporary_patches import utils
    except ImportError:
        return contextlib.nullcontext()
    scope = getattr(utils, "uncompiled_in_this_thread", None) or getattr(
        utils, "unsloth_eager_decode", contextlib.nullcontext
    )
    return scope()


def _check_rows(module, args, kwargs):
    module._check_forward_args(*args, **kwargs)


@contextlib.contextmanager
def _mixed_batch(model, hooks, names):
    from peft.tuners.lora import LoraLayer

    from ._block_compile import graphs_quiet
    from ._decode_graphs import eager_scope

    stock = hasattr(torch.compiler, "set_stance")
    checks, active = [], []
    hooks.__enter__()
    try:
        for module in model.modules():
            if isinstance(module, LoraLayer):
                # unsloth_zoo drops PEFT's name-count check: too few names would leave rows with no adapter.
                checks.append(module.register_forward_pre_hook(_check_rows, with_kwargs = True))
                # The fused LoRA kernels leave a layer with several active adapters to PEFT's forward.
                active.append((module, module._active_adapter))
                module._active_adapter = ["__base__", *names]
        with (
            eager_scope(),
            graphs_quiet(stock = True) if stock else contextlib.nullcontext(),
            _uncompiled(),
        ):
            yield
    finally:
        for module, adapter in active:
            module._active_adapter = adapter
        for check in checks:
            check.remove()
        # PEFT removes its hooks only on exit; after an error they would route every later batch.
        hooks.__exit__(None, None, None)


@contextlib.contextmanager
def _one_mixed_batch(model, hooks, names):
    with _switching(model), _mixed_batch(model, hooks, names):
        yield


def _settings(kwargs, model, name):
    configs = (kwargs.get("generation_config"), getattr(model, "generation_config", None))
    return [kwargs.get(name), *(getattr(config, name, None) for config in configs)]


def _most_adapters(model, layers, ids, args, kwargs):
    """How many calls are still faster than one mixed batch, measured with 1 to 8 adapters."""
    from ._decode_promote import _live_swap
    from ._lora_fold_generate import requested_new_tokens

    if any(type(base).__name__ == "Linear8bitLt" for base in layers):
        return 0  # an LLM.int8 step costs more than the routing
    weights = [next(base.parameters(recurse = False), None) for base in layers]
    weights = [weight for weight in weights if weight is not None]
    if (
        ids.device.type != "cuda"
        or torch.version.hip is not None  # not timed on a Radeon yet
        or _live_swap(model) is not None  # each call would bring the layers in again
        or any(weight.device.type != "cuda" for weight in weights)
    ):
        return 1
    large = sum(weight.nbytes for weight in weights) > LARGE_BYTES
    most, tokens_each = LARGE_MODEL if large else SMALL_MODEL
    return max(1, min(most, requested_new_tokens(model, args, kwargs) // tokens_each))


def _language_layers(model):
    """The text decoder's blocks, never a vision or audio tower's."""
    for _ in range(8):
        children = model._modules
        if isinstance(children.get("layers"), torch.nn.ModuleList):
            return children["layers"]
        paths = ("model", "base_model", "transformer", "language_model", "text_model")
        model = next((children[path] for path in paths if children.get(path) is not None), None)
        if model is None:
            break
    return ()


def _routed_lora(model):
    """Whether LoRA sits on MoE experts. They see tokens, not rows, so PEFT refuses a mixed batch there."""
    from peft.tuners.lora import LoraLayer
    return any(
        isinstance(module, LoraLayer)
        # Fused experts are wrapped parameters; others are layers in a list of experts.
        and (type(module).__name__ == "ParamWrapper" or "experts" in name.split("."))
        for name, module in model.named_modules()
    )


def _covers_the_model(model, names):
    """Whether these adapters have LoRA on nearly all linear layers of the language model, as when timed."""
    from peft.tuners.lora import LoraLayer

    def weights(module):
        if isinstance(module, torch.nn.Linear):
            return module.in_features * module.out_features  # a 4-bit weight has another shape
        return sum(weight.numel() for weight in module.parameters(False) if weight.dim() > 1)

    names, layers, layers_with, size, size_with = names - {"__base__"}, 0, 0, 0, 0
    todo = list(_language_layers(model))
    while todo:
        module = todo.pop()
        if isinstance(module, LoraLayer):
            base = module.get_base_layer()
            share = sum(name in module.lora_A for name in names) / len(names)
            layers, layers_with = layers + 1, layers_with + share
            size, size_with = size + weights(base), size_with + share * weights(base)
        else:
            layers += isinstance(module, torch.nn.Linear)
            size += weights(module)
            todo.extend(module.children())
    config = getattr(model.config, "text_config", None) or model.config
    hybrid = getattr(config, "model_type", None) in HYBRID_TYPES
    least = HYBRID_LAYER_SHARE if hybrid else LAYER_SHARE
    return layers_with >= least * layers > 0 and size_with >= WEIGHT_SHARE * size


def _rows_per_adapter(
    model,
    args,
    kwargs,
    only_if_faster = True,
):
    """{adapter: its rows} if one generate() per adapter gives what the mixed batch would, else None."""
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import GenerationConfig

    names = kwargs["adapter_names"]
    ids = args[0] if args else kwargs.get("input_ids", kwargs.get("inputs"))
    if (
        os.environ.get("UNSLOTH_SPLIT_ADAPTER_ROWS", "1") == "0"
        or model.training  # PEFT refuses it
        or len(args) > 1
        or not isinstance(model, PeftModel)
        or not isinstance(names, (list, tuple))
        or not isinstance(ids, torch.Tensor)
        or ids.dim() != 2
        or len(names) != len(ids)
        or getattr(model.config, "is_encoder_decoder", False)
        or (torch.distributed.is_available() and torch.distributed.is_initialized())
    ):
        return None
    settings = GenerationConfig().to_dict()
    for name, value in kwargs.items():
        if value is None or name in ("adapter_names", *_OTHER_INPUTS):
            continue
        if name in _ROW_INPUTS:
            if not isinstance(value, torch.Tensor) or len(value) != len(ids):
                return None
        elif name not in settings:
            return None
    if any(value for name in _WHOLE_BATCH for value in _settings(kwargs, model, name)):
        return None

    rows = {}
    for row, name in enumerate(names):
        rows.setdefault(name, []).append(row)
    for name in rows.keys() - {"__base__"}:
        config = model.peft_config.get(name)
        kind = getattr(config, "peft_type", None)
        if getattr(kind, "value", kind) != "LORA" or getattr(
            config, "alora_invocation_tokens", None
        ):
            return None
    layers = []
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            # Merged or disabled layers: PEFT decides what such a call means.
            if not isinstance(module, LoraLayer) or module.merged or module.disable_adapters:
                return None
            if "__base__" in module.active_adapters:
                return None  # called from inside a mixed batch, whose hooks would route these rows
            layers.append(module.get_base_layer())
    if not only_if_faster or _routed_lora(model):
        return rows
    if len(rows) > _most_adapters(model, layers, ids, args, kwargs):
        return None
    return rows if len(rows) == 1 or _covers_the_model(model, set(rows)) else None


@contextlib.contextmanager
def _adapters_restored(model):
    """set_adapter() and disable_adapter() also change requires_grad."""
    active = model.active_adapter
    flags = [(weight, weight.requires_grad) for weight in model.parameters()]
    states = [
        (module, name, module.__dict__[name])
        for module in model.modules()
        for name in ("active_adapter", "_active_adapter", "_disable_adapters")
        if name in module.__dict__
    ]
    try:
        yield
    finally:
        model.set_adapter(active)
        for module, name, value in states:
            setattr(module, name, value)
        for weight, flag in flags:
            if weight.requires_grad != flag:
                weight.requires_grad_(flag)


def _filler(model, kwargs):
    """What transformers writes behind a row that ended before the longest one."""
    from ._utils import _own_pad_token_id

    def setting(name, sources = 3):
        value = next((v for v in _settings(kwargs, model, name)[:sources] if v is not None), None)
        return value[0] if isinstance(value, (list, tuple)) else value

    pad, eos = setting("pad_token_id", 2), setting("eos_token_id")
    if "pad_token_id" in kwargs:  # an explicit None asks for the first eos
        pad = kwargs["pad_token_id"]
    elif pad is None:
        if "generate" in vars(model.get_base_model()):  # Unsloth's, which picks its own
            own = getattr(model.config, "eos_token_id", None)
            pad = _own_pad_token_id(model, own[0] if isinstance(own, (list, tuple)) else own)
        pad = setting("pad_token_id") if pad is None else pad
    pad = eos if pad is None else pad
    beams = setting("num_beams") or 1
    return (pad or eos) if beams > 1 else pad  # beam search takes pad 0 for none


def _generate_split(generate, model, rows, args, kwargs):
    kwargs = {name: value for name, value in kwargs.items() if name != "adapter_names"}
    if args:
        kwargs["input_ids"] = args[0]
    if len(rows) == 1:
        order = None
    else:
        order = [row for group in rows.values() for row in group]
    outputs = []
    with _adapters_restored(model):
        for name, group in rows.items():
            mine = dict(kwargs)
            if order is not None:
                for key in _ROW_INPUTS:
                    if mine.get(key) is not None:
                        mine[key] = mine[key][torch.tensor(group, device = mine[key].device)]
            if name == "__base__":
                with model.disable_adapter():
                    outputs.append(generate(model, **mine))
            else:
                model.set_adapter(name)
                outputs.append(generate(model, **mine))
    if order is None:
        return outputs[0]
    # num_return_sequences: each row answers `per_row` times, side by side.
    per_row = outputs[0].shape[0] // len(next(iter(rows.values())))
    longest = max(output.shape[1] for output in outputs)
    if any(output.shape[1] != longest for output in outputs):
        pad = _filler(model, kwargs)
        outputs = [
            torch.nn.functional.pad(output, (0, longest - output.shape[1]), value = pad)
            for output in outputs
        ]
    joined = torch.cat(outputs)
    back = torch.tensor(order, device = joined.device).argsort()
    return joined.unflatten(0, (-1, per_row))[back].flatten(0, 1)


def _random_states():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    return torch.get_rng_state(), cuda


def _set_random_states(cpu, cuda):
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _generate_per_adapter(generate):
    """generate(adapter_names = [...]): one fast call per adapter where that gives the same rows sooner."""

    @functools.wraps(generate)
    def wrapped(self, *args, **kwargs):
        if kwargs.get("adapter_names") is None:
            return generate(self, *args, **kwargs)
        with _switching(self.base_model):
            rows = _rows_per_adapter(self, args, kwargs)
            STATS["mixed" if rows is None else "split"] += 1
            if rows is None:
                random = _random_states()
                try:
                    return generate(self, *args, **kwargs)
                except ValueError as error:
                    # Some shared experts and routers see tokens instead of rows too: only a forward finds out.
                    if not any(text in str(error) for text in _PEFT_REFUSALS):
                        raise
                    # Older transformers keep a static cache, and fail on one that only some layers began.
                    vars(self.get_base_model()).pop("_cache", None)
                    rows = _rows_per_adapter(self, args, kwargs, only_if_faster = False)
                    if rows is None:
                        raise
                _set_random_states(
                    *random
                )  # one-token prompts are refused only after the first sample
                STATS["split"] += 1
            return _generate_split(generate, self, rows, args, kwargs)

    return wrapped


def patch_peft_mixed_batches():
    from peft.tuners.lora import LoraModel

    original = getattr(LoraModel, "_enable_peft_forward_hooks", None)
    if original is None or getattr(original, "_unsloth_mixed_batches", False):
        return

    @functools.wraps(original)
    def enable_hooks(self, *args, **kwargs):
        hooks = original(self, *args, **kwargs)
        names = kwargs.get("adapter_names")
        return hooks if names is None else _one_mixed_batch(self, hooks, names)

    enable_hooks._unsloth_mixed_batches = True
    LoraModel._enable_peft_forward_hooks = enable_hooks

    import peft

    for cls in (peft.PeftModel, peft.PeftModelForCausalLM):
        cls.generate = _generate_per_adapter(cls.generate)
