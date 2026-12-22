# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Optimizer state bytes per weight for the memory planners (optimizers/auto_fit.py, models/fsdp2_perf.py), for
the optimizers whose state is not torch AdamW's two moments in the weight's dtype."""

import importlib
import importlib.util
import os
import sys

import torch

__all__ = [
    "resolve_optim_name",
    "bnb_layout",
    "torchao_layout_name",
    "state_bytes_fn",
    "total_state_bytes",
    "muon_workspace_bytes",
]


def _sibling(name):
    """unsloth.optimizers.<name>, or the file beside this one when this module was loaded by path (tests)."""
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    key = f"_unsloth_state_size_{name}"
    module = sys.modules.get(key)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            key, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    return module


# torchao low-bit AdamW, per moment: (block elements, code bytes per element, float32 code-map entries), as built by
# (torchao.optim.adam._AdamBase._new_buffer).
_TORCHAO = {
    "adamw_torch_8bit": (256, 1.0, 256),
    "adamw_torch_4bit": (128, 0.5, 16),
    "adamw_torch_fp8": (256, 1.0, 0),
}
# Unlike bitsandbytes under the Trainer, torchao quantizes embeddings like any weight (no 32-bit override).
_TORCHAO_CLASSES = {
    "Adam8bit": "adamw_torch_8bit",
    "AdamW8bit": "adamw_torch_8bit",
    "Adam4bit": "adamw_torch_4bit",
    "AdamW4bit": "adamw_torch_4bit",
    "AdamFp8": "adamw_torch_fp8",
    "AdamWFp8": "adamw_torch_fp8",
}


def torchao_layout_name(optimizer_cls):
    module = str(getattr(optimizer_cls, "__module__", "") or "")
    # torchao < 0.11 shipped them under torchao.prototype.low_bit_optim.
    if not module.startswith(("torchao.optim", "torchao.prototype.low_bit_optim")):
        return None
    return _TORCHAO_CLASSES.get(getattr(optimizer_cls, "__name__", ""))


_TORCHAO_MIN = 4096
# optim = "adamw_4bit_unsloth" (optimizers/adamw_4bit.py): packed 4-bit m and v codes plus a float32 scale per 128
# elements each, and v's float32 column scale; others keep float32 moments.
_4BIT_BLOCK = 128
_4BIT_MIN = 4096

# nn.Embedding keeps float32 states under 8-bit (the Trainer's 32-bit override), except where Unsloth's own 8-bit
# AdamW steps it (own_8bit.embedding_state_8bit).
_BNB_FAMILIES = (("ademamix", 3), ("lion", 1), ("rmsprop", 1), ("adam", 2))
_BNB_BLOCK = 256
_BNB_MIN_8BIT = 4096
_BNB_PAGED_MIN = 100_000
_BNB_ADEMAMIX_FLAT_DEVICES = ("cuda", "xpu")


def bnb_layout(label):
    label = str(getattr(label, "value", label) or "").strip().lower()
    if any(
        other in label for other in ("galore", "apollo", "lomo", "torch_8bit", "torch_4bit", "4bit")
    ):
        return None
    eight = "8bit" in label or "8_bit" in label
    for family, states in _BNB_FAMILIES:
        if family not in label:
            continue
        marked = eight or "32bit" in label or "paged" in label or "bnb" in label
        # The Trainer builds Lion / AdEMAMix from bitsandbytes only.
        if marked or family in ("ademamix", "lion"):
            return states, eight, "paged" in label
        return None
    return None


def _bnb_embedding_ids(
    model,
    own_adam = False,
    device = None,
):
    """ids of the nn.Embedding weights whose state stays float32. own_adam: unpaged 8-bit Adam / AdamW."""
    if model is None:
        return set()
    # Only GPU init loads own_8bit. By name: fsdp2_perf loads this file by path.
    own = sys.modules.get("unsloth.optimizers.own_8bit") if own_adam else None
    return {
        id(m.weight)
        for m in model.modules()
        if isinstance(m, torch.nn.Embedding)
        and (
            own is None
            or type(m).__name__ == "StableEmbedding"
            or not own.plans_embedding_state_8bit(m.weight, device)
        )
    }


def resolve_optim_name(args):
    """TrainingArguments.optim, with the placeholder + optim_args marker optims (muon, adamw_4bit_unsloth) by name."""
    optim = getattr(args, "optim", "") or ""
    name = str(getattr(optim, "value", optim)).strip().lower()
    if _sibling("muon").is_muon_marked(args):
        return "muon"
    if _sibling("adamw_4bit").is_adamw_4bit_marked(args):
        return "adamw_4bit_unsloth"
    return name


def _parsed_optim_args(module, args):
    try:
        return (
            module._parse_optim_args(getattr(args, "optim_args", None)) if args is not None else {}
        )
    except ValueError:
        return {}  # the Trainer raises on it when it builds the optimizer


def _adamw_4bit_options(
    args,
    model,
    options,
    kwargs_built = False,
):
    """(min_4bit_numel, embedding numels, their state bits): optim_args, then explicit optimizer kwargs.
    kwargs_built (a class from optimizer_cls_and_kwargs): only the Trainer's optim name path matches embeddings,
    so they keep 4-bit state unless the kwargs ask otherwise."""
    module = _sibling("adamw_4bit")
    settings = {**_parsed_optim_args(module, args), **(options or {})}
    explicit = (
        settings.get("embedding_32bit", False) or settings.get("embedding_bits", None) is not None
    )
    try:
        bits = module.resolve_embedding_bits(
            settings.get("embedding_32bit", False), settings.get("embedding_bits", None)
        )
    except ValueError:
        bits = 32  # the optimizer raises on it when it is built
    if (
        kwargs_built
        and not explicit
        and settings.get("embedding_numels") is None
        and not settings.get("token_row_ids")
    ):
        bits = 4
    embeddings = set()
    if bits != 4 and settings.get("embedding_numels") is not None:
        embeddings = set(settings["embedding_numels"])
    elif bits != 4 and model is not None:
        # AdamW4bitFromTrainer matches input / output embeddings by element count.
        embeddings = set(module.embedding_numels(model))
    rows = _adamw_4bit_token_rows(model, settings, kwargs_built, bits)
    # As the optimizer: the CPU default reads the trained tensors' device; use_cpu fixes it before they move.
    if (
        bits == 8
        and not explicit
        and (embeddings or rows)
        and model is not None
        and (not torch.cuda.is_available() or getattr(args, "use_cpu", False))
    ):
        params = [p for p in model.parameters() if p.numel() in embeddings or id(p) in rows]
        if params and module.cpu_keeps_4bit(params):
            bits, embeddings = 4, set()
    return int(settings.get("min_4bit_numel", _4BIT_MIN)), embeddings, bits


def _adamw_4bit_token_rows(model, options, kwargs_built, bits):
    """ids of the PEFT token rows and input embedding factors AdamW4bitFromTrainer may give the embedding state bits."""
    if bits == 4:
        return set()
    if kwargs_built:
        return set((options or {}).get("token_row_ids") or ())
    return (
        set(_sibling("adamw_4bit")._token_row_ids(model, options)) if model is not None else set()
    )


def _muon_adamw_ids(model, options):
    """Weights UnslothMuon routes to AdamW: explicit adamw_param_ids (a custom optimizer's kwargs), else the
    model's embeddings / lm_head (get_muon_cls_and_kwargs)."""
    if options and "adamw_param_ids" in options:
        return set(options["adamw_param_ids"] or ())
    return set(_sibling("muon").adamw_param_ids_for(model)) if model is not None else set()


def _rank_rows(rows, world):
    """Dim-0 rows of each FSDP2 shard (torch.chunk: equal shards, then a short or empty tail)."""
    chunk = -(-rows // world)
    return {max(0, min(chunk, rows - r * chunk)) for r in range(world)}


def state_bytes_fn(
    name,
    model = None,
    args = None,
    world = 1,
    options = None,
    paged_on_host = False,
    sharded = False,
    device = None,
):
    """A function p -> optimizer state bytes for weight p, or None for optimizers priced elsewhere.
    options: explicit optimizer kwargs (Trainer optimizer_cls_and_kwargs). world > 1: the layout follows each
    rank's FSDP2 dim-0 shard, charged as the costliest rank's shard times world."""
    name = str(getattr(name, "value", name) or "").strip().lower()
    kwargs_built = options is not None
    options = options or {}
    layout = bnb_layout(name) if name not in _TORCHAO else None
    if layout is not None:
        states, eight, paged = layout
        # Base bitsandbytes classes (optimizer_cls_and_kwargs) take the precision and paging as kwargs;
        # AdamW8bit and friends only accept optim_bits = 32 "for compatibility" and stay 8-bit.
        if not eight and "32bit" not in name and options.get("optim_bits") == 8:
            eight = True
        paged = paged or bool(options.get("is_paged", False))
        min_8bit = int(options.get("min_8bit_size", _BNB_MIN_8BIT))
        own_adam = states == 2 and not paged and not options.get("skip_zeros", False)
        embeddings = _bnb_embedding_ids(model, own_adam, device) if eight else set()

        # As fsdp2_bnb_optim does: ragged AdEMAMix 8-bit shards stay float32 where absmax1 is flat (CUDA, XPU).
        ragged_fp32 = "ademamix" in name and (sharded or world > 1)
        flat_type = None if device is None else torch.device(device).type

        def per_shard(p, shape, n):
            # Precision follows the full weight (fsdp2_bnb_optim picks it on the full size), bytes the shard.
            quantized = eight and id(p) not in embeddings and p.numel() >= min_8bit
            if (
                quantized
                and ragged_fp32
                and n % _BNB_BLOCK
                and (flat_type or p.device.type) in _BNB_ADEMAMIX_FLAT_DEVICES
            ):
                quantized = False
            scales = states * (-(-n // _BNB_BLOCK)) * 4 if quantized else 0
            if paged and paged_on_host and n >= _BNB_PAGED_MIN:
                return scales  # absmax stays on the device
            return states * n * (1 if quantized else 4) + scales

    elif name in _TORCHAO:
        block, code_bytes, qmap = _TORCHAO[name]
        block = int(options.get("block_size", block))

        def per_shard(p, shape, n):
            if n >= _TORCHAO_MIN and n % block == 0:
                return int(2 * (n * code_bytes + (n // block) * 4 + qmap * 4))
            return 2 * n * p.element_size()

    elif name == "adamw_4bit_unsloth":
        min_numel, embeddings, embedding_bits = _adamw_4bit_options(
            args, model, options, kwargs_built
        )

        row_ids = _adamw_4bit_token_rows(
            model,
            {**_parsed_optim_args(_sibling("adamw_4bit"), args), **(options or {})},
            kwargs_built,
            embedding_bits,
        )

        def per_shard(p, shape, n):
            # As AdamW4bit._bits: only token rows that would take 4-bit move to the embedding bits.
            embedding = p.numel() in embeddings or (
                id(p) in row_ids and p.numel() >= min_numel and n % _4BIT_BLOCK == 0
            )
            if embedding and embedding_bits == 8:
                # uint8 m and v, a float32 absmax per 256 each, two 256-entry float32 maps
                return 2 * n + 2 * (-(n // -_BNB_BLOCK)) * 4 + 2 * 256 * 4
            # As AdamW4bit._bits: the full weight's size picks 4-bit, the local shard's must fit whole blocks.
            if not embedding and p.numel() >= min_numel and n % _4BIT_BLOCK == 0:
                cols = shape[-1] if len(shape) >= 2 and shape[-1] % _4BIT_BLOCK == 0 else 0
                return n + 2 * (n // _4BIT_BLOCK) * 4 + cols * 4
            return 8 * n

    elif name == "muon":
        # UnslothMuon: one momentum buffer in the gradient's dtype for 2-D / 3-D hidden weights; embeddings,
        # lm_head, norms and biases take AdamW (two moments in the weight's dtype).
        adamw_ids = _muon_adamw_ids(model, options)
        muon = _sibling("muon")
        explicit = options.get(
            "momentum_8bit", _parsed_optim_args(muon, args).get("momentum_8bit", None)
        )
        if explicit is None and kwargs_built:
            explicit = False  # kwargs-built optimizer without the flag: class default
        eight_bit = muon.resolve_momentum_8bit(args, model, explicit, sharded = sharded or world > 1)
        floor = muon._muon_8bit_min_numel() if eight_bit else 0
        off = ("0", "false", "no", "off")
        owner_2d = os.environ.get(muon._ROW_SHARD_ENV, "1").strip().lower() not in off
        rounding = (
            os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1").strip().lower() not in off
        )

        def sharded_q8(p, shape):
            # Mirrors muon._q8_eligible for DTensors: stochastically rounded bf16 shards, and 2-D weights without
            # the owner gather or with rows not whole 256-value blocks, keep full momentum.
            if rounding and p.dtype == torch.bfloat16 and p.requires_grad:
                return False
            if muon._is_dtensor(p) and muon._row_sharded(p, p, p) is None:
                return False  # placed other than Shard(0) (a custom shard_placement_fn)
            return len(shape) != 2 or (owner_2d and shape[-1] % 256 == 0)

        def per_shard(p, shape, n):
            if p.ndim in (2, 3) and id(p) not in adamw_ids:
                q8 = (world == 1 and not sharded) or sharded_q8(p, shape)
                if eight_bit and p.numel() >= floor and q8:
                    matrices = shape[0] if len(shape) == 3 else 1
                    per = n // max(1, matrices)
                    return n + 4 * matrices * (-(-per // 256))
                return n * p.element_size()
            return 2 * n * p.element_size()

    else:
        return None
    world = max(1, int(world))

    def state_bytes(p):
        shape = tuple(p.shape)
        if world == 1 or not shape:
            return per_shard(p, shape, p.numel())
        rest = p.numel() // shape[0] if shape[0] else 0
        return world * max(
            per_shard(p, (rows,) + shape[1:], rows * rest) for rows in _rank_rows(shape[0], world)
        )

    return state_bytes


def total_state_bytes(
    name,
    params,
    model = None,
    args = None,
    world = 1,
    options = None,
    paged_on_host = False,
):
    fn = state_bytes_fn(name, model, args, world, options, paged_on_host)
    if fn is None:
        return None
    return int(sum(fn(p) for p in params))


def muon_workspace_bytes(
    params,
    model = None,
    args = None,
    options = None,
    world = 1,
):
    """Peak UnslothMuon step workspace: the larger of the AdamW group's foreach temporary and one Newton-Schulz
    stack (matrices of one shape, at most _MAX_STACK_BYTES of stack dtype: the stack, normalized and next
    iterates and two Gram matrices per matrix in the NS dtype). world > 1 (FSDP2 row shards): per rank, and the
    2-D weights are priced by the owner-gather rounds (gathered rows, the next round in flight, Newton-Schulz on
    the owner and the reply buffers) instead; expert stacks step on each rank's own experts."""
    M = _sibling("muon")
    settings = {**_parsed_optim_args(M, args), **(options or {})}
    adamw_ids = _muon_adamw_ids(model, options)
    world = max(1, int(world))
    counts = {}
    # The AdamW-routed weights step through torch's foreach AdamW (CUDA): one moment-sized temporary over them.
    adamw_temp = (
        sum(
            p.numel() * p.element_size()
            for p in params
            if p.ndim not in (2, 3) or id(p) in adamw_ids
        )
        // world
    )
    owned = []
    owner_gather = world > 1 and M._owner_gather_on()
    for p in params:
        if p.ndim in (2, 3) and id(p) not in adamw_ids:
            if owner_gather and p.ndim == 2:
                owned.append(p)
                continue
            device = _step_device(p) if world > 1 else p.device
            dtype = M._ns_dtype(device, settings.get("ns_dtype"))
            key = (tuple(p.shape[-2:]), dtype)
            experts = 1 if p.ndim == 2 else -(-p.shape[0] // world)
            counts[key] = counts.get(key, 0) + experts
    peak = adamw_temp
    local = M.local_stacks_peak_bytes(counts)
    if owned:
        grad_dtypes = {p.dtype for p in owned}
        kwargs = dict(
            ns_dtype = settings.get("ns_dtype"),
            grad_dtype = max(grad_dtypes, key = lambda d: torch.empty((), dtype = d).element_size()),
            nesterov = settings.get("nesterov", True),
            batched = settings.get("batched", True),
        )
        shapes, device = [tuple(p.shape) for p in owned], _step_device(owned[0])
        peak = max(peak, M.owner_gather_peak_bytes(shapes, world, device, **kwargs))
        # The local expert stacks step while the last owner reply is still allocated.
        tail = M.owner_gather_peak_bytes(shapes, world, device, reply_tail = True, **kwargs)
        if local and tail and not settings.get("distributed_ns", False):
            local += tail
    return max(peak, local)


def _step_device(p):
    """The device the step runs on: a meta / host-offloaded weight steps on the current accelerator when there is one."""
    device = p.device
    if device.type in ("meta", "cpu") and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device
