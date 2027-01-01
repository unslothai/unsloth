# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import functools
import inspect
import os
import sys
import time

import torch

try:
    from ..out_of_memory import is_out_of_memory, out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def is_out_of_memory(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


__all__ = [
    "generate_with_decode_promote",
    "demote_for_training",
    "before_cache_growth",
    "layers_lifted",
    "cached_experts",
]

# Set by an out-of-memory generate after a promotion: promotion stays off for the process.
_DISABLED = [False]
# Promoting costs about one token's reads of the moved layers: shorter generates keep them on disk.
_MIN_NEW_TOKENS = 4
# Working-set floor in bytes (1.25 GiB).
_FLOOR_BYTES = 5 << 28
# Without a disk tier: giving host RAM layers back costs no copy, so an out-of-memory retry is cheap.
_HOST_FLOOR_BYTES = 1 << 29
_MARGIN = 1.10
# Samples are taken after each forward; the forward's own peak sits above them.
_STEP_PEAK = 1.25
_WS = "_unsloth_decode_working_set"
# On the swap: (working set, KV rows at the end) of the running generate, for before_cache_growth.
_CALL = "_unsloth_decode_call"
_PROMOTED = "_unsloth_decode_promoted"
_RETURN = "_unsloth_layers_return"
_BESIDE = "_unsloth_beside_expert_cache"
_NO_LOAN = "_unsloth_made_without_loan"
# A generate that stops earlier may not have recorded its graphs yet: its bytes plan nothing.
_BESIDE_FORWARDS = 16
_BESIDE_SPARE = 1 << 28
# Reading experts wastes ~40% of a small generate, so a return waits for this multiple of its cost.
_RETURN_PAYBACK = 5


def _enabled():
    return not _DISABLED[0] and os.environ.get(
        "UNSLOTH_DECODE_PROMOTE", "1"
    ).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _live_swap(model):
    """A trainer's re-plan may leave the inner model holding a removed swap, or none."""
    swapper = getattr(model, "_unsloth_block_swap", None)
    if getattr(swapper, "blocks", None):
        return swapper
    try:
        from unsloth_zoo.block_swap import find_decoder_layers, offload_active
        if offload_active():
            return getattr(find_decoder_layers(model), "_unsloth_block_swap", None) or swapper
    except Exception:
        pass
    return swapper


def _streams_host_layers(swapper):
    """Needs an unsloth_zoo whose host promotion is reversible, so the layers can be given back."""
    promote = getattr(swapper, "promote_host_to_vram", None)
    if promote is None or "reversible" not in inspect.signature(promote).parameters:
        return False
    return any(
        getattr(b, "disk", None) is None and not b.compressed() and not b.in_vram()
        for b in swapper.blocks
    )


def _all_copied(swapper):
    """Training copied every layer in RAM to the card. Until `lift` ends their streaming no decode graph can run."""
    return bool(
        hasattr(swapper, "lift")
        and getattr(swapper, "_disk_tier", None) is None
        and swapper.__dict__.get("_host_promoted")
        and all(b.in_vram() for b in swapper.blocks)
    )


def _lifted(swapper):
    return getattr(swapper, "lifted", False) is True


def _caches_experts(swapper):
    return getattr(swapper, "_experts", None) is not None


def cached_experts(model):
    """Running generate's routed-expert reader, else None; a captured decode step is cut where it copies experts."""
    return getattr(_live_swap(model), "_experts", None)


def streams_layers(model):
    swapper = _live_swap(model)
    if swapper is None or _lifted(swapper) or _caches_experts(swapper):
        return False
    return any(not b.in_vram() for b in getattr(swapper, "blocks", ()) if hasattr(b, "in_vram"))


def layers_lifted(model):
    swapper = _live_swap(model)
    return swapper is not None and _lifted(swapper)


def _demotable(swapper):
    state = swapper.__dict__
    return bool(
        state.get("_vram_demotable")
        or state.get("_host_decode_promoted")
        or _lifted(swapper)
        or _caches_experts(swapper)
    )


def _swapper(model):
    swapper = _live_swap(model)
    if swapper is not None and (
        _demotable(swapper) or _streams_host_layers(swapper) or _all_copied(swapper)
    ):
        return swapper
    if (
        swapper is None
        or getattr(swapper, "_disk_tier", None) is None
        or not hasattr(swapper, "demote_vram_promotions")
    ):
        return None
    # Keep the swap eligible while promoted layers can still be demoted.
    if not swapper.__dict__.get("_vram_demotable") and not any(
        getattr(b, "disk", None) is not None for b in getattr(swapper, "blocks", ())
    ):
        return None
    return swapper


def _input_ids(args, kwargs):
    for value in (args[0] if args else None, kwargs.get("input_ids"), kwargs.get("inputs")):
        if isinstance(value, torch.Tensor) and value.dim() >= 2:
            return value
    return None


def _on_cuda(tensor):
    return tensor.is_cuda


def _generate_card(ids, swapper):
    """Ids in host RAM (as the tokenizer returns them) run on the card of the offloaded layers."""
    if _on_cuda(ids):
        return ids.device
    if ids.device.type != "cpu":
        return None
    for block in getattr(swapper, "blocks", ()):
        home = getattr(block, "home", None)
        if home is not None and torch.device(home).type == "cuda":
            return torch.device(home)
    return None


def _max_new_tokens(model, kwargs, prompt_len):
    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    n = kwargs.get("max_new_tokens", getattr(config, "max_new_tokens", None))
    if n is None:
        total = kwargs.get("max_length", getattr(config, "max_length", None))
        n = None if total is None else total - prompt_len
    return None if n is None else int(n)


def _rows(model, kwargs, batch):
    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    beams = kwargs.get("num_beams", getattr(config, "num_beams", 1)) or 1
    returns = kwargs.get("num_return_sequences", getattr(config, "num_return_sequences", 1)) or 1
    return batch * max(int(beams), int(returns))


def _bucket(n):
    return 1 << max(0, int(n) - 1).bit_length()


def _config_attr(
    config,
    name,
    default = None,
):
    try:
        return getattr(config, name, default)
    except Exception:  # a per-layer attribute read from a heterogeneous config (Gemma 4 head_dim)
        return default


def _kv_bytes(model, rows, tokens):
    """Sliding layers count the full length too: the fast decode buffers keep it all."""
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", None) or config
    if config is None:
        return 0
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    per_layer = _config_attr(config, "per_layer_config")

    def per_token(
        layer,
        kv_heads = None,
        head_dim = None,
    ):
        heads = int(
            kv_heads
            or _config_attr(layer, "num_key_value_heads")
            or _config_attr(layer, "num_attention_heads", 0)
            or 0
        )
        head_dim = head_dim or _config_attr(layer, "head_dim")
        if head_dim is None and heads:
            head_dim = int(_config_attr(layer, "hidden_size", 0) or 0) // max(
                1, int(_config_attr(layer, "num_attention_heads", heads) or heads)
            )
        return 2 * heads * int(head_dim or 0) * 2

    shared = full = None
    if per_layer is None:
        shared = per_token(config)
        # Gemma 4 before per_layer_config: full-attention layers keep their own head_dim / kv heads.
        full = per_token(
            config,
            _config_attr(config, "num_global_key_value_heads"),
            _config_attr(config, "global_head_dim"),
        )
    types = list(getattr(config, "layer_types", None) or ["full_attention"] * layers)
    total = 0
    for index, kind in enumerate(types[:layers] if layers else types):
        if "linear" in kind or "mamba" in kind:
            continue
        if shared is None:
            try:
                layer = per_layer[index]
            except Exception:
                layer = config
            total += per_token(layer) * tokens
        else:
            total += (full if kind == "full_attention" else shared) * tokens
    return total * rows


def _decode_layers(model):
    try:
        from unsloth_zoo.block_swap import find_decoder_layers
        return find_decoder_layers(model)
    except Exception:
        return None


def _cache_rows(model, rows, prompt_len, new_tokens):
    """KV rows (to allocate first, to allocate in the whole call, already kept), or None if not graphable."""
    from . import _decode_graphs as G

    if not G.graphable(model):
        return None
    layers = _decode_layers(model)
    attn = getattr(layers[0], "self_attn", None) if layers else None
    if attn is None:
        return None
    kept = G.kept_cache_rows(attn, rows)
    # decode_cache_rows adds one growth step for the old buffers: here they go layer by layer.
    first, last = (
        G.decode_cache_rows(prompt_len, new) - G.KV_CACHE_INCREMENT for new in (0, new_tokens)
    )
    return max(0, first - kept), max(0, last - kept), kept


def _held_rows(model):
    """VMM buffers count as 0: they are outside PyTorch's allocator, whose peak the working set is read from."""
    from . import _decode_graphs as G

    layers = _decode_layers(model)
    paged = layers[0].self_attn.__dict__.get("paged_attention") if layers else None
    return 0 if paged is None or G._vmm_buffer(paged) is not None else paged.shape[0]


def _floor_bytes(swapper):
    if getattr(swapper, "_disk_tier", None) is not None:
        return _FLOOR_BYTES
    return swapper.__dict__.get("_unsloth_decode_floor", _HOST_FLOOR_BYTES)


def _working_set(
    model,
    key,
    floor = None,
):
    floor = _FLOOR_BYTES if floor is None else floor
    table = model.__dict__.get(_WS) or {}
    if key in table:
        # Measurements are floored too: forward-end samples miss peaks inside a forward.
        return max(floor, table[key])
    if not table:
        return floor
    rows, length = key
    near = min(table, key = lambda k: abs(k[0] * k[1] - rows * length))
    scaled = table[near] * (rows * length) / max(1, near[0] * near[1])
    return max(floor, int(scaled))


def _usable_bytes(model, device):
    """Free bytes are capped by the load's max_memory and memory fraction."""
    from unsloth.models._utils import _offload_free_bytes
    return _offload_free_bytes(model, [device])[device]


def _lift_shortfall(swapper, budget):
    """Bytes `lift` lacks beside `budget`; 0 when it would not lift these layers whatever is free."""
    if not (
        hasattr(swapper, "_pool_sizes") and hasattr(swapper, "_can_lift") and swapper._can_lift()
    ):
        return 0
    layers = sum(b.nbytes() for b in swapper.blocks if not b.in_vram())
    return max(0, layers - int(budget) - sum(n for _, n in swapper._pool_sizes()))


def _layers_fit_again(swapper, room):
    experts = swapper._experts
    layers = getattr(experts, "layers", None)
    if (
        not layers
        or getattr(swapper, "_disk_tier", None) is not None
        or len(getattr(experts, "scratch_stacks", ())) != 1
        or not hasattr(swapper, "lift")
    ):
        return False
    stacks = [sum(e.experts * sum(e.row_bytes) for e in entry) for entry in layers]
    held = sum(t.numel() * t.itemsize for entry in layers for e in entry for t in e.cache)
    ((_, scratch),) = experts.scratch_stacks.items()
    return sum(stacks) <= room + held + scratch * max(stacks)


def _return_layers(swapper, room):
    """The first return is free; later ones wait, or large and small generates in turn copy all layers each time."""
    fits = _layers_fit_again(swapper, room)
    state = swapper.__dict__.get(_RETURN)
    if state is None:
        return fits
    state["small"] = fits
    if not fits:
        state["waited"] = 0.0
    return fits and state["waited"] >= _RETURN_PAYBACK * state["cost"]


def _promote(
    model,
    swapper,
    device,
    need,
    lift_need = None,
    lend = False,
):
    """`lift` may leave only `lift_need` free: before_cache_growth gives layers back when the KV cache grows."""
    lift_need = need if lift_need is None else min(need, lift_need)
    torch.cuda.empty_cache()
    free = _usable_bytes(model, device)
    if _caches_experts(swapper) and _return_layers(swapper, free - lift_need):
        swapper.__dict__[_RETURN] = {"cost": 0.0, "waited": 0.0, "began": time.perf_counter()}
        demote_for_training(model)
        free = _usable_bytes(model, device)
    if free < need and _caches_experts(swapper):
        # The cache of experts goes first: the other weights stay for this generate.
        swapper._experts.drop_cache()
        torch.cuda.empty_cache()
        free = _usable_bytes(model, device)
    if free < (lift_need if _lifted(swapper) else need) and _demotable(swapper):
        demote_for_training(model)
        free = _usable_bytes(model, device)
    if _lifted(swapper) or _caches_experts(swapper):
        return 0, 0, 0.0
    budget = free - need
    start = time.perf_counter()
    if hasattr(swapper, "lift") and (_streams_host_layers(swapper) or _all_copied(swapper)):
        # Lifting all layers also frees their streaming slots and lets the fast decode run its CUDA graphs.
        host, host_bytes = swapper.lift({device: free - lift_need})
        # GRPO can move its optimizer to host RAM for this rollout.
        make_room = swapper.__dict__.get("_unsloth_make_room")
        missing = _lift_shortfall(swapper, free - lift_need) if make_room and not host else 0
        if missing and make_room(missing):
            torch.cuda.empty_cache()
            free = _usable_bytes(model, device)
            budget = free - need
            host, host_bytes = swapper.lift({device: free - lift_need})
        if host:
            _demote_on_train(model)
            if host_bytes:
                _print_host_once(swapper, host, host_bytes, lift_need)
            return 0, 0, time.perf_counter() - start
    layers = _lift_experts(swapper, {device: budget}, lend)
    if layers:
        _demote_on_train(model)
        _print_experts_once(swapper, layers)
        return 0, 0, time.perf_counter() - start
    if budget <= 0:
        return 0, 0, 0.0
    moved = nbytes = 0
    if getattr(swapper, "_disk_tier", None) is not None:
        # Disk layers first: they are the slower ones to read again for every token.
        moved, nbytes = swapper.promote_disk_to_vram({device: budget}, reversible = True)
    if _streams_host_layers(swapper):
        host, host_bytes = swapper.promote_host_to_vram({device: budget - nbytes}, reversible = True)
        if host:
            _demote_on_train(model)
            _print_host_once(swapper, host, host_bytes, need)
    torch.cuda.synchronize(device)
    return moved, nbytes, time.perf_counter() - start


def before_cache_growth(model, layers, swapper, kv_len, past_key_values):
    """Call before each token: grows the KV cache and gives promoted layers back if it needs their memory."""
    if not (_lifted(swapper) or swapper.__dict__.get("_host_decode_promoted")):
        return False
    from . import _decode_graphs as G

    growth = G.cache_growth(layers[0].self_attn)
    if growth is None or kv_len < growth[0]:
        return False
    rows, grown, row_bytes = growth
    device = layers[0].self_attn.paged_attention.device
    working, last_rows = swapper.__dict__.get(_CALL, (_FLOOR_BYTES, 0))
    # Growing drops the captured step anyway; first, so its memory counts as free.
    G.drop_graphs(model)
    torch.cuda.empty_cache()
    if _lifted(swapper):
        # One layer holds its old and new cache at a time.
        step = ((grown - rows) * len(layers) + rows) * row_bytes
        if _usable_bytes(model, device) < int((working + step) * _MARGIN):
            with G._no_inference_tensors():
                swapper.unlift()
                rest = ((max(grown, last_rows) - rows) * len(layers) + rows) * row_bytes
                # What is left beside the full cache still saves copies.
                _promote(model, swapper, device, int((working + rest) * _MARGIN))
    for index, layer in enumerate(layers):
        try:
            G.grow_layer_cache(layer.self_attn, past_key_values, index)
            continue
        except out_of_memory_errors():
            if not _demotable(swapper):
                raise
        # Outside the handler: its traceback keeps the failed buffers alive.
        with G._no_inference_tensors():
            demote_for_training(model)
        G.grow_layer_cache(layer.self_attn, past_key_values, index)
    return True


def _expert_cache_on():
    """UNSLOTH_DECODE_EXPERT_CACHE unset: on for NVIDIA cards on Linux and native Windows; AMD is not measured."""
    value = os.environ.get("UNSLOTH_DECODE_EXPERT_CACHE", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    return (
        sys.platform.startswith(("linux", "win32")) and getattr(torch.version, "hip", None) is None
    )


def _lift_experts(
    swapper,
    budgets,
    lend = False,
):
    lift = getattr(swapper, "lift_experts", None)
    if lift is None or not _expert_cache_on():
        return 0
    if lend and "lend" in inspect.signature(lift).parameters:
        return lift(budgets, lend = True)
    return lift(budgets)


def _reads_in_place(model, rows, kwargs):
    """False where the routed kernels never read experts in place, so copies of the resident stacks stay unused:
    a token of all rows routes to too few or too many. Unknown sizes count as readable."""
    config = getattr(model, "config", None)
    config = _config_attr(config, "text_config") or config
    names = ("num_experts", "num_local_experts", "n_routed_experts")
    count = next((n for n in (_config_attr(config, k) for k in names) if n), None)
    top_k = _config_attr(config, "num_experts_per_tok")
    if (
        type(count) is not int
        or type(top_k) is not int
        or _config_attr(
            config, "is_heterogeneous"
        )  # an attribute_map alias still reads the global value
        or kwargs.get("assistant_model") is not None
    ):
        return True
    try:
        from unsloth_zoo.offloaded_experts import _IN_PLACE_ROUTES
        from unsloth_zoo.temporary_patches.moe_routed import nf4_slot_limit
    except ImportError:
        return True
    return _IN_PLACE_ROUTES <= rows * top_k <= nf4_slot_limit(count)


def _borrows(swapper, rows, new_tokens):
    """Never with disk layers or several cards: lift_experts declines them, but the reader's `lending` does not."""
    return (
        rows >= 3
        and new_tokens >= 64
        and all(getattr(b, "disk", None) is None for b in swapper.blocks)
        and len({getattr(b, "home", None) for b in swapper.blocks}) == 1
    )


def _park_for_expert_cache(swapper, experts, rows, new_tokens):
    make_room = swapper.__dict__.get("_unsloth_make_room")
    if (
        not make_room
        or rows < 4
        or new_tokens < 64
        or getattr(swapper, "_disk_tier", None) is not None
        or os.environ.get("UNSLOTH_PARK_FOR_EXPERT_CACHE", "1") == "0"
        or len(getattr(experts, "per_slot", ())) != 1
        or experts.cached
    ):
        return None
    ((device, per_slot),) = experts.per_slot.items()
    count = experts.first.experts
    if count < 64 or any(e.experts != count for entry in experts.layers for e in entry):
        return None
    key = (rows, new_tokens, per_slot, count)
    previous, traffic = swapper.__dict__.pop("_unsloth_expert_reads", (None, 0))
    # A slot holds one expert in each layer. Two optimizer transfers pay off only after a rollout with many reads.
    if previous == key and traffic >= 12 * 16 * per_slot:
        room = experts.spare(device)
        if 0 <= room <= per_slot * (count // 4):
            make_room(16 * per_slot, max_bytes = min(traffic // 12, per_slot * (count // 2)))
    return key, experts.stats["bytes"] + per_slot * count


def _expert_cache_room(model, rows, prompt_len, new_tokens, floor):
    kv = _kv_bytes(model, rows, prompt_len + new_tokens) - _kv_bytes(model, rows, prompt_len)
    return lambda device: _usable_bytes(model, device) - int((kv + floor) * _MARGIN)


def _beside_floor(swapper, rows):
    """Recording and compiling the decode step take memory only after the cache of experts filled the card."""
    if getattr(swapper, "_disk_tier", None) is not None:
        return _FLOOR_BYTES
    taken = swapper.__dict__.get(_BESIDE, {}).get(rows)
    if taken is not None:
        return max(_HOST_FLOOR_BYTES, taken + _BESIDE_SPARE)
    if "_unsloth_decode_floor" in swapper.__dict__:
        return 2 * _FLOOR_BYTES
    # Recording one row took 184 MiB, 8 rows 750 to 880: a chat's first answer keeps its larger cache.
    return _HOST_FLOOR_BYTES if rows == 1 else _FLOOR_BYTES


def _card_free(device):
    from unsloth.models._utils import cuda_mem_get_info
    return cuda_mem_get_info(device)[0]


class _Beside:
    def __init__(self, experts, device, spare):
        self.experts, self.device, self.room = experts, device, spare
        self.free = self.low = None
        self.cache = self.forwards = 0

    def spare(self, device):
        if device == self.device:
            free = _card_free(device)
            held = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            self.free, self.low, self.forwards = free + held, None, 0
        return self.room(device)

    def sample(self):
        if self.free is None:
            return
        free = _card_free(self.device)
        if self.low is None:
            # Not after the generate: the reader's `rest` empties a cache of borrowed stacks.
            self.low, experts = free, self.experts
            spill = getattr(experts.first, "spill", None) or ()
            self.cache = experts.slots.get(self.device, 0) * experts.per_slot.get(self.device, 0)
            self.cache += sum(t.numel() * t.itemsize for t in spill)
        self.low = min(self.low, free)
        self.forwards += 1

    def keep(self, swapper, rows, kv):
        if self.low is None or self.forwards < _BESIDE_FORWARDS:
            return
        table = swapper.__dict__.setdefault(_BESIDE, {})
        table[rows] = max(table.get(rows, 0), self.free - self.cache - self.low - kv)


def _print_experts_once(swapper, layers):
    if swapper.__dict__.get("_unsloth_experts_decode_printed"):
        return
    swapper.__dict__["_unsloth_experts_decode_printed"] = True
    print(
        f"Unsloth: generate reads only the experts each token is routed to in {layers} offloaded layers and keeps "
        "the most used ones in spare GPU memory; training gets the memory back. "
        "UNSLOTH_DECODE_EXPERT_CACHE = 0 turns this off."
    )


def _print_host_once(swapper, moved, nbytes, need):
    if swapper.__dict__.get("_unsloth_host_decode_printed"):
        return
    swapper.__dict__["_unsloth_host_decode_printed"] = True
    print(
        f"Unsloth: generate copies {moved} host RAM layers ({nbytes / 2**30:.2f} GiB) into spare GPU memory, keeping "
        f"{need / 2**30:.2f} GiB free for the generate, so they do not cross PCIe for every token; training gets the "
        "memory back. UNSLOTH_DECODE_PROMOTE = 0 turns this off."
    )


def demote_for_training(model):
    swapper = _live_swap(model)
    if swapper is None or not _demotable(swapper):
        return 0, 0
    model.__dict__.pop(_PROMOTED, None)
    moved = nbytes = 0
    if swapper.__dict__.get("_vram_demotable"):
        moved, nbytes = swapper.demote_vram_promotions()
    if _lifted(swapper) or _caches_experts(swapper):
        moved += swapper.unlift()
    if swapper.__dict__.get("_host_decode_promoted"):
        host, host_bytes = swapper.demote_host_promotions(reversible = True)
        moved, nbytes = moved + host, nbytes + host_bytes
    if moved:
        # GRPO sizes its mini-batches by the card's free bytes, which exclude blocks the allocator caches.
        torch.cuda.empty_cache()
    return moved, nbytes


def whole_layers_for_export(model):
    """While experts are cached, their stacks hold other layers' rows, which an older unsloth_zoo exports."""
    if isinstance(model, torch.nn.Module) and cached_experts(model) is not None:
        demote_for_training(model)


def _after_out_of_memory(swapper):
    """Host RAM layers first retry with the larger floor; otherwise promotion stays off for the process."""
    swapper.__dict__.pop(_BESIDE, None)
    if (
        getattr(swapper, "_disk_tier", None) is None
        and _floor_bytes(swapper) < _FLOOR_BYTES
        and "_unsloth_decode_floor" not in swapper.__dict__
    ):
        swapper.__dict__["_unsloth_decode_floor"] = _FLOOR_BYTES
        return "keeps more memory free for the next one."
    _DISABLED[0] = True
    return "leaves them there from here on."


@contextlib.contextmanager
def _more_room_later(on):
    from . import _decode_graphs as G
    before, G.MORE_ROOM[0] = G.MORE_ROOM[0], on
    try:
        yield
    finally:
        G.MORE_ROOM[0] = before


def _drop_graphs(model):
    from . import _decode_graphs as G, _generic_decode_graphs as generic

    G.release_for_training(model, force = True)
    generic.release(model)
    model.__dict__.pop("_unsloth_generic_call_cache", None)


def _eager_redos(generic = True):
    from . import _decode_graphs as G, _generic_decode_graphs as other
    return G.EAGER_REDOS + (other.EAGER_REDOS if generic else 0)


def _demote_on_train(model):
    cls = type(model)
    if not getattr(cls.train, "_unsloth_decode_demote", False):
        original = cls.train

        @functools.wraps(original)
        def train(self, mode = True):
            if mode and self.__dict__.pop(_PROMOTED, False):
                demote_for_training(self)
            return original(self, mode)

        train._unsloth_decode_demote = True
        cls.train = train
    model.__dict__[_PROMOTED] = True


def _checkpointing_mode():
    from ._utils import generation_checkpointing_mode
    return generation_checkpointing_mode


def _output_len(output):
    ids = getattr(output, "sequences", output)
    return int(ids.shape[-1]) if isinstance(ids, torch.Tensor) else 0


def _replayable(kwargs):
    from ._generic_decode_graphs import replayable
    return replayable(kwargs)


def _rng_state(device):
    """Host and card RNG state, so a retry samples as the failed attempt started."""
    try:
        cuda = torch.cuda.get_rng_state(device)
    except Exception:
        cuda = None
    return torch.get_rng_state(), cuda, device


def _set_rng_state(saved):
    host, cuda, device = saved
    torch.set_rng_state(host)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def _training_state(model):
    """A raising generate skips restoring the training state, so the retry must restore this first."""
    mode = _checkpointing_mode()
    training = getattr(model, "training", False) is True
    checkpointing = mode(model)
    if training and not checkpointing:
        checkpointing = mode(model, refresh = True)
    if not training and not checkpointing:
        return None
    return checkpointing, None if training else [(m, m.training) for m in model.modules()]


def _runs_on_host(model):
    if getattr(model, "_unsloth_block_swap", None) is not None:
        return False
    param = None
    for param in model.parameters():
        if (
            param.device.type != "cpu"
            or hasattr(param, "to_local")
            or type(param).__name__ == "FlatParameter"
        ):
            return False
    return param is not None


def _generate_on_host(model, generate, args, kwargs):
    """Autocast must be the CPU's, or 32-bit LoRA weights meet 16-bit hidden states."""

    def move(value):
        if isinstance(value, torch.Tensor) or (hasattr(value, "items") and hasattr(value, "to")):
            return value.to("cpu")
        return value

    from unsloth_zoo.hf_utils import dtype_from_config
    from unsloth_zoo.utils import _get_dtype

    dtype = _get_dtype(dtype_from_config(model.config))
    with torch.autocast("cpu", dtype = dtype, enabled = dtype in (torch.float16, torch.bfloat16)):
        return generate(
            model, *[move(x) for x in args], **{key: move(x) for key, x in kwargs.items()}
        )


def generate_with_decode_promote(generate, for_training = None):
    """`for_training` restores training state before an out-of-memory retry."""

    @functools.wraps(generate)
    def promoting(self, *args, **kwargs):
        swapper = _swapper(self) if torch.cuda.is_available() else None
        if swapper is None:
            if torch.cuda.is_available() and _runs_on_host(self):
                return _generate_on_host(self, generate, args, kwargs)
            return generate(self, *args, **kwargs)
        ids = _input_ids(args, kwargs) if _enabled() else None
        batch = prompt_len = new_tokens = None
        device = None if ids is None else _generate_card(ids, swapper)
        if device is not None:
            batch, prompt_len = int(ids.shape[0]), int(ids.shape[-1])
            new_tokens = _max_new_tokens(self, kwargs, prompt_len)
        if new_tokens is None or new_tokens < _MIN_NEW_TOKENS:
            demote_for_training(self)
            return generate(self, *args, **kwargs)
        rows = _rows(self, kwargs, batch)
        borrows = _borrows(swapper, rows, new_tokens)
        lend = borrows and _reads_in_place(self, rows, kwargs)
        before = getattr(swapper, "_experts", None)
        # A loan is made only while the reader is built.
        if getattr(swapper, "lent_ram_is_needed", bool)() or (
            lend and getattr(before, _NO_LOAN, False)
        ):
            demote_for_training(self)
        key = (rows, _bucket(prompt_len))
        working = _working_set(self, key, _floor_bytes(swapper))
        # A disk tier keeps its estimate: its layers cannot come back during a generate.
        grows = None
        if getattr(swapper, "_disk_tier", None) is None:
            grows = _cache_rows(self, rows, prompt_len, new_tokens)
        first_rows, all_rows, kept_rows = grows or (*(prompt_len + new_tokens,) * 2, 0)
        kv = _kv_bytes(self, rows, all_rows)
        need = int((working + kv) * _MARGIN)
        lift_need = int((working + _kv_bytes(self, rows, first_rows)) * _MARGIN)
        if "_unsloth_decode_floor" in swapper.__dict__:
            # After one out-of-memory generate, all layers move only beside the full cache.
            lift_need = need
        swapper.__dict__[_CALL] = (working, kept_rows + all_rows)
        if _caches_experts(swapper):
            swapper._experts.prepare(rows * prompt_len)
        moved, nbytes, seconds = _promote(self, swapper, device, need, lift_need, lend)
        returned = swapper.__dict__.get(_RETURN) or {}
        if "began" in returned:
            returned["cost"] = time.perf_counter() - returned.pop("began")
        waits = time.perf_counter() if returned.pop("small", False) else None
        if moved:
            _demote_on_train(self)
            still = sum(getattr(b, "disk", None) is not None for b in swapper.blocks)
            print(
                f"Unsloth: generate moved {moved} disk layers ({nbytes / 2**30:.2f} GiB, {seconds:.1f}s) into spare "
                f"GPU memory, keeping {need / 2**30:.2f} GiB free for the generate ({still} stay on disk); they go "
                "back to disk when training resumes. UNSLOTH_DECODE_PROMOTE = 0 turns this off."
            )
        experts = getattr(swapper, "_experts", None)
        beside = None
        if borrows and not lend and experts is not None and experts is not before:
            setattr(experts, _NO_LOAN, True)
        before = None
        if hasattr(experts, "lending"):
            experts.lending(lend)
        if experts is not None:
            beside = _Beside(
                experts,
                device,
                _expert_cache_room(
                    self, rows, prompt_len, new_tokens, _beside_floor(swapper, rows)
                ),
            )
            experts.spare = beside.spare
            experts.prompt_peak = 0
            sample = _park_for_expert_cache(swapper, experts, rows, new_tokens)
        base = torch.cuda.memory_allocated(device)
        peak = [base]
        # The allocator's high-water mark counts for this call only if it set a new one.
        prior_peak = torch.cuda.max_memory_allocated(device)

        held = [0]

        def record(module, inputs, output):
            peak[0] = max(peak[0], torch.cuda.memory_allocated(device))
            if grows is not None:
                held[0] = max(held[0], _held_rows(self))
            if beside is not None:
                beside.sample()

        # Read now: a generate called in training mode gives the layers back before it returns.
        promoted = _demotable(swapper)
        state = _training_state(self) if for_training is not None and promoted else None
        rng = _rng_state(device) if promoted else None
        hook = self.register_forward_hook(record)
        out_of_memory = False
        # Elsewhere a redo of the generic graphs must not end the promotion for the process.
        generic = experts is not None and getattr(swapper, "_disk_tier", None) is None
        redos = _eager_redos(generic)
        again = (
            experts is not None
            and _demotable(swapper)
            and _floor_bytes(swapper) < _FLOOR_BYTES
            and "_unsloth_decode_floor" not in swapper.__dict__
            and _replayable(kwargs)
        )
        try:
            with _more_room_later(again):
                output = generate(self, *args, **kwargs)
        except RuntimeError as error:
            # The model runs its experts past their module, so the retry needs whole layers.
            whole_layers = getattr(error, "_unsloth_needs_whole_layers", False)
            if not whole_layers and not is_out_of_memory(error):
                raise
            if not _demotable(swapper):
                raise
            if not _replayable(kwargs):
                # A streamer, caller cache or stateful processor holds the failed attempt's tokens: no retry.
                demote_for_training(self)
                if not whole_layers:
                    _after_out_of_memory(swapper)
                raise
            out_of_memory = True
        finally:
            hook.remove()
            if lend and not out_of_memory and hasattr(experts, "rest"):
                with torch.inference_mode(False):
                    experts.rest()
        if out_of_memory:
            # Outside the handler: its traceback keeps the failed call's frames alive.
            if again and not whole_layers:
                _drop_graphs(self)
            demote_for_training(self)
            torch.cuda.empty_cache()
            later = None if whole_layers else _after_out_of_memory(swapper)
            if state is not None:
                checkpointing, modes = state
                for_training(self, use_gradient_checkpointing = checkpointing)
                for m, mode in modes or ():
                    m.training = mode
            if whole_layers:
                print(
                    "Unsloth: this model cannot read single experts from offload_layers layers: the generate runs again "
                    "with whole layers."
                )
            elif again:
                # Whole layers would cross PCIe for every token: once more with a smaller cache of experts.
                print(
                    "Unsloth: generate ran out of memory beside the experts it kept in spare GPU memory: it runs again "
                    "and keeps fewer of them."
                )
                if rng is not None:
                    _set_rng_state(rng)
                experts = beside = None
                return promoting(self, *args, **kwargs)
            else:
                print(
                    "Unsloth: generate ran out of memory beside offload_layers layers moved into GPU memory: they are back "
                    f"on disk / in host RAM and the generate runs again without them; generate {later}"
                )
            if rng is not None:
                _set_rng_state(rng)
            return generate(self, *args, **kwargs)
        if waits is not None:
            returned["waited"] += time.perf_counter() - waits
        if promoted and _eager_redos(generic) > redos:
            # The decode graphs' own fallback repeated this generate, without them.
            _after_out_of_memory(swapper)
        if experts is not None:
            if _eager_redos(generic) == redos:
                length = _output_len(output)
                beside.keep(
                    swapper,
                    rows,
                    _kv_bytes(self, rows, length) - _kv_bytes(self, rows, prompt_len)
                    if length > prompt_len
                    else 0,
                )
            if sample is not None:
                # Discount a full prefill. Keep only scalars, never the reader or an optimizer reference.
                shape, start_bytes = sample
                swapper._unsloth_expert_reads = (
                    shape,
                    max(0, experts.stats["bytes"] - start_bytes),
                )
            # The cache of experts grew into what the prompt left: only the prompt's own peak counts.
            if experts.prompt_peak <= prior_peak:
                return output
            peak[0] = high = experts.prompt_peak
        else:
            high = torch.cuda.max_memory_allocated(device)
        if high > prior_peak:
            peak[0] = max(peak[0], high)
        if grows is not None:
            # The cache it really held: a generate that stops early never grows to the full one.
            kv = _kv_bytes(self, rows, max(0, held[0] - kept_rows))
        table = self.__dict__.setdefault(_WS, {})
        table[key] = max(table.get(key, 0), int((peak[0] - base) * _STEP_PEAK) - kv, 0)
        return output

    return promoting
