# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 save: every rank must call it; rank 0 runs the single-GPU save on gathered CPU tensors."""

__all__ = [
    "fsdp2_units",
    "fsdp2_gathered",
    "fsdp2_gather_active",
    "fsdp2_export_on_writer",
    "mesh_writer_rank",
    "writes_off_rank0",
    "install_dcp_bnb_state_dict",
    "install_dcp_frozen_table_state_dict",
    "reduce_unsharded_trainable_grads",
]

import contextlib
import copy
import datetime
import functools
import logging
import os
import re
import threading
import time

import torch

# Writer flag of the gather in progress: a nested save (save_pretrained_merged -> save_pretrained,
# or on a submodule) must neither gather again nor reshard what rank 0 swapped in.
_ACTIVE = []
# Per gather in progress: id of each packed 4-bit weight staged on the CPU -> the device it was
# gathered on, where `merge_4bit_lora_layer_by_layer` merges it.
_STAGED_4BIT = []


def _install_table_provenance():
    # Best effort: also loaded standalone outside the unsloth package, with no provenance hook.
    try:
        from .frozen_table_provenance import install
    except ImportError:
        try:
            from unsloth.models.frozen_table_provenance import install
        except (
            Exception
        ):  # importing unsloth itself can refuse (no accelerator): nothing to attach to then
            return False
    return install()


def _frozen_tables_hidden(model):
    try:
        from .fsdp2_native import frozen_tables_hidden
    except ImportError:
        try:
            from unsloth.models.fsdp2_native import frozen_tables_hidden
        except Exception:  # without the unsloth package no model carries frozen lookup tables
            return contextlib.nullcontext()
    return frozen_tables_hidden(model)


def _fsdp_module_class():
    try:
        from torch.distributed.fsdp import FSDPModule
        return FSDPModule
    except ImportError:
        pass
    try:
        from torch.distributed._composable.fsdp import FSDPModule
        return FSDPModule
    except ImportError:
        return None


def _class_before_fully_shard(obj):
    """The class fully_shard replaced with its synthesized FSDP<Class>, else None."""
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not isinstance(obj, FSDPModule):
        return None
    for cls in type(obj).__mro__[1:]:
        if cls is FSDPModule or issubclass(cls, FSDPModule):
            continue
        if not cls.__module__.startswith("torch."):
            return cls
    return None


_CUSTOM_OBJECT_SAVE_FLAG = "_unsloth_fsdp2_original_class"


def install_custom_object_save_unwrap():
    """save_pretrained of a trust_remote_code model would record torch's FSDP<Class> in auto_map and copy torch's
    sources: hand custom_object_save a stand-in of the original class. Idempotent."""
    try:
        import transformers.modeling_utils as mu
    except Exception:
        return False
    current = mu.__dict__.get("custom_object_save")
    if current is None or getattr(current, _CUSTOM_OBJECT_SAVE_FLAG, False):
        return current is not None
    import functools

    @functools.wraps(current)
    def custom_object_save(obj, *args, **kwargs):
        cls = _class_before_fully_shard(obj)
        if cls is not None:
            # custom_object_save reads only __module__, __class__ and _auto_class
            stand_in = object.__new__(cls)
            stand_in.__dict__["_auto_class"] = getattr(obj, "_auto_class", None)
            obj = stand_in
        return current(obj, *args, **kwargs)

    setattr(custom_object_save, _CUSTOM_OBJECT_SAVE_FLAG, True)
    mu.custom_object_save = custom_object_save
    return True


def _dtensor_class():
    try:
        from torch.distributed.tensor import DTensor
        return DTensor
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor
            return DTensor
        except ImportError:
            return None


def fsdp2_units(model):
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not isinstance(model, torch.nn.Module):
        return []
    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def _dist():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist
    return None


_SAVE_COUNTER = {}


# Each rank counts the writer handshakes it has finished (after its last store access for one) under
# one store key per handshake index. Rank 0 hosts the default TCPStore, so when rank 0 returns from a
# save and its process exits (or destroys the process group), a rank still between its store reads
# would hit a closed store. A background thread on rank 0 holds the store and keeps the process
# alive at exit until every rank has counted rank 0's latest handshake. Every rank of the world takes
# part in each save, so the indices line up; a rank that never catches up delays rank 0's exit by at
# most UNSLOTH_FSDP2_SAVE_EXIT_WAIT seconds, and never delays a save.
_HANDSHAKE_PREFIX = "unsloth_fsdp2_handshake_done_"
_STORE_GUARD = {
    "lock": threading.Lock(),
    "store": None,
    "count": 0,
    "deadline": 0.0,
    "thread": None,
}


def _exit_wait_seconds():
    try:
        return max(0.0, float(os.environ.get("UNSLOTH_FSDP2_SAVE_EXIT_WAIT", 300)))
    except ValueError:
        return 300.0


def _keep_store_for_readers(store, world):
    delay = 0.002
    while True:
        with _STORE_GUARD["lock"]:
            key = _HANDSHAKE_PREFIX + str(_STORE_GUARD["count"])
        try:
            done = store.add(key, 0) >= world
        except Exception:
            done = True  # the store is gone already: nothing left to keep alive
        with _STORE_GUARD["lock"]:
            if (
                _STORE_GUARD["store"] is not store  # the process group was re-initialized
                or (done and key == _HANDSHAKE_PREFIX + str(_STORE_GUARD["count"]))
                or time.monotonic() >= _STORE_GUARD["deadline"]
            ):
                if _STORE_GUARD["thread"] is threading.current_thread():
                    _STORE_GUARD["thread"] = None
                return
        time.sleep(delay)
        delay = min(delay * 2, 0.1)


def _handshake_done(dist, store):
    """Every rank, after its last store access of a writer handshake (any outcome)."""
    with _STORE_GUARD["lock"]:
        if _STORE_GUARD["store"] is not store:
            # A new process group: a guard still running for the old store does not cover this one.
            _STORE_GUARD.update(store = store, count = 0, thread = None)
        _STORE_GUARD["count"] += 1
        key = _HANDSHAKE_PREFIX + str(_STORE_GUARD["count"])
    try:
        store.add(key, 1)
        world = dist.get_world_size()
        if dist.get_rank() != 0 or world < 2:
            return
    except Exception:
        return
    with _STORE_GUARD["lock"]:
        _STORE_GUARD["deadline"] = time.monotonic() + _exit_wait_seconds()
        if _STORE_GUARD["thread"] is not None:
            return
        # Not a daemon: interpreter shutdown joins it, so rank 0 outlives every reader.
        thread = threading.Thread(
            target = _keep_store_for_readers,
            args = (store, world),
            name = "unsloth_fsdp2_store_guard",
            daemon = False,
        )
        _STORE_GUARD["thread"] = thread
        thread.start()


def _save_timeout():
    try:
        return datetime.timedelta(
            seconds = float(os.environ.get("UNSLOTH_FSDP2_SAVE_TIMEOUT", 7 * 86400))
        )
    except ValueError:
        return datetime.timedelta(days = 7)


def _unit_mesh(unit):
    try:
        group = unit._get_fsdp_state()._fsdp_param_group
        return group.mesh_info.mesh if group is not None else None
    except Exception:
        return None


def _root_mesh(mesh):
    get = getattr(mesh, "_get_root_mesh", None)
    if get is not None:
        return get()
    from torch.distributed.device_mesh import _mesh_resources

    return _mesh_resources.get_root_mesh(mesh)


def _same_mesh(a, b):
    """Same device type, dim names and ranks; torch caches equal meshes, so compare by value."""
    if a is b:
        return True
    try:
        return (
            a.device_type == b.device_type
            and tuple(a.mesh_dim_names or ()) == tuple(b.mesh_dim_names or ())
            and torch.equal(a.mesh, b.mesh)
        )
    except Exception:
        return False


def _composed_writer_rank(meshes):
    try:
        root = _root_mesh(meshes[0])
        if any(not _same_mesh(_root_mesh(m), root) for m in meshes[1:]):
            return None
        axes = set()
        for m in meshes:
            # Flattened mesh names need not exist in the root.
            coordinates = torch.isin(root.mesh, m.mesh.reshape(-1)).nonzero()
            if coordinates.shape[0] != m.mesh.numel():
                return None
            axes.update((coordinates != coordinates[0]).any(dim = 0).nonzero().flatten().tolist())
        coordinate = root.get_coordinate()
        index = tuple(slice(None) if axis in axes else c for axis, c in enumerate(coordinate))
        return int(root.mesh[index].min())
    except Exception:
        return None


def _recorded_mesh(model):
    """The mesh shard_model recorded on the root (under a torch.compile wrapper, on `_orig_mod`)."""
    if not isinstance(model, torch.nn.Module):
        return None
    model = model._modules.get("_orig_mod", model)
    return model.__dict__.get("_unsloth_fsdp2_mesh", None)


def mesh_writer_rank(model):
    """Lowest global rank of the model's FSDP2 mesh: a sub-mesh without rank 0 never gathers there."""
    dist = _dist()
    if dist is None:
        return 0
    DTensor = _dtensor_class()
    mesh = None
    if isinstance(model, torch.nn.Module):
        if DTensor is not None:
            meshes = []
            for p in model.parameters():
                if isinstance(p, DTensor) and p.device_mesh not in meshes:
                    meshes.append(p.device_mesh)
            if meshes:
                # The dp mesh too: unsharded parameters (eval forward, no reshard) or every
                # parameter in ignored_params leave only tp DTensors, one writer per tp group.
                for dp_mesh in (
                    *map(_unit_mesh, fsdp2_units(model)),
                    _recorded_mesh(model),
                ):
                    if dp_mesh is not None and dp_mesh not in meshes:
                        meshes.append(dp_mesh)
            if len(meshes) > 1:
                writer = _composed_writer_rank(meshes)
                if writer is not None:
                    return writer
            mesh = meshes[0] if meshes else None
        if mesh is None:
            # Unsharded parameters (eval forward, no reshard) carry no mesh; the units still do.
            mesh = next(filter(None, map(_unit_mesh, fsdp2_units(model))), None)
        if mesh is None:
            mesh = _recorded_mesh(model)
    try:
        return int(mesh.mesh.min()) if mesh is not None else 0
    except Exception:
        return 0


@contextlib.contextmanager
def writes_off_rank0(model, writer_rank):
    """transformers 5 save_pretrained writes only on global rank 0 (should_save_on_this_rank,
    transformers/distributed/mixin.py); let a sub-mesh writer write for the block."""
    patched = []
    if writer_rank != 0 and isinstance(model, torch.nn.Module):
        for module in model.modules():
            if callable(getattr(module, "should_save_on_this_rank", None)) and (
                "should_save_on_this_rank" not in module.__dict__
            ):
                module.should_save_on_this_rank = lambda is_main_process: bool(is_main_process)
                patched.append(module)
    try:
        yield
    finally:
        for module in patched:
            module.__dict__.pop("should_save_on_this_rank", None)


class WriterFailed(RuntimeError):
    """Raised on a rank that waited for the FSDP2 writer when the writer's save failed."""


def _failure_text(failed):
    return f"{type(failed).__name__}: {failed}"[:2000]


def _wait_for_writer(
    dist,
    writer,
    writer_rank = 0,
    failed = None,
):
    """Store key, not a barrier: other ranks wait so no later collective overtakes the write, and a
    long export can outlast the collective timeout; keyed per writer rank. The writer publishes
    whether its write failed (`failed`, its exception): the others then raise WriterFailed too, so
    no rank runs on into a collective the failed writer never joins."""
    _SAVE_COUNTER[writer_rank] = _SAVE_COUNTER.get(writer_rank, 0) + 1
    count = _SAVE_COUNTER[writer_rank]
    key = (
        f"unsloth_fsdp2_save_{count}"
        if writer_rank == 0
        else f"unsloth_fsdp2_save_r{writer_rank}_{count}"
    )
    try:
        store = dist.distributed_c10d._get_default_store()
    except Exception:
        store = None
    if store is None:
        # Without a store every rank of the world collective agrees on a failure flag instead.
        from .tp_native import _flag_device

        flag = torch.tensor(
            [int(writer and failed is not None)], dtype = torch.int32, device = _flag_device()
        )
        dist.all_reduce(flag, op = dist.ReduceOp.MAX)
        if flag.item() and failed is None:
            raise WriterFailed(
                f"Unsloth: the FSDP2 save failed on rank {writer_rank}, the rank that writes; "
                "see that rank's error."
            )
        return
    if writer:
        try:
            store.set(key, "done" if failed is None else "failed:" + _failure_text(failed))
        finally:
            _handshake_done(dist, store)
        return
    try:
        store.wait([key], _save_timeout())
        if failed is not None:
            return  # this rank's own error is already on its way out
        value = store.get(key)
    finally:
        _handshake_done(dist, store)
    if value != b"done":
        detail = value.decode("utf-8", errors = "replace").removeprefix("failed:")
        raise WriterFailed(
            f"Unsloth: the FSDP2 save failed on rank {writer_rank}, the rank that writes: {detail}"
        )


def _writers_in_turn(
    dist,
    writers,
    action,
    group = None,
    name = "unsloth_fsdp2_turn",
):
    """Every rank of `group` calls this. The ranks in `writers` (global ranks) run `action` one after
    another, each once the previous one has published its outcome under its store key ("done" or
    "failed:<error>"), so writers sharing a filesystem never race. Every rank then waits for all of
    them, as _wait_for_writer does: a failed writer re-raises its own error, the others raise
    WriterFailed naming it."""
    me = dist.get_rank()
    ranks = (
        tuple(dist.get_process_group_ranks(group))
        if group is not None
        else tuple(range(dist.get_world_size()))
    )
    counter = (name, ranks)
    _SAVE_COUNTER[counter] = _SAVE_COUNTER.get(counter, 0) + 1
    prefix = f"{name}_{ranks[0]}_{len(ranks)}_{_SAVE_COUNTER[counter]}"
    keys = [f"{prefix}_w{r}" for r in writers]
    own = None
    try:
        store = dist.distributed_c10d._get_default_store()
    except Exception:
        store = None
    if store is None:
        # Without a store: in turn between barriers, then one failure flag for every rank.
        from .tp_native import _flag_device

        for r in writers:
            if r == me:
                try:
                    action()
                except BaseException as exc:
                    own = exc
            dist.barrier(group = group)
        flag = torch.tensor([int(own is not None)], dtype = torch.int32, device = _flag_device(group))
        dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = group)
        if own is not None:
            raise own
        if flag.item():
            raise WriterFailed(
                "Unsloth: the FSDP2 save failed on a rank that writes; see that rank's error."
            )
        return
    values = []
    try:
        if me in writers:
            index = writers.index(me)
            if index:
                store.wait([keys[index - 1]], _save_timeout())
            try:
                action()
            except BaseException as exc:
                own = exc
            store.set(keys[index], "done" if own is None else "failed:" + _failure_text(own))
        store.wait(keys, _save_timeout())
        if own is not None:
            raise own
        values = [store.get(key) for key in keys]
    finally:
        # Each rank of the world runs this as often (the group is the world or one of the 1-D
        # sub-meshes that split it), so it counts toward rank 0's store guard like the others.
        _handshake_done(dist, store)
    for r, value in zip(writers, values):
        if value != b"done":
            detail = value.decode("utf-8", errors = "replace").removeprefix("failed:")
            raise WriterFailed(
                f"Unsloth: the FSDP2 save failed on rank {r}, a rank that writes: {detail}"
            )


# fsdp2_qlora.ShardedAbsmax entries ({holder name: entry} in a module's __dict__) and holder suffix.
_ABSMAX_KEY = "_unsloth_fsdp2_absmax"
_ABSMAX_SUFFIX = "_unsloth_absmax"


def _is_absmax_holder(name, param):
    """A 4-bit weight's sharded absmax (fsdp2_qlora): saved through its QuantState, never itself."""
    return getattr(param, _ABSMAX_KEY, None) is not None or name.rsplit(".", 1)[-1].endswith(
        _ABSMAX_SUFFIX
    )


@contextlib.contextmanager
def _full_absmax(
    model,
    enabled = True,
    device = None,
    keep = True,
):
    """Every rank: each QuantState whose absmax FSDP2 shards holds it whole for the duration, so
    saves and loads see bitsandbytes' layout; scales a load rewrote go back into the shards.
    `device` stages them (a CPU-offloaded export); `keep = False` (a rank that writes nothing) only
    takes part in the gathers."""
    entries = []
    if enabled and isinstance(model, torch.nn.Module):
        seen = set()
        for module in model.modules():
            for entry in (module.__dict__.get(_ABSMAX_KEY) or {}).values():
                if id(entry) not in seen and entry.is_sharded():
                    seen.add(id(entry))
                    entries.append(entry)
    done = []
    try:
        for entry in entries:
            entry.materialize(device = device, keep = keep)
            done.append(entry)
        yield len(done)
    finally:
        for entry in reversed(done):
            entry.release()


def _gather_full(param, DTensor):
    """Full tensor on all ranks; packed 4-bit bytes travel as uint8 so NaN patterns survive."""
    local = param.to_local()
    if type(local).__name__ == "ShardableFloat8Tensor":
        from .fsdp2_float8 import gather_full_float8
        return gather_full_float8(param, DTensor)
    mesh_type = param.device_mesh.device_type
    if local.device.type == "cpu" and mesh_type != "cpu":
        # CPUOffloadPolicy keeps shards on the host; NCCL can only gather device tensors.
        device = torch.device(mesh_type, getattr(torch, mesh_type).current_device())
        local = local.to(device)
        if getattr(param, "quant_state", None) is None or param.dtype == torch.uint8:
            return DTensor.from_local(
                local, param.device_mesh, param.placements, shape = param.shape, stride = param.stride()
            ).full_tensor()
    elif getattr(param, "quant_state", None) is None or param.dtype == torch.uint8:
        return param.full_tensor()
    as_bytes = local.view(torch.uint8)
    shape = list(param.shape)
    shape[-1] = shape[-1] * param.element_size()
    stride = []
    acc = 1
    for size in reversed(shape):
        stride.insert(0, acc)
        acc *= size
    gathered = DTensor.from_local(
        as_bytes,
        param.device_mesh,
        param.placements,
        shape = torch.Size(shape),
        stride = tuple(stride),
    ).full_tensor()
    return gathered.view(param.dtype)


def _quant_state_on_cpu(quant_state, device = "cpu"):
    """A copy of a bitsandbytes QuantState on `device` (the CPU by default). `QuantState.to` moves in
    place (its nested state too), and the live one must stay where the sharded weight computes with it."""
    if not hasattr(quant_state, "to"):
        return quant_state
    state = copy.copy(quant_state)
    if getattr(state, "state2", None) is not None:
        state.state2 = copy.copy(state.state2)
    state.to(device)
    return state


def _restage_4bit(weight, device):
    """Params4bit weight on device, with QuantState copy; other attributes kept for PEFT merge."""
    from bitsandbytes.nn import Params4bit

    moved = torch.Tensor._make_subclass(Params4bit, weight.data.to(device), False)
    moved.__dict__.update(weight.__dict__)
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        moved.quant_state = _quant_state_on_cpu(quant_state, device)
    return moved


# Must match fsdp2_qlora.PACKED_ORIGIN.
_PACKED_ORIGIN = "_unsloth_fsdp2_packed_origin"


def _rebuild_packed(param, full):
    origin = getattr(param, "__dict__", {}).get(_PACKED_ORIGIN)
    if origin is None:
        return None
    cls, meta, owner = origin
    new = torch.nn.Parameter(full, requires_grad = param.requires_grad)
    for key, value in meta.items():
        if isinstance(value, torch.Tensor) and value.device != full.device:
            value = value.to(full.device)
        try:
            setattr(new, key, value)
        except Exception:
            pass
    if cls is not torch.nn.Parameter and issubclass(cls, torch.nn.Parameter):
        try:
            new.__class__ = cls
        except TypeError:
            pass
        if not hasattr(new, "module"):
            try:
                new.module = owner
            except Exception:
                pass
    return new


def _rebuild(param, full, module):
    quant_state = getattr(param, "quant_state", None)
    if quant_state is None:
        packed = _rebuild_packed(param, full)
        if packed is not None:
            return packed
        return torch.nn.Parameter(full, requires_grad = param.requires_grad)
    from bitsandbytes.nn import Params4bit

    as_uint8 = (
        full.is_floating_point()
        and full.dim() == 2
        and full.shape[-1] == 1
        and full.is_contiguous()
    )
    if as_uint8:
        # FSDP2 packs the 4-bit bytes in the compute dtype only to shard them. Saved (merged_4bit
        # requantizes with the weight's own quant_storage) they are the uint8 bitsandbytes writes
        # without FSDP2, so the checkpoint matches a single-GPU one and its quantization_config.
        full = full.reshape(-1).view(torch.uint8).reshape(-1, 1)
    new = torch.Tensor._make_subclass(Params4bit, full, False)
    for key in (
        "quant_state",
        "blocksize",
        "compress_statistics",
        "quant_type",
        "quant_storage",
        "bnb_quantized",
        "_original_shape",
    ):
        if hasattr(param, key):
            setattr(new, key, getattr(param, key))
    if as_uint8:
        new.quant_storage = torch.uint8
    new.module = module
    return new


@contextlib.contextmanager
def fsdp2_gathered(
    model,
    trainable_only = False,
    offload_to_cpu = True,
    include = None,
    offload_4bit = False,
    skip = None,
):
    """Yields None for a model FSDP2 does not shard (nothing happens). Otherwise every rank must
    enter; rank 0 sees whole parameters (and yields True), the other ranks yield False and should
    not write. `trainable_only` gathers just the trainable parameters (enough for an adapter save),
    plus those `include(name, param)` selects (frozen ones the save still writes).
    `offload_to_cpu` may be a predicate `(name, param) -> bool`.
    Packed 4-bit weights stay on their device (a merge dequantizes them there) unless `offload_4bit`:
    they then go, with a CPU copy of their QuantState, to the CPU right after each one is gathered, so
    rank 0 never holds the whole quantized base on its accelerator. A merge brings them back one layer
    at a time (`merge_4bit_lora_layer_by_layer`).
    `skip`: names of parameters that are not gathered (`weights_read_from_the_checkpoint`); rank 0 sees
    them without data, on the meta device."""
    _install_table_provenance()  # adapter saves write frozen_tables.json when the model has frozen tables
    if _ACTIVE:
        yield _ACTIVE[-1]
        return
    units = fsdp2_units(model)
    DTensor = _dtensor_class()
    if not units or DTensor is None:
        yield None
        return
    # An eval forward leaves units gathered; reshard first so all ranks gather the same list.
    _reshard_units(units)
    dist = _dist()
    rank = dist.get_rank() if dist is not None else 0
    writer_rank = mesh_writer_rank(model)
    writer = rank == writer_rank
    owners = {}
    for module in model.modules():
        for name, param in module._parameters.items():
            if param is not None:
                owners.setdefault(id(param), []).append((module, name))
    layouts = {}
    if any("_unsloth_tp_layouts" in module.__dict__ for module in model.modules()):
        from .tp_native import _full_layout, _param_layouts
        layouts = _param_layouts(model)
    replaced = {}
    staged = {}
    seen = set()
    pushed = False
    failure = None
    scales = contextlib.ExitStack()
    try:
        # Sharded 4-bit absmax: whole in its QuantState while rank 0 writes (not for adapter-only
        # saves unless they write a frozen 4-bit weight). Must match on every rank: the gather is collective.
        scales.enter_context(
            _full_absmax(
                model,
                enabled = not trainable_only
                or (
                    include is not None
                    and any(
                        getattr(param, "quant_state", None) is not None
                        and not param.requires_grad
                        and not _is_absmax_holder(name, param)
                        and include(name, param)
                        for name, param in model.named_parameters()
                    )
                ),
                device = "cpu" if offload_4bit and offload_to_cpu is True else None,
                keep = writer,
            )
        )
        for name, param in model.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            if not isinstance(param, DTensor) or _is_absmax_holder(name, param):
                continue
            if (
                trainable_only
                and not param.requires_grad
                and not (include and include(name, param))
            ):
                continue
            if skip and name in skip:
                if writer:
                    empty = torch.empty(tuple(param.shape), dtype = param.dtype, device = "meta")
                    module = owners[id(param)][0][0]
                    replaced[id(param)] = (param, _rebuild(param, empty, module))
                continue
            full = _gather_full(param, DTensor)
            if not writer:
                del full
                continue
            # A tensor parallel shard of a fused layer (the experts' gate and up projections) holds a part of each half.
            if id(param) in layouts:
                full = _full_layout(full, param, None, layouts[id(param)])
            module = owners[id(param)][0][0]
            offload = offload_to_cpu(name, param) if callable(offload_to_cpu) else offload_to_cpu
            quant_state = getattr(param, "quant_state", None)
            home = None
            if offload and quant_state is None:
                full = full.cpu()
            elif offload and offload_4bit:
                home = full.device
                full = full.cpu()
                quant_state = _quant_state_on_cpu(quant_state)
            rebuilt = _rebuild(param, full.detach(), module)
            if quant_state is not None and rebuilt.quant_state is not quant_state:
                rebuilt.quant_state = quant_state
            if home is not None:
                staged[id(rebuilt)] = home
            replaced[id(param)] = (param, rebuilt)
        if writer:
            for key, (old, new) in replaced.items():
                for module, name in owners[key]:
                    module._parameters[name] = new
        _ACTIVE.append(writer)
        _STAGED_4BIT.append(staged)
        pushed = True
        with writes_off_rank0(model, writer_rank if writer else 0):
            yield writer
    except BaseException as exc:
        failure = _as_whole_base_needed(exc) if skip and writer else exc
        if failure is not exc:
            raise failure
        raise
    finally:
        if pushed:
            _ACTIVE.pop()
            _STAGED_4BIT.pop()
        staged.clear()
        for key, (old, new) in replaced.items():
            for module, name in owners[key]:
                module._parameters[name] = old
        replaced.clear()
        scales.close()
        if dist is not None:
            _wait_for_writer(dist, writer, writer_rank, failed = failure)


def _is_4bit_base(base_layer):
    weight = getattr(base_layer, "weight", None)
    if weight is not None and getattr(weight, "quant_state", None) is not None:
        return True
    # The weight object an eval forward left unsharded need not carry the QuantState attribute.
    return any(c.__name__ == "Linear4bit" for c in type(base_layer).__mro__)


def offload_all_but_4bit_merge_operands(model):
    """`offload_to_cpu` for a merged 4-bit save: PEFT merges a LoRA layer where its packed 4-bit base
    weight stays (its GPU), so only the adapter weights of those layers stay there too. Everything
    else (embeddings, unquantized towers, LoRA on unquantized layers with their base) goes to the CPU.
    With `lora_bias = True` the merge adds lora_B's bias into the base bias, so that bias stays too.
    Selected by parameter name, not identity: `fsdp2_gathered` reshards first, and a parameter an eval
    forward left unsharded is a different object from the DTensor the gather then sees."""
    prefixes = []
    exact = set()
    modules = model.named_modules() if isinstance(model, torch.nn.Module) else ()
    for module_name, module in modules:
        base_layer = getattr(module, "base_layer", None)
        if not isinstance(base_layer, torch.nn.Module) or not _is_4bit_base(base_layer):
            continue
        prefix = f"{module_name}." if module_name else ""
        for attr in (
            "lora_A",
            "lora_B",
            "lora_embedding_A",
            "lora_embedding_B",
            "lora_magnitude_vector",
        ):
            if isinstance(getattr(module, attr, None), torch.nn.Module):
                prefixes.append(f"{prefix}{attr}.")
        lora_B = getattr(module, "lora_B", None)
        if isinstance(lora_B, torch.nn.Module) and any(
            getattr(adapter, "bias", None) is not None for adapter in lora_B.children()
        ):
            exact.add(f"{prefix}base_layer.bias")
    prefixes = tuple(prefixes)
    return lambda name, param: not (name in exact or name.startswith(prefixes))


_MERGED_4BIT_METHODS = ("merged_4bit", "merged_4bit_forced", "forced_merged_4bit")


def _merges_onto_dequantized_4bit(model):
    """zoo folds merged_16bit LoRA onto dequantized W4 for some architectures (falcon_h1)."""
    try:
        from unsloth_zoo.saving_utils import (
            _model_type_needs_dequant_merge_base,
            find_lora_base_model,
        )
    except Exception:
        config = getattr(model, "config", None)
        return (getattr(config, "model_type", "") or "").lower() == "falcon_h1"
    try:
        model = find_lora_base_model(model)
    except Exception:
        pass
    return bool(_model_type_needs_dequant_merge_base(model))


def weights_read_from_the_checkpoint(model):
    """Names of the frozen weights that a merged_16bit save of a LoRA reads from the 16-bit checkpoint, so they need not
    travel to rank 0: most of the model. Empty for the models whose merge reads the live base."""
    try:
        from peft.tuners.lora import LoraLayer
        from peft.utils import ModulesToSaveWrapper

        from .gguf_packed import is_gguf_dense_load, is_gguf_packed_model
        from .inkling2 import is_inkling2_config
        from ._qat_lora_merged_experts import MERGED_WEIGHT_HOOK
        from .qat_expert_stacks import _MERGE_BASE_HOOK
    except Exception:
        return frozenset()
    if (
        not isinstance(model, torch.nn.Module)
        or _merges_onto_dequantized_4bit(model)
        or is_gguf_packed_model(model)
        or is_gguf_dense_load(model)
        or is_inkling2_config(getattr(model, "config", None))
        or getattr(model, "_unsloth_reap_report", None)
        or any({MERGED_WEIGHT_HOOK, _MERGE_BASE_HOOK} & vars(m).keys() for m in model.modules())
    ):
        return frozenset()
    live = set()  # modules whose own weights the merge takes from the model
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            # An adapter that is switched off or already merged leaves its layer to the live weight.
            active = set(getattr(module, "active_adapters", None) or ())
            if getattr(module, "merged_adapters", None) or not active & set(module.lora_A):
                live.add(f"{name}." if name else "")
        elif isinstance(module, (torch.nn.Embedding, ModulesToSaveWrapper)):
            live.add(f"{name}.")
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            table = getattr(model, getter)()
        except Exception:
            continue
        live.update(f"{name}." for name, module in model.named_modules() if module is table)
    live = tuple(live)
    names = {
        name
        for name, param in model.named_parameters()
        # Norms, biases and scales are small, and trained ones are written from the model.
        if param.dim() >= 2
        and not param.requires_grad
        and ".lora_" not in name
        and not name.startswith(live)
    }
    return frozenset(names)


class WholeBaseNeeded(RuntimeError):
    """The writer's save read a weight `fsdp2_gathered(skip = ...)` left without data."""


# torch's own messages, not a path or a repository such as meta-llama/...
_READ_WITHOUT_DATA = re.compile(r"(?<![\w./-])[Mm]eta(?![\w/-]|\.\w)")


def _as_whole_base_needed(error):
    """`error`, or WholeBaseNeeded when it comes from a weight without data. Named by the writer alone: the other
    ranks get its message shortened, and must take the same decision."""
    cause = error
    while cause is not None:
        if _READ_WITHOUT_DATA.search(str(cause)):
            needed = WholeBaseNeeded(
                "Unsloth: this merge reads base weights that stayed on the cards."
            )
            needed.__cause__ = error
            return needed
        cause = cause.__cause__ or cause.__context__
    return error


def needs_the_whole_base(error):
    return WholeBaseNeeded.__name__ in f"{type(error).__name__}: {error}"


def merged_save_gather_options(model, save_method):
    """`fsdp2_gathered` options for save_pretrained_merged / push_to_hub_merged.

    merged_16bit reads its base weights from the 16-bit checkpoint and only the LoRA weights from the
    model, so the packed 4-bit base goes to the CPU like everything else.
    merged_4bit stages the packed base on the CPU too, keeps the adapters of 4-bit layers on their
    device, and `merge_4bit_lora_layer_by_layer` brings one packed layer at a time back there to merge.
    Either way rank 0's accelerator holds one gathered layer above its shards, not the whole base.
    A merged_16bit that dequantizes the live 4-bit base (`_merges_onto_dequantized_4bit`) and other
    export methods keep the previous placement."""
    if save_method in _MERGED_4BIT_METHODS:
        return dict(offload_to_cpu = offload_all_but_4bit_merge_operands(model), offload_4bit = True)
    if save_method == "merged_16bit" and not _merges_onto_dequantized_4bit(model):
        return dict(offload_to_cpu = True, offload_4bit = True)
    return dict(offload_to_cpu = True)


def merge_4bit_lora_layer_by_layer(model):
    """Writer, inside `fsdp2_gathered` with packed 4-bit weights staged on the CPU: merges each LoRA
    layer over such a base with PEFT's own `merge`, one layer at a time, on the device that weight
    was gathered on (where the merge ran before, so the requantized bytes are the same), then stages
    the merged weight back on the CPU. PEFT's `merge_and_unload` afterwards finds those layers merged
    and only unloads them. Returns the merged layers (see `unmerge_flags`); [] outside such a gather."""
    staged = _STAGED_4BIT[-1] if _STAGED_4BIT else None
    if not staged or not isinstance(model, torch.nn.Module):
        return []
    merged = []
    for module in model.modules():
        base_layer = getattr(module, "base_layer", None)
        if not isinstance(base_layer, torch.nn.Module) or not callable(
            getattr(module, "merge", None)
        ):
            continue
        weight = base_layer._parameters.get("weight", None)
        home = staged.get(id(weight)) if weight is not None else None
        if home is None:
            continue
        before = list(getattr(module, "merged_adapters", None) or ())
        try:
            base_layer._parameters["weight"] = _restage_4bit(weight, home)
            module.merge()
            result = base_layer._parameters.get("weight", None)
            if result is not None and getattr(result, "quant_state", None) is not None:
                result = _restage_4bit(result, "cpu")
                base_layer._parameters["weight"] = result
        except BaseException:
            base_layer._parameters["weight"] = weight
            # Layers merged earlier in this loop get their unmerged shards back from the gather too.
            if list(getattr(module, "merged_adapters", None) or ()) != before:
                merged.append((module, before))
            unmerge_flags(merged)
            raise
        if list(getattr(module, "merged_adapters", None) or ()) != before:
            merged.append((module, before))
    return merged


def unmerge_flags(merged):
    """Undo `merge_4bit_lora_layer_by_layer`'s bookkeeping when the export fails before it unloads:
    the gather puts the sharded (unmerged) base weights back, so the layers must not claim a merge."""
    for module, before in merged:
        module.merged_adapters[:] = before


def fsdp2_gather_active():
    return bool(_ACTIVE)


_EXPORT_COUNTER = {}
_GIB = 1024**3


def _reshard_units(units):
    for unit in units:
        if hasattr(unit, "reshard"):
            unit.reshard()


def _gathered_host_bytes(
    model,
    trainable_only = False,
    include = None,
    offload_to_cpu = True,
    offload_4bit = False,
    skip = None,
):
    """Bytes `fsdp2_gathered` with these options leaves in the writer's host RAM: every selected
    sharded parameter it moves to the CPU, at its full (global) size."""
    DTensor = _dtensor_class()
    if DTensor is None:
        return 0
    # Reshards first so the count matches what the gather finds.
    _reshard_units(fsdp2_units(model))
    total = 0
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen or not isinstance(param, DTensor) or _is_absmax_holder(name, param):
            continue
        seen.add(id(param))
        if skip and name in skip:
            continue
        if trainable_only and not param.requires_grad and not (include and include(name, param)):
            continue
        offload = offload_to_cpu(name, param) if callable(offload_to_cpu) else offload_to_cpu
        if not offload:
            continue
        if getattr(param, "quant_state", None) is not None and not offload_4bit:
            continue
        total += param.numel() * param.element_size()
    return total


def _cgroup_available_bytes():
    """Bytes left under this process's cgroup memory limits (v2 memory.max - memory.current over the
    cgroup and its parents, v1 memory.limit_in_bytes - memory.usage_in_bytes), or None without one.
    A container (Docker, Kubernetes, Kaggle, Colab) is killed at its limit, not at host RAM."""
    from .._cgroup_path import cgroup_path_in_mount

    def read(path):
        try:
            with open(path, encoding = "utf-8") as f:
                value = f.read().strip()
            return None if value == "max" else int(value)
        except Exception:
            return None

    left = []
    try:
        with open("/proc/self/cgroup", encoding = "utf-8") as f:
            lines = f.read().splitlines()
    except Exception:
        return None
    for line in lines:
        hierarchy, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        if hierarchy == "0" and controllers == "":
            path = cgroup_path_in_mount("/sys/fs/cgroup", path)
            parts = [p for p in path.split("/") if p]
            for depth in range(len(parts), -1, -1):
                base = os.path.join("/sys/fs/cgroup", *parts[:depth])
                limit, used = (
                    read(os.path.join(base, "memory.max")),
                    read(os.path.join(base, "memory.current")),
                )
                if limit is not None and used is not None:
                    left.append(limit - used)
        elif "memory" in controllers.split(","):
            # A limit may sit on any ancestor (/job over /job/worker): every level counts, as in v2.
            path = cgroup_path_in_mount("/sys/fs/cgroup/memory", path)
            parts = [p for p in path.split("/") if p]
            for depth in range(len(parts), -1, -1):
                base = os.path.join("/sys/fs/cgroup/memory", *parts[:depth])
                limit = read(os.path.join(base, "memory.limit_in_bytes"))
                used = read(os.path.join(base, "memory.usage_in_bytes"))
                if limit is not None and used is not None and limit < (1 << 60):
                    left.append(limit - used)
    return max(0, min(left)) if left else None


def _host_available_bytes():
    """Host RAM this process could still allocate, or None when it cannot be read."""
    available = None
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except Exception:
        pass
    if available is None:
        try:
            with open("/proc/meminfo", encoding = "utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        available = int(line.split()[1]) * 1024
                        break
        except Exception:
            pass
    cgroup = _cgroup_available_bytes()
    if cgroup is not None:
        available = cgroup if available is None else min(available, cgroup)
    return available


def _accelerator_convert_bytes(
    gathered,
    baked = 0,
    extra = 0,
):
    # The gathered weights stay alive while the convert allocates their quantized copies (int8 of
    # 16-bit weights is half their size, int4 a quarter), so both must fit at once. Baked MoE QAT
    # stacks are full-size 16-bit copies beside the kept originals (`_module_tree_kept`); `extra` is
    # what the bake adds beyond the gathered weights (_qat_bake_extra_bytes).
    baked = min(max(baked, 0), gathered)
    return gathered + (gathered - baked) // 2 + baked + max(extra, 0)


# Peak temporaries of one stack's bake per byte of the stack; stacks bake one at a time. Measured on
# CUDA for bf16 stacks: int4 7.1x, fp8 5.5x, NVFP4 14.3x (MX fp4 7.1x on CPU).
_QAT_BAKE_WORKSPACE = 8
_QAT_BAKE_WORKSPACE_FP4 = 16


def _qat_bake_workspace(quantizer):
    name = type(quantizer).__name__
    return _QAT_BAKE_WORKSPACE_FP4 if name.startswith(("NVFP4", "MX")) else _QAT_BAKE_WORKSPACE


def _qat_bake_extra_bytes(model, host_offload = None):
    """Bytes a torchao export's MoE QAT bake allocates beyond the gathered weights: baked copies of
    replicated (not sharded, so not gathered) expert stacks, plus the largest stack's bake workspace.
    With `host_offload` (the gather's `offload_to_cpu`), only what is allocated in host RAM: the bake
    runs where each stack sits."""
    try:
        from .qat_expert_stacks import _HOOKS
    except Exception:
        return 0
    replicated, workspace = 0, 0
    seen = set()
    for module in model.modules():
        plan = module.__dict__.get(_HOOKS)
        if not plan:
            continue
        for name, (quantizer, _) in plan.items():
            param = module._parameters.get(name)
            if param is None or id(param) in seen:
                continue
            seen.add(id(param))
            sharded = _is_dtensor_param(param)
            if host_offload is not None and not (
                bool(host_offload) if sharded else param.device.type == "cpu"
            ):
                continue
            size = param.numel() * param.element_size()
            workspace = max(workspace, _qat_bake_workspace(quantizer) * size)
            if not sharded:
                replicated += size
    return replicated + workspace


def _is_dtensor_param(param):
    DTensor = _dtensor_class()
    return DTensor is not None and isinstance(param, DTensor)


def _qat_baked_stack_bytes(model):
    """Full (global) bytes of the MoE QAT expert stacks a torchao export bakes into copies."""
    try:
        from .qat_expert_stacks import _HOOKS
    except Exception:
        return 0
    total = 0
    seen = set()
    for module in model.modules():
        plan = module.__dict__.get(_HOOKS)
        if not plan:
            continue
        for name in plan:
            param = module._parameters.get(name)
            # Only sharded parameters are gathered (`_gathered_host_bytes`).
            if param is None or id(param) in seen or not _is_dtensor_param(param):
                continue
            seen.add(id(param))
            total += param.numel() * param.element_size()
    return total


def gather_on_accelerator_if_it_fits(model):
    """`fsdp2_gathered` options for an export that quantizes the weights in place, where they sit
    (torchao's QAT convert). On one GPU they sit on the GPU, so the writer keeps the gathered weights
    on its accelerator when they fit there (with 1 GiB or 10% of the card spare), and the checkpoint
    is the one a single GPU writes. Otherwise they go to the CPU as for any other export."""
    on_cpu = dict(offload_to_cpu = True, offload_4bit = True, converts_in_place = True)
    if not isinstance(model, torch.nn.Module):
        return on_cpu
    DTensor = _dtensor_class()
    _reshard_units(fsdp2_units(model))
    param = next(
        (p for p in model.parameters() if DTensor is not None and isinstance(p, DTensor)),
        None,
    )
    if param is None:
        return on_cpu
    device = param.to_local().device
    mesh_type = param.device_mesh.device_type
    if device.type == "cpu" and mesh_type != "cpu":
        # CPUOffloadPolicy keeps the shards on the host; the model still computes on the mesh device.
        try:
            device = torch.device(mesh_type, getattr(torch, mesh_type).current_device())
        except Exception:
            return on_cpu
    if device.type == "cpu":
        return on_cpu
    try:
        free, total = getattr(torch, device.type).mem_get_info(device)
    except Exception:
        return on_cpu
    need = _accelerator_convert_bytes(
        _gathered_host_bytes(model, offload_to_cpu = True, offload_4bit = True),
        _qat_baked_stack_bytes(model),
        _qat_bake_extra_bytes(model),
    )
    if need + max(_GIB, total // 10) > free:
        if mesh_writer_rank(model) == (_dist().get_rank() if _dist() is not None else 0):
            print(
                f"Unsloth: FSDP2 export: the gathered model and its converted copy ({need / _GIB:.1f} GiB) do not fit the "
                f"{free / _GIB:.1f} GiB free on {device}, so it is gathered to the CPU and converted "
                f"one module at a time on {device}."
            )
        # Not on the CPU: CUDA computes torchao's `scale = max / 7.5` as max * (1 / 7.5), the CPU
        # divides, and for fp32 weights the two differ in the last bit of most scales.
        return dict(on_cpu, convert_on = device)
    return dict(offload_to_cpu = False, offload_4bit = False, converts_in_place = True)


def _host_ram_refusal(
    method,
    need,
    what = "gathered weights",
):
    """None when `need` gathered bytes fit this host's available RAM, else the refusal message."""
    if os.environ.get("UNSLOTH_FSDP2_EXPORT_SKIP_RAM_CHECK", "0") == "1":
        return None
    available = _host_available_bytes()
    if available is None:
        return None
    headroom = max(2 * _GIB, need // 10)
    if need + headroom <= available:
        return None
    return (
        f"Unsloth: `{method}` under FSDP2 gathers the whole model into the host RAM of the rank that "
        f"exports: that needs about {(need + headroom) / _GIB:.1f} GiB ({need / _GIB:.1f} GiB of "
        f"{what} + {headroom / _GIB:.1f} GiB headroom), but only {available / _GIB:.1f} GiB "
        "is available. Save the adapter with `model.save_pretrained(save_directory)` (it gathers only "
        "the LoRA weights), then in a single process load that folder with "
        f"`FastLanguageModel.from_pretrained` and call `{method}` there. Set "
        "UNSLOTH_FSDP2_EXPORT_SKIP_RAM_CHECK=1 to export anyway."
    )


def _share_from_writer(
    dist,
    writer,
    writer_rank,
    tag,
    payload = None,
):
    """The writer's `payload` on every rank, passed through the default store (not a collective,
    so a rank may wait for it as long as an export takes). Without a store, None off the writer."""
    from . import _store_codec

    try:
        store = dist.distributed_c10d._get_default_store()
    except Exception:
        store = None
    if store is None:
        return payload if writer else None
    counter = _EXPORT_COUNTER.setdefault(writer_rank, {})
    counter[tag] = counter.get(tag, 0) + 1
    key = f"unsloth_fsdp2_export_r{writer_rank}_{tag}_{counter[tag]}"
    if writer:
        try:
            store.set(key, _store_codec.encode(payload))
        finally:
            _handshake_done(dist, store)
        return payload
    try:
        store.wait([key], _save_timeout())
        value = store.get(key)
    finally:
        _handshake_done(dist, store)
    try:
        return _store_codec.decode(value)
    except ValueError:
        return (
            ("error", "the writer left an unreadable result in the store")
            if tag == "result"
            else None
        )


@contextlib.contextmanager
def _module_tree_kept(model):
    """Puts back every submodule an export swapped out in place (torchao's QAT convert replaces
    each fake-quantized Linear), and the config's quantization_config, so the writer's model stays
    the sharded model the other ranks hold. The swapped-in modules only carried gathered weights."""
    saved = [(module, dict(module._modules)) for module in model.modules()]
    # The export bakes MoE QAT expert stacks and empties their hook plans: the writer keeps fake quantizing them
    # afterwards, as the other ranks do.
    from . import qat_expert_stacks

    qat_hooks = qat_expert_stacks._HOOKS
    plans = [
        (m, dict(m.__dict__[qat_hooks]), dict(m._parameters))
        for m in model.modules()
        if m.__dict__.get(qat_hooks)
    ]
    # ...and bakes them into copies, never into a parameter the writer keeps training (replicated / aliased stacks).
    bake_scope = qat_expert_stacks.bake_out_of_place()
    config = getattr(model, "config", None)
    missing = object()
    quantization_config = (
        config.__dict__.get("quantization_config", missing) if config is not None else missing
    )
    thinker = getattr(config, "thinker_config", None)
    tied_configs = []
    seen_configs = set()
    for cfg in (
        config,
        getattr(config, "text_config", None),
        thinker,
        getattr(thinker, "text_config", None),
    ):
        if cfg is not None and id(cfg) not in seen_configs:
            seen_configs.add(id(cfg))
            tied_configs.append((cfg, cfg.__dict__.get("tie_word_embeddings", missing)))
    bake_scope.__enter__()
    try:
        yield
    finally:
        bake_scope.__exit__(None, None, None)
        for module, plan, params in plans:
            module.__dict__[qat_hooks].update(plan)
            module._parameters.update(params)
        for module, children in saved:
            current = module._modules
            if current.keys() != children.keys() or any(
                current[k] is not v for k, v in children.items()
            ):
                current.clear()
                current.update(children)
        if config is not None:
            if quantization_config is missing:
                config.__dict__.pop("quantization_config", None)
            else:
                config.__dict__["quantization_config"] = quantization_config
        for cfg, prior_tied in tied_configs:
            if prior_tied is missing:
                cfg.__dict__.pop("tie_word_embeddings", None)
            else:
                cfg.__dict__["tie_word_embeddings"] = prior_tied


@contextlib.contextmanager
def _torchao_convert_device(device):
    """While set, unsloth's in-place torchao QAT convert moves each module it converts to `device`,
    converts it there and moves it back (`_convert_torchao_model`)."""
    if device is None:
        yield
        return
    from . import _utils

    _utils._TORCHAO_CONVERT_DEVICE.append(device)
    try:
        yield
    finally:
        _utils._TORCHAO_CONVERT_DEVICE.pop()


def fsdp2_export_on_writer(
    model,
    run,
    method,
    trainable_only = False,
    include = None,
    offload_to_cpu = True,
    offload_4bit = False,
    convert_on = None,
    converts_in_place = False,
    skip = None,
):
    """Every rank must call it. The writer checks gathered weights fit its host RAM (all ranks
    refuse if not), gathers to CPU, alone runs the single-process export; others wait on the
    store; all return or raise with the writer."""
    dist = _dist()
    rank = dist.get_rank() if dist is not None else 0
    writer_rank = mesh_writer_rank(model)
    writer = rank == writer_rank
    refusal = None
    if writer:
        need = _gathered_host_bytes(
            model, trainable_only, include, offload_to_cpu, offload_4bit, skip
        )
        what = "gathered weights"
        if converts_in_place:
            need, what = (
                _accelerator_convert_bytes(
                    need,
                    _qat_baked_stack_bytes(model) if isinstance(model, torch.nn.Module) else 0,
                    _qat_bake_extra_bytes(model, offload_to_cpu)
                    if isinstance(model, torch.nn.Module)
                    else 0,
                ),
                "gathered weights and their converted copy",
            )
        refusal = _host_ram_refusal(method, need, what)
    if dist is not None:
        refusal = _share_from_writer(dist, writer, writer_rank, "fit", refusal)
    if refusal:
        raise RuntimeError(refusal)
    if writer:
        print(
            f"Unsloth: FSDP2 {method}: gathering the "
            + ("trainable" if trainable_only else "sharded")
            + f" weights to rank {writer_rank}, which exports alone; the other ranks wait for it."
        )
    outcome = None
    error = None
    try:
        with fsdp2_gathered(
            model,
            trainable_only = trainable_only,
            offload_to_cpu = offload_to_cpu,
            include = include,
            offload_4bit = offload_4bit,
            skip = skip,
        ) as gathered_writer:
            if gathered_writer is not False:
                try:
                    with _module_tree_kept(model), _torchao_convert_device(convert_on):
                        outcome = ("ok", run())
                except BaseException as e:
                    e = _as_whole_base_needed(e) if skip else e
                    error = e
                    outcome = ("error", f"{type(e).__name__}: {e}")
                if dist is not None:
                    # Published before the gather's own release, so it is there once the others wake.
                    _share_from_writer(dist, True, writer_rank, "result", outcome)
    except BaseException as e:
        if writer and outcome is None and dist is not None:
            # The gather itself failed on the writer: do not leave the others waiting for a result.
            _share_from_writer(
                dist, True, writer_rank, "result", ("error", f"{type(e).__name__}: {e}")
            )
        elif not writer and dist is not None and isinstance(e, WriterFailed):
            # The writer failed and published its result: read it, so the next export's keys line
            # up, and report the export's own error.
            failed = _share_from_writer(dist, False, writer_rank, "result")
            if failed is not None and failed[0] == "error":
                raise RuntimeError(
                    f"Unsloth: `{method}` failed on rank {writer_rank}, the FSDP2 rank that "
                    "exports: " + failed[1]
                ) from e
        raise
    if error is not None:
        raise error
    if writer or dist is None:
        return outcome[1] if outcome else None
    outcome = _share_from_writer(dist, False, writer_rank, "result")
    if outcome is None:
        return None
    if outcome[0] == "error":
        raise RuntimeError(
            f"Unsloth: `{method}` failed on rank {writer_rank}, the FSDP2 rank that exports: "
            + outcome[1]
        )
    return outcome[1]


_DCP_DEPTH = [0]
_ADAPTER_ONLY = [0]
_MODEL_STATE_FUNCTIONS = (
    "get_model_state_dict",
    "set_model_state_dict",
    "get_state_dict",
    "set_state_dict",
)
_DCP_FUNCTIONS = (
    "get_model_state_dict",
    "set_model_state_dict",
    "get_state_dict",
    "set_state_dict",
    "get_optimizer_state_dict",
    "set_optimizer_state_dict",
)


def _drops_frozen_weights(kwargs):
    """Only adapter-only state dicts (accelerate's `adapter_only` path, or an explicit
    `ignore_frozen_params`) may skip the QuantState: they never keep the frozen 4-bit weights. A full
    DCP checkpoint still needs it to dequantize them."""
    if _ADAPTER_ONLY[0]:
        return True
    return bool(getattr(kwargs.get("options", None), "ignore_frozen_params", False))


def _linear4bit_class():
    # unsloth_zoo's stub (no bitsandbytes) yields an instance; isinstance on it raises TypeError.
    try:
        from bitsandbytes.nn import Linear4bit
    except Exception:
        return None
    return Linear4bit if isinstance(Linear4bit, type) else None


def _has_sharded_4bit(args, kwargs):
    """A Linear4bit whose weight FSDP2 made a DTensor: DCP cannot resolve `weight.absmax` on it at all,
    so keeping bitsandbytes' entries only raises (Trainer.save_model -> accelerate get_state_dict)."""
    model = args[0] if args else kwargs.get("model", None)
    DTensor = _dtensor_class()
    if DTensor is None or not isinstance(model, torch.nn.Module):
        return False
    Linear4bit = _linear4bit_class()
    if Linear4bit is None:
        return False
    return any(
        isinstance(m, Linear4bit) and isinstance(getattr(m, "weight", None), DTensor)
        for m in model.modules()
    )


def _has_native_replicated_4bit(args, kwargs):
    """Replicated Linear4bit weights keep weight.absmax and quant_state keys that strict DCP rejects."""
    model = args[0] if args else kwargs.get("model", None)
    if not isinstance(model, torch.nn.Module) or not getattr(model, "_unsloth_fsdp2_native", False):
        return False
    DTensor = _dtensor_class()
    Linear4bit = _linear4bit_class()
    if Linear4bit is None:
        return False
    return any(
        isinstance(m, Linear4bit)
        and not (DTensor is not None and isinstance(getattr(m, "weight", None), DTensor))
        for m in model.modules()
    )


def _wrap_accelerate_adapter_only():
    try:
        import accelerate.utils.fsdp_utils as fsdp_utils
    except Exception:
        return
    for name in ("_get_model_state_dict", "_set_model_state_dict"):
        fn = getattr(fsdp_utils, name, None)
        if fn is None or getattr(fn, "_unsloth_adapter_only_flag", False):
            continue

        @functools.wraps(fn)
        def wrapper(
            *args,
            _fn = fn,
            **kwargs,
        ):
            if not kwargs.get("adapter_only", False):
                return _fn(*args, **kwargs)
            _ADAPTER_ONLY[0] += 1
            try:
                return _fn(*args, **kwargs)
            finally:
                _ADAPTER_ONLY[0] -= 1

        wrapper._unsloth_adapter_only_flag = True
        setattr(fsdp_utils, name, wrapper)


def install_dcp_frozen_table_state_dict():
    """Frozen lookup tables (UNSLOTH_FROZEN_TABLE=ram / disk) are read from their own checkpoint files: never in a
    torch.distributed.checkpoint model state dict (saved or loaded), and their checkpoint names are no module
    attributes (get_model_state_dict would raise AttributeError). Wraps the model state dict functions to hide them
    (fsdp2_native.frozen_tables_hidden); needs nothing but torch. Idempotent."""
    try:
        import torch.distributed.checkpoint.state_dict as dcp_state_dict
    except Exception:
        return False
    for name in _MODEL_STATE_FUNCTIONS:
        fn = getattr(dcp_state_dict, name, None)
        if fn is None or getattr(fn, "_unsloth_frozen_tables_patched", False):
            continue

        @functools.wraps(fn)
        def wrapper(
            *args,
            _fn = fn,
            **kwargs,
        ):
            model = args[0] if args else kwargs.get("model")
            if not isinstance(model, torch.nn.Module):
                return _fn(*args, **kwargs)
            with _frozen_tables_hidden(model):
                return _fn(*args, **kwargs)

        wrapper._unsloth_frozen_tables_patched = True
        setattr(dcp_state_dict, name, wrapper)
    return True


def install_dcp_bnb_state_dict():
    """torch.distributed.checkpoint resolves every state dict key as an attribute path, and
    bitsandbytes' `weight.absmax` / `weight.quant_state.bitsandbytes__nf4` entries are not one
    (AttributeError in `_get_fqns`). That breaks every FSDP2 Trainer adapter checkpoint of a 4-bit
    model. Inside adapter-only DCP calls (`_drops_frozen_weights`) Linear4bit reports just its weight
    and bias; the QuantState is unchanged in memory. A full DCP state dict of a sharded 4-bit model is
    built the same way and then gets bitsandbytes' entries back under their usual keys
    (`_add_quant_state_entries`), which loading drops again. Other DCP calls are untouched."""
    install_dcp_frozen_table_state_dict()  # with or without bitsandbytes
    try:
        import torch.distributed.checkpoint.state_dict as dcp_state_dict
    except Exception:
        return False
    Linear4bit = _linear4bit_class()
    if Linear4bit is None:
        return False
    _wrap_accelerate_adapter_only()
    original_save = Linear4bit._save_to_state_dict
    if getattr(original_save, "_unsloth_fsdp2_patched", False):
        return True

    @functools.wraps(original_save)
    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if _DCP_DEPTH[0]:
            return torch.nn.Module._save_to_state_dict(self, destination, prefix, keep_vars)
        return original_save(self, destination, prefix, keep_vars)

    _save_to_state_dict._unsloth_fsdp2_patched = True
    Linear4bit._save_to_state_dict = _save_to_state_dict

    def _wrap(fn, name):
        def _body(*args, **kwargs):
            adapter_only = _drops_frozen_weights(kwargs)
            model = args[0] if args else kwargs.get("model")
            # Sharded 4-bit absmax: whole while the QuantState entries are written or restored (model
            # state only: optimizer-only calls never touch the QuantState).
            needs_scales = not adapter_only and "optimizer" not in name
            options = kwargs.get("options", None)
            offload = bool(getattr(options, "cpu_offload", False))
            # A full, CPU-offloaded state dict lands on rank 0 only: the others just take part.
            keep = not (
                name.startswith("get_")
                and offload
                and bool(getattr(options, "full_state_dict", False))
                and _dist() is not None
                and _dist().get_rank() != 0
            )
            with _full_absmax(
                model,
                enabled = needs_scales,
                device = "cpu" if offload else None,
                keep = keep,
            ):
                return _dcp_body(adapter_only, *args, **kwargs)

        def _dcp_body(adapter_only, *args, **kwargs):
            full_4bit = not adapter_only and _has_sharded_4bit(args, kwargs)
            if not (adapter_only or full_4bit):
                if name.startswith("set_") and _has_native_replicated_4bit(args, kwargs):
                    args, kwargs = _without_quant_state_entries(name, args, kwargs)
                return fn(*args, **kwargs)
            if full_4bit and name.startswith("set_"):
                args, kwargs = _without_quant_state_entries(name, args, kwargs)
            _DCP_DEPTH[0] += 1
            try:
                out = fn(*args, **kwargs)
            finally:
                _DCP_DEPTH[0] -= 1
            if full_4bit and name in ("get_model_state_dict", "get_state_dict"):
                model = args[0] if args else kwargs.get("model")
                state_dict = out[0] if name == "get_state_dict" else out
                _add_quant_state_entries(model, state_dict, kwargs.get("options", None))
            return out

        wrapper = functools.wraps(fn)(_body)
        wrapper._unsloth_fsdp2_patched = True
        return wrapper

    for name in _DCP_FUNCTIONS:
        fn = getattr(dcp_state_dict, name, None)
        if fn is not None and not getattr(fn, "_unsloth_fsdp2_patched", False):
            setattr(dcp_state_dict, name, _wrap(fn, name))
    return True


def _linear4bit_entries(model):
    """(state dict key prefix, module) of every bitsandbytes Linear4bit with a QuantState, keyed the way
    torch.distributed.checkpoint names them (no torch.compile `_orig_mod.` segment)."""
    Linear4bit = _linear4bit_class()
    if Linear4bit is None:
        return []
    entries = []
    for name, module in model.named_modules():
        if not isinstance(module, Linear4bit):
            continue
        if getattr(getattr(module, "weight", None), "quant_state", None) is None:
            continue
        prefix = name.replace("_orig_mod.", "")
        entries.append((prefix + "." if prefix else "", module))
    return entries


def _add_quant_state_entries(model, state_dict, options):
    """A full (not adapter-only) DCP state dict of a sharded 4-bit model: DCP cannot name bitsandbytes'
    `weight.absmax` / `weight.quant_state.*` entries (they are not attribute paths of a DTensor), so
    they are built without them and added here, next to each packed weight the dict holds. Without them
    the packed bytes cannot be dequantized after a reload. The QuantState is replicated on every rank."""
    if not isinstance(state_dict, dict) or not isinstance(model, torch.nn.Module):
        return
    cpu = bool(getattr(options, "cpu_offload", False))
    for prefix, module in _linear4bit_entries(model):
        if prefix + "weight" not in state_dict:
            continue
        for key, value in module.weight.quant_state.as_dict(packed = True).items():
            value = value.detach()
            state_dict[prefix + "weight." + key] = value.cpu() if cpu else value


_LEGACY_4BIT_NOTICE = [False]
logger = logging.getLogger(__name__)


def _as_bytes(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


_BYTE_CHECK_CHUNK = 64 << 20


def _equal_bytes(a, b):
    """torch.equal of flat uint8 views, no second full copy: in place on one device, else bounded
    slices on the loaded tensor's device so a host checkpoint never lands on the accelerator."""
    if a.numel() != b.numel():
        return False
    if a.device == b.device:
        return torch.equal(a, b)
    for start in range(0, a.numel(), _BYTE_CHECK_CHUNK):
        end = start + _BYTE_CHECK_CHUNK
        if not torch.equal(a[start:end].to(b.device), b[start:end]):
            return False
    return True


def _same_packed_bytes(live, loaded, dist, broadcast):
    """Whether loaded packed 4-bit bytes equal the live weight; all ranks gather it, only ranks
    holding loaded data compare (rank 0 if broadcast) on the gathered weight's device so
    placeholders are never read; one collective makes all ranks raise or keep loading together."""
    DTensor = _dtensor_class()
    mesh = None
    if DTensor is not None and isinstance(live, DTensor):
        mesh = live.device_mesh
        live = _gather_full(live, DTensor)
    same = False
    error = None
    if not broadcast or dist.get_rank() == 0:
        # Errors here count as a mismatch in the verdict, so peers fail instead of hanging.
        try:
            if DTensor is not None and isinstance(loaded, DTensor):
                loaded = loaded.full_tensor()
            if isinstance(loaded, torch.Tensor) and "meta" not in (
                live.device.type,
                loaded.device.type,
            ):
                same = _equal_bytes(_as_bytes(live), _as_bytes(loaded))
        except Exception as caught:
            error, same = caught, False
    if broadcast:
        verdict = [same]
        dist.broadcast_object_list(verdict, src = 0)
        same = bool(verdict[0])
    elif dist is not None and mesh is not None:
        differs = torch.tensor([0 if same else 1], dtype = torch.int32, device = live.device)
        mesh_all_reduce(differs, mesh, dist)
        same = int(differs.item()) == 0
    if error is not None:
        raise error
    return bool(same)


def _restore_quant_state(model, state_dict, options):
    """Loading a full DCP state dict: the saved QuantState entries (`_add_quant_state_entries`) are
    copied into each live QuantState in place, so the packed bytes DCP loads are dequantized with the
    scales they were saved with. A saved QuantState that does not fit the live one (other shape,
    blocksize, quant type or nesting) raises instead of pairing the bytes with the wrong scales, as
    does one without its packed weight unless strict=False (DCP keeps the live bytes then). With
    `broadcast_from_rank0` only rank 0 holds the entries and sends them to the others."""
    entries = _linear4bit_entries(model)
    if not entries:
        return
    dist = _dist()
    broadcast = dist is not None and bool(getattr(options, "broadcast_from_rank0", False))
    if not isinstance(state_dict, dict):
        state_dict = {}
    if broadcast:
        # Object broadcast: CPU tensors cannot use NCCL; objects stage on the backend's device.
        has = [
            any(
                k == prefix + "weight" or k.startswith(prefix + "weight.")
                for prefix, _ in entries
                for k in state_dict
            )
        ]
        dist.broadcast_object_list(has, src = 0)
        if not has[0]:
            return
    from bitsandbytes.functional import QuantState

    strict = bool(getattr(options, "strict", True)) if options is not None else True
    owns = not broadcast or dist.get_rank() == 0
    orphans = []
    for prefix, module in entries:
        live = module.weight.quant_state
        head = prefix + "weight."
        saved = {
            k[len(head) :]: v
            for k, v in state_dict.items()
            if k.startswith(head) and isinstance(v, torch.Tensor)
        }
        loads_weight = head[:-1] in state_dict
        if broadcast:
            # Only rank 0 holds entries; peer placeholders are replaced, never copied to host.
            payload = [None]
            if owns:
                payload = [(loads_weight, {k: v.detach().cpu() for k, v in saved.items()})]
            dist.broadcast_object_list(payload, src = 0)
            loads_weight, saved = payload[0]
        if not saved:
            if loads_weight:
                # Pre-QuantState checkpoints: live scales apply only if the saved bytes match.
                same = _same_packed_bytes(
                    module.weight, state_dict.get(head[:-1]) if owns else None, dist, broadcast
                )
                if not same:
                    raise ValueError(
                        f"Unsloth: the checkpoint holds the 4-bit weight `{head[:-1]}` but none of "
                        "its quantization state (`weight.absmax`, `weight.quant_state.*`), and its "
                        "packed bytes differ from the model's, so they cannot be dequantized "
                        "correctly. Save the full state dict again with Unsloth, or load it without "
                        "the frozen 4-bit base weights."
                    )
                if not _LEGACY_4BIT_NOTICE[0]:
                    _LEGACY_4BIT_NOTICE[0] = True
                    logger.info(
                        "Unsloth: the checkpoint has 4-bit weights without their quantization state "
                        "(saved by an older Unsloth); their packed bytes match the model's, so its "
                        "quantization state is kept."
                    )
            continue
        if not loads_weight:
            if strict:
                raise ValueError(
                    f"Unsloth: the state dict has the 4-bit quantization state of `{head[:-1]}` but "
                    "not its packed weight. Load the weight with it, or pass strict=False to keep "
                    "the model's own weight and quantization state."
                )
            orphans.append(head[:-1])
            continue
        expected = set(live.as_dict(packed = True))
        saved_nested = any(k.startswith("nested_") for k in saved)
        if saved_nested != bool(live.nested):
            raise ValueError(
                f"Unsloth: the checkpoint's 4-bit quantization state for `{head[:-1]}` (nested "
                f"{saved_nested}) does not match the model's (nested {bool(live.nested)}). Load it "
                "into a model quantized with the same bitsandbytes settings "
                "(bnb_4bit_use_double_quant)."
            )
        if set(saved) != expected:
            raise ValueError(
                f"Unsloth: the checkpoint's 4-bit quantization state for `{head[:-1]}` has entries "
                f"{sorted(saved)}, the model's has {sorted(expected)}."
            )
        loaded = QuantState.from_dict(saved, device = live.absmax.device)
        pairs = [("absmax", loaded.absmax, live.absmax), ("code", loaded.code, live.code)]
        if live.nested:
            pairs += [
                ("offset", loaded.offset, live.offset),
                ("state2.absmax", loaded.state2.absmax, live.state2.absmax),
                ("state2.code", loaded.state2.code, live.state2.code),
            ]
        same = (
            loaded.quant_type == live.quant_type
            and loaded.blocksize == live.blocksize
            and loaded.nested == live.nested
            and tuple(loaded.shape) == tuple(live.shape)
            and loaded.dtype == live.dtype
            and (not live.nested or loaded.state2.blocksize == live.state2.blocksize)
            and all(
                isinstance(a, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype
                for _, a, b in pairs
            )
        )
        if not same:
            raise ValueError(
                f"Unsloth: the checkpoint's 4-bit quantization state for `{head[:-1]}` does not "
                "match the model's (shape, blocksize, quant type or nesting differ)."
            )
        with torch.no_grad():
            for _, a, b in pairs:
                b.copy_(a.to(b.device))
    if orphans and owns:
        import warnings
        warnings.warn(
            f"Unsloth: skipped the 4-bit quantization state of {', '.join(orphans)}: the state dict "
            "does not have the packed weight, so the model keeps its own weight and quantization "
            "state.",
            stacklevel = 3,
        )


# Every key `QuantState.as_dict(packed = True)` can write, so skipped metadata never reaches DCP.
_QUANT_STATE_KEYS = frozenset(
    (
        "absmax",
        "quant_map",
        "nested_absmax",
        "nested_quant_map",
        "quant_state.bitsandbytes__nf4",
        "quant_state.bitsandbytes__fp4",
    )
)


def _without_quant_state_entries(name, args, kwargs):
    """Loading: the entries `_add_quant_state_entries` wrote are restored into the live QuantState
    (`_restore_quant_state`) and then dropped, as DCP would reject them as unexpected keys."""
    model = args[0] if args else kwargs.get("model")
    if not isinstance(model, torch.nn.Module):
        return args, kwargs
    drop = set()
    for prefix, module in _linear4bit_entries(model):
        drop.update(
            prefix + "weight." + key
            for key in _QUANT_STATE_KEYS.union(module.weight.quant_state.as_dict(packed = True))
        )
    if not drop:
        return args, kwargs
    if name == "set_model_state_dict" and len(args) > 1:
        loading = args[1]
    else:
        loading = kwargs.get("model_state_dict")
    if name in ("set_model_state_dict", "set_state_dict"):
        _restore_quant_state(model, loading, kwargs.get("options", None))

    def strip(state_dict):
        if not isinstance(state_dict, dict) or not drop.intersection(state_dict):
            return state_dict
        return {k: v for k, v in state_dict.items() if k not in drop}

    if name == "set_model_state_dict":
        if len(args) > 1:
            args = (args[0], strip(args[1])) + tuple(args[2:])
        elif "model_state_dict" in kwargs:
            kwargs = dict(kwargs, model_state_dict = strip(kwargs["model_state_dict"]))
    elif "model_state_dict" in kwargs:
        kwargs = dict(kwargs, model_state_dict = strip(kwargs["model_state_dict"]))
    return args, kwargs


def _in_backward():
    if torch.compiler.is_compiling():
        return False
    try:
        return torch._C._current_graph_task_id() != -1
    except Exception:
        return False


def model_mesh(model):
    """Mesh shard_model recorded, else first DTensor param's; None means default world group."""
    mesh = model.__dict__.get("_unsloth_fsdp2_mesh", None)
    if mesh is not None:
        return mesh
    DTensor = _dtensor_class()
    if DTensor is None:
        return None
    for p in model.parameters():
        if isinstance(p, DTensor):
            return p.device_mesh
    return None


def mesh_all_reduce(tensor, mesh, dist):
    """One all_reduce per mesh dim sums an HSDP mesh whole; a sub-mesh reduces only over its own ranks."""
    if mesh is None:
        dist.all_reduce(tensor)
        return dist.get_world_size()
    for dim in range(mesh.ndim):
        dist.all_reduce(tensor, group = mesh.get_group(dim))
    return mesh.size()


def _sync_replicated_grads(
    params,
    dist,
    mesh = None,
    buffers = None,
    pending = None,
):
    """Average in float32; absent ranks contribute zero, globally unused grads stay None."""
    groups = {}
    for p in params:
        dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        groups.setdefault((str(p.device), dtype), []).append(p)
    for (device, dtype), group in groups.items():
        # Across dp, an external TP DTensor represents matching local slices.
        sizes = [_local_tensor(p).numel() for p in group]
        total = sum(sizes)
        key = tuple((id(p), n) for p, n in zip(group, sizes))
        cached = buffers.get((device, dtype)) if buffers is not None else None
        if cached is not None and cached[0] == key:
            flat = cached[1]
        else:
            flat = torch.empty(total + len(group), dtype = dtype, device = group[0].device)
            if buffers is not None:
                buffers[(device, dtype)] = (key, flat)
        grads = [_local_tensor(p.grad) for p in group]
        extra = [pending.get(id(p)) if pending else None for p in group]
        local_all = all(g is not None or e is not None for g, e in zip(grads, extra))
        flags = flat[total:]
        if local_all:
            flags.fill_(1)
        else:
            flags.zero_()
        offset = 0
        for i, (g, e, n) in enumerate(zip(grads, extra, sizes)):
            if g is not None or e is not None:
                if g is None:
                    flat[offset : offset + n].copy_(e.reshape(-1))
                else:
                    flat[offset : offset + n].copy_(g.detach().reshape(-1))
                    if e is not None:
                        flat[offset : offset + n].add_(e.reshape(-1))
                if not local_all:
                    # Python scalar assignment would synchronize CUDA.
                    flags[i].fill_(1)
            else:
                flat[offset : offset + n].zero_()
            offset += n
        world = mesh_all_reduce(flat, mesh, dist)
        flat[:total].div_(world)
        used = None if local_all else flags.tolist()
        offset = 0
        for i, (p, g, e, n) in enumerate(zip(group, grads, extra, sizes)):
            if g is not None or e is not None or used[i] > 0:
                value = flat[offset : offset + n].view(_local_tensor(p).shape)
                if g is None:
                    p.grad = _like_param(p, value.to(p.dtype, copy = True))
                else:
                    g.copy_(value)
            offset += n


def _local_tensor(t):
    """Local shard view of a DTensor (writes reach it); anything else unchanged."""
    local = getattr(t, "_local_tensor", None)
    return local if local is not None and getattr(t, "device_mesh", None) is not None else t


def _like_param(p, local):
    if getattr(p, "device_mesh", None) is None or getattr(p, "_local_tensor", None) is None:
        return local
    return _dtensor_class().from_local(local, p.device_mesh, p.placements, run_check = False)


def _fsdp_managed_param_ids(model):
    """FSDP2 param ids; None if state unreadable (all DTensors count); empty if none managed."""
    ids = set()
    found = False
    for unit in fsdp2_units(model):
        try:
            st = unit._get_fsdp_state()
        except Exception:
            continue
        groups = getattr(st, "_fsdp_param_groups", None)
        if groups is None:
            if not hasattr(st, "_fsdp_param_group"):
                continue
            group = st._fsdp_param_group
            groups = [group] if group is not None else []
        found = True
        for group in groups:
            for fp in getattr(group, "fsdp_params", None) or ():
                for attr in ("sharded_param", "_unsharded_param"):
                    t = getattr(fp, attr, None)
                    if t is not None:
                        ids.add(id(t))
    return ids if found else None


def _tp_shard_outside(param, mesh, dist):
    """True if its mesh meets `mesh` only at this rank; other overlap averages unlike shards."""
    if mesh is None:
        return False
    try:
        mine = dist.get_rank()
        own = set(param.device_mesh.mesh.flatten().tolist())
        dp = set(mesh.mesh.flatten().tolist())
    except Exception:
        return False
    return own & dp == {mine}


def _fsdp_grad_sync_deferred(model, cache):
    """True when every FSDP2 param group has set_requires_gradient_sync(False), i.e. a non-final
    micro-batch, or inside fsdp2_native._no_grad_sync: auto GA re-enables the reduce-scatter of
    mostly trainable units there, and the whole replicated gradients can still wait for the last
    micro-batch. False when no group is found (sync every backward)."""
    if model.__dict__.get("_unsloth_ga_no_sync"):
        return True
    states = cache.get("fsdp_states")
    if states is None:
        states = []
        try:
            from torch.distributed.fsdp import FSDPModule
        except Exception:
            try:
                from torch.distributed._composable.fsdp import FSDPModule
            except Exception:
                FSDPModule = None
        if FSDPModule is not None:
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    try:
                        states.append(module._get_fsdp_state())
                    except Exception:
                        pass
        cache["fsdp_states"] = states
    found = False
    for st in states:
        groups = getattr(st, "_fsdp_param_groups", None)  # a list on newer torch (singular on 2.10)
        if groups is None:
            group = getattr(st, "_fsdp_param_group", None)
            groups = [group] if group is not None else []
        for group in groups:
            reduce = getattr(group, "reduce_grads", None)
            if reduce is None:
                return False
            if reduce:
                return False
            found = True
    return found


def reduce_unsharded_trainable_grads(model):
    """Queue one fixed-order reduction per backward on every rank; per-param hooks can deadlock."""
    dist = _dist()
    DTensor = _dtensor_class()
    if dist is None or DTensor is None:
        return []
    mesh = model_mesh(model)
    if (mesh.size() if mesh is not None else dist.get_world_size()) == 1:
        return []
    names = []
    seen = set()
    params = model.__dict__.setdefault("_unsloth_replicated_grad_params", [])
    state = model.__dict__.setdefault("_unsloth_replicated_grad_state", {"queued": False})
    buffers = state.setdefault("buffers", {})

    def _sync():
        state["queued"] = False

        if _fsdp_grad_sync_deferred(model, state):
            _stash_fp16_grads(params, state)
            return
        _sync_replicated_grads(params, dist, mesh, buffers, state.pop("pending", None))

    def _queue(*_):
        if not state["queued"]:
            state["queued"] = True
            torch.autograd.Variable._execution_engine.queue_callback(_sync)

    managed = False
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        if getattr(param, "_unsloth_ep", None) is not None:
            continue
        if isinstance(param, DTensor):
            if managed is False:
                managed = _fsdp_managed_param_ids(model)
            if not getattr(param, "_unsloth_fsdp2_float32_replicate", False) and (
                managed is None or id(param) in managed or not _tp_shard_outside(param, mesh, dist)
            ):
                continue
        seen.add(id(param))
        if getattr(param, "_unsloth_grad_all_reduce", False):
            continue
        param.register_hook(_queue)
        param._unsloth_grad_all_reduce = True
        params.append(param)
        names.append(name)
    if params and not getattr(model, "_unsloth_replicated_grad_hooked", False):

        def _pre_forward(module, args):
            if not _in_backward():
                state["queued"] = False  # Failed backwards never ran their queued callback.

        def _post_forward(module, args, output):
            if not torch.is_grad_enabled():
                return
            from torch.utils._pytree import tree_flatten

            leaves = tree_flatten(output)[0]
            if not any(isinstance(t, torch.Tensor) for t in leaves) and isinstance(output, dict):
                leaves = list(output.values())
            for t in leaves:
                if isinstance(t, torch.Tensor) and t.requires_grad:
                    t.register_hook(_queue)

        model.register_forward_pre_hook(_pre_forward)
        model.register_forward_hook(_post_forward)
        model.__dict__["_unsloth_replicated_grad_hooked"] = True
    _install_replicated_grad_reset(model)
    return names


def _stash_fp16_grads(params, state):
    pending = state.setdefault("pending", {})
    for p in params:
        if p.dtype != torch.float16 or p.grad is None or p.grad.dtype != torch.float16:
            continue
        g = _local_tensor(p.grad).detach().float()
        prev = pending.get(id(p))
        pending[id(p)] = g if prev is None else prev.add_(g)
        p.grad = None


def _install_replicated_grad_reset(model):
    reset = getattr(model, "reset_iter_state", None)
    if reset is None or getattr(reset, "_unsloth_replicated_reset", False):
        return

    @functools.wraps(reset)
    def reset_replicas(*args, **kwargs):
        result = reset(*args, **kwargs)
        for module in model.modules():
            state = module.__dict__.get("_unsloth_replicated_grad_state")
            if state is not None:
                state.pop("pending", None)
                state["queued"] = False
        return result

    reset_replicas._unsloth_replicated_reset = True
    model.reset_iter_state = reset_replicas
