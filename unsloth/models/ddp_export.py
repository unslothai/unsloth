# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exports under DDP and context parallel, where every process holds the whole model.

Process 0 writes. The others that ask for the same folder wait, and get its result or its error. Process 0 waits for
nobody, so `if rank == 0: model.save_pretrained_gguf(...)` works. A folder process 0 does not ask for within
_GRACE_SECONDS is written by the first process that does, which from then on writes without that wait."""

import contextlib
import hashlib
import json
import os
import socket
import time

from . import _store_codec

_ALONE = []  # not empty: process 0 once did not ask, so a callback on this process waits at its first save only
_GRACE_SECONDS = 10.0
_READERS_SECONDS = 30.0
_SAY_AFTER_SECONDS = 60.0


def _identity(target, what, options):
    """Two machines or containers writing the same path may have a disk each."""
    try:
        pids = os.readlink("/proc/self/ns/pid")
    except OSError:
        pids = ""
    folder = os.path.realpath(os.path.abspath(os.fspath(target)))
    return [what, options, socket.gethostname(), pids, folder]


def _collectives(dist):
    """Collectives run so far: the same number on every process at the same line of the script."""
    try:
        return dist.distributed_c10d._get_default_group()._get_sequence_number_for_group()
    except Exception:
        return None


def _weights(model):
    """Changes with every training step; the counter alone misses training that talks through other groups only."""
    import torch
    try:
        trained = [p for p in getattr(model, "parameters", list)() if p.requires_grad]
        return repr(sum(p.detach().sum(dtype = torch.float64).item() for p in trained))
    except Exception:
        return None


def _not_for_this_call(store, base, at, model):
    """A finished export counts only when it surely was made at this line; one that still runs is waited for."""
    if not store.check([base + "/result"]):
        return False
    writer, weights = json.loads(bytes(store.get(base + "/writer"))), _weights(model)
    return None in (at, weights) or (writer["at"], writer["weights"]) != (at, weights)


def _alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        return True


@contextlib.contextmanager
def _transformers_writes_here(rank):
    """Transformers 5 saves on process 0 only, without a word on the others."""
    from transformers import PreTrainedModel

    name = "should_save_on_this_rank"
    if rank == 0 or not hasattr(PreTrainedModel, name):
        yield
        return
    own = PreTrainedModel.__dict__.get(name)
    setattr(PreTrainedModel, name, lambda self, is_main_process: is_main_process)
    try:
        yield
    finally:
        if own is None:
            delattr(PreTrainedModel, name)
        else:
            setattr(PreTrainedModel, name, own)


def _keep_configs(model):
    """A torchao export of a QAT model writes its scheme into the config of the live model."""
    found = {}
    for module in getattr(model, "modules", list)():
        config = vars(module).get("config")
        for c in (config, getattr(config, "text_config", None)):
            if hasattr(c, "to_dict"):
                found[id(c)] = (c, dict(vars(c)))
    return list(found.values())


def _write(store, base, what, call, model):
    from . import tp_replica
    from .qat_expert_stacks import bake_out_of_place

    payload = ("error", "it did not finish")
    # The replicas that wait keep their model, so this one gets its own back after an export that changes it.
    kept, configs = tp_replica._keep_tree(model), _keep_configs(model)
    tp_replica._ACTIVE.append(what)
    try:
        with bake_out_of_place(), _transformers_writes_here(tp_replica._rank()):
            result = call()
        payload = ("ok", result)
        return result
    except BaseException as error:
        payload = ("error", f"{type(error).__name__}: {error}")
        raise
    finally:
        tp_replica._ACTIVE.pop()
        tp_replica._restore_tree(kept)
        for config, values in configs:
            vars(config).clear()
            vars(config).update(values)
        try:
            store.set(base + "/result", _store_codec.encode(payload))
            # This process may hold the store and exit now: let those who already wait read the result first.
            waiting, deadline = store.add(base + "/waiting", 0), time.monotonic() + _READERS_SECONDS
            while store.add(base + "/read", 0) < waiting and time.monotonic() < deadline:
                time.sleep(0.05)
        except Exception:
            pass


def _wait(store, base, what, target):
    """No time limit while the writer lives: merging and converting a large model takes long."""
    store.add(base + "/waiting", 1)
    pause, writer, say_at = 0.05, None, time.monotonic() + _SAY_AFTER_SECONDS
    while not store.check([base + "/result"]):
        if writer is None and store.check([base + "/writer"]):
            writer = json.loads(bytes(store.get(base + "/writer")))
        if writer is not None and not _alive(writer["pid"]):
            time.sleep(1.0)  # it may have left its result as its last act
            if store.check([base + "/result"]):
                break
            raise RuntimeError(
                f"Unsloth: `{what}` runs on one process for all, and process {writer['rank']}, which was writing the "
                "files, has ended before it finished. Look at its output for the reason."
            )
        if writer is not None and time.monotonic() > say_at:
            print(
                f"Unsloth: waiting for process {writer['rank']}, which writes {target}.", flush = True
            )
            say_at = float("inf")
        time.sleep(pause)
        pause = min(pause * 1.5, 1.0)
    payload = _store_codec.decode(store.get(base + "/result"))
    writer = writer or json.loads(bytes(store.get(base + "/writer")))
    store.add(base + "/read", 1)
    return payload, writer


def export_once(
    target,
    what,
    call,
    model = None,
    options = None,
):
    """Runs `call` on one process that asks for `target`; the others that ask for the same return its result."""
    from . import tp_replica

    dist = tp_replica._dist()
    if tp_replica._ACTIVE or dist is None or dist.get_world_size() == 1:
        return call()
    store = tp_replica._store()
    if store is None:
        return call()
    name = hashlib.sha256(
        json.dumps(_identity(target, what, options), default = str).encode()
    ).hexdigest()[:24]
    root, rank = f"unsloth_export/{name}", dist.get_rank()
    try:
        at, seen = _collectives(dist), store.add(f"{root}/seen/{rank}", 0)
        turn = seen + 1
        deadline = time.monotonic() + (_GRACE_SECONDS if rank and not _ALONE else 0)
        while True:
            latest = store.add(root + "/latest", 0)
            while turn <= latest and _not_for_this_call(store, f"{root}/{turn}", at, model):
                turn += 1
            if turn <= latest or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        base = f"{root}/{turn}"
        mine = turn > latest and store.add(base + "/claim", 1) == 1
        if mine:
            writer = {"rank": rank, "pid": os.getpid(), "at": at, "weights": _weights(model)}
            store.set(base + "/writer", json.dumps(writer))
            store.add(root + "/latest", 1)
        store.add(f"{root}/seen/{rank}", turn - seen)
    except Exception:
        # The process that held the store has left, so nobody else is exporting with us.
        return _write(None, None, what, call, model)
    if not mine:
        (state, result), writer = _wait(store, base, what, target)
        if writer["at"] != at:  # it was still writing the export of an earlier line
            return export_once(target, what, call, model, options)
        if state != "ok":
            raise RuntimeError(f"Unsloth: `{what}` failed on process {writer['rank']}: {result}")
        return result
    if rank and not _ALONE:
        _ALONE.append(what)
        print(
            f"Unsloth: process {rank} writes {target} itself: process 0 did not ask for that folder within "
            f"{_GRACE_SECONDS:.0f} seconds."
        )
    return _write(store, base, what, call, model)
