# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import functools
import os
import sys
import weakref
from datetime import timedelta

__all__ = [
    "GLOO_BESIDE_NCCL",
    "apply_ddp_timeout",
    "apply_nccl_default_env",
    "apply_ulysses_graph_register_env",
    "default_group_made_here",
    "gloo_group_timeout",
    "init_default_process_group",
    "install_ddp_timeout",
    "process_group_timeout",
    "remember_default_group",
    "share_default_group_timeout",
]

# NCCL reads this when a communicator is created, so set it before init_process_group.
_NCCL_DEFAULT_ENV = (("NCCL_COMM_SPLIT_SHARE_RESOURCES", "1"),)


def apply_nccl_default_env(environ = None):
    """No-op once the default process group exists: NCCL already read its configuration."""
    environ = os.environ if environ is None else environ
    dist = sys.modules.get("torch.distributed")
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return []
    except Exception:
        return []
    changed = []
    for name, value in _NCCL_DEFAULT_ENV:
        if name not in environ:
            environ[name] = value
            changed.append(name)
    return changed


# NCCL before 2.32.3 can corrupt all-to-alls that CUDA graphs capture in a compiled decoder block.
_GRAPH_REGISTER = "NCCL_GRAPH_REGISTER"
_GRAPH_REGISTER_FIXED = (2, 32, 3)


def _ulysses_requested(environ):
    try:
        cp = int(str(environ.get("UNSLOTH_CP_SIZE", "1") or "1").strip())
    except ValueError:
        return False
    backend = str(environ.get("UNSLOTH_CP_BACKEND", "") or "auto").strip().lower()
    return cp > 1 and backend in ("auto", "ulysses")


def _nccl_version():
    try:
        import torch
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_nccl_available()):
            return None
        version = torch.cuda.nccl.version()
    except Exception:
        return None
    if isinstance(version, int):  # very old torch: 2.18.3 -> 21803
        version = (version // 10000, version // 100 % 100, version % 100)
    try:
        return tuple(int(x) for x in version[:3])
    except Exception:
        return None


def apply_ulysses_graph_register_env(
    environ = None,
    nccl_version = None,
    ulysses = None,
):
    """Turns off graph registration for Ulysses context parallelism on NCCL < 2.32.3; a user value wins."""
    environ = os.environ if environ is None else environ
    if _GRAPH_REGISTER in environ:
        return False
    if not (_ulysses_requested(environ) if ulysses is None else ulysses):
        return False
    version = _nccl_version() if nccl_version is None else nccl_version
    if version is None or tuple(version) >= _GRAPH_REGISTER_FIXED:
        return False
    environ[_GRAPH_REGISTER] = "0"
    return True


# torch 2.8 to 2.14 split sub-groups from the default group only when it is bound to a device.
_DEVICE_ID_TORCH = ((2, 8), (2, 15))


def _bind_device_id(torch):
    if os.environ.get("UNSLOTH_PG_DEVICE_ID", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return False
    return _DEVICE_ID_TORCH[0] <= version < _DEVICE_ID_TORCH[1]


_DDP_TIMEOUT = 1800  # TrainingArguments' default
# Half of an NCCL limit can equal a default (600 or 1800 s); the name keeps apply_ddp_timeout away from it.
GLOO_BESIDE_NCCL = "unsloth_gloo_beside_nccl"
_TORCH_DEFAULTS = ("default_pg_nccl_timeout", "default_pg_timeout")
# Only a default group whose limit Unsloth chose follows ddp_timeout; the user's own keeps his, as in Transformers.
_MADE = {"group": None, "timeouts": set()}


def process_group_timeout():
    """UNSLOTH_DDP_TIMEOUT in seconds: NCCL's own 10 minutes end a run whose rank 0 prepares a dataset for longer."""
    try:
        seconds = int(os.environ.get("UNSLOTH_DDP_TIMEOUT", str(_DDP_TIMEOUT)))
    except ValueError:
        seconds = _DDP_TIMEOUT
    return timedelta(seconds = max(seconds, 1))


def _group_timeout(c10d, group = None):
    """None where torch does not tell; the default group without `group`."""
    try:
        group = group or c10d._get_default_group()
        return min(group._get_backend(device).options._timeout for device in group._device_types)
    except Exception:
        return None


def _initialized_c10d():
    dist = sys.modules.get("torch.distributed")
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return None
    from torch.distributed import distributed_c10d

    return distributed_c10d


def remember_default_group():
    try:
        _MADE.update(group = weakref.ref(_initialized_c10d()._get_default_group()), timeouts = set())
    except Exception:
        _MADE["group"] = None
    share_default_group_timeout()


@contextlib.contextmanager
def default_group_made_here():
    """For a block that may create the default group on the user's behalf."""
    theirs = _initialized_c10d() is not None
    yield
    if not theirs:
        remember_default_group()


def share_default_group_timeout():
    """Mesh, pipeline and expert groups start at torch's default, not at the default group's timeout.

    init_device_mesh takes no timeout, and torch 2.6 to 2.9 also write the sub-group's timeout back to the group
    it splits, so torch's defaults are raised. They are never lowered."""
    c10d = _initialized_c10d()
    timeout = None if c10d is None else _group_timeout(c10d)
    if timeout is None:
        return
    for name in _TORCH_DEFAULTS:
        current = getattr(c10d, name, None)
        if isinstance(current, timedelta) and current < timeout:
            setattr(c10d, name, timeout)


def gloo_group_timeout(group = None):
    """Limit for a gloo group beside the NCCL `group`: half of it, so ranks that give up in gloo still reach the
    NCCL vote before its watchdog ends the run. That vote may also run in the default group."""
    c10d = _initialized_c10d()
    known = [] if c10d is None else [_group_timeout(c10d, one) for one in (None, group)]
    return min(filter(None, known), default = process_group_timeout()) / 2


def apply_ddp_timeout(seconds):
    """The Trainer reuses the group from_pretrained made, so give a longer ddp_timeout to the groups that exist."""
    c10d = _initialized_c10d()
    if c10d is None:
        return
    made = _MADE["group"] and _MADE["group"]()
    groups = list(getattr(getattr(c10d, "_world", None), "pg_map", ()))
    ours = made is not None and (not groups or any(group is made for group in groups))
    if ours and seconds and seconds > _DDP_TIMEOUT:
        asked = timedelta(seconds = seconds)
        # Any other timeout was chosen for its group: a vote that must end early, a wait for rewards.
        defaults = {getattr(c10d, name, None) for name in _TORCH_DEFAULTS}
        defaults |= {process_group_timeout()} | _MADE["timeouts"]
        # Public from torch 2.14.
        set_timeout = getattr(sys.modules["torch.distributed"], "set_timeout", None)
        set_timeout = set_timeout or getattr(c10d, "_set_pg_timeout", None)
        kept = not groups
        for group in groups:
            current = _group_timeout(c10d, group)
            if current is not None and (current >= asked or current not in defaults):
                continue
            if getattr(group, "group_desc", None) == GLOO_BESIDE_NCCL:
                continue
            try:
                set_timeout(asked, group)
            except Exception:
                pass
            kept = kept or _group_timeout(c10d, group) != asked
        _MADE["timeouts"] |= defaults | {asked}
        if kept and c10d.get_rank() == 0:
            print(
                f"Unsloth: ddp_timeout = {seconds} does not reach a process group that already exists. Set "
                f"UNSLOTH_DDP_TIMEOUT={seconds} before the model is loaded."
            )
    share_default_group_timeout()


def install_ddp_timeout(training_arguments):
    """TRL prepares its dataset before Trainer.__init__, so the arguments themselves apply their ddp_timeout."""
    original = training_arguments.__post_init__
    if getattr(original, "_unsloth_ddp_timeout", False):
        return

    @functools.wraps(original)
    def __post_init__(self, *args, **kwargs):
        with default_group_made_here():
            original(self, *args, **kwargs)
        apply_ddp_timeout(getattr(self, "ddp_timeout", None))

    __post_init__._unsloth_ddp_timeout = True
    training_arguments.__post_init__ = __post_init__


def init_default_process_group(
    backend,
    device = None,
    **kwargs,
):
    import torch
    import torch.distributed as dist

    if backend is not None and "nccl" in str(backend):
        apply_ulysses_graph_register_env()
    if backend == "nccl" and "device_id" not in kwargs and _bind_device_id(torch):
        if device is None:
            try:
                device = torch.device("cuda", torch.cuda.current_device())
            except Exception:  # no usable CUDA device: leave the group unbound
                device = None
        if device is not None and device.type == "cuda":
            kwargs["device_id"] = device
    chosen = kwargs.get("timeout") is not None
    if not chosen:
        kwargs["timeout"] = process_group_timeout()
    dist.init_process_group(backend = backend, **kwargs)
    if not chosen:
        remember_default_group()
