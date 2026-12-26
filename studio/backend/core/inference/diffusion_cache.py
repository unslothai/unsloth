# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in FBCache step reuse; unset or auto only on max tier, 20+ steps; needs fullgraph=False under
torch.compile; incompatible models load uncached; torch/diffusers imported lazily."""

from __future__ import annotations

from typing import Any, Optional

TC_OFF = "off"
TC_AUTO = "auto"
TC_FBCACHE = "fbcache"
TC_STATIC = "static"
TC_MODES = (TC_FBCACHE, TC_STATIC)

# Quantised transformers shift residuals, so need a higher threshold.
DEFAULT_FBCACHE_THRESHOLD = 0.08
QUANT_FBCACHE_THRESHOLD = 0.12

FBCACHE_MIN_STEPS = 20

# Must match diffusion_speed.SPEED_MAX; copied to stay import-free.
AUTO_STEP_CACHE_TIER = "max"

# Must match diffusion_speed.REDUCTION_FILTER_OPTION.
_REDUCTION_FILTER_OPTION = "test_configs.force_filter_reduction_configs"


_TIER_MAX = "max"


# Keyed by upstream repo id so unmeasured siblings never match.
def _auto_static_skip_table() -> dict:
    from .family_profile import profile_table
    return {
        repo.strip().lower(): dict(entry)
        for rows in profile_table("auto_static_skip").values()
        for repo, entry in rows
    }


AUTO_STATIC_SKIP: dict = _auto_static_skip_table()


def _auto_static_skip_masks_table() -> dict:
    from .family_profile import profile_table

    table: dict = {}
    for rows in profile_table("auto_static_skip_masks").values():
        for repo, entries in rows:
            tiers = table.setdefault(repo.strip().lower(), {})
            for tier, mask in entries:
                tiers.setdefault(tier, {})[len(mask)] = mask
    return table


AUTO_STATIC_SKIP_MASKS: dict = _auto_static_skip_masks_table()

AUTO_STATIC_SKIP_TIERS = (_TIER_MAX,)

AUTO_STATIC_MIN_STEPS = 20

ENV_AUTO_STEP_SKIP = "UNSLOTH_DIFFUSION_AUTO_STEP_SKIP"


def auto_step_skip_disabled(env: Optional[dict] = None) -> bool:
    import os
    raw = (
        str((os.environ if env is None else env).get(ENV_AUTO_STEP_SKIP, "") or "").strip().lower()
    )
    return raw in ("0", "false", "off", "no", "none")


def auto_static_skip_entry(*identifiers: Optional[str]) -> Optional[dict]:
    from .diffusion_families import canonical_base
    for identifier in identifiers:
        if not identifier:
            continue
        entry = AUTO_STATIC_SKIP.get(canonical_base(str(identifier)).strip().lower())
        if entry is not None:
            return entry
    return None


def skip_tier(requested: Optional[str], effective: Optional[str]) -> Optional[str]:
    """An explicit off/eager stays lossless even when quant forces a compile."""
    asked = str(requested or "").strip().lower()
    return asked if asked in ("off", "eager") else effective


def auto_static_skip_plan(
    identifiers: Any,
    speed_mode: Optional[str],
    default_steps: Optional[int],
    env: Optional[dict] = None,
) -> Optional[dict]:
    """speed_mode is the tier the user asked for; the skip is lossy."""
    if auto_step_skip_disabled(env):
        return None
    if isinstance(identifiers, str) or identifiers is None:
        identifiers = (identifiers,)
    entry = auto_static_skip_entry(*identifiers)
    if not entry or speed_mode not in AUTO_STATIC_SKIP_TIERS:
        return None
    every = entry.get(_TIER_MAX)
    try:
        steps_ok = default_steps is not None and int(default_steps) >= AUTO_STATIC_MIN_STEPS
    except (TypeError, ValueError):
        steps_ok = False
    if not every or not steps_ok:
        return None
    plan = {
        "every": int(every),
        "min_steps": max(AUTO_STATIC_MIN_STEPS, int(entry.get("steps") or 0)),
    }
    masks = auto_static_skip_masks(identifiers, _TIER_MAX)
    if masks:
        plan["masks"] = masks
    return plan


def auto_static_skip_masks(identifiers: Any, tier: str) -> dict:
    from .diffusion_families import canonical_base

    if isinstance(identifiers, str) or identifiers is None:
        identifiers = (identifiers,)
    for identifier in identifiers:
        if not identifier:
            continue
        key = canonical_base(str(identifier)).strip().lower()
        if key in AUTO_STATIC_SKIP:
            return dict(AUTO_STATIC_SKIP_MASKS.get(key, {}).get(tier, {}))
    return {}


def auto_step_cache_allowed(speed_mode: Optional[str]) -> bool:
    """Takes the EFFECTIVE speed tier."""
    return speed_mode == AUTO_STEP_CACHE_TIER


def resolve_auto_step_cache(
    speed_mode: Optional[str],
    default_steps: int,
    *,
    static_plan: Optional[dict] = None,
) -> Optional[str]:
    if static_plan:
        return TC_STATIC
    if auto_step_cache_allowed(speed_mode) and int(default_steps) >= FBCACHE_MIN_STEPS:
        return TC_FBCACHE
    return None


def cache_breaks_graph(mode: Optional[str]) -> bool:
    return bool(mode) and mode != TC_STATIC


def normalize_transformer_cache(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if not normalized or normalized in ("none", "off"):
        return None
    if normalized == TC_AUTO:
        return TC_AUTO
    if normalized not in TC_MODES:
        raise ValueError(
            f"Unsupported transformer_cache '{value}'. Use one of: off, auto, "
            f"{', '.join(TC_MODES)}."
        )
    return normalized


# (hidden_states idx, encoder idx or None); a missing entry silently disables caching.
_UNREGISTERED_BLOCK_METADATA: dict = {
    (
        "diffusers.models.transformers.transformer_qwenimage21",
        "QwenImage21TransformerBlock",
    ): (0, None),
}


def register_unregistered_transformer_blocks(logger: Any = None) -> tuple:
    added: list = []
    try:
        from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
    except Exception:  # noqa: BLE001 - an older diffusers has no registry to fill
        return ()
    for (module_name, class_name), (
        hidden_index,
        encoder_index,
    ) in _UNREGISTERED_BLOCK_METADATA.items():
        try:
            import importlib
            block_cls = getattr(importlib.import_module(module_name), class_name, None)
        except Exception:  # noqa: BLE001 - this diffusers does not ship the family
            continue
        if block_cls is None:
            continue
        try:
            TransformerBlockRegistry.get(block_cls)
            continue
        except Exception:  # noqa: BLE001 - "not registered" is the case we are here for
            pass
        try:
            TransformerBlockRegistry.register(
                model_class = block_cls,
                metadata = TransformerBlockMetadata(
                    return_hidden_states_index = hidden_index,
                    return_encoder_hidden_states_index = encoder_index,
                ),
            )
            added.append(class_name)
        except Exception as exc:  # noqa: BLE001 - registration is an optimisation, never a gate
            if logger is not None:
                logger.debug("could not register %s for step caching: %s", class_name, exc)
    return tuple(added)


_FBC_STREAM_NAMES = ("hidden_states", "encoder_hidden_states")


def _fbcache_argument_names(metadata: Any) -> dict:
    return {
        "hidden_states": getattr(metadata, "hidden_states_argument_name", None) or "hidden_states",
        "encoder_hidden_states": getattr(metadata, "encoder_hidden_states_argument_name", None)
        or "encoder_hidden_states",
    }


class _FBCacheMetadataView:
    """Remaps names for this hook only; MagCache/SeaCache read the registry metadata as is."""

    def __init__(self, metadata: Any, names: dict):
        self.__dict__["_unsloth_metadata"] = metadata
        self.__dict__["_unsloth_names"] = names

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_unsloth_metadata"], name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.__dict__["_unsloth_metadata"], name, value)

    def _get_parameter_from_args_kwargs(
        self,
        identifier: str,
        args = (),
        kwargs = None,
    ):
        identifier = self.__dict__["_unsloth_names"].get(identifier, identifier)
        return self.__dict__["_unsloth_metadata"]._get_parameter_from_args_kwargs(
            identifier, args, kwargs
        )


def _view_fbcache_metadata(hook: Any) -> None:
    metadata = getattr(hook, "_metadata", None)
    if metadata is None or isinstance(metadata, _FBCacheMetadataView):
        return
    names = _fbcache_argument_names(metadata)
    if all(names[k] == k for k in _FBC_STREAM_NAMES):
        return
    hook._metadata = _FBCacheMetadataView(metadata, names)


def install_fbcache_argument_names() -> bool:
    """Must run before enable_cache."""
    try:
        from diffusers.hooks.first_block_cache import FBCBlockHook, FBCHeadBlockHook
    except Exception:  # noqa: BLE001
        return False
    for cls in (FBCHeadBlockHook, FBCBlockHook):
        original = cls.__dict__.get("initialize_hook")
        if original is None:
            return False
        if getattr(original, "_unsloth_argument_names", False):
            continue

        def initialize_hook(
            self,
            module,
            _original = original,
        ):
            module = _original(self, module)
            _view_fbcache_metadata(self)
            return module

        initialize_hook._unsloth_argument_names = True
        initialize_hook._unsloth_original = original
        cls.initialize_hook = initialize_hook
    return True


def _view_adopted_fbcache_metadata(transformer: Any) -> None:
    try:
        from diffusers.hooks.first_block_cache import _FBC_BLOCK_HOOK, _FBC_LEADER_BLOCK_HOOK
    except Exception:  # noqa: BLE001
        return
    modules = getattr(transformer, "modules", None)
    if not callable(modules):
        return
    try:
        for module in modules():
            registry = getattr(module, "_diffusers_hook", None)
            hooks = getattr(registry, "hooks", None) if registry is not None else None
            if not isinstance(hooks, dict):
                continue
            for name in (_FBC_LEADER_BLOCK_HOOK, _FBC_BLOCK_HOOK):
                if name in hooks:
                    _view_fbcache_metadata(hooks[name])
    except Exception:  # noqa: BLE001 - best effort; diffusers internals moved
        pass


def _block_takes_cache_arguments(block_cls: Any, metadata: Any) -> bool:
    import inspect

    forward = getattr(block_cls, "forward", None)
    try:
        params = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    names = _fbcache_argument_names(metadata)
    needed = [names["hidden_states"]]
    if getattr(metadata, "return_encoder_hidden_states_index", None) is not None:
        needed.append(names["encoder_hidden_states"])
    return all(name in params for name in needed)


def _cache_blocks(transformer: Any) -> Optional[list]:
    try:
        import torch
        from diffusers.hooks._common import _ALL_TRANSFORMER_BLOCK_IDENTIFIERS
    except Exception:  # noqa: BLE001
        return None
    named_children = getattr(transformer, "named_children", None)
    if not callable(named_children):
        return None
    return [
        getattr(block, "_orig_mod", block)
        for name, child in named_children()
        if name in _ALL_TRANSFORMER_BLOCK_IDENTIFIERS and isinstance(child, torch.nn.ModuleList)
        for block in child
    ]


def _cache_blocks_take_arguments(transformer: Any) -> bool:
    try:
        from diffusers.hooks._helpers import TransformerBlockRegistry
    except Exception:  # noqa: BLE001
        return True
    blocks = _cache_blocks(transformer)
    if not blocks:
        return True
    for cls in {type(block) for block in blocks}:
        try:
            metadata = TransformerBlockRegistry.get(cls)
        except Exception:  # noqa: BLE001 - unregistered: enable_cache / the registry probe decide
            continue
        if not _block_takes_cache_arguments(cls, metadata):
            return False
    return True


def _invalidate_child_registry_cache(transformer: Any) -> None:
    """A stale child-registry cache makes a cached forward die with "No context is set"."""
    registry = getattr(transformer, "_diffusers_hook", None)
    if registry is not None and getattr(registry, "_child_registries_cache", None) is not None:
        try:
            registry._child_registries_cache = None
        except Exception:  # noqa: BLE001 -- diffusers internals moved; leave as-is
            pass


_CACHE_HOOK_NAMES = (
    "mag_cache_leader_block_hook",
    "mag_cache_block_hook",
    "fbc_leader_block_hook",
    "fbc_block_hook",
)


def _compile_hooked_block_inners(transformer: Any, logger: Any = None) -> int:
    try:
        import torch
    except Exception:  # noqa: BLE001 -- no torch, nothing to arm
        return 0
    armed = 0
    try:
        for module in transformer.modules():
            registry = getattr(module, "_diffusers_hook", None)
            if registry is None or getattr(module, "_compiled_call_impl", None) is None:
                continue
            hooks = getattr(registry, "hooks", None) or {}
            for name in _CACHE_HOOK_NAMES:
                hook = hooks.get(name)
                fn_ref = getattr(hook, "fn_ref", None) if hook is not None else None
                orig = getattr(fn_ref, "original_forward", None)
                if orig is None or getattr(hook, "_unsloth_orig_inner", None) is not None:
                    continue
                if getattr(orig, "__self__", None) is None:
                    continue
                # fullgraph False: the cache decision graph-breaks.
                dynamic = None if getattr(transformer, "_unsloth_auto_dynamic", False) else True
                block_kwargs = getattr(transformer, "_unsloth_regional_compile_kwargs", None) or {}
                pinned = (block_kwargs.get("options") or {}).get(_REDUCTION_FILTER_OPTION)
                extra = {"options": {_REDUCTION_FILTER_OPTION: True}} if pinned else {}
                compiled = torch.compile(orig, fullgraph = False, dynamic = dynamic, **extra)
                guard = getattr(transformer, "_unsloth_compile_guard", None)
                if guard is not None:

                    def restore(ref: Any = fn_ref, inner: Any = orig) -> None:
                        ref.original_forward = inner

                    guard.restores.append(restore)
                    compiled = guard.wrap(compiled, orig, transformer)
                fn_ref.original_forward = compiled
                hook._unsloth_orig_inner = orig
                armed += 1
    except Exception as exc:  # noqa: BLE001 -- best-effort: the cache still works eager
        _warn(logger, "cache-hook inner compile", exc)
        return armed
    if armed and logger is not None:
        logger.info(
            "diffusion.cache: %d cache-hooked block(s) armed with compiled inner forwards",
            armed,
        )
    return armed


def _unhook_first_block_cache(transformer: Any) -> bool:
    """False means cannot verify, so the caller must keep the marker."""
    # Another CacheMixin cache (MagCache/PAB) is not ours to tear down.
    config = getattr(transformer, "_cache_config", None)
    if config is not None and type(config).__name__ != "FirstBlockCacheConfig":
        return False
    try:
        from diffusers.hooks import HookRegistry
        from diffusers.hooks.first_block_cache import _FBC_BLOCK_HOOK, _FBC_LEADER_BLOCK_HOOK
    except Exception:  # noqa: BLE001 - private names; an unknown layout means we cannot verify
        return False
    try:
        registry = HookRegistry.check_if_exists_or_initialize(transformer)
        registry.remove_hook(_FBC_LEADER_BLOCK_HOOK, recurse = True)
        registry.remove_hook(_FBC_BLOCK_HOOK, recurse = True)
        # diffusers keys later calls on this; a partial engage leaves it dangling.
        transformer._cache_config = None
    except Exception:  # noqa: BLE001
        return False
    return True


def _first_block_cache_is_hooked(transformer: Any) -> bool:
    try:
        from diffusers.hooks.first_block_cache import _FBC_BLOCK_HOOK, _FBC_LEADER_BLOCK_HOOK
        names = (_FBC_LEADER_BLOCK_HOOK, _FBC_BLOCK_HOOK)
        for module in transformer.modules():
            registry = getattr(module, "_diffusers_hook", None)
            hooks = getattr(registry, "hooks", None) or {} if registry is not None else {}
            if any(name in hooks for name in names):
                return True
    except Exception:  # noqa: BLE001 - private names, or not a torch module: cannot tell
        return False
    return False


def _restore_hooked_block_inners(transformer: Any) -> None:
    """Must run before disable_cache, or a stale compiled wrapper stays on the forward path."""
    try:
        modules = list(transformer.modules())
    except Exception:  # noqa: BLE001 -- not a torch module (tests/fakes): nothing armed
        return
    for module in modules:
        registry = getattr(module, "_diffusers_hook", None)
        if registry is None:
            continue
        hooks = getattr(registry, "hooks", None) or {}
        for name in _CACHE_HOOK_NAMES:
            hook = hooks.get(name)
            orig = getattr(hook, "_unsloth_orig_inner", None) if hook is not None else None
            if orig is None:
                continue
            try:
                hook.fn_ref.original_forward = orig
                hook._unsloth_orig_inner = None
            except Exception:  # noqa: BLE001 -- per-hook best-effort
                pass


def _pipeline_opens_cache_context(pipe: Any) -> bool:
    import inspect

    call = getattr(pipe, "__call__", None)
    if call is None:
        return False
    try:
        src = inspect.getsource(call)
    except (OSError, TypeError):
        return False
    return "cache_context(" in src


def _transformer_blocks_registered(transformer: Any, logger: Any = None) -> bool:
    try:
        from diffusers.hooks._helpers import TransformerBlockRegistry
    except Exception:  # noqa: BLE001 - no registry to ask
        return True
    if not callable(getattr(transformer, "named_children", None)):
        return True
    register_unregistered_transformer_blocks(logger)
    _register_layer_split_blocks(transformer)
    blocks = _cache_blocks(transformer)
    if blocks is None:
        return True
    if len(blocks) < 2:
        return False
    try:
        for cls in {type(block) for block in blocks}:
            metadata = TransformerBlockRegistry.get(cls)
            if not _block_takes_cache_arguments(cls, metadata):
                return False
    except Exception:  # noqa: BLE001 - unregistered, or the registry itself failed to load
        return False
    return True


def step_cache_supported(pipe: Any, *, logger: Any = None) -> bool:
    transformer = getattr(pipe, "transformer", None)
    if transformer is None or not callable(getattr(transformer, "enable_cache", None)):
        return False
    if not _pipeline_opens_cache_context(pipe):
        return False
    if _reuses_prefix_kv(pipe, transformer):
        return False
    return _transformer_blocks_registered(transformer, logger)


def install_fbcache_length_guard() -> bool:
    try:
        from diffusers.hooks.first_block_cache import FBCHeadBlockHook
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return False
    original = getattr(FBCHeadBlockHook, "_should_compute_remaining_blocks", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_length_guard", False):
        return True
    counted = getattr(original, "_unsloth_fbc_counter", False)
    if counted:
        original = getattr(original, "_unsloth_fbc_inner", original)
    import torch

    @torch.compiler.disable
    def _should_compute_remaining_blocks(self, hidden_states_residual):
        state = self.state_manager.get_state()
        previous = state.head_block_residual
        if previous is not None and previous.shape != hidden_states_residual.shape:
            return True
        tail = state.tail_block_residuals
        if tail is not None and getattr(tail[0], "shape", None) not in (
            None,
            hidden_states_residual.shape,
        ):
            return True
        return original(self, hidden_states_residual)

    _should_compute_remaining_blocks._unsloth_length_guard = True
    FBCHeadBlockHook._should_compute_remaining_blocks = _should_compute_remaining_blocks
    if counted:
        install_fbcache_counter()
    return True


_FBC_COUNTS_ATTR = "_unsloth_fbc_counts"


def install_fbcache_counter() -> bool:
    try:
        from diffusers.hooks.first_block_cache import FBCHeadBlockHook
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return False
    original = getattr(FBCHeadBlockHook, "_should_compute_remaining_blocks", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_fbc_counter", False):
        return True

    def _should_compute_remaining_blocks(self, hidden_states_residual):
        compute = original(self, hidden_states_residual)
        counts = self.__dict__.get(_FBC_COUNTS_ATTR)
        if counts is None:
            counts = {"computed": 0, "skipped": 0}
            self.__dict__[_FBC_COUNTS_ATTR] = counts
        # A non-bool decision is not coerced: that would sync on a device tensor.
        if compute is True:
            counts["computed"] += 1
        elif compute is False:
            counts["skipped"] += 1
        return compute

    try:
        from torch.compiler import disable as compiler_disable
        _should_compute_remaining_blocks = compiler_disable(_should_compute_remaining_blocks)
    except Exception:  # noqa: BLE001 - counters are diagnostics: never block the cache
        return False
    _should_compute_remaining_blocks._unsloth_fbc_counter = True
    _should_compute_remaining_blocks._unsloth_fbc_inner = original
    _should_compute_remaining_blocks._unsloth_length_guard = getattr(
        original, "_unsloth_length_guard", False
    )
    FBCHeadBlockHook._should_compute_remaining_blocks = _should_compute_remaining_blocks
    return True


def _fbcache_head_hooks(pipe: Any) -> list:
    try:
        from diffusers.hooks.first_block_cache import _FBC_LEADER_BLOCK_HOOK
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return []
    hooks, seen = [], set()
    for name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, name, None)
        if transformer is None or id(transformer) in seen:
            continue
        seen.add(id(transformer))
        try:
            modules = list(transformer.modules())
        except Exception:  # noqa: BLE001
            continue
        for module in modules:
            registry = getattr(module, "_diffusers_hook", None)
            table = getattr(registry, "hooks", None) if registry is not None else None
            hook = table.get(_FBC_LEADER_BLOCK_HOOK) if isinstance(table, dict) else None
            if hook is not None:
                hooks.append(hook)
    return hooks


def fbcache_counts(pipe: Any, *, reset: bool = False) -> Optional[dict]:
    try:
        hooks = _fbcache_head_hooks(pipe)
        if not hooks:
            return None
        total = {"computed": 0, "skipped": 0}
        for hook in hooks:
            counts = hook.__dict__.get(_FBC_COUNTS_ATTR)
            if counts:
                total["computed"] += counts["computed"]
                total["skipped"] += counts["skipped"]
                if reset:
                    counts["computed"] = counts["skipped"] = 0
        return total
    except Exception:  # noqa: BLE001 - counters are diagnostics only
        return None


def _register_layer_split_blocks(transformer: Any) -> bool:
    """Register a copy of the base's metadata: register writes _cls into it."""
    try:
        import dataclasses

        from diffusers.hooks._helpers import TransformerBlockRegistry
    except Exception:  # noqa: BLE001 - no registry: enable_cache decides
        return True
    ok = True
    for cls in {type(m) for m in transformer.modules()}:
        base = cls.__dict__.get("_unsloth_layer_split_base")
        if base is None:
            continue
        try:
            TransformerBlockRegistry.get(cls)
            continue
        except Exception:  # noqa: BLE001 - not registered yet
            pass
        try:
            meta = TransformerBlockRegistry.get(base)
        except Exception:  # noqa: BLE001 - the base is not a cacheable block either
            continue
        try:
            TransformerBlockRegistry.register(
                model_class = cls,
                metadata = dataclasses.replace(meta, _cls = None, _cached_parameter_indices = None),
            )
        except Exception:  # noqa: BLE001
            ok = False
    return ok


def _tensors_to(obj: Any, device: Any) -> Any:
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tensors_to(x, device) for x in obj)
    to = getattr(obj, "to", None)
    return to(device) if callable(to) else obj


def _first_device(obj: Any) -> Any:
    if isinstance(obj, (list, tuple)):
        for x in obj:
            dev = _first_device(x)
            if dev is not None:
                return dev
        return None
    return getattr(obj, "device", None)


def install_fbcache_split_guard() -> bool:
    """Must run before enable_cache, which binds new_forward at hook registration."""
    try:
        from diffusers.hooks.first_block_cache import FBCBlockHook
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return False
    install_fbcache_mixed_stream_tail()
    original = getattr(FBCBlockHook, "new_forward", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_split_guard", False):
        return True

    def new_forward(self, module, *args, **kwargs):
        if not getattr(self, "is_tail", False):
            return original(self, module, *args, **kwargs)
        state = self.state_manager.get_state()
        head = state.head_block_output
        home = _first_device(head)
        try:
            here = self._metadata._get_parameter_from_args_kwargs(
                "hidden_states", args, kwargs
            ).device
        except Exception:  # noqa: BLE001 - the original raises the same way
            here = None
        if not state.should_compute or home is None or here is None or here == home:
            return original(self, module, *args, **kwargs)
        state.head_block_output = _tensors_to(head, here)
        try:
            out = original(self, module, *args, **kwargs)
        finally:
            state.head_block_output = head
        residuals = state.tail_block_residuals
        if residuals is not None:
            state.tail_block_residuals = tuple(
                r.to(home) if r is not None else None for r in residuals
            )
        return out

    new_forward._unsloth_split_guard = True
    new_forward._unsloth_mixed_stream_tail = getattr(original, "_unsloth_mixed_stream_tail", False)
    FBCBlockHook.new_forward = new_forward
    return True


def _split_mixed_stream_tail_residuals(tail_hidden: Any, head_output: Any) -> Optional[tuple]:
    head_hidden, head_encoder = head_output[0], head_output[1]
    if head_encoder is None or getattr(tail_hidden, "ndim", 0) < 2:
        return None
    text_len = head_encoder.shape[1]
    if (
        tail_hidden.shape[1] != text_len + head_hidden.shape[1]
        or tail_hidden.shape[:1] != head_hidden.shape[:1]
        or tail_hidden.shape[2:] != head_hidden.shape[2:]
        or head_encoder.shape[2:] != head_hidden.shape[2:]
    ):
        return None
    return (
        tail_hidden[:, text_len:] - head_hidden,
        tail_hidden[:, :text_len] - head_encoder,
    )


def _rebind_fbcache_block_hooks(transformer: Any) -> None:
    """register_hook binds new_forward at registration, so adopted hooks must be rebound."""
    try:
        import functools

        from diffusers.hooks.first_block_cache import _FBC_BLOCK_HOOK, FBCBlockHook
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return
    current = getattr(FBCBlockHook, "new_forward", None)
    if current is None:
        return
    for module in transformer.modules():
        registry = getattr(module, "_diffusers_hook", None)
        hooks = getattr(registry, "hooks", None) if registry is not None else None
        hook = hooks.get(_FBC_BLOCK_HOOK) if isinstance(hooks, dict) else None
        fn_ref = getattr(hook, "fn_ref", None) if hook is not None else None
        bound = getattr(fn_ref, "forward", None)
        if not isinstance(hook, FBCBlockHook) or not isinstance(bound, functools.partial):
            continue
        if getattr(bound.func, "__func__", None) is current:
            continue
        try:
            fn_ref.forward = functools.update_wrapper(
                functools.partial(hook.new_forward, *bound.args), hook.new_forward
            )
        except Exception:  # noqa: BLE001 - diffusers internals moved; leave this hook as it is
            pass


def install_fbcache_mixed_stream_tail() -> bool:
    try:
        from diffusers.hooks.first_block_cache import FBCBlockHook
    except Exception:  # noqa: BLE001 - no FBCache in this diffusers
        return False
    original = getattr(FBCBlockHook, "new_forward", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_mixed_stream_tail", False):
        return True

    def new_forward(self, module, *args, **kwargs):
        metadata = self._metadata
        if (
            not self.is_tail
            or getattr(metadata, "return_encoder_hidden_states_index", 0) is not None
        ):
            return original(self, module, *args, **kwargs)
        shared_state = self.state_manager.get_state()
        head_output = shared_state.head_block_output
        if not shared_state.should_compute or not isinstance(head_output, (list, tuple)):
            return original(self, module, *args, **kwargs)
        output = self.fn_ref.original_forward(*args, **kwargs)
        tail_hidden = (
            output[metadata.return_hidden_states_index]
            if isinstance(output, (list, tuple))
            else output
        )
        residuals = _split_mixed_stream_tail_residuals(tail_hidden, head_output)
        if residuals is None:
            # No skip may use these residuals: with no head residual the next step computes.
            shared_state.head_block_residual = None
        shared_state.tail_block_residuals = residuals
        return output

    new_forward._unsloth_mixed_stream_tail = True
    new_forward._unsloth_original = original
    FBCBlockHook.new_forward = new_forward
    return True


def _reuses_prefix_kv(pipe: Any, transformer: Any) -> bool:
    import inspect

    forward = getattr(transformer, "forward", None)
    if forward is None:
        return False
    try:
        if "kv_cache_mode" not in inspect.signature(forward).parameters:
            return False
    except (TypeError, ValueError):
        return False
    call = getattr(pipe, "__call__", None)
    if call is None:
        return False
    try:
        src = inspect.getsource(call)
    except (OSError, TypeError):
        return True
    return "kv_cache_mode" in src


def apply_step_cache(
    pipe: Any,
    *,
    mode: Optional[str],
    threshold: Optional[float] = None,
    quant_active: bool = False,
    length_changes_ok: bool = False,
    logger: Any = None,
) -> Optional[str]:
    mode = normalize_transformer_cache(mode)
    if mode is None or mode == TC_AUTO:
        return None
    if mode == TC_STATIC:
        _warn(logger, mode, RuntimeError("static step skip is not supported on this backend"))
        return None
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    from .diffusion_layer_split import is_layer_split

    if is_layer_split(transformer) and not (
        install_fbcache_split_guard() and _register_layer_split_blocks(transformer)
    ):
        # Without the guard the tail hook subtracts tensors on two different cards.
        _warn(logger, mode, RuntimeError("denoiser is split across cards; running uncached"))
        return None
    # Must precede enable_cache, which raises on unregistered block classes.
    register_unregistered_transformer_blocks(logger)
    install_fbcache_mixed_stream_tail()
    install_fbcache_argument_names()
    if not _cache_blocks_take_arguments(transformer):
        _warn(
            logger,
            mode,
            RuntimeError(
                "a transformer block's forward does not take the stream arguments its cache "
                "registry entry names; running uncached"
            ),
        )
        return None
    thr = (
        threshold
        if threshold is not None
        else (QUANT_FBCACHE_THRESHOLD if quant_active else DEFAULT_FBCACHE_THRESHOLD)
    )
    enable_cache = getattr(transformer, "enable_cache", None)
    if not callable(enable_cache):
        _warn(logger, mode, RuntimeError("transformer has no cache_context (not a CacheMixin)"))
        return None
    if not _pipeline_opens_cache_context(pipe):
        _warn(
            logger, mode, RuntimeError("pipeline __call__ opens no cache_context; running uncached")
        )
        return None
    # Prefix-KV shortens the sequence after step 1, which would fail at step 2.
    if _reuses_prefix_kv(pipe, transformer) and not (
        length_changes_ok and install_fbcache_length_guard()
    ):
        _warn(
            logger,
            mode,
            RuntimeError(
                "transformer reuses a prefix KV cache, so the block sequence length changes "
                "after the first step; running uncached"
            ),
        )
        return None
    if getattr(transformer, "is_cache_enabled", False):
        prior = getattr(transformer, "_unsloth_step_cache", None)
        live = getattr(transformer, "_cache_config", None)
        # Only the live config authorises the no-op, never our marker.
        if (
            type(live).__name__ == "FirstBlockCacheConfig"
            and getattr(live, "threshold", None) == thr
        ):
            _invalidate_child_registry_cache(transformer)
            _rebind_fbcache_block_hooks(transformer)
            _view_adopted_fbcache_metadata(transformer)
            _compile_hooked_block_inners(transformer, logger)
            try:
                transformer._unsloth_step_cache = f"{mode}@{thr}"
            except Exception:  # noqa: BLE001 - marker is best-effort
                pass
            return mode
        try:
            _restore_hooked_block_inners(transformer)
            transformer.disable_cache()
        except Exception as exc:  # noqa: BLE001 - cannot re-configure -> finish the teardown ourselves
            removed = _unhook_first_block_cache(transformer)
            if not removed:
                _warn(logger, mode, exc)
                return prior.split("@")[0] if isinstance(prior, str) else None
            try:
                transformer._unsloth_step_cache = None
            except Exception:  # noqa: BLE001 - marker is best-effort
                pass
    install_fbcache_counter()
    # Before the engage: afterwards partial and foreign installs look identical.
    hooked_before = _first_block_cache_is_hooked(transformer)
    try:
        try:
            from diffusers import FirstBlockCacheConfig
        except ImportError:
            from diffusers.hooks import FirstBlockCacheConfig

        config = FirstBlockCacheConfig(threshold = thr)
        enable_cache(config)
        # Must follow every enable_cache.
        _invalidate_child_registry_cache(transformer)
        _compile_hooked_block_inners(transformer, logger)
        try:
            transformer._unsloth_step_cache = f"{mode}@{thr}"
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        if logger is not None:
            logger.info("diffusion.cache: %s engaged (threshold=%s)", mode, thr)
        return mode
    except Exception as exc:  # noqa: BLE001 - incompatible model -> run uncached
        if hooked_before:
            _invalidate_child_registry_cache(transformer)
            _rebind_fbcache_block_hooks(transformer)
            _view_adopted_fbcache_metadata(transformer)
            _compile_hooked_block_inners(transformer, logger)
            # Marker before success: it keeps the CUDA graph wrapper eager over live hooks.
            try:
                transformer._unsloth_step_cache = mode
            except Exception:  # noqa: BLE001 - marker is best-effort
                pass
            _warn(logger, mode, exc)
            return mode
        _restore_hooked_block_inners(transformer)
        disabled = True
        try:
            transformer.disable_cache()
        except Exception:  # noqa: BLE001 - _unhook_first_block_cache below is what actually decides
            disabled = False
        del disabled
        removed = _unhook_first_block_cache(transformer)
        if removed:
            try:
                transformer._unsloth_step_cache = None
            except Exception:  # noqa: BLE001 - marker is best-effort
                pass
        _warn(logger, mode, exc)
        return None


def effective_denoise_steps(steps: int, strength: Optional[float]) -> int:
    s = int(steps)
    if strength is None or float(strength) >= 1.0:
        return s
    return max(1, min(int(s * float(strength)), s))


def effective_request_strength(
    request_strength: Optional[float],
    has_init_image: bool,
    pipe_accepts_strength: bool,
    pipe_default_strength: Any,
) -> Optional[float]:
    if not (has_init_image and pipe_accepts_strength):
        return None
    if request_strength is not None:
        return request_strength
    return pipe_default_strength if isinstance(pipe_default_strength, (int, float)) else None


def auto_step_cache_mode(steps: int) -> Optional[str]:
    return TC_FBCACHE if int(steps) >= FBCACHE_MIN_STEPS else None


def maybe_toggle_step_cache(
    pipe: Any,
    *,
    steps: int,
    quant_active: bool = False,
    threshold: Optional[float] = None,
    logger: Any = None,
) -> Optional[str]:
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    engaged = getattr(transformer, "_unsloth_step_cache", None)
    want = auto_step_cache_mode(steps) is not None
    if want and not engaged:
        return apply_step_cache(
            pipe,
            mode = TC_FBCACHE,
            threshold = threshold,
            quant_active = quant_active,
            logger = logger,
        )
    if not want and engaged:
        disable_cache = getattr(transformer, "disable_cache", None)
        if callable(disable_cache):
            # Read before teardown: disable_cache clears it.
            ours = (
                type(getattr(transformer, "_cache_config", None)).__name__
                == "FirstBlockCacheConfig"
            )
            try:
                _restore_hooked_block_inners(transformer)
                disable_cache()
                if not _unhook_first_block_cache(transformer) and not ours:
                    _warn(
                        logger,
                        "fbcache disable",
                        RuntimeError("cache hooks could not be verified removed"),
                    )
                    return TC_FBCACHE
                transformer._unsloth_step_cache = None
                if logger is not None:
                    logger.info(
                        "diffusion.cache: fbcache disengaged (auto: %s steps < %s)",
                        steps,
                        FBCACHE_MIN_STEPS,
                    )
                return None
            except Exception as exc:  # noqa: BLE001 - keep the cache rather than crash
                _warn(logger, "fbcache disable", exc)
        return TC_FBCACHE
    return TC_FBCACHE if engaged else None


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.cache: %s unavailable (%s); running uncached", what, exc)
