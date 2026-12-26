# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth extras on accelerate's FSDP2; UNSLOTH_FSDP2_ACCELERATE_DEFAULTS=1 skips mixed precision."""

import contextlib
import dataclasses
import functools
import inspect
import os
import sys
import weakref

import torch

__all__ = [
    "fsdp2_trainer_setup",
    "install_fsdp2_hooks",
    "install_fsdp2_policy_provenance",
    "install_fsdp2_prepare_hook",
    "install_fsdp2_no_sync",
    "install_fsdp2_offload_clip",
    "install_fsdp2_peft_full_state_dict",
    "install_fsdp2_trl_prepare_hook",
]

_PATCHED = "_unsloth_fsdp2_patched"
_FALSY = ("0", "false", "no", "off")
_TRUTHY = ("1", "true", "yes", "on")
# Unsloth's backbone forwards call fast_rms_layernorm on these instead of the module.
_DIRECT_READ_NORMS = ("norm", "final_layernorm")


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


def _rank0():
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _print_rank0(message):
    if _rank0():
        print(message)


def _keep_accelerate_defaults():
    return os.environ.get("UNSLOTH_FSDP2_ACCELERATE_DEFAULTS", "0").strip().lower() in _TRUTHY


def _compute_dtype(accelerator):
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        str(getattr(accelerator, "mixed_precision", "no"))
    )


_AUTO_POLICY = "_unsloth_auto_mixed_precision_policy"
_POLICY_SEEN = "_unsloth_mixed_precision_policy_seen"


def install_fsdp2_policy_provenance():
    """Tag the policy accelerate builds from `mixed_precision` itself, so a user-written policy with
    the same dtypes is never mistaken for it. Must run before the Accelerator is created."""
    try:
        from accelerate.utils import FullyShardedDataParallelPlugin
    except Exception:
        return False
    original = getattr(FullyShardedDataParallelPlugin, "set_mixed_precision", None)
    if original is None:
        return False
    if getattr(original, _PATCHED, False):
        return True

    @functools.wraps(original)
    def set_mixed_precision(self, mixed_precision, *args, **kwargs):
        before = getattr(self, "mixed_precision_policy", None)
        result = original(self, mixed_precision, *args, **kwargs)
        override = kwargs.get("override", args[1] if len(args) > 1 else False)
        after = getattr(self, "mixed_precision_policy", None)
        setattr(self, _POLICY_SEEN, True)
        if before is None and not override and after is not None:
            setattr(self, _AUTO_POLICY, after)
        return result

    setattr(set_mixed_precision, _PATCHED, True)
    FullyShardedDataParallelPlugin.set_mixed_precision = set_mixed_precision
    return True


def fill_fsdp2_mixed_precision(accelerator):
    """Only rewrites accelerate's automatic policy (every dtype = compute dtype): it casts the loss
    to float16, where the 65536 loss scale overflows and the scaler skips the first steps."""
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    policy = getattr(plugin, "mixed_precision_policy", None)
    if policy is None or _keep_accelerate_defaults():
        return policy
    automatic = getattr(plugin, _AUTO_POLICY, None) is policy
    if not automatic and getattr(plugin, _POLICY_SEEN, False):
        return policy
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy
    except ImportError:
        return policy
    compute = _compute_dtype(accelerator)
    if compute is None or not isinstance(policy, MixedPrecisionPolicy):
        return policy
    if (
        policy.param_dtype != compute
        # torch 2.6 stores reduce_dtype None when it equals param_dtype. None reduces in param_dtype up to
        # torch 2.14 and in the parameter's own dtype from 2.15; both get the explicit float32 below.
        or policy.reduce_dtype not in (None, compute)
        or getattr(policy, "output_dtype", None) not in (None, compute)
    ):
        return policy
    if not automatic:
        # The Accelerator was built before Unsloth was imported, so whether accelerate or the caller
        # wrote this policy is unknown. Only float16 overflows with it.
        if compute != torch.float16:
            return policy
        raise RuntimeError(
            "Unsloth: this FSDP2 Accelerator was created before `import unsloth`, so Unsloth cannot "
            "tell whether its float16 mixed precision policy (float16 gathers, reductions and "
            "outputs, which overflow at the GradScaler's initial loss scale) was chosen by "
            "accelerate or by you. Import unsloth before creating the Accelerator, or set "
            "UNSLOTH_FSDP2_ACCELERATE_DEFAULTS=1 to keep the policy as it is."
        )
    changes = {"reduce_dtype": torch.float32}
    if compute == torch.float16:
        # float16 gathers move the embedding / norm / lm_head backward into float16, where scaled
        # gradients overflow; gather the float32 masters and let autocast cast like one GPU does.
        changes["param_dtype"] = None
    if hasattr(policy, "output_dtype"):
        changes["output_dtype"] = None
    plugin.mixed_precision_policy = dataclasses.replace(policy, **changes)
    return plugin.mixed_precision_policy


def unify_trainable_dtypes(accelerator, model):
    """16-bit full finetuning runs without autocast with float32 norms, which accelerate does not
    upcast and FSDP2 refuses ("FSDP expects uniform original parameter dtype"). A policy the caller
    set is kept; only the master weights are upcast."""
    trainable = [p for p in model.parameters() if p.requires_grad and p.is_floating_point()]
    dtypes = {p.dtype for p in trainable}
    if str(getattr(accelerator, "mixed_precision", "no")) != "no":
        # accelerate upcasts these itself, except 1.13 (`param = param.to(float32)` drops the result).
        if len(dtypes) <= 1:
            return False
        for p in trainable:
            if p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        return True
    half = torch.bfloat16 if torch.bfloat16 in dtypes else torch.float16
    if len(dtypes) <= 1 or half not in dtypes:
        return False
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy
    except ImportError:
        return False
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    if plugin is None:
        return False
    if getattr(plugin, "mixed_precision_policy", None) is None:
        # The policy installed below would gather float8 weights as `half`: refuse before changing anything.
        refuse_float8_weights(accelerator, model, param_dtype = half)
    for p in trainable:
        if p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    if getattr(plugin, "mixed_precision_policy", None) is None:
        plugin.mixed_precision_policy = MixedPrecisionPolicy(
            param_dtype = half, reduce_dtype = torch.float32
        )
        how = f"gathering them in {str(half).replace('torch.', '')} for compute"
    else:
        how = "gathering them as the given mixed_precision_policy says"
    _print_rank0(
        "Unsloth: FSDP2 needs one dtype per unit, and the trainable weights mix "
        f"{sorted(str(d).replace('torch.', '') for d in dtypes)}. Keeping float32 master weights and {how}."
    )
    return True


def _fsdp2_checks_frozen_dtypes():
    """torch < 2.8 asserts one original dtype over every parameter of a unit, frozen ones included
    (`FSDPParamGroup._init_mp_dtypes`); 2.8 checks only the trainable ones."""
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
        return "requires_grad" not in inspect.getsource(FSDPParamGroup._init_mp_dtypes)
    except Exception:
        pass
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
        return (major, minor) < (2, 8)
    except Exception:
        return False


_FLOAT8_DTYPES = tuple(
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, name)
)


def refuse_float8_weights(
    accelerator,
    model,
    frozen_checked = None,
    param_dtype = None,
):
    float8 = [name for name, p in model.named_parameters() if p.dtype in _FLOAT8_DTYPES]
    if not float8:
        return
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    if plugin is None:
        return
    if frozen_checked is None:
        frozen_checked = _fsdp2_checks_frozen_dtypes()
    if param_dtype is None:
        param_dtype = getattr(getattr(plugin, "mixed_precision_policy", None), "param_dtype", None)
    cast = param_dtype is not None and param_dtype not in _FLOAT8_DTYPES
    if not frozen_checked and not cast:
        return
    to = "float32" if frozen_checked else str(param_dtype).replace("torch.", "")
    raise RuntimeError(
        f"Unsloth: accelerate's FSDP2 wrap would turn {len(float8)} float8 weights (e.g. {float8[0]}) "
        f"into {to} without their scales, so the FP8 layers would compute on unscaled values. Use "
        "Unsloth's native FSDP2 (UNSLOTH_FSDP2=1 UNSLOTH_FSDP2_BACKEND=native), which keeps float8 "
        "weights next to their scales, or load a 16-bit checkpoint."
    )


def unify_frozen_dtypes(
    accelerator,
    model,
    frozen_checked = None,
):
    """LoRA on torch < 2.8: float32 adapters next to frozen 16-bit weights in one unit. Upcast the
    frozen weights too (what accelerate <= 1.12 did with `model.to(float32)`); the gather policy
    casts them back down for compute."""
    if frozen_checked is None:
        frozen_checked = _fsdp2_checks_frozen_dtypes()
    if not frozen_checked:
        return False
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if len(dtypes) <= 1:
        return False
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    if plugin is None:
        return False
    refuse_float8_weights(accelerator, model, frozen_checked)
    if (
        getattr(plugin, "mixed_precision_policy", None) is None
        and str(getattr(accelerator, "mixed_precision", "no")) == "no"
    ):
        raise RuntimeError(
            f"Unsloth: FSDP2 on torch {torch.__version__} needs every parameter of a unit to share "
            f"one dtype, but this model mixes {sorted(str(d) for d in dtypes)} and no mixed "
            "precision is set to compute in 16-bit from float32 weights. Enable bf16 / fp16 mixed "
            "precision, or use torch >= 2.8."
        )
    n = 0
    for p in model.parameters():
        # Quantized parameter subclasses keep their storage dtype.
        if type(p) is torch.nn.Parameter and p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
            n += 1
    if n:
        _print_rank0(
            f"Unsloth: FSDP2 on torch {torch.__version__} needs one dtype per unit, frozen weights "
            f"included, so {n} 16-bit parameters are kept in float32 and gathered in the compute dtype."
        )
    return n > 0


def _parents(model):
    parents = {}
    for parent in model.modules():
        for child in parent.children():
            parents.setdefault(id(child), parent)
    return parents


def _fsdp_owner(module, parents, FSDPModule):
    """The FSDP unit whose pre-forward gathers `module`'s own parameters."""
    while module is not None:
        if isinstance(module, FSDPModule):
            return module
        module = parents.get(id(module))
    return None


def _decoder_blocks(model):
    names = getattr(model, "_no_split_modules", None) or ()
    names = set(names)
    if not names:
        return []
    # fully_shard swaps a module's class for an FSDP<Name> subclass, so match along the MRO.
    return [m for m in model.modules() if any(c.__name__ in names for c in type(m).__mro__)]


def _block_units(model, parents, FSDPModule):
    """Each decoder block's FSDP unit: the block itself, or the activation checkpoint wrapper around it
    (accelerate >= 1.16 shards the wrapper, so the block inside is no FSDPModule)."""
    units = []
    for block in _decoder_blocks(model):
        if isinstance(block, FSDPModule):
            units.append(block)
            continue
        parent = parents.get(id(block))
        if (
            isinstance(parent, FSDPModule)
            and getattr(parent, "_checkpoint_wrapped_module", None) is block
        ):
            units.append(parent)
    return units


def _all_ranks_agree(value, device):
    """True only when every rank says True, so every rank takes the same branch."""
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return value
        flag = torch.tensor([1 if value else 0], dtype = torch.int32, device = device)
        dist.all_reduce(flag, op = dist.ReduceOp.MIN)
        return bool(flag.item())
    except Exception:
        return value


def _in_decoder_block(module, block_ids, parents):
    while module is not None:
        parent = parents.get(id(module))
        if id(module) in block_ids or isinstance(parent, torch.nn.ModuleList):
            return True
        module = parent
    return False


def _fused_lora_wrap_problem(
    model,
    fused,
    parents,
    FSDPModule,
    blocks = (),
):
    """None when every fused layer's weights are gathered by a per-block unit, else why not."""
    block_ids = {id(b) for b in blocks}
    for module in fused:
        owner = _fsdp_owner(module, parents, FSDPModule)
        if owner is None or owner is model:
            return "FSDP2 wraps only the root module, not each decoder block"
        if not _in_decoder_block(owner, block_ids, parents):
            # Blocks are always entered through __call__; a unit above them need not be (peft's
            # LoraModel calls the CausalLM's .forward), so its pre-forward gather can be skipped.
            return "FSDP2 wraps a module above the decoder blocks, not each block"
        for sub in module.modules():
            if sub is not module and isinstance(sub, FSDPModule):
                return "FSDP2 made a submodule of a fused LoRA layer its own unit"
    return None


def _gate_fused_lora(
    accelerator,
    model,
    parents,
    FSDPModule,
    blocks = None,
):
    from .llama import _decline_fused_lora_for_fsdp, _fused_lora_modules

    fused = _fused_lora_modules(model)
    # GGUF int8 codes on bases outside fused kernels (UNSLOTH_GGUF_LORA_INT8=1) would stay whole on every rank.
    try:
        from .gguf_packed import drop_gguf_int8_outside_fused
        drop_gguf_int8_outside_fused(model)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        pass
    if not fused or os.environ.get("UNSLOTH_FORCE_FUSED_LORA", "0") == "1":
        model._unsloth_fsdp2_fused_lora = len(fused)
        return len(fused)
    if os.environ.get("UNSLOTH_FSDP2_FUSED_LORA", "1").strip().lower() in _FALSY:
        # A raw loop patches the model before any FSDP plugin exists, so load time could not see it.
        problem = "UNSLOTH_FSDP2_FUSED_LORA=0"
    else:
        if blocks is None:
            blocks = _decoder_blocks(model)
        problem = _fused_lora_wrap_problem(model, fused, parents, FSDPModule, blocks)
    device = getattr(accelerator, "device", None) or torch.device("cpu")
    if not _all_ranks_agree(problem is None, device):
        _decline_fused_lora_for_fsdp(model, problem or "another rank's FSDP2 wrap")
        model._unsloth_fsdp2_fused_lora = 0
        return 0
    model._unsloth_fsdp2_fused_lora = len(fused)
    _print_rank0(
        f"Unsloth: FSDP2 shards each decoder block as its own unit, so {len(fused)} fused LoRA "
        "layers stay on (their weights are gathered before the block's forward)."
    )
    return len(fused)


def _gather_units_read_directly(model, blocks, parents, FSDPModule):
    """Unsloth reads lm_head / final norm weights directly (fused CE, fast RMSNorm), so FSDP's
    pre-forward never gathers their unit (accelerate >= 1.14 splits it off)."""
    if not hasattr(FSDPModule, "unshard"):
        return 0
    targets = []
    get_output = getattr(model, "get_output_embeddings", None)
    output = get_output() if callable(get_output) else None
    if isinstance(output, torch.nn.Module):
        targets.append(output)
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in _DIRECT_READ_NORMS:
            parent = parents.get(id(module))
            if parent is not None and isinstance(
                getattr(parent, "layers", None), torch.nn.ModuleList
            ):
                targets.append(module)
    block_ids = {id(b) for b in blocks}
    units = []
    for target in targets:
        owner = _fsdp_owner(target, parents, FSDPModule)
        if owner is None or owner is model or id(owner) in block_ids:
            continue
        if all(owner is not u for u in units):
            units.append(owner)
    if not units:
        return 0

    # On the root: peft's LoraModel calls the CausalLM's .forward directly, skipping its hooks.
    def _unsloth_gather_direct_reads(module, args):
        for unit in units:
            unit.unshard()

    model.register_forward_pre_hook(_unsloth_gather_direct_reads)
    return len(units)


# Roots after_fsdp2_wrap prepared. generate() runs on the inner model, so the root's pre-forward
# (and its gather of the units Unsloth reads directly) never fires there.
_FSDP2_ROOTS = weakref.WeakSet()


def _param_groups(unit):
    state = unit._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:  # torch < 2.8 keeps a single group
        group = getattr(state, "_fsdp_param_group", None)
        groups = [] if group is None else [group]
    return list(groups)


@contextlib.contextmanager
def fsdp2_full_params_for_generate(module):
    """Every FSDP2 unit of the prepared root holding `module` gathered, and kept gathered, for one
    generate(): Unsloth's fast decode reads weights directly (inference RMSNorm, fast linear), which
    FSDP's per-module hooks never gather, and the post-forward reshard of a block would hand the next
    decode step its shard. Yields False (nothing done) outside accelerate FSDP2."""
    FSDPModule = _fsdp_module_class()
    root = None
    if FSDPModule is not None:
        root = next((r for r in list(_FSDP2_ROOTS) if any(m is module for m in r.modules())), None)
    if root is None:
        yield False
        return
    units = [m for m in root.modules() if isinstance(m, FSDPModule)]
    # The root's first forward lazily initializes FSDP (which state is the root, the comm streams).
    # generate() bypasses it, and the first unit whose forward runs would claim the root instead
    # ("requires running forward through the root module first" at the next training forward).
    lazy_init = getattr(root._get_fsdp_state(), "_lazy_init", None)
    if lazy_init is not None:
        lazy_init()
    saved = []
    try:
        for unit in units:
            for group in _param_groups(unit):
                if hasattr(group, "post_forward_mesh_info"):
                    saved.append((group, group.post_forward_mesh_info))
                    group.post_forward_mesh_info = None  # no reshard after a block's forward
            unit.unshard()
        yield True
    finally:
        for group, info in saved:
            group.post_forward_mesh_info = info
        for unit in reversed(units):
            unit.reshard()


def _output_head_plan(trainer, model, FSDPModule):
    if not isinstance(model, FSDPModule):
        # Replicated (GKD's teacher) unless it holds an FSDP1 wrapper (TRL's ref model) or a DTensor.
        for module in model.modules():
            if (
                isinstance(module, FSDPModule)
                or type(module).__name__ == "FullyShardedDataParallel"
            ):
                return None
        if any(
            hasattr(p, "to_local") or type(p).__name__ == "FlatParameter"
            for p in model.parameters()
        ):
            return None
        return []
    if not hasattr(model, "unshard"):
        return None
    get_output = getattr(model, "get_output_embeddings", None)
    try:
        output = get_output() if callable(get_output) else None
    except Exception:
        output = None
    if not isinstance(output, torch.nn.Module):
        return None
    owner = _fsdp_owner(output, _parents(model), FSDPModule)
    if owner is None:
        return None
    # Only the trained model sees a backward; elsewhere no post-backward would reshard the head.
    trained = [getattr(trainer, name, None) for name in ("model", "model_wrapped")]
    if any(t is not None for t in trained) and not any(model is t for t in trained):
        return None
    units = [model] if owner is model else [model, owner]
    # Unsharding before the root's first forward would let a later unit claim the root.
    lazy_init = getattr(model._get_fsdp_state(), "_lazy_init", None)
    if lazy_init is not None:
        lazy_init()
    groups = [group for unit in units for group in _param_groups(unit)]
    if not groups or not all(hasattr(group, "post_forward_mesh_info") for group in groups):
        return None
    return units


def _keep_head_gathered_past_hidden_forwards(model, plan):
    """Keep the plan's units gathered past a hidden-states forward, which accelerate < 1.14 would reshard."""
    groups = [group for unit in plan for group in _param_groups(unit)]
    saved = []

    def keep(module, args):
        if saved or os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return
        for group in groups:
            saved.append((group, group.post_forward_mesh_info))
            group.post_forward_mesh_info = None

    def restore(module, args, output):
        while saved:
            group, info = saved.pop()
            group.post_forward_mesh_info = info

    def carry_grad(module, args, output):
        # Without a grad-requiring output, the root's post-backward never runs and the head stays gathered.
        if (
            not torch.is_grad_enabled()
            or os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1"
        ):
            return None
        get_output = getattr(module, "get_output_embeddings", None)
        head = get_output() if callable(get_output) else None
        if not isinstance(head, torch.nn.Module) or not any(
            p.requires_grad for p in head.parameters()
        ):
            return None
        if isinstance(output, torch.Tensor):
            hidden = output
        elif isinstance(output, dict):
            hidden = output.get("logits")
        elif isinstance(output, (tuple, list)) and output:
            hidden = output[0]
        else:
            return None
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.requires_grad
            or not hidden.is_floating_point()
        ):
            return None
        hidden = hidden.detach().requires_grad_(True)
        if isinstance(output, torch.Tensor):
            return hidden
        if isinstance(output, dict):
            output["logits"] = hidden
            return output
        return (
            type(output)([hidden, *output[1:]])
            if isinstance(output, list)
            else (hidden, *output[1:])
        )

    model.register_forward_pre_hook(keep)
    # Before FSDP's own post-forward, which registers the pre-backward hook on the outputs.
    model.register_forward_hook(carry_grad, prepend = True)
    model.register_forward_hook(restore, always_call = True)


def fsdp2_gather_output_head(trainer, model):
    """True when the chunked / fused lm_head losses may read ``model``'s output head directly this step.

    Outside FSDP / DeepSpeed nothing is done. Under accelerate FSDP2 the root unit (and the unit owning the
    output head, if accelerate split it off) is gathered now. An OOM must raise, not fall back on one rank."""
    if getattr(trainer, "is_deepspeed_enabled", False):
        return False
    if not getattr(trainer, "is_fsdp_enabled", False):
        return True
    if os.environ.get("UNSLOTH_FSDP2_CHUNKED_HEAD", "1").strip().lower() in _FALSY:
        return False
    plugin = getattr(
        getattr(getattr(trainer, "accelerator", None), "state", None), "fsdp_plugin", None
    )
    if getattr(plugin, "fsdp_version", 1) != 2:
        return False
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not isinstance(model, torch.nn.Module):
        return False
    sharded = isinstance(model, FSDPModule)
    # fully_shard wraps the model in place, so a plan made before prepare is redone once it is sharded.
    if (
        "_unsloth_output_head_plan" not in model.__dict__
        or model.__dict__.get("_unsloth_output_head_plan_sharded") != sharded
    ):
        try:
            plan = _output_head_plan(trainer, model, FSDPModule)
        except (torch.cuda.OutOfMemoryError, getattr(torch, "OutOfMemoryError", MemoryError)):
            raise
        except Exception:
            plan = None
        device = getattr(getattr(trainer, "accelerator", None), "device", None)
        if device is None:
            device = next((p.device for p in model.parameters()), torch.device("cpu"))
        if not _all_ranks_agree(plan is not None, device):
            plan = None
        if plan:
            _keep_head_gathered_past_hidden_forwards(model, plan)
        model.__dict__["_unsloth_output_head_plan"] = plan
        model.__dict__["_unsloth_output_head_plan_sharded"] = sharded
    plan = model.__dict__["_unsloth_output_head_plan"]
    if plan is None:
        return False
    for unit in plan:
        unit.unshard()
    return True


def after_fsdp2_wrap(accelerator, model):
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not isinstance(model, FSDPModule):
        return
    if getattr(model, "_unsloth_fsdp2_prepared", False):
        return
    model._unsloth_fsdp2_prepared = True
    _FSDP2_ROOTS.add(model)
    parents = _parents(model)
    blocks = _block_units(model, parents, FSDPModule)
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    if (
        blocks
        and not _keep_accelerate_defaults()
        and getattr(plugin, "reshard_after_forward", True) is True
        and hasattr(blocks[-1], "set_reshard_after_forward")
    ):
        # Backward starts with the last block, so resharding it after forward only re-gathers it.
        blocks[-1].set_reshard_after_forward(False, recurse = False)
    model._unsloth_fsdp2_blocks = len(blocks)
    model._unsloth_fsdp2_direct_read_units = _gather_units_read_directly(
        model, blocks, parents, FSDPModule
    )
    _gate_fused_lora(accelerator, model, parents, FSDPModule, blocks)
    from .fsdp2_save import reduce_unsharded_trainable_grads

    replicated = reduce_unsharded_trainable_grads(model)
    if replicated:
        _print_rank0(
            f"Unsloth: FSDP2 leaves {len(replicated)} trainable parameters unsharded (e.g. "
            f"{replicated[0]}); their gradients are averaged over ranks like DDP."
        )


def install_fsdp2_prepare_hook():
    """Wrap accelerate's `fsdp2_prepare_model` (looked up by `Accelerator._prepare_fsdp2`)."""
    try:
        import accelerate.accelerator as accelerator_module
    except Exception:
        return False
    original = getattr(accelerator_module, "fsdp2_prepare_model", None)
    if original is None:
        return False
    if getattr(original, _PATCHED, False):
        return True

    @functools.wraps(original)
    def fsdp2_prepare_model(accelerator, model, *args, **kwargs):
        from .fsdp2_native import _forget_outdated_fsdp_classes
        from .fsdp2_qlora import fsdp2_qlora_wrap

        _forget_outdated_fsdp_classes(model.modules())
        plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
        # cpu_ram_efficient_loading reloads the state dict into meta-sharded parameters, which has no
        # entry for an absmax holder: keep the absmax replicated there.
        shard_absmax = not getattr(plugin, "cpu_ram_efficient_loading", False)
        # uint8 storage first: float-packed 4-bit weights would count as frozen 16-bit weights.
        with fsdp2_qlora_wrap(model, original, shard_absmax = shard_absmax) as qlora:
            fill_fsdp2_mixed_precision(accelerator)
            refuse_float8_weights(accelerator, model)
            unify_trainable_dtypes(accelerator, model)
            unify_frozen_dtypes(accelerator, model)
            model = original(accelerator, model, *args, **kwargs)
        if qlora is not None:
            note = "" if qlora["patched"] else f" FSDPParam was not patched: {qlora['reason']}."
            if qlora.get("reverted"):
                note += f" {qlora['reverted']} float-packed weights kept as uint8, which this wrap preserves."
            if qlora.get("absmax_sharded"):
                note += f" absmax of {qlora['absmax_sharded']} sharded with them."
            _print_rank0(
                f"Unsloth: FSDP2 QLoRA: {qlora['params4bit']} 4-bit weights packed as "
                f"{'/'.join(qlora['storage'])} ({qlora['converted']} repacked from uint8).{note}"
            )
        after_fsdp2_wrap(accelerator, model)
        return model

    setattr(fsdp2_prepare_model, _PATCHED, True)
    accelerator_module.fsdp2_prepare_model = fsdp2_prepare_model
    install_fsdp2_bnb_optimizer_hook()
    return True


_BNB_ALTERNATIVE = (
    "Use optim = 'adamw_8bit' / 'paged_adamw_8bit' (bitsandbytes Adam / AdamW step each rank's local "
    "shard), or optim = 'adamw_torch' / 'adamw_torch_fused'."
)


def _localize_or_refuse_bnb(objects):
    """accelerate's FSDP2 swaps the optimizer's parameters for DTensors in Accelerator._prepare_fsdp2;
    bitsandbytes' kernels take plain tensors. A bitsandbytes Adam / AdamW is made to step the local
    shards (fsdp2_bnb_optim, as native FSDP2 does); any other bitsandbytes optimizer is refused here,
    before its first step would fail with "got mixed torch.Tensor and DTensor" (unsloth#3551)."""
    from .fsdp2_native import _inner_optimizer, _is_bnb_optimizer_class, _optimizer_on_cpu
    for obj in objects:
        if not isinstance(obj, torch.optim.Optimizer):
            continue
        inner = _inner_optimizer(obj)
        retag = getattr(inner, "_unsloth_retag_token_rows", None)
        if callable(retag):
            retag()  # AdamW4bit's PEFT token rows are tagged on the parameters this swap replaced
        if not _is_bnb_optimizer_class(type(inner)):
            continue
        from .fsdp2_bnb_optim import (
            bnb_local_shards_enabled,
            bnb_steps_cpu_tensors,
            localize_bnb_optimizer,
        )

        name = type(inner).__name__
        if not bnb_local_shards_enabled():
            raise ValueError(
                f"Unsloth: FSDP2 shards parameters as DTensors, which bitsandbytes' {name} cannot step, "
                "and UNSLOTH_FSDP2_BNB_LOCAL=0 turns off stepping the local shards. Unset it, or use "
                "optim = 'adamw_torch' / 'adamw_torch_fused'."
            )
        if _optimizer_on_cpu(inner) and not bnb_steps_cpu_tensors():
            raise ValueError(
                f"Unsloth: FSDP2 keeps the parameters on the CPU (CPU offload), and this bitsandbytes "
                f"cannot step CPU tensors with {name}. Upgrade bitsandbytes (>= 0.50), turn CPU offload "
                "off, or use optim = 'adamw_torch'."
            )
        if not localize_bnb_optimizer(inner):
            raise ValueError(
                f"Unsloth: FSDP2 shards parameters as DTensors, which bitsandbytes' {name} cannot step "
                "(only bitsandbytes Adam / AdamW, Lion, AdEMAMix, SGD, RMSprop and Adagrad step local shards). "
                f"{_BNB_ALTERNATIVE}"
            )
        _print_rank0(
            f"Unsloth: FSDP2 keeps the bitsandbytes optimizer ({name}): it steps each rank's local "
            "shard of the DTensor parameters (8-bit state per shard)."
        )


def install_fsdp2_bnb_optimizer_hook():
    """Wrap Accelerator._prepare_fsdp2: after it maps the optimizer onto the DTensor parameters,
    localize (or refuse) a bitsandbytes optimizer."""
    try:
        from accelerate import Accelerator
    except Exception:
        return False
    original = getattr(Accelerator, "_prepare_fsdp2", None)
    if original is None:
        return False
    if getattr(original, _PATCHED, False):
        return True

    @functools.wraps(original)
    def _prepare_fsdp2(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        _localize_or_refuse_bnb(result if isinstance(result, (tuple, list)) else (result,))
        return result

    setattr(_prepare_fsdp2, _PATCHED, True)
    Accelerator._prepare_fsdp2 = _prepare_fsdp2
    return True


def install_fsdp2_no_sync():
    """accelerate < 1.11 looks for `model.no_sync`, which FSDP2 modules lack."""
    try:
        from accelerate import Accelerator
    except Exception:
        return False
    original = Accelerator.no_sync
    if getattr(original, _PATCHED, False):
        return True
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    if "set_requires_gradient_sync" in source:
        return True

    @contextlib.contextmanager
    def no_sync(self, model):
        if getattr(self, "is_fsdp2", False) and hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(False)
            try:
                yield
            finally:
                model.set_requires_gradient_sync(True)
        else:
            with original(self, model):
                yield

    no_sync.__doc__ = original.__doc__
    setattr(no_sync, _PATCHED, True)
    Accelerator.no_sync = no_sync
    return True


def _offloaded_dtensor_grads(parameters):
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    for param in parameters:
        grad = getattr(param, "grad", None)
        if isinstance(grad, DTensor):
            local = getattr(grad, "_local_tensor", None)
            if local is not None and local.device.type == "cpu":
                return True
    return False


def install_fsdp2_offload_clip():
    """Offloaded grads take the native clip: accelerate's CPU DTensor all-reduce fails on NCCL-only groups."""
    try:
        from accelerate import Accelerator
    except Exception:
        return False
    original = Accelerator.clip_grad_norm_
    if getattr(original, _PATCHED, False):
        return True

    @functools.wraps(original)
    def clip_grad_norm_(
        self,
        parameters,
        max_norm,
        norm_type = 2,
    ):
        if getattr(self, "is_fsdp2", False):
            parameters = list(parameters)
            if _offloaded_dtensor_grads(parameters):
                from .fsdp2_native import native_clip_grad_norm_
                self.unscale_gradients()
                return native_clip_grad_norm_(parameters, max_norm, norm_type)
        return original(self, parameters, max_norm, norm_type = norm_type)

    setattr(clip_grad_norm_, _PATCHED, True)
    Accelerator.clip_grad_norm_ = clip_grad_norm_
    return True


def install_fsdp2_peft_full_state_dict():
    """accelerate < 1.15 builds an FSDP2 PEFT model's FULL_STATE_DICT checkpoint (what Trainer writes for
    resuming) from `get_peft_model_state_dict`, i.e. each rank's DTensor shard, and rank 0 saves only
    its own. Backport of the 1.15 fix: gather the trainable weights with `get_model_state_dict`."""
    try:
        import accelerate.utils.fsdp_utils as fsdp_utils
    except Exception:
        return False
    original_get = getattr(fsdp_utils, "_get_model_state_dict", None)
    original_set = getattr(fsdp_utils, "_set_model_state_dict", None)
    is_peft_model = getattr(fsdp_utils, "is_peft_model", None)
    if original_get is None or original_set is None or is_peft_model is None:
        return False
    if getattr(original_get, _PATCHED, False):
        return True
    try:
        source = inspect.getsource(original_get)
        parameters = inspect.signature(original_get).parameters
    except (OSError, TypeError, ValueError):
        return False
    if "full_state_dict" in source or "sd_options" not in parameters:
        return True

    def _full_peft(model, adapter_only, sd_options):
        return (
            adapter_only
            and sd_options is not None
            and getattr(sd_options, "full_state_dict", False)
            and is_peft_model(model)
        )

    @functools.wraps(original_get)
    def _get_model_state_dict(
        model,
        adapter_only = False,
        sd_options = None,
    ):
        if _full_peft(model, adapter_only, sd_options):
            from torch.distributed.checkpoint.state_dict import get_model_state_dict

            from .fsdp2_native import frozen_tables_hidden

            options = dataclasses.replace(sd_options, ignore_frozen_params = True)
            with frozen_tables_hidden(model):  # a frozen lookup table is no adapter weight
                return get_model_state_dict(model, options = options)
        return original_get(model, adapter_only = adapter_only, sd_options = sd_options)

    @functools.wraps(original_set)
    def _set_model_state_dict(
        model,
        state_dict,
        adapter_only = False,
        sd_options = None,
    ):
        if _full_peft(model, adapter_only, sd_options):
            from torch.distributed.checkpoint.state_dict import set_model_state_dict
            options = dataclasses.replace(sd_options, strict = False)
            return set_model_state_dict(model, state_dict, options = options)
        return original_set(model, state_dict, adapter_only = adapter_only, sd_options = sd_options)

    setattr(_get_model_state_dict, _PATCHED, True)
    setattr(_set_model_state_dict, _PATCHED, True)
    fsdp_utils._get_model_state_dict = _get_model_state_dict
    fsdp_utils._set_model_state_dict = _set_model_state_dict
    return True


def _trl_prepare_fsdp_knows_fsdp2(function):
    try:
        return "fsdp_version" in inspect.getsource(function)
    except (OSError, TypeError):
        return False


def _rebind_trl_prepare_fsdp(modules, original, wrapped):
    for module in modules:
        if module is not None and getattr(module, "prepare_fsdp", None) is original:
            try:
                module.prepare_fsdp = wrapped
            except Exception:
                pass


def install_fsdp2_trl_prepare_hook(trainer = None, import_trl = False):
    """Patch TRL's FSDP1-only prepare_fsdp for FSDP2; TRL imports it by name, so rebind those modules too."""
    if not import_trl and "trl" not in sys.modules:
        return False
    try:
        import trl.models.utils as trl_utils
    except Exception:
        return False
    current = getattr(trl_utils, "prepare_fsdp", None)
    if current is None:
        return False
    if getattr(current, _PATCHED, False):
        original, wrapped = current.__wrapped__, current
    elif _trl_prepare_fsdp_knows_fsdp2(current):
        return False
    else:
        original = current

        @functools.wraps(original)
        def prepare_fsdp(model, accelerator):
            plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
            if getattr(plugin, "fsdp_version", 1) != 2:
                return original(model, accelerator)
            FSDPModule = _fsdp_module_class()
            if FSDPModule is None or not isinstance(model, FSDPModule):
                import accelerate.accelerator as accelerator_module

                # Frozen first: accelerate >= 1.13 keeps frozen params out of the float32 master upcast.
                model.requires_grad_(False)
                model = accelerator_module.fsdp2_prepare_model(accelerator, model)
            model.eval()
            return model

        setattr(prepare_fsdp, _PATCHED, True)
        trl_utils.prepare_fsdp = wrapped = prepare_fsdp
    modules = [
        m for name, m in list(sys.modules.items()) if name == "trl" or name.startswith("trl.")
    ]
    if trainer is not None:
        modules += [sys.modules.get(cls.__module__) for cls in type(trainer).__mro__]
    _rebind_trl_prepare_fsdp(modules, original, wrapped)
    return True


def install_fsdp2_hooks():
    """Everything FSDP2 needs before an Accelerator exists; also for raw `Accelerator.prepare()` loops."""
    install_fsdp2_policy_provenance()
    install_fsdp2_prepare_hook()
    install_fsdp2_no_sync()
    install_fsdp2_offload_clip()
    install_fsdp2_peft_full_state_dict()
    install_fsdp2_trl_prepare_hook()
    from .fsdp2_save import install_dcp_bnb_state_dict

    install_dcp_bnb_state_dict()


def fsdp2_trainer_setup(trainer):
    """Returns (keep_fused_lora, reason); False for FSDP1 and for a root-only FSDP2 wrap."""
    accelerator = getattr(trainer, "accelerator", None)
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    if plugin is None or getattr(plugin, "fsdp_version", 1) != 2:
        return False, None
    install_fsdp2_prepare_hook()
    install_fsdp2_no_sync()
    install_fsdp2_offload_clip()
    install_fsdp2_peft_full_state_dict()
    # TRL prepares the reference model right after this Trainer.__init__ returns.
    install_fsdp2_trl_prepare_hook(trainer, import_trl = True)
    from .fsdp2_save import install_dcp_bnb_state_dict

    install_dcp_bnb_state_dict()
    if os.environ.get("UNSLOTH_FSDP2_FUSED_LORA", "1").strip().lower() in _FALSY:
        return False, "UNSLOTH_FSDP2_FUSED_LORA=0"
    if getattr(plugin, "auto_wrap_policy", None) is None:
        return False, "FSDP2 wraps only the root module (auto_wrap_policy NO_WRAP)"
    return True, None
