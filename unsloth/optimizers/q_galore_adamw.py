# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from Q-GaLore (https://github.com/VITA-Group/Q-GaLore)
# Original paper: "Q-GaLore: Quantized GaLore with INT4 Projection and
# Layer-Adaptive Low-Rank Gradients" (arXiv:2407.08296)

import inspect
import torch
from typing import Optional, List

from unsloth_zoo.device_type import device_synchronize
from .q_galore_projector import (
    GaLoreProjector,
    _quantize,
    _quantize_stochastic,
    _dequantize,
    _grid_values,
)

__all__ = ["QGaLoreAdamW8bit", "install_weight_quant_hooks"]


def _bf16_sr_enabled():
    from .bf16_stochastic_rounding import bf16_stochastic_rounding_enabled
    return bf16_stochastic_rounding_enabled()


def _round_into(dst, src, generator):
    from .bf16_stochastic_rounding import stochastic_round_to_bf16_
    stochastic_round_to_bf16_(dst, src, generator)


_WEIGHT_GRID = "weight_quant_grid"

try:
    import bitsandbytes.functional as bnb_F
    from bitsandbytes.optim.optimizer import Optimizer2State
    _HAS_BNB = True
except ImportError:
    _HAS_BNB = False
    # Fallback base so the module can still be imported.
    Optimizer2State = torch.optim.Optimizer


def _require_bnb():
    if not _HAS_BNB:
        raise ImportError(
            "Unsloth: Q-GaLore requires bitsandbytes. Install it with: pip install bitsandbytes"
        )


class QGaLoreAdamW8bit(Optimizer2State):
    """AdamW optimizer with 8-bit states, GaLore low-rank gradient projection,
    and optional INT8 weight quantization.

    This optimizer combines three memory-saving techniques:

    1. **8-bit optimizer states** (via bitsandbytes) — Adam's first and second
       moments are stored in 8-bit, reducing optimizer state memory by ~4×.

    2. **GaLore low-rank gradient projection** — gradients are projected into a
       low-rank subspace before the optimizer step, then projected back.  The
       projection matrix itself can be quantized to INT4.

    3. **INT8 weight quantization** — model weights are stored in INT8 during
       training with stochastic rounding, reducing weight memory by ~2× for
       eligible layers.

    Param group keys consumed by GaLore projection:
        ``rank``, ``update_proj_gap``, ``scale``, ``proj_type``,
        ``quant`` (projection quantization), ``quant_group_size``,
        ``quant_n_bit``, ``cos_threshold``, ``gamma_proj``, ``queue_size``

    Param group keys for weight quantization:
        ``weight_quant``, ``stochastic_round``, ``weight_group_size``
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        min_8bit_size: int = 4096,
        percentile_clipping: int = 100,
        block_wise: bool = True,
        is_paged: bool = False,
        seed: int = 3407,
    ):
        _require_bnb()
        bnb_parameters = inspect.signature(Optimizer2State.__init__).parameters
        legacy_kwargs = {}
        for name, value, default in (
            ("percentile_clipping", percentile_clipping, 100),
            ("block_wise", block_wise, True),
        ):
            if name in bnb_parameters:
                legacy_kwargs[name] = value
            elif value != default:
                raise ValueError(
                    f"This bitsandbytes version no longer supports {name}={value}; "
                    f"use {name}={default}."
                )
        super().__init__(
            "adam",
            params,
            lr = lr,
            betas = betas,
            eps = eps,
            weight_decay = weight_decay,
            optim_bits = 8,
            min_8bit_size = min_8bit_size,
            is_paged = is_paged,
            **legacy_kwargs,
        )
        # Seeded per (seed, param, step), not global RNG: DP replicas must stay identical.
        self._requant_seed = int(seed)
        self._requant_generators = {}

    def _rng_seed(self, gindex, pindex, step, stream):
        step = step.item() if torch.is_tensor(step) else step
        return (
            getattr(self, "_requant_seed", 3407)
            + 0x5EED
            + gindex * 1000003
            + pindex * 10007
            + int(step) * 2654435761
            + stream * 0x9E3779B97F4A7C15
        ) & 0x7FFFFFFFFFFFFFFF

    def _requant_generator(self, device, gindex, pindex, step):
        generators = self.__dict__.setdefault("_requant_generators", {})
        key = str(device)
        g = generators.get(key)
        if g is None:
            g = generators[key] = torch.Generator(device = device)
        g.manual_seed(self._rng_seed(gindex, pindex, step, 1))
        return g

    def state_dict(self):
        # A raw GaLoreProjector fails transformers' weights_only resume load and keeps its tensors on CPU.
        state_dict = super().state_dict()
        params = [p for g in self.param_groups for p in g["params"]]
        for key, param_state in state_dict["state"].items():
            if isinstance(param_state, dict) and isinstance(
                param_state.get("projector"), GaLoreProjector
            ):
                state_dict["state"][key] = param_state = {
                    **param_state,
                    "projector": param_state["projector"].state_dict(),
                }
            p = params[key] if isinstance(key, int) and key < len(params) else None
            if isinstance(param_state, dict) and getattr(p, "_q_scales", None) is not None:
                # The checkpoint holds dense weights; only the same scales/zeros rebuild the same codes.
                state_dict["state"][key] = {
                    **param_state,
                    _WEIGHT_GRID: {"scales": p._q_scales.clone(), "zeros": p._q_zeros.clone()},
                }
        return state_dict

    def load_state_dict(self, state_dict, *args, **kwargs):
        # Projectors bypass the base cast, which would downcast float32 bases to the param dtype.
        projectors, grids, state = {}, {}, {}
        for key, param_state in state_dict["state"].items():
            projector = param_state.get("projector") if isinstance(param_state, dict) else None
            if isinstance(projector, GaLoreProjector):
                projector = projector.state_dict()
            if isinstance(projector, dict):
                param_state = {k: v for k, v in param_state.items() if k != "projector"}
                projectors[key] = projector
            if isinstance(param_state, dict) and isinstance(param_state.get(_WEIGHT_GRID), dict):
                grids[key] = param_state[_WEIGHT_GRID]
                param_state = {k: v for k, v in param_state.items() if k != _WEIGHT_GRID}
            state[key] = param_state
        super().load_state_dict({**state_dict, "state": state}, *args, **kwargs)
        saved_ids = (i for g in state_dict["param_groups"] for i in g["params"])
        params = (p for g in self.param_groups for p in g["params"])
        for key, p in zip(saved_ids, params):
            if key in projectors:
                self.state[p]["projector"] = GaLoreProjector.from_state_dict(
                    projectors[key], device = p.device
                )
            grid = grids.get(key)
            # Only a dense-reloaded weight takes the saved grid; live codes keep their own.
            if (
                grid is not None
                and hasattr(p, "_q_scales")
                and p._q_scales is None
                and p.shape == getattr(p, "_q_shape", None)
            ):
                p._q_scales = grid["scales"].to(p.device)
                p._q_zeros = grid["zeros"].to(p.device)
                p._q_data = None

    @torch.no_grad()
    def step(self, closure = None):
        """Perform a single optimization step.

        For each parameter that has a ``rank`` key in its param group, the
        following sequence is executed:

        1. If ``weight_quant`` is set, dequantize the INT8 weight to float.
        2. Project the gradient to low-rank via the cached ``GaLoreProjector``.
        3. Perform the 8-bit Adam update in the low-rank space.
        4. Project the update back to full rank and add to saved weight.
        5. If ``weight_quant`` is set, re-quantize the weight to INT8.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True

        for gindex, group in enumerate(self.param_groups):
            for pindex, p in enumerate(group["params"]):
                if p.grad is None:
                    # Unrouted weights were densified by the model pre-hook; requantize to restore their codes.
                    if self._has_weight_quant(p, group) and _is_materialized(p):
                        _store_codes(
                            p,
                            _quantize(
                                _grid_values(p.data, p._q_scales, p._q_zeros),
                                q_group_size = group.get("weight_group_size", 128),
                                prev_scales = p._q_scales,
                                prev_zeros = p._q_zeros,
                                scale_dtype = p.data.dtype,
                            ),
                            p.data.dtype,
                        )
                    continue

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0

                has_weight_quant = self._has_weight_quant(p, group)

                if has_weight_quant:
                    _materialize_weight(p)

                if "rank" in group:
                    if "projector" not in state:
                        state["projector"] = GaLoreProjector(
                            rank = group["rank"],
                            update_proj_gap = group.get("update_proj_gap", 200),
                            scale = group.get("scale", 0.25),
                            proj_type = group.get("proj_type", "std"),
                            quant = group.get("quant", False),
                            group_size = group.get("quant_group_size", -1),
                            n_bit = group.get("quant_n_bit", 4),
                            cos_threshold = group.get("cos_threshold", 0.4),
                            gamma_proj = group.get("gamma_proj", 2.0),
                            queue_size = group.get("queue_size", 5),
                        )

                stochastic = has_weight_quant and group.get("stochastic_round", True)
                # Without weight quantization (the default) a bfloat16 weight takes the projected-back update in
                # float32 and is rounded back stochastically, as Unsloth's bfloat16 stochastic rounding does for
                # other optimizers; round to nearest dropped updates below the weight's spacing.
                sr_weight = (
                    not has_weight_quant
                    and "rank" in group
                    and p.dtype == torch.bfloat16
                    and group.get("stochastic_round", True)
                    and _bf16_sr_enabled()
                )
                fp32_sum = None
                full_rank_grad = p.grad
                try:
                    if "rank" in group:
                        # Temporarily disable weight decay for GaLore params; it is applied manually after project-back.
                        if "weight_decay" in group and group["weight_decay"] > 0:
                            group["_wd_saved"] = group["weight_decay"]
                            group["weight_decay"] = 0

                        grad = state["projector"].project(
                            full_rank_grad,
                            state["step"],
                            seed = self._rng_seed(gindex, pindex, state["step"], 0),
                        )

                        # Zero p.data so the 8-bit update writes the pure delta; rebinding keeps the weight, so no clone.
                        p._saved_data = p.data
                        p.data = torch.zeros_like(grad, dtype = p.data.dtype, device = p.data.device)
                        p.grad = grad

                    if "state1" not in state:
                        self.init_state(group, p, gindex, pindex)

                    self.prefetch_state(p)
                    self.update_step(group, p, gindex, pindex)
                    if "rank" in group:
                        update = state["projector"].project_back(p.data)
                        # Stochastic requant decides codes from an fp32 sum: bf16 rounds away sub-ulp updates.
                        # Exact grid values, not the 16-bit image, so a zero update requantizes to the same codes.
                        if has_weight_quant and p._q_scales is not None:
                            fp32_sum = _grid_values(p._saved_data, p._q_scales, p._q_zeros)
                        elif (stochastic or sr_weight) and p._saved_data.dtype in (
                            torch.float16,
                            torch.bfloat16,
                        ):
                            fp32_sum = p._saved_data.float()
                except BaseException:
                    # auto_find_batch_size catches an OOM here and retries the step.
                    self._undo_low_rank_swap(group, p, full_rank_grad)
                    raise

                if "rank" in group:
                    target = p._saved_data if fp32_sum is None else fp32_sum
                    # Decay the pre-update weight BEFORE adding the update; only p._saved_data is touched.
                    if "_wd_saved" in group:
                        target.add_(
                            target,
                            alpha = -group["lr"] * group["_wd_saved"],
                        )
                        group["weight_decay"] = group["_wd_saved"]
                        del group["_wd_saved"]

                    target.add_(update)
                    p.data = p._saved_data
                    if sr_weight and fp32_sum is not None:
                        _round_into(
                            p.data,
                            fp32_sum,
                            self._requant_generator(fp32_sum.device, gindex, pindex, state["step"]),
                        )
                        fp32_sum = None
                    # A loop-local name outlives the iteration (+64 MiB).
                    del update, target
                    p.grad = full_rank_grad
                    del p._saved_data

                if has_weight_quant:
                    float_data = p.data if fp32_sum is None else fp32_sum
                    gsize = group.get("weight_group_size", 128)
                    grid = dict(prev_scales = p._q_scales, prev_zeros = p._q_zeros)
                    if stochastic:
                        quantized = _quantize_stochastic(
                            float_data,
                            q_group_size = gsize,
                            generator = self._requant_generator(
                                float_data.device, gindex, pindex, state["step"]
                            ),
                            scale_dtype = p.data.dtype,
                            **grid,
                        )
                    else:
                        quantized = _quantize(
                            float_data, q_group_size = gsize, scale_dtype = p.data.dtype, **grid
                        )
                    _store_codes(p, quantized, p.data.dtype)
                    del float_data, quantized
                fp32_sum = None

        device_synchronize()

        return loss

    @staticmethod
    def _undo_low_rank_swap(group: dict, p: torch.Tensor, full_rank_grad) -> None:
        """Put back the weight, gradient and weight decay a failed low-rank step swapped out, so a
        retried step does not train zeroed weights with weight decay off."""
        if "_wd_saved" in group:
            group["weight_decay"] = group.pop("_wd_saved")
        saved = getattr(p, "_saved_data", None)
        if saved is not None:
            p.data = saved
            del p._saved_data
        p.grad = full_rank_grad

    @staticmethod
    def _has_weight_quant(p: torch.Tensor, group: dict) -> bool:
        return (
            group.get("weight_quant", False)
            and hasattr(p, "_q_scales")  # tag set by init_weight_quantization()
        )

    @staticmethod
    def init_weight_quantization(
        model: torch.nn.Module,
        param_groups: list,
        group_size: int = 128,
        stochastic: bool = True,
    ) -> None:
        """Tag INT8-eligible weights; they stay float until the first step() quantizes them, so the
        first forward and backward pass runs correctly."""
        weight_quant_params = set()
        for group in param_groups:
            if group.get("weight_quant", False):
                for p in group["params"]:
                    weight_quant_params.add(id(p))

        for name, p in model.named_parameters():
            if id(p) in weight_quant_params:
                # The first step() quantizes; dummy scales keep _has_weight_quant() True on that step.
                p._q_scales = None
                p._q_zeros = None
                p._q_shape = p.data.shape
                p._stochastic_round = stochastic
                p._weight_group_size = group_size


def _is_placeholder(p):
    return getattr(p, "_q_scales", None) is not None and p.shape != p._q_shape


def _is_materialized(p):
    return getattr(p, "_q_scales", None) is not None and p.shape == p._q_shape


def _dequantized(p):
    return _dequantize(p._q_data, p._q_scales, p._q_zeros, p._q_shape).to(p.device)


def _store_codes(p, quantized, dtype):
    q, scales, zeros, shape = quantized
    p._q_data = q.to(p.data.device)
    p._q_scales = scales
    p._q_zeros = zeros
    p._q_shape = shape
    p.data = torch.empty(1, dtype = dtype, device = p.data.device)


def _materialize_weight(p):
    if _is_placeholder(p):
        p.data = _dequantized(p)
        p._q_data = None


def _weight_quant_pre_hook(module, args):
    """Forward pre-hook: dequantize INT8 weights to float before forward."""
    for p in module.parameters(recurse = False):
        _materialize_weight(p)


def _weight_quant_model_pre_hook(module, args, kwargs):
    # Runs outside torch.compile'd submodules, whose own pre-hooks never see the placeholder.
    for p in module.parameters():
        _materialize_weight(p)


def _weight_quant_state_dict_hook(module, state_dict, prefix, local_metadata):
    """Serialize full weights without materializing the live placeholders."""
    for name, p in module.named_parameters(recurse = False, remove_duplicate = False):
        if _is_placeholder(p):
            state_dict[prefix + name] = _dequantized(p)


def _weight_quant_load_state_dict_hook(module, state_dict, prefix, *args):
    # Loaded values must win over the INT8 copy, so drop it.
    for name, p in module.named_parameters(recurse = False, remove_duplicate = False):
        if prefix + name in state_dict and getattr(p, "_q_scales", None) is not None:
            _materialize_weight(p)
            p._q_scales = None
            p._q_zeros = None
            p._q_data = None


def install_weight_quant_hooks(model: torch.nn.Module) -> list:
    """Register forward and checkpoint hooks for INT8 weights; returns handles to remove them later."""
    handles = [
        model.register_forward_pre_hook(
            _weight_quant_model_pre_hook, prepend = True, with_kwargs = True
        )
    ]
    for module in model.modules():
        has_quant_param = any(hasattr(p, "_q_scales") for p in module.parameters(recurse = False))
        if has_quant_param:
            handles.append(module.register_forward_pre_hook(_weight_quant_pre_hook))
            handles.append(module.register_state_dict_post_hook(_weight_quant_state_dict_hook))
            handles.append(
                module.register_load_state_dict_pre_hook(_weight_quant_load_state_dict_hook)
            )
    return handles


_DEFAULT_GALORE_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}


def make_q_galore_param_groups(
    model: torch.nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    rank: int = 256,
    update_proj_gap: int = 200,
    scale: float = 0.25,
    proj_quant: bool = True,
    proj_quant_group_size: int = -1,
    proj_quant_n_bit: int = 4,
    weight_quant: bool = False,
    stochastic_round: bool = True,
    weight_group_size: int = 128,
    cos_threshold: float = 0.4,
    gamma_proj: float = 2.0,
    queue_size: int = 5,
    target_modules: Optional[List[str]] = None,
) -> list:
    """Build param groups suitable for :class:`QGaLoreAdamW8bit`.

    Two-dimensional parameters matching ``target_modules`` (or the default set of attention
    and MLP projection names) are placed in the GaLore group.  All other
    trainable parameters go into the non-GaLore group.

    Args:
        model: The model whose parameters to partition.
        lr: Learning rate for all parameter groups.
        weight_decay: Weight decay coefficient.
        rank: GaLore projection rank.
        update_proj_gap: Steps between SVD recomputations.
        scale: Scaling factor for project-back.
        proj_quant: Quantize projection matrices.
        proj_quant_group_size: Group size for projection quantization.
        proj_quant_n_bit: Bit-width for projection quantization.
        weight_quant: Enable INT8 weight quantization for GaLore params.
        stochastic_round: Use stochastic rounding for weight quantization.
        weight_group_size: Group size for weight quantization.
        cos_threshold: Cosine similarity threshold for adaptive scheduling.
        gamma_proj: Multiplier for update_proj_gap when subspace is stable.
        queue_size: Rolling window size for stability tracking.
        target_modules: Module name substrings to match for GaLore.  If None,
            uses the default set of attention/MLP projection names.

    Returns:
        List of two param group dicts: ``[galore_group, non_galore_group]``.
    """
    targets = set(target_modules) if target_modules is not None else _DEFAULT_GALORE_TARGETS

    galore_params = []
    non_galore_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # GaLoreProjector requires matrices; biases, norms, and stacked experts use ordinary AdamW.
        name_parts = name.split(".")
        is_galore = param.dim() == 2 and any(t in name_parts for t in targets)

        if is_galore:
            galore_params.append(param)
        else:
            non_galore_params.append(param)

    groups = []

    if galore_params:
        groups.append(
            {
                "params": galore_params,
                "lr": lr,
                "weight_decay": weight_decay,
                "rank": rank,
                "update_proj_gap": update_proj_gap,
                "scale": scale,
                "proj_type": "std",
                "quant": proj_quant,
                "quant_group_size": proj_quant_group_size,
                "quant_n_bit": proj_quant_n_bit,
                "weight_quant": weight_quant,
                "stochastic_round": stochastic_round,
                "weight_group_size": weight_group_size,
                "cos_threshold": cos_threshold,
                "gamma_proj": gamma_proj,
                "queue_size": queue_size,
            }
        )

    if non_galore_params:
        groups.append(
            {
                "params": non_galore_params,
                "lr": lr,
                "weight_decay": weight_decay,
            }
        )

    return groups
