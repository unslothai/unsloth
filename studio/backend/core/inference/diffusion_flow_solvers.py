# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any

FLOW_SOLVER_KINDS = ("unipc_2m", "dpmpp_2m")
_INNER_ATTR = "_unsloth_flow_inner"
# Diffusers' UniPCMultistepScheduler.set_timesteps endpoint margin for use_flow_sigmas.
_UNIPC_EPS = 1e-6


def is_flow_euler(scheduler: Any) -> bool:
    if scheduler is None:
        return False
    names = {c.__name__ for c in type(scheduler).__mro__}
    if "FlowMatchEulerDiscreteScheduler" not in names:
        return False
    config = getattr(scheduler, "config", None) or {}
    return not config.get("stochastic_sampling") and not config.get("invert_sigmas")


def _inner(kind: str) -> Any:
    import diffusers

    common = dict(
        num_train_timesteps = 1000,
        solver_order = 2,
        prediction_type = "flow_prediction",
        use_flow_sigmas = True,
        final_sigmas_type = "zero",
        lower_order_final = True,
    )
    if kind == "unipc_2m":
        return diffusers.UniPCMultistepScheduler(solver_type = "bh2", predict_x0 = True, **common)
    if kind == "dpmpp_2m":
        return diffusers.DPMSolverMultistepScheduler(
            algorithm_type = "dpmsolver++", solver_type = "midpoint", **common
        )
    raise ValueError(f"Unknown flow solver '{kind}'.")


def _sync_inner(outer: Any) -> None:
    import torch

    inner = getattr(outer, _INNER_ATTR)
    sigmas = outer.sigmas.detach().to("cpu", torch.float32)
    steps = int(sigmas.numel()) - 1
    unipc = getattr(outer, "flow_solver", None) == "unipc_2m"
    if unipc and abs(float(sigmas[0]) - 1.0) < _UNIPC_EPS:
        # UniPC's own flow grid moves a first sigma of 1 off the endpoint: alpha = 1 - sigma = 0
        # puts log(0) = -inf into its corrector solve, which older torch returns as NaN. Applied to a
        # private copy so the outer scheduler (and the model's timesteps) keep sigma 1.
        sigmas = sigmas.clone()
        sigmas[0] = float(sigmas[0]) - _UNIPC_EPS
    inner.sigmas = sigmas
    # Solver needs only the step count; the outer timesteps drive the model.
    inner.timesteps = torch.arange(steps, dtype = torch.int64)
    inner.num_inference_steps = steps
    order = inner.config.solver_order
    inner.model_outputs = [None] * order
    if hasattr(inner, "timestep_list"):
        inner.timestep_list = [None] * order
    if hasattr(inner, "last_sample"):
        inner.last_sample = None
    inner.lower_order_nums = 0
    inner._step_index = None
    inner._begin_index = None


def _make_init(base: type, kind: str) -> Any:
    from functools import wraps

    @wraps(base.__init__)
    def __init__(self, *args, **kwargs):
        base.__init__(self, *args, **kwargs)
        setattr(self, _INNER_ATTR, _inner(kind))

    return __init__


def _make_set_timesteps(base: type) -> Any:
    from functools import wraps

    # wraps keeps the signature retrieve_timesteps checks for sigmas / mu.
    @wraps(base.set_timesteps)
    def set_timesteps(self, *args, **kwargs):
        out = base.set_timesteps(self, *args, **kwargs)
        _sync_inner(self)
        return out

    return set_timesteps


def _step(
    self,
    model_output,
    timestep,
    sample,
    *args,
    return_dict: bool = True,
    **kwargs,
):
    import torch

    if self.step_index is None:
        self._init_step_index(timestep)
    inner = getattr(self, _INNER_ATTR)
    if inner.num_inference_steps != int(self.sigmas.numel()) - 1:
        _sync_inner(self)
    inner._step_index = int(self.step_index)
    prev = inner.step(
        model_output.to(torch.float32), timestep, sample.to(torch.float32), return_dict = False
    )[0]
    self._step_index += 1
    prev = prev.to(model_output.dtype)
    if not return_dict:
        return (prev,)
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteSchedulerOutput,
    )

    return FlowMatchEulerDiscreteSchedulerOutput(prev_sample = prev)


_CLASSES: dict = {}


def flow_multistep(resident: Any, kind: str) -> Any:
    if kind not in FLOW_SOLVER_KINDS:
        raise ValueError(f"Unknown flow solver '{kind}'.")
    if not is_flow_euler(resident):
        raise ValueError("The flow solvers need a deterministic flow-matching Euler scheduler.")
    base = type(resident)
    cls = _CLASSES.get((base, kind))
    if cls is None:
        cls = type(
            f"{base.__name__}_{kind}",
            (base,),
            {
                "__init__": _make_init(base, kind),
                "set_timesteps": _make_set_timesteps(base),
                "step": _step,
                "__module__": __name__,
                "flow_solver": kind,
            },
        )
        _CLASSES[(base, kind)] = cls
    return cls.from_config(resident.config)
