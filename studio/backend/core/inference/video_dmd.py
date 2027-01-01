# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Few-step DMD sampling for distilled Wan students: x0 = x_t - sigma_t * v, seeded re-noise, no CFG."""

from __future__ import annotations

import contextlib
import logging
import re
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

# Trained sigma table; the repo's flow_shift does not apply.
DMD_TRAINING_SHIFT = 8.0
DMD_TRAIN_TIMESTEPS = 1000

_DMD_RECIPES: tuple[tuple[str, tuple[int, ...]], ...] = (
    (r"(?<![a-z0-9])fastwan-?2-2-ti2v-5b(?![a-z0-9])", (1000, 757, 522)),
    # Distilled with sparse attention, but sampled dense.
    (r"(?<![a-z0-9])fastwan-?2-1-t2v-1-3b(?![a-z0-9])", (1000, 757, 522)),
)
DMD_STEPS_DEFAULT = 3

# sha256[:16] of head.head.bias as bf16 bits: the same in every GGUF of the student, and never quantized.
_FASTWAN22_5B_HEAD_BIAS = "58f0a55879279dd9"

_ENGAGED = {"renders": 0, "steps": 0}


def _normalise(identifier: str) -> str:
    return re.sub(r"[\s._]+", "-", str(identifier).lower())


def dmd_timesteps(*identifiers: Optional[str]) -> Optional[tuple[int, ...]]:
    for identifier in identifiers:
        if not identifier:
            continue
        from .family_name_match import model_identity

        name = re.split(r"[/\\]", _normalise(model_identity(identifier)).rstrip("/\\"))[-1]
        for pattern, timesteps in _DMD_RECIPES:
            if re.search(pattern, name):
                return timesteps
    return None


def gguf_student_identifier(path: Any) -> Optional[str]:
    """The FastWan2.2-TI2V-5B name when the file's weights are that student's: a renamed file does not say it."""
    import hashlib

    try:
        import numpy as np
        from gguf import GGUFReader

        kinds = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
        for tensor in GGUFReader(str(path)).tensors:
            if not str(tensor.name).endswith("head.head.bias"):
                continue
            kind = kinds.get(tensor.tensor_type.name)
            if kind is None:
                return None
            bits = np.asarray(tensor.data).reshape(-1).view(kind)
            if kind is not np.uint16:
                bits = (bits.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            found = hashlib.sha256(bits.tobytes()).hexdigest()[:16]
            return "fastwan2.2-ti2v-5b" if found == _FASTWAN22_5B_HEAD_BIAS else None
    except Exception as exc:  # noqa: BLE001 - the name decides instead
        logger.debug("video.dmd: could not read the head bias of %s: %s", path, exc)
    return None


def state_dmd_timesteps(state: Any) -> Optional[tuple[int, ...]]:
    names = ("variant_id", "gguf_filename", "display_repo_id", "repo_id")
    return dmd_timesteps(*(getattr(state, name, None) for name in names))


def dmd_sigmas(timesteps: tuple[int, ...]) -> list[float]:
    """The trained noise levels nearest to the timesteps. No torch: the native engine asks too."""
    n, shift = DMD_TRAIN_TIMESTEPS, DMD_TRAINING_SHIFT
    table = [shift * k / (n + (shift - 1.0) * k) for k in range(n, 0, -1)]
    return [min(table, key = lambda sigma: abs(sigma * n - float(t))) for t in timesteps]


def renoise_seed(seed: int) -> int:
    """Derived from the request seed, never equal to it: reuse would repeat the initial noise."""
    import hashlib

    digest = hashlib.sha256(f"unsloth-dmd-renoise:{int(seed)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _scheduler_base():
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler


def make_dmd_scheduler(
    timesteps: tuple[int, ...],
    seed: int,
    *,
    device: Any = None,
) -> Any:
    """Re-noises on a CPU generator, so the noise is identical on CUDA, ROCm, MPS and CPU."""
    import torch

    base = _scheduler_base()

    class DmdFlowScheduler(base):  # type: ignore[misc, valid-type]
        _unsloth_dmd = True

        def __init__(self) -> None:
            super().__init__(num_train_timesteps = DMD_TRAIN_TIMESTEPS, shift = 1.0)
            self._dmd_timesteps = tuple(int(x) for x in timesteps)
            self._dmd_sigmas = dmd_sigmas(self._dmd_timesteps)
            self._dmd_seed = renoise_seed(seed)
            self._dmd_generator = torch.Generator(device = "cpu")
            self.set_timesteps(len(self._dmd_timesteps), device = device)

        def set_shift(self, shift: float) -> None:
            # The trained timesteps fix the noise levels, so a request's flow shift is ignored.
            return None

        def set_timesteps(
            self,
            num_inference_steps: Any = None,
            device: Any = None,
            **_kw: Any,
        ) -> None:
            dev = device if device is not None else "cpu"
            self.timesteps = torch.tensor(
                [float(t) for t in self._dmd_timesteps], dtype = torch.float32, device = dev
            )
            self.sigmas = torch.tensor([*self._dmd_sigmas, 0.0], dtype = torch.float32, device = dev)
            self.num_inference_steps = len(self._dmd_timesteps)
            # Reseeded so an OOM retry of the same request draws the same noise.
            self._dmd_generator.manual_seed(self._dmd_seed)
            self._dmd_index = 0
            self._step_index = None
            self._begin_index = None

        def step(
            self,
            model_output: Any,
            timestep: Any,
            sample: Any,
            *args: Any,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            i = self._dmd_index
            sigma = self._dmd_sigmas[i]
            x0 = sample.to(torch.float32) - sigma * model_output.to(torch.float32)
            if i + 1 < len(self._dmd_sigmas):
                nxt = self._dmd_sigmas[i + 1]
                noise = torch.randn(
                    tuple(sample.shape), generator = self._dmd_generator, dtype = torch.float32
                ).to(sample.device)
                out = (1.0 - nxt) * x0 + nxt * noise
            else:
                out = x0
            self._dmd_index = i + 1
            self._step_index = i + 1
            _ENGAGED["steps"] += 1
            out = out.to(sample.dtype)
            if not return_dict:
                return (out,)
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                FlowMatchEulerDiscreteSchedulerOutput,
            )

            return FlowMatchEulerDiscreteSchedulerOutput(prev_sample = out)

    return DmdFlowScheduler()


@contextlib.contextmanager
def dmd_sampling(
    pipe: Any,
    timesteps: tuple[int, ...],
    seed: int,
    *,
    logger: Any = None,
) -> Iterator[Any]:
    original = getattr(pipe, "scheduler", None)
    device = getattr(pipe, "_execution_device", None)
    scheduler = make_dmd_scheduler(timesteps, seed, device = device)
    pipe.scheduler = scheduler
    _ENGAGED["renders"] += 1
    if logger is not None:
        logger.info(
            "video.dmd: %d-step DMD sampling at timesteps %s (sigmas %s), CFG off",
            len(timesteps),
            list(timesteps),
            [round(s, 4) for s in scheduler._dmd_sigmas],
        )
    try:
        yield scheduler
    finally:
        pipe.scheduler = original


def engaged_counts(reset: bool = False) -> dict:
    out = dict(_ENGAGED)
    if reset:
        _ENGAGED["renders"] = 0
        _ENGAGED["steps"] = 0
    return out
