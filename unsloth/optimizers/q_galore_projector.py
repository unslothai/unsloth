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

from collections import deque

import torch
from typing import Optional

__all__ = ["GaLoreProjector"]


class GaLoreProjector:
    """Low-rank gradient projector with optional INT4/INT8 quantized projection
    matrices and layer-adaptive subspace update scheduling.

    SVD of the gradient gives an orthogonal basis for the top-``rank`` subspace.
    Gradients are projected in for the optimizer step, then back to full rank for
    the weight update. Two Q-GaLore innovations:

    1. Quantized projection matrices: with ``quant=True`` the orthogonal matrix
       is stored in INT4/INT8 to cut projector-state memory.
    2. Layer-adaptive update scheduling: when the rolling-average cosine
       similarity of consecutive orthogonal vectors exceeds ``cos_threshold``,
       ``update_proj_gap`` is multiplied by ``gamma_proj`` to recompute SVD less
       often for stabilized layers.

    Args:
        rank: Target rank for the low-rank projection.
        update_proj_gap: Number of steps between SVD recomputations.
        scale: Scaling factor applied when projecting back to full rank.
        proj_type: Projection type.  Only ``'std'`` is supported.
        quant: Whether to quantize the projection matrix.
        group_size: Group size for projection matrix quantization.
        n_bit: Bit-width for projection matrix quantization (4 or 8).
        cos_threshold: Cosine similarity threshold for adaptive scheduling.
        gamma_proj: Multiplier for ``update_proj_gap`` on stability detection.
        queue_size: Number of recent cosine similarities to average.
    """

    __slots__ = (
        "rank",
        "update_proj_gap",
        "scale",
        "proj_type",
        "quant",
        "quant_group_size",
        "quant_n_bit",
        "cos_threshold",
        "gamma_proj",
        "queue_size",
        "ortho_matrix",
        "ortho_matrix_scales",
        "ortho_matrix_zeros",
        "ortho_matrix_shape",
        "past_ortho_vector",
        "queue",
        "svd_count",
        "_ortho_float_cache",
    )

    def __init__(
        self,
        rank: int,
        update_proj_gap: int = 200,
        scale: float = 1.0,
        proj_type: str = "std",
        quant: bool = False,
        group_size: int = -1,
        n_bit: int = 4,
        cos_threshold: float = 0.4,
        gamma_proj: float = 2.0,
        queue_size: int = 5,
    ):
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.proj_type = proj_type

        self.quant = quant
        self.quant_group_size = group_size
        self.quant_n_bit = n_bit

        self.cos_threshold = cos_threshold
        self.gamma_proj = gamma_proj
        self.queue_size = queue_size
        self.past_ortho_vector = None
        self.queue = deque(maxlen = queue_size)
        self.svd_count = 0
        self._ortho_float_cache = None

        self.ortho_matrix = None
        self.ortho_matrix_scales = None
        self.ortho_matrix_zeros = None
        self.ortho_matrix_shape = None

    def state_dict(self) -> dict:
        """Plain dict of tensors and primitives, loadable with ``torch.load(weights_only = True)``."""
        state = {
            name: getattr(self, name) for name in self.__slots__ if name != "_ortho_float_cache"
        }
        state["queue"] = list(self.queue)
        if self.ortho_matrix_shape is not None:
            state["ortho_matrix_shape"] = tuple(self.ortho_matrix_shape)
        return state

    @classmethod
    def from_state_dict(
        cls,
        state: dict,
        device = None,
    ) -> "GaLoreProjector":
        # Checkpoints load on CPU; tensors go back to the parameter's device with their dtype kept.
        projector = cls.__new__(cls)
        for name in cls.__slots__:
            value = state.get(name)
            if device is not None and isinstance(value, torch.Tensor):
                value = value.to(device)
            setattr(projector, name, value)
        projector.queue = deque(state.get("queue") or (), maxlen = projector.queue_size)
        projector._ortho_float_cache = None
        return projector

    def project(
        self,
        full_rank_grad: torch.Tensor,
        step: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Project a full-rank gradient into the low-rank subspace.

        The SVD is recomputed every ``update_proj_gap`` steps (subject to
        adaptive scheduling).  Between recomputations the cached orthogonal
        matrix is reused.

        Args:
            full_rank_grad: The full-rank gradient tensor (2-D).
            step: The current optimizer step (0-indexed).

        Returns:
            The low-rank gradient tensor.
        """
        assert self.proj_type == "std", "Only proj_type='std' is supported."

        if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
            # "tall" takes the right projection (grad @ Q^T), "wide" the left (Q^T @ grad).
            if self.ortho_matrix is None or step % self.update_proj_gap == 0:
                float_ortho = self._compute_orthogonal(
                    full_rank_grad,
                    self.rank,
                    side = "right",
                    seed = seed,
                )
                self._update_adaptive_schedule(float_ortho, side = "right")
                self._store_ortho(float_ortho)

            self._ortho_float_cache = self._load_ortho()
            low_rank_grad = torch.matmul(full_rank_grad, self._ortho_float_cache.t())
        else:
            if self.ortho_matrix is None or step % self.update_proj_gap == 0:
                float_ortho = self._compute_orthogonal(
                    full_rank_grad,
                    self.rank,
                    side = "left",
                    seed = seed,
                )
                self._update_adaptive_schedule(float_ortho, side = "left")
                self._store_ortho(float_ortho)

            self._ortho_float_cache = self._load_ortho()
            low_rank_grad = torch.matmul(self._ortho_float_cache.t(), full_rank_grad)

        return low_rank_grad

    def project_back(self, low_rank_grad: torch.Tensor) -> torch.Tensor:
        """Project a low-rank update back to full rank, scaled by `self.scale`."""
        float_ortho = self._ortho_float_cache
        self._ortho_float_cache = None
        if float_ortho is None:
            float_ortho = self._load_ortho()

        if low_rank_grad.shape[0] >= low_rank_grad.shape[1]:
            full_rank_grad = torch.matmul(low_rank_grad, float_ortho)
        else:
            full_rank_grad = torch.matmul(float_ortho, low_rank_grad)

        return full_rank_grad * self.scale

    @staticmethod
    def _compute_orthogonal(
        weights: torch.Tensor,
        rank: int,
        side: str,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Truncated-SVD orthogonal factor: U[:, :rank] for side 'left', Vh[:rank, :] for 'right'."""
        original_dtype = weights.dtype
        original_device = weights.device

        matrix = weights.float() if original_dtype != torch.float32 else weights

        if side not in ("right", "left"):
            raise ValueError(f"side must be 'left' or 'right', got '{side}'")

        m, n = matrix.shape
        if min(m, n) <= rank * 2:
            U, s, Vh = torch.linalg.svd(matrix, full_matrices = False)
            result = Vh[:rank, :] if side == "right" else U[:, :rank]
        else:
            # Oversampling p=10, per Halko et al. 2009 (arXiv:0909.4061).
            q = min(rank + 10, min(m, n))
            if seed is None:
                U, s, V = torch.svd_lowrank(matrix, q = q, niter = 2)
            else:
                U, s, V = _svd_lowrank_seeded(matrix, q, 2, seed)
            result = V[:, :rank].t() if side == "right" else U[:, :rank]

        if original_dtype != torch.float32:
            result = result.to(device = original_device, dtype = original_dtype)
        return result

    def _update_adaptive_schedule(self, float_ortho: torch.Tensor, side: str) -> None:
        """Track subspace stability and increase ``update_proj_gap`` if stable."""
        self.svd_count += 1

        if side == "right":
            current_vector = float_ortho[:1, :].flatten()
        else:
            current_vector = float_ortho[:, :1].flatten()

        if self.past_ortho_vector is not None:
            # Singular vectors are sign-ambiguous: a negated basis is the same subspace.
            cos_sim = abs(torch.dot(self.past_ortho_vector, current_vector).item())

            self.queue.append(cos_sim)

            if (
                len(self.queue) == self.queue.maxlen
                and sum(self.queue) / len(self.queue) >= self.cos_threshold
            ):
                self.update_proj_gap = int(self.update_proj_gap * self.gamma_proj)

        self.past_ortho_vector = current_vector.clone()

    def _store_ortho(self, float_ortho: torch.Tensor) -> None:
        if self.quant:
            q, scales, zeros, shape = _quantize(
                float_ortho,
                q_group_size = self.quant_group_size,
                n_bit = self.quant_n_bit,
            )
            self.ortho_matrix = q
            self.ortho_matrix_scales = scales
            self.ortho_matrix_zeros = zeros
            self.ortho_matrix_shape = shape
        else:
            self.ortho_matrix = float_ortho

    def _load_ortho(self) -> torch.Tensor:
        if self.quant:
            return _dequantize(
                self.ortho_matrix,
                self.ortho_matrix_scales,
                self.ortho_matrix_zeros,
                self.ortho_matrix_shape,
            )
        return self.ortho_matrix


@torch.no_grad()
def _svd_lowrank_seeded(matrix: torch.Tensor, q: int, niter: int, seed: int) -> tuple:
    """``torch.svd_lowrank`` (Halko et al. 2009) with its test matrix drawn from a generator seeded by ``seed``."""
    transpose = matrix.shape[0] < matrix.shape[1]
    A = matrix.mH if transpose else matrix
    generator = torch.Generator(device = A.device)
    generator.manual_seed(seed)
    R = torch.randn(A.shape[-1], q, dtype = A.dtype, device = A.device, generator = generator)
    Q = torch.linalg.qr(A @ R).Q
    for _ in range(niter):
        Q = torch.linalg.qr(A.mH @ Q).Q
        Q = torch.linalg.qr(A @ Q).Q
    U, S, Vh = torch.linalg.svd(Q.mH @ A, full_matrices = False)
    U, V = Q @ U, Vh.mH
    return (V, S, U) if transpose else (U, S, V)


# A kept grid may be this many codes wider than a fresh one: the dequantized range is already up to a
# code short of the original (zero-point rounding), and the scale itself is rounded to the weight dtype.
_GRID_SLACK = 4
# Stochastic rounding treats a value this close to a code (in codes) as exactly that code.
_SNAP = 2.0**-12


def _keep_grid(w, scales, zeros, prev_scales, prev_zeros, max_int):
    """Per group, the previous (scales, zeros) where ``w`` still fits that grid and the fresh
    min-max grid is at most ``_GRID_SLACK`` codes narrower; the fresh grid elsewhere.

    Re-deriving the grid from already-dequantized values shifts it by a rounding error every
    step, so even a zero update moved a quarter of the codes (a gradient-free random walk)."""
    if prev_scales is None or prev_zeros is None or prev_scales.shape != scales.shape:
        return scales, zeros
    prev_scales = prev_scales.to(device = scales.device, dtype = scales.dtype)
    prev_zeros = prev_zeros.to(device = zeros.device, dtype = zeros.dtype)
    s = prev_scales.float()
    z = prev_zeros.float()
    low = w.amin(dim = 1, keepdim = True).float() / s + z
    high = w.amax(dim = 1, keepdim = True).float() / s + z
    keep = (
        (low >= 0) & (high <= max_int) & ((scales.float() - s).abs() <= _GRID_SLACK * s / max_int)
    )
    return torch.where(keep, prev_scales, scales), torch.where(keep, prev_zeros, zeros)


# Elements per slice in _grid_values: bounds its temporaries to tens of MiB for any weight size.
_GRID_CHUNK = 1 << 22


@torch.no_grad()
def _grid_values(
    dense,
    scales,
    zeros,
    n_bit = 8,
):
    """FP32 values of the grid points a dequantized ``dense`` weight came from.

    The dequantized weight is a rounded image of ``(code - zero) * scale``; quantizing the rounded
    value stochastically flips codes even when nothing was added. Each element that is the exact
    image of a code (the nearer of the two codes around it, else the other) is replaced by that
    code's exact FP32 value; any other element keeps its own value."""
    shape = dense.shape
    n_groups = scales.shape[0] if scales.dim() > 1 else scales.numel()
    dense = dense.reshape(n_groups, -1)
    scales = scales.reshape(n_groups, 1)
    zeros = zeros.reshape(n_groups, 1)
    max_int = 2**n_bit - 1
    out = torch.empty(dense.shape, dtype = torch.float32, device = dense.device)
    rows = max(1, _GRID_CHUNK // max(1, dense.shape[1]))
    for start in range(0, n_groups, rows):
        d = dense[start : start + rows]
        sc = scales[start : start + rows]
        ze = zeros[start : start + rows]
        s = sc.float()
        z = ze.float()
        value = d.float()
        position = value / s + z
        code = position.round().clamp_(0, max_int)
        other = torch.where(position > code, code + 1, code - 1).clamp_(0, max_int)
        del position
        hit = ((code.to(sc.dtype) - ze) * sc).to(d.dtype) == d
        code = torch.where(hit, code, other)
        del other
        hit |= ((code.to(sc.dtype) - ze) * sc).to(d.dtype) == d
        out[start : start + rows] = torch.where(hit, code.sub_(z).mul_(s), value)
    return out.reshape(shape)


@torch.no_grad()
def _quantize(
    w: torch.Tensor,
    q_group_size: int = -1,
    n_bit: int = 8,
    prev_scales: Optional[torch.Tensor] = None,
    prev_zeros: Optional[torch.Tensor] = None,
    scale_dtype: Optional[torch.dtype] = None,
) -> tuple:
    """Asymmetric min-max quantization to unsigned int.

    ``prev_scales`` / ``prev_zeros`` keep a group's previous grid when the values still fit it;
    ``scale_dtype`` as in ``_quantize_stochastic``.

    Returns:
        ``(quantized_uint8, scales, zeros, original_shape)``
    """
    org_shape = w.shape
    if q_group_size > 0:
        assert (
            w.nelement() % q_group_size == 0
        ), f"Tensor size {w.nelement()} not divisible by group_size {q_group_size}"
        w = w.reshape(-1, q_group_size)
    assert w.dim() == 2

    max_val = w.amax(dim = 1, keepdim = True).clamp(min = 0)
    min_val = w.amin(dim = 1, keepdim = True).clamp(max = 0)
    if scale_dtype is not None:
        max_val, min_val = max_val.to(scale_dtype), min_val.to(scale_dtype)
    max_int = 2**n_bit - 1
    min_int = 0
    scales = (max_val - min_val).clamp(min = 1e-5) / max_int
    zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
    scales, zeros = _keep_grid(w, scales, zeros, prev_scales, prev_zeros, max_int)

    w = torch.clamp(torch.round(w / scales) + zeros, min_int, max_int)
    w = w.reshape(org_shape).to(torch.uint8)

    return w, scales, zeros, org_shape


@torch.no_grad()
def _dequantize(
    w: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, original_shape: tuple
) -> torch.Tensor:
    """Dequantize from uint8 back to float."""
    # Infer the group size: scales has shape (n_groups, 1), so n_groups = scales.shape[0].
    total = w.numel()
    n_groups = scales.shape[0] if scales.dim() > 1 else scales.numel()
    group_size = total // n_groups if n_groups > 0 else total

    float_w = w.to(scales.dtype).reshape(-1, group_size)
    float_w = (float_w - zeros) * scales
    return float_w.reshape(original_shape)


@torch.no_grad()
def _quantize_stochastic(
    w: torch.Tensor,
    q_group_size: int = -1,
    n_bit: int = 8,
    generator: Optional[torch.Generator] = None,
    scale_dtype: Optional[torch.dtype] = None,
    prev_scales: Optional[torch.Tensor] = None,
    prev_zeros: Optional[torch.Tensor] = None,
) -> tuple:
    """Asymmetric min-max quantization with stochastic rounding.

    Instead of deterministic ``round()``, the rounding direction is chosen
    probabilistically proportional to the fractional part. This gives an
    unbiased estimator of the original value in expectation.

    ``scale_dtype`` keeps scales / zeros (so the dequantized weight) in that dtype while the rounding
    decision uses ``w`` at its own, higher precision.

    Returns:
        ``(quantized_uint8, scales, zeros, original_shape)``
    """
    org_shape = w.shape
    if q_group_size > 0:
        assert w.nelement() % q_group_size == 0
        w = w.reshape(-1, q_group_size)
    assert w.dim() == 2

    max_val = w.amax(dim = 1, keepdim = True).clamp(min = 0)
    min_val = w.amin(dim = 1, keepdim = True).clamp(max = 0)
    if scale_dtype is not None:
        max_val, min_val = max_val.to(scale_dtype), min_val.to(scale_dtype)
    max_int = 2**n_bit - 1
    min_int = 0
    scales = (max_val - min_val).clamp(min = 1e-5) / max_int
    zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
    scales, zeros = _keep_grid(w, scales, zeros, prev_scales, prev_zeros, max_int)

    # floor + (rng < frac) == where(rng < frac, ceil, floor) with two fewer full-size temporaries.
    # A value within _SNAP of a code is that code: an FP32 grid value divided by its scale can land a
    # rounding error off the integer, and that error must not become a (rare) random code flip.
    prob = w / scales
    w = torch.floor(prob.add_(_SNAP))
    prob.sub_(w).sub_(_SNAP)
    prob.masked_fill_(prob < _SNAP, 0)
    rng = torch.rand(prob.shape, dtype = prob.dtype, device = prob.device, generator = generator)
    w.add_(rng < prob).add_(zeros).clamp_(min_int, max_int)
    del prob, rng
    w = w.reshape(org_shape).to(torch.uint8)

    return w, scales, zeros, org_shape
