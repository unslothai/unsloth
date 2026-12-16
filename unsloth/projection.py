# Copyright 2023-present Kamie (ItzPingCat) & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Protected-subspace projection constraints for Unsloth training.

Builds per-module activation subspaces from a calibration corpus and
constrains LoRA adapters (or full-finetune updates) to live in the
orthogonal complement of that subspace, so training physically cannot
perturb the protected behavior. Model-agnostic by construction: module
discovery is by parameter presence/name, never by architecture, and the
math operates on `[r, d_in]` adapter matrices only — fused kernels,
graph compilation and the merge/export path are untouched.

Mechanism (distilled from Spellbreaker's benign null-space shield):
  collector: forward hooks on target linears -> input covariance X^T X
  subspace:  top-k eigenvectors of the covariance, k chosen so cumulative
             variance >= var_keep (default 0.85), capped at max_dim_frac
  enforcement at three points: once at init, on grads pre-clip, and
             re-projected after every optimizer step (Adam's dense update
             + weight decay would otherwise walk the adapter back into
             the protected zone).

Usage:
    from unsloth.projection import build_subspaces, ProjectionGuard, add_projection_guard

    U = build_subspaces(model, corpus_ids, cache_path="subspaces_v85.pt")
    guard = ProjectionGuard(U)
    add_projection_guard(trainer, guard)
"""

from __future__ import annotations

import hashlib
import json
import re
import weakref
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

try:
    from transformers import TrainerCallback
except Exception:  # pragma: no cover - projection is training-only
    TrainerCallback = object

__all__ = [
    "Projection",
    "build_subspaces",
    "save_subspaces",
    "load_subspaces",
    "project_tensor",
    "project_lora_adapters",
    "project_full_finetune_delta",
    "protected_energy",
    "ProjectionGuard",
    "add_projection_guard",
]

# Default target pattern: attention input projections, the same family
# Spellbreaker constrains. A data pattern, not architecture code — pass
# `target_modules` explicitly to override for any model family.
_DEFAULT_TARGET_RE = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|qkv_proj|c_attn)(\.|$)")

_MAX_COV_ROWS = 512  # subsample threshold for covariance accumulation


# --------------------------------------------------------------------------
# Collector: per-module input covariance X^T X via forward hooks
# --------------------------------------------------------------------------


class _CovCollector:
    """Accumulates input covariances for target linears.

    Single-slot dedup keyed on (id(tensor), _version): fused q/k/v layers
    share one input tensor, so the covariance is computed once per step
    and reused by the aliases instead of recomputed per module.
    """

    def __init__(self, modules: dict[str, nn.Module]):
        self.modules = modules
        self.covs: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self._last: tuple[int, int, weakref.ref, str, torch.Tensor, int] | None = None
        self._hooks: list = []

    def attach(self) -> None:
        for name, mod in self.modules.items():
            self._hooks.append(mod.register_forward_hook(self._make_hook(name)))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._last = None

    def end_step(self) -> None:
        self._last = None

    def _make_hook(self, name: str):
        def _hook(_mod, inp, _out):
            x = inp[0]
            oid, ver = id(x), getattr(x, "_version", None)
            last = self._last
            if (
                ver is not None
                and last is not None
                and last[0] == oid
                and last[1] == ver
                and last[2]() is x
            ):
                _src, c, n = last[3], last[4], last[5]
                self._add(name, c, n)
                return
            x2d = x.detach().reshape(-1, x.shape[-1])
            if x2d.shape[0] > _MAX_COV_ROWS:
                x2d = x2d[::2]
            x2d = x2d.float()
            c = x2d.T @ x2d
            n = int(x2d.shape[0])
            self._add(name, c, n)
            self._last = (oid, ver, weakref.ref(x), name, c, n) if ver is not None else None

        return _hook

    def _add(self, name: str, c: torch.Tensor, n: int) -> None:
        if name in self.covs:
            acc = self.covs[name]
            if acc.device != c.device:
                c = c.to(acc.device)
            acc.add_(c)
        else:
            self.covs[name] = c.clone()
        self.counts[name] = self.counts.get(name, 0) + n

    def finalize(
        self,
        var_keep: float = 0.85,
        max_dim_frac: float = 0.60,
    ) -> dict[str, torch.Tensor]:
        """Top-k right eigenvectors of each covariance, k = smallest count
        whose cumulative eigenvalue mass >= var_keep, capped at
        max_dim_frac * d. Returns {module_name: U[d_in, k]} on CPU fp32."""
        out: dict[str, torch.Tensor] = {}
        for name, c in self.covs.items():
            cnt = max(1, self.counts[name])
            c_norm = (c / cnt).cpu().double()
            evals, evecs = torch.linalg.eigh(c_norm)
            evals = evals.clamp_min(0.0).flip(0)
            evecs = evecs.flip(1)
            cum = evals.cumsum(0) / evals.sum().clamp_min(1e-12)
            k = min(
                int((cum < var_keep).sum().item()) + 1,
                max(1, int(max_dim_frac * c_norm.shape[0])),
            )
            out[name] = evecs[:, :k].float().cpu().contiguous()
            del c_norm, evals, evecs
        return out


# --------------------------------------------------------------------------
# Subspace build / cache
# --------------------------------------------------------------------------


def _resolve_targets(
    model: nn.Module, target_modules: list[str] | str | None
) -> dict[str, nn.Module]:
    """Select target linears. Explicit names/regexes win; otherwise the
    default attention-projection pattern. No architecture knowledge."""
    modules = dict(model.named_modules())
    if target_modules is None:
        return {
            n: m
            for n, m in modules.items()
            if isinstance(m, nn.Linear) and _DEFAULT_TARGET_RE.search(n)
        }
    pats = [target_modules] if isinstance(target_modules, str) else list(target_modules)
    regexes = [re.compile(p) for p in pats]
    return {
        n: m
        for n, m in modules.items()
        if isinstance(m, nn.Linear) and any(r.search(n) for r in regexes)
    }


def _corpus_fingerprint(ids: list[list[int]]) -> str:
    h = hashlib.sha256()
    for row in ids:
        h.update(bytes(str(row), "ascii"))
    return h.hexdigest()[:16]


def _prepare(
    model: nn.Module,
    corpus: list[list[int]] | list[dict],
    target_modules: list[str] | str | None,
    var_keep: float,
    max_dim_frac: float,
    max_anchors: int,
):
    """Shared prep: clip corpus, resolve targets, build the meta key."""
    ids = [r["input_ids"] if isinstance(r, dict) else r for r in corpus]
    if not ids:
        raise ValueError("projection: empty calibration corpus")
    ids = ids[:max_anchors]
    targets = _resolve_targets(model, target_modules)
    if not targets:
        raise ValueError("projection: no target modules matched; pass target_modules")
    meta = {
        "var_keep": var_keep,
        "max_dim_frac": max_dim_frac,
        "corpus": _corpus_fingerprint(ids),
        "modules": sorted((n, tuple(m.in_features)) for n, m in targets.items()),
    }
    return ids, targets, meta


def _run(model: nn.Module, ids, targets, var_keep: float, max_dim_frac: float):
    """Forward the corpus through the frozen model, collect, eigendecompose."""
    collector = _CovCollector(targets)
    collector.attach()
    was_training = model.training
    model.eval()
    try:
        for row in ids:
            t = torch.tensor([row], dtype = torch.long, device = next(model.parameters()).device)
            with torch.no_grad():
                model(input_ids = t, use_cache = False)
            collector.end_step()
    finally:
        collector.remove()
        if was_training:
            model.train()
    return collector.finalize(var_keep = var_keep, max_dim_frac = max_dim_frac)


def build_subspaces(
    model: nn.Module,
    corpus: list[list[int]] | list[dict],
    *,
    target_modules: list[str] | str | None = None,
    var_keep: float = 0.85,
    max_dim_frac: float = 0.60,
    max_anchors: int = 160,
    cache_path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Build protected subspaces from a calibration corpus of token-id rows.

    Runs the frozen model in eval mode over up to `max_anchors` rows,
    accumulates per-module input covariances, eigendecomposes, and keeps
    the top-k benign directions. With `cache_path`, reuses a prior build
    keyed by a fingerprint of (corpus, var_keep, max_dim_frac, module
    shapes). Prefer `Projection.extract` for new code; this is the
    dict-returning engine underneath.
    """
    ids, targets, meta = _prepare(
        model,
        corpus,
        target_modules,
        var_keep,
        max_dim_frac,
        max_anchors,
    )
    if cache_path is not None:
        cached = load_subspaces(cache_path, expect = meta)
        if cached is not None:
            return cached
    u_by_mod = _run(model, ids, targets, var_keep, max_dim_frac)
    if cache_path is not None:
        save_subspaces(u_by_mod, cache_path, meta)
    return u_by_mod


def save_subspaces(u_by_mod: dict[str, torch.Tensor], cache_path: str | Path, meta: dict) -> None:
    """Persist subspaces as safetensors (no pickle). The build meta rides
    along as a JSON string in the safetensors metadata header."""
    p = Path(cache_path)
    p.parent.mkdir(parents = True, exist_ok = True)
    tensors = {n: u.contiguous() for n, u in u_by_mod.items()}
    save_file(tensors, str(p), metadata = {"meta": json.dumps(meta)})


def load_subspaces(
    cache_path: str | Path, expect: dict | None = None
) -> dict[str, torch.Tensor] | None:
    """Load a cached subspace file; returns None if missing or stale.

    `expect` is compared against the stored meta after a JSON round-trip
    (tuples in the meta serialize to lists), so staleness checks are
    format-stable.
    """
    p = Path(cache_path)
    if not p.exists():
        return None
    with safe_open(str(p), framework = "pt") as f:
        meta = json.loads(f.metadata().get("meta", "{}"))
        if expect is not None and meta != json.loads(json.dumps(expect)):
            return None
        return {k: f.get_tensor(k) for k in f.keys()}


# --------------------------------------------------------------------------
# Projection math
# --------------------------------------------------------------------------


def project_tensor(
    t: torch.Tensor,
    u: torch.Tensor,
    *,
    mode: str = "complement",
) -> torch.Tensor:
    """Project rows of `t` against subspace `U` [d, k], in place.

    mode='complement': t <- t - (t U) U^T  (keep only what is orthogonal)
    mode='restrict':   t <- (t U) U^T      (keep only what is inside)
    """
    t_f = t.detach().float()
    tu = t_f @ u
    if mode == "complement":
        t_f.addmm_(tu, u.T, beta = 1.0, alpha = -1.0)
    elif mode == "restrict":
        t_f.copy_(tu @ u.T)
    else:
        raise ValueError(f"projection: unknown mode {mode!r}")
    t.copy_(t_f.to(dtype = t.dtype))
    return t


def _lora_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A")]


def project_lora_adapters(
    model: nn.Module,
    u_by_mod: dict[str, torch.Tensor],
    *,
    mode: str = "complement",
    grads: bool = False,
) -> int:
    """Project every adapter's lora_A (or lora_A.grad) into/out of the
    protected subspace. Returns the number of matrices projected."""
    n_done = 0
    with torch.no_grad():
        for name, mod in _lora_modules(model):
            u = u_by_mod.get(name)
            if u is None:
                continue
            t = mod.lora_A.grad if grads else mod.lora_A
            if t is None:
                continue
            u_dev = u.to(device = t.device, dtype = torch.float32)
            project_tensor(t, u_dev, mode = mode)
            n_done += 1
    return n_done


def project_full_finetune_delta(
    model: nn.Module,
    base_state: dict[str, torch.Tensor],
    u_by_mod: dict[str, torch.Tensor],
    *,
    mode: str = "complement",
) -> int:
    """Full-finetune variant: enforce that the update dW = W - W0 lives in
    the protected complement (or inside it, mode='restrict'). `base_state`
    is a snapshot of the base weights taken before training."""
    n_done = 0
    with torch.no_grad():
        for name, w0 in base_state.items():
            u = u_by_mod.get(name)
            p = dict(model.named_parameters()).get(name)
            if u is None or p is None or p.shape != w0.shape:
                continue
            dw = p.detach() - w0
            u_dev = u.to(device = dw.device, dtype = torch.float32)
            dw_f = dw.float()
            tu = dw_f @ u
            if mode == "complement":
                dw_f.addmm_(tu, u.T, beta = 1.0, alpha = -1.0)
            else:
                dw_f.copy_(tu @ u.T)
            p.copy_(w0 + dw_f.to(dtype = p.dtype))
            n_done += 1
    return n_done


def protected_energy(delta: torch.Tensor, u: torch.Tensor) -> float:
    """Audit helper: fraction of `delta`'s Frobenius energy that lies
    inside the protected subspace (0.0 = fully orthogonal)."""
    d_f = delta.detach().float()
    inside = (d_f @ u).pow(2).sum()
    total = d_f.pow(2).sum().clamp_min(1e-12)
    return float((inside / total).item())


# --------------------------------------------------------------------------
# Training-loop integration
# --------------------------------------------------------------------------


class ProjectionGuard(TrainerCallback):
    """Enforces the protected-subspace constraint during training.

    Three enforcement points, mirroring Spellbreaker's dual projection:
      on_train_begin            project initial lora_A
      on_before_optimizer_step  project lora_A.grad (pre-clip)
      on_step_end               re-project lora_A.data after the optimizer
    """

    def __init__(
        self,
        u_by_mod: dict[str, torch.Tensor],
        *,
        mode: str = "complement",
        project_grads: bool = True,
    ):
        self.u_by_mod = u_by_mod
        self.mode = mode
        self.project_grads = project_grads

    def on_train_begin(
        self,
        args,
        state,
        control,
        model = None,
        **kwargs,
    ):
        if model is None:
            return
        project_lora_adapters(model, self.u_by_mod, mode = self.mode)

    def on_before_optimizer_step(
        self,
        args,
        state,
        control,
        model = None,
        **kwargs,
    ):
        if model is None or not self.project_grads:
            return
        project_lora_adapters(model, self.u_by_mod, mode = self.mode, grads = True)

    def on_step_end(
        self,
        args,
        state,
        control,
        model = None,
        **kwargs,
    ):
        if model is None:
            return
        project_lora_adapters(model, self.u_by_mod, mode = self.mode)


def add_projection_guard(trainer, guard: ProjectionGuard) -> ProjectionGuard:
    """Register a guard on a trainer's callback handler (same insertion
    pattern as utils/mfu.py:add_mfu_callback)."""
    trainer.callback_handler.callbacks.insert(0, guard)
    return guard


# --------------------------------------------------------------------------
# Projection: the first-class artifact
# --------------------------------------------------------------------------


def _load_with_meta(path: str | Path):
    """Like load_subspaces but also returns the stored meta (None if the
    file is missing)."""
    p = Path(path)
    if not p.exists():
        return None, None
    with safe_open(str(p), framework = "pt") as f:
        meta = json.loads(f.metadata().get("meta", "{}"))
        return {k: f.get_tensor(k) for k in f.keys()}, meta


def _contrast_basis(
    u_a: torch.Tensor,
    u_b: torch.Tensor,
    tol: float = 1e-3,
) -> torch.Tensor:
    """Orthonormal basis of the part of span(u_a) that span(u_b) does not
    cover: strip u_b's component out of u_a, SVD, keep directions above
    tol of the largest. This is the 'harmful minus harmless' object."""
    resid = u_a - u_b @ (u_b.t() @ u_a)
    u_svd, s, _ = torch.linalg.svd(resid, full_matrices = False)
    if s.numel() == 0 or s[0] <= 0:
        return torch.zeros(u_a.shape[0], 0, dtype = u_a.dtype, device = u_a.device)
    keep = s > tol * s[0]
    return u_svd[:, keep]


class Projection:
    """A built protected-subspace artifact.

    Extract once from a model + corpus, then reuse: attach to any model of
    the same family, guard any number of adapters, save explicitly when
    you want it on disk. Saving is opt-in — `extract` never writes.

        proj = Projection.extract(model, corpus_ids)
        model.protect(proj)                 # installs the constraint
        proj.save_tensors("subspaces.safetensors")   # optional
        proj2 = Projection.load_tensors("subspaces.safetensors")
    """

    def __init__(
        self,
        u_by_mod: dict[str, torch.Tensor],
        meta: dict | None = None,
    ):
        self.u_by_mod = u_by_mod
        self.meta = meta or {}

    @classmethod
    def extract(
        cls,
        model: nn.Module,
        corpus: list[list[int]] | list[dict],
        *,
        target_modules: list[str] | str | None = None,
        var_keep: float = 0.85,
        max_dim_frac: float = 0.60,
        max_anchors: int = 160,
    ) -> "Projection":
        """Build the subspaces. Nothing is written to disk; call
        `save_tensors` yourself if you want the artifact persisted."""
        ids, targets, meta = _prepare(
            model,
            corpus,
            target_modules,
            var_keep,
            max_dim_frac,
            max_anchors,
        )
        u_by_mod = _run(model, ids, targets, var_keep, max_dim_frac)
        return cls(u_by_mod, meta)

    @classmethod
    def load_tensors(cls, path: str | Path) -> "Projection":
        """Load a previously saved artifact. Raises if the file is missing."""
        u_by_mod, meta = _load_with_meta(path)
        if u_by_mod is None:
            raise FileNotFoundError(f"projection: no artifact at {path}")
        return cls(u_by_mod, meta or {})

    def save_tensors(self, path: str | Path) -> None:
        """Persist as safetensors (tensors as body, meta as header JSON)."""
        save_subspaces(self.u_by_mod, path, self.meta)

    def guard(self, *, mode: str = "complement") -> ProjectionGuard:
        """A TrainerCallback enforcing this projection."""
        return ProjectionGuard(self.u_by_mod, mode = mode)

    def contrast(
        self,
        other: "Projection",
        *,
        tol: float = 1e-3,
    ) -> "Projection":
        """The 'minus' of two projections: per module, the orthonormal
        basis of the part of self's span that other's span does not cover.

        Abliteration reading: self = harmful, other = harmless, result =
        the harmful-specific directions (the refusal residual, generalized
        from MPOA's single vector to a subspace)."""
        out = {}
        for name, u_a in self.u_by_mod.items():
            u_b = other.u_by_mod.get(name)
            out[name] = u_a if u_b is None else _contrast_basis(u_a, u_b, tol)
        meta = {
            "contrast": True,
            "tol": tol,
            "left": sorted(self.u_by_mod),
            "right": sorted(other.u_by_mod),
        }
        return Projection(out, meta)

    def __len__(self) -> int:
        return len(self.u_by_mod)

    def __repr__(self) -> str:
        shapes = ", ".join(f"{n}:{tuple(u.shape)}" for n, u in list(self.u_by_mod.items())[:3])
        return f"Projection({len(self.u_by_mod)} modules; {shapes}...)"


def _protect(
    self,
    proj: Projection,
    *,
    mode: str = "complement",
):
    """`model.protect(proj)` — install a Projection on a model. Stores it
    on the model and returns the guard, ready for the trainer."""
    self._projection = proj
    self._projection_guard = proj.guard(mode = mode)
    return self._projection_guard


def _attach_method_api() -> None:
    """Hang `protect` on FastLlamaModel (FastLanguageModel inherits it),
    the same class-level attachment Unsloth uses for its own helpers."""
    try:
        from unsloth.models.llama import FastLlamaModel
    except Exception:
        return
    if not hasattr(FastLlamaModel, "protect"):
        FastLlamaModel.protect = _protect


_attach_method_api()
