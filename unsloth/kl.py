# Copyright 2026 ItzPingCat
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generalized KL regularization: keep the fine-tune near the base model.

Goal: stop the base model from drifting too much. A penalty term is added to
every training step:

    loss = task_loss + weight * D(student || base)

over the training tokens' logits, truncated to the top-k support and
renormalized. Two reference sources:

- ``KLGuard.resident(model)``: a frozen copy of the base model stays loaded
  (optionally offloaded to host RAM); the penalty is computed live, exact.
- ``KLGuard.collect(dataset, model)``: one pass of the base model over the
  dataset stores top-k logprobs per example in safetensors; training then
  needs no second model. Rows are matched by a hash of their token ids, so
  batching/order/collation never matter; unmatched rows are skipped.

Directions: ``forward`` = KL(base||student) (mass-covering), ``reverse`` =
KL(student||base) (mode-seeking), ``symmetric`` = both averaged.

Wiring wraps ``trainer.compute_loss`` (the same hook Unsloth's fused GRPO
loss uses), mirroring ``add_projection_guard`` in ``projection.py``:

    kl = KLGuard.resident(model)
    trainer.add_kl_guard = add_kl_guard  # or call directly:
    add_kl_guard(trainer, kl, weight=1.0, direction="forward", mask="all")
"""

import copy
import hashlib
import json

import torch

__all__ = [
    "KLGuard",
    "add_kl_guard",
    "kl_penalty",
]


def _row_hash(input_ids_row) -> str:
    return hashlib.sha256(input_ids_row.detach().cpu().numpy().tobytes()).hexdigest()


def _topk_logprobs(logits: torch.Tensor, k: int):
    """log_softmax over the top-k support, renormalized. Returns (lp, idx)."""
    k = min(k, logits.shape[-1])
    top = logits.topk(k, dim = -1)
    lp = torch.log_softmax(top.values.float(), dim = -1)
    return lp, top.indices


def _shared_kl(ref_logits: torch.Tensor, stu_logits: torch.Tensor, k: int, direction: str):
    """KL over the reference's top-k support; student renormalized over it."""
    k = min(k, ref_logits.shape[-1])
    top = ref_logits.topk(k, dim = -1)
    lp_ref = torch.log_softmax(top.values.float(), dim = -1)
    lp_stu = torch.log_softmax(stu_logits.gather(-1, top.indices).float(), dim = -1)
    return _kl_from_support(lp_ref, lp_stu, direction)


def _kl_from_support(lp_ref: torch.Tensor, lp_stu: torch.Tensor, direction: str):
    """Per-position KL over a shared top-k support. lp_*: [.., k], log-probs."""
    if direction == "forward":  # KL(base||student)
        d = (lp_ref.exp() * (lp_ref - lp_stu)).sum(-1)
    elif direction == "reverse":  # KL(student||base)
        d = (lp_stu.exp() * (lp_stu - lp_ref)).sum(-1)
    elif direction == "symmetric":
        f = (lp_ref.exp() * (lp_ref - lp_stu)).sum(-1)
        r = (lp_stu.exp() * (lp_stu - lp_ref)).sum(-1)
        d = 0.5 * (f + r)
    else:
        raise ValueError(f"direction must be forward/reverse/symmetric, got {direction!r}")
    return d


class KLGuard:
    """A reference distribution source for KL regularization.

    Built by ``KLGuard.resident(...)`` or ``KLGuard.collect(...)`` /
    ``KLGuard.load(...)``, then consumed by ``add_kl_guard(trainer, guard)``.
    """

    def __init__(
        self,
        *,
        ref_model = None,
        lp = None,
        idx = None,
        offs = None,
        hashes = None,
        top_k = 16,
        meta = None,
    ):
        self.ref_model = ref_model  # resident mode: frozen base copy
        self.lp = lp  # cached mode: [total_tokens*k] flat logprobs
        self.idx = idx  # cached mode: [total_tokens*k] top-k token ids
        self.offs = offs  # cached mode: [N+1] per-example offsets
        self.hashes = hashes  # cached mode: [N] token-id hashes
        self.top_k = top_k
        self.meta = meta or {}

    # ---- constructors ----------------------------------------------------

    @classmethod
    def resident(
        cls,
        model,
        *,
        offload = False,
    ):
        """Frozen deep copy of ``model`` as the reference. Exact, costs memory.

        ``offload=True`` parks the copy's parameters in host RAM (slow per-step
        forward, zero VRAM) — same idea as UNSLOTH_OFFLOAD_REF_MODEL.
        """
        ref = copy.deepcopy(model)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        if offload:
            for p in ref.parameters():
                p.data = p.data.cpu()
        return cls(ref_model = ref, meta = {"mode": "resident", "offload": offload})

    @classmethod
    def collect(
        cls,
        dataset,
        model,
        *,
        top_k = 16,
        path = None,
    ):
        """One base-model pass over a tokenized dataset; stores top-k logprobs.

        ``dataset`` is any iterable of dicts with ``"input_ids"``. If ``path``
        is given the artifact is also written as safetensors (opt-in, like
        ``Projection.save_tensors``).
        """
        was_training = model.training
        model.eval()
        lps, idxs, offs, hashes = [], [], [0], []
        off = 0
        with torch.no_grad():
            for ex in dataset:
                ids = ex["input_ids"]
                if not isinstance(ids, torch.Tensor):
                    ids = torch.tensor(ids)
                ids = ids.view(1, -1)
                out = model(ids)
                logits = out.logits if hasattr(out, "logits") else out
                lp, idx = _topk_logprobs(logits[0], top_k)
                lps.append(lp.reshape(-1))
                idxs.append(idx.reshape(-1))
                off += lp.numel()
                offs.append(off)
                hashes.append(_row_hash(ids[0]))
        model.train(was_training)
        lp = torch.cat(lps) if lps else torch.zeros(0)
        idx = torch.cat(idxs).to(torch.int32) if idxs else torch.zeros(0, dtype = torch.int32)
        g = cls(
            lp = lp,
            idx = idx,
            offs = torch.tensor(offs),
            hashes = hashes,
            top_k = top_k,
            meta = {"mode": "cached", "n": len(hashes)},
        )
        if path:
            g.save(path)
        return g

    @classmethod
    def load(cls, path):
        from safetensors import safe_open

        with safe_open(path, framework = "pt") as f:
            meta = json.loads(f.metadata()["meta"])
            lp, idx, offs = f.get_tensor("lp"), f.get_tensor("idx"), f.get_tensor("offs")
        hashes = meta.pop("hashes")
        return cls(
            lp = lp, idx = idx, offs = offs, hashes = list(hashes), top_k = meta.get("top_k", 16), meta = meta
        )

    def save(self, path):
        from safetensors.torch import save_file

        t = {
            "lp": self.lp.contiguous(),
            "idx": self.idx.contiguous(),
            "offs": self.offs.contiguous(),
        }
        meta = dict(self.meta)
        meta["top_k"] = self.top_k
        meta["hashes"] = self.hashes  # strings ride in the header, not the body
        save_file(t, path, metadata = {"meta": json.dumps(meta)})

    # ---- penalty ----------------------------------------------------------

    def penalty(
        self,
        model,
        inputs,
        *,
        direction = "forward",
        mask = "all",
        top_k = None,
    ):
        """Mean KL penalty over the batch's tokens, or None if no signal.

        ``inputs`` is the compute_loss kwargs dict: needs ``input_ids``;
        ``labels`` optional (mask="completion" keeps only label != -100).
        """
        top_k = top_k or self.top_k
        ids = inputs["input_ids"]
        if ids.dim() == 1:
            ids = ids.view(1, -1)
        with torch.no_grad():
            if self.ref_model is not None:
                out = self.ref_model(ids)
                ref_logits = out.logits if hasattr(out, "logits") else out
            else:
                ref_logits = None
        stu = model(ids)
        stu_logits = stu.logits if hasattr(stu, "logits") else stu

        if self.ref_model is not None:
            d = _shared_kl(ref_logits.float(), stu_logits.float(), top_k, direction)  # [B, T]
        else:
            # cached mode: match rows by token-id hash
            d = None
            rows = []
            for i in range(ids.shape[0]):
                h = _row_hash(ids[i])
                try:
                    j = self.hashes.index(h)
                except ValueError:
                    continue
                a, b = self.offs[j].item(), self.offs[j + 1].item()
                t = (b - a) // self.top_k
                lp_ref = self.lp[a:b].view(t, self.top_k)
                idx = self.idx[a:b].view(t, self.top_k).long()
                lp_stu = torch.log_softmax(stu_logits[i, :t].gather(-1, idx).float(), dim = -1)
                rows.append(_kl_from_support(lp_ref, lp_stu, direction))
            if not rows:
                return None
            d = torch.cat(rows)

        if mask == "completion" and "labels" in inputs:
            keep = inputs["labels"] != -100
            if keep.shape != d.shape:
                keep = keep[:, : d.shape[1]]
            d = d[keep]
        elif mask != "all":
            raise ValueError(f"mask must be all/completion, got {mask!r}")
        if d.numel() == 0:
            return None
        return d.mean()

    def __len__(self):
        return len(self.hashes) if self.hashes is not None else -1

    def __repr__(self):
        if self.ref_model is not None:
            return f"KLGuard(resident, offload={self.meta.get('offload', False)})"
        return f"KLGuard(cached, n={len(self.hashes)}, top_k={self.top_k})"


def add_kl_guard(
    trainer,
    guard,
    *,
    weight = 1.0,
    direction = "forward",
    mask = "all",
    top_k = None,
):
    """Attach KL regularization to a trainer by wrapping ``compute_loss``.

    Returns the guard. Same insert-at-front philosophy as
    ``projection.add_projection_guard``.
    """
    orig = trainer.compute_loss

    def compute_loss(model, inputs, *args, **kwargs):
        loss = orig(model, inputs, *args, **kwargs)
        pen = guard.penalty(model, inputs, direction = direction, mask = mask, top_k = top_k)
        if pen is not None:
            loss = loss + weight * pen
        return loss

    trainer.compute_loss = compute_loss
    return guard


def kl_penalty(
    ref_logits,
    stu_logits,
    *,
    direction = "forward",
    top_k = 16,
):
    """Engine-level math: mean KL over the reference's top-k support. [B,T,V]."""
    return _shared_kl(ref_logits.float(), stu_logits.float(), top_k, direction).mean()
