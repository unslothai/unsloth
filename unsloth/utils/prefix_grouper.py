# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""GRPO PrefixGrouper: each group of ``num_generations`` rows with a byte-identical prompt becomes
one flat stream ``[prefix_g, suffix_g_0 .. suffix_g_{G-1}, ...]`` gathered from the original
(row, col) coordinates, so the shared prefix gets grad once (= sum of the G repeats). Completion
logprobs are scattered back to ``orig_row * L + orig_col``, byte-compatible with the packed path.

Env: UNSLOTH_GRPO_PREFIX_GROUPER (default 1), _VLLM (1; 0 = off under vLLM), _TOKR (1.3), _VERIFY (1),
_TOL (0.7 nats), _COMPILE_CHECK (1).
"""

from __future__ import annotations

import operator
import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .prefix_grouper_kernel import (
    build_seg_info_multigroup,
    compile_check_failed,
    PrefixSegInfo,
    PREFIX_GROUPER_MIN_TORCH,
    TORCH_SUPPORTS_PREFIX_GROUPER,
)


def env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no", "off")


# One-time env reads; the helpers stay callable, since unsloth_zoo imports and calls them.
_ENV_ENABLED = env_on("UNSLOTH_GRPO_SEQ_PACKING", "1") and env_on(
    "UNSLOTH_GRPO_PREFIX_GROUPER", "1"
)
_ENABLED = _ENV_ENABLED and TORCH_SUPPORTS_PREFIX_GROUPER
_OFF_LOGGED = False
_VERIFY_ON = env_on("UNSLOTH_GRPO_PREFIX_GROUPER_VERIFY", "1")
_TOKR_THRESHOLD = float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_TOKR", "1.3"))
# L4 LoRA break-even ~670 (Qwen3-0.6B), ~560 (Qwen2.5-1.5B) saved tokens; 1024 keeps a margin.
_MIN_SAVED = int(float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_MIN_SAVED", "1024")))
_TOL_OK = float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_TOL", "0.7"))


def prefix_grouper_enabled(model = None) -> bool:
    """Needs seq-packing, torch >= 2.7 and a flex kernel that passed its compile check; given the
    model that will run the shared-prefix forward, also that its forward applies prefix_seg_info."""
    global _OFF_LOGGED
    if _ENV_ENABLED and not _ENABLED and not _OFF_LOGGED:
        _OFF_LOGGED = True
        print(
            f"Unsloth: GRPO PrefixGrouper is off on torch {torch.__version__} (needs torch >= "
            f"{PREFIX_GROUPER_MIN_TORCH[0]}.{PREFIX_GROUPER_MIN_TORCH[1]}: its flex attention kernel "
            "does not compile there); using the packed path.",
            flush = True,
        )
    if not (_ENABLED and compile_check_failed() is None):
        return False
    return model is None or prefix_seg_info_applied(model)


# attention_dispatch.APPLIES_PREFIX_SEG_INFO; spelled out so this module loads without attention_dispatch.
APPLIES_PREFIX_SEG_INFO = "_unsloth_applies_prefix_seg_info"
_APPLIED_CACHE = "_unsloth_prefix_seg_info_applied"
_APPLIED_EPOCH = "_unsloth_prefix_seg_info_epoch"


def _tree_namespace_epoch() -> int:
    rl = sys.modules.get(__name__.rsplit(".", 2)[0] + ".models.rl")
    epoch = getattr(rl, "_TREE_NAMESPACE_EPOCH", None)
    return epoch[0] if isinstance(epoch, list) and epoch else 0


def _running_forward(module):
    """llama.running_forward without importing the model code: the class forward, and for a method
    pre_patch gated, the wrapped fast forward only on modules marked by mark_unsloth_fast_path."""
    method = getattr(type(module), "forward", None)
    method = getattr(method, "__func__", method)
    if getattr(method, "_unsloth_gated", False):
        if not getattr(module, "_unsloth_fast_path", False):
            return None
        return getattr(method, "__wrapped__", None)
    return method


def _decoder_layer_count(model):
    config = getattr(model, "config", None)
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            config = get_text_config()
        except Exception:
            pass
    layers = getattr(config, "num_hidden_layers", None)
    return layers if isinstance(layers, int) and not isinstance(layers, bool) else None


def prefix_seg_info_applied(model) -> bool:
    """True only when the forward that runs on ``model`` applies ``prefix_seg_info``.

    Other forwards drop it via ``**kwargs`` and leak completions across a group (0.02-0.04 nats, under
    the 0.7-nat self-verify), so every decoder layer must run a forward marked by ``applies_prefix_seg_info``.
    With none marked, the verified transformers-native families (prefix_grouper_hf) are wrapped.
    """
    if model is None:
        return False
    declared = getattr(model, APPLIES_PREFIX_SEG_INFO, None)
    if isinstance(declared, bool):
        return declared
    epoch = _tree_namespace_epoch()
    cached = getattr(model, _APPLIED_CACHE, None)
    # A compile since the check released the tree wrappers (rl.release_tree_namespace_patches): check again.
    if isinstance(cached, bool) and getattr(model, _APPLIED_EPOCH, epoch) == epoch:
        return cached
    applied = False
    try:
        layers = _decoder_layer_count(model)
        if layers is not None and layers > 0:
            marked = sum(
                bool(getattr(_running_forward(module), APPLIES_PREFIX_SEG_INFO, False))
                for module in model.modules()
            )
            applied = marked >= layers
            if not applied and marked == 0:
                # transformers-native attention (FastModel families): route through the interface.
                from .prefix_grouper_hf import enable_hf_prefix_seg_info
                applied = enable_hf_prefix_seg_info(model, layers)
    except Exception:
        applied = False
    try:
        setattr(model, _APPLIED_CACHE, applied)
        setattr(model, _APPLIED_EPOCH, epoch)
    except Exception:
        pass
    if not applied and os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") in ("1", "True", "true"):
        print(
            f"Unsloth: GRPO PrefixGrouper is off for {type(model).__name__}: its forward does not "
            "apply prefix_seg_info; using the packed path.",
            flush = True,
        )
    return applied


def verify_on() -> bool:
    return _VERIFY_ON


def tokr_threshold() -> float:
    return _TOKR_THRESHOLD


def min_saved() -> int:
    return _MIN_SAVED


def tol_ok() -> float:
    return _TOL_OK


# TOL_KILL or above means broken mask or isolation: unsafe forever. Between tol_ok and TOL_KILL, fall back for this shape only.
TOL_KILL = 1.5


@dataclass
class GroupLayout:
    """Everything the GRPO forward needs to run + extract the shared-prefix path."""

    flat_ids: torch.Tensor  # [1, T]  (T == seg.T)
    position_ids: torch.Tensor  # [1, T]
    prefix_seg_info: PrefixSegInfo
    tgt_rows: torch.Tensor  # [N] original row index
    tgt_cols: torch.Tensor  # [N] original padded column in that row
    tgt_pred: torch.Tensor  # [N] flat predicting index (into the T stream)
    tgt_flat: torch.Tensor  # [N] flat index of the target token itself (into T)
    total_rows: int
    L: int  # original padded seq length (input_ids.shape[1])
    W: int  # logits_to_keep + max_left_pad (scatter width)
    tok_r: float
    # Self-verify key: structural class (_verify_signature), so shuffled group-size mixes share one check.
    signature: Tuple
    group_sizes: Tuple = ()  # (num_groups, sorted rows per group): the exact structure
    # Source (row, column) of every flat token and each group's prefix row, for per-token side inputs.
    src_rows: Optional[torch.Tensor] = None  # [T]
    src_cols: Optional[torch.Tensor] = None  # [T]
    prefix_rows: Optional[torch.Tensor] = None  # [num_groups]
    # Forward kwargs that replace position_ids for the flat stream (unsloth_zoo sets them for image prompts).
    forward_kwargs: Optional[dict] = None

    def extract_logps(
        self,
        hidden,
        lm_head,
        chunked_fn,
        chunks,
        logit_scale_multiply,
        logit_scale_divide,
        logit_softcapping,
        temperature,
    ) -> torch.Tensor:
        """hidden: [1, T, Hdim] (pre-lm_head hidden states, UNSLOTH_RETURN_HIDDEN_STATES=1).
        Returns [total_rows, W] float32, byte-compatible with the packed path result."""
        # In a sharded model hidden may live on the lm-head device.
        device = hidden.device
        pred_h = hidden[0, self.tgt_pred.to(device), :].unsqueeze(0)  # [1, N, Hdim]
        tgt_ids = self.flat_ids[0, self.tgt_flat].to(device).unsqueeze(0)  # [1, N]
        sel = chunked_fn(
            pred_h,
            lm_head,
            tgt_ids,
            chunks,
            logit_scale_multiply,
            logit_scale_divide,
            logit_softcapping,
            temperature,
        )[0]  # [N] logprobs
        dest = self.tgt_rows.to(device) * self.L + self.tgt_cols.to(device)
        result = (
            torch.zeros(self.total_rows * self.L, dtype = torch.float32, device = device)
            .index_put((dest,), sel.to(torch.float32))
            .view(self.total_rows, self.L)[:, -self.W :]
        )
        return result


def _build_groups(
    ids_cpu,
    real_cols_cpu,
    cstart_cpu,
    num_generations,
    total_rows,
    row_key_cpu = None,
):
    """CPU mirror of the _pk_* partition: rows grouped by identical prompt (TRL shuffles at GA>1, so
    rows need not be adjacent), groups in first-appearance order, rows in batch order."""
    G = num_generations
    if G is None or G < 2:
        return None
    operator.index(G)
    by_prompt = {}
    for r in range(total_rows):
        cs = cstart_cpu[r]
        rc = real_cols_cpu[r]
        p_cols = [c for c in rc if c < cs]  # real cols < cstart
        if len(p_cols) == 0:
            return None
        c_cols = [c for c in rc if c >= cs]  # the completion region packed scatters
        key = tuple(ids_cpu[r][c] for c in p_cols)
        if row_key_cpu is not None:
            # Equal prompt tokens are not enough when the prompt holds media: placeholders match for any image.
            key = (row_key_cpu[r], key)
        entry = by_prompt.get(key)
        if entry is None:
            by_prompt[key] = entry = dict(rows = [], prefix_cols = p_cols, suf_cols = [])
        entry["rows"].append(r)
        entry["suf_cols"].append(c_cols)
    groups = []
    for key, entry in by_prompt.items():
        R_list = [len(c) for c in entry["suf_cols"]]
        if sum(R_list) == 0:
            return None
        groups.append(
            dict(
                rows = entry["rows"],
                P = len(entry["prefix_cols"]),
                prefix_cols = entry["prefix_cols"],  # shared prompt real columns (first row)
                prefix_row = entry["rows"][0],
                R_list = R_list,
                suf_cols = entry["suf_cols"],  # per-row completion-region real columns
            )
        )
    return groups


def _verify_signature(num_groups, sizes) -> Tuple:
    """Mask structure: multi-group and any singleton group; exact sizes are covered by the T envelope."""
    return ("pg", num_groups > 1, min(sizes) == 1)


def _saved_tokens(groups) -> int:
    return sum((len(gm["R_list"]) - 1) * gm["P"] for gm in groups)


def _not_worth_it(groups, tok_r) -> bool:
    return tok_r < tokr_threshold() or _saved_tokens(groups) < min_saved()


def _tok_r(groups) -> float:
    tok_full = 0
    tok_sp = 0
    for gm in groups:
        P = gm["P"]
        Rs = gm["R_list"]
        tok_full += sum(P + r for r in Rs)  # G*P + sumR
        tok_sp += P + sum(Rs)  # P + sumR
    return (tok_full / tok_sp) if tok_sp else 1.0


def _build_group_layout_reference(
    input_ids,
    logits_to_keep,
    pad_id,
    num_generations,
    left_pad_tokens_per_prompt,
    *,
    apply_tokr_gate = True,
    max_segment_cap = None,
    real_mask = None,
    row_key = None,
):
    """Token-level GroupLayout fallback for build_group_layout; prompts left-, completions right-padded."""
    device = input_ids.device
    total_rows, L = input_ids.shape
    keep = _keep_mask(input_ids, pad_id, real_mask)
    # Completion start column per row, matching create_completion_attention_mask / _pk_cstart.
    cstart = ((L - logits_to_keep) - left_pad_tokens_per_prompt).to(device = device, dtype = torch.long)
    # GRPO rows are one contiguous real run; the O(B*L) scan is only a fallback.
    n_real = keep.sum(dim = 1)
    first = torch.argmax(keep.to(torch.int8), dim = 1)
    ar = torch.arange(L, device = device)
    contiguous = (keep == ((ar >= first.unsqueeze(1)) & (ar < (first + n_real).unsqueeze(1)))).all()
    # One device-to-host read for everything below.
    host = torch.cat(
        [
            input_ids.reshape(-1).to(torch.long),
            cstart.reshape(-1),
            first.to(torch.long),
            n_real.to(torch.long),
            contiguous.to(torch.long).reshape(1),
            keep.reshape(-1).to(torch.long),
        ]
    ).tolist()
    n_ids = total_rows * L
    ids_cpu = [host[r * L : (r + 1) * L] for r in range(total_rows)]
    cstart_cpu = host[n_ids : n_ids + total_rows]
    first_cpu = host[n_ids + total_rows : n_ids + 2 * total_rows]
    n_real_cpu = host[n_ids + 2 * total_rows : n_ids + 3 * total_rows]
    keep_cpu = host[n_ids + 3 * total_rows + 1 :]
    if host[n_ids + 3 * total_rows]:
        real_cols_cpu = [list(range(f, f + n)) for f, n in zip(first_cpu, n_real_cpu)]
    else:
        real_cols_cpu = [[c for c in range(L) if keep_cpu[r * L + c]] for r in range(total_rows)]

    row_key_cpu = None if row_key is None else [int(k) for k in row_key.reshape(-1).tolist()]
    groups = _build_groups(
        ids_cpu, real_cols_cpu, cstart_cpu, num_generations, total_rows, row_key_cpu
    )
    if groups is None:
        return None

    # Sliding-window guard: a group's PG span is P + max(R), so fall back if it exceeds the window.
    if max_segment_cap is not None:
        for gm in groups:
            if gm["P"] + max(gm["R_list"]) > max_segment_cap:
                return None

    tok_r = _tok_r(groups)
    if apply_tokr_gate and _not_worth_it(groups, tok_r):
        return None  # low reuse -> not worth it; use the full-row packed path

    group_specs = [(gm["P"], gm["R_list"]) for gm in groups]
    seg, group_meta = build_seg_info_multigroup(group_specs, device)

    flat_src_rows: List[int] = []
    flat_src_cols: List[int] = []
    pos_list: List[int] = []
    tgt_rows: List[int] = []
    tgt_cols: List[int] = []
    tgt_pred: List[int] = []
    tgt_flat: List[int] = []

    for gm, meta in zip(groups, group_meta):
        rows = gm["rows"]
        P = gm["P"]
        r0 = gm["prefix_row"]
        prefix_cols = gm["prefix_cols"]  # ORIGINAL real prompt columns (len P) of row0
        plast = meta["prefix_last_index"]  # base + P - 1
        flat_src_rows.extend([r0] * P)
        flat_src_cols.extend(prefix_cols)
        pos_list.extend(range(P))
        for i, r in enumerate(rows):
            cols = gm["suf_cols"][i]
            r_i = len(cols)
            s, e = meta["suffix_slices"][i]  # flat offsets [s, e)
            flat_src_rows.extend([r] * r_i)
            flat_src_cols.extend(cols)
            pos_list.extend(range(P, P + r_i))
            for j in range(r_i):
                # Position 0 is predicted from the prefix's last token; j >= 1 from the previous suffix token.
                pred = plast if j == 0 else (s + j - 1)
                tgt_rows.append(r)
                tgt_cols.append(cols[j])  # ORIGINAL padded column in row r
                tgt_pred.append(pred)
                tgt_flat.append(s + j)  # flat index of the target token itself

    T = len(flat_src_rows)
    assert T == seg.T, f"flat stream len {T} != seg.T {seg.T}"
    fr = torch.tensor(flat_src_rows, device = device, dtype = torch.long)
    fc = torch.tensor(flat_src_cols, device = device, dtype = torch.long)
    flat_ids = input_ids[fr, fc].unsqueeze(0)  # [1, T] (grad-safe gather)
    position_ids = torch.tensor(pos_list, device = device, dtype = torch.long).unsqueeze(0)

    # cstart = (L - logits_to_keep) - left_pad, so max left pad comes from the host copy.
    max_left_pad = ((L - logits_to_keep) - min(cstart_cpu)) if total_rows else 0
    W = logits_to_keep + max_left_pad

    # The logic is structural, so key on (num_groups, group_sizes), not exact lengths.
    grp_sizes = tuple(sorted(len(gm["R_list"]) for gm in groups))
    exact = (len(groups), grp_sizes)
    sig = _verify_signature(len(groups), grp_sizes)

    return GroupLayout(
        flat_ids = flat_ids,
        position_ids = position_ids,
        prefix_seg_info = seg,
        tgt_rows = torch.tensor(tgt_rows, device = device, dtype = torch.long),
        tgt_cols = torch.tensor(tgt_cols, device = device, dtype = torch.long),
        tgt_pred = torch.tensor(tgt_pred, device = device, dtype = torch.long),
        tgt_flat = torch.tensor(tgt_flat, device = device, dtype = torch.long),
        total_rows = total_rows,
        L = L,
        W = W,
        tok_r = tok_r,
        signature = sig,
        group_sizes = exact,
        src_rows = fr,
        src_cols = fc,
        prefix_rows = torch.tensor(
            [gm["prefix_row"] for gm in groups], device = device, dtype = torch.long
        ),
    )


_INDEX_DTYPES = (torch.int64, torch.int32)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _keep_mask(input_ids, pad_id, real_mask):
    if real_mask is None:
        return input_ids != pad_id
    if not (isinstance(real_mask, torch.Tensor) and real_mask.shape == input_ids.shape):
        raise ValueError("PrefixGrouper: real_mask must match input_ids' shape.")
    return real_mask.to(device = input_ids.device, dtype = torch.bool)


def build_group_layout(
    input_ids,
    logits_to_keep,
    pad_id,
    num_generations,
    left_pad_tokens_per_prompt,
    *,
    apply_tokr_gate = True,
    max_segment_cap = None,
    real_mask = None,
    row_key = None,
):
    """Shared-prefix GroupLayout, or None to fall back to the packed path; input_ids [B, L] with
    left-padded prompts and right-padded completions; real_mask: TRL's attention mask; a real token may equal pad_id.
    row_key: optional [B] integer id; rows with different ids never share a prefix (prompts whose media differ)."""
    args = (input_ids, logits_to_keep, pad_id, num_generations, left_pad_tokens_per_prompt)
    kwargs = dict(
        apply_tokr_gate = apply_tokr_gate,
        max_segment_cap = max_segment_cap,
        real_mask = real_mask,
        row_key = row_key,
    )
    lp = left_pad_tokens_per_prompt
    if not (
        isinstance(input_ids, torch.Tensor)
        and input_ids.dim() == 2
        and input_ids.shape[0] > 0
        and input_ids.dtype in _INDEX_DTYPES
        and isinstance(lp, torch.Tensor)
        and lp.dim() == 1
        and lp.shape[0] == input_ids.shape[0]
        and lp.dtype in _INDEX_DTYPES
        and lp.device == input_ids.device
        and _is_int(logits_to_keep)
        and _is_int(pad_id)
        and (num_generations is None or _is_int(num_generations))
        and torch.iinfo(input_ids.dtype).min <= pad_id <= torch.iinfo(input_ids.dtype).max
    ):
        return _build_group_layout_reference(*args, **kwargs)
    device = input_ids.device
    total_rows, L = input_ids.shape
    G = num_generations
    # Completion start column per row, matching create_completion_attention_mask / _pk_cstart.
    cstart = ((L - logits_to_keep) - lp).to(torch.long)
    host = torch.cat(
        [
            input_ids.to(torch.long),
            cstart.unsqueeze(1),
            lp.to(torch.long).unsqueeze(1),
            _keep_mask(input_ids, pad_id, real_mask).to(torch.long),
        ],
        dim = 1,
    ).cpu()
    ids = host[:, :L]
    cs = host[:, L]
    keep = host[:, L + 2 :].bool()
    n_real = keep.sum(dim = 1)
    first = torch.argmax(keep.to(torch.int8), dim = 1)
    ar = torch.arange(L, device = "cpu")
    end = first + n_real
    if not bool((keep == ((ar >= first.unsqueeze(1)) & (ar < end.unsqueeze(1)))).all()):
        return _build_group_layout_reference(*args, **kwargs)
    if G is None or G < 2:
        return None
    # Prompt real columns [first, pe), completion [pe, end).
    pe = torch.minimum(torch.maximum(cs, first), end)
    P_row = pe - first
    R_row = end - pe
    if bool((P_row == 0).any()):
        return None
    # Group by prompt content, not position: TRL shuffles the generation batch at GA>1.
    ar_p = torch.arange(int(P_row.max()), device = "cpu")
    in_prompt = ar_p < P_row.unsqueeze(1)
    prompt_tok = ids.gather(1, (first.unsqueeze(1) + ar_p).clamp(max = L - 1))
    key = torch.cat([P_row.unsqueeze(1), torch.where(in_prompt, prompt_tok, -1)], dim = 1)
    if row_key is not None:
        key = torch.cat([row_key.reshape(-1, 1).to(device = "cpu", dtype = torch.long), key], dim = 1)
    _, inv = torch.unique(key, dim = 0, return_inverse = True)
    num_groups = int(inv.max()) + 1
    rows_ar = torch.arange(total_rows, device = "cpu")
    first_row = torch.full(
        (num_groups,), total_rows, dtype = torch.long, device = "cpu"
    ).scatter_reduce(0, inv, rows_ar, reduce = "amin")
    rank = torch.empty_like(first_row)
    rank[torch.argsort(first_row)] = torch.arange(num_groups, device = "cpu")
    gid = rank[inv]
    order = torch.argsort(gid, stable = True)
    sizes = torch.bincount(gid, minlength = num_groups)
    if bool(
        (
            torch.zeros(num_groups, dtype = torch.long, device = "cpu").index_add(0, gid, R_row) == 0
        ).any()
    ):
        return None
    head = torch.cumsum(sizes, dim = 0) - sizes  # index into order of each group's first row
    head_row = order[head]
    P_list = P_row[head_row].tolist()
    R_sorted = R_row[order].tolist()
    groups = []
    k = 0
    for P, n in zip(P_list, sizes.tolist()):
        groups.append(dict(P = P, R_list = R_sorted[k : k + n]))
        k += n

    # Sliding-window guard: a group's PG span is P + max(R), so fall back if it exceeds the window.
    if max_segment_cap is not None:
        for gm in groups:
            if gm["P"] + max(gm["R_list"]) > max_segment_cap:
                return None

    tok_r = _tok_r(groups)
    if apply_tokr_gate and _not_worth_it(groups, tok_r):
        return None  # low reuse -> not worth it; use the full-row packed path

    from .prefix_grouper_kernel import _labels_to_device, _seg_labels_host

    group_specs = [(gm["P"], gm["R_list"]) for gm in groups]
    labels, T, T_pad, _, sig_parts = _seg_labels_host(group_specs)

    # Flat order per group: shared prefix (from its first row), then one suffix per row.
    S = num_groups + total_rows
    is_pre = torch.zeros(S, dtype = torch.bool, device = "cpu")
    pre_at = head + torch.arange(num_groups, device = "cpu")
    is_pre[pre_at] = True
    P_t = P_row[head_row]
    seg_len = torch.empty(S, dtype = torch.long, device = "cpu")
    seg_row = torch.empty(S, dtype = torch.long, device = "cpu")
    seg_col = torch.empty(S, dtype = torch.long, device = "cpu")
    seg_pos = torch.empty(S, dtype = torch.long, device = "cpu")
    seg_len[pre_at], seg_len[~is_pre] = P_t, R_row[order]
    seg_row[pre_at], seg_row[~is_pre] = head_row, order
    seg_col[pre_at], seg_col[~is_pre] = first[head_row], pe[order]
    seg_pos[pre_at], seg_pos[~is_pre] = 0, P_t[gid[order]]
    seg_is_suffix = ~is_pre
    seg_start = torch.cumsum(seg_len, dim = 0) - seg_len
    seg_group = torch.repeat_interleave(
        torch.arange(num_groups, device = "cpu"), sizes + 1, output_size = S
    )
    seg_plast = (seg_start[pre_at] + P_t - 1)[seg_group]

    flat = torch.arange(T, device = "cpu")
    j = flat - torch.repeat_interleave(seg_start, seg_len, output_size = T)
    flat_src_rows = torch.repeat_interleave(seg_row, seg_len, output_size = T)
    flat_src_cols = torch.repeat_interleave(seg_col, seg_len, output_size = T) + j
    pos = torch.repeat_interleave(seg_pos, seg_len, output_size = T) + j
    is_tgt = torch.repeat_interleave(seg_is_suffix, seg_len, output_size = T)
    tgt_flat = flat[is_tgt]
    tgt_j = j[is_tgt]
    # Position 0 is predicted from the prefix's last token; j >= 1 from the previous suffix token.
    tgt_pred = torch.where(
        tgt_j == 0,
        torch.repeat_interleave(seg_plast, seg_len, output_size = T)[is_tgt],
        tgt_flat - 1,
    )
    N = int(tgt_flat.numel())
    table = torch.cat(
        [
            flat_src_rows,
            flat_src_cols,
            pos,
            flat_src_rows[is_tgt],
            flat_src_cols[is_tgt],
            tgt_pred,
            tgt_flat,
            labels.reshape(-1),
        ]
    ).to(device)
    pieces = torch.split(table, [T, T, T, N, N, N, N, 3 * T_pad])
    fr, fc, position_ids, tgt_rows, tgt_cols, tgt_pred_d, tgt_flat_d, labels_d = pieces
    group_of_kv, is_prefix, suffix_of_kv = _labels_to_device(labels_d.view(3, T_pad), T_pad, device)
    seg = PrefixSegInfo(
        group_of_kv = group_of_kv,
        is_prefix = is_prefix,
        suffix_of_kv = suffix_of_kv,
        signature = ("multi", T_pad, tuple(sig_parts)),
        T = T,
        T_pad = T_pad,
    )
    flat_ids = input_ids[fr, fc].unsqueeze(0)  # [1, T] (grad-safe gather)

    max_left_pad = int(host[:, L + 1].max().item())
    W = logits_to_keep + max_left_pad

    # The logic is structural, so key on a structural class, not exact lengths or sizes.
    grp_sizes = tuple(sorted(len(gm["R_list"]) for gm in groups))
    exact = (num_groups, grp_sizes)
    sig = _verify_signature(num_groups, grp_sizes)

    return GroupLayout(
        flat_ids = flat_ids,
        position_ids = position_ids.clone().unsqueeze(0),
        prefix_seg_info = seg,
        tgt_rows = tgt_rows.clone(),
        tgt_cols = tgt_cols.clone(),
        tgt_pred = tgt_pred_d.clone(),
        tgt_flat = tgt_flat_d.clone(),
        total_rows = total_rows,
        L = L,
        W = W,
        tok_r = tok_r,
        signature = sig,
        group_sizes = exact,
        src_rows = fr.clone(),
        src_cols = fc.clone(),
        prefix_rows = head_row.to(device),
    )


# unsloth_zoo checks this flag before passing real_mask.
build_group_layout._unsloth_real_mask = True
# unsloth_zoo checks this flag before grouping image rows (row_key) and reading the layout's source map.
build_group_layout._unsloth_row_key = True


__all__ = [
    "GroupLayout",
    "build_group_layout",
    "prefix_grouper_enabled",
    "prefix_seg_info_applied",
    "verify_on",
    "tokr_threshold",
    "min_saved",
    "tol_ok",
    "TOL_KILL",
    "env_on",
]
