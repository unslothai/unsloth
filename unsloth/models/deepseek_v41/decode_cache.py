# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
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

"""KV cache for generation with the native DeepSeek-V4.1.

A new token needs, from the tokens before it: the last ``sliding_window`` keys of every layer; the compressed keys of
each KV source layer and the indexer keys of each layer that owns them; the token still waiting for its group at
compress ratio 2; and the last ``engram_max_ngram_size - 1`` token ids for the n-gram hash. The residual stream, the
indexer's picks and the candidate blocks belong to one forward and are not kept.

Rows are stored left aligned, so a left-padded batch keeps one length per row. The prompt runs through the usual
forward (`capture` keeps its state), each later token through `attend`."""

import contextlib
import os
import threading

import torch

from .indexer_score import lowest_index_topk, select_candidate_blocks
from .recorded_token import TokenRecorder

__all__ = [
    "DeepseekV41Cache",
    "cache_enabled",
    "compile_prompt",
    "compile_prompts_from_now_on",
    "one_token_step",
    "uncompiled",
]

# Rows are reserved for this many more tokens at a time: a call that may write 100,000 tokens does not take their memory
# up front, and a recorded step scores no more than that many empty columns.
_COLUMNS_AT_ONCE = 2048


def cache_enabled():
    return os.environ.get("UNSLOTH_DSV41_KV_CACHE", "1") != "0"


_EAGER_LOCK = threading.Lock()
_EAGER = {"users": 0, "stance": None}


def one_token_step():
    """`uncompiled` for one new token. One row and one token are sizes torch.compile never treats as dynamic, so each
    would build its own set of graphs (about 25 each) for a step that is a few small kernels per layer.
    UNSLOTH_DSV41_COMPILE_NEW_TOKENS=1 keeps them compiled."""
    if os.environ.get("UNSLOTH_DSV41_COMPILE_NEW_TOKENS", "0") == "1":
        return contextlib.nullcontext()
    return uncompiled()


@contextlib.contextmanager
def uncompiled():
    """Run the modules' torch.compile regions eagerly."""
    set_stance = getattr(torch.compiler, "set_stance", None)  # torch >= 2.6
    if set_stance is None or torch.compiler.is_compiling():
        yield
        return
    # The stance is one per process: with two models generating at once, the last step restores it.
    with _EAGER_LOCK:
        if not _EAGER["users"]:
            _EAGER["stance"] = set_stance("force_eager")
            _EAGER["stance"].__enter__()
        _EAGER["users"] += 1
    try:
        yield
    finally:
        with _EAGER_LOCK:
            _EAGER["users"] -= 1
            if not _EAGER["users"]:
                _EAGER.pop("stance").__exit__(None, None, None)
                _EAGER["stance"] = None


# Prompt tokens x layers after which compiling batches of prompts has paid back: it cost about 150 s and saved
# 11 to 14 us per token and layer (RTX 3090, batches of 4 to 16 prompts with 512 to 2,048 tokens).
_COMPILE_PROMPTS_AFTER = 12_000_000


def compile_prompt(model, rows, columns, in_generate):
    """Whether this prompt runs through torch.compile. In generate it does not at first: compiling takes a minute or
    more before the first answer, and again when the batch size changes. It is worth it for GRPO or large batches,
    whose prompts are 30 to 50% faster compiled, so batches switch once they have run enough prompts. One prompt at a
    time never switches: a chat would stop for minutes to save less than a second per answer. Evaluation always
    compiles. UNSLOTH_DSV41_COMPILE_PROMPT=1 / 0 compiles every prompt / none."""
    flag = os.environ.get("UNSLOTH_DSV41_COMPILE_PROMPT", "auto")
    if not in_generate or flag == "1":
        return True
    if flag == "0":
        return False
    if rows * columns >= model.__dict__.get("_unsloth_prompt_too_large", float("inf")):
        return True
    if rows < 2:
        return False
    done = model.__dict__.get("_unsloth_prompt_work", 0)
    model.__dict__["_unsloth_prompt_work"] = done + rows * columns * len(model.layers)
    return done >= _COMPILE_PROMPTS_AFTER


def compile_prompts_from_now_on(model, rows, columns):
    """After a prompt that did not fit uncompiled: batches, and single prompts of at least its size. False when
    UNSLOTH_DSV41_COMPILE_PROMPT=0 forbids it."""
    model.__dict__["_unsloth_prompt_too_large"] = rows * columns
    model.__dict__["_unsloth_prompt_work"] = _COMPILE_PROMPTS_AFTER
    return os.environ.get("UNSLOTH_DSV41_COMPILE_PROMPT", "auto") != "0"


def _take_rows(x, columns):
    """x [b, s, ...] at columns [b, n] -> [b, n, ...]."""
    return x[torch.arange(x.shape[0], device = x.device).unsqueeze(1), columns.to(x.device)]


class _Rows:
    """[b, n, d] rows that grow; the used length of each row is kept by the cache."""

    def __init__(self, x):
        self.data = x

    def reserve(self, need):
        """Room for ``need`` rows. Called before a step, so no write inside it moves the rows."""
        have = self.data.shape[1]
        if need > have:
            grown = self.data.new_zeros(self.data.shape[0], need, self.data.shape[2])
            grown[:, :have] = self.data
            self.data = grown

    def write(
        self,
        column,
        value,
        keep = None,
    ):
        """value [b, d] at column [b]; ``keep`` [b] False leaves the row as it is."""
        row = torch.arange(self.data.shape[0], device = self.data.device)
        column = column.to(self.data.device).clamp_min(0)
        value = value.to(self.data)
        if keep is not None:
            value = torch.where(
                keep.to(self.data.device).unsqueeze(-1), value, self.data[row, column]
            )
        self.data[row, column] = value


class DeepseekV41Cache:
    is_compileable = False
    is_linear = (False,)  # what transformers asks of each layer of a cache it continues

    def __init__(self, lengths, columns, window, context_ids):
        self.lengths = lengths  # [b] tokens held per row
        self.columns = (
            columns  # input columns seen, left padding included: no row holds more tokens
        )
        self.limit = None  # columns this generate call can reach, when known
        self.ratios = {}  # KV source layer -> tokens per compressed row
        self.window = window
        self.context_ids = context_ids  # [b, n] last token ids, -1 before the row starts
        self.window_kv = {}  # layer -> [b, window, d], slot = position % window
        self.pending = {}  # ratio > 1 source layer -> [b, 1, hidden], the last token
        self.compressed = {}  # KV source layer -> _Rows
        self.index_keys = {}  # layer that owns indexer keys -> _Rows
        self.prefilling = True
        self.recorder = TokenRecorder()
        self.in_generate = False  # set by generate before each of its steps
        self.step = {}

    def get_seq_length(self, layer_idx = 0):
        return self.columns

    def get_max_cache_shape(self):
        return None

    get_max_length = get_max_cache_shape

    def on_device(self, device):
        """Whether every tensor a step reads or writes is on ``device``."""
        rows = [r.data for store in (self.compressed, self.index_keys) for r in store.values()]
        states = [*self.window_kv.values(), *self.pending.values(), *rows, self.lengths]
        return all(t.device == device for t in states)

    def states_a_step_reads_and_writes(self):
        """(live, copy) of what a second run of the same step would find changed: its other writes land in the same
        rows with the same values."""
        return [(t, t.clone()) for t in self.pending.values()]

    def _tensors(self, fn):
        if self.recorder.graph is not None:
            self.recorder.drop("the rows moved")
        self.lengths, self.context_ids = fn(self.lengths), fn(self.context_ids)
        for store in (self.window_kv, self.pending):
            for key in store:
                store[key] = fn(store[key])
        for store in (self.compressed, self.index_keys):
            for key in store:
                store[key].data = fn(store[key].data)

    def reorder_cache(self, beam_idx):
        self._tensors(lambda x: x.index_select(0, beam_idx.to(x.device)))

    def batch_repeat_interleave(self, repeats):
        self._tensors(lambda x: x.repeat_interleave(repeats, dim = 0))

    def batch_select_indices(self, indices):
        self._tensors(lambda x: x[indices.to(x.device)])

    def crop(self, *args, **kwargs):
        raise NotImplementedError(
            "Unsloth: DeepSeek-V4.1's cache cannot drop tokens (assisted decoding). Pass use_cache = False."
        )

    def new_call(self, columns):
        """A later generate call continues this cache, up to ``columns``."""
        self.recorder, self.limit = TokenRecorder(), columns

    def reserve(self):
        """Room for the next tokens' rows in one go. The bound is the host's column count, so no step reads a length
        back from the card."""
        held = {layer: rows.data.shape[1] for layer, rows in self.compressed.items()}
        full = any(self.columns // self.ratios[layer] >= n for layer, n in held.items())
        if not full and (self.recorder.asked or self.recorder.refused):
            return
        if self.recorder.graph is not None:
            self.recorder = TokenRecorder()  # the rows move: record again
        ends = self.columns + _COLUMNS_AT_ONCE
        if self.limit is not None and self.limit > self.columns:
            ends = min(ends, self.limit)
        for layer in held:
            room = -(-ends // self.ratios[layer])
            self.compressed[layer].reserve(room)
            if layer in self.index_keys:
                self.index_keys[layer].reserve(room)

    def begin_step(self, input_ids):
        self.reserve()
        self.step = {}
        self.context_ids = torch.cat(
            [self.context_ids, input_ids.to(self.context_ids.device)], dim = 1
        )[:, 1:]

    def end_step(self):
        self.lengths.add_(1)
        self.columns += 1
        self.step = {}

    def capture(self, attn, x, shared):
        """Keep what later tokens need of the prompt; x [b, s, hidden] is the attention input, right padded."""
        from .modeling import _inv_freq_on, _rope_cos_sin, apply_rotary, lora_linear

        layer, lengths = attn.layer_idx, self.lengths.to(x.device)
        # slot j holds the largest position p < length with p % window == j
        slots = torch.arange(self.window, device = x.device).unsqueeze(0)
        last = lengths.unsqueeze(1) - 1
        positions = last - (last - slots) % self.window
        real = positions >= 0
        tail = _take_rows(x, positions.clamp_min(0))
        inv_freq = _inv_freq_on(*attn._rope_key, x.device, torch.is_inference_mode_enabled())
        cos, sin = _rope_cos_sin(positions.clamp_min(0), inv_freq)
        kv = apply_rotary(attn.kv_norm(lora_linear(attn.kv_proj, tail)), cos, sin)
        self.window_kv[layer] = kv.masked_fill(~real.unsqueeze(-1), 0)
        if attn.is_kv_source:
            self.compressed[layer] = _Rows(shared["compress_kv"].to(kv.dtype))
            self.ratios[layer] = attn.compress_ratio
            if attn.compress_ratio > 1:
                self.pending[layer] = _take_rows(x, last.clamp_min(0)).clone()
        if attn.is_index_source and attn.indexer.owns_k:
            keys = shared.get("index_k")
            if keys is None or keys.shape[1] != x.shape[1] // attn.compress_ratio:
                keys = x.new_zeros(x.shape[0], 0, attn.indexer.head_dim)  # no complete group yet
            self.index_keys[layer] = _Rows(keys)

    def attend(self, attn, x):
        """The attention of one new token per row, x [b, 1, hidden]."""
        from .modeling import (
            _inv_freq_on,
            _rope_cos_sin,
            apply_rotary,
            grouped_projection,
            lora_linear,
            sparse_attn_reference,
        )

        layer, step, device = attn.layer_idx, self.step, x.device
        position = self.lengths.to(device).unsqueeze(1)  # [b, 1]
        inv_freq = _inv_freq_on(*attn._rope_key, device, torch.is_inference_mode_enabled())
        cos, sin = _rope_cos_sin(position, inv_freq)
        qr = attn.q_a_norm(lora_linear(attn.q_a_proj, x))
        q = lora_linear(attn.q_b_proj, qr).unflatten(-1, (-1, attn.head_dim))
        q = apply_rotary(q, cos, sin)
        kv = apply_rotary(attn.kv_norm(lora_linear(attn.kv_proj, x)), cos, sin)
        window = self.window_kv[layer]
        slot = position % self.window
        window[torch.arange(x.shape[0], device = device), slot[:, 0]] = kv[:, 0].to(window.dtype)
        slots = torch.arange(self.window, device = device).unsqueeze(0)
        keys, picks = window, torch.where(slots <= position, slots, -1)
        if attn.compress_ratio:
            if attn.is_kv_source:
                self._append(attn, x, position, inv_freq)
                step["source"] = layer
            if attn.is_index_source:
                step["picks"] = self._select(attn, x, qr, position, cos, sin)
            chosen = step["picks"].to(device)
            if chosen.shape[1]:
                compressed = self.compressed[step["source"]].data.to(device = device, dtype = kv.dtype)
                keys = torch.cat([window, compressed], dim = 1)
                picks = torch.cat(
                    [picks, torch.where(chosen >= 0, chosen + self.window, -1)], dim = 1
                )
        o = sparse_attn_reference(q, keys, attn.sinks, picks.unsqueeze(1), attn.softmax_scale)
        o = apply_rotary(o, cos, sin, inverse = True)
        o = grouped_projection(
            attn.o_a_proj, o.reshape(x.shape[0], 1, -1, attn.o_a_proj.in_features), attn.o_lora_rank
        )
        return lora_linear(attn.o_b_proj, o.flatten(2))

    def _append(self, attn, x, position, inv_freq):
        """Add the compressed key (and indexer key) of every row whose group this token completes."""
        from .modeling import _rope_cos_sin, apply_rotary

        layer, ratio = attn.layer_idx, attn.compress_ratio
        group = position // ratio
        done = None
        if ratio == 1:
            latent = attn.compressor(x)
        else:
            if ratio != 2:
                raise NotImplementedError(
                    f"Unsloth: DeepSeek-V4.1 cache at compress ratio {ratio}."
                )
            latent = attn.compressor(torch.cat([self.pending[layer].to(x), x], dim = 1))
            done = (position % 2 == 1)[:, 0]
            self.pending[layer].copy_(x)
        # group j sits at position j * ratio (model.py:733)
        cos, sin = _rope_cos_sin(group * ratio, inv_freq)
        self.compressed[layer].write(group[:, 0], apply_rotary(latent, cos, sin)[:, 0], done)
        if layer in self.index_keys:
            indexer = attn.indexer
            wide = indexer.k_proj.weight.element_size() >= 2
            k = indexer.k_norm(
                indexer.k_proj(latent.to(indexer.k_proj.weight.dtype) if wide else latent)
            )
            self.index_keys[layer].write(group[:, 0], apply_rotary(k, cos, sin)[:, 0], done)

    def _select(self, attn, x, qr, position, cos, sin):
        """[b, k] columns of the compressed keys the indexer picks for the new token, -1 for none."""
        from .modeling import apply_rotary

        indexer, step = attn.indexer, self.step
        if indexer.owns_k:
            step["index_source"] = attn.layer_idx
        lens = (position + 1) // attn.compress_ratio  # [b, 1] visible groups
        # The host's bound on the visible groups; recorded steps need one width for the whole call.
        width = (self.columns + 1) // attn.compress_ratio
        if self.recorder.asked and self.recorder.refused is None:
            width = self.index_keys[step["index_source"]].data.shape[1]
        if width == 0:
            return position.new_empty(x.shape[0], 0)
        keys = self.index_keys[step["index_source"]].data[:, :width].to(x.device)
        q = indexer.q_b_proj(qr).unflatten(-1, (indexer.n_heads, indexer.head_dim))
        q = apply_rotary(q, cos, sin)
        weights = indexer.weights_proj(x).float() * (indexer.softmax_scale * indexer.n_heads**-0.5)
        score = torch.einsum("bshd,btd->bsht", q.float(), keys.float())
        score = (score.relu() * weights.unsqueeze(-1)).sum(dim = 2)[:, 0]  # [b, t]
        score = score.masked_fill(
            torch.arange(width, device = x.device) >= lens, float("-inf")
        ).unsqueeze(0)
        # The batch stands where the helpers expect query rows: each row has its own number of visible groups.
        if indexer.is_candidate_source:
            step["candidates"] = select_candidate_blocks(
                score, lens, indexer.candidate_topk_blocks, indexer.candidate_block_size
            )
        elif indexer.uses_candidates and step.get("candidates") is not None:
            score = score.masked_fill(~step["candidates"].to(x.device), float("-inf"))
        picks = lowest_index_topk(score, min(indexer.index_topk, width), lens)[0]
        return torch.where(picks < lens, picks, -1)
