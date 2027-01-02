# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs text that several multiple-choice rows share, like few-shot examples, only once."""

import copy

_PASS_COST = 1024  # about what one more forward pass costs, in tokens
_CACHE_TOKENS = 16384  # about the most shared tokens in memory at once
# bfloat16 rounding moves logits by 0.02 of their spread, an ignored cache by 0.3 or more
_MAX_DRIFT = 0.05


class _CannotShare(ValueError):
    """A reason for falling back that is safe to show in the CLI."""


def share_prompts(HFLM):
    class _SharedPromptLM(HFLM):
        _share_prompts = True
        _on_sharing_fallback = None

        def _loglikelihood_tokens(
            self,
            requests,
            disable_tqdm = False,
            override_bs = None,
        ):
            # perplexity tasks set override_bs; lm-eval 0.4.4 has no .backend
            causal = getattr(self, "backend", None) == "causal"
            if self._share_prompts and causal and override_bs is None:
                try:
                    return _score(self, requests)
                except Exception as error:
                    # not every model can continue from a cache
                    self._share_prompts = False
                    if self._on_sharing_fallback is not None:
                        # Model errors can include input text.
                        reason = (
                            str(error) if isinstance(error, _CannotShare) else type(error).__name__
                        )
                        self._on_sharing_fallback(reason)
            return super()._loglikelihood_tokens(
                requests, disable_tqdm = disable_tqdm, override_bs = override_bs
            )

    return _SharedPromptLM


def _score(lm, requests):
    import torch
    from accelerate.utils.memory import clear_device_cache, should_reduce_batch_size

    rows = {}  # text: [(request, continuation)]
    for i, (_, context, continuation) in enumerate(requests):
        assert 0 < len(continuation) <= lm.max_length
        # like lm-eval: cut from the left, the last token is only predicted
        text = tuple((context + continuation)[-(lm.max_length + 1) :][:-1])
        rows.setdefault(text, []).append((i, continuation))

    answers = [None] * len(requests)
    auto = lm.batch_size == "auto"
    batches = _plan(rows, lm.max_batch_size if auto else lm.batch_size)[::-1]
    most_tokens = len(rows) * lm.max_length
    starts, cache, checked = {}, {}, set()
    with torch.no_grad():
        while batches:
            shared, batch = batches.pop()
            longest = max(map(len, batch))
            fits = max(1, most_tokens // longest)
            if len(batch) > fits:
                batches.append((shared, batch[fits:]))
                batch = batch[:fits]
            # LongRoPE changes at 4096 tokens
            kind = (shared > 0, shared // 4096, longest // 4096)
            try:
                if not all(text[:shared] in starts for text in batch):
                    starts, cache = {}, {}  # frees the last cache first
                    starts, cache = _read(lm, {text[:shared]: None for text in batch})
                scores = _score_batch(lm, rows, batch, shared, starts, cache, kind not in checked)
            except RuntimeError as error:
                if not auto or len(batch) == 1 or not should_reduce_batch_size(error):
                    raise
                scores = None
            if scores is None:
                # the except block keeps the failed batch in memory
                starts, cache = {}, {}
                clear_device_cache(garbage_collection = True)
                batches.append((shared, batch))
                most_tokens = len(batch) * longest // 2
                continue
            checked.add(kind)
            for i, score in scores:
                answers[i] = score
    return answers


def _scored(pairs):
    return max(len(continuation) for _, continuation in pairs)


def _padded_tokens(texts, shared):
    return len(texts) * (max(map(len, texts)) - shared)


def _plan(rows, most_rows):
    """Batches (tokens from the cache, texts)."""
    texts = sorted(rows)
    links = []
    for a, b in zip(texts, texts[1:]):
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        # one more than is scored stays: Unsloth reads a single token as generation
        free = min(len(text) - _scored(rows[text]) - 1 for text in (a, b))
        links.append(max(0, min(same, free)))

    batches = []  # (shared, texts, rows that reuse a start)
    for shared, first, end in sorted(_groups(links), reverse = True):
        group = sorted(texts[first:end], key = len, reverse = True)
        if batches:
            # groups that share about as much fill a batch together
            length, others, saved = batches[-1]
            both = others + group
            extra = _padded_tokens(both, shared)
            extra -= _padded_tokens(others, length) + _padded_tokens(group, shared)
            small = (len(others) - saved) * length < _CACHE_TOKENS and len(both) <= most_rows
            if small and extra <= _PASS_COST:
                batches[-1] = (shared, both, saved + len(group) - 1)
                continue
        for i in range(0, len(group), most_rows):
            batches.append((shared, group[i : i + most_rows], len(group) - 1))
    batches = [(shared, texts) for shared, texts, saved in batches if shared * saved > _PASS_COST]

    planned = {text for _, texts in batches for text in texts}
    alone = sorted((text for text in rows if text not in planned), key = len, reverse = True)
    return [(0, alone[i : i + most_rows]) for i in range(0, len(alone), most_rows)] + batches


def _groups(links):
    """Groups (shared, first, end) that save the most. Rows i and i + 1 can share links[i] tokens."""
    runs = []  # (link, first, saved, groups), with rising links
    for i, link in enumerate([*links, 0]):
        first, saved, groups = i, 0, []
        while runs and runs[-1][0] >= link:
            shared, first, saved_before, groups_before = runs.pop()
            saved, groups = saved_before + saved, groups_before + groups
            if (i - first) * shared > saved:
                saved, groups = (i - first) * shared, [(shared, first, i + 1)]
        runs.append((link, first, saved, groups))
    return runs[0][3]


def _read(lm, starts):
    import torch

    if () in starts:
        return {(): 0}, {}
    ids = torch.tensor(list(starts), device = lm.device)
    output = lm.model(ids, use_cache = True, logits_to_keep = 1)
    # transformers 5.24 renamed past_key_values to cache
    name = "cache" if getattr(output, "cache", None) is not None else "past_key_values"
    return {start: i for i, start in enumerate(starts)}, {name: getattr(output, name)}


class _Rows:
    """Rows of the tuple cache of Unsloth's fast models, copied one layer at a time."""

    def __init__(self, layers, places):
        self.layers, self.places = layers, places

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, layer):
        return tuple(x[self.places.to(x.device)] for x in self.layers[layer])


def _select(cache, places):
    if isinstance(cache, (tuple, list)):
        return _Rows(cache, places)
    cache = copy.deepcopy(cache)  # transformers appends to the cache it is given
    cache.reorder_cache(places)
    return cache


def _score_batch(lm, rows, batch, shared, starts, cache, check):
    import torch

    batch = sorted(batch, key = len, reverse = True)
    places = set()  # only the scored positions get logits
    for text in batch:
        places.update(range(len(text) - _scored(rows[text]), len(text)))
    if check and shared:
        # what follows the shared text directly depends on it the most
        places.update(range(shared, min(shared + 3, len(batch[0]))))
    places = sorted(places)
    if check:
        # counted from the end, as adapters can add virtual tokens
        whole = lm._model_call(torch.tensor([batch[0]], device = lm.device))[0]
        whole = whole[[place - len(batch[0]) for place in places[:3]]].float()

    ids = torch.zeros((len(batch), len(batch[0]) - shared), dtype = torch.long)
    for r, text in enumerate(batch):
        ids[r, : len(text) - shared] = torch.tensor(text[shared:])
    own = torch.tensor([starts[text[:shared]] for text in batch])
    logits = lm.model(
        ids.to(lm.device),
        use_cache = False,
        logits_to_keep = torch.tensor(places) - shared,
        **{name: _select(value, own) for name, value in cache.items()},
    ).logits
    if logits.shape[:2] != (len(batch), len(places)):
        raise _CannotShare("unexpected logits shape")
    if check:
        # the median: bfloat16 can round one place badly
        drift = ((logits[0, :3].float() - whole).std(-1) / whole.std(-1)).median().item()
        if not drift <= _MAX_DRIFT:
            raise _CannotShare(f"logit drift {drift:.1%}, limit {_MAX_DRIFT:.0%}")

    scores = []
    for r, text in enumerate(batch):
        end = places.index(len(text) - 1) + 1
        for i, continuation in rows[text]:
            tokens = torch.tensor(continuation, device = logits.device)
            logprobs = logits[r, end - len(tokens) : end].log_softmax(-1)
            total = logprobs.gather(1, tokens[:, None]).sum().item()
            scores.append((i, (total, bool((logprobs.argmax(-1) == tokens).all()))))
    return scores
