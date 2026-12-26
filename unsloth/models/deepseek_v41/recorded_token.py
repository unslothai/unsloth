# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One new token of the cached DeepSeek-V4.1 as a recorded CUDA graph; the first replay is checked bit for bit."""

import collections
import contextlib
import os

import torch

__all__ = ["TokenRecorder", "STATS"]

STATS = {"recorded": 0, "replayed": 0, "refused": collections.Counter()}
# The first new token also records, the second runs both ways: fewer tokens gain nothing.
MIN_TOKENS_LEFT = 6
MAX_ROWS = 64
_FREE_BYTES = 256 * 1024 * 1024


def _graph_scopes():
    """unsloth_zoo then picks kernels that read nothing back on the host."""
    try:
        from unsloth_zoo.decode_graph_state import graph_decode_step, graph_generate
    except Exception:
        return ()
    return graph_generate(), graph_decode_step()


@contextlib.contextmanager
def _graph_kernels():
    with contextlib.ExitStack() as stack:
        for scope in _graph_scopes():
            stack.enter_context(scope)
        yield


def _on_a_card(x):
    # A replay on ROCm is not verified for these kernels.
    return x.device.type == "cuda" and torch.version.hip is None


def _card(x):
    return x.device.index


def _room(device):
    from .. import _decode_graphs
    return _decode_graphs._free_bytes(device) >= _FREE_BYTES


def _reason_not_to(model, x, cache):
    from .. import _decode_graphs as graphs

    if os.environ.get("UNSLOTH_DSV41_RECORD_TOKENS", "1") == "0":
        return "switched off"
    if os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS", "") == "0" or getattr(graphs._TLS, "eager", 0):
        return "decode graphs off"
    if not _on_a_card(x):
        return "not an NVIDIA card"
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return "gradients or torch.compile"
    if x.shape[0] > MAX_ROWS:
        return "too many rows"
    if cache.limit is None or cache.limit - cache.columns < MIN_TOKENS_LEFT:
        return "short answer"
    if not cache.on_device(x.device):
        return "cache on several devices"
    if any(p.device != x.device for layer in model.layers for p in layer.parameters()):
        return "weights off the card"
    # A recorded all_to_all runs on this rank only, so the other ranks would wait for it.
    if any(hasattr(p, "_unsloth_ep") for layer in model.layers for p in layer.parameters()):
        return "expert parallel"
    if any(hasattr(m, "_hf_hook") for layer in model.layers for m in layer.modules()):
        return "accelerate hooks"
    if any(getattr(m, "_unsloth_block_swap", None) is not None for m in (model, model.layers)):
        return "offloaded layers"
    if not _room(x.device):
        return "low free memory"
    return None


class TokenRecorder:
    def __init__(self):
        self.graph = None
        self.inputs = ()
        self.output = None
        self.checked = False
        self.refused = None
        self.asked = False
        self.stream = None

    def drop(self, reason):
        self.graph, self.inputs, self.output, self.stream = None, (), None, None
        if self.refused is None:
            self.refused = reason
            STATS["refused"][reason] += 1

    def _fill(self, tensors):
        for buffer, tensor in zip(self.inputs, tensors):
            buffer.copy_(tensor)

    def run(self, model, cache, step, x, rows):
        """rows maps an n-gram layer to its table rows."""
        if self.refused is not None:
            return step(x, rows)
        if not self.asked:
            self.asked = True
            reason = _reason_not_to(model, x, cache)
            if reason is not None:
                self.drop(reason)
                return step(x, rows)
        from .. import _generic_decode_graphs as generic

        backend, card = generic._BACKEND, _card(x)
        if card is not None and card != backend.current_device():
            # A recording on another card runs the step a second time instead, which corrupts the cache.
            with backend.device(card):
                return self.run(model, cache, step, x, rows)
        names = sorted(rows)
        tensors = [x, *(rows[name] for name in names)]
        if any(t.device != x.device for t in tensors):
            self.drop("n-gram rows off the card")
            return step(x, rows)
        with _graph_kernels():
            if self.graph is None:
                return self._record(cache, step, names, tensors)
            if [(t.shape, t.dtype) for t in tensors] != [(t.shape, t.dtype) for t in self.inputs]:
                self.drop("the inputs changed")
                return step(x, rows)
            self._fill(tensors)
            if not self.checked:
                return self._check(cache, step, x, rows)
            self.graph.replay()
        STATS["replayed"] += 1
        return self.output.clone()

    def _record(self, cache, step, names, tensors):
        from .. import _generic_decode_graphs as generic

        backend = generic._BACKEND
        self.inputs = [t.clone() for t in tensors]
        call = lambda: step(self.inputs[0], dict(zip(names, self.inputs[1:])))
        before = backend.current_stream()
        stream = self.stream = backend.new_stream()
        stream.wait_stream(before)
        try:
            with backend.stream(stream):
                # The usual step, on the recording's stream: its workspaces exist before the recording.
                output = call()
                stream.synchronize()
                try:
                    self.graph, self.output = backend.record(backend.pool(), call, cache)
                    STATS["recorded"] += 1
                except Exception as error:
                    failed = f"{type(error).__name__}: {' '.join(str(error).split())[:160]}"
                else:
                    failed = None
        finally:
            before.wait_stream(stream)
        if failed is not None:
            generic._reset_rng_capture((backend.current_device(),))
            self.drop(failed)
        return output

    def _check(self, cache, step, x, rows):
        saved = cache.states_a_step_reads_and_writes()
        self.graph.replay()
        replayed = self.output.clone()
        for live, copy in saved:
            live.copy_(copy)
        usual = step(x, rows)
        if torch.equal(replayed, usual):
            self.checked = True
            STATS["replayed"] += 1
        else:
            self.drop("the replay differs from the usual step")
        return usual
