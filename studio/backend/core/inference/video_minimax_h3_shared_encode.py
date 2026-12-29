# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video: one pass over the streamed text encoder also reads the prompts of the clips that wait in the queue.

Each new prompt copies (or reads from disk) the whole 27 GB encoder. Here a decoder layer stays on the card until the
waiting prompts ran through it too, each as its own batch-1 call, so their embeddings are those of their own encode; the
prompt cache keeps them for their own clip. ``UNSLOTH_H3_VIDEO_SHARED_ENCODE=0`` turns it off.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

from loggers import get_logger

from .diffusion_minimax_h3_image_shared_encode import (
    MAX_PROMPTS,
    MAX_TOKENS,
    SharedEncode,
    _Peer,
)

logger = get_logger(__name__)

ENV = "UNSLOTH_H3_VIDEO_SHARED_ENCODE"

# The video queue's waiting text-only prompts for the loaded model, next first.
_queued: Callable[[], Sequence[str]] = tuple


def read_queue(prompts: Callable[[], Sequence[str]]) -> None:
    """``prompts`` is called on the render's thread."""
    global _queued
    _queued = prompts


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def encode_beside_queue(
    run: Callable[[], Any],
    arguments: dict,
    tokenizer: Any,
    known: Callable[[list], bool],
    put: Callable[[list, Any], bool],
) -> Any:
    """``run()``, the encode diffusers called with ``arguments``. The queued prompts' token ids and embeddings go to
    ``put`` unless ``known``."""
    import torch

    encoder = arguments["text_encoder"]
    language = getattr(getattr(encoder, "model", None), "language_model", None)
    layers = getattr(language, "layers", None)
    # Kept on the card, or moved another way: nothing is copied per prompt that could be shared.
    # Only the layers count: the vision tower streams even where every layer is resident.
    if tokenizer is None or not enabled() or layers is None or not _streamed_groups(layers):
        return run()
    together = _QueuedPrompts(tokenizer, known)
    device = arguments["device"]
    try:
        with together.beside(
            encoder, arguments["processor"], arguments["text_encoder_layer"], device
        ):
            embeds = run()
    except torch.OutOfMemoryError:
        if not together.dropped:
            raise
        # leave the handler first: its traceback holds the failed encode's tensors
    else:
        together.keep(device, arguments["dtype"], put)
        return embeds
    from utils.hardware import clear_gpu_cache

    from .video_minimax_h3_te import settle_h3_te_offload

    settle_h3_te_offload(encoder, logger = logger)
    clear_gpu_cache()
    return run()


def _streamed_groups(module: Any) -> list:
    """The offload groups under ``module`` that leave the card after each use."""
    from .diffusion_memory import _offload_groups
    from .video_minimax_h3_te import _TE_DEVICE_ATTR

    return [g for g in _offload_groups(module) if not g.__dict__.get(_TE_DEVICE_ATTR)]


def _trace(encoder: Any) -> list:
    """The execution order diffusers records in the encoder's first forward, to prefetch by from then on."""
    registry = getattr(encoder.model, "_diffusers_hook", None)
    lazy = getattr(registry, "hooks", {}).get("lazy_prefetch_group_offloading")
    return lazy.execution_order if lazy is not None else []


class _HeldLayer:
    """A decoder layer whose streamed weights stay on the card after their first use, until ``release``."""

    def __init__(self, layer: Any) -> None:
        from .video_minimax_h3_te import _te_noop
        self._saved = []
        for group in _streamed_groups(layer):
            own = {k: group.__dict__[k] for k in ("onload_", "offload_") if k in group.__dict__}
            self._saved.append((group, own))
            group.onload_ = self._once(group)
            group.offload_ = _te_noop

    @staticmethod
    def _once(group: Any) -> Callable[[], None]:
        from .video_minimax_h3_te import _te_resident_onload

        upload = group.onload_

        def onload_() -> None:
            upload()
            group.onload_ = _te_resident_onload(group)

        return onload_

    def release(self) -> None:
        saved, self._saved = self._saved, []
        for group, own in saved:
            for name in ("onload_", "offload_"):
                group.__dict__.pop(name, None)
            group.__dict__.update(own)
        for group, _own in saved:
            group.offload_()


class _QueuedPrompts(SharedEncode):
    """The waiting prompts read beside one encode. ``known(ids)``: in the prompt cache already, or this encode's own."""

    def __init__(self, tokenizer: Any, known: Callable[[list], bool]) -> None:
        self.peers: list = []
        self.dropped = False
        self._tokenizer = tokenizer
        self._known_ids = known
        self._held: Any = None
        self._order: list = []

    def _collect(self) -> None:
        tokens, seen = 0, set()
        for text in _queued():
            if not text or text in seen:
                continue
            seen.add(text)
            ids = self._tokenizer(text, add_special_tokens = False)["input_ids"]
            if not ids or tokens + len(ids) > MAX_TOKENS or self._known_ids(ids):
                continue
            tokens += len(ids)
            self.peers.append(_Peer(text, ids))
            if len(self.peers) >= MAX_PROMPTS:
                return

    def _give_up(self, exc: BaseException) -> None:
        self.peers.clear()
        logger.warning(
            "video.h3_shared_encode: the queued prompts are encoded one by one (%s)",
            type(exc).__name__,  # the message could quote another user's prompt
        )

    def _hold(self, layer: Any, _args: Any) -> None:
        if self.peers:
            self._held = _HeldLayer(layer)

    def _release(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            held.release()

    def _run_layer(self, module: Any, args: Any, output: Any) -> None:
        ran = len(self._order)
        try:
            super()._run_layer(module, args, output)
        finally:
            del self._order[ran:]
            self._release()

    @contextmanager
    def beside(self, encoder: Any, processor: Any, layer: int, device: Any) -> Iterator[None]:
        self._order = _trace(encoder)
        ran = len(self._order)
        handles: list = []
        with super().beside(encoder, processor, layer, device):
            del self._order[ran:]
            try:
                if self.peers:
                    for module in list(encoder.model.language_model.layers)[:layer]:
                        handles.append(module.register_forward_pre_hook(self._hold))
                yield
            finally:
                for handle in handles:
                    handle.remove()
                self._release()

    def keep(self, device: Any, dtype: Any, put: Callable[[list, Any], bool]) -> None:
        """The embeddings to the prompt cache; not those of a clip that was removed meanwhile."""
        stored = 0
        try:
            wanted = set(_queued()) if self.peers else ()
            for peer in self.peers:
                if peer.prompt in wanted:
                    stored += bool(put(peer.ids, peer.hidden.to(device = device, dtype = dtype)))
        except Exception as exc:  # noqa: BLE001 - this clip goes on
            self._give_up(exc)
        if stored:
            logger.info(
                "video.h3_shared_encode: %d queued prompt(s) encoded in the same pass", stored
            )
        self.peers.clear()
