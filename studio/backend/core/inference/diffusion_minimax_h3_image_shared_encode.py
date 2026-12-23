# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image: one pass over the text encoder reads the prompts of every request that waits.

The 27 GB encoder does not stay on a consumer card, and on a PC with little RAM not in RAM either, so each new prompt
copies (or reads from disk) all of it: most of the time of a prompt encode, and on a 16 GB card with 30 GB of RAM most
of the picture. While a prompt is encoded, each decoder layer also runs the other known prompts before its weights
leave: the other prompts of this call, then those of the requests behind it in the line. Their embeddings go to the
prompt cache, where their own render finds them. Every prompt runs as its own batch-1 call with its own inputs, so its
embeddings are the ones its own encode computes. Text-only requests; ``UNSLOTH_H3_IMAGE_SHARED_ENCODE=0`` turns it off.
"""

from __future__ import annotations

import functools
import os
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

from loggers import get_logger

logger = get_logger(__name__)

ENV = "UNSLOTH_H3_IMAGE_SHARED_ENCODE"
# Bounds what the request being rendered computes for the others before its own first step.
MAX_PROMPTS = 7
MAX_TOKENS = 2048
ENCODER_LAYERS = 50
CALL_PROMPTS_ATTR = "_unsloth_h3_call_prompts"

# Cancel event of a request that waits for the slot -> its prompts, in arrival order.
_WAITING: "dict[threading.Event, tuple]" = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in ("0", "off", "false", "no")


@contextmanager
def waiting(cancel: threading.Event, prompts: Sequence[Any]) -> Iterator[None]:
    """Around the wait for the slot of a text-only request, which calls ``withdraw`` once it has it."""
    announce(cancel, prompts)
    try:
        yield
    finally:
        withdraw(cancel)


def forgets_call_prompts(call: Callable) -> Callable:
    """The pipe outlives the call: it must not keep the call's prompts."""

    @functools.wraps(call)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return call(self, *args, **kwargs)
        finally:
            self.__dict__.pop(CALL_PROMPTS_ATTR, None)

    return wrapped


def announce(cancel: threading.Event, prompts: Sequence[Any]) -> None:
    texts = tuple(p for p in prompts if isinstance(p, str) and p)
    if texts and enabled():
        with _LOCK:
            _WAITING[cancel] = texts


def withdraw(cancel: threading.Event) -> None:
    with _LOCK:
        _WAITING.pop(cancel, None)


def _waiting_prompts() -> list:
    with _LOCK:
        entries = list(_WAITING.items())
    return [text for cancel, texts in entries if not cancel.is_set() for text in texts]


def encoder_moves(pipe: Any) -> bool:
    """Whether an encode copies encoder weights to the card: nothing to share where every layer stays on it."""
    plan = getattr(pipe, "_unsloth_h3_plan", None)
    if getattr(pipe, "_unsloth_h3_te_loader", None) is not None:
        layers = int(getattr(plan, "te_resident_layers", 0) or 0)
        # kept whole on a second card: only its first prompt moves it
        return getattr(pipe, "_unsloth_h3_te_kept", None) is None or layers < ENCODER_LAYERS
    if getattr(plan, "placement", None) == "sequential":
        return True
    return any(
        getattr(s, "_unsloth_role", None) == "text_encoder"
        and int(getattr(s, "streamed", 0) or 0) > 0
        for s in getattr(pipe, "_unsloth_h3_streamers", None) or ()
    )


class _Peer:
    def __init__(self, prompt: str, ids: list) -> None:
        self.prompt = prompt
        self.ids = ids
        self.hidden: Any = None
        self.args: tuple = ()
        self.kwargs: dict = {}


class SharedEncode:
    """The prompts read beside one encode of ``prompt``. Built before the encoder is loaded, filled once it is: on a PC
    that reads it from disk, a user whose picture just finished is back in the line by then."""

    def __init__(self, pipe: Any, prompt: str) -> None:
        from .diffusion_batch_idle_race import racing
        from .diffusion_prompt_cache import fresh_only

        self.peers: list = []
        self.dropped = False  # this prompt's own encode failed while others were read beside it
        self._pipe = pipe
        self._encode = getattr(pipe, "encode_prompt", None)
        is_cached = getattr(self._encode, "is_cached", None)
        self._on = (
            enabled()
            and callable(is_cached)
            and not fresh_only()
            and not racing()
            and encoder_moves(pipe)
        )
        # Asked now: the cache key names a loaded encoder.
        self._skip = {prompt}
        if self._on:
            self._skip.update(text for text in self._known() if is_cached(text, []))

    def _known(self) -> list:
        return [*self._pipe.__dict__.get(CALL_PROMPTS_ATTR, ()), *_waiting_prompts()]

    def _collect(self) -> None:
        tokens = 0
        for text in self._known() if self._on else ():
            if not text or text in self._skip:
                continue
            self._skip.add(text)
            ids = self._pipe.tokenizer(text, add_special_tokens = False)["input_ids"]
            if not ids or tokens + len(ids) > MAX_TOKENS:
                continue
            tokens += len(ids)
            self.peers.append(_Peer(text, ids))
            if len(self.peers) >= MAX_PROMPTS:
                return

    def _give_up(self, exc: BaseException) -> None:
        self.peers.clear()
        logger.warning(
            "diffusion.minimax_h3_image: waiting prompts are encoded one by one (%s)",
            type(exc).__name__,  # the message could quote another user's prompt
        )

    @contextmanager
    def beside(self, encoder: Any, processor: Any, layer: int, device: Any) -> Iterator[None]:
        """Each of the first ``layer`` decoder layers of the encode inside also runs the peers, on the same upload."""
        layers = getattr(getattr(encoder.model, "language_model", None), "layers", None)
        try:
            if layers is not None and len(layers) >= layer:
                self._collect()
            for peer in self.peers:
                peer.args, peer.kwargs = _first_layer_inputs(
                    encoder, processor, layers, peer.ids, layer, device
                )
                peer.hidden, peer.args = peer.args[0], peer.args[1:]
        except Exception as exc:  # noqa: BLE001 - the prompt of this render still encodes
            self._give_up(exc)
        # First, so the layer's weights are still there: the streamers release them in a later hook. The layer's
        # forward is called without its hooks, which would copy the weights again.
        handles = [
            module.register_forward_hook(self._run_layer, prepend = True)
            for module in (list(layers)[:layer] if self.peers else ())
        ]
        try:
            yield
        except BaseException:
            # Stopped, or out of memory: this prompt alone from here.
            self.dropped, self._on = bool(self.peers), False
            self.peers.clear()
            raise
        finally:
            for handle in handles:
                handle.remove()

    def _run_layer(self, module: Any, _args: Any, _output: Any) -> None:
        try:
            for peer in self.peers:
                out = module.forward(peer.hidden, *peer.args, **peer.kwargs)
                peer.hidden = out[0] if isinstance(out, (tuple, list)) else out
        except Exception as exc:  # noqa: BLE001 - out of memory for the others: this render goes on
            self._give_up(exc)

    def store(self, device: Any) -> None:
        """Embeddings to the prompt cache on the denoiser's ``device``, once the encoder left."""
        import torch

        from .diffusion_minimax_h3_image import H3_IMAGE_TEXT_TAG

        put = getattr(self._encode, "store", None)
        if not self.peers or not callable(put):
            return
        wanted, stored = set(self._known()), 0  # not of a request that was stopped meanwhile
        try:
            for peer in self.peers:
                if peer.prompt in wanted:
                    tags = torch.full((len(peer.ids),), H3_IMAGE_TEXT_TAG, dtype = torch.long)
                    stored += bool(put((peer.hidden.to(device), tags), peer.prompt, []))
        except Exception as exc:  # noqa: BLE001 - a full denoiser card: this render goes on
            self._give_up(exc)
        if stored:
            logger.info(
                "diffusion.minimax_h3_image: %d waiting prompt(s) encoded in the same pass", stored
            )
        self.peers.clear()


class _FirstLayer(Exception):
    """Carries a prompt's inputs of the first decoder layer out of the encoder's forward."""

    def __init__(self, args: tuple, kwargs: dict) -> None:
        super().__init__("first decoder layer reached")
        self.inputs = (args, kwargs)


def _first_layer_inputs(
    encoder: Any, processor: Any, layers: Any, ids: list, layer: int, device: Any
) -> tuple:
    """``(args, kwargs)`` the encoder calls its first decoder layer with; every later layer gets the same but for the
    hidden states (text only). A stand-in takes the layer's place, so no weights move."""
    import torch

    from .diffusion_minimax_h3_image import qwen3vl_hidden_state

    first = layers[0]

    class _StandIn(torch.nn.Module):
        def __getattr__(self, name: str) -> Any:
            return getattr(first, name)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise _FirstLayer(args, kwargs)

    layers._modules["0"] = _StandIn()
    try:
        qwen3vl_hidden_state(encoder, processor, ids, {}, layer = layer, device = device)
    except _FirstLayer as reached:
        return reached.inputs
    finally:
        layers._modules["0"] = first
    raise RuntimeError("the encoder never ran its first decoder layer")
