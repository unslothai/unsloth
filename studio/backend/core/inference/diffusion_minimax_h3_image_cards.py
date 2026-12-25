# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image on two cards when host RAM cannot hold the int8 text encoder beside the DiT.

One card rebuilds the encoder from its file and rereads most of it from disk for every new prompt. With a second card
the encoder is loaded once (at the first prompt, as before) and stays: as many layers as fit live on the second card,
the rest stream to it from host copies, made while the first image is denoised (:class:`EncoderFill`). The first card
gets the encoder's room back for DiT blocks, so fewer of them take host RAM."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import types
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

ENCODER_CARD_ENV = "UNSLOTH_H3_IMAGE_ENCODER_CARD"
# CUDA context, a prompt's activations and the kernels' workspaces on the second card.
CARD_WORKING_GB = 1.2
# Fewer resident layers than this leave nearly the whole encoder to the page cache.
MIN_CARD_LAYERS = 6
# Host RAM (4 GiB) the layer copies leave free: a reference picture, the decode, other programs. A host that cannot
# keep it free even without them keeps the one-card path.
HOST_FLOOR_GB = 4.3
# Mapped layers read from disk ahead of the one being copied (about 0.5 GB each).
READ_AHEAD_LAYERS = 3
# Layers handed back to the file mapping when an encode runs out of memory on the second card.
OOM_STEP_LAYERS = 5


def enabled() -> bool:
    return (os.environ.get(ENCODER_CARD_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def encoder_card(device: Any) -> tuple[Optional[int], float, str]:
    """(ordinal, GB the encoder may use there, why) of the second card this load may put its encoder on. Automatic
    takes idle cards only; a card the user picked is taken as it is. ROCm keeps one card (not measured)."""
    if not enabled():
        return None, 0.0, f"{ENCODER_CARD_ENV}=0"
    from . import diffusion_multigpu as mg

    selection = mg.current_selection()
    if selection is None:
        return None, 0.0, "one card selected"
    if getattr(device, "type", None) != "cuda" or mg._rocm_torch():
        return None, 0.0, "not an NVIDIA card"
    if device.index is not None and int(device.index) != int(selection.primary):
        return None, 0.0, "the load runs on another card than the selection's first"
    probes = mg.probe_devices((selection.primary, *selection.secondaries))
    best: tuple[int, int] = (0, -1)
    why = []
    for ordinal in selection.secondaries:
        probe = probes.get(ordinal)
        if probe is None or probe.free_mib is None:
            why.append(f"cuda:{ordinal} unreadable")
        elif mg.secondary_below_primary(ordinal):
            why.append(f"cuda:{ordinal} is an older generation")
        elif selection.automatic and not mg._idle_card(probe):
            why.append(f"cuda:{ordinal} busy")
        else:
            best = max(best, (int(mg.encoder_card_limit_mib(ordinal) or 0), int(ordinal)))
    if best[1] < 0:
        return None, 0.0, "; ".join(why) or "no other card"
    return best[1], best[0] * 2**20 / 1e9, "free"


def plan_with_encoder_card(plan: Any, te_gb: float, plan_args: dict, device: Any) -> Any:
    """``plan`` with the encoder kept on a second card, or ``plan`` itself. Only a plan that rereads the mapped int8
    encoder per prompt changes: with enough host RAM the kept encoder already streams from pinned memory."""
    from . import diffusion_minimax_h3_image as h3i

    if plan.te_kept_on_host or not plan.te_mapped or plan_args.get("forced"):
        return plan
    ordinal, room, why = encoder_card(device)
    if ordinal is None:
        logger.info("diffusion.minimax_h3_image: text encoder stays on one card (%s)", why)
        return plan
    try:
        two = h3i.plan_placement(te_gb = te_gb, **dict(plan_args, te_card_gb = room))
    except RuntimeError as exc:
        logger.info("diffusion.minimax_h3_image: no two-card plan (%s)", exc)
        return plan
    # ``host_need_gb`` counts this plan's DiT blocks and dense encoder pieces, plus 4 GB
    left = None if two.host_gb is None else two.host_gb - (two.host_need_gb - 4.0)
    if left is not None and left < HOST_FLOOR_GB:
        logger.info(
            "diffusion.minimax_h3_image: text encoder stays on one card (%.1f GB of system memory would be left)",
            left,
        )
        return plan
    layers = int(two.te_resident_layers or 0)
    if layers < MIN_CARD_LAYERS or (
        two.placement == h3i.PLACE_STREAM
        and int(two.dit_resident_blocks or 0) < int(plan.dit_resident_blocks or 0)
    ):
        logger.info(
            "diffusion.minimax_h3_image: text encoder stays on one card (cuda:%d holds %d of its layers)",
            ordinal,
            layers,
        )
        return plan
    two.te_card = ordinal
    two.reasons = list(two.reasons) + [f"text encoder on cuda:{ordinal}, kept between prompts"]
    return two


def split_card(plan: Any) -> tuple[Optional[int], str]:
    """(ordinal, why) of the card a streamed DiT may share its steps with: the same model as the first card (same
    kernels, neither waits for the other) and idle under Automatic. The encoder's card when it has one."""
    from . import diffusion_minimax_h3_image_split as split
    from . import diffusion_multigpu as mg

    if not split.enabled():
        return None, f"{split.SPLIT_ENV}=0"
    selection = mg.current_selection()
    if selection is None:
        return None, "one card selected"
    if mg._rocm_torch():
        return None, "not an NVIDIA card"
    if plan.te_card is not None:
        if plan.te_card not in mg.same_model_secondaries(selection):
            return None, f"cuda:{plan.te_card} is another card model"
        return int(plan.te_card), "beside the text encoder"
    need = split.SHELLS * float(plan.block_gb or 0.5) * 1e9 + split.working_bytes(4200)
    return mg._replica_card(selection, int(need / 2**20))


def host_copies(sizes: Any, available_gb: Optional[float]) -> int:
    """Leading layers that get host copies while ``HOST_FLOOR_GB`` stays free."""
    if available_gb is None:
        return 0
    room = int((float(available_gb) - HOST_FLOOR_GB) * 1e9)
    count = 0
    for size in sizes:
        room -= int(size)
        if room < 0:
            break
        count += 1
    return count


class ReadAhead:
    """Asks the disk for the next ``READ_AHEAD_LAYERS`` mapped layers while the current one is copied, so the first
    prompt does not wait for reads and copies in turn. Linux only; no effect on what is read."""

    def __init__(self, layers: Any) -> None:
        from . import diffusion_minimax_h3_image as h3i

        self._advise = _willneed() if sys.platform.startswith("linux") else None
        self._spans = [
            [(int(t.data_ptr()), int(t.numel()) * int(t.element_size())) for t in leaves]
            for leaves in (h3i._plain_cpu_leaves(layer) for layer in layers)
        ]
        self._moved = threading.Condition()
        self._at = 0
        self._stop = False
        self._reader: Optional[threading.Thread] = None
        if self._advise is not None:
            self._reader = threading.Thread(
                target = self._read, name = "h3-encoder-read-ahead", daemon = True
            )
            self._reader.start()

    def at(self, index: int) -> None:
        """Layer ``index`` is being used now."""
        with self._moved:
            self._at = max(self._at, int(index))
            self._moved.notify()

    def _read(self) -> None:
        for i, span in enumerate(self._spans):
            with self._moved:
                self._moved.wait_for(lambda: self._stop or i < self._at + READ_AHEAD_LAYERS)
                if self._stop:
                    return
            for start, size in span:
                self._advise(start, size)

    def close(self) -> None:
        with self._moved:
            self._stop = True
            self._moved.notify()
        if self._reader is not None:
            self._reader.join()
            self._reader = None


class EncoderFill:
    """The encoder on its second card, in two parts so that the first image after a load does not pay for the later
    ones: the first prompt streams the layers the card does not hold straight from their file, then ``start`` makes
    their host copies in the background while that image is denoised. The next prompt waits for them (``wait``)."""

    def __init__(
        self, pipe: Any, owner: Any, layers: Any, device: Any, resident: int, drop: Any
    ) -> None:
        from . import diffusion_minimax_h3_image as h3i

        self.pipe, self.owner, self.layers = pipe, owner, list(layers)
        self.device, self.resident, self.drop = device, int(resident), drop
        self.error: Optional[BaseException] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handles: list = []
        self._ahead = ReadAhead(self.layers)
        pipe._unsloth_h3_te_fill = self  # before the first copy: an error drops it with the encoder
        for i, layer in enumerate(self.layers[: self.resident]):
            h3i._check_te_stop()
            self._ahead.at(i)
            read = h3i._plain_cpu_leaves(layer)
            layer.to(device)
            # pages of a layer that now lives on the card would push out those the next prompt streams
            _drop_pages(drop, read)
        for i, layer in enumerate(self.layers[self.resident :], self.resident):
            self._handles.append(
                layer.register_forward_pre_hook(lambda *_a, _i = i: self._ahead.at(_i))
            )
        self._first = h3i.ModuleListStreamer(self.layers[self.resident :], device, 0)
        self._first._unsloth_role = "text_encoder"
        pipe._unsloth_h3_streamers.append(self._first)

    def start(self) -> None:
        """The first prompt is encoded: make the host copies beside the denoise."""
        if self._thread is not None:
            return
        import torch

        self._ahead.close()
        self._thread = threading.Thread(
            target = self._run,
            args = (torch.is_inference_mode_enabled(),),
            name = "h3-encoder-host-copies",
            daemon = True,
        )
        self._thread.start()

    def _run(self, inference: bool) -> None:
        import torch

        from . import diffusion_minimax_h3_image as h3i

        card = torch.device(self.device)
        try:
            # grad mode, current card and Stop belong to the thread: Stop of the image leaves the copies alone
            with (
                torch.inference_mode(inference),
                torch.no_grad(),
                torch.cuda.device(card) if card.type == "cuda" else contextlib.nullcontext(),
                h3i.deferred_te_stop_scope(self._cancel),
            ):
                self._unhook()
                self._first.remove()
                self._first._host.clear()
                self.pipe._unsloth_h3_streamers.remove(self._first)
                stream_encoder_layers(
                    self.pipe,
                    self.owner,
                    self.layers,
                    self.device,
                    self.resident,
                    self.drop,
                )
        except BaseException as exc:  # noqa: BLE001 - the next prompt reads the encoder again
            self.error = exc
            if not self._cancel.is_set():
                logger.warning(
                    "diffusion.minimax_h3_image: no host copies of the text encoder: %s", exc
                )

    def wait(self) -> bool:
        """True once the layers may run again; False when the copies failed and the encoder has to be read again.
        Raises when the waiting request is stopped (the copies go on)."""
        from . import diffusion_minimax_h3_image as h3i

        if self._thread is None:
            return True  # the first encode did not finish: its layers still stream from the file
        while self._thread.is_alive():
            h3i._check_te_stop()
            self._thread.join(0.1)
        return self.error is None

    def _unhook(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def close(self) -> None:
        """Before the encoder is dropped: nothing may touch its layers any more."""
        self._cancel.set()
        if self._thread is not None:
            self._thread.join()
        self._unhook()
        self._ahead.close()


def _drop_pages(drop: Any, read: Any) -> None:
    if drop is not None:
        drop(types.SimpleNamespace(parameters = lambda: read, buffers = lambda: ()))


def _willneed() -> Optional[Any]:
    import ctypes
    import mmap

    if not hasattr(mmap, "MADV_WILLNEED"):
        return None
    try:
        madvise = ctypes.CDLL(None, use_errno = True).madvise
    except (OSError, AttributeError):
        return None
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page = mmap.PAGESIZE

    def advise(start: int, size: int) -> None:
        low = start // page * page
        # a hint: a range that is not a file mapping any more is refused or ignored
        madvise(low, start + size - low, mmap.MADV_WILLNEED)

    return advise


def stream_encoder_layers(
    pipe: Any, owner: Any, layers: Any, device: Any, resident: int, drop: Any
) -> Any:
    """Stream ``layers[resident:]`` to the second card from host copies that stay between prompts: pinned up to the
    pin budget, then plain ones, both only while ``HOST_FLOOR_GB`` of RAM stays free, asked again before every layer
    (another program may grow meanwhile); the rest off the file for each prompt. File pages alone do not last: Kaggle
    rereads every one of them although the RAM is there."""
    from . import diffusion_minimax_h3_image as h3i
    from .diffusion_memory import _pin_budget_mib
    from .diffusion_offload_prefetch import stream_module_list

    layers = list(layers)
    sizes = [h3i._module_host_bytes(layer) for layer in layers[resident:]]
    budget = _pin_budget_mib() if h3i.te_partial_pin_enabled() else None
    pins = h3i.partial_pin_count(sizes, None if budget is None else int(budget) << 20)
    pins = min(pins, host_copies(sizes, h3i._host_available_gb()))

    def room(layer: Any) -> bool:
        h3i._check_te_stop()
        return host_copies([h3i._module_host_bytes(layer)], h3i._host_available_gb()) == 1

    pinned = None
    if pins:
        pinned = stream_module_list(
            owner,
            layers[: resident + pins],
            device,
            resident,
            logger = logger,
            replaces_counted = True,
            release_after_forward = True,
            keep_going = room,
        )
    pins = 0 if pinned is None else int(pinned.streamed)
    rest = layers[resident + pins :]
    copies = 0
    for layer in rest:
        if not room(layer):
            break
        copies += 1
        read = h3i._plain_cpu_leaves(layer)
        layer._apply(lambda t: t.clone())
        _drop_pages(drop, read)
    streamer = pinned
    if rest or pinned is None:
        streamer = h3i.ModuleListStreamer(rest, device, 0)
        if pinned is not None:
            streamer = h3i.SplitListStreamer(pinned, streamer)
    streamer._unsloth_role = "text_encoder"
    streamer._unsloth_host_copies = layers[resident : resident + pins + copies]
    pipe._unsloth_h3_streamers.append(streamer)
    logger.info(
        "diffusion.minimax_h3_image: text encoder on %s: %d layers stay there, %d stream from pinned and %d from plain "
        "host copies, %d (%.1f GB) from the file each prompt",
        device,
        resident,
        pins,
        copies,
        len(rest) - copies,
        sum(sizes[pins + copies :]) / 1e9,
    )
    return streamer


def record(pipe: Any, plan: Any) -> None:
    """Report the second card's work as this load's placement decision (the UI's multi-GPU line)."""
    card = getattr(pipe, "_unsloth_h3_split_card", None)
    if plan.te_card is None and card is None:
        return
    from . import diffusion_multigpu as mg

    selection = mg.current_selection()
    if selection is None:
        return
    parts = []
    if plan.te_card is not None:
        parts.append(
            f"text encoder on a second card: {plan.te_resident_layers} of its layers stay on cuda:{plan.te_card} "
            f"between prompts, the denoiser and VAE on cuda:{selection.primary}"
        )
    if card is not None:
        parts.append(f"large images share each denoiser step with cuda:{card}")
    mg._record_decision(
        pipe,
        selection,
        "encoder_card" if plan.te_card is not None else "step_split",
        "; ".join(parts),
    )


def record_again(pipe: Any) -> None:
    from . import diffusion_multigpu as mg
    mg.forget_placement_decision(pipe)
    record(pipe, pipe._unsloth_h3_plan)
