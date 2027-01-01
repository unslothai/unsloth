# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps the int8 text encoder on a second card when host RAM cannot hold it beside the DiT."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import types
from typing import Any, Optional

from loggers import get_logger

from .diffusion_load_stop import raise_if_load_stopped

logger = get_logger(__name__)

ENCODER_CARD_ENV = "UNSLOTH_H3_IMAGE_ENCODER_CARD"
# CUDA context, a prompt's activations and the kernels' workspaces on the second card.
CARD_WORKING_GB = 1.2
# Fewer resident layers than this leave nearly the whole encoder to the page cache.
MIN_CARD_LAYERS = 6
# Host RAM the layer copies must leave free (4 GiB).
HOST_FLOOR_GB = 4.3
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
    """Returns (ordinal, GB the encoder may use, why); Automatic takes idle cards only."""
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
    """Returns (ordinal, why) of a card to share DiT steps: same model as the first, and idle under Automatic."""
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
    """The first prompt streams off-card layers from their file; ``start`` then makes host copies during denoise."""

    def __init__(
        self, pipe: Any, owner: Any, layers: Any, device: Any, resident: int, drop: Any
    ) -> None:
        from . import diffusion_minimax_h3_image as h3i

        self.pipe, self.owner, self.layers = pipe, owner, list(layers)
        self.device, self.resident, self.drop = device, int(resident), drop
        self.error: Optional[BaseException] = None
        self._cancel = threading.Event()
        self._finish_early = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handles: list = []
        self._file_slots: list = []
        self._ahead = ReadAhead(self.layers)
        pipe._unsloth_h3_te_fill = self  # before the first copy: an error drops it with the encoder
        for i, layer in enumerate(self.layers[: self.resident]):
            h3i._check_te_stop()
            self._ahead.at(i)
            read = h3i._plain_cpu_leaves(layer)
            layer.to(device)
            # Cached pages of a layer now on the card would push out those the next prompt streams.
            _drop_pages(drop, read)
        self._stream_file()

    def _stream_file(self) -> None:
        from . import diffusion_minimax_h3_image as h3i

        for i, layer in enumerate(self.layers[self.resident :], self.resident):
            self._handles.append(
                layer.register_forward_pre_hook(lambda *_a, _i = i: self._ahead.at(_i))
            )
        self._first = h3i.ModuleListStreamer(self.layers[self.resident :], self.device, 0)
        self._first._unsloth_role = "text_encoder"
        self.pipe._unsloth_h3_streamers.append(self._first)

    def _mapped_slots(self) -> list:
        import torch

        from . import diffusion_minimax_h3_image as h3i

        if (
            not sys.platform.startswith("linux")
            or h3i._env_off("UNSLOTH_H3_IMAGE_KEEP_CARD")
            or not getattr(getattr(self.pipe, "_unsloth_h3_plan", None), "te_mapped", False)
        ):
            return []
        try:
            tail = torch.nn.ModuleList(self.layers[self.resident :])
            mapped, total = h3i.file_mapped_bytes(tail)
            # Dtype-converted norms can be private; more than 32 MiB of them means a dense checkpoint.
            if not mapped or total - mapped > (32 << 20):
                return []
            slots = []
            for entries in self._first._host.values():
                for owner, kind, name, tensor, host in entries:
                    if type(host) is not torch.Tensor or type(tensor) not in (
                        torch.Tensor,
                        torch.nn.Parameter,
                    ):
                        return []
                    table = owner._parameters if kind == "p" else owner._buffers
                    slots.append((table, name, host))
            return slots
        except Exception:  # noqa: BLE001 - optional file accounting
            return []

    def release_host_copies(self) -> bool:
        from . import diffusion_minimax_h3_image as h3i

        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and self._file_slots
            and not h3i._env_off("UNSLOTH_H3_IMAGE_EARLY_EDIT")
        ):
            self._finish_early.set()
            try:
                self.wait()  # Stop ends this wait; the copies then go on
            finally:
                self._finish_early.clear()
        if thread is None:  # every layer still comes from the file: there is nothing to give up
            return self.error is None and bool(self._mapped_slots())
        if thread.is_alive() or self.error is not None or not self._file_slots:
            return False
        streamers = self.pipe._unsloth_h3_streamers
        encoders = [s for s in streamers if getattr(s, "_unsloth_role", None) == "text_encoder"]
        if len(encoders) != 1:
            return False
        old = encoders[0]
        try:
            old.remove()
            old._host.clear()
            streamers.remove(old)
            # Pinning can replace buffers: resolve each slot here, not when it was recorded.
            for table, name, host in self._file_slots:
                table[name].data = host
            self._file_slots.clear()
            self._thread = None
            self._ahead = ReadAhead(self.layers)
            self._stream_file()
            return True
        except Exception as exc:  # noqa: BLE001 - caller drops the whole encoder
            logger.warning("diffusion.minimax_h3_image: cannot restore mapped encoder: %s", exc)
            return False

    def start(self) -> None:
        """Call once the first prompt is encoded."""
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
            # Grad mode, current card and Stop are per thread; stopping the image leaves the copies running.
            with (
                torch.inference_mode(inference),
                torch.no_grad(),
                torch.cuda.device(card) if card.type == "cuda" else contextlib.nullcontext(),
                h3i.deferred_te_stop_scope(self._cancel),
            ):
                self._unhook()
                self._first.remove()
                self._file_slots = self._mapped_slots()
                self._first._host.clear()
                self.pipe._unsloth_h3_streamers.remove(self._first)
                stream_encoder_layers(
                    self.pipe,
                    self.owner,
                    self.layers,
                    self.device,
                    self.resident,
                    self.drop,
                    finish_early = self._finish_early,
                )
        except BaseException as exc:  # noqa: BLE001 - the next prompt reads the encoder again
            self.error = exc
            if not self._cancel.is_set():
                logger.warning(
                    "diffusion.minimax_h3_image: no host copies of the text encoder: %s", exc
                )

    def wait(self) -> bool:
        """False when the copies failed and the encoder must be read again; raises on Stop."""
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
        self._file_slots.clear()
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
        madvise(low, start + size - low, mmap.MADV_WILLNEED)

    return advise


def stream_encoder_layers(
    pipe: Any,
    owner: Any,
    layers: Any,
    device: Any,
    resident: int,
    drop: Any,
    *,
    finish_early: Optional[threading.Event] = None,
) -> Any:
    """Streams off-card layers from host copies kept between prompts while RAM allows, else from the file."""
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
        raise_if_load_stopped()
        if finish_early is not None and finish_early.is_set():
            return False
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
        parts.append(
            f"large images, or several made together, share each denoiser step with cuda:{card} where that is faster"
        )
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
