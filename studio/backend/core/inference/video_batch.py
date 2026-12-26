# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

ENV = "UNSLOTH_VIDEO_BATCH"
MAX_ENV = "UNSLOTH_VIDEO_BATCH_MAX"
DEFAULT_MAX_ROWS = 4
SEAL_TIMEOUT_S = 10.0
DECODE_LAYER = "video_batch_per_row"

# Wan pipelines: they denoise any batch with one generator per row and no per-row state outside the latents.
WAN_FAMILIES = frozenset(
    {
        "wan2.2-ti2v-5b",
        "wan2.2-t2v-a14b",
        "wan2.1-t2v-1.3b",
        "wan2.1-t2v-14b",
    }
)
# LTX-2.5's sampler draws each row's renoise from that row's own generator (per_row_noise).
LTX25_FAMILY = "ltx-2.5"
BATCH_FAMILIES = WAN_FAMILIES | {LTX25_FAMILY}
# No image encoder here: a row's only image conditioning is its own first-frame latent.
FIRST_FRAME_FAMILIES = frozenset({"wan2.2-ti2v-5b", LTX25_FAMILY})
# Opt-in: batched LTX-2.5 image-to-video clips drift from solo renders and have no quality gate.
LTX25_I2V_ENV = "UNSLOTH_VIDEO_BATCH_LTX25_I2V"


def first_frame_batches(family: Optional[str]) -> bool:
    if family not in FIRST_FRAME_FAMILIES:
        return False
    if family == LTX25_FAMILY:
        raw = (os.environ.get(LTX25_I2V_ENV) or "").strip().lower()
        if raw in _OFF:
            return False
        return raw in _FORCE or mode() == "force"
    return True


def first_frame_load_decline(state: Any) -> Optional[str]:
    fam = getattr(getattr(state, "family", None), "name", None)
    if fam == LTX25_FAMILY and resident_compiled(state):
        return "a resident compiled load batches text-to-video clips only"
    return None


# CUDA compute capabilities Auto batches Wan on; on L4, batched clips drift from solo renders.
WAN_AUTO_CAPABILITIES = frozenset({(8, 0)})
WAN_AUTO_FAMILIES = frozenset({"wan2.2-ti2v-5b"})
AUTO_FAMILIES = WAN_AUTO_FAMILIES | {LTX25_FAMILY}
# Batch sizes whose quality gate passed; force runs any size.
AUTO_SIZES = {LTX25_FAMILY: frozenset({2, 4}), "wan2.2-ti2v-5b": frozenset({2, 4})}
# On a streamed load the weight stream dominates, so an eager batch beats one compiled clip at a time.
EAGER_STREAMED_FAMILIES = frozenset({LTX25_FAMILY})
SPLIT_FAMILIES = frozenset({"wan2.2-ti2v-5b", LTX25_FAMILY})
SPLIT_ENV = "UNSLOTH_VIDEO_BATCH_SPLIT"
# (width, height, frames, fewest steps) the gates ran at; unlisted families have no shape gate.
AUTO_SHAPES = {"wan2.2-ti2v-5b": frozenset({(960, 544, 33, 12)})}

_OFF = frozenset({"0", "off", "false", "no", "disable", "disabled"})
_FORCE = frozenset({"force", "always", "on", "1", "true", "yes"})

STATS = {"batches": 0, "rows": 0, "declined": 0}
_STATS_LOCK = threading.Lock()


def mode() -> str:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in _OFF:
        return "off"
    if raw in _FORCE:
        return "force"
    return "auto"


def max_rows() -> int:
    try:
        value = int((os.environ.get(MAX_ENV) or "").strip() or DEFAULT_MAX_ROWS)
    except ValueError:
        value = DEFAULT_MAX_ROWS
    return max(1, min(16, value))


def note(stat: str, count: int = 1) -> None:
    with _STATS_LOCK:
        STATS[stat] = STATS.get(stat, 0) + count


def counts() -> dict:
    with _STATS_LOCK:
        return dict(STATS)


def _denoisers(pipe: Any) -> list:
    return [
        module
        for module in (getattr(pipe, "transformer", None), getattr(pipe, "transformer_2", None))
        if module is not None
    ]


def load_decline_reason(state: Any) -> Optional[str]:
    chosen = mode()
    if chosen == "off":
        return f"{ENV}=off"
    fam = getattr(state, "family", None)
    if getattr(state, "engine", "diffusers") != "diffusers":
        return "only the Diffusers engine batches clips"
    if getattr(fam, "name", None) not in BATCH_FAMILIES:
        return "this family keeps one clip per denoise"
    if getattr(fam, "modular_workflow", False):
        return "a modular workflow renders one clip per call"
    if fam.name == LTX25_FAMILY and getattr(
        getattr(state, "pipe", None), "_unsloth_ltx25_dev", False
    ):
        # Unmeasured: the dev DiT runs CFG plus STG, a different cost and guidance path.
        return "the LTX-2.5 dev DiT renders one clip per denoise"
    if chosen == "auto" and fam.name not in AUTO_FAMILIES:
        return "this family batches only when forced (UNSLOTH_VIDEO_BATCH=force)"
    if getattr(state, "transformer_cache", None):
        # A step cache decides on the whole batch's residual, so one clip could change another's skips.
        return "a step cache is on"
    if getattr(state, "vram_split_cards", None):
        return "the load is split across cards"
    pipe = getattr(state, "pipe", None)
    # A compiled or graph-captured load batches eager: never compile or capture on a user's request.
    eager = eager_batch_available()
    resident = chosen == "auto" and resident_compiled(state)
    if getattr(pipe, "_unsloth_cuda_graphs", None) and (chosen == "auto" or not eager):
        return "CUDA graphs replay one clip faster than a batch runs eager"
    try:
        from .diffusion_cfg_batch import compiled_denoiser, per_call_scaled
    except Exception:  # noqa: BLE001 -- no torch here: nothing to batch
        return "torch is unavailable"
    auto_eager = eager and fam.name in EAGER_STREAMED_FAMILIES and streamed_load(state)
    for module in _denoisers(pipe):
        why = compiled_denoiser(module)
        # Wan, forced too: an eager batch loses the compiled fusions and rows drift from solo.
        if (
            why is not None
            and not resident
            and (not eager or fam.name in WAN_FAMILIES or (chosen == "auto" and not auto_eager))
        ):
            return f"{why}: one compiled clip is faster than a batch run eager"
        try:
            scaled = per_call_scaled(module)
        except Exception:  # noqa: BLE001 -- a fake denoiser has no modules
            scaled = None
        if scaled is not None:
            # One activation scale over every row: a neighbour would change this clip's numbers.
            return f"activation scales come from the whole call ({scaled})"
    noisy = stochastic_sampler(getattr(pipe, "scheduler", None))
    if noisy is not None:
        # Stepped without a generator, a batch would draw every row's noise from one stream.
        return f"the sampler draws fresh noise every step ({noisy})"
    if chosen == "auto" and not streamed_load(state) and not resident:
        return "only a Low VRAM load is measured faster batched"
    if fam.name in WAN_FAMILIES:
        return auto_card_decline(state)
    return None


def resident_compiled(state: Any) -> bool:
    from . import video_batch_compile

    if mode() != "auto" or not video_batch_compile.enabled():
        return False
    fam = getattr(state, "family", None)
    if getattr(fam, "name", None) != LTX25_FAMILY or getattr(fam, "modular_workflow", False):
        return False
    if getattr(state, "engine", "diffusers") != "diffusers":
        return False
    pipe = getattr(state, "pipe", None)
    if getattr(pipe, "_unsloth_ltx25_dev", False) or getattr(pipe, "_unsloth_cuda_graphs", None):
        return False
    if streamed_load(state) or str(getattr(state, "offload_policy", "") or "none") != "none":
        return False
    if getattr(state, "transformer_cache", None) or getattr(state, "vram_split_cards", None):
        return False
    bg = getattr(state, "bg_compile", None)
    if bg is not None and getattr(bg, "state", None) != "done":
        return False
    if not resident_card(state) or not eager_batch_available():
        return False
    try:
        from .video_ltx25 import two_stage_enabled
        from .diffusion_cfg_batch import compiled_denoiser
    except Exception:  # noqa: BLE001 -- no torch: nothing compiled
        return False
    if not two_stage_enabled():
        return False
    denoisers = _denoisers(pipe)
    return bool(denoisers) and all(compiled_denoiser(module) is not None for module in denoisers)


def resident_card(state: Any) -> bool:
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        device = torch.device(getattr(state, "device", None) or "cpu")
        return device.type == "cuda" and not is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


def auto_card_decline(state: Any) -> Optional[str]:
    if mode() != "auto":
        return None
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        device = torch.device(getattr(state, "device", None) or "cpu")
        if device.type != "cuda" or is_rocm_torch(torch):
            return "Wan clips batch on Auto only on a measured CUDA card"
        capability = tuple(torch.cuda.get_device_capability(device))
    except Exception:  # noqa: BLE001 -- no card to read: keep the serial path
        return "Wan clips batch on Auto only on a measured CUDA card"
    if capability in WAN_AUTO_CAPABILITIES:
        return None
    return (
        "Wan clips batch on Auto only on the cards measured faster at no quality cost, "
        f"not compute capability {capability[0]}.{capability[1]}"
    )


def auto_size_decline(
    state: Any,
    rows: int,
    key: Any = None,
) -> Optional[str]:
    if rows <= 1 or mode() != "auto":
        return None
    sizes = AUTO_SIZES.get(getattr(getattr(state, "family", None), "name", None))
    if sizes is not None and int(rows) not in sizes:
        return f"Auto batches this family {sorted(sizes)} clips at a time, not {int(rows)}"
    from . import video_batch_compile

    return video_batch_compile.size_decline(state, key, rows)


def admitted_rows(
    family: Any,
    waiting: int,
    state: Any = None,
) -> int:
    waiting = int(waiting)
    if waiting <= 1 or mode() != "auto":
        return waiting
    sizes = AUTO_SIZES.get(family)
    if (
        sizes is not None
        and state is not None
        and getattr(getattr(state, "family", None), "name", None) == family
        and resident_compiled(state)
    ):
        from .video_batch_compile import SIZES
        sizes = sizes & frozenset(SIZES)
        return max((size for size in sizes if size <= waiting), default = 1)
    if sizes is None or waiting in sizes or family not in SPLIT_FAMILIES:
        return waiting
    if (os.environ.get(SPLIT_ENV) or "").strip().lower() in _OFF:
        return waiting
    return max((size for size in sizes if 2 <= size < waiting), default = 1)


def resolved_frames_fps(family: Any, num_frames: Any, fps: Any) -> tuple:
    """Must resolve (frames, fps) as generate does, so batch keys match."""
    if family is None:
        return num_frames, fps
    try:
        from .video_families import snap_num_frames
        frames = snap_num_frames(family, int(num_frames or family.default_num_frames))
    except (AttributeError, TypeError, ValueError):
        frames = num_frames
    if getattr(family, "name", None) == "minimax-h3":
        return frames, getattr(family, "default_fps", fps)
    try:
        return frames, int(fps or family.default_fps)
    except (AttributeError, TypeError, ValueError):
        return frames, fps


def auto_shape_decline(
    family: Any, *, width: Any, height: Any, num_frames: Any, steps: Any
) -> Optional[str]:
    if mode() != "auto":
        return None
    name = getattr(family, "name", None)
    shapes = AUTO_SHAPES.get(name)
    if shapes is None:
        return None
    if steps is None:
        steps = getattr(family, "default_steps", None)
    num_frames = resolved_frames_fps(family, num_frames, None)[0]
    try:
        shape = (int(width), int(height), int(num_frames), int(steps))
    except (TypeError, ValueError):
        return f"Auto batches {name} clips only at a measured shape, and this one is unreadable"
    if any(shape[:3] == (w, h, f) and shape[3] >= s for w, h, f, s in shapes):
        return None
    measured = ", ".join(f"{w}x{h} {f} frames, {s}+ steps" for w, h, f, s in sorted(shapes))
    return (
        f"Auto batches {name} clips only at the measured shape ({measured}), not "
        f"{shape[0]}x{shape[1]} {shape[2]} frames {shape[3]} steps"
    )


def stochastic_sampler(scheduler: Any) -> Optional[str]:
    """A sampler renoising from a shared stream would shift a clip's draws with the batch."""
    if scheduler is None:
        return None
    if getattr(scheduler, "per_row_noise", False):
        return None
    name = type(scheduler).__name__
    if any(tag in name for tag in ("Ancestral", "SDE", "LCM", "DDPM", "Stochastic")):
        return name
    config = getattr(scheduler, "config", None)
    get = getattr(config, "get", None)
    if callable(get):
        if get("stochastic_sampling", False):
            return f"{name} stochastic_sampling"
        algorithm = str(get("algorithm_type", "") or "")
        if "sde" in algorithm.lower():
            return f"{name} {algorithm}"
    return None


def eager_batch_available() -> bool:
    """set_stance needs torch 2.6+."""
    try:
        import torch
        return callable(getattr(getattr(torch, "compiler", None), "set_stance", None))
    except Exception:  # noqa: BLE001
        return False


def eager_render(pipe: Any, compiled_ready: bool = False):
    """compiled_ready: compiled blocks replay idle-built graphs; otherwise they run eager."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        handles = tuple(getattr(pipe, "_unsloth_cuda_graphs", ()) or ())
        before = [getattr(handle, "bypassed", False) for handle in handles]
        if handles:
            from . import diffusion_cuda_graph
            diffusion_cuda_graph.set_bypass(handles, True)
        compiled = any(_compiled(module) for module in _denoisers(pipe))
        stance = contextlib.nullcontext()
        restore_gate = None
        # set_stance is process wide: never use it under a background compile (image or video).
        if compiled:
            from . import diffusion_batch_race, diffusion_bg_compile
            from .video_batch_compile import READY_STANCE
            if not diffusion_bg_compile.any_compiling():
                stance = diffusion_batch_race.process_stance(
                    READY_STANCE if compiled_ready else "force_eager"
                )
            else:
                # The batch shape would compile here: run eager on this thread only.
                stance = diffusion_bg_compile.force_eager()
                restore_gate = diffusion_bg_compile.gate_compiled_eager(_compiled_modules(pipe))
        try:
            with stance:
                yield
        finally:
            if restore_gate is not None:
                restore_gate()
            for handle, was in zip(handles, before):
                try:
                    handle.set_bypass(was)
                except Exception:  # noqa: BLE001 -- optimisation only
                    pass

    return _ctx()


def _compiled_modules(pipe: Any) -> list:
    found = []
    for module in _denoisers(pipe):
        try:
            subs = [sub for _name, sub in module.named_modules()]
        except Exception:  # noqa: BLE001
            subs = [module]
        found.extend(sub for sub in subs if getattr(sub, "_compiled_call_impl", None) is not None)
    return found


def _compiled(module: Any) -> bool:
    try:
        from .diffusion_cfg_batch import compiled_denoiser
        return compiled_denoiser(module) is not None
    except Exception:  # noqa: BLE001
        return False


def streamed_load(state: Any) -> bool:
    """On MPS / CPU, Low VRAM plans offload_policy="none", so the policy must also move weights."""
    if str(getattr(state, "memory_mode", "") or "") != "low_vram":
        return False
    return str(getattr(state, "offload_policy", "") or "none") != "none"


def request_decline_reason(
    *,
    first_frame: Any = None,
    last_frame: Any = None,
    references: Any = None,
    continuation: Any = None,
    draft_decode: Optional[bool] = None,
    family: Optional[str] = None,
) -> Optional[str]:
    if last_frame is not None:
        return "image-conditioned clips render alone"
    if first_frame is not None and not first_frame_batches(family):
        return "image-conditioned clips render alone"
    if references:
        return "reference-conditioned clips render alone"
    if continuation is not None:
        return "continuations render alone"
    try:
        from . import video_tiny_vae
        if video_tiny_vae.draft_decode_wanted(draft_decode):
            return "a draft decode renders alone"
    except Exception:  # noqa: BLE001 -- no draft decoder module: nothing to refuse
        pass
    return None


def batch_guidance_2(fam: Any, guidance_2: Any) -> Any:
    """Only a second-expert family reads guidance_2; None elsewhere keeps it from splitting batch keys."""
    return guidance_2 if getattr(fam, "cfg2_kwarg", None) else None


def request_key(
    *,
    width: Any,
    height: Any,
    num_frames: Any,
    fps: Any,
    steps: Any,
    guidance: Any,
    guidance_2: Any,
    flow_shift: Any,
    audio_flow_shift: Any = None,
    first_frame: bool = False,
) -> tuple:
    def _f(value: Any) -> Any:
        return None if value is None else float(value)

    def _i(value: Any) -> Any:
        return None if value is None else int(value)

    return (
        _i(width),
        _i(height),
        _i(num_frames),
        _i(fps),
        _i(steps),
        _f(guidance),
        _f(guidance_2),
        _f(flow_shift),
        _f(audio_flow_shift),
    ) + (("first_frame",) if first_frame else ())


class BatchDoesNotFit(RuntimeError):
    """The batch's denoise would not fit beside the load's weights; its clips render one at a time instead."""


@dataclass
class Rider:
    video_id: Optional[str]
    account_id: Optional[str]
    prompt: str
    negative_prompt: Optional[str]
    seed: Optional[int]
    cancel: threading.Event
    record_outcome: bool = True
    gen_kwargs: dict = field(default_factory = dict)
    outcome: Optional[dict] = None
    # Set once its clip is being saved: a later Stop cannot discard it.
    closed: bool = False
    # Its clip and outcome are persisted as this account, not the job's.
    account: Any = None
    recorded: bool = False
    first_frame: Any = None


@dataclass
class Forming:
    key: tuple
    state: Any
    riders: list = field(default_factory = list)
    sealed: threading.Event = field(default_factory = threading.Event)
    limit: int = DEFAULT_MAX_ROWS
    leader_cancel: Optional[threading.Event] = None

    def room(self) -> bool:
        return not self.sealed.is_set() and 1 + len(self.riders) < self.limit


class AllCancelled:
    def __init__(
        self,
        leader: threading.Event,
        others: Callable[[], list],
        hard: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.leader = leader
        self._others = others
        self._own = threading.Event()
        self._hard = hard

    def stopped_by_users(self) -> bool:
        return self._own.is_set() or (
            self.leader.is_set() and all(event.is_set() for event in self._others())
        )

    def is_set(self) -> bool:
        return self.stopped_by_users() or bool(self._hard is not None and self._hard())

    def set(self) -> None:
        self._own.set()

    def clear(self) -> None:
        self._own.clear()

    def wait(self, timeout: Optional[float] = None) -> bool:
        import time

        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while not self.is_set():
            left = 0.05 if deadline is None else min(0.05, deadline - time.monotonic())
            if left <= 0:
                return self.is_set()
            self._own.wait(left)
        return True


def row_generators(seeds: list, device: Any) -> list:
    import torch
    return [torch.Generator(device = device).manual_seed(int(seed)) for seed in seeds]


def _one_encoder_pass(encode: Any, rows: list) -> Any:
    import contextlib

    probes = []
    fn = encode
    for _ in range(4):
        hook = getattr(fn, "_unsloth_encode_rows", None)
        if callable(hook):
            break
        probe = getattr(fn, "is_cached", None)
        wrapped = getattr(fn, "__wrapped__", None)
        # Look only behind a wrapper known to pass the call through unchanged (the prompt cache).
        if not callable(probe) or wrapped is None:
            return contextlib.nullcontext()
        probes.append(probe)
        fn = wrapped
    else:
        return contextlib.nullcontext()

    def _cached(row: dict) -> bool:
        try:
            return any(bool(probe(**row)) for probe in probes)
        except Exception:  # noqa: BLE001 -- an unanswerable probe means the call reaches the encoder
            return False

    try:
        return hook([row for row in rows if not _cached(row)])
    except Exception:  # noqa: BLE001 -- the clips encode one call each, as before
        return contextlib.nullcontext()


def per_row_encode(pipe: Any):
    """The text encoder sees one prompt per call, as in a solo render, so embeddings do not drift."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        original = getattr(pipe, "encode_prompt", None)
        if not callable(original):
            yield
            return
        had_own = "encode_prompt" in getattr(pipe, "__dict__", {})

        def encode_prompt(
            prompt: Any = None,
            negative_prompt: Any = None,
            **kwargs: Any,
        ) -> Any:
            if not isinstance(prompt, (list, tuple)) or len(prompt) <= 1:
                return original(prompt = prompt, negative_prompt = negative_prompt, **kwargs)
            import torch

            negatives = (
                list(negative_prompt)
                if isinstance(negative_prompt, (list, tuple))
                else [negative_prompt] * len(prompt)
            )
            with _one_encoder_pass(
                original,
                [
                    dict(kwargs, prompt = text, negative_prompt = negative)
                    for text, negative in zip(prompt, negatives)
                ],
            ):
                rows = [
                    original(prompt = text, negative_prompt = negative, **kwargs)
                    for text, negative in zip(prompt, negatives)
                ]
            return tuple(
                None if rows[0][i] is None else torch.cat([row[i] for row in rows], dim = 0)
                for i in range(len(rows[0]))
            )

        encode_prompt.__wrapped__ = original
        try:
            pipe.encode_prompt = encode_prompt
        except Exception:  # noqa: BLE001 -- a pipe that refuses assignment encodes as one batch
            yield
            return
        try:
            yield
        finally:
            try:
                if had_own:
                    pipe.encode_prompt = original
                else:
                    del pipe.encode_prompt
            except Exception:  # noqa: BLE001 -- cleanup is best-effort
                pass

    return _ctx()


def per_row_first_frame(pipe: Any, images: list):
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        original = getattr(pipe, "prepare_latents", None)
        if not callable(original) or len(images) <= 1:
            yield
            return
        had_own = "prepare_latents" in getattr(pipe, "__dict__", {})
        expand = bool(getattr(getattr(pipe, "config", None), "expand_timesteps", False))

        def prepare_latents(image: Any, batch_size: int, *args: Any, **kwargs: Any) -> Any:
            names = (
                "num_channels_latents",
                "height",
                "width",
                "num_frames",
                "dtype",
                "device",
                "generator",
                "latents",
                "last_image",
            )
            bound = dict(zip(names, args))
            bound.update(kwargs)
            generator = bound.get("generator")
            if (
                int(batch_size) != len(images)
                or not isinstance(generator, (list, tuple))
                or len(generator) != len(images)
                or bound.get("last_image") is not None
            ):
                return original(image, batch_size, *args, **kwargs)
            import torch

            height, width = bound.get("height"), bound.get("width")
            latents = bound.get("latents")
            rows = []
            for i, picture in enumerate(images):
                one = pipe.video_processor.preprocess(picture, height = height, width = width).to(
                    image.device, dtype = image.dtype
                )
                call = dict(bound)
                call["generator"] = generator[i]
                call["latents"] = None if latents is None else latents[i : i + 1]
                rows.append(original(one, 1, **call))
            if expand:
                # (noise, first-frame latent, mask): one mask serves every row.
                return (
                    torch.cat([row[0] for row in rows], dim = 0),
                    torch.cat([row[1] for row in rows], dim = 0),
                    rows[0][2],
                )
            return tuple(torch.cat([row[j] for row in rows], dim = 0) for j in range(len(rows[0])))

        prepare_latents.__wrapped__ = original
        try:
            pipe.prepare_latents = prepare_latents
        except Exception:  # noqa: BLE001 -- a pipe that refuses assignment: the caller renders alone
            raise BatchDoesNotFit("this pipeline cannot take one first frame per clip")
        try:
            yield
        finally:
            try:
                if had_own:
                    pipe.prepare_latents = original
                else:
                    del pipe.prepare_latents
            except Exception:  # noqa: BLE001 -- cleanup is best-effort
                pass

    return _ctx()


def per_row_ltx25_conditions(runner: Any, images: list):
    """Gives each row its own prepare_latents call; stock Diffusers shares one condition list and generator[0]."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        original = getattr(runner, "prepare_latents", None)
        if not callable(original) or len(images) <= 1:
            yield
            return
        import copy
        import inspect

        signature = inspect.signature(original)
        had_own = "prepare_latents" in getattr(runner, "__dict__", {})

        def prepare_latents(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind_partial(*args, **kwargs).arguments
            conditions = bound.get("conditions")
            if conditions is not None and not isinstance(conditions, (list, tuple)):
                conditions = [conditions]
            generator = bound.get("generator")
            if (
                not conditions
                or len(conditions) != 1
                or int(getattr(conditions[0], "index", 0) or 0) != 0
                or int(bound.get("batch_size") or 1) != len(images)
                or not isinstance(generator, (list, tuple))
                or len(generator) != len(images)
            ):
                raise BatchDoesNotFit("this pipeline cannot take one start frame per clip")
            import torch

            latents = bound.get("latents")
            rows = []
            for i, picture in enumerate(images):
                condition = copy.copy(conditions[0])
                condition.frames = picture
                call = dict(bound)
                call["conditions"] = [condition]
                call["batch_size"] = 1
                call["generator"] = generator[i]
                call["latents"] = None if latents is None else latents[i : i + 1]
                rows.append(original(**call))
            return tuple(
                None if rows[0][j] is None else torch.cat([row[j] for row in rows], dim = 0)
                for j in range(len(rows[0]))
            )

        prepare_latents.__wrapped__ = original
        try:
            runner.prepare_latents = prepare_latents
        except Exception:  # noqa: BLE001 -- a pipe that refuses assignment: the caller renders alone
            raise BatchDoesNotFit("this pipeline cannot take one start frame per clip")
        try:
            yield
        finally:
            try:
                if had_own:
                    runner.prepare_latents = original
                else:
                    del runner.prepare_latents
            except Exception:  # noqa: BLE001 -- cleanup is best-effort
                pass

    return _ctx()


SKIP_CANCELLED_DECODE_ENV = "UNSLOTH_VIDEO_BATCH_SKIP_CANCELLED_DECODE"


def skip_cancelled_decode_enabled() -> bool:
    return (os.environ.get(SKIP_CANCELLED_DECODE_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _row_split(
    inner: Any, row_cancelled: Optional[Callable[[int], bool]] = None
) -> Callable[..., Any]:
    def call(z: Any, *args: Any, **kwargs: Any) -> Any:
        count = int(getattr(z, "shape", (1,))[0] or 1)
        if count <= 1:
            return inner(z, *args, **kwargs)
        import torch

        def row(value: Any, i: int) -> Any:
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == count:
                return value[i : i + 1]
            return value

        skipped = _cancelled_rows(row_cancelled, count)
        outputs = [
            None
            if skipped[i]
            else inner(
                z[i : i + 1],
                *(row(arg, i) for arg in args),
                **{key: row(value, i) for key, value in kwargs.items()},
            )
            for i in range(count)
        ]
        first = next(out for out in outputs if out is not None)

        def rows_of(pick: Callable[[Any], Any]) -> list:
            live = pick(first)
            return [torch.zeros_like(live) if out is None else pick(out) for out in outputs]

        if isinstance(first, tuple):
            return (torch.cat(rows_of(lambda out: out[0]), dim = 0),) + tuple(first[1:])
        sample = getattr(first, "sample", None)
        if sample is not None:
            first.sample = torch.cat(rows_of(lambda out: out.sample), dim = 0)
            return first
        return torch.cat(rows_of(lambda out: out), dim = 0)

    return call


def _cancelled_rows(row_cancelled: Optional[Callable[[int], bool]], count: int) -> list:
    if row_cancelled is None or count <= 1 or not skip_cancelled_decode_enabled():
        return [False] * count
    flags = [bool(row_cancelled(i)) for i in range(count)]
    if all(flags):
        return [False] * count
    return flags


def per_row_decode(
    pipe: Any,
    rows: Callable[[], int],
    *,
    row_cancelled: Optional[Callable[[int], bool]] = None,
):
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        vae = getattr(pipe, "vae", None)
        if vae is None or not callable(getattr(vae, "decode", None)) or rows() <= 1:
            yield
            return
        from . import decode_layers

        layer = decode_layers.wrap(
            vae, "decode", DECODE_LAYER, lambda inner, _layer: _row_split(inner, row_cancelled)
        )
        audio_layers = []
        for owner, attr in (
            (getattr(pipe, "audio_vae", None), "decode"),
            (getattr(pipe, "vocoder", None), "forward"),
        ):
            if owner is not None and callable(getattr(owner, attr, None)):
                audio_layers.append(
                    decode_layers.wrap(
                        owner,
                        attr,
                        DECODE_LAYER,
                        lambda inner, _layer: _row_split(inner, row_cancelled),
                    )
                )
        try:
            from .diffusion_vae_oom import ensure_outermost
            ensure_outermost(vae)
        except Exception:  # noqa: BLE001 -- no OOM scope on this decoder
            pass
        try:
            yield
        finally:
            for audio_layer in reversed(audio_layers):
                decode_layers.unwrap(audio_layer)
            decode_layers.unwrap(layer)
            try:
                from .diffusion_vae_oom import ensure_outermost
                ensure_outermost(vae)
            except Exception:  # noqa: BLE001
                pass

    return _ctx()
