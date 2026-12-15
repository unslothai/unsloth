# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Several queued clips denoised as one batch: which loads and requests may share a denoise, the
members that ride along with the clip that started it, and the per-clip VAE decode.

The fair queue stays the only order. When the clip at its head starts and the clips right behind
it ask for the same render (same canvas, frames, steps, guidance and shift, and the same conditioning:
text only, or a first frame on Wan 2.2 TI2V-5B), the engine takes them as riders of that one denoise: one
prompt, negative prompt, first frame and seeded ``torch.Generator`` per row, so row i draws the noise and
encodes the first frame its own solo render does. Each clip is still
decoded, encoded and saved on its own, and a Stop settles its own clip at once. A clip with nobody
waiting behind it starts exactly as before, with no wait.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

ENV = "UNSLOTH_VIDEO_BATCH"
MAX_ENV = "UNSLOTH_VIDEO_BATCH_MAX"
DEFAULT_MAX_ROWS = 4
# How long a started clip waits for the queue to hand over its riders; the drainer seals at once.
SEAL_TIMEOUT_S = 10.0
DECODE_LAYER = "video_batch_per_row"

# Families whose Diffusers pipeline denoises any batch with one generator per row and no per-row state
# outside the latents: the Wan text-to-video pipelines (5B TI2V, A14B two-expert, 2.1).
WAN_FAMILIES = frozenset(
    {
        "wan2.2-ti2v-5b",
        "wan2.2-t2v-a14b",
        "wan2.1-t2v-1.3b",
        "wan2.1-t2v-14b",
    }
)
# LTX-2.5 text-to-video on the distilled DiT (one stage, or two through the latent upsampler): its
# euler-ancestral sampler draws each row's renoise from that row's own generator (``per_row_noise``),
# video and audio latents are per row, and the upsampler runs one clip at a time.
LTX25_FAMILY = "ltx-2.5"
BATCH_FAMILIES = WAN_FAMILIES | {LTX25_FAMILY}
# TI2V-5B has no image encoder: a row's only conditioning is its own first-frame latent (see per_row_first_frame).
# LTX-2.5 neither: LTX2ConditionPipeline VAE-encodes each start frame (argmax, after its CRF round trip) and overwrites
# that clip's first latent frame, so each row gets its own condition and noise (per_row_ltx25_conditions).
FIRST_FRAME_FAMILIES = frozenset({"wan2.2-ti2v-5b", LTX25_FAMILY})
# Opt-in (``1``, or UNSLOTH_VIDEO_BATCH=force; ``0`` wins): batched LTX-2.5 image-to-video clips drift from their solo
# renders and no paired quality gate vs a high-precision reference has run, so Auto renders them one at a time.
LTX25_I2V_ENV = "UNSLOTH_VIDEO_BATCH_LTX25_I2V"


def first_frame_batches(family: Optional[str]) -> bool:
    """Whether first-frame (image-to-video) clips of ``family`` share a denoise with each other."""
    if family not in FIRST_FRAME_FAMILIES:
        return False
    if family == LTX25_FAMILY:
        raw = (os.environ.get(LTX25_I2V_ENV) or "").strip().lower()
        if raw in _OFF:
            return False
        return raw in _FORCE or mode() == "force"
    return True


def first_frame_load_decline(state: Any) -> Optional[str]:
    """Why this load renders a first-frame clip alone even where the family batches them: a resident compiled LTX-2.5
    load batches only the text-to-video shapes it compiles in idle time (image-to-video steps a per-token timestep)."""
    fam = getattr(getattr(state, "family", None), "name", None)
    if fam == LTX25_FAMILY and resident_compiled(state):
        return "a resident compiled load batches text-to-video clips only"
    return None


# Compute capabilities Auto batches Wan on (TI2V-5B, Low VRAM): A100 1.54x by 2, 1.71x by 4, byte-identical to solo.
# L4 only 1.01-1.04x and batched clips drift from solo renders, so it stays serial unless forced.
WAN_AUTO_CAPABILITIES = frozenset({(8, 0)})
# Families Auto may batch (on the Low VRAM placement, ``streamed_load``); the rest batch only under
# UNSLOTH_VIDEO_BATCH=force. LTX-2.5 under Low VRAM, two stages, eager (A100-80, 768x512x49): 39.6 s per clip one
# at a time, 21.7 batched by 2, 12.7 by 4, and both sizes pass the paired quality gate against the solo renders
# (72 clips by 2, 24 by 4). One stage, same placement: 29.5 s per clip one at a time, 16.8 batched by 2 (1.77x),
# 10.3 by 4 (2.89x); against a bf16 eager reference with fp32 attention, the paired upper bound of batched minus
# solo LPIPS is 0.0085 by 2 and 0.0080 by 4 over 72 clips each (audio 0.0029 / 0.0086), and a clip's frames and
# audio are bit-identical when only its neighbour changes.
# A14B stays serial on Auto: batch of 2 is only 1.02x (A100). Wan 2.1 was never measured batched.
WAN_AUTO_FAMILIES = frozenset({"wan2.2-ti2v-5b"})
AUTO_FAMILIES = WAN_AUTO_FAMILIES | {LTX25_FAMILY}
# Batch sizes Auto may run, per family: the sizes whose quality gate passed. Another size renders its clips one at
# a time (force runs any size).
AUTO_SIZES = {LTX25_FAMILY: frozenset({2, 4}), "wan2.2-ti2v-5b": frozenset({2, 4})}
# Auto batches a compiled, streamed load of these eager (``eager_render``): the weight stream dominates, so an eager
# batch beats one compiled clip at a time (measured on LTX-2.5; Wan measured the opposite, below).
EAGER_STREAMED_FAMILIES = frozenset({LTX25_FAMILY})
# Auto splits waiting clips into sizes it admits (3 = 2 + 1, 7 = 4 + 2 + 1) instead of one job rendering them serially.
SPLIT_FAMILIES = frozenset({"wan2.2-ti2v-5b", LTX25_FAMILY})
SPLIT_ENV = "UNSLOTH_VIDEO_BATCH_SPLIT"
# (width, height, frames, fewest steps) the gates ran at; other shapes stay serial on Auto (speedup and
# byte-identity are shape dependent). Unlisted families have no shape gate.
AUTO_SHAPES = {"wan2.2-ti2v-5b": frozenset({(960, 544, 33, 12)})}

_OFF = frozenset({"0", "off", "false", "no", "disable", "disabled"})
_FORCE = frozenset({"force", "always", "on", "1", "true", "yes"})

STATS = {"batches": 0, "rows": 0, "declined": 0}
_STATS_LOCK = threading.Lock()


def mode() -> str:
    """``auto`` (batch where measured to win: a streamed denoiser), ``force`` or ``off``."""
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
    """Why the resident load never batches clips, else None. Every reason keeps today's serial path."""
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
        # Unmeasured: the dev DiT runs CFG plus STG over 30+ steps, a different cost and guidance path.
        return "the LTX-2.5 dev DiT renders one clip per denoise"
    if chosen == "auto" and fam.name not in AUTO_FAMILIES:
        # Not yet shown to batch at no quality cost on a measured-faster placement: serial unless forced.
        return "this family batches only when forced (UNSLOTH_VIDEO_BATCH=force)"
    if getattr(state, "transformer_cache", None):
        # A step cache decides on the whole batch's residual, so one clip could change another's skips.
        return "a step cache is on"
    if getattr(state, "vram_split_cards", None):
        return "the load is split across cards"
    pipe = getattr(state, "pipe", None)
    # A compiled or graph-captured load batches eager (eager_render): never a compile or a capture on a
    # user's request. Measured on Wan 2.2 5B (A100-40, 960x544x33, 12 steps): one compiled clip replays
    # faster than a batch runs eager (7.7 vs 16.3 s per clip on the card, 12.2 vs 17.0 streamed), so
    # Auto keeps such loads serial, except a streamed load of EAGER_STREAMED_FAMILIES; force batches them eager.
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
        # Wan, forced too: an eager batch loses the compiled fusions (2x slower, rows drift from solo) and a
        # batch on the compiled graphs measured no faster than serial.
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
        # The pipeline steps it without a generator: the batch would draw every row's noise from one stream.
        return f"the sampler draws fresh noise every step ({noisy})"
    if chosen == "auto" and not streamed_load(state) and not resident:
        # Measured: a denoiser kept on the card is compute bound, so an eager batch is no faster than serial.
        return "only a Low VRAM load is measured faster batched"
    if fam.name in WAN_FAMILIES:
        return auto_card_decline(state)
    return None


def resident_compiled(state: Any) -> bool:
    """Auto batches this load at idle-compiled sizes; one stage gains only 1.06-1.11x, so it stays serial."""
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
        # The opt-in load-time background compile owns the denoiser until it is done.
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
    """A CUDA card (not ROCm): the only placement the resident compiled batch was measured on."""
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        device = torch.device(getattr(state, "device", None) or "cpu")
        return device.type == "cuda" and not is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


def auto_card_decline(state: Any) -> Optional[str]:
    """Why Auto keeps this Wan load serial on its card (see ``WAN_AUTO_CAPABILITIES``), else None."""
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
    """Why Auto serves ``rows`` clips one at a time (size not gated or not idle-compiled), else None."""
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
    """Of ``waiting`` clips, how many share a denoise: the largest admitted size up to it, else 1; all if unsplit.
    ``state`` (the loaded model): a resident compiled load admits only the sizes it compiles in idle time."""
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
    """(frames, fps) as ``generate`` resolves them (defaults, frame lattice, H3's fixed fps), so batch keys match."""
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
    """Why Auto renders this shape serially (not in ``AUTO_SHAPES``), else None. None steps / frames = family default."""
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
    """Why ``scheduler.step`` draws noise each step, else None. Only the initial noise is per row (one generator
    each); a sampler that renoises every step from a shared stream would shift a clip's draws with the batch."""
    if scheduler is None:
        return None
    if getattr(scheduler, "per_row_noise", False):
        # Draws each row's step noise from that row's generator (a generator list): its solo draws.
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
    """A batch on a compiled or graph-captured load runs eager (``eager_render``): never a compile or a capture
    on a user's request. Needs ``torch.compiler.set_stance`` (torch 2.6+)."""
    try:
        import torch
        return callable(getattr(getattr(torch, "compiler", None), "set_stance", None))
    except Exception:  # noqa: BLE001
        return False


def eager_render(pipe: Any, compiled_ready: bool = False):
    """A batch never compiles or captures: CUDA graphs are bypassed, and compiled blocks replay idle-built graphs
    (``compiled_ready``) or run eager."""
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
        # set_stance is process wide: never under a background compile (image or video), as diffusion's
        # _batched_dynamo_off; one shared owner (process_stance) so out-of-order exits cannot leave it set.
        if compiled:
            from . import diffusion_batch_race, diffusion_bg_compile
            from .video_batch_compile import READY_STANCE
            if not diffusion_bg_compile.any_compiling():
                stance = diffusion_batch_race.process_stance(
                    READY_STANCE if compiled_ready else "force_eager"
                )
            else:
                # The batch shape would compile here: run eager on this thread only (the compile guards' signal).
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
    """Every denoiser (sub)module serving calls from a ``Module.compile`` slot."""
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
    """Low VRAM: the denoiser streams its weights for every call. The one placement measured faster batched, on
    Wan 2.2 5B (A100-40, 960x544x33, 12 steps, eager, CFG 5): a batch of 4 ran 1.65x to 1.72x the clips per
    minute of serial, every batched clip byte-identical to its solo render. The default group offload (its groups
    mostly stay on the card) measured 1.00x on the A100-40 and 0.78x to 0.92x on a T4; other tiers are unmeasured. On MPS / CPU Low VRAM plans
    ``offload_policy="none"`` (resident, unmeasured), so the policy must also move weights."""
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
    """Why this request renders alone, else None. A first frame alone batches on ``FIRST_FRAME_FAMILIES``."""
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
    """Only a second-expert family (cfg2_kwarg) reads guidance_2; elsewhere None, so it never splits a batch key."""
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
    """What every row of one denoise shares: the latent shape, the timestep grid and the guidance scale
    (and an audio stream's shift: LTX-2.5 steps its audio latents on their own grid), and the conditioning: a
    first-frame clip runs the image-to-video pipeline, so it never shares a denoise with a text-only one."""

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
    """One clip denoised in another clip's batch. ``outcome`` is its terminal progress record."""

    video_id: Optional[str]
    account_id: Optional[str]
    prompt: str
    negative_prompt: Optional[str]
    seed: Optional[int]
    cancel: threading.Event
    record_outcome: bool = True
    gen_kwargs: dict = field(default_factory = dict)
    outcome: Optional[dict] = None
    # Set once its clip is being saved: a Stop after that point is too late to discard it.
    closed: bool = False
    # The AccountContext that queued it: its clip and job outcome are persisted as this account, not the job's.
    account: Any = None
    # Its outcome is in its job store; a batch that ends records each rider not yet recorded.
    recorded: bool = False
    # Its own resolved first frame (PIL, on the batch's canvas) when the batch is image-to-video.
    first_frame: Any = None


@dataclass
class Forming:
    """The batch a started clip gathers while the queue hands over the compatible clips behind it."""

    key: tuple
    state: Any
    riders: list = field(default_factory = list)
    sealed: threading.Event = field(default_factory = threading.Event)
    limit: int = DEFAULT_MAX_ROWS
    # The job's own clip's Stop (begin_generate's event); the render watches every member's.
    leader_cancel: Optional[threading.Event] = None

    def room(self) -> bool:
        return not self.sealed.is_set() and 1 + len(self.riders) < self.limit


class AllCancelled:
    """A cancel event for the shared denoise: set only once every member asked to stop."""

    def __init__(
        self,
        leader: threading.Event,
        others: Callable[[], list],
        hard: Optional[Callable[[], bool]] = None,
    ) -> None:
        # The job's own clip's event: its Stop alone must not stop the riders.
        self.leader = leader
        self._others = others
        self._own = threading.Event()
        self._hard = hard

    def is_set(self) -> bool:
        if self._own.is_set():
            return True
        if self.leader.is_set() and all(event.is_set() for event in self._others()):
            return True
        return bool(self._hard is not None and self._hard())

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
    """One generator per row, seeded exactly as that clip's own render seeds its single generator."""
    import torch
    return [torch.Generator(device = device).manual_seed(int(seed)) for seed in seeds]


def _one_encoder_pass(encode: Any, rows: list) -> Any:
    """The encoder's scope for a batch's per-clip calls, else a no-op. An encoder with a per-row batch pass (LTX-2.5's
    worker: ``_unsloth_encode_rows``) is found through ``__wrapped__``; the prompt cache's ``is_cached`` probe drops the
    clips its cache answers, which never reach the encoder."""
    import contextlib

    probes = []
    fn = encode
    for _ in range(4):
        hook = getattr(fn, "_unsloth_encode_rows", None)
        if callable(hook):
            break
        probe = getattr(fn, "is_cached", None)
        wrapped = getattr(fn, "__wrapped__", None)
        # Only a wrapper known to pass the call through unchanged (the prompt cache) is looked behind.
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
    """While active, a batched ``pipe.encode_prompt`` (a prompt list) encodes each clip's prompt and negative prompt
    alone and stacks the results: the text encoder sees one prompt per call, exactly as in that clip's own render,
    so its embeddings carry no batch-shape difference (UMT5 is where batched Wan CFG renders were seen to drift)."""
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
            # Wan returns (embeds, negative embeds); LTX-2.5 adds each one's attention mask.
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
    """Build each row's noise and first-frame latent through its own one-clip ``prepare_latents`` call.
    Diffusers would otherwise encode the whole image batch once per generator."""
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
                # The same preprocessing the pipeline's __call__ gave the job's own image.
                one = pipe.video_processor.preprocess(picture, height = height, width = width).to(
                    image.device, dtype = image.dtype
                )
                call = dict(bound)
                call["generator"] = generator[i]
                call["latents"] = None if latents is None else latents[i : i + 1]
                rows.append(original(one, 1, **call))
            if expand:
                # (noise, first-frame latent, first-frame mask): the mask is one (1, ...) map for every row.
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
    """LTX-2.5 image-to-video: build each row's latents through its own one-clip ``prepare_latents`` call, with that
    clip's start frame in place of the call's one condition and that clip's generator. Each row gets its solo CRF
    round trip, canvas fit, VAE encode, first-frame overwrite and noise draw, in every stage. Stock Diffusers applies
    one condition list to the whole batch and draws its encode from ``generator[0]``."""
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
                # Another clip's start frame on this row would be silently wrong: render the clips alone instead.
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


# Kill switch: "0" keeps decoding every row in a batched video wave even after a row cancels mid-denoise.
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
    """``inner`` called one row at a time on a batch (tensor arguments with the batch's leading size are sliced
    with it, e.g. a per-row decode timestep), the results joined along the batch. When ``row_cancelled`` reports
    some (not all) rows stopped mid-denoise, those rows are not decoded: they are zero placeholders the export
    discards, and every other row decodes exactly as before."""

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
    """Per row, whether its decode is skipped: only when some but not all rows stopped (a batch with every row
    stopped, or none, decodes as before) and the kill switch is on."""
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
    """While active, a ``vae.decode`` of a batch decodes one clip at a time and joins the results, so the
    decode peak stays one clip's (decode is per request) and each clip's pixels come from a one-clip decode.
    A soundtrack's decoders (LTX-2.5's ``audio_vae.decode`` and ``vocoder``) run one clip at a time too."""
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
