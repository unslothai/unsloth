# SPDX-License-Identifier: AGPL-3.0-only
"""The lever matrix diffusion_mini runs per family. A cell = one load (options + env) and four renders (worker.py).

Each cell names the lever it isolates; ``tol`` is the stored per-lever tolerance its OUTPUT may move between base
and head before the cell is DIVERGED (0 = bit-identical: the same tree twice gives the same bytes; tiny copies are
deterministic). Levers whose kernels race / autotune on first use get a small tolerance on GPU.

``needs``: cuda (any GPU), bf16 (sm80+ / ROCm), fp8 (sm89+), 2gpu (two visible cards). A cell whose need is not met
is reported as not run (never a pass)."""

from __future__ import annotations

LORA = "__dmini_lora__"   # worker.py substitutes the family's generated tiny LoRA id
# Image LoRAs ride the request, so one load also renders: r4 = prompt A at half strength (must differ from r1: a
# stale prompt / conditioning cache keyed without the adapters returns r1's bytes), r5 = prompt A with no LoRA
# (must equal the default cell's r1: an adapter or a requires_grad / fused-weight state left behind moves it).
# r7 = the LoRA at weight 0 (must equal the default cell's r1: a baked adapter at weight 0 under compile once
# rendered different bytes). An omitted `loras` field is a route-level contract (/images/generate keeps the load's
# adapters; the engine reads omitted as none), so it belongs to the HTTP surface, not here.
LORA_EXTRA = [{"tag": "r4", "gen": {"loras": [[LORA, 0.5]]}}, {"tag": "r5", "gen": {"loras": []}},
              {"tag": "r7", "gen": {"loras": [[LORA, 0.0]]}}]

# id, load options, env, needs, output tolerance (max abs uint8 diff vs base), what it guards.
# changes_vs: the lever must MOVE the r1 output vs that cell of the same family (an adapter / quant scheme / cache
# that leaves the bytes identical did not run: NO_EFFECT). fbcache is judged by Studio's own skipped-step count.
# Time to first step under the tester's request pattern (R78, tester r11): one load, back-to-back new-prompt requests
# with no idle gap, then one after a short idle gap, each through Studio's HeapSettleMiddleware with generate-progress
# polls (worker.py ``b2b``). Blocking: FIRST_WAIT (a warm request's submit -> first step more than
# DMINI_FIRST_WAIT_MS over the cell's own median) and IN_REQUEST (deferred work or a background full GC ran inside a
# request window). Two families only: the pattern is host-side scheduling, not per-architecture.
B2B_FAMILIES = ("flux.2-klein", "qwen-image-2.1")
B2B = dict(id = "b2b", load = {}, b2b = {"b2b": 4, "max_b2b": 16, "gap_s": 1.0, "unit_s": 0.3, "poll_s": 0.05, "tail_px": 1024}, families = B2B_FAMILIES,
           why = "time to first step of back-to-back and after-idle requests: no host-side wait inside a request")
# The same pattern without the queued whole-step check: the idle GC alone (a drained check lengthens a request and
# so gives the GC a bigger window; here it has to stay out of short ones).
B2B_GC = dict(B2B, id = "b2b_gc", b2b = {**B2B["b2b"], "inject": False},
              why = "back-to-back requests with no deferred work: the post-load full GC stays out of every request")

# The batch race (GPU tier only: the idle race plans only loads with a CUDA card identity, and on a CPU tiny copy
# every batched row differs from its solo by 1 / 255 in the denoiser, so no race ever claims bit-exact rows there).
# race_req (R80, #20871): Studio's idle race on a `max` load (compile + CUDA graphs, where #20871 recorded graphs and
# compiled inside the race). ONE user render first: #20871 counted a canvas as served after one render although the
# load's second render (then the race's) still records its size-1 graph. A new-prompt request arrives mid-race, then
# two after it finished (worker.py
# ``race_req``). Blocking, head only: RACE_WORK (the race thread captured / compiled / queued CUTLASS work), FIRST_WAIT
# (mid / post1 first step > warm + DMINI_FIRST_WAIT_MS), IN_REQUEST (captures / compiles / deferred units inside those
# requests). race_live (R81, #20992): the owner's race on a dense eager load with the prompt cache on, then live
# new-prompt batches vs their solo replays: BATCH when the race promoted on bit-exact rows the live rows do not keep.
RACE_FAMILIES = ("flux.2-klein",)
RACE_REQ = dict(id = "race_req", load = {"speed_mode": "max"}, needs = ("cuda",), families = RACE_FAMILIES,
                env = {"UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE": "1", "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_IDLE_S": "1",
                       "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_MAX_S": "240"},
                race = {"kind": "req", "user": 1, "wait_running_s": 45, "mid_after_s": 2.0, "finish_s": 240, "px": 1024},
                why = "a request arriving mid idle batch race: no capture / compile / deferred unit makes it wait")
RACE_LIVE = dict(id = "race_live", load = {"speed_mode": "off", "transformer_quant": "none"}, needs = ("bf16",),
                 families = RACE_FAMILIES,
                 env = {"UNSLOTH_DIFFUSION_PROMPT_CACHE": "1", "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE": "0"},
                 race = {"kind": "live", "size": 2, "repeats": 3, "pairs": 2},
                 why = "a race verdict of bit-exact rows holds for live new-prompt batches")

# race_live runs on the CPU tier too: the CPU race cannot promote (no card identity to persist a verdict) and its
# batched rows are 1 / 255 off solo in the denoiser, but whether the race's batched arm encodes its rows (as live
# batches do) or takes them from solo-cached embeddings (#20992) is the same there: BATCH (race_live:cached_rows).
RACE_LIVE_CPU = {k: v for k, v in RACE_LIVE.items() if k != "needs"}

CPU_CELLS = [
    dict(id = "default", load = {}, why = "Studio's default levers (what a user gets)"),
    dict(id = "off", load = {"speed_mode": "off"}, why = "reference arm: no speed levers"),
    dict(id = "eager", load = {"speed_mode": "eager"}, why = "eager patches without compile"),
    dict(id = "fbcache", load = {"transformer_cache": "fbcache", "transformer_cache_threshold": 0.9},
         gen = {"steps": 8}, why = "step-skip / first-block cache lever"),
    dict(id = "lora", load = {"loras": [[LORA, 1.0]]}, changes_vs = "default", extra = LORA_EXTRA,
         why = "LoRA on: adapter really applied; strength change re-encodes; LoRA off restores the base bytes"),
    dict(id = "lora_off", load = {"speed_mode": "off", "loras": [[LORA, 1.0]]}, changes_vs = "off",
         why = "LoRA under an explicit speed Off: the unfused, bit-exact forward (never folded into the weights)"),
    B2B,
    B2B_GC,
    RACE_LIVE_CPU,
]

GPU_CELLS = [
    dict(id = "default", load = {}, why = "defaults: compile + CUDA graphs + auto precision per Studio policy"),
    dict(id = "off", load = {"speed_mode": "off"}, why = "reference arm: no speed levers"),
    dict(id = "max", load = {"speed_mode": "max"}, tol = 2, why = "max speed tier"),
    dict(id = "eager", load = {"speed_mode": "eager"}, why = "compile off"),
    dict(id = "nograph", load = {}, env = {"UNSLOTH_DIFFUSION_CUDA_GRAPHS": "0"}, why = "CUDA graphs off"),
    dict(id = "bf16", load = {"transformer_quant": "none", "speed_mode": "off"}, needs = ("bf16",),
         why = "bf16 weights"),
    dict(id = "int8", load = {"transformer_quant": "int8"}, needs = ("bf16",), tol = 2, changes_vs = "bf16",
         why = "int8 W8A8 weights"),
    dict(id = "fp8", load = {"transformer_quant": "fp8"}, needs = ("fp8",), tol = 2, changes_vs = "bf16",
         why = "fp8 weights"),
    dict(id = "balanced", load = {"memory_mode": "balanced"}, why = "offload tier: balanced"),
    dict(id = "lowvram", load = {"memory_mode": "low_vram"}, why = "offload tier: low VRAM (streamed)"),
    dict(id = "fbcache", load = {"transformer_cache": "fbcache", "transformer_cache_threshold": 0.9},
         gen = {"steps": 8}, why = "step-skip / first-block cache"),
    dict(id = "lora", load = {"loras": [[LORA, 1.0]]}, changes_vs = "default", extra = LORA_EXTRA, why = "LoRA on"),
    dict(id = "lora_off", load = {"speed_mode": "off", "transformer_quant": "none", "loras": [[LORA, 1.0]]},
         needs = ("bf16",), changes_vs = "bf16",
         why = "LoRA on dense bf16 under an explicit speed Off: unfused, bit-exact forward"),
    dict(id = "lora_int8", load = {"loras": [[LORA, 1.0]], "transformer_quant": "int8"}, needs = ("bf16",),
         tol = 2, changes_vs = "int8", why = "LoRA on an int8 denoiser"),
    dict(id = "two_gpu", load = {"gpu_ids": [0, 1]}, needs = ("2gpu",), why = "two-card path"),
    B2B,
    B2B_GC,
    RACE_REQ,
    RACE_LIVE,
]

# The GPU subset runs every GPU cell on these families and (default, off) on the rest, to stay < 30 min on a T4/L4.
# MiniMax-H3 video is CPU tier only: its per-request VRAM guard prices a render from the real model's constants
# (121 GB for 256x256x124 on the tiny copy), so every GPU cell is refused on any card. LTX-2.5 needs the
# transformers 5.15 sidecar (.venv_t5_510) in the Studio home. SDXL is a UNet: no int8 / fp8 cells.
GPU_CORE = ("flux.2-klein", "flux.3-klein", "qwen-image-2.1", "z-image", "krea-2", "wan2.2-ti2v-5b",
            "minimax-h3-image", "flux.1")
GPU_LIGHT = ("default", "off")


# max (a second full compile, ~100 s a family) and balanced (between resident and low_vram) only on request
# (--cells max,balanced): the default GPU subset must fit 30 min on one T4 / L4.
GPU_EXTENDED = ("max", "balanced", "two_gpu", "lora_int8")   # lora_int8 == lora where Auto already picks int8


def cells_for(tier: str, family: str, caps: dict, extended: bool = False) -> list:
    """The cells of ``family`` on this tier whose needs the host meets, plus the skipped ones (``skip`` set)."""
    src = CPU_CELLS if tier == "cpu" else GPU_CELLS
    if tier != "cpu" and not extended:
        src = [c for c in src if c["id"] not in GPU_EXTENDED or (c["id"] == "two_gpu" and caps.get("2gpu"))]
    if tier != "cpu" and family not in GPU_CORE and not extended:
        src = [c for c in src if c["id"] in GPU_LIGHT]
    src = [c for c in src if not c.get("families") or family in c["families"]]
    out = []
    for c in src:
        c = dict(c)
        missing = [n for n in c.get("needs", ()) if not caps.get(n)]
        if missing:
            c["skip"] = "needs " + ",".join(missing)
        out.append(c)
    return out
