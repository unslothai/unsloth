#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""One family's cells, in-process through Studio's own DiffusionBackend / VideoBackend (run by diffusion_mini.py).

    python worker.py --src TREE --family NAME --tiny DIR --cells JSON --out DIR [--device cpu|cuda]

Per cell: load the tiny copy with the cell's options, then four renders, every one at the family's smallest size:
  r1  prompt A, seed 1           cold: first denoise step, compile / capture on first use
  r2  prompt A, seed 1           warm repeat: must be bit-identical to r1 (determinism), steady step time
  r3  prompt B (new token length), seed 2   new prompt length: recompiles / new graph captures show up here
  rb  image only: prompts [A, B] seeds [1, 2] in ONE call (batch N=2), each row vs r1 / r3 (batching exactness)
and records for each: output sha256 + the array (npy), wall and per-step times (scheduler.step timestamps,
synchronised), dynamo counters (unique graphs, recompiles, graph breaks) as deltas, CUDA graph stats
(captures / replays / fallbacks), Studio's own statement of what engaged (status: speed_optims, offload_policy,
transformer_quant, attention backend, cfg batching, transformer_cache_stats), module counters any
core.inference module exposes (COUNTS / STATS dicts), a census of the denoiser's leaf module classes (an int8 /
fp8 Linear that silently stayed nn.Linear shows here), peak VRAM per render and the process's host RSS peak.
A cell with a ``b2b`` pattern (cells.py B2B, R78) instead runs the tester's request pattern through Studio's
HeapSettleMiddleware and records submit -> first step per request plus deferred-work / GC events (``Runner.b2b``).
One JSON line per cell to <out>/<family>.jsonl. Never raises past a cell: a cell error is recorded.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

PROMPT_A = "a red cube on a wooden table"
# B is ~120 tokens: past CLIP's 77, past the 64-row text buckets Studio pads to (a new bucket = new graphs / races
# where a regression re-records), and far from A's length.
PROMPT_B = ("a small blue teapot on a marble kitchen counter next to a window, morning light, film photo, "
            "shallow depth of field, soft shadows, a wooden spoon and two lemons beside it, steam rising from the "
            "spout, a linen towel folded on the left, copper pans hanging on the tiled wall behind, a potted basil "
            "plant on the sill, raindrops on the glass, warm and cool tones balanced, 35mm lens, high detail, "
            "natural colors, quiet domestic scene, early autumn, a cat sleeping on a chair in the background, "
            "a calendar on the wall, a bowl of apples, a vintage radio, and a stack of cookbooks with worn spines")


def jsonable(v, depth = 0):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if depth > 5:
        return str(v)[:200]
    if isinstance(v, dict):
        return {str(k): jsonable(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [jsonable(x, depth + 1) for x in list(v)[:64]]
    if hasattr(v, "model_dump"):
        return jsonable(v.model_dump(), depth + 1)
    if hasattr(v, "__dict__") and depth < 3 and type(v).__module__ != "torch":
        return {k: jsonable(x, depth + 1) for k, x in vars(v).items() if not k.startswith("_")}
    return str(v)[:200]


class Steps:
    """Per-step timestamps from the resident scheduler's step(); a CUDA sync makes them device time."""

    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.marks: list = []
        self.denoise_start = None
        self.threads: set = set()   # threads that ran a denoiser call / step (Studio may render on its own thread)
        # race cells: a callable that is True for a call the idle batch race made (never a request's first step)
        self.ignore = None
        self.ignored = 0   # denoiser calls / steps the ignore callable dropped (the race's own renders)

    def _ignored(self) -> bool:
        try:
            hit = bool(self.ignore is not None and self.ignore())
        except Exception:  # noqa: BLE001
            hit = False
        self.ignored += hit
        return hit

    def mark(self):
        if self._ignored():
            return
        if self.cuda:
            import torch
            torch.cuda.synchronize()
        self.marks.append(time.perf_counter())
        self.threads.add(threading.get_ident())

    def wrap(self, pipe):
        sched = getattr(pipe, "scheduler", None)
        if sched is None or getattr(sched, "_dmini_wrapped", False):
            return
        orig = sched.step   # an instance-level step Studio installed stays in the chain
        steps, owner = self, sched

        def step(s, *a, **k):
            # Bound to the scheduler, so a deepcopy (LTX-2 copies the video scheduler for audio) rebinds to the
            # copy: the copy steps itself and never marks; only the resident scheduler's steps are timed.
            out = orig(*a, **k) if s is owner else type(s).step(s, *a, **k)
            if s is owner:
                steps.mark()
            return out
        try:
            import types
            sched.step = types.MethodType(step, sched)
            sched._dmini_wrapped = True
        except Exception:  # noqa: BLE001
            pass
        den = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        if den is not None and hasattr(den, "register_forward_pre_hook") and not getattr(den, "_dmini_hooked", False):
            def pre(mod, args):
                if steps._ignored():
                    return
                steps.threads.add(threading.get_ident())
                if steps.denoise_start is None:
                    if steps.cuda:
                        import torch
                        torch.cuda.synchronize()
                    steps.denoise_start = time.perf_counter()
            den.register_forward_pre_hook(pre)
            den._dmini_hooked = True

    def reset(self):
        self.marks, self.denoise_start = [], None

    def durations(self) -> list:
        if not self.marks:
            return []
        start = self.denoise_start if self.denoise_start is not None else self.marks[0]
        pts = [start] + self.marks
        return [round(b - a, 5) for a, b in zip(pts, pts[1:])]


def dynamo_counters() -> dict:
    try:
        from torch._dynamo.utils import counters
        return {"unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
                "calls_captured": int(counters["stats"].get("calls_captured", 0)),
                "recompiles": int(sum(counters["recompiles"].values())) if "recompiles" in counters else 0,
                "graph_breaks": int(sum(counters["graph_break"].values())),
                "frames_ok": int(counters["frames"].get("ok", 0))}
    except Exception:  # noqa: BLE001
        return {}


def module_counters() -> dict:
    out = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith("core.inference.") or mod is None:
            continue
        for attr in ("COUNTS", "STATS"):
            v = getattr(mod, attr, None)
            if isinstance(v, dict) and v and all(isinstance(x, (int, float)) for x in v.values()):
                out[f"{name.rsplit('.', 1)[-1]}.{attr}"] = {str(k): v[k] for k in v}
    return out


def census(pipe) -> dict:
    den = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if den is None or not hasattr(den, "modules"):
        return {}
    c = collections.Counter()
    for m in den.modules():
        if not any(True for _ in m.children()):
            c[type(m).__name__] += 1
    out = dict(sorted(c.items()))
    out["_class"] = type(den).__name__
    out["_compiled"] = bool(getattr(den, "_orig_mod", None) is not None or "OptimizedModule" in type(den).__name__)
    try:
        p = next(den.parameters())
        out["_dtype"], out["_device"] = str(p.dtype).replace("torch.", ""), str(p.device.type)
    except Exception:  # noqa: BLE001
        pass
    return out


def graph_stats(state) -> dict:
    try:
        from core.inference import diffusion_cuda_graph as cg
        s = cg.stats(getattr(state, "cuda_graphs", ()) or ())
        return {k: s.get(k) for k in ("graphs", "captures", "replays", "eager_calls", "fallbacks", "invalidations",
                                      "cap_skips", "planned_eager", "poisoned", "capture_error")}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}"}


ENGAGE_KEYS = ("family", "device", "dtype", "offload_policy", "speed_mode", "speed_optims", "transformer_quant",
               "text_encoder_quant", "attention_backend", "transformer_cache", "memory_mode", "cfg_batch",
               "request_batching", "multi_gpu", "bg_compile", "resolved")


def host_peak_mib() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents = True, exist_ok = True)
        backend = str(Path(a.src).resolve() / "studio" / "backend")
        sys.path.insert(0, backend)
        os.chdir(backend)
        import torch
        self.torch = torch
        self.cuda = torch.cuda.is_available() and a.device != "cpu"
        from core.inference.diffusion import DiffusionBackend
        from core.inference import video as V
        self.captured: dict = {}
        orig = V.VideoBackend._encode_mp4
        cap = self.captured

        def grab(video_frames, fps, audio, pipe, **k):
            cap[threading.get_ident()] = video_frames
            return orig(video_frames, fps, audio, pipe, **k)
        V.VideoBackend._encode_mp4 = staticmethod(grab)
        self.kind = a.kind
        self.engine = V.VideoBackend() if a.kind == "video" else DiffusionBackend()
        self.steps = Steps(self.cuda)

    def wait_ready(self, timeout = 900):
        t0 = time.time()
        null_since = None
        while True:
            p = self.engine.load_progress() or {}
            ph = p.get("phase")
            if ph == "ready":
                return
            if ph == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if ph is None:
                null_since = null_since or time.time()
                if time.time() - null_since > 30:
                    raise RuntimeError("load ended without a model or an error")
            if time.time() - t0 > timeout:
                raise TimeoutError(f"load not ready in {timeout}s: {p}")
            time.sleep(0.1)

    def to_array(self, res):
        import numpy as np
        if self.kind == "video":
            frames = self.captured.pop(threading.get_ident(), None)
            if frames is None:
                return None
            arr = np.asarray(frames)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            return [arr]
        out = []
        for img in res.get("images") or []:
            if hasattr(img, "convert"):
                out.append(np.asarray(img.convert("RGB")))
            elif isinstance(img, (bytes, bytearray)):
                import io
                from PIL import Image
                out.append(np.asarray(Image.open(io.BytesIO(img)).convert("RGB")))
            elif isinstance(img, str):
                import base64
                import io
                from PIL import Image
                out.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1]))).convert("RGB")))
        return out

    def render(self, cell_dir: Path, tag: str, params: dict) -> dict:
        import numpy as np
        torch = self.torch
        state = getattr(self.engine, "_state", None)
        pipe = getattr(state, "pipe", None)
        if pipe is not None:
            self.steps.wrap(pipe)
        self.steps.reset()
        d0 = dynamo_counters()
        g0 = graph_stats(state)
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        rec: dict = {"tag": tag}
        try:
            res = self.engine.generate(**params)
        except Exception as e:  # noqa: BLE001
            rec.update(error = f"{type(e).__name__}: {str(e)[:600]}", tb = traceback.format_exc()[-2500:])
            return rec
        if self.cuda:
            torch.cuda.synchronize()
        rec["wall_s"] = round(time.perf_counter() - t0, 4)
        rec["step_s"] = self.steps.durations()
        arrs = self.to_array(res) or []
        rec["shapes"] = [list(x.shape) for x in arrs]
        rec["sha"] = [hashlib.sha256(x.tobytes()).hexdigest()[:16] for x in arrs]
        rec["std"] = [round(float(x.astype(np.float32).std()), 3) for x in arrs]
        files = []
        for i, x in enumerate(arrs):
            p = cell_dir / f"{tag}_{i}.npy"
            np.save(p, x)
            files.append(p.name)
        rec["files"] = files
        d1 = dynamo_counters()
        rec["dynamo"] = {k: d1.get(k, 0) - d0.get(k, 0) for k in d1}
        g1 = graph_stats(getattr(self.engine, "_state", None))
        rec["graphs"] = {k: (g1[k] - (g0.get(k) or 0)) if isinstance(g1.get(k), int) and not isinstance(g1.get(k), bool)
                         else g1.get(k) for k in g1}
        if self.cuda:
            rec["vram_peak_mib"] = round((torch.cuda.max_memory_allocated() - base_alloc) / 2**20, 1)
            rec["vram_alloc_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
        rec["host_peak_mib"] = host_peak_mib()
        try:   # Studio's own per-render engagement record (fbcache computed / skipped, ...), when the tree keeps one
            from core.inference import diffusion as D
            eng = getattr(D, "_RENDER_ENGAGEMENT", None)
            p_ = getattr(getattr(self.engine, "_state", None), "pipe", None)
            if eng is not None and p_ is not None:
                rec["render_engagement"] = jsonable(eng.get(p_))
        except Exception:  # noqa: BLE001
            pass
        meta = {k: v for k, v in res.items() if k not in ("images", "mp4_bytes")}
        rec["meta"] = {k: jsonable(meta.get(k)) for k in ("offload_policy", "denoiser_offload", "speed_mode",
                                                           "attention_backend", "transformer_cache",
                                                           "transformer_quant", "active_loras", "warmup_render",
                                                           "cfg_batch", "batched", "step_skip") if k in meta}
        return rec

    def b2b(self, cell: dict, base: dict) -> dict:
        """The tester r11 pattern (R78): after the load, back-to-back new-prompt requests with no idle gap, then one
        request after a short idle gap, each a POST through Studio's own HeapSettleMiddleware while a client polls
        generate-progress (GET) every 50 ms, as the Image tab does. The POST runs ``generate()`` (it takes the
        generation slot and the int8 defer render guard, as the /images/generate route does) on an executor thread,
        then encodes the PNG response. Per request: submit -> first denoiser call (ms). Events: every unit of
        deferred work (diffusion_int8_cutlass_defer.schedule) and every explicit full GC off the request thread,
        with their times, so the compare can tell which ran inside a request window.

        Deferred work needs a CUTLASS race, which tiny row counts never reach. So, unless ``inject`` is off, the cell
        queues the real ``diffusion_int8_gemm._queue_step`` (the sustained whole-step check #20201 added) after the
        first render, as its ``_arm_step_watch`` hook does, with only its GPU measurement stubbed: each pair is a
        ``unit_s`` sleep and there is no stored verdict. Whether the queue drains it into the next back-to-back
        request is then the tree's own scheduling (#20813 made it idle-only)."""
        import asyncio
        import base64
        import concurrent.futures as cf
        import contextvars
        import functools
        import gc
        import io
        import statistics
        torch = self.torch
        pat = cell.get("b2b") or {}
        n_b2b = int(pat.get("b2b", 4))
        gap_s = float(pat.get("gap_s", 1.0))
        unit_s = float(pat.get("unit_s", 0.3))
        poll_s = float(pat.get("poll_s", 0.05))
        max_b2b = int(pat.get("max_b2b", 16))
        tail_px = int(pat.get("tail_px", 1024))
        out: dict = {"n_b2b": n_b2b, "gap_s": gap_s, "unit_s": unit_s, "events": [], "requests": []}
        ev = out["events"]
        T0 = time.perf_counter()
        now = lambda: round((time.perf_counter() - T0) * 1000, 1)   # noqa: E731  ms since the cell's start
        req_threads: set = set()
        restore: list = []
        # thread idents are recycled once a thread exits: an earlier cell's render thread id can come back as the
        # settle GC thread and read as a request thread. This cell's own render threads live until its end.
        self.steps.threads.clear()

        def patch(mod, name, val):
            restore.append((mod, name, getattr(mod, name)))
            setattr(mod, name, val)

        # explicit collections (settle GC and any other gc.collect) with the calling thread; automatic gen-2 too
        orig_collect = gc.collect

        def collect(*a, **k):
            t0 = now()
            try:
                return orig_collect(*a, **k)
            finally:
                th = threading.current_thread()
                ev.append({"kind": "gc", "t0": t0, "t1": now(), "thread": th.name,
                           "request_thread": th.ident in req_threads or th.ident in self.steps.threads,
                           "caller": sys._getframe(1).f_globals.get("__name__", "?")})
        patch(gc, "collect", collect)
        auto: dict = {}

        def gc_cb(phase, info):
            if info.get("generation") != 2:
                return
            if phase == "start":
                auto[threading.get_ident()] = now()
            elif threading.get_ident() in auto:
                ev.append({"kind": "gc_auto", "t0": auto.pop(threading.get_ident()), "t1": now(),
                           "thread": threading.current_thread().name})
        gc.callbacks.append(gc_cb)
        # deferred work: time every unit any caller queues
        try:
            from core.inference import diffusion_int8_cutlass_defer as defer
        except Exception as e:  # noqa: BLE001
            defer = None
            out["defer"] = f"unavailable: {type(e).__name__}"
        if defer is not None:
            orig_schedule = defer.schedule

            def timed(fn, label):
                def run(*a, **k):
                    t0 = now()
                    try:
                        return fn(*a, **k)
                    finally:
                        ev.append({"kind": "deferred", "what": label, "t0": t0, "t1": now(),
                                   "thread": threading.current_thread().name})
                return run

            def schedule(index, units, logger, before, after, *a, **k):
                label = f"cuda:{index} " + ("idle-only" if k.get("drain") is False else "drainable")
                return orig_schedule(index, [timed(u, label) for u in units], logger, timed(before, label + " before"),
                                     after, *a, **k)
            patch(defer, "schedule", schedule)
        # the sustained whole-step check, real queueing, stubbed measurement
        IDX = 97   # no real card: never touches a real plan
        inject = pat.get("inject", True) and defer is not None
        out["inject"] = "off" if not inject else "pending"
        if inject:
            try:
                from core.inference import diffusion_int8_cutlass as cut
                from core.inference import diffusion_int8_gemm as g8
                for name in ("_queue_step", "_arm_step_watch", "_step_mix", "_step_sig", "_step_stored", "_step_unit",
                             "_CUT_MIX", "_CUT_STEP_QUEUED"):
                    getattr(g8, name)
                patch(cut, "step_check_enabled", lambda: True)
                patch(g8, "_arm_step_watch", lambda *a, **k: None)
                patch(g8, "_step_mix", lambda index: [("dmini", 1)])
                patch(g8, "_step_sig", lambda mix: "dmini")
                patch(g8, "_step_stored", lambda index, sig: None)
                patch(g8, "_step_unit", lambda index, state, logger: (time.sleep(unit_s), 0)[1])
                g8._CUT_MIX[IDX] = {"dmini": True}
                g8._CUT_STEP_QUEUED.pop(IDX, None)

                def queue_check():
                    ok = g8._queue_step(IDX, None, defer.current_owner() or 0)
                    ev.append({"kind": "queued_check", "t0": now(), "t1": now(), "ok": bool(ok),
                               "thread": threading.current_thread().name})
                defer.after_render(queue_check, 0)
                out["inject"] = "armed"
            except Exception as e:  # noqa: BLE001
                out["inject"] = f"unavailable: {type(e).__name__}: {str(e)[:200]}"
        try:
            from core.inference.diffusion_gc_settle import HeapSettleMiddleware
        except Exception as e:  # noqa: BLE001
            HeapSettleMiddleware = None
            out["settle"] = f"unavailable: {type(e).__name__}"
        pipe = getattr(getattr(self.engine, "_state", None), "pipe", None)
        if pipe is not None:
            self.steps.wrap(pipe)
        ex = cf.ThreadPoolExecutor(max_workers = 2, thread_name_prefix = "dmini-route",
                                   initializer = lambda: req_threads.add(threading.get_ident()))
        engine, steps = self.engine, self.steps

        def encode(res):
            # The route's response: base64 PNGs. Encoded at the tester's 1024^2 so the response tail (generate done,
            # response not sent: the window where #20650's GC landed in 9 of 26 cases) has the route's real length.
            parts = []
            for img in (res or {}).get("images") or []:
                if hasattr(img, "save"):
                    if tail_px and max(img.size) < tail_px:
                        img = img.resize((tail_px, tail_px))
                    b = io.BytesIO()
                    img.save(b, format = "PNG")
                    parts.append(base64.b64encode(b.getvalue()).decode())
            return json.dumps({"images": parts}).encode()

        async def app(scope, receive, send):
            loop = asyncio.get_running_loop()
            if scope["method"] == "POST":
                call = functools.partial(contextvars.copy_context().run, engine.generate, **scope["dmini_params"])
                try:
                    res = await loop.run_in_executor(ex, call)
                    body = await loop.run_in_executor(ex, encode, res)
                    scope["dmini_res"] = res
                except Exception as e:  # noqa: BLE001
                    scope["dmini_error"] = f"{type(e).__name__}: {str(e)[:400]}"
                    body = b"{}"
            else:
                body = json.dumps(jsonable(engine.generate_progress())).encode()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": body, "more_body": False})

        mw = HeapSettleMiddleware(app) if HeapSettleMiddleware is not None else app

        async def noop(message):
            return None

        async def request(tag, params, gap_before):
            done = asyncio.Event()

            async def poller():
                while not done.is_set():
                    await mw({"type": "http", "method": "GET", "path": "/api/inference/images/generate-progress"},
                             None, noop)
                    try:
                        await asyncio.wait_for(done.wait(), poll_s)
                    except asyncio.TimeoutError:
                        pass
            steps.reset()
            scope = {"type": "http", "method": "POST", "path": "/api/inference/images/generate",
                     "dmini_params": params}
            t_submit = time.perf_counter()
            pt = asyncio.create_task(poller())
            try:
                await mw(scope, None, noop)
            finally:
                done.set()
                await pt
            t_done = time.perf_counter()
            r = {"tag": tag, "gap_before_s": gap_before, "t0": round((t_submit - T0) * 1000, 1),
                 "t1": round((t_done - T0) * 1000, 1), "wall_ms": round((t_done - t_submit) * 1000, 1)}
            if scope.get("dmini_error"):
                r["error"] = scope["dmini_error"]
            if steps.denoise_start is not None:
                r["first_step_ms"] = round((steps.denoise_start - t_submit) * 1000, 1)
            if steps.marks:
                r["first_step_end_ms"] = round((steps.marks[0] - t_submit) * 1000, 1)
            res = scope.get("dmini_res") or {}
            arrs = self.to_array(res) or []
            r["sha"] = [hashlib.sha256(x.tobytes()).hexdigest()[:16] for x in arrs]
            return r

        colors = ["red", "blue", "green", "yellow", "white", "black", "brown", "orange"]
        shapes = ["cube", "ball", "cone", "box"]

        try:
            from core.inference import diffusion_gc_settle as settle
            armed = settle.armed
        except Exception:  # noqa: BLE001
            armed = lambda: False   # noqa: E731

        async def scenario():
            async def one(i, tag, gap):
                if gap:
                    await asyncio.sleep(gap)
                # every request a new prompt of the same token length (no new length bucket: no recompile)
                p = {**base, "prompt": f"a {colors[i % 8]} {shapes[i // 8 % 4]} on a wooden table", "seed": 1 + i}
                out["requests"].append(await request(tag, p, gap))
            await one(0, "cold", 0.0)
            # Back to back: at least n_b2b, and on while the post-load GC is still owed (it lands at the first moment
            # the tree lets it: inside a request, or only once the client pauses), up to max_b2b.
            i = 0
            while i < n_b2b or (armed() and i < max_b2b):
                i += 1
                await one(i, f"b{i}", 0.0)
            out["gc_owed_after_b2b"] = bool(armed())
            await one(i + 1, "g1", gap_s)
            await asyncio.sleep(0.5)   # a GC the last request owed lands now, outside every window

        try:
            asyncio.run(scenario())
        finally:
            ex.shutdown(wait = True)
            if inject:
                try:
                    defer.cancel(timeout = 10.0)
                except Exception:  # noqa: BLE001
                    pass
            for mod, name, val in reversed(restore):
                setattr(mod, name, val)
            try:
                gc.callbacks.remove(gc_cb)
            except ValueError:
                pass
            if inject:
                try:
                    g8._CUT_MIX.pop(IDX, None)
                    g8._CUT_STEP_QUEUED.pop(IDX, None)
                except Exception:  # noqa: BLE001
                    pass
        warm = [r["first_step_ms"] for r in out["requests"][1:] if r.get("first_step_ms") is not None]
        out["steady_ms"] = round(statistics.median(warm), 1) if warm else None
        if self.cuda:
            torch.cuda.synchronize()
        return out

    # ------------------------------------------------------------ batch race cells (R80, R81)

    def _post(self, params: dict) -> dict:
        """One /images/generate POST the way the route runs it: through HeapSettleMiddleware when the tree has it (its
        work tracking is what preempts the idle race), ``generate()`` on a route executor thread. Times are
        perf_counter seconds; ``first_step_ms`` = submit -> the request's first denoiser call (race calls ignored)."""
        import asyncio
        import concurrent.futures as cf
        import contextvars
        import functools
        try:
            from core.inference.diffusion_gc_settle import HeapSettleMiddleware
        except Exception:  # noqa: BLE001
            HeapSettleMiddleware = None
        engine, steps = self.engine, self.steps
        ex = cf.ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "dmini-route")

        async def app(scope, receive, send):
            loop = asyncio.get_running_loop()
            call = functools.partial(contextvars.copy_context().run, engine.generate, **scope["dmini_params"])
            try:
                scope["dmini_res"] = await loop.run_in_executor(ex, call)
            except Exception as e:  # noqa: BLE001
                scope["dmini_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}", "more_body": False})

        mw = HeapSettleMiddleware(app) if HeapSettleMiddleware is not None else app

        async def noop(message):
            return None

        pipe = getattr(getattr(engine, "_state", None), "pipe", None)
        if pipe is not None:
            steps.wrap(pipe)
        steps.reset()
        scope = {"type": "http", "method": "POST", "path": "/api/inference/images/generate", "dmini_params": params}
        t0 = time.perf_counter()
        try:
            asyncio.run(mw(scope, None, noop))
        finally:
            ex.shutdown(wait = True)
        t1 = time.perf_counter()
        r = {"t0": t0, "t1": t1, "wall_ms": round((t1 - t0) * 1000, 1)}
        if scope.get("dmini_error"):
            r["error"] = scope["dmini_error"]
        if steps.denoise_start is not None:
            r["first_step_ms"] = round((steps.denoise_start - t0) * 1000, 1)
        arrs = self.to_array(scope.get("dmini_res") or {}) or []
        r["sha"] = [hashlib.sha256(x.tobytes()).hexdigest()[:16] for x in arrs]
        return r

    def _race_marks(self):
        """Hooks: every CUDA graph capture_begin, dynamo compile start, Triton JIT compile and deferred CUTLASS unit,
        with its perf_counter time, thread and whether the idle batch race made it. Returns (events, restore)."""
        import importlib
        ev: list = []
        restore: list = []

        def racing() -> bool:
            m = sys.modules.get("core.inference.diffusion_batch_idle_race")
            try:
                return bool(m is not None and m.racing()) or threading.current_thread().name == "unsloth-batch-idle-race"
            except Exception:  # noqa: BLE001
                return False

        def add(kind, what = ""):
            ev.append({"kind": kind, "t": time.perf_counter(), "thread": threading.current_thread().name,
                       "racing": racing(), "what": what})
        torch = self.torch
        try:
            cls = torch.cuda.CUDAGraph
            real = cls.capture_begin

            def capture_begin(g, *a, **k):
                add("capture")
                return real(g, *a, **k)
            cls.capture_begin = capture_begin
            restore.append(lambda: setattr(cls, "capture_begin", real))
        except Exception:  # noqa: BLE001
            pass
        try:
            from torch._dynamo.callback import callback_handler

            def on_start(*a, **k):
                add("compile")
            callback_handler.register_start_callback(on_start)
            cbs = getattr(callback_handler, "start_callbacks", None)
            if cbs is None:
                cbs = getattr(callback_handler, "_start_callbacks", [])
            restore.append(lambda: cbs.remove(on_start) if on_start in cbs else None)
        except Exception:  # noqa: BLE001
            pass
        try:
            jit = importlib.import_module("triton.runtime.jit")
            real_do = jit.JITFunction._do_compile

            def _do_compile(fn, *a, **k):
                add("triton_compile", getattr(fn, "__name__", "?"))
                return real_do(fn, *a, **k)
            jit.JITFunction._do_compile = _do_compile
            restore.append(lambda: setattr(jit.JITFunction, "_do_compile", real_do))
        except Exception:  # noqa: BLE001
            pass
        try:
            from core.inference import diffusion_int8_cutlass_defer as defer
            orig = defer.schedule

            def schedule(index, units, *a, **k):
                add("deferred", f"cuda:{index} x{len(list(units or ()))}")
                return orig(index, units, *a, **k)
            defer.schedule = schedule
            restore.append(lambda: setattr(defer, "schedule", orig))
        except Exception:  # noqa: BLE001
            pass
        return ev, restore

    def _race_shape(self, gen: dict) -> tuple:
        """(steps, guidance) a request that leaves them out renders with: the idle race's own shape on trees that have
        one, else the family's."""
        state = getattr(self.engine, "_state", None)
        f = getattr(self.engine, "_idle_race_defaults", None)
        if callable(f) and state is not None:
            try:
                s, g = f(state)
                return int(s), float(g)
            except Exception:  # noqa: BLE001
                pass
        return int(gen.get("steps") or 4), float(gen.get("guidance") or 1.0)

    def race_req(self, cell: dict, base: dict) -> dict:
        """R80 (#20871): Studio's idle batch race must never make a request wait. ``user`` renders (cells.py: one) at
        the race's shape (1024x1024, the load's default steps / guidance), Studio idle for the cell's IDLE_S, and once the race
        is running a new-prompt request (``mid``) arrives; then the race resumes and finishes, and two more requests
        (``post1`` / ``post2``) follow. Records submit -> first step per request and every graph capture / dynamo
        compile / Triton compile / deferred CUTLASS unit with its thread. A tree without the idle race runs the same
        requests after the same idle spell."""
        import statistics
        pat = cell.get("race") or {}
        wait_running_s = float(pat.get("wait_running_s", 45))
        finish_s = float(pat.get("finish_s", 240))
        steps_, guidance = self._race_shape(base)
        req = {**{k: v for k, v in base.items() if k not in ("width", "height", "steps", "guidance")},
               "width": int(pat.get("px", 1024)), "height": int(pat.get("px", 1024)), "steps": steps_,
               "guidance": guidance}
        out: dict = {"shape": {k: req[k] for k in ("width", "height", "steps", "guidance")}, "requests": [],
                     "race_states": []}
        try:
            from core.inference import diffusion_batch_idle_race as race
        except Exception as e:  # noqa: BLE001
            race = None
            out["race"] = f"absent: {type(e).__name__}"
        self.steps.ignore = (lambda: race.racing() or threading.current_thread().name == "unsloth-batch-idle-race") \
            if race is not None else None
        ev, restore = self._race_marks()
        T0 = time.perf_counter()
        rel = lambda t: round((t - T0) * 1000, 1)   # noqa: E731
        colors = ["red", "blue", "green", "yellow", "white", "black", "brown", "orange"]

        def state():
            if race is None:
                return {}
            try:
                return race.status()
            except Exception as e:  # noqa: BLE001
                return {"state": f"error {type(e).__name__}"}

        def note(tag):
            s = state()
            out["race_states"].append({"at": tag, "ms": rel(time.perf_counter()),
                                       **{k: s.get(k) for k in ("state", "reason", "sizes", "aborts", "runs")}})
            return s

        def send(i, tag):
            r = self._post({**req, "prompt": f"a {colors[i % 8]} cube on a wooden table", "seed": 100 + i})
            r = {"tag": tag, **{k: (rel(v) if k in ("t0", "t1") else v) for k, v in r.items()}}
            out["requests"].append(r)
            note(tag)
            return r
        try:
            for i in range(int(pat.get("user", 3))):
                send(i, f"u{i + 1}")
            t_idle = time.perf_counter()
            running = False
            if race is not None:
                while time.perf_counter() - t_idle < wait_running_s:
                    if state().get("state") == "running":
                        running = True
                        break
                    if state().get("state") in ("measured", "skipped"):
                        break
                    time.sleep(0.01)
                note("wait_running")
                if running:   # the request lands on the race's first render (where #20871 recorded its graphs)
                    t_run = time.perf_counter()
                    seen = self.steps.ignored
                    while time.perf_counter() - t_run < float(pat.get("mid_after_s", 2.0)):
                        if any(e["racing"] for e in ev) or self.steps.ignored > seen \
                                or state().get("state") != "running":
                            break
                        time.sleep(0.002)
                    out["mid_after_running_ms"] = round((time.perf_counter() - t_run) * 1000, 1)
            else:
                time.sleep(float(os.environ.get("UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_IDLE_S", "1")) + 1.0)
            out["race_running_at_mid"] = running
            send(3, "mid")
            if race is not None:
                t_f = time.perf_counter()
                while time.perf_counter() - t_f < finish_s:
                    s = state().get("state")
                    if s in ("measured", "skipped", "none"):
                        break
                    time.sleep(0.05)
            note("race_end")
            send(4, "post1")
            send(5, "post2")
        finally:
            for f in reversed(restore):
                try:
                    f()
                except Exception:  # noqa: BLE001
                    pass
            self.steps.ignore = None
        warm = [r["first_step_ms"] for r in out["requests"] if r["tag"] in ("u2", "u3", "post1", "post2")
                and r.get("first_step_ms") is not None]
        out["steady_ms"] = round(min(warm), 1) if warm else None
        out["steady_median_ms"] = round(statistics.median(warm), 1) if warm else None
        out["events"] = [{**e, "t": rel(e["t"])} for e in ev]
        if self.cuda:
            self.torch.cuda.synchronize()
        return out

    def race_live(self, cell: dict, base: dict) -> dict:
        """R81 (#20992): the owner's batch race (``POST /images/batching/race``, the backend's ``batch_race``) at the
        family's small shape, then live new-prompt batches the way the route's coalescer runs them (one
        ``generate(prompts=[...], seeds=[...])`` under ``batch_rows(k)``) and each row's solo replay. A race verdict that
        says its rows are bit-exact (rows_exact / quality_gate "bit-exact") must hold for those live rows."""
        pat = cell.get("race") or {}
        size = int(pat.get("size", 2))
        req = {**base, "steps": max(int(base.get("steps") or 4), 4)}
        shape = {k: req.get(k) for k in ("width", "height", "steps", "guidance")}
        out: dict = {"shape": shape, "size": size}
        # Text-encoder forwards per phase (rows per call): the race's batched arm must encode rows the way a live
        # new-prompt batch does (one multi-row call), not take them from solo-cached embeddings (#20992).
        te_rows: dict = {"race": [], "live": [], "solo": []}
        te_keys: dict = {"race": [], "live": [], "solo": []}
        phase = ["race"]
        hooks = []
        pipe = getattr(getattr(self.engine, "_state", None), "pipe", None)
        for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            te = getattr(pipe, attr, None)
            if te is None or not hasattr(te, "register_forward_pre_hook"):
                continue

            def pre(mod, args, kwargs):
                x = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else kwargs.get("inputs_embeds")
                if x is None and args:
                    x = args[0]
                n = int(x.shape[0]) if hasattr(x, "shape") and len(x.shape) else None
                te_rows[phase[0]].append(n)
                # Each row's token ids without padding (attention mask), so a prompt encoded alone and the same
                # prompt as a row of a batch share one key whatever the padding length.
                try:
                    m = kwargs.get("attention_mask")
                    keys = []
                    for i in range(n or 0):
                        ids = x[i] if m is None else x[i][m[i].bool()]
                        keys.append(hashlib.sha1(ids.detach().cpu().numpy().tobytes()).hexdigest()[:12])
                    te_keys[phase[0]].append(keys)
                except Exception:  # noqa: BLE001 - inputs_embeds or an unusual call: no row keys
                    te_keys[phase[0]].append(None)
            try:
                hooks.append(te.register_forward_pre_hook(pre, with_kwargs = True))
            except Exception:  # noqa: BLE001
                pass
        out["te_rows"] = te_rows
        out["te_keys"] = te_keys
        race = getattr(self.engine, "batch_race", None)
        if race is None:
            out["race"] = "absent"
        else:
            try:
                rep = race(width = int(req["width"]), height = int(req["height"]), steps = int(req["steps"]),
                           guidance = float(req.get("guidance") or 1.0), sizes = (size,),
                           repeats = int(pat.get("repeats", 3)), accuracy = True)
                v = ((rep or {}).get("sizes") or {})
                v = v.get(size) or v.get(str(size)) or {}
                out["verdict"] = {k: jsonable(v.get(k)) for k in (
                    "promoted", "serves", "quality_gate", "rows_exact", "b_exact", "replay_exact", "replay_max_abs",
                    "neighbour_exact", "arm", "persisted", "skipped", "failed", "memory_refused", "speedup")
                    if k in v}
                out["race"] = "ran"
            except Exception as e:  # noqa: BLE001
                out["race"] = f"refused: {type(e).__name__}: {str(e)[:300]}"
        try:
            out["policy"] = jsonable(self.engine.request_batching())
        except Exception as e:  # noqa: BLE001
            out["policy"] = f"error {type(e).__name__}"
        try:
            from core.inference.diffusion_cuda_graph import batch_rows
        except Exception:  # noqa: BLE001
            batch_rows = None
        import contextlib
        import numpy as np
        pairs = []
        live = [("a small brass telescope on a desk by a map", "a sailboat on a calm sea at dawn, watercolor"),
                ("a stack of pancakes with berries and syrup", "a snowy mountain village with warm lights")]
        seeds = [(501, 502), (503, 504)]
        for (pa, pb), (sa, sb) in zip(live[:int(pat.get("pairs", 2))], seeds):
            rec: dict = {"prompts": [pa, pb], "seeds": [sa, sb]}
            try:
                phase[0] = "live"
                with batch_rows(size) if batch_rows is not None else contextlib.nullcontext():
                    res = self.engine.generate(**{**req, "prompt": pa, "prompts": [pa, pb], "seeds": [sa, sb],
                                                  "batch_size": 2})
                rows = self.to_array(res) or []
                phase[0] = "solo"
                solo = [(self.to_array(self.engine.generate(**{**req, "prompt": p, "seed": s})) or [None])[0]
                        for p, s in ((pa, sa), (pb, sb))]
                rec["max_abs"] = [int(np.abs(r.astype(np.int16) - s.astype(np.int16)).max())
                                  if r is not None and s is not None and r.shape == s.shape else None
                                  for r, s in zip(rows, solo)]
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            pairs.append(rec)
        for h in hooks:
            h.remove()
        out["live"] = pairs
        return out

    def install_lora(self, family: str) -> str:
        """Copy the tiny copy's generated LoRA into Studio's local LoRA folder; returns its catalog id."""
        import shutil
        src = Path(self.a.tiny) / "dmini_lora.safetensors"
        if not src.exists():
            raise FileNotFoundError(f"{src} missing (diffusion_mini.py builds it before the workers)")
        from core.inference.diffusion_lora import loras_dir
        lid = "dmini_" + "".join(ch if ch.isalnum() else "_" for ch in family)
        dst = loras_dir() / f"{lid}.safetensors"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        return lid

    def cell(self, family: str, cell: dict, gen: dict, load_extra: dict) -> dict:
        torch = self.torch
        cid = cell["id"]
        cell_dir = self.out / family / cid
        cell_dir.mkdir(parents = True, exist_ok = True)
        rec: dict = {"family": family, "cell": cid, "opts": cell.get("load", {}), "env": cell.get("env", {})}
        old_env = {k: os.environ.get(k) for k in cell.get("env", {})}
        os.environ.update({k: str(v) for k, v in cell.get("env", {}).items()})
        t0 = time.perf_counter()
        try:
            kw = {**load_extra, **cell.get("load", {})}
            if kw.get("loras"):
                kw["loras"] = [tuple(x) for x in kw["loras"]]
                if any(x[0] == "__dmini_lora__" for x in kw["loras"]):
                    lid = self.install_lora(family)
                    kw["loras"] = [(lid if x[0] == "__dmini_lora__" else x[0], float(x[1])) for x in kw["loras"]]
            # Image LoRAs ride the request AND the load: a quantized (int8 / fp8) build takes adapters only at load
            # (LoraReloadRequiredError otherwise), a dense one applies the request's selection.
            gen_loras = list(kw.get("loras") or []) if self.kind == "image" else None
            self.engine.begin_load(self.a.tiny, local_files_only = True, **kw)
            self.wait_ready()
            rec["load_s"] = round(time.perf_counter() - t0, 3)
            st = self.engine.status() or {}
            rec["engaged"] = {k: jsonable(st.get(k)) for k in ENGAGE_KEYS if k in st}
            rec["census"] = census(getattr(getattr(self.engine, "_state", None), "pipe", None))
            g = dict(gen)
            g.update(cell.get("gen", {}))
            base = {k: v for k, v in g.items() if k not in ("prompt", "seed")}
            if gen_loras:
                base["loras"] = gen_loras
            if cell.get("b2b") is not None:   # time to first step under the tester's request pattern (R78)
                rec["b2b"] = self.b2b(cell, base)
                rec["renders"] = []
                rec["counters"] = module_counters()
            elif (cell.get("race") or {}).get("kind") in ("req", "live"):   # the batch race cells (R80, R81)
                fn = self.race_req if cell["race"]["kind"] == "req" else self.race_live
                rec["race"] = fn(cell, base)
                rec["renders"] = []
                rec["counters"] = module_counters()
            else:
                renders = [("r1", {**base, "prompt": PROMPT_A, "seed": 1}),
                           ("r2", {**base, "prompt": PROMPT_A, "seed": 1}),
                           ("r3", {**base, "prompt": PROMPT_B, "seed": 2})]
                for ex in cell.get("extra") or []:   # extra renders (LoRA strength change, LoRA off, ...)
                    if ex.get("kind", "image") != self.kind:
                        continue
                    pr = {**base, "prompt": PROMPT_A, "seed": 1, **(ex.get("gen") or {})}
                    for k in ex.get("drop") or ():
                        pr.pop(k, None)
                    if "loras" in pr:
                        lid = self.install_lora(family)
                        pr["loras"] = [(lid if x[0] == "__dmini_lora__" else x[0], float(x[1])) for x in pr["loras"]]
                    renders.append((ex["tag"], pr))
                edit = any(g.get(k) for k in ("init_image", "reference_images", "mask_image"))
                if self.kind == "image" and cell.get("batch", True) and not edit:   # a prompts list is txt2img only
                    renders.append(("rb", {**base, "prompt": PROMPT_A, "prompts": [PROMPT_A, PROMPT_B], "seeds": [1, 2],
                                           "batch_size": 2}))
                rec["renders"] = [self.render(cell_dir, tag, p) for tag, p in renders]
                st = self.engine.status() or {}
                rec["engaged_after"] = {k: jsonable(st.get(k)) for k in ENGAGE_KEYS if k in st}
                rec["cache_stats"] = jsonable(st.get("transformer_cache_stats"))
                rec["counters"] = module_counters()
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:800]}"
            rec["tb"] = traceback.format_exc()[-3000:]
        finally:
            try:
                self.engine.unload() if hasattr(self.engine, "unload") else None
            except Exception as e:  # noqa: BLE001
                rec["unload_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            import gc
            gc.collect()
            if self.cuda:
                torch.cuda.empty_cache()
        rec["cell_s"] = round(time.perf_counter() - t0, 2)
        return rec


def harness_on_path() -> None:
    """This harness's own studio_regress first on sys.path (a $WORKSPACE may hold an older one without dmini/), the
    workspace after it."""
    root = str(Path(__file__).resolve().parents[2])
    if sys.path[:1] != [root]:
        sys.path.insert(0, root)
    ws = os.environ.get("WORKSPACE")
    if ws and ws not in sys.path:
        sys.path.append(ws)


def main(argv = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required = True)
    p.add_argument("--family", required = True)
    p.add_argument("--kind", default = "image")
    p.add_argument("--tiny", required = True)
    p.add_argument("--cells", required = True, help = "JSON: {gen, load, cells: [{id, load, env, gen, batch}]}")
    p.add_argument("--out", required = True)
    p.add_argument("--device", default = "auto")
    a = p.parse_args(argv)
    spec = json.loads(Path(a.cells).read_text()) if os.path.exists(a.cells) else json.loads(a.cells)
    r = Runner(a)
    try:   # a family's runtime redirects (Fam.setup, e.g. HiDream's TE4 -> the tiny Llama), before the first load
        harness_on_path()
        from studio_regress.dmini import families  # noqa: F401
        from studio_regress.dmini.tiny import FAMILIES
        fam = FAMILIES.get(a.family)
        if fam is not None and fam.setup is not None:
            fam.setup(a.tiny)
    except Exception as e:  # noqa: BLE001
        print(f"[worker] family setup failed: {type(e).__name__}: {e}", flush = True)
    out = Path(a.out) / f"{a.family}.jsonl"
    with open(out, "a") as fh:
        for cell in spec["cells"]:
            rec = r.cell(a.family, cell, spec.get("gen", {}), spec.get("load", {}))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"[worker] {a.family}/{cell['id']}: {'ERROR ' + rec['error'][:200] if rec.get('error') else 'ok'} "
                  f"({rec.get('cell_s')} s)", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
