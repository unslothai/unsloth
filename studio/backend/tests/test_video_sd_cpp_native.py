# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import io
import json
import os
import stat
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("av")

from core.inference import (
    sd_cpp_args,
    torch_free,
    video as v,
    video_cpu_host,
    video_sd_cpp as native,
)
from core.inference.sd_cpp_args import (
    SdCppClipParams,
    SdCppModelFiles,
    build_clip_request,
    build_sd_cpp_clip_command,
)
from core.inference.native_unused_settings import unused_settings, VIDEO_SPEEDS
from core.inference.torch_free import TorchRequiredError
from core.inference.video_families import detect_video_family

try:
    from ._whole_model_files import write_whole
except ImportError:
    from _whole_model_files import write_whole

WAN5B = ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf")
WAN_MOE = (
    "QuantStack/Wan2.2-T2V-A14B-GGUF",
    "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
)
WAN21 = ("city96/Wan2.1-T2V-14B-gguf", "wan2.1-t2v-14b-Q2_K.gguf")
LTX23 = ("unsloth/LTX-2.3-GGUF", "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf")
LTX23_DEV = ("unsloth/LTX-2.3-GGUF", "ltx-2.3-22b-dev-Q4_K_M.gguf")
LTX25 = ("unsloth/LTX-2.5-GGUF", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf")
LTX25_DEV = ("unsloth/LTX-2.5-GGUF", "ltx-2.5-22b-dev-Q4_K_M.gguf")
LTX23_VARIANT = ("embeddings_connectors", "vae", "audio_vae")
REAL_HOST_DEVICE, REAL_ACCELERATOR = native.host_device, native._native_accelerator

_FAKE_CLI = """#!{python}
import json, os, sys, time
args = sys.argv[1:]
if "--help" in args:
    print("--mode run mode, one of [img_gen, vid_gen]\\n  --high-noise-diffusion-model --embeddings-connectors")
    print("  --audio-vae --moe-boundary --sigmas --hires-sigmas --lossless-video --diffusion-model")
if "--help" in args and os.environ.get("FAKE_SD_SAMPLERS"):
    print("  --sampling-method   sampling method, one of [" + os.environ["FAKE_SD_SAMPLERS"] + "],")
if "--help" in args or "--version" in args:
    print("stable-diffusion.cpp version test"); raise SystemExit(0)
with open({log!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
opt = lambda name: args[args.index(name) + 1] if name in args else None
mode = os.environ.get("FAKE_SD_CLI", "")
if mode == "oom" and "--offload-to-cpu" not in args:
    print("ggml_metal: error: out of memory"); raise SystemExit(1)
if mode == "slow decode" and "--temporal-tiling" not in args:
    print("vk::Queue::submit: ErrorDeviceLost"); raise SystemExit(1)
if opt("--preview-path"):
    with open(opt("--preview-path"), "wb") as f:
        f.write(b"RIFF" + (4).to_bytes(4, "little") + b"WEBP")
scale = 2 if "--hires" in args else 1
w, h, frames = int(opt("--width")) * scale, int(opt("--height")) * scale, int(opt("--video-frames"))
print("[INFO] generate_video %dx%dx%d" % (w, h, frames))
print("\\r  |==>  | 1/%s - 1.50s/it\\033[K" % opt("--steps"), end = "", flush = True)
time.sleep(30 if mode == "slow" else 0)
import av, numpy as np
with av.open(opt("--output"), "w") as out:
    s = out.add_stream("rawvideo", rate = int(opt("--fps"))); s.width, s.height, s.pix_fmt = w, h, "bgr24"
    a = out.add_stream("pcm_s16le", rate = 48000, layout = "stereo") if opt("--audio-vae") else None
    for i in range(frames):
        out.mux(s.encode(av.VideoFrame.from_ndarray(np.full((h, w, 3), i, np.uint8), format = "bgr24")))
    out.mux(s.encode(None))
    if a is not None:
        sound = av.AudioFrame.from_ndarray(np.zeros((1, 9600), np.int16), format = "s16", layout = "stereo")
        sound.sample_rate = 48000
        out.mux(a.encode(sound)); out.mux(a.encode(None))
"""

_FAKE_SERVER = """#!{python}
import base64, io, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
args = sys.argv[1:]
if "--help" in args or "--version" in args:
    raise SystemExit(0)
opt = lambda name: args[args.index(name) + 1] if name in args else None
mode = os.environ.get("FAKE_SD_SERVER", "")
def note(kind, value):
    with open({log!r}, "a") as f:
        f.write(json.dumps([kind, value, os.getpid()]) + "\\n")
note("start", args)
if mode == "oom" and "--offload-to-cpu" not in args:
    print("ggml_metal: error: out of memory"); raise SystemExit(1)
job = {{}}
def clip(req):
    import av, numpy as np
    scale = 2 if req.get("hires", {{}}).get("enabled") else 1
    w, h = req["width"] * scale, req["height"] * scale
    out = io.BytesIO()
    with av.open(out, "w", format = "avi") as box:
        s = box.add_stream("rawvideo", rate = req["fps"]); s.width, s.height, s.pix_fmt = w, h, "bgr24"
        for _ in range(req["video_frames"]):
            box.mux(s.encode(av.VideoFrame.from_ndarray(np.full((h, w, 3), (60, 200, 30), np.uint8), format = "bgr24")))
        box.mux(s.encode(None))
    return base64.b64encode(out.getvalue()).decode()
def run(req):
    steps = req["sample_params"]["sample_steps"]
    print("[INFO] generate_video %dx%dx%d" % (req["width"], req["height"], req["video_frames"]), flush = True)
    print("  |==>  | 1/%d - 1.50s/it" % steps, flush = True)
    job["preview"] = {{"pass": 0, "step": 1, "total_steps": steps, "b64_json": "UE5H"}}
    if mode == "die":
        time.sleep(0.2); os._exit(9)
    if mode == "lost" or (mode == "slow decode" and not req.get("vae_tiling_params")):
        print("ltx_video_vae graph execution failed on Vulkan0: vk::Queue::submit: ErrorDeviceLost", flush = True)
        job.update(status = "failed", error = {{"code": "generation_failed", "message": "vk::Queue::submit: ErrorDeviceLost"}}); return
    until = time.time() + (30 if mode == "slow" else 0.3)
    while time.time() < until and not job.get("cancel"):
        time.sleep(0.02)
    if job.get("cancel"):
        job.update(status = "cancelled", error = {{"code": "cancelled", "message": ""}}); return
    if mode == "fail":
        job.update(status = "failed", error = {{"code": "generation_failed", "message": "bad latent"}}); return
    print("sampling completed", flush = True)
    print("[I] decode_first_stage completed, taking 40.00s --- video.cpp:1323", flush = True)
    job.update(status = "completed", result = {{"output_format": "avi_raw", "b64_json": clip(req)}})
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, body, code = 200):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/sdcpp/v1/capabilities":
            sampling = {{}} if mode == "old" else {{"custom_sigmas": []}}
            on = dict.fromkeys(("init_image", "end_image", "high_noise_sample_params"), True)
            samplers = os.environ.get("FAKE_SERVER_SAMPLERS", "euler").split(",")
            return self.out({{"samplers": samplers, "features_by_mode": {{"vid_gen": on}}, "output_formats_by_mode": {{"vid_gen": ["avi", "avi_raw"]}},
                "defaults_by_mode": {{"vid_gen": {{"hires": {{}}, "moe_boundary": 0.875, "strength": 0.75, "sample_params": sampling}}}}}})
        self.out(job if "/jobs/" in self.path else {{"data": []}})
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if mode == "leaving" and sum('["start"' in line for line in open({log!r})) == 1:
            self.close_connection = True; return
        if self.path.endswith("/cancel"):
            job["cancel"] = True; return self.out(job)
        req = json.loads(body); note("job", req); job.clear(); job.update(id = "j1", status = "generating")
        threading.Thread(target = run, args = (req,), daemon = True).start(); self.out(job, 202)
# HTTPServer reverse-resolves the bind address before it can accept a readiness probe.
with ThreadingTCPServer(("127.0.0.1", int(opt("--listen-port"))), H) as server:
    server.serve_forever()
"""


@pytest.fixture(autouse = True)
def _no_torch(monkeypatch):
    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    for module in (v, native):
        monkeypatch.setattr(module, "torch_absent", lambda: True)
    v._video_family_capabilities.cache_clear()
    monkeypatch.setattr(native, "host_device", lambda: "mps")
    monkeypatch.setattr(sd_cpp_args, "metal_placement_flags", lambda _offload: [])
    monkeypatch.setattr(sd_cpp_args, "mmap_flags", lambda *_a, **_k: [])
    yield
    v._video_family_capabilities.cache_clear()


def _fam(pick):
    return v._detect_load_family(pick[0], pick[1], None)


def _wait(check):
    deadline = time.monotonic() + 30
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.02)


LOW = WAN_MOE[1].replace("High", "Low")
WAN21_VAE = {"t5xxl": "umt5-xxl-encoder-Q", "vae": "wan_2.1_vae.safetensors"}
EXPERTS = {"diffusion_model": LOW, "high_noise_diffusion_model": WAN_MOE[1], **WAN21_VAE}


@pytest.mark.parametrize(
    "pick, companions",
    [
        (WAN5B, {"t5xxl": "umt5-xxl-encoder-Q8_0.gguf", "vae": "VAE/Wan2.2_VAE.safetensors"}),
        (WAN21, WAN21_VAE),
        (WAN_MOE, EXPERTS),
        ((WAN_MOE[0], LOW), EXPERTS),
        (LTX23, {"llm": "", **dict.fromkeys(LTX23_VARIANT, "-distilled_")}),
        (LTX23_DEV, {"llm": "", **dict.fromkeys(LTX23_VARIANT, "-dev_")}),
        (LTX25, {"llm": "", "vae": "", "audio_vae": "", "hires_upscaler": "x2"}),
        (LTX25_DEV, {"llm": "", "vae": "", "audio_vae": ""}),
    ],
)
def test_the_file_set_of_each_family(pick, companions):
    listed = native.native_files(_fam(pick), *pick)
    files = {f.role: f.filename for f in listed}
    assert listed[0].filename == pick[1] and set(files) == {"diffusion_model", *companions}
    assert all(name in files[role] for role, name in companions.items()), files


@pytest.mark.parametrize("low", [LOW, LOW.replace("LowNoise/", "HighNoise/")])
def test_a_local_expert_finds_its_partner_in_either_folder_layout(tmp_path, monkeypatch, low):
    for name in (WAN_MOE[1], low):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        write_whole(tmp_path / name)
    monkeypatch.setattr(
        "utils.models.model_config._registered_custom_model_root", lambda _path: tmp_path
    )
    files = native.native_files(_fam(WAN_MOE), str(tmp_path / WAN_MOE[1]), None)
    found = {f.role: f.repo for f in files}
    assert found["diffusion_model"] == str(tmp_path / low)
    assert found["high_noise_diffusion_model"] == str(tmp_path / WAN_MOE[1])


def test_a_local_folder_that_carries_a_companion_is_read_in_place(tmp_path):
    for name in (WAN5B[1], "VAE/Wan2.2_VAE.safetensors"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok = True)
        path.write_bytes(b"x")
    files = native.native_files(_fam(WAN5B), str(tmp_path), WAN5B[1])
    assert {f.role: f.repo for f in files} == {
        "diffusion_model": str(tmp_path),
        "vae": str(tmp_path),
        "t5xxl": native._UMT5_REPO,
    }


def _hub(files):
    def model_info(repo, **_):
        sizes = {f.filename: 1000 + i for i, f in enumerate(files) if f.repo == repo}
        siblings = [
            SimpleNamespace(rfilename = n, size = size, lfs = None, blob_id = n)
            for n, size in sizes.items()
        ]
        return SimpleNamespace(sha = "c0ffee", siblings = siblings)

    return lambda **_: SimpleNamespace(model_info = model_info)


def test_the_download_plan_lists_every_file_with_its_size(monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    files = native.native_files(_fam(LTX23), *LTX23)
    cached = files[1].filename
    monkeypatch.setattr(
        DiffusionBackend,
        "_hub_file_is_loadable",
        staticmethod(lambda _repo, name, *_a: name == cached),
    )
    monkeypatch.setattr("huggingface_hub.HfApi", _hub(files))
    plan = v.VideoBackend().download_plan(LTX23[0], gguf_filename = LTX23[1])
    listed = {name for entry in plan["entries"] for name in entry["files"]}
    assert listed == {f.filename for f in files} - {cached}
    assert plan["required_bytes"] > plan["total_bytes"] == sum(e["bytes"] for e in plan["entries"])
    lead = next(e for e in plan["entries"] if e["checkpoint"])
    assert (lead["repo_id"], lead["gguf_filename"]) == LTX23
    monkeypatch.setattr("huggingface_hub.HfApi", _hub(()))
    plan = v.VideoBackend().download_plan(WAN5B[0], gguf_filename = WAN5B[1])
    assert plan["plan_failed"] is True and plan["entries"] == []


def _argv(
    pick,
    frames = 33,
    steps = 20,
    guidance = 5.0,
    guidance_2 = None,
    **kw,
):
    fam = _fam(pick)
    fields = {f.role: f"/m/{f.filename}" for f in native.native_files(fam, *pick)}
    upscaler = fields.pop("hires_upscaler", None)
    runtime = native.NativeVideoRuntime(
        engine = None,
        files = SdCppModelFiles(**fields),
        offload_flags = (),
        distilled = "distilled" in pick[1],
        hires_upscaler = upscaler,
    )
    call = dict(prompt = "a cat", negative_prompt = None, width = 832, height = 480, fps = 16, seed = 7)
    call |= dict(frames = frames, steps = steps, guidance = guidance, guidance_2 = guidance_2)
    params, total = native.clip_params(
        SimpleNamespace(family = fam, pipe = runtime),
        **{**call, "flow_shift": fam.default_flow_shift, **kw},
    )
    cmd = build_sd_cpp_clip_command("sd-cli", runtime.files, params, output_path = "/o.avi")
    return cmd, total


def _opts(cmd, *flags):
    return [cmd[cmd.index(flag) + 1] for flag in flags]


def test_wan_commands():
    cmd, total = _argv(WAN5B, prompt = "a cat<lora:/etc/x:1>", negative_prompt = "bad", init_img = "/f")
    assert _opts(cmd, "--mode", "--prompt", "--negative-prompt") == ["vid_gen", "a cat", "bad"]
    assert _opts(cmd, "--width", "--height", "--video-frames") == ["832", "480", "33"]
    assert (
        _opts(cmd, "--flow-shift", "--cfg-scale", "--init-img") == ["8", "5", "/f"] and total == 20
    )
    absent = {"--llm", "--audio-vae", "--end-img", "--strength", "--moe-boundary", "--hires"}
    assert not absent & set(cmd)
    cmd, total = _argv(WAN_MOE, guidance = 4.0, guidance_2 = 3.0)
    low, high = _opts(cmd, "--diffusion-model", "--high-noise-diffusion-model")
    assert "LowNoise" in low and "HighNoise" in high and total == 20
    scales = ("--high-noise-cfg-scale", "--cfg-scale")
    assert _opts(cmd, *scales, "--moe-boundary", "--flow-shift") == ["4", "3", "0.875", "5"]
    assert _opts(_argv(WAN_MOE, guidance = 3.5)[0], *scales) == ["3.5", "3.5"]


@pytest.mark.parametrize(
    "pick, steps, guidance", [(WAN5B, 20, 5.0), (WAN_MOE, 20, 3.5), (WAN5B, 4, 1.0)]
)
def test_wan_takes_the_step_grid_of_its_makers(monkeypatch, pick, steps, guidance):
    cmd = _argv(pick, steps = steps, guidance = guidance)[0]
    assert _opts(cmd, "--sampling-method", "--scheduler") == ["euler", "simple"]
    monkeypatch.setenv("UNSLOTH_SD_CPP_FAMILY_SCHEDULER", "0")
    assert "--scheduler" not in _argv(pick, steps = steps, guidance = guidance)[0]


def test_ltx_keeps_its_own_step_grid():
    for pick in (LTX23, LTX25):
        assert "--scheduler" not in _argv(pick, steps = 8, guidance = 1.0)[0]


def test_the_engine_server_gets_the_step_grid_too():
    files = SdCppModelFiles(
        diffusion_model = "/m/low.gguf", high_noise_diffusion_model = "/m/high.gguf"
    )
    params = SdCppClipParams(
        "a cat", 832, 480, 33, steps = 20, moe_boundary = 0.875, scheduler = "simple"
    )
    request = build_clip_request(files, params)
    assert request["sample_params"]["scheduler"] == "simple" and request["moe_boundary"] == 0.875
    assert (
        "scheduler"
        not in build_clip_request(files, replace(params, scheduler = None))["sample_params"]
    )


def test_ltx_commands():
    from core.inference.video_ltx2 import LTX23_DISTILLED_SIGMAS

    size = dict(width = 1280, height = 704)
    cmd, total = _argv(LTX23, steps = 8, guidance = 1.0, init_img = "/f.png", end_img = "/l.png")
    connectors, audio, sigmas = _opts(cmd, "--embeddings-connectors", "--audio-vae", "--sigmas")
    assert "distilled_embeddings_connectors" in connectors and "distilled_audio_vae" in audio
    assert [float(s) for s in sigmas.split(",")] == [*LTX23_DISTILLED_SIGMAS, 0.0]
    assert _opts(cmd, "--strength", "--end-img") == ["1", "/l.png"] and total == 8
    assert "--flow-shift" not in cmd and "--hires" not in cmd
    for pick, steps in ((LTX23, 12), (LTX23_DEV, 8), (LTX25_DEV, 30)):
        cmd, total = _argv(pick, steps = steps, **size)
        assert "--sigmas" not in cmd and "--hires" not in cmd and total == steps
        assert _opts(cmd, "--width", "--height") == ["1280", "704"]
    cmd, total = _argv(LTX25, steps = 8, guidance = 1.0, **size)
    assert _opts(cmd, "--width", "--height") == ["640", "352"] and "--hires" in cmd
    assert _opts(cmd, "--hires-upscalers-dir", "--hires-upscaler", "--hires-sigmas") == [
        "/m/latent_upscale_models",
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0",
        "0.85,0.725,0.421875,0.0",
    ]
    assert total == 8 + 3


TWO_EXPERTS = [
    ("|==| 3/9 - 900.00MB/s", (None, None)),
    ("|==| 1/2 - 1.00s/it", (None, None)),
    ("[INFO] generate_video 832x480x33", ("denoise", None)),
    ("|==| 2/2 - 1.00s/it", ("denoise", 2)),
    ("[INFO] sampling(high noise) completed, taking 2.00s", ("denoise", 2)),
    ("|==| 1/18 - 2.00it/s", ("denoise", 3)),
    ("[INFO] sampling completed, taking 2.00s", ("decode", 20)),
    ("|==| 1/40 - 1.00s/it", ("decode", 20)),
]
REFINE = [
    ("[INFO] generate_video 640x352x121 -> latent upscale", ("denoise", None)),
    ("|==| 8/8 - 1.00s/it", ("denoise", 8)),
    ("[INFO] sampling completed, taking 2.00s", ("denoise", 8)),
    ("|==| 1/3 - 1.00s/it", ("denoise", 9)),
    ("[INFO] sampling(latent upscale) completed, taking 2.00s", ("decode", 11)),
]


@pytest.mark.parametrize("total, refine, lines", [(20, False, TWO_EXPERTS), (11, True, REFINE)])
def test_progress_counts_every_pass_and_no_loading_bar(total, refine, lines):
    seen = {}
    parser = native.ClipProgress(total, seen.update, refine = refine)
    for line, expected in lines:
        parser.feed(line)
        assert (seen.get("phase"), seen.get("step")) == expected, line


# Copied from the engine's own output.
IN_TILES = [
    ("[V] processing 6 tiles --- tiling.cpp:365", None),
    ("[V] LTX VAE temporal tile 2/3: latent frames [3, 7), overlap=1 --- ltx_vae.hpp:1336", None),
    ("  |####          |  26/84 -  29.39MB/s", None),
    ("  |========>     | 1/6 -  33.31s/it - ETA 02:46", 1 / 6),
    ("  |=============| 6/6 -  31.79s/it", 1.0),
]
IN_PIECES = [
    ("[V] LTX VAE temporal tile 1/4: latent frames [0, 4), overlap=0 --- ltx_vae.hpp:1336", 0.0),
    ("[V] wan_vae temporal tile 3/4: input frames [6, 10) --- vae.hpp:72", 0.5),
]
IN_ONE_PIECE = [("[V] wan_vae compute buffer size: 10420.75 MB(VRAM) on Vulkan0", None)]


@pytest.mark.parametrize("lines", [IN_TILES, IN_PIECES, IN_ONE_PIECE])
def test_a_decode_shows_the_part_the_engine_reports_and_the_time_it_runs(monkeypatch, lines):
    backend = v.VideoBackend()
    now = [100.0]
    monkeypatch.setattr(native.time, "monotonic", lambda: now[0])
    backend._gen = {"active": True, "total": 4}
    parser = native.ClipProgress(4, backend._gen.update)
    for line in (
        "generate_video 64x64x33",
        "|==| 4/4 - 1.00s/it",
        "sampling completed, taking 4.00s",
    ):
        parser.feed(line)
    seconds = 0
    for line, part in lines:
        now[0], seconds = now[0] + 30, seconds + 30
        parser.feed(line)
        seen = backend.generate_progress()
        assert (seen["phase"], seen["phase_seconds"]) == ("decode", seconds)
        assert seen.get("phase_fraction") == part, line
        assert seen["eta_seconds"] == (pytest.approx(seconds / part - seconds) if part else None)


def test_the_measured_decode_time_of_the_last_clip_is_in_the_estimate_of_the_next(
    served, monkeypatch
):
    make = dict(prompt = "x", width = 64, height = 64, num_frames = 5, steps = 2)
    seen = []
    parser = native.ClipProgress

    class Seen(parser):
        def __init__(self, total, publish, **kw):
            def noted(**given):
                seen.append(given)
                publish(**given)

            super().__init__(total, noted, **kw)

    monkeypatch.setattr(native, "ClipProgress", Seen)

    def estimates(**kw):
        seen.clear()
        served.backend.generate(**{**make, **kw})
        step = next(s for s in seen if s.get("step") == 1)
        decode = next(s for s in seen if s["phase"] == "decode")
        assert step["eta_without_decode"] is (step["eta_seconds"] < 30)
        return step["eta_seconds"] > 30, decode.get("phase_expected_s")

    served.load(WAN5B)
    assert estimates() == (False, None)
    assert estimates() == (True, 40.0)
    assert estimates(num_frames = 9) == (False, None)


@pytest.mark.parametrize(
    "repo, filename, message",
    [
        ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", None, "Pick a GGUF version"),
        ("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled.safetensors", "Pick a GGUF"),
        ("unsloth/LTX-2-GGUF", "ltx-2-19b-dev-Q4_K_M.gguf", "LTX-2.0 needs PyTorch"),
    ],
)
def test_a_pick_that_needs_torch_is_refused_plainly(repo, filename, message):
    with pytest.raises(TorchRequiredError, match = message):
        v.VideoBackend().validate_load_request(repo, gguf_filename = filename)


def test_with_torch_these_families_stay_on_the_pipelines(monkeypatch):
    h3 = detect_video_family("minimax-h3")
    assert native.native_family(h3, "gguf") is h3
    monkeypatch.setattr(native, "torch_absent", lambda: False)
    for pick in (WAN5B, WAN_MOE, LTX23, LTX25):
        fam = detect_video_family(pick[0])
        assert native.runs_natively(fam, "gguf") is False
        assert native.native_family(fam, "gguf") is fam
        native.refuse_without_torch(fam, "pipeline", pick[0])


def test_an_old_user_supplied_build_is_refused_by_name(monkeypatch):
    from core.inference import sd_cpp_backend, sd_cpp_engine

    monkeypatch.setattr(native, "_native_accelerator", lambda: "auto")
    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", lambda **_: "/opt/sd-cli")
    monkeypatch.setattr(sd_cpp_backend, "usable_or_recorded_failure", lambda b, *_a: b)
    monkeypatch.setattr(sd_cpp_engine.SdCppEngine, "version", lambda self: "v")
    monkeypatch.setattr(sd_cpp_args, "sd_cpp_supports_flag", lambda _b, flag: flag != "--audio-vae")
    with pytest.raises(RuntimeError, match = "too old for ltx-2 .*--audio-vae"):
        native._find_binary(_fam(LTX23), allow_install = False, card = None)
    assert native._find_binary(_fam(WAN5B), allow_install = False, card = None) == "/opt/sd-cli"


@pytest.fixture
def engine(monkeypatch, tmp_path):
    from core.inference import sd_cpp_backend
    from utils import hf_xet_fallback

    log = tmp_path / "argv.jsonl"
    cli = tmp_path / "sd-cli"
    cli.write_text(_FAKE_CLI.format(python = sys.executable, log = str(log)))
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    if os.name == "nt":
        pytest.skip(reason = "Windows cannot execute the test CLI via its POSIX shebang")
    monkeypatch.setattr(native, "_native_accelerator", lambda: "auto")
    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", lambda **_: str(cli))
    monkeypatch.setattr(native, "_publish_expected_bytes", lambda *_a: None)
    monkeypatch.setattr(video_cpu_host, "cpu_video_host_capacity_mib", lambda *_a: 64 * 1024)

    def fetch(_repo, filename, *_a, **_k):
        path = tmp_path / "models" / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        write_whole(path)
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fetch)
    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *_a, **_k: None)
    backend = v.VideoBackend()

    def load(pick, **kw):
        backend.begin_load(pick[0], gguf_filename = pick[1], **kw)
        _wait(lambda: backend._loading is None or backend._loading.error)
        return backend.status()

    def argv():
        return [json.loads(line) for line in log.read_text().splitlines()]

    yield SimpleNamespace(backend = backend, load = load, argv = argv, cli = cli)
    backend.unload()


def _png():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (320, 180), (200, 30, 30)).save(out, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_status_after_a_native_load_is_truthful(engine):
    status = engine.load(WAN5B, transformer_cache = "static", speed_mode = "max")
    assert (status["engine"], status["device"], status["gguf_variant"]) == (
        "sd_cpp",
        "mps",
        "Q4_K_M",
    )
    assert status["loaded"] and status["supports_first_frame"]
    for refused in ("last_frame", "references", "video_continuation"):
        assert status[f"supports_{refused}"] is False
    for name in ("transformer_cache", "speed_mode"):
        assert status["resolved"][name]["status"] == "unsupported"
    assert status["native_unused_settings"] == unused_settings(VIDEO_SPEEDS)
    with pytest.raises(RuntimeError, match = "could not be used"):
        engine.backend.begin_load(WAN5B[0], gguf_filename = WAN5B[1], transformer_quant = "int8")
    assert "needs PyTorch, which this install does not have" in status["lora_refusal"]
    with pytest.raises(ValueError, match = "needs PyTorch"):
        engine.backend.begin_load(LTX25[0], gguf_filename = LTX25[1], loras = [("style", 1.0)])
    assert {WAN5B[0], native._UMT5_REPO} <= set(engine.backend.loaded_repo_ids())


def test_clips_render_to_mp4_with_their_frame_size_and_sound(engine):
    engine.load(WAN5B)
    clip = engine.backend.generate(prompt = "x", first_frame = _png(), num_frames = 5, steps = 3, seed = 11)
    assert clip["mp4_bytes"][4:8] == b"ftyp" and "--init-img" in engine.argv()[-1]
    assert (clip["width"], clip["height"], clip["num_frames"]) == (1280, 704, 5)
    assert clip["has_audio"] is False and clip["seed"] == 11 and clip["applied_flow_shift"] == 8.0
    engine.load(LTX25)
    clip = engine.backend.generate(prompt = "x", width = 768, height = 512, num_frames = 9)
    assert (clip["width"], clip["height"]) == (768, 512)
    assert clip["has_audio"] is True and clip["steps"] == 8 and clip["guidance"] == 1.0


def test_the_fastwan_student_takes_its_own_sampler_and_noise_levels():
    pick = ("PatiPix/FastWan2.2-TI2V-5B-GGUF", "FastWan2.2-TI2V-5B-Q6_K.gguf")
    cmd = _argv(pick, steps = 3, guidance = 1.0, dmd_timesteps = (1000, 757, 522))[0]
    assert _opts(cmd, "--sampling-method", "--steps", "--cfg-scale") == ["lcm", "3", "1"]
    assert "--scheduler" not in cmd
    levels = [float(s) for s in _opts(cmd, "--sigmas")[0].split(",")]
    assert levels == pytest.approx([1.0, 28 / 37, 12 / 23, 0.0])


@pytest.mark.parametrize(
    "pick",
    [
        ("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", "FastWan2.2-TI2V-5B-q6_k.gguf"),
        ("PatiPix/FastWan2.2-TI2V-5B-GGUF", "FastWan2.2-TI2V-5B-Q6_K.gguf"),
    ],
)
def test_a_fastwan_file_renders_with_its_three_trained_steps(engine, pick):
    assert engine.load(pick)["loaded"]
    size = dict(width = 64, height = 64, num_frames = 5)
    for asked in ({}, dict(steps = 20, guidance = 5.0, negative_prompt = "blurry", first_frame = _png())):
        clip = engine.backend.generate(prompt = "x", **size, **asked)
        assert (clip["steps"], clip["guidance"], clip["applied_flow_shift"]) == (3, 1.0, None)
        sent = engine.argv()[-1]
        assert _opts(sent, "--sampling-method", "--steps", "--cfg-scale") == ["lcm", "3", "1"]
        assert "--negative-prompt" not in sent and ("--init-img" in sent) is bool(asked)


def test_only_the_fixed_wan_schedule_omits_the_motion_shift(engine):
    fast = ("PatiPix/FastWan2.2-TI2V-5B-GGUF", "FastWan2.2-TI2V-5B-Q6_K.gguf")
    size = dict(prompt = "a dog", width = 64, height = 64, num_frames = 5, seed = 42)
    assert engine.load(fast)["defaults"]["flow_shift"] is None
    # A request restored from an older clip may still send the shift.
    clip = engine.backend.generate(**size, flow_shift = 17.5)
    assert clip["flow_shift"] is None and clip["applied_flow_shift"] is None
    sent = engine.argv()[-1]
    assert "--flow-shift" not in sent and "--sigmas" in sent

    assert engine.load(WAN5B)["defaults"]["flow_shift"] == 8.0
    clip = engine.backend.generate(**size, flow_shift = 17.5)
    assert clip["flow_shift"] == clip["applied_flow_shift"] == 17.5
    assert _opts(engine.argv()[-1], "--flow-shift") == ["17.5"]


def test_the_engine_gets_the_models_negative_prompt_unless_a_request_names_one(engine):
    default = engine.load(WAN5B)["defaults"]["negative_prompt"]
    assert default
    size = dict(prompt = "x", width = 64, height = 64, num_frames = 5, steps = 2)
    clip = engine.backend.generate(**size)
    assert clip["negative_prompt"] == default
    assert _opts(engine.argv()[-1], "--negative-prompt") == [default]
    for asked in (dict(negative_prompt = ""), dict(guidance = 1.0)):
        clip = engine.backend.generate(**size, **asked)
        assert not clip["negative_prompt"] and "--negative-prompt" not in engine.argv()[-1]


def test_a_renamed_fastwan_file_is_known_by_its_weights(engine, monkeypatch):
    from core.inference import video_dmd

    assert engine.load(WAN5B)["defaults"]["fixed_recipe"] is False
    read = []
    monkeypatch.setattr(
        video_dmd,
        "gguf_student_identifier",
        lambda path: read.append(os.path.basename(path)) or "fastwan2.2-ti2v-5b",
    )
    defaults = engine.load(WAN5B)["defaults"]
    assert read == [WAN5B[1]]
    assert (defaults["steps"], defaults["guidance"], defaults["fixed_recipe"]) == (3, 1.0, True)
    clip = engine.backend.generate(
        prompt = "x", width = 64, height = 64, num_frames = 5, steps = 20, guidance = 5.0
    )
    assert (clip["steps"], clip["guidance"]) == (3, 1.0)
    assert _opts(engine.argv()[-1], "--sampling-method", "--steps") == ["lcm", "3"]


def test_the_picked_gpu_renders(engine, monkeypatch):
    from core.inference import sd_cpp_backend

    monkeypatch.setattr(native, "host_device", lambda: "cuda")
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_device_listing", lambda _b: "CUDA0\ta\nCUDA1\tb")
    monkeypatch.setattr(v, "resolve_selected_cuda_ordinal", lambda ids: ids[0])
    engine.load(WAN5B, gpu_ids = [1])
    engine.backend.generate(prompt = "x", width = 64, height = 64, num_frames = 5, steps = 1)
    sent = engine.argv()[-1]
    assert sent[sent.index("--backend") + 1] == "diffusion=CUDA1,te=CUDA1,vae=CUDA1"


def test_a_native_load_names_attention_settings_it_did_not_use(engine):
    status = engine.load(WAN5B, attention_backend = "sage", int8_attention = "on")
    for name in ("attention_backend", "int8_attention"):
        assert status["resolved"][name]["status"] == "unsupported"
    # The page shows the record's value first, so it must not hide the attention that runs.
    assert status["resolved"]["attention_backend"]["value"] is None
    assert status["attention_backend"] == "flash"


def test_an_unsupported_input_is_refused_not_ignored(engine):
    engine.load(WAN5B)
    with pytest.raises(ValueError, match = "no last frame"):
        engine.backend.generate(prompt = "x", first_frame = _png(), last_frame = _png())
    with pytest.raises(ValueError, match = "takes no reference"):
        engine.backend.generate(prompt = "x", reference_images = [_png()])
    engine.load(LTX25)
    with pytest.raises(ValueError, match = "no last frame"):
        engine.backend.generate(prompt = "x", first_frame = _png(), last_frame = _png())
    engine.load(WAN_MOE)
    with pytest.raises(ValueError, match = "from the prompt alone"):
        engine.backend.generate(prompt = "x", first_frame = _png())


def test_stop_kills_the_running_render(engine, monkeypatch):
    engine.load(WAN5B)
    monkeypatch.setenv("FAKE_SD_CLI", "slow")
    cancel, errors = threading.Event(), []

    def run():
        try:
            engine.backend.generate(prompt = "x", num_frames = 5, steps = 3, cancel_event = cancel)
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target = run)
    worker.start()
    _wait(lambda: engine.backend._gen.get("step") == 1)
    progress = engine.backend.generate_progress()
    assert progress["total_steps"] == 3 and progress["eta_seconds"] > 0
    assert str(progress.get("preview", "")).startswith("data:image/webp;base64,")
    cancel.set()
    worker.join(timeout = 15)
    assert not worker.is_alive() and errors == [v.VIDEO_CANCELLED_MSG]


def test_an_out_of_memory_render_is_retried_once_with_the_weights_in_ram(engine, monkeypatch):
    engine.load(WAN5B)
    monkeypatch.setenv("FAKE_SD_CLI", "oom")
    clip = engine.backend.generate(prompt = "x", width = 1280, height = 704, num_frames = 5, steps = 2)
    first, second = engine.argv()[-2:]
    assert "--offload-to-cpu" not in first
    assert {"--offload-to-cpu", "--vae-tiling", "--temporal-tiling"} <= set(second)
    assert "--vae-on-cpu" not in second
    assert clip["offload_policy"] == "model"


def test_a_replaced_engine_asks_for_a_reload(engine):
    engine.load(WAN5B)
    engine.cli.write_text(engine.cli.read_text() + "\n# another build\n")
    with pytest.raises(RuntimeError, match = "Load the model again"):
        engine.backend.generate(prompt = "x", num_frames = 5, steps = 1)


def test_an_offline_load_names_the_missing_companion(engine, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError
    from utils import hf_xet_fallback

    def missing(*_a, **_k):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", missing)
    engine.backend.begin_load(WAN5B[0], gguf_filename = WAN5B[1], local_files_only = True)
    _wait(lambda: getattr(engine.backend._loading, "error", None))
    assert "not downloaded yet" in engine.backend._loading.error


@pytest.fixture
def served(engine, tmp_path, monkeypatch):
    from core.inference import diffusion_memory
    from utils import host_memory

    for module, reading in (
        (host_memory, "usable_host_ram_mib"),
        (diffusion_memory, "_available_system_memory_mib"),
        (diffusion_memory, "_host_ram_capacity_mib"),
    ):
        monkeypatch.setattr(module, reading, lambda *_a, **_k: 65536)
    log = tmp_path / "server.jsonl"
    log.write_text("")
    binary = tmp_path / "sd-server"
    binary.write_text(_FAKE_SERVER.format(python = sys.executable, log = str(log)))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)

    def seen(kind):
        return [e for e in map(json.loads, log.read_text().splitlines()) if e[0] == kind]

    def cli_runs():
        path = tmp_path / "argv.jsonl"
        return len(path.read_text().splitlines()) if path.exists() else 0

    yield SimpleNamespace(**vars(engine), seen = seen, cli_runs = cli_runs)


def _running(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _clip(engine, **kw):
    call = dict(prompt = "x", width = 64, height = 64, num_frames = 5, steps = 2, seed = 3)
    return engine.backend.generate(**{**call, **kw})


def test_a_second_clip_reuses_the_loaded_model_and_unload_ends_it(served):
    served.load(WAN5B)
    first = _clip(served, first_frame = _png())
    second = _clip(served, seed = 4)
    assert (first["num_frames"], first["fps"], first["seed"], second["seed"]) == (5, 24, 3, 4)
    (start,), jobs = served.seen("start"), served.seen("job")
    assert len(jobs) == 2 and served.cli_runs() == 0
    assert base64.b64decode(jobs[0][1]["init_image"]).startswith(b"\x89PNG")
    assert "init_image" not in jobs[1][1]
    assert "--t5xxl" in start[1] and start[1][start[1].index("--rng") + 1] == "cpu"
    served.backend.unload()
    _wait(lambda: not _running(start[2]))


def _request(
    files,
    init = None,
    **params,
):
    call = dict(prompt = "a <lora:x:1>cat", width = 384, height = 256, num_frames = 9)
    params = sd_cpp_args.SdCppClipParams(**call, **params)
    return sd_cpp_args.build_clip_request(SdCppModelFiles(**files), params, init_image_b64 = init)


def test_the_server_gets_what_the_command_line_says():
    moe = {"diffusion_model": "/low", "high_noise_diffusion_model": "/high", "vae": "/v"}
    scales = dict(cfg_scale = 3.0, high_noise_cfg_scale = 4.0, moe_boundary = 0.875)
    req = _request(moe, steps = 20, negative_prompt = "blur", flow_shift = 12.0, **scales)
    low, high = req["sample_params"], req["high_noise_sample_params"]
    assert (req["prompt"], req["negative_prompt"]) == ("a cat", "blur")
    assert (low["guidance"]["txt_cfg"], high["guidance"]["txt_cfg"]) == (3.0, 4.0)
    assert (low["flow_shift"], req["moe_boundary"]) == (12.0, 0.875)
    # Left out, sd-server renders its own default number of extra high-noise steps.
    assert high["sample_steps"] == -1
    hires = dict(hires_upscaler = "/m/up/x2-1.0.safetensors", hires_sigmas = (0.9,))
    ltx = {"diffusion_model": "/d", "vae": "/v", "llm": "/l"}
    req = _request(ltx, "AA", sigmas = (1.0, 0.5), strength = 1.0, **hires)
    assert req["sample_params"]["custom_sigmas"] == [1.0, 0.5, 0.0] and req["strength"] == 1.0
    assert req["hires"] == {"enabled": True, "upscaler": "x2-1.0", "custom_sigmas": [0.9, 0.0]}
    assert "high_noise_sample_params" not in req


def test_the_two_stage_clip_finds_its_upscaler_on_the_server(served):
    served.load(LTX25)
    clip = served.backend.generate(prompt = "x", width = 768, height = 512, num_frames = 9)
    (start,), (job,) = served.seen("start"), served.seen("job")
    assert (clip["width"], job[1]["width"], job[1]["height"]) == (768, 384, 256)
    folder = start[1][len(start[1]) - 1 - start[1][::-1].index("--hires-upscalers-dir") + 1]
    assert os.path.isfile(os.path.join(folder, job[1]["hires"]["upscaler"] + ".safetensors"))


def test_stop_keeps_the_model_loaded(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "slow")
    served.load(WAN5B)
    cancel, errors = threading.Event(), []

    def run():
        try:
            _clip(served, cancel_event = cancel)
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target = run)
    worker.start()
    _wait(lambda: served.backend._gen.get("preview"))
    assert served.backend.generate_progress()["step"] == 1
    assert served.backend._gen["preview"] == "data:image/png;base64,UE5H"
    cancel.set()
    worker.join(timeout = 10)
    assert errors == [v.VIDEO_CANCELLED_MSG]
    (start,) = served.seen("start")
    assert _running(start[2]) and served.backend.status()["loaded"]


def test_an_engine_that_dies_mid_clip_is_replaced_by_the_command_line(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "die")
    served.load(WAN5B)
    assert _clip(served)["num_frames"] == 5 and served.cli_runs() == 1
    _clip(served)
    (start,) = served.seen("start")
    assert served.cli_runs() == 2 and not _running(start[2])


def test_a_failed_clip_says_why_and_leaves_the_page_usable(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "fail")
    served.load(WAN5B)
    with pytest.raises(RuntimeError, match = "bad latent"):
        _clip(served)
    assert served.cli_runs() == 0
    monkeypatch.setenv("FAKE_SD_SERVER", "")
    assert _clip(served)["num_frames"] == 5
    assert [_running(e[2]) for e in served.seen("start")] == [False, True]


def test_an_engine_crash_on_the_command_line_names_the_cause(engine):
    engine.load(WAN5B)
    engine.cli.write_text(
        f"#!{sys.executable}\nimport os, sys\nif '--help' not in sys.argv:\n  print('GGML_ASSERT: tensor too large', flush = True)\n  try:\n    import ctypes; ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0\n  except Exception:\n    pass\n  os.abort()\n"
    )
    state = engine.backend._state
    rebuilt = replace(state.pipe, binary_identity = v._sd_cli_identity(str(engine.cli)))
    engine.backend._state = replace(state, pipe = rebuilt)
    with pytest.raises(RuntimeError, match = "tensor too large"):
        _clip(engine)
    assert (
        engine.backend.generate_progress()["active"] is False and engine.backend.status()["loaded"]
    )


def test_a_server_short_of_memory_restarts_with_the_weights_in_ram_and_stays_so(
    served, monkeypatch
):
    monkeypatch.setenv("FAKE_SD_SERVER", "oom")
    served.load(WAN5B)
    assert _clip(served)["offload_policy"] == "model" and _clip(served)["offload_policy"] == "model"
    starts = [e[1] for e in served.seen("start")]
    assert ["--offload-to-cpu" in a for a in starts] == [False, True] and served.cli_runs() == 0


def test_a_clip_refused_beside_other_programs_runs_without_the_limit(served, monkeypatch):
    from core.inference.sd_cpp_server import SdCppServer
    from test_sd_cpp_backend import _VRAM_REFUSAL

    real, limits = SdCppServer.vid_gen, []

    def vid_gen(self, *args, **kwargs):
        limits.append(self.limit_to_room)
        if self.limit_to_room:
            self.room_cap = "6.00"
            raise RuntimeError(_VRAM_REFUSAL)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SdCppServer, "vid_gen", vid_gen)
    served.load(WAN5B)
    assert _clip(served)["num_frames"] == 5
    assert limits == [True, False] and served.cli_runs() == 0
    assert not any("--offload-to-cpu" in e[1] for e in served.seen("start"))


GIB = 1024
LTX25_MIB = {"distilled": 13351, "gemma4": 25016, "video-vae": 1384, "audio-vae": 344}
A14B_MIB = {"HighNoise": 9203, "LowNoise": 9203, "umt5": 5760, "wan_2.1_vae": 242}


@pytest.fixture
def small_pc(served, monkeypatch):
    from core.inference import diffusion_small_host, sd_cpp_backend, sd_cpp_multigpu

    sizes = {**LTX25_MIB, **A14B_MIB}
    monkeypatch.setattr(
        sd_cpp_multigpu,
        "file_mib",
        lambda path: next((mib for name, mib in sizes.items() if name in str(path)), 0),
    )
    monkeypatch.setattr(sd_cpp_args, "gpu_offload_maps_weights", lambda *_a, **_k: True)
    monkeypatch.setattr(sd_cpp_backend, "_RAM_SETTLE_S", 0.0)

    def pc(free, commit = None):
        reading, room = (32 * GIB, int(free * GIB)), commit and commit * GIB
        monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda *_a: reading)
        monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: room)
        return served

    return pc


@pytest.mark.parametrize(
    "pick, mode, free, commit, mapped",
    [
        (LTX25, "low_vram", 60, None, False),
        (LTX25, "low_vram", 22, None, True),
        (LTX25, "balanced", 22, None, True),
        (LTX25, "low_vram", 60, 20, True),
        (WAN_MOE, "balanced", 22, None, True),
        (LTX25, "auto", 9, None, False),
    ],
)
def test_low_vram_reads_from_disk_what_the_ram_cannot_hold(
    small_pc, pick, mode, free, commit, mapped
):
    pc = small_pc(free, commit)
    pc.load(pick, memory_mode = mode)
    size = dict(width = 832, height = 480) if pick is WAN_MOE else dict(width = 768, height = 512)
    for seed in (1, 2):
        assert pc.backend.generate(prompt = "x", seed = seed, steps = 2, num_frames = 9, **size)
        small_pc(1, commit)
    (start,) = pc.seen("start")
    assert ("--offload-to-cpu" in start[1]) == (mode != "auto")
    assert ("--mmap" in start[1]) == mapped and pc.cli_runs() == 0


@pytest.mark.parametrize("server", [True, False])
def test_a_retry_after_a_full_card_does_not_fill_the_ram(small_pc, monkeypatch, server):
    monkeypatch.setenv("FAKE_SD_SERVER", "oom")
    monkeypatch.setenv("FAKE_SD_CLI", "oom")
    monkeypatch.setenv("UNSLOTH_H3_NATIVE_SERVER", "1" if server else "0")
    pc = small_pc(22)
    pc.load(LTX25)
    pc.backend.generate(prompt = "x", width = 768, height = 512, num_frames = 9)
    runs = [e[1] for e in pc.seen("start")] if server else pc.argv()
    assert [("--offload-to-cpu" in a, "--mmap" in a) for a in runs] == [
        (False, False),
        (True, True),
    ]


def test_an_engine_that_starts_again_checks_the_ram_again(small_pc, monkeypatch):
    from core.inference import diffusion_small_host

    monkeypatch.setenv("FAKE_SD_SERVER", "leaving")
    pc = small_pc(60)
    pc.load(LTX25, memory_mode = "low_vram")
    monkeypatch.setattr(
        diffusion_small_host,
        "host_ram_mib",
        lambda *_a: (32 * GIB, (9 if pc.seen("start") else 60) * GIB),
    )
    pc.backend.generate(prompt = "x", width = 768, height = 512, num_frames = 9)
    assert ["--mmap" in e[1] for e in pc.seen("start")] == [False, True] and pc.cli_runs() == 0


def test_a_server_that_would_ignore_a_setting_is_not_used(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "old")
    served.load(LTX23)
    served.backend.generate(prompt = "x", width = 64, height = 64, num_frames = 9)
    assert served.seen("job") == [] and served.cli_runs() == 1
    _wait(lambda: not _running(served.seen("start")[0][2]))


def test_another_model_that_needs_the_memory_ends_the_idle_server(served):
    from core.inference.video_minimax_h3 import release_h3_native_servers

    served.load(WAN5B)
    _clip(served)
    (start,) = served.seen("start")
    assert release_h3_native_servers("images") >= 1
    _wait(lambda: not _running(start[2]))
    assert served.backend.status()["loaded"] and _clip(served)["num_frames"] == 5


@pytest.mark.parametrize("off", [False, True])
def test_native_clips_carry_the_colours_players_expect(served, monkeypatch, off):
    import av

    monkeypatch.setenv("UNSLOTH_STUDIO_VIDEO_BT709", "0" if off else "1")
    served.load(WAN5B)
    with av.open(io.BytesIO(_clip(served)["mp4_bytes"])) as clip:
        frame = next(clip.decode(video = 0))
        space = int(clip.streams.video[0].codec_context.colorspace)
    seen = (
        frame.reformat(format = "rgb24", src_colorspace = "ITU709", dst_colorspace = "DEFAULT")
        .to_ndarray()[32, 32]
        .tolist()
    )
    right = all(abs(a - b) <= 4 for a, b in zip(seen, (30, 200, 60)))
    assert (space == 1, right) == (not off, not off)


def test_a_long_clip_is_decoded_in_pieces_on_a_radeon(served, monkeypatch):
    def tiles(size):
        served.backend.generate(prompt = "x", steps = 2, **size)
        return served.seen("job")[-1][1].get("vae_tiling_params")

    short = dict(width = 768, height = 512, num_frames = 25)
    monkeypatch.setattr(
        native,
        "ClipProgress",
        lambda *_a, **_k: SimpleNamespace(feed = lambda _l: False, decode_s = None),
    )
    served.load(LTX25)
    monkeypatch.setattr(native, "host_device", lambda: "vulkan")
    served.load(LTX25)
    assert tiles(short) is None
    of = lambda model, size, device = "vulkan": native._decode_pieces(_fam(model), device, *size)
    default = (1280, 704, 121)
    assert of(LTX25, default) == {"decode_frames": 4} and of(LTX25, (1280, 704, 25)) == {}
    assert of(LTX25, (960, 512, 49)) == {} and of(LTX25, (1920, 1088, 25)) == {"decode_frames": 2}
    assert of(LTX25, default, "mps") == of(LTX25, default, "cuda") == {}
    for system, pieces in (
        ("linux", {"decode_frames": 4, "decode_picture_tiles": True}),
        ("win32", {}),
    ):
        monkeypatch.setattr(native, "sys", SimpleNamespace(platform = system))
        assert of(WAN5B, (1280, 704, 25)) == pieces and of(WAN5B, (480, 288, 25)) == {}


def test_a_lost_graphics_device_is_tried_once_more_with_a_smaller_decode(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "slow decode")
    served.load(LTX25)
    size = dict(width = 128, height = 128, num_frames = 9)
    assert _clip(served, **size)["num_frames"] == 9
    assert [e[1].get("vae_tiling_params") for e in served.seen("job")] == [
        None,
        {"temporal_tiling": True, "extra_tiling_args": "temporal_tile_frames=4"},
    ]
    assert [_running(e[2]) for e in served.seen("start")] == [False, True] and not served.cli_runs()
    monkeypatch.setenv("FAKE_SD_SERVER", "lost")
    served.backend.unload()
    served.load(LTX25)
    with pytest.raises(native.NativeClipError, match = "driver stopped the engine twice") as failed:
        _clip(served, **size)
    assert len(served.seen("job")) == 4 and served.cli_runs() == 0
    assert "driver stopped" in v.video_failure_detail(failed.value)


def test_wan_is_tried_once_more_in_picture_tiles(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "slow decode")
    served.load(WAN5B)
    assert _clip(served)["num_frames"] == 5
    assert [e[1].get("vae_tiling_params") for e in served.seen("job")] == [
        None,
        {
            "temporal_tiling": True,
            "extra_tiling_args": "temporal_tile_frames=4",
            "enabled": True,
        },
    ]


def test_the_command_line_also_tries_a_smaller_decode_after_a_lost_device(engine, monkeypatch):
    monkeypatch.setenv("FAKE_SD_CLI", "slow decode")
    engine.load(LTX25)
    assert _clip(engine, width = 128, height = 128, num_frames = 9)["num_frames"] == 9
    assert ["temporal_tile_frames=4" in a for a in engine.argv()] == [False, True]


def test_an_engine_on_its_way_out_is_replaced_and_the_clip_still_made(served, monkeypatch):
    monkeypatch.setenv("FAKE_SD_SERVER", "leaving")
    served.load(WAN5B)
    assert _clip(served)["num_frames"] == 5
    assert [_running(e[2]) for e in served.seen("start")] == [False, True] and not served.cli_runs()


NVIDIA = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 4070"}
RADEON = {"vendor": "amd", "name": "AMD Radeon RX 7800 XT"}
ARC = {"vendor": "intel", "name": "Intel(R) Arc(TM) B580 Graphics"}
UHD = {"vendor": "intel", "name": "Intel(R) UHD Graphics 770"}
H3 = ("unsloth/MiniMax-H3-GGUF", "minimax_h3_fl2va_pruned-Q2_K.gguf")


@pytest.fixture
def h3_on(served, monkeypatch):
    """Loads MiniMax-H3 on a made-up PC without PyTorch; ``asked`` lists the engine builds it wanted."""
    from core.inference import diffusion_engine_router as router, sd_cpp_backend, sd_cpp_engine
    from core.inference.diffusion_device import DiffusionDeviceTarget

    asked = []

    def ensure(*, accelerator, **_k):
        asked.append(accelerator)
        return str(served.cli)

    cpu = DiffusionDeviceTarget("cpu", None, "cpu", None, False, False, False)
    monkeypatch.setattr(v.VideoBackend, "_device_target", lambda *_a: cpu)
    monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *_a, **_k: cpu)
    for name, answer in (
        ("ensure_h3_sd_cpp_binary", ensure),
        ("sd_cpp_accelerator_device_verdict", lambda *_a: True),
        ("sd_cpp_binary_vets_for_h3", lambda _b: True),
        ("_installed_accelerator_of", lambda _b: asked[-1]),
    ):
        monkeypatch.setattr(sd_cpp_backend, name, answer)
    monkeypatch.setattr(sd_cpp_engine, "llama_cpp_cuda_major", lambda: 13)
    monkeypatch.setattr(sd_cpp_engine, "_llama_server_binary", lambda: None)
    for name, answer in (
        ("_nvidia_adapter_present", lambda: False),
        ("_accessible_render_vendors", lambda vendors: set(vendors)),
        ("_reachable_intel_arc_render_node", lambda: True),
        ("_masked_vendors", set),
        ("_hardware_vulkan_driver", lambda _v: True),
        ("_vulkan_loader_loads", lambda: True),
    ):
        monkeypatch.setattr(router, name, answer)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)

    def load(system, *cards):
        machine = {"linux": "x86_64", "win32": "AMD64", "darwin": "arm64"}[system]
        for module in (router, native):
            monkeypatch.setattr(
                module, "sys", SimpleNamespace(platform = system, modules = sys.modules)
            )
        monkeypatch.setattr(router, "platform", SimpleNamespace(machine = lambda: machine))
        monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: system == "darwin")
        monkeypatch.setattr(router, "_physical_inventory", lambda: {"devices": list(cards)})
        monkeypatch.setattr(native, "host_device", REAL_HOST_DEVICE)
        monkeypatch.setattr(native, "_native_accelerator", REAL_ACCELERATOR)
        return served.load(H3)["device"], asked

    return load


@pytest.mark.parametrize(
    "system, cards, device, build",
    [
        ("linux", [NVIDIA], "cuda", "cuda"),
        ("win32", [NVIDIA], "cuda", "cuda"),
        ("linux", [NVIDIA, RADEON], "cuda", "cuda"),
        ("linux", [RADEON], "vulkan", "vulkan"),
        ("win32", [RADEON], "vulkan", "vulkan"),
        ("linux", [ARC, UHD], "vulkan", "vulkan"),
        ("win32", [ARC], "vulkan", "vulkan"),
        ("darwin", [], "mps", "auto"),
        ("linux", [UHD], "cpu", "auto"),
        ("win32", [], "cpu", "auto"),
    ],
)
def test_minimax_h3_renders_on_the_card_without_pytorch(h3_on, system, cards, device, build):
    assert h3_on(system, *cards) == (device, [build])


def test_a_clip_left_to_the_processor_keeps_the_engine_of_the_card(h3_on, served, monkeypatch):
    monkeypatch.setattr(v, "_h3_vulkan_card_declined", False)
    monkeypatch.setattr(v, "_h3_vulkan_card_unproven", lambda _b: True)
    device, asked = h3_on("win32", RADEON)
    assert device == "cpu" and set(asked) == {"vulkan"}
    flags = served.backend._state.pipe.offload_flags
    assert flags[-len(sd_cpp_args.CPU_BACKEND_FLAGS) :] == tuple(sd_cpp_args.CPU_BACKEND_FLAGS)


def test_a_lora_on_minimax_h3_names_the_full_install(monkeypatch):
    from core.inference import video_lora

    engine = v.VideoBackend()
    call = dict(gguf_filename = H3[1], loras = [("someone/h3-lora", 1.0)])
    with pytest.raises(
        ValueError, match = "A LoRA on .*H3.* needs PyTorch, which this install does not have"
    ):
        engine.begin_load(H3[0], **call)
    assert "full install" in video_lora.load_refusal(_fam(H3), "gguf", None)
    monkeypatch.setattr(native, "torch_absent", lambda: False)
    assert "Load the base repo" in video_lora.load_refusal(_fam(H3), "gguf", None)


def test_a_clip_the_processor_has_no_room_for_ends_the_load(h3_on, served, monkeypatch):
    monkeypatch.setattr(v, "_h3_vulkan_card_declined", False)
    monkeypatch.setattr(v, "_h3_vulkan_card_unproven", lambda _b: True)
    monkeypatch.setattr(
        video_cpu_host, "cpu_video_host_capacity_mib", lambda gb = 0.0: int((4 + gb) * 1000)
    )
    assert h3_on("linux", RADEON)[0] is None
    assert "Not enough system RAM" in served.backend._loading.error


def test_the_memory_of_the_replaced_model_counts_for_the_processor(h3_on, served, monkeypatch):
    monkeypatch.setattr(v, "_h3_vulkan_card_declined", False)
    monkeypatch.setattr(v, "_h3_vulkan_card_unproven", lambda _b: True)
    monkeypatch.setattr(
        video_cpu_host, "cpu_video_host_capacity_mib", lambda gb = 0.0: int((4 + gb) * 1000)
    )
    monkeypatch.setattr(v, "_resident_video_cpu_release_gb", lambda: 3.0)
    assert h3_on("linux", RADEON)[0] == "cpu"


def test_with_pytorch_minimax_h3_keeps_the_device_pytorch_names(monkeypatch):
    monkeypatch.setattr(native, "torch_absent", lambda: False)
    target = SimpleNamespace(device = "cpu")
    assert native.h3_target(target) is target


@pytest.mark.parametrize("own_gib, slow", [(96, False), (None, True), (4, True)])
def test_the_slow_notice_counts_the_memory_a_chip_keeps_for_itself(monkeypatch, own_gib, slow):
    """A Strix Halo with 32 GB for Windows and 96 GB for the chip held all 43 GB of LTX-2.5 and was called slow."""
    from core.inference import diffusion_small_host
    from core.inference.llama_cpp import LlamaCppBackend

    own = None if own_gib is None else own_gib * 1024**3
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (32 * 1024, 20 * 1024))
    monkeypatch.setattr(LlamaCppBackend, "_igpu_dedicated_memory_bytes", lambda *a, **k: own)
    notice = native._memory_notice(43_100_000_000)
    assert (notice is not None) is slow
    if own_gib == 4:
        assert "36 GB of memory" in notice


@pytest.mark.parametrize("name", [WAN_MOE[1], LOW, LTX25[1]])
def test_a_release_picked_on_device_loads_the_files_next_to_it(
    engine, monkeypatch, folder_studio_allows, name
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import video as routes
    from storage import studio_db
    from utils import hf_xet_fallback

    pick = LTX25 if name == LTX25[1] else WAN_MOE
    root = (folder_studio_allows / "release").resolve()
    own = {
        item.role: root / item.filename
        for item in native.native_files(_fam(pick), *pick)
        if item.repo == pick[0]
    }
    for path in own.values():
        path.parent.mkdir(parents = True, exist_ok = True)
        write_whole(path)
    hub, fetch = [], hf_xet_fallback.hf_hub_download_with_xet_fallback
    monkeypatch.setattr(
        hf_xet_fallback,
        "hf_hub_download_with_xet_fallback",
        lambda repo, filename, *a, **k: hub.append(filename) or fetch(repo, filename, *a, **k),
    )
    monkeypatch.setattr(native, "host_device", lambda: "cpu")
    monkeypatch.setattr(v, "get_video_backend", lambda: engine.backend)
    row, _ = studio_db.add_scan_folder_with_status(str(root))
    app = FastAPI()
    app.include_router(routes.router, prefix = "/api/inference")
    app.dependency_overrides[routes.get_current_subject] = lambda: "owner"
    app.dependency_overrides[routes.authenticated_via_api_key] = lambda: False
    try:
        with TestClient(app) as client:
            chosen = root / name
            answer = client.post(
                "/api/inference/video/load",
                json = dict(
                    model_path = str(chosen.parent), gguf_filename = chosen.name, model_kind = "gguf"
                ),
            )
        assert answer.status_code == 200, answer.text
        _wait(lambda: engine.backend._loading is None or engine.backend._loading.error)
    finally:
        studio_db.remove_scan_folder(row["id"])
    assert engine.backend.status()["loaded"]
    runtime = engine.backend._state.pipe
    for role, path in own.items():
        owner = runtime if role == "hires_upscaler" else runtime.files
        assert getattr(owner, role) == str(path)
    assert not hub if pick is LTX25 else len(hub) == 2


def _samplers(monkeypatch, cli, server):
    monkeypatch.setenv("FAKE_SD_SAMPLERS", cli)
    monkeypatch.setenv("FAKE_SERVER_SAMPLERS", server)


@pytest.mark.parametrize(
    "asked, used",
    [
        ({}, "unipc"),
        ({"sampler": "euler"}, "euler"),
        ({"guidance": 1.0}, "euler"),
        ({"guidance": 1.0, "sampler": "unipc"}, "unipc"),
    ],
)
def test_wan_clips_use_the_makers_sampler_and_record_it(served, monkeypatch, asked, used):
    _samplers(monkeypatch, "euler,lms,unipc", "euler,unipc")
    served.load(WAN5B)
    clip = _clip(served, **asked)
    (job,) = served.seen("job")
    assert clip["sampler"] == job[1]["sample_params"]["sample_method"] == used
    assert job[1]["sample_params"]["scheduler"] == "simple"


def test_both_wan_experts_get_the_sampler(served, monkeypatch):
    _samplers(monkeypatch, "euler,unipc", "euler,unipc")
    served.load(WAN_MOE)
    _clip(served)
    (job,) = served.seen("job")
    assert job[1]["sample_params"]["sample_method"] == "unipc"
    assert job[1]["high_noise_sample_params"]["sample_method"] == "unipc"


def test_both_wan_experts_get_the_sampler_on_the_command_line(served, monkeypatch, tmp_path):
    # A server that does not list it hands the clip to sd-cli, where each expert has its own option.
    _samplers(monkeypatch, "euler,unipc", "euler")
    served.load(WAN_MOE)
    _clip(served)
    (cmd,) = map(json.loads, (tmp_path / "argv.jsonl").read_text().splitlines())
    names = _opts(cmd, "--sampling-method", "--high-noise-sampling-method")
    assert names == ["unipc", "unipc"]


@pytest.mark.parametrize("pick", [WAN5B, WAN_MOE])
def test_an_engine_without_unipc_keeps_euler(served, monkeypatch, tmp_path, caplog, pick):
    _samplers(monkeypatch, "euler,lms", "euler,lms")
    served.load(pick)
    # A clip restored on an older engine still renders, and on its server.
    clips = [_clip(served), _clip(served, sampler = "unipc")]
    assert [c["sampler"] for c in clips] == ["euler", "euler"]
    jobs = [job[1] for job in served.seen("job")]
    assert len(jobs) == 2 and not (tmp_path / "argv.jsonl").exists()
    for job in jobs:
        for part in {"sample_params", "high_noise_sample_params"} & set(job):
            assert job[part]["sample_method"] == "euler"
    assert "unipc" not in caplog.text and "native_server_unsupported" not in caplog.text
    assert served.seen("job")[0][1]["sample_params"]["sample_method"] == "euler"


def test_a_server_that_does_not_list_unipc_never_gets_it(served, monkeypatch):
    _samplers(monkeypatch, "euler,unipc", "euler")
    served.load(WAN5B)
    assert _clip(served)["sampler"] == "unipc"
    assert not served.seen("job") and served.cli_runs() == 1


def test_other_families_have_no_sampler_to_choose(served, monkeypatch):
    _samplers(monkeypatch, "euler,unipc", "euler,unipc")
    served.load(LTX23)
    assert _clip(served, sampler = "unipc")["sampler"] is None
    assert served.seen("job")[0][1]["sample_params"]["sample_method"] == "euler"
