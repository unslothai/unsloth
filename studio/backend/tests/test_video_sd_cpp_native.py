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
from types import SimpleNamespace

import pytest

pytest.importorskip("av")

from core.inference import sd_cpp_args, torch_free, video as v, video_sd_cpp as native
from core.inference.sd_cpp_args import SdCppModelFiles, build_sd_cpp_clip_command
from core.inference.torch_free import TorchRequiredError
from core.inference.video_families import (
    detect_video_family,
    video_family_accepts_first_frame,
    video_family_accepts_last_frame,
)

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

_FAKE_CLI = """#!{python}
import json, os, sys, time
args = sys.argv[1:]
if "--help" in args:
    print("--mode run mode, one of [img_gen, vid_gen]\\n  --high-noise-diffusion-model --embeddings-connectors")
    print("  --audio-vae --moe-boundary --sigmas --hires-sigmas --lossless-video --diffusion-model")
if "--help" in args or "--version" in args:
    print("stable-diffusion.cpp version test"); raise SystemExit(0)
with open({log!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
opt = lambda name: args[args.index(name) + 1] if name in args else None
mode = os.environ.get("FAKE_SD_CLI", "")
if mode == "oom" and "--offload-to-cpu" not in args:
    print("ggml_metal: error: out of memory"); raise SystemExit(1)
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
def test_a_local_expert_finds_its_partner_in_either_folder_layout(tmp_path, low):
    for name in (WAN_MOE[1], low):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        (tmp_path / name).write_bytes(b"x")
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
    assert _opts(cmd, *scales, "--moe-boundary") == ["4", "3", "0.875"]
    assert _opts(_argv(WAN_MOE, guidance = 3.5)[0], *scales) == ["3.5", "3.5"]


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


@pytest.mark.parametrize(
    "pick, first, last, shift",
    [
        (WAN5B, True, False, 8.0),
        (WAN_MOE, False, False, 5.0),
        (LTX23, True, True, None),
        (LTX25, True, False, None),
    ],
)
def test_gguf_picks_load_without_torch_with_what_sd_cpp_takes(pick, first, last, shift):
    assert v.VideoBackend().validate_load_request(pick[0], gguf_filename = pick[1]) is not None
    fam = _fam(pick)
    assert video_family_accepts_first_frame(fam) is first
    assert video_family_accepts_last_frame(fam) is last
    assert fam.default_flow_shift == shift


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
        pytest.skip("the stand-in CLI is a POSIX script")
    monkeypatch.setattr(native, "_native_accelerator", lambda: "auto")
    monkeypatch.setattr(sd_cpp_backend, "ensure_sd_cpp_binary", lambda **_: str(cli))
    monkeypatch.setattr(native, "_publish_expected_bytes", lambda *_a: None)

    def fetch(_repo, filename, *_a, **_k):
        path = tmp_path / "models" / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"GGUF")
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
    expected = {
        "loaded": True,
        "engine": "sd_cpp",
        "device": "mps",
        "gguf_variant": "Q4_K_M",
        "supports_first_frame": True,
        "supports_last_frame": False,
        "supports_references": False,
        "supports_video_continuation": False,
    }
    assert {key: status[key] for key in expected} == expected
    for name in ("transformer_cache", "speed_mode"):
        assert status["resolved"][name]["status"] == "unsupported"
    with pytest.raises(RuntimeError, match = "could not be used"):
        engine.backend.begin_load(WAN5B[0], gguf_filename = WAN5B[1], transformer_quant = "int8")
    assert "need PyTorch" in status["lora_refusal"]
    with pytest.raises(ValueError, match = "need PyTorch"):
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


def test_the_picked_gpu_renders(engine, monkeypatch):
    from core.inference import sd_cpp_backend

    monkeypatch.setattr(native, "host_device", lambda: "cuda")
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_device_listing", lambda _b: "CUDA0\ta\nCUDA1\tb")
    monkeypatch.setattr(v, "resolve_selected_cuda_ordinal", lambda ids: ids[0])
    engine.load(WAN5B, gpu_ids = [1])
    engine.backend.generate(prompt = "x", width = 64, height = 64, num_frames = 5, steps = 1)
    sent = engine.argv()[-1]
    assert sent[sent.index("--backend") + 1] == "diffusion=CUDA1,te=CUDA1,vae=CUDA1"


def test_an_unsupported_input_is_refused_not_ignored(engine):
    engine.load(WAN5B)
    with pytest.raises(ValueError, match = "no last frame"):
        engine.backend.generate(prompt = "x", first_frame = _png(), last_frame = _png())
    with pytest.raises(ValueError, match = "takes no reference"):
        engine.backend.generate(prompt = "x", reference_images = [_png()])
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
