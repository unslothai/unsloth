# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video reads its VAE from our hosted fp16 file, not from 10.4 GB of fp32 shards."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import video as video_mod
from core.inference.video import VideoBackend
from core.inference.video_families import detect_video_family

BASE = "MiniMaxAI/MiniMax-H3"
MIRROR = "unsloth/MiniMax-H3"
VAE_REPO = "unsloth/MiniMax-H3-GGUF"
VAE_FILE = "vae/official/minimax_h3_video_vae_fp16.safetensors"
SHARDS = [f"vae/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
SHARD_BYTES = (5_055_640_024, 4_961_100_384, 398_811_096)
VAE_BYTES = 5_207_808_496
COMMIT = "a" * 40
NEWER = "b" * 40


@pytest.fixture(autouse = True)
def fresh_install(monkeypatch, tmp_path):
    import huggingface_hub.constants as hub_constants

    monkeypatch.setattr(
        "utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path / "hub")
    )
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "other"))
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.delenv("UNSLOTH_H3_HOSTED_VAE", raising = False)
    return tmp_path


def _sib(name: str, size: int):
    return types.SimpleNamespace(rfilename = name, size = size, lfs = None, blob_id = name)


def _hub(monkeypatch, *, hosted: bool = True) -> None:
    base = [
        _sib("model_index.json", 1),
        _sib("modular_model_index.json", 1),
        _sib("vae/config.json", 1),
        _sib("vae/diffusion_pytorch_model.safetensors.index.json", 1),
        *(_sib(n, s) for n, s in zip(SHARDS, SHARD_BYTES)),
        _sib("audio_vae/diffusion_pytorch_model.safetensors", 610_000_000),
        _sib("transformer/diffusion_pytorch_model-00001-of-00014.safetensors", 4_830_000_000),
        _sib("text_encoder/model-00001-of-00014.safetensors", 4_930_000_000),
    ]
    repos = {
        BASE: base,
        MIRROR: base,
        VAE_REPO: [_sib(VAE_FILE, VAE_BYTES)] if hosted else [_sib("README.md", 1)],
    }

    class _Api:
        def __init__(self, *_a, **_k):
            pass

        def model_info(self, repo_id, **_k):
            return types.SimpleNamespace(siblings = repos[repo_id], sha = COMMIT, id = repo_id)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)


def _cache(
    root: Path,
    repo: str,
    name: str,
    text: str = "x",
    ref: bool = True,
) -> Path:
    folder = root / f"models--{repo.replace('/', '--')}"
    path = folder / "snapshots" / COMMIT / name
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(text)
    if ref:
        (folder / "refs").mkdir(exist_ok = True)
        (folder / "refs" / "main").write_text(COMMIT)
    return path


def _cache_released_vae(
    root: Path,
    repo: str,
    shards = SHARDS,
    ref: bool = True,
) -> None:
    index = {"weight_map": {str(i): n.split("/")[1] for i, n in enumerate(SHARDS)}}
    _cache(root, repo, "vae/diffusion_pytorch_model.safetensors.index.json", json.dumps(index), ref)
    for name in shards:
        _cache(root, repo, name, ref = ref)


def _plan(**kw) -> dict:
    return VideoBackend().download_plan(
        BASE,
        model_kind = "pipeline",
        transformer_quant = "none",
        text_encoder_quant = "none",
        allow_device_probe = False,
        **kw,
    )


def _planned_vae_files(plan: dict) -> set[tuple[str, str]]:
    return {
        (entry["repo_id"], name)
        for entry in plan["entries"]
        for name in entry["files"]
        if "vae/" in name and "audio" not in name and name.endswith(".safetensors")
    }


# ── what is downloaded ──


def test_a_new_install_downloads_the_fp16_file_instead_of_the_fp32_shards(monkeypatch):
    _hub(monkeypatch)
    plan = _plan()
    assert _planned_vae_files(plan) == {(VAE_REPO, VAE_FILE)}
    monkeypatch.setenv("UNSLOTH_H3_HOSTED_VAE", "0")
    before = _plan()
    assert _planned_vae_files(before) == {(MIRROR, n) for n in SHARDS}
    assert before["required_bytes"] - plan["required_bytes"] == sum(SHARD_BYTES) - VAE_BYTES


def test_the_vae_config_is_still_downloaded(monkeypatch):
    _hub(monkeypatch)
    files = {n for e in _plan()["entries"] if e["repo_id"] == MIRROR for n in e["files"]}
    assert "vae/config.json" in files and "audio_vae/diffusion_pytorch_model.safetensors" in files


def test_an_unlisted_file_keeps_the_released_shards(monkeypatch):
    _hub(monkeypatch, hosted = False)
    assert _planned_vae_files(_plan()) == {(MIRROR, n) for n in SHARDS}


def _expect(monkeypatch, path: Path) -> None:
    """The tiny file stands for the hosted one."""
    from core.inference import video_minimax_h3_vae_hosted as hosted
    from core.inference.diffusion_dense_twins import tensor_digest

    monkeypatch.setattr(hosted, "_BYTES", path.stat().st_size)
    monkeypatch.setattr(hosted, "_LAYOUT", tensor_digest([path]))
    monkeypatch.setattr(sys.modules[__name__], "VAE_BYTES", path.stat().st_size)


def _cache_hosted(monkeypatch, root: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    path = _cache(root, VAE_REPO, VAE_FILE)
    save_file({"w": torch.zeros(2)}, path)
    _expect(monkeypatch, path)
    return path


def _move_main(root: Path, repo: str) -> None:
    """Another file was fetched from a newer commit."""
    _cache(root, repo, "README.md")
    folder = root / f"models--{repo.replace('/', '--')}"
    (folder / "snapshots" / NEWER).mkdir()
    (folder / "refs" / "main").write_text(NEWER)


def _source(**kw):
    from core.inference.video_minimax_h3_vae_hosted import h3_hosted_vae_source
    args = {"fam": detect_video_family(BASE), "kind": "pipeline", "base": BASE, **kw}
    return h3_hosted_vae_source(args.pop("fam"), args.pop("kind"), args.pop("base"), **args)


@pytest.mark.parametrize("repo", [BASE, MIRROR])
@pytest.mark.parametrize("ref", [True, False])
def test_released_shards_already_on_disk_are_kept(fresh_install, repo, ref):
    """No second download for people who have the model; a fetch pinned to a commit leaves no refs/main."""
    _cache_released_vae(fresh_install / "hub", repo, ref = ref)
    assert _source() is None


def test_a_partial_shard_set_does_not_count(fresh_install):
    _cache_released_vae(fresh_install / "hub", MIRROR, shards = SHARDS[:2])
    assert _source() == (VAE_REPO, VAE_FILE)


@pytest.mark.parametrize("root", ["hub", "other"])
def test_a_cached_hosted_file_is_used_offline_and_beside_the_shards(
    monkeypatch, fresh_install, root
):
    assert _source(local_files_only = True) is None
    _cache_released_vae(fresh_install / "hub", MIRROR)
    _cache_hosted(monkeypatch, fresh_install / root)
    assert _source() == _source(local_files_only = True) == (VAE_REPO, VAE_FILE)


def test_released_shards_of_an_older_snapshot_are_kept(fresh_install):
    _cache_released_vae(fresh_install / "hub", MIRROR)
    _move_main(fresh_install / "hub", MIRROR)
    assert _source() is None


@pytest.mark.parametrize("offline", [False, True])
def test_a_hosted_file_of_an_older_snapshot_is_read_in_place(monkeypatch, fresh_install, offline):
    """The GGUF repo gets new quants, and fetching one moves refs/main."""
    path = _cache_hosted(monkeypatch, fresh_install / "hub")
    _move_main(fresh_install / "hub", VAE_REPO)
    _hub(monkeypatch)
    assert _source(local_files_only = offline) == (VAE_REPO, VAE_FILE)
    monkeypatch.setattr(
        "utils.hf_xet_fallback.hf_hub_download_with_xet_fallback",
        lambda *a, **k: pytest.fail("asked the Hub"),
    )
    got = VideoBackend()._fetch_h3_hosted_vae((VAE_REPO, VAE_FILE), None, local_files_only = offline)
    assert Path(got) == path
    assert _planned_vae_files(_plan()) == set()


def test_a_damaged_hosted_file_on_disk_plans_the_released_shards(monkeypatch, fresh_install):
    _hub(monkeypatch)
    _cache(fresh_install / "hub", VAE_REPO, VAE_FILE, "cut off")
    assert _planned_vae_files(_plan()) == {(MIRROR, n) for n in SHARDS}


def test_a_replaced_hosted_file_is_not_downloaded(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "VAE_BYTES", VAE_BYTES + 64)
    _hub(monkeypatch)
    assert _planned_vae_files(_plan()) == {(MIRROR, n) for n in SHARDS}


def test_only_the_release_the_file_was_made_from(monkeypatch):
    assert _source(base = MIRROR) == (VAE_REPO, VAE_FILE)
    assert _source(base = "someone/MiniMax-H3") is None
    assert _source(base = "/models/MiniMax-H3") is None
    assert _source(kind = "gguf") is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    assert _source() is None
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR")
    assert _source(fam = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")) is None


# ── what is loaded ──


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    from test_h3_train_trim import _needs_tiny_stack

    _needs_tiny_stack()
    from _minimax_h3_video_tiny import make_tiny_h3_video_release

    return make_tiny_h3_video_release(tmp_path_factory.mktemp("h3") / "release")


def _write_hosted(release: Path, path: Path, **changed) -> Path:
    """The release's fp32 VAE in the hosted file's layout and dtype."""
    import torch
    from safetensors.torch import load_file, save_file

    config = json.loads((release / "vae" / "config.json").read_text())
    heads = config["decoder_num_attention_heads"]
    weights = {}
    for shard in (release / "vae").glob("*.safetensors"):
        weights.update(load_file(shard))
    out = {}
    for key, w in weights.items():
        if re.search(r"\.attn\.to_[kv]\.", key):
            continue
        if ".attn.to_q." in key:
            q, k, v = (weights[key.replace("to_q", n)] for n in ("to_q", "to_k", "to_v"))
            rows = [t.reshape(heads, -1, *t.shape[1:]) for t in (q, k, v)]
            w = torch.cat(rows, dim = 1).flatten(0, 1)
            key = key.replace("to_q", "to_qkv")
        elif ".ff.net.0.proj." in key:
            up, gate = w.chunk(2)
            w = torch.cat((gate, up))
            key = key.replace("ff.net.0.proj", "ff.w1")
        key = key.replace("ff.net.2", "ff.w2").replace("to_out.0", "to_out")
        key = key.replace("decoder.proj_in", "decoder.x_embedder")
        key = re.sub(r"down_blocks\.(\d+)\.resnets", r"down.\1.block", key)
        key = re.sub(r"down_blocks\.(\d+)\.downsamplers\.0", r"down.\1.downsample", key)
        out[key.replace("conv_shortcut", "nin_shortcut")] = w.half().contiguous()
    out["decoder.mask_token"] = torch.zeros(1, 1, 4, dtype = torch.float16)
    for name in ("latents_mean", "latents_std"):
        out[name] = torch.tensor(config[name], dtype = torch.float16)
    out.update(changed)
    path.parent.mkdir(parents = True, exist_ok = True)
    save_file(out, path)
    return path


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_the_hosted_file_gives_the_released_vae(release, tmp_path, dtype):
    import torch
    from diffusers import AutoencoderKLMiniMaxH3

    from core.inference.video_minimax_h3_vae_hosted import load_h3_hosted_vae

    dtype = getattr(torch, dtype)
    config = json.loads((release / "vae" / "config.json").read_text())
    got = load_h3_hosted_vae(str(_write_hosted(release, tmp_path / "v.safetensors")), config, dtype)
    full = AutoencoderKLMiniMaxH3.from_pretrained(str(release / "vae"), torch_dtype = torch.float32)
    typed = AutoencoderKLMiniMaxH3.from_pretrained(str(release / "vae"), torch_dtype = dtype)
    mine, want, types_ = (dict(m.state_dict()) for m in (got, full, typed))
    assert mine.keys() == want.keys()
    for name, tensor in mine.items():
        assert tensor.dtype == types_[name].dtype, name
        assert torch.equal(tensor, want[name].half().to(tensor.dtype)), name
    assert not got.training and not any(p.is_meta for p in got.parameters())
    z = torch.randn(1, 24, 7, 4, 4, generator = torch.Generator().manual_seed(0))
    a, b = got.decode(z).sample.float(), full.decode(z).sample.float()
    assert (a - b).norm() / b.norm() < 0.02


@pytest.mark.parametrize(
    "case", ["pinned", "refused", "larger_pc", "nvidia", "other_radeon", "no_budget", "off"]
)
def test_a_small_pc_with_a_radeon_reads_the_vae_straight_into_pinned_ram(
    release, tmp_path, monkeypatch, case
):
    """Converted into private RAM first, 5 GB went to swap before the end of the load pinned them."""
    import torch

    from core.inference import video_minimax_h3 as h3
    from core.inference import video_minimax_h3_residency as residency
    from core.inference import video_minimax_h3_te as te
    from core.inference import video_minimax_h3_vae_hosted as hosted

    monkeypatch.setattr(residency, "_on_rocm", lambda: case != "nvidia")
    monkeypatch.setattr(h3, "h3_small_host", lambda: case != "larger_pc")
    monkeypatch.setattr(h3, "h3_radeon_16gb", lambda: case != "other_radeon")
    monkeypatch.setattr(te, "h3_te_pin_allowed", lambda *_a, **_k: case != "no_budget")
    monkeypatch.setenv("UNSLOTH_H3_VAE_PINNED_SWAP", "0" if case == "off" else "1")
    monkeypatch.setattr(hosted._PinnedRoom, "_ARENA", 1 << 16)
    stock, arenas = torch.empty, []

    def empty(
        *args,
        pin_memory = False,
        **kwargs,
    ):
        if not pin_memory:
            return stock(*args, **kwargs)
        if case == "refused" and arenas:
            raise RuntimeError("HIP out of memory")
        arenas.append(stock(*args, **kwargs))
        return arenas[-1]

    monkeypatch.setattr(torch, "empty", empty)
    config = json.loads((release / "vae" / "config.json").read_text())
    path = str(_write_hosted(release, tmp_path / "v.safetensors"))
    dropped = []

    def fadvise(fd, *span):
        dropped.append((os.path.sameopenfile(fd, vae_file.fileno()), *span))

    vae_file = open(path, "rb")
    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising = False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising = False)
    logged = []
    logger = types.SimpleNamespace(
        info = lambda m, *a: logged.append(m % a), warning = lambda m, *a: logged.append(m % a)
    )
    got = hosted.load_h3_hosted_vae(path, config, torch.bfloat16, logger = logger)
    spans = [(a.data_ptr(), a.data_ptr() + a.numel()) for a in arenas]
    inside = [any(lo <= t.data_ptr() < hi for lo, hi in spans) for t in got.state_dict().values()]
    assert all(inside) if case == "pinned" else not any(inside)
    assert ("straight into pinned RAM" in logged[-1]) == (case == "pinned")
    assert bool(arenas) == (case in ("pinned", "refused"))
    vae_file.close()
    assert dropped == ([(True, 0, 0, 4)] if case == "pinned" else [])
    monkeypatch.setattr(hosted, "_pin_while_reading", lambda: False)
    want = hosted.load_h3_hosted_vae(path, config, torch.bfloat16).state_dict()
    for name, tensor in got.state_dict().items():
        assert tensor.dtype == want[name].dtype and torch.equal(tensor, want[name]), name


@pytest.mark.parametrize("integrated", [True, False])
def test_the_hosted_file_is_read_like_the_released_shards(
    monkeypatch, release, tmp_path, integrated
):
    import safetensors
    import torch

    from core.inference.safetensors_pread import _supports_backend, pread_safetensors
    from core.inference.video_minimax_h3_vae_hosted import load_h3_hosted_vae

    if not _supports_backend(safetensors.safe_open):
        pytest.skip("this safetensors has no backend keyword")
    monkeypatch.delenv("UNSLOTH_SAFETENSORS_PREAD", raising = False)
    path = str(_write_hosted(release, tmp_path / "v.safetensors"))
    config = json.loads((release / "vae" / "config.json").read_text())
    want = load_h3_hosted_vae(path, config, torch.bfloat16).state_dict()
    backends: list = []
    real = safetensors.safe_open

    def spy(name, *a, **k):
        if str(name) == path:
            backends.append(k.get("backend"))
        return real(name, *a, **k)

    spy.__wrapped__ = real
    monkeypatch.setattr(safetensors, "safe_open", spy)
    with pread_safetensors(integrated_cuda = integrated):
        got = load_h3_hosted_vae(path, config, torch.bfloat16).state_dict()
    assert backends[-1] == ("pread" if integrated else None)
    assert all(torch.equal(got[n], t) for n, t in want.items())


def _run_load(
    monkeypatch,
    release: Path,
    tmp_path: Path,
    hosted_file: Path,
    *,
    backend = None,
) -> tuple:
    """``_run_load`` through the real plan, fetch and modular load, with the Hub replaced by local files."""
    _hub(monkeypatch)
    fetched: list = []

    def download(repo, name, *_a, **_k):
        fetched.append((repo, name))
        return str(hosted_file)

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", download)
    staged = tmp_path / "staged"

    def predownload(*_a, **kw):
        shutil.copytree(release, staged)
        if "vae" in kw["skip_te_components"]:
            for shard in (staged / "vae").glob("*.safetensors"):
                shard.unlink()
        index = (staged / "modular_model_index.json").read_text()
        (staged / "modular_model_index.json").write_text(index.replace(str(release), str(staged)))
        return str(staged)

    if backend is None:
        backend = VideoBackend()
    monkeypatch.setattr(backend, "_predownload_base", predownload)
    monkeypatch.setattr(video_mod, "_h3_preload_host_shortfall", lambda *a, **k: None)
    backend._load_token = 7
    backend._loading = video_mod._VideoLoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        transformer_quant = "none",
        text_encoder_quant = "none",
        speed_mode = "off",
        _load_token = 7,
    )
    return backend, fetched, staged


@pytest.mark.parametrize("pinned, enabled", [(False, True), (True, True), (False, False)])
def test_cancel_during_hosted_vae_read(monkeypatch, release, tmp_path, pinned, enabled):
    from core.inference import video_minimax_h3_vae_hosted as hosted

    path = _write_hosted(release, tmp_path / "hosted" / "v.safetensors")
    _expect(monkeypatch, path)
    backend = VideoBackend()
    if enabled:
        monkeypatch.delenv("UNSLOTH_DIFFUSION_LOAD_STOP", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DIFFUSION_LOAD_STOP", "0")
    monkeypatch.setattr(hosted, "_pin_while_reading", lambda: pinned)
    if pinned:
        import torch
        monkeypatch.setattr(
            hosted._PinnedRoom, "empty", lambda self, shape, dtype: torch.empty(shape, dtype = dtype)
        )
    join = hosted._join
    copies, waiting, warnings = [], [], []
    warn = video_mod.logger.warning

    def record(message, *args, **kwargs):
        if str(message).startswith("video.h3_hosted_vae:"):
            warnings.append(message)
        return warn(message, *args, **kwargs)

    monkeypatch.setattr(video_mod.logger, "warning", record)

    def copy(*args):
        tensor = join(*args)
        copies.append(tensor.numel())
        if len(copies) == 1:
            backend.unload()
            waiting.append(backend.stopped_load_running())
        return tensor

    monkeypatch.setattr(hosted, "_join", copy)
    _run_load(monkeypatch, release, tmp_path, path, backend = backend)
    assert backend._state is None and backend._loading is None
    assert not backend.stopped_load_running()
    assert waiting == [True]
    assert not warnings
    if enabled:
        assert len(copies) == 1
    else:
        assert len(copies) > 1


def test_a_failure_inside_the_load_reads_the_released_vae_from_the_hub(
    monkeypatch, release, tmp_path
):
    """The staged folder has no shards: the component goes back to the repo it was staged from."""
    from core.inference import diffusion_component_fetch as fetch
    from core.inference import video_minimax_h3_vae_hosted as hosted_mod

    hosted = _write_hosted(release, tmp_path / "hosted" / "v.safetensors")
    _expect(monkeypatch, hosted)

    def broken(*_a, **_k):
        raise ValueError("unreadable")

    seen: dict = {}
    real = fetch.load_components_strict

    def load(pipe, **kw):
        assert getattr(pipe, "vae", None) is None
        sources = dict(kw["pretrained_model_name_or_path"])
        seen["vae"] = sources["vae"]
        sources["vae"] = str(release)
        kw["pretrained_model_name_or_path"] = sources
        kw.pop("revision", None)
        return real(pipe, **kw)

    monkeypatch.setattr(hosted_mod, "load_h3_hosted_vae", broken)
    monkeypatch.setattr(fetch, "load_components_strict", load)
    monkeypatch.setattr(
        video_mod,
        "_h3_mirrored_component_sources",
        lambda pipe, *a, staged_dir = None, **k: {"vae": staged_dir},
    )
    backend, _fetched, _staged = _run_load(monkeypatch, release, tmp_path, hosted)
    assert backend._state is not None, getattr(backend._loading, "error", None)
    assert seen["vae"] == MIRROR
    assert backend._state.pipe.vae is not None


def test_the_load_reads_the_hosted_vae_and_no_shards(monkeypatch, release, tmp_path):
    import torch
    from safetensors.torch import load_file

    hosted = _write_hosted(release, tmp_path / "hosted" / "v.safetensors")
    _expect(monkeypatch, hosted)
    backend, fetched, staged = _run_load(monkeypatch, release, tmp_path, hosted)
    assert backend._state is not None, getattr(backend._loading, "error", None)
    assert fetched == [(VAE_REPO, VAE_FILE)]
    assert not list((staged / "vae").glob("*.safetensors"))
    vae = backend._state.pipe.vae
    released = {}
    for shard in (release / "vae").glob("*.safetensors"):
        released.update(load_file(shard))
    name = "decoder.transformer_blocks.0.attn.to_k.weight"
    got = vae.state_dict()[name]
    assert torch.equal(got, released[name].half().to(got.dtype))


@pytest.mark.parametrize("fault", ["cut off", "another layout"])
def test_a_damaged_or_replaced_hosted_file_loads_the_released_vae(
    monkeypatch, release, tmp_path, fault
):
    """Seen before the base pull, which then brings the shards."""
    import torch

    bad = _write_hosted(release, tmp_path / "hosted" / "v.safetensors")
    _expect(monkeypatch, bad)
    if fault == "cut off":
        bad.write_bytes(bad.read_bytes()[:-64])
    else:
        _write_hosted(release, bad, latents_mean = torch.ones(24))
    backend, fetched, staged = _run_load(monkeypatch, release, tmp_path, bad)
    assert backend._state is not None, getattr(backend._loading, "error", None)
    assert fetched == [(VAE_REPO, VAE_FILE)]
    assert list((staged / "vae").glob("*.safetensors"))
    assert backend._state.pipe.vae is not None
