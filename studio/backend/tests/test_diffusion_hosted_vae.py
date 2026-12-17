# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hosted bf16 VAE (diffusion_hosted_vae). CPU, tiny, no network."""

from __future__ import annotations

import json
import logging
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_hosted_vae as hv
from core.inference.diffusion_families import detect_family

BASE = "Qwen/Qwen-Image-2.1"
REPO = "unsloth/Qwen-Image-2.1-FP8"
FILE = "vae/qwen_image_2.1_vae_bf16.safetensors"


@pytest.fixture
def fam():
    family = detect_family(BASE)
    assert family is not None and family.name == "qwen-image-2.1"
    return family


@pytest.fixture(autouse = True)
def _switch_on(monkeypatch):
    monkeypatch.delenv(hv.HOSTED_VAE_ENV, raising = False)


def test_the_registry_names_the_hosted_file_for_the_base_and_its_mirror(fam):
    assert hv.hosted_vae_source(fam, BASE) == (REPO, FILE)
    assert hv.hosted_vae_source(fam, "unsloth/Qwen-Image-2.1") == (REPO, FILE)
    # Turbo's own vae/ is already bf16; forks and unknown bases never take it.
    assert hv.hosted_vae_source(fam, "Qwen/Qwen-Image-2.1-Turbo") is None
    assert hv.hosted_vae_source(fam, "someone/Qwen-Image-2.1-fork") is None
    assert hv.hosted_vae_source(fam, None) is None


@pytest.mark.parametrize("kind", ["pipeline", "gguf"])
def test_only_a_bf16_load_can_use_it(fam, monkeypatch, kind):
    assert hv.hosted_vae_wanted(fam, BASE, kind = kind, dtype = torch.bfloat16) == (REPO, FILE)
    for dtype in (torch.float16, torch.float32):
        assert hv.hosted_vae_wanted(fam, BASE, kind = kind, dtype = dtype) is None
    for other in ("single_file", None):
        assert hv.hosted_vae_wanted(fam, BASE, kind = other, dtype = torch.bfloat16) is None
    monkeypatch.setenv(hv.HOSTED_VAE_ENV, "0")
    assert hv.hosted_vae_wanted(fam, BASE, kind = kind, dtype = torch.bfloat16) is None


def test_other_families_have_no_hosted_vae():
    for repo in ("Qwen/Qwen-Image", "black-forest-labs/FLUX.1-dev", "Tongyi-MAI/Z-Image-Turbo"):
        family = detect_family(repo)
        assert family is not None
        assert hv.hosted_vae_source(family, repo) is None


def _paths_api(
    monkeypatch,
    size = 675_480_808,
    fail = False,
):
    import huggingface_hub
    class _Api:
        def __init__(self, token = None):
            pass

        def get_paths_info(self, repo_id, paths):
            if fail:
                raise RuntimeError("404 Client Error")
            return [types.SimpleNamespace(path = p, size = size) for p in paths]

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)


def test_the_plan_drops_vae_only_when_the_hub_lists_the_file(fam, monkeypatch):
    _paths_api(monkeypatch)
    got = hv.hosted_vae_plan_files(fam, BASE, kind = "pipeline", dtype = torch.bfloat16)
    assert got == {"vae": (REPO, [(FILE, 675_480_808)])}
    assert hv.hosted_vae_plan_files(fam, BASE, kind = "pipeline", dtype = torch.float16) == {}
    assert (
        hv.hosted_vae_plan_files(
            fam, BASE, kind = "pipeline", dtype = torch.bfloat16, local_files_only = True
        )
        == {}
    )
    _paths_api(monkeypatch, fail = True)
    assert hv.hosted_vae_plan_files(fam, BASE, kind = "pipeline", dtype = torch.bfloat16) == {}


def test_the_skip_drops_only_vae_weights():
    from core.inference.diffusion_te_prequant import is_prequant_covered_weight

    assert is_prequant_covered_weight("vae/diffusion_pytorch_model.safetensors", ("vae",))
    assert not is_prequant_covered_weight("vae/config.json", ("vae",))
    assert not is_prequant_covered_weight("transformer/x.safetensors", ("vae",))


def _vae_class():
    cls = getattr(diffusers, "AutoencoderKLQwenImage21", None)
    if cls is not None:
        return cls, {
            "base_dim": 32,
            "decoder_base_dim": 32,
            "z_dim": 4,
            "dim_mult": [1, 1],
            "num_res_blocks": 1,
            "temperal_downsample": [False],
            "latents_mean": [0.0] * 4,
            "latents_std": [1.0] * 4,
        }
    return diffusers.AutoencoderKLWan, {
        "base_dim": 8,
        "z_dim": 4,
        "dim_mult": [1, 2],
        "num_res_blocks": 1,
        "temperal_downsample": [False],
        "latents_mean": [0.0] * 4,
        "latents_std": [1.0] * 4,
    }


@pytest.fixture
def tiny(tmp_path):
    """A base folder with an fp32 vae/ (as the Hub stores it) and the bf16 single file cast from it."""
    from safetensors.torch import save_file

    cls, cfg = _vae_class()
    torch.manual_seed(0)
    dense = cls(**cfg)
    base = tmp_path / "base"
    dense.save_pretrained(base / "vae")
    hosted = tmp_path / "hosted.safetensors"
    save_file(
        {k: v.to(torch.bfloat16).contiguous() for k, v in dense.state_dict().items()}, str(hosted)
    )
    return types.SimpleNamespace(cls = cls, base = str(base), hosted = str(hosted), tmp = tmp_path)


def _hub(monkeypatch, path):
    import huggingface_hub

    seen: list = []

    def fake(repo_id, filename, **kwargs):
        seen.append((repo_id, filename))
        if path is None:
            raise FileNotFoundError(f"{repo_id}/{filename} not found")
        return path

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    return seen


def _kwargs(fam, tiny, **over):
    kw = dict(
        kind = "pipeline",
        dtype = torch.bfloat16,
        config_source = tiny.base,
        logger = logging.getLogger("t"),
    )
    kw.update(over)
    return kw


def test_the_hosted_file_builds_the_module_from_pretrained_builds(fam, tiny, monkeypatch, caplog):
    seen = _hub(monkeypatch, tiny.hosted)
    with caplog.at_level(logging.INFO):
        got = hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny))
    assert seen == [(REPO, FILE)]
    assert "diffusion.hosted_vae: reading" in caplog.text
    vae = got["vae"]
    ref = tiny.cls.from_pretrained(tiny.base, subfolder = "vae", torch_dtype = torch.bfloat16)
    assert type(vae) is type(ref)
    a, b = vae.state_dict(), ref.state_dict()
    assert set(a) == set(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    assert not vae.training
    z = torch.randn(1, 4, 1, 4, 4, dtype = torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(vae.decode(z).sample, ref.decode(z).sample)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_other_dtypes_never_open_it(fam, tiny, monkeypatch, dtype):
    seen = _hub(monkeypatch, tiny.hosted)
    assert (
        hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny, dtype = getattr(torch, dtype)))
        == {}
    )
    assert seen == []


def test_kill_switch(fam, tiny, monkeypatch):
    seen = _hub(monkeypatch, tiny.hosted)
    monkeypatch.setenv(hv.HOSTED_VAE_ENV, "0")
    assert hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny)) == {}
    assert seen == []


def test_a_mirrored_file_is_read_in_place_not_downloaded(fam, tiny, monkeypatch):
    from safetensors.torch import load_file, save_file

    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    mirror = tiny.tmp / "mirror"
    dest = mirror / REPO / FILE
    dest.parent.mkdir(parents = True)
    save_file(load_file(tiny.hosted), str(dest))
    monkeypatch.setenv(TE_PREQUANT_MIRROR_ENV, str(mirror))
    seen = _hub(monkeypatch, None)
    got = hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny))
    assert seen == []
    assert "vae" in got


def test_a_missing_file_leaves_the_staged_vae(fam, tiny, monkeypatch, caplog):
    _hub(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        assert hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny)) == {}
    assert "not used" in caplog.text


def test_a_mismatched_file_is_refused(fam, tiny, monkeypatch, caplog):
    from safetensors.torch import load_file, save_file

    state = load_file(tiny.hosted)
    key = sorted(state)[0]
    state[key] = torch.zeros(3, dtype = torch.bfloat16)
    bad = tiny.tmp / "bad.safetensors"
    save_file(state, str(bad))
    _hub(monkeypatch, str(bad))
    with caplog.at_level(logging.WARNING):
        assert hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny)) == {}
    assert "not used" in caplog.text


def test_an_fp32_file_is_not_a_bf16_source(fam, tiny, monkeypatch):
    from safetensors.torch import load_file, save_file

    fp32 = tiny.tmp / "fp32.safetensors"
    save_file({k: v.float() for k, v in load_file(tiny.hosted).items()}, str(fp32))
    _hub(monkeypatch, str(fp32))
    assert hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny)) == {}


def test_when_the_plan_dropped_vae_a_miss_loads_the_base_vae_itself(fam, tiny, monkeypatch):
    _hub(monkeypatch, None)
    asked: list = []

    def from_pretrained(source, **kwargs):
        asked.append((source, kwargs["subfolder"], kwargs["torch_dtype"]))
        return "dense-vae"

    monkeypatch.setattr(tiny.cls, "from_pretrained", from_pretrained)
    got = hv.hosted_vae_pipe_kwargs(fam, BASE, **_kwargs(fam, tiny, dense_staged = False))
    assert got == {"vae": "dense-vae"}
    assert asked == [(BASE, "vae", torch.bfloat16)]
    # Same when the load landed at another dtype than the plan assumed.
    asked.clear()
    got = hv.hosted_vae_pipe_kwargs(
        fam, BASE, **_kwargs(fam, tiny, dense_staged = False, dtype = torch.float32)
    )
    assert got == {"vae": "dense-vae"} and asked == [(BASE, "vae", torch.float32)]


def test_the_backend_plans_through_the_load_target(fam, monkeypatch):
    from core.inference import diffusion as diff

    _paths_api(monkeypatch)
    backend = diff.DiffusionBackend.__new__(diff.DiffusionBackend)
    monkeypatch.setattr(
        backend,
        "_target_for_ordinal",
        lambda f, o: types.SimpleNamespace(dtype = torch.bfloat16),
        raising = False,
    )
    got = backend._hosted_vae_plan_files(fam, "pipeline", BASE, None, None, False)
    assert got == {"vae": (REPO, [(FILE, 675_480_808)])}
    monkeypatch.setattr(
        backend,
        "_target_for_ordinal",
        lambda f, o: types.SimpleNamespace(dtype = torch.float16),
        raising = False,
    )
    assert backend._hosted_vae_plan_files(fam, "pipeline", BASE, None, None, False) == {}
    assert json.dumps(got)


def test_an_anonymous_token_reaches_every_hub_call_as_false(fam, monkeypatch, tmp_path):
    import huggingface_hub

    seen = []

    class _Api:
        def __init__(self, token = None):
            seen.append(("plan", token))

        def get_paths_info(self, repo_id, paths):
            return [types.SimpleNamespace(path = p, size = 1) for p in paths]

    def _download(repo_id, filename, **kw):
        seen.append((filename, kw.get("token", "omitted")))
        if filename == "vae/config.json":
            path = tmp_path / "config.json"
            path.write_text(json.dumps({"_class_name": "AutoencoderKL"}))
            return str(path)
        raise RuntimeError("stop")

    class _Vae:
        @classmethod
        def from_pretrained(cls, base, **kw):
            seen.append(("dense", kw.get("token", "omitted")))
            return object()

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    monkeypatch.setattr(diffusers, "AutoencoderKL", _Vae)
    import core.inference.diffusion_te_prequant as tp

    monkeypatch.setattr(tp, "te_prequant_mirror_path", lambda *a, **k: None)

    assert hv.hosted_vae_plan_files(
        fam, BASE, kind = "pipeline", dtype = torch.bfloat16, hf_token = False
    )
    out = hv.hosted_vae_pipe_kwargs(
        fam,
        BASE,
        kind = "pipeline",
        dtype = torch.bfloat16,
        hf_token = False,
        config_source = str(tmp_path / "missing"),
        dense_staged = False,
    )
    assert "vae" in out
    assert seen == [("plan", False), (FILE, False), ("vae/config.json", False), ("dense", False)]


def test_offline_pipeline_keeps_the_hosted_vae_after_a_cache_move(fam, tiny, monkeypatch):
    from huggingface_hub import constants
    from safetensors.torch import load_file, save_file

    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    previous, active = tiny.tmp / "previous", tiny.tmp / "active"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(previous))

    def stage(root, weights):
        repo = root / ("models--" + REPO.replace("/", "--"))
        (repo / "refs").mkdir(parents = True)
        revision = "a" * 40
        (repo / "refs/main").write_text(revision)
        path = repo / "snapshots" / revision / FILE
        path.parent.mkdir(parents = True)
        save_file(weights, str(path))

    # A hosted pipeline stages only the base config. A dense fallback cannot load it.
    (Path(tiny.base) / "vae/diffusion_pytorch_model.safetensors").unlink()
    kwargs = _kwargs(fam, tiny, cache_dir = str(active), local_files_only = True)
    assert hv.hosted_vae_pipe_kwargs(fam, BASE, **kwargs) == {}
    weights = load_file(tiny.hosted)
    key = next(iter(weights))
    stage(previous, weights)
    module = hv.hosted_vae_pipe_kwargs(fam, BASE, **kwargs)["vae"]
    assert torch.equal(module.state_dict()[key], weights[key])

    # The active root still wins if the same file is present in both.
    weights[key] = torch.full_like(weights[key], 7)
    stage(active, weights)
    module = hv.hosted_vae_pipe_kwargs(fam, BASE, **kwargs)["vae"]
    assert torch.equal(module.state_dict()[key], weights[key])


@pytest.fixture
def gguf_cache(monkeypatch, tiny):
    from huggingface_hub import constants

    from core.inference.diffusion_dense_twins import tensor_digest
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.setattr(hv, "_QWEN21_VAE_BYTES", Path(tiny.hosted).stat().st_size)
    monkeypatch.setattr(hv, "_QWEN21_VAE_LAYOUT", tensor_digest([tiny.hosted]))
    root = tiny.tmp / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    repo = root / ("models--" + REPO.replace("/", "--"))
    (repo / "refs").mkdir(parents = True)
    revision = "a" * 40
    (repo / "refs/main").write_text(revision)
    path = repo / "snapshots" / revision / FILE
    path.parent.mkdir(parents = True)
    path.write_bytes(Path(tiny.hosted).read_bytes())
    return str(root), path


@pytest.mark.parametrize("offline", [False, True])
def test_gguf_config_only_base_uses_the_cached_decoder(fam, tiny, gguf_cache, monkeypatch, offline):
    root, path = gguf_cache
    ref = tiny.cls.from_pretrained(tiny.base, subfolder = "vae", torch_dtype = torch.bfloat16)
    (Path(tiny.base) / "vae/diffusion_pytorch_model.safetensors").unlink()
    seen = _hub(monkeypatch, None)
    kw = dict(kind = "gguf", dtype = torch.bfloat16, cache_dir = root, local_files_only = offline)
    if offline:
        kw["cache_dir"] = str(tiny.tmp / "empty-models-dir")
    plan = hv.hosted_vae_plan_files(fam, BASE, **kw)
    assert plan == ({} if offline else {"vae": (REPO, [(FILE, path.stat().st_size)])})
    vae = hv.hosted_vae_pipe_kwargs(
        fam, "unsloth/Qwen-Image-2.1", **kw, config_source = tiny.base, dense_staged = not plan
    )["vae"]
    assert seen == []
    assert type(vae) is type(ref)
    z = torch.randn(1, 4, 1, 4, 4, dtype = torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(vae.decode(z).sample, ref.decode(z).sample)


def test_gguf_rejects_incompatible_or_evicted_cache(fam, tiny, gguf_cache, monkeypatch):
    root, path = gguf_cache
    seen = _hub(monkeypatch, None)
    kw = dict(kind = "gguf", dtype = torch.bfloat16, cache_dir = root)
    assert not hv.hosted_vae_plan_files(fam, "Qwen/Qwen-Image-2.1-Turbo", **kw)
    assert not hv.hosted_vae_plan_files(fam, "someone/Qwen-Image-2.1-fork", **kw)
    original = path.read_bytes()
    path.write_bytes(original.replace(b"decoder.", b"unknown.", 1))
    assert not hv.hosted_vae_plan_files(fam, BASE, **kw)
    path.write_bytes(original[:-1])
    assert not hv.hosted_vae_plan_files(fam, BASE, **kw)
    path.unlink()
    assert not hv.hosted_vae_plan_files(fam, BASE, **kw)
    assert not hv.hosted_vae_pipe_kwargs(fam, BASE, **kw, config_source = tiny.base)
    dense = []

    def load(base, **kwargs):
        dense.append((base, kwargs["token"], kwargs["local_files_only"]))
        return "dense"

    monkeypatch.setattr(tiny.cls, "from_pretrained", load)
    assert hv.hosted_vae_pipe_kwargs(
        fam,
        BASE,
        **kw,
        config_source = tiny.base,
        dense_staged = False,
        hf_token = False,
        local_files_only = False,
    ) == {"vae": "dense"}
    assert dense == [(BASE, False, True)]
    assert seen == []

    def missing(base, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("No dense weights")

    monkeypatch.setattr(tiny.cls, "from_pretrained", missing)
    with pytest.raises(RuntimeError, match = "Retry the load"):
        hv.hosted_vae_pipe_kwargs(fam, BASE, **kw, config_source = tiny.base, dense_staged = False)


def test_gguf_plan_keeps_config_and_skips_only_the_reused_weight(gguf_cache, monkeypatch):
    from core.inference import diffusion as dmod
    from .test_diffusion_backend import _fake_hf_api, _FakeSibling, _no_dense_prefetch

    repo = "unsloth/Qwen-Image-2.1-GGUF"
    name = "qwen-image-2.1-Q4_K_M.gguf"
    weight = "vae/diffusion_pytorch_model.safetensors"
    root, path = gguf_cache
    _fake_hf_api(
        monkeypatch,
        {
            repo: [_FakeSibling(name, 400)],
            BASE: [_FakeSibling("vae/config.json", 16), _FakeSibling(weight, 900)],
        },
    )
    _no_dense_prefetch(monkeypatch)
    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: root)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda repo, *a, **kw: repo)
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **kw: None)
    backend = dmod.DiffusionBackend()
    monkeypatch.setattr(
        backend, "_target_for_ordinal", lambda *a: types.SimpleNamespace(dtype = torch.bfloat16)
    )

    def plan():
        return backend.download_plan(
            repo,
            gguf_filename = name,
            base_repo = BASE,
            transformer_quant = "off",
            text_encoder_quant = "off",
            discover_text_encoders = False,
            memory_verdict = False,
        )

    warm = plan()
    assert not warm["plan_failed"]
    assert warm["total_bytes"] == 416
    assert warm["required_bytes"] == 416 + path.stat().st_size
    assert {f for entry in warm["entries"] for f in entry["files"]} == {name, "vae/config.json"}
    path.unlink()
    cold = plan()
    assert cold["total_bytes"] == cold["required_bytes"] == 1316
    assert {f for entry in cold["entries"] for f in entry["files"]} == {
        name,
        "vae/config.json",
        weight,
    }


def test_gguf_cached_decoder_survives_encoder_ref_advance(fam, tiny, gguf_cache, monkeypatch):
    import huggingface_hub
    from safetensors.torch import load_file, save_file

    root, path = gguf_cache
    ref = tiny.cls.from_pretrained(tiny.base, subfolder = "vae", torch_dtype = torch.bfloat16)
    (Path(tiny.base) / "vae/diffusion_pytorch_model.safetensors").unlink()
    repo_dir = Path(root) / ("models--" + REPO.replace("/", "--"))
    new_rev = "b" * 40
    new_snap = repo_dir / "snapshots" / new_rev
    new_snap.mkdir(parents = True)
    kw = dict(kind = "gguf", dtype = torch.bfloat16, cache_dir = root)

    scope_fn = getattr(hv, "cached_hosted_vae_scope", None)
    assert callable(scope_fn), "cached_hosted_vae_scope is missing"
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", raising = False)

    with scope_fn():
        plan = hv.hosted_vae_plan_files(fam, BASE, **kw)
        assert plan == {"vae": (REPO, [(FILE, path.stat().st_size)])}
        (repo_dir / "refs" / "main").write_text(new_rev)
        assert huggingface_hub.try_to_load_from_cache(REPO, FILE, cache_dir = root) is None
        vae = hv.hosted_vae_pipe_kwargs(
            fam, BASE, **kw, config_source = tiny.base, dense_staged = False
        )["vae"]
        z = torch.randn(1, 4, 1, 4, 4, dtype = torch.bfloat16)
        with torch.no_grad():
            assert torch.equal(vae.decode(z).sample, ref.decode(z).sample)

        other = new_snap / FILE
        other.parent.mkdir(parents = True, exist_ok = True)
        altered = {k: torch.full_like(v, 0.25) for k, v in load_file(str(path)).items()}
        save_file(altered, str(other))
        assert other.stat().st_size == path.stat().st_size
        still_pinned = hv.hosted_vae_pipe_kwargs(
            fam, BASE, **kw, config_source = tiny.base, dense_staged = False
        )["vae"]
        first_key = next(iter(altered))
        assert torch.equal(still_pinned.state_dict()[first_key], ref.state_dict()[first_key])

        original_bytes = path.read_bytes()
        path.write_bytes(b"short")
        with pytest.raises(RuntimeError, match = "Retry the load"):
            hv.hosted_vae_pipe_kwargs(fam, BASE, **kw, config_source = tiny.base, dense_staged = False)
        path.unlink()
        with pytest.raises(RuntimeError, match = "Retry the load"):
            hv.hosted_vae_pipe_kwargs(fam, BASE, **kw, config_source = tiny.base, dense_staged = False)

    with scope_fn():
        assert hv.hosted_vae_plan_files(fam, BASE, **kw)
        fresh = hv.hosted_vae_pipe_kwargs(
            fam, BASE, **kw, config_source = tiny.base, dense_staged = False
        )["vae"]
        assert torch.equal(fresh.state_dict()[first_key], altered[first_key])

    old_rev = "a" * 40
    path.write_bytes(original_bytes)
    other.unlink()
    (repo_dir / "refs" / "main").write_text(old_rev)
    monkeypatch.setenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", "0")
    with scope_fn():
        assert hv.hosted_vae_plan_files(fam, BASE, **kw)
        (repo_dir / "refs" / "main").write_text(new_rev)
        with pytest.raises(RuntimeError, match = "Retry the load"):
            hv.hosted_vae_pipe_kwargs(fam, BASE, **kw, config_source = tiny.base, dense_staged = False)


def test_gguf_run_load_keeps_cached_vae_out_of_download_progress_and_survives_ref_advance(
    fam, tiny, gguf_cache, monkeypatch
):
    from core.inference import diffusion as dmod
    from .test_diffusion_backend import _fake_hf_api, _FakeSibling, _no_dense_prefetch

    repo = "unsloth/Qwen-Image-2.1-GGUF"
    name = "qwen-image-2.1-Q4_K_M.gguf"
    root, path = gguf_cache
    (Path(tiny.base) / "vae/diffusion_pytorch_model.safetensors").unlink()
    _fake_hf_api(
        monkeypatch,
        {
            repo: [_FakeSibling(name, 400)],
            BASE: [
                _FakeSibling("vae/config.json", 16),
                _FakeSibling("vae/diffusion_pytorch_model.safetensors", 900),
            ],
        },
    )
    _no_dense_prefetch(monkeypatch)
    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: root)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda r, *a, **kw: r)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **kw: BASE)
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **kw: None)
    for guard in (
        "assert_flux2_pick_compatible",
        "assert_flux3_pick_compatible",
        "assert_pick_is_not_speech",
    ):
        monkeypatch.setattr(dmod, guard, lambda *a, **kw: None)

    backend = dmod.DiffusionBackend()
    backend._load_token = 11
    backend._loading = dmod._LoadingState(repo_id = repo, base_repo = BASE)
    monkeypatch.setattr(
        backend, "_target_for_ordinal", lambda *a: types.SimpleNamespace(dtype = torch.bfloat16)
    )
    monkeypatch.setattr(backend, "_te_prequant_plan_files", lambda *a, **kw: {})
    monkeypatch.setattr(backend, "_dit_prequant_plan_source", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "_pipeline_planned_denoiser_scheme", lambda *a, **kw: None)
    monkeypatch.setattr(backend, "declared_footprint_shortfall", lambda *a, **kw: None)

    repo_dir = Path(root) / ("models--" + REPO.replace("/", "--"))
    new_rev = "b" * 40
    (repo_dir / "snapshots" / new_rev).mkdir(parents = True, exist_ok = True)

    gguf_repo_dir = Path(root) / ("models--" + repo.replace("/", "--"))
    (gguf_repo_dir / "refs").mkdir(parents = True, exist_ok = True)
    (gguf_repo_dir / "refs" / "main").write_text("c" * 40)
    staged_gguf = gguf_repo_dir / "snapshots" / ("c" * 40) / name
    staged_gguf.parent.mkdir(parents = True, exist_ok = True)

    base_repo_dir = Path(root) / ("models--" + BASE.replace("/", "--"))
    (base_repo_dir / "refs").mkdir(parents = True, exist_ok = True)
    (base_repo_dir / "refs" / "main").write_text("d" * 40)
    staged_cfg = base_repo_dir / "snapshots" / ("d" * 40) / "vae" / "config.json"
    staged_cfg.parent.mkdir(parents = True, exist_ok = True)

    def fake_prefetch(*_a, **_kw):
        staged_gguf.write_bytes(b"x" * 400)
        staged_cfg.write_bytes(b"{" + b" " * 14 + b"}")
        return tiny.base

    captured: dict = {}

    def fake_load_pipeline(**kwargs):
        captured["expected_bytes"] = backend._loading.expected_bytes
        captured["planned_files"] = backend._loading.planned_files
        (repo_dir / "refs" / "main").write_text(new_rev)
        captured["progress_after_ref_advance"] = backend.load_progress()
        captured["vae_kwargs"] = hv.hosted_vae_pipe_kwargs(
            fam,
            BASE,
            kind = "gguf",
            dtype = torch.bfloat16,
            cache_dir = root,
            config_source = tiny.base,
            dense_staged = not kwargs.get("_hosted_vae_planned", False),
        )

    monkeypatch.setattr(backend, "_prefetch_files", fake_prefetch)
    monkeypatch.setattr(backend, "load_pipeline", fake_load_pipeline)

    backend._run_load(
        repo_id = repo,
        gguf_filename = name,
        base_repo = BASE,
        model_kind = "gguf",
        transformer_quant = "off",
        text_encoder_quant = "off",
        _load_token = 11,
    )
    assert backend.load_progress()["phase"] != "error", backend.load_progress()
    assert captured["expected_bytes"] == 416
    assert {f for _r, f, _s in captured["planned_files"]} == {name, "vae/config.json"}
    assert captured["progress_after_ref_advance"]["phase"] == "finalizing"
    assert "vae" in captured["vae_kwargs"]


def test_gguf_and_offline_pipeline_reuse_older_vae_snapshot_on_later_loads(
    fam, tiny, gguf_cache, monkeypatch
):
    import huggingface_hub

    root, path = gguf_cache
    ref = tiny.cls.from_pretrained(tiny.base, subfolder = "vae", torch_dtype = torch.bfloat16)
    (Path(tiny.base) / "vae/diffusion_pytorch_model.safetensors").unlink()
    repo_dir = Path(root) / ("models--" + REPO.replace("/", "--"))
    new_rev = "b" * 40
    (repo_dir / "snapshots" / new_rev).mkdir(parents = True, exist_ok = True)
    # Simulate Load #2: an earlier encoder or denoiser fetch already moved refs/main to ``new_rev``.
    (repo_dir / "refs" / "main").write_text(new_rev)
    assert huggingface_hub.try_to_load_from_cache(REPO, FILE, cache_dir = root) is None

    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", raising = False)
    kw = dict(kind = "gguf", dtype = torch.bfloat16, cache_dir = root)
    with hv.cached_hosted_vae_scope():
        plan = hv.hosted_vae_plan_files(fam, BASE, **kw)
        assert plan == {"vae": (REPO, [(FILE, path.stat().st_size)])}
        vae = hv.hosted_vae_pipe_kwargs(
            fam, BASE, **kw, config_source = tiny.base, dense_staged = False
        )["vae"]
        z = torch.randn(1, 4, 1, 4, 4, dtype = torch.bfloat16)
        with torch.no_grad():
            assert torch.equal(vae.decode(z).sample, ref.decode(z).sample)

    pipe_vae = hv.hosted_vae_pipe_kwargs(
        fam,
        BASE,
        kind = "pipeline",
        dtype = torch.bfloat16,
        cache_dir = root,
        local_files_only = True,
        config_source = tiny.base,
        dense_staged = False,
    )["vae"]
    with torch.no_grad():
        assert torch.equal(pipe_vae.decode(z).sample, ref.decode(z).sample)

    monkeypatch.setenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", "0")
    with hv.cached_hosted_vae_scope():
        assert hv.hosted_vae_plan_files(fam, BASE, **kw) == {}
    monkeypatch.delenv("UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT", raising = False)

    tombstone = repo_dir / ".no_exist" / new_rev / FILE
    tombstone.parent.mkdir(parents = True, exist_ok = True)
    tombstone.write_bytes(b"")
    with hv.cached_hosted_vae_scope():
        assert hv.hosted_vae_plan_files(fam, BASE, **kw) == {}
    tombstone.unlink()

    bad_new = repo_dir / "snapshots" / new_rev / FILE
    bad_new.parent.mkdir(parents = True, exist_ok = True)
    bad_new.write_bytes(b"short")
    with hv.cached_hosted_vae_scope():
        assert hv.hosted_vae_plan_files(fam, BASE, **kw) == {}
