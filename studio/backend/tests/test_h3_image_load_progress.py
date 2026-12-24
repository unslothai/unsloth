# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image load progress and fetch sources, CPU only with stubbed Hub listings and loaders.

The old empty plan read ``downloading 0/0``; the plan now lists the files the H3 loader reads."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

BASE = "MiniMaxAI/MiniMax-H3-Image"
HOSTED = "unsloth/MiniMax-H3-Image-FP8"
HOSTED_INT8 = "MiniMax-H3-Image-INT8-ConvRot.safetensors"
TE_UPSTREAM = "MiniMaxAI/MiniMax-H3"
TE_MIRROR = "unsloth/MiniMax-H3"
TE_INT8_REPO = "unsloth/MiniMax-H3-FP8"

GB = 10**9


def _sib(name: str, size: int) -> SimpleNamespace:
    return SimpleNamespace(
        rfilename = name, size = size, lfs = {"sha256": f"k{abs(hash(name))}"}, blob_id = None
    )


LISTINGS = {
    BASE: [
        _sib("model_index.json", 900),
        _sib("pdd_config.json", 200),
        _sib("pdd_fused_heads.safetensors", 12 * 10**6),
        _sib("transformer/config.json", 600),
        _sib("transformer/model-00001-of-00002.safetensors", 20 * GB),
        _sib("transformer/model-00002-of-00002.safetensors", 20 * GB),
        _sib("vae/config.json", 1800),
        _sib("vae/diffusion_pytorch_model.safetensors", 2 * GB),
        _sib("tokenizer/tokenizer.json", 7 * 10**6),
        _sib("processor/tokenizer.json", 7 * 10**6),
        # Never read by the H3 loader: the bundled encoder, the converted copies, the card assets.
        _sib("text_encoder/model-00001-of-00014.safetensors", 5 * GB),
        _sib("transformer_diffusers/diffusion_pytorch_model-00001-of-00012.safetensors", 5 * GB),
        _sib("assets/showcase_hero.jpg", 10**6),
    ],
    HOSTED: [_sib(HOSTED_INT8, 20 * GB), _sib("MiniMax-H3-Image-FP8.safetensors", 20 * GB)],
    TE_MIRROR: [
        _sib("text_encoder/config.json", 1474),
        _sib("text_encoder/model.safetensors.index.json", 97831),
        _sib("text_encoder/model-00001-of-00002.safetensors", 26 * GB),
        _sib("text_encoder/model-00002-of-00002.safetensors", 26 * GB),
    ],
    TE_INT8_REPO: [
        _sib("text_encoders/official/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 20 * GB)
    ],
}
LISTINGS[TE_UPSTREAM] = LISTINGS[TE_MIRROR]

DENSE_FILES = {
    "model_index.json",
    "pdd_config.json",
    "pdd_fused_heads.safetensors",
    "transformer/config.json",
    "transformer/model-00001-of-00002.safetensors",
    "transformer/model-00002-of-00002.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "tokenizer/tokenizer.json",
    "processor/tokenizer.json",
}


@pytest.fixture
def hub(monkeypatch):
    """Stubbed Hub listing + an empty cache that ``cached`` fills, keyed (repo, file) -> bytes on disk."""
    from core.inference import diffusion as d
    from core.inference import diffusion_families as df
    from core.inference import video_minimax_h3_te as te

    calls: list[str] = []

    def model_info(_api, repo, **_kw):
        calls.append(repo)
        if repo not in LISTINGS:
            raise FileNotFoundError(repo)
        return SimpleNamespace(siblings = list(LISTINGS[repo]))

    cached: dict[tuple[str, str], int] = {}
    monkeypatch.setattr(d.hub_reachability, "model_info", model_info)
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_cache_file_bytes",
        staticmethod(lambda repo, name: cached.get((repo, name), 0)),
    )
    monkeypatch.setattr(
        d.DiffusionBackend, "_incomplete_blob_sizes", staticmethod(lambda repos: {})
    )
    monkeypatch.setattr(df, "_upstream_is_cached", lambda *a, **k: False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.setattr(te, "h3_te_quant_source", lambda scheme: TE_INT8_REPO)
    return SimpleNamespace(calls = calls, cached = cached)


def _run_h3_load(
    monkeypatch,
    *,
    planned_scheme = None,
    during = None,
    **load_kwargs,
):
    """Drives the real ``_run_load`` H3-Image branch with ``load_pipeline`` stubbed: returns the progress
    ``load_progress`` reported while the (stub) loader ran, after ``during(backend, token)``."""
    from core.inference import diffusion as d

    backend = d.DiffusionBackend()
    token = 7
    backend._load_token = token
    backend._loading = d._LoadingState(repo_id = BASE, base_repo = BASE)
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_h3_image_planned_dit_scheme",
        lambda self, *a, **k: planned_scheme,
    )
    seen: dict = {}

    def fake_load_pipeline(self, **kwargs):
        if during is not None:
            during(self, token)
        seen["progress"] = self.load_progress()
        seen["loading"] = self._loading

    monkeypatch.setattr(d.DiffusionBackend, "load_pipeline", fake_load_pipeline)
    kwargs = {"repo_id": BASE, "model_kind": "pipeline", "_load_token": token, **load_kwargs}
    kwargs.setdefault("_cancel_event", threading.Event())
    backend._run_load(**kwargs)
    assert (
        "progress" in seen
    ), f"the stub loader never ran: {backend._loading and backend._loading.error}"
    return seen


def test_uncached_load_reports_real_bytes_to_download(hub, monkeypatch):
    seen = _run_h3_load(monkeypatch)
    p = seen["progress"]
    want = sum(s.size for s in LISTINGS[BASE] if s.rfilename in DENSE_FILES)
    want += 20 * GB + 1474  # hosted int8 encoder + the H3 encoder config
    assert p["phase"] == "downloading"
    assert p["bytes_total"] == want, p
    assert p["bytes_downloaded"] == 0 and p["fraction"] == 0.0
    planned = {(r, n) for r, n, _s in seen["loading"].planned_files}
    # Never the bundled encoder, the converted copies or the card assets.
    assert not any(
        n.startswith(("text_encoder/model", "transformer_diffusers/", "assets/"))
        for r, n in planned
        if r == BASE
    )


def test_cached_load_moves_to_finalizing_not_downloading_zero(hub, monkeypatch):
    for s in LISTINGS[BASE]:
        hub.cached[(BASE, s.rfilename)] = s.size
    hub.cached[(TE_INT8_REPO, LISTINGS[TE_INT8_REPO][0].rfilename)] = 20 * GB
    hub.cached[(TE_MIRROR, "text_encoder/config.json")] = 1474
    p = _run_h3_load(monkeypatch)["progress"]
    assert p["phase"] == "finalizing"
    assert p["bytes_total"] > 40 * GB and p["bytes_downloaded"] == p["bytes_total"]
    assert p["fraction"] == 1.0


def test_partial_download_counts_landed_bytes(hub, monkeypatch):
    hub.cached[(BASE, "transformer/model-00001-of-00002.safetensors")] = 20 * GB
    p = _run_h3_load(monkeypatch)["progress"]
    assert p["phase"] == "downloading"
    assert p["bytes_downloaded"] == 20 * GB
    assert 0.0 < p["fraction"] < 1.0


def test_hosted_dit_plan_counts_the_hosted_file_not_the_shards(hub, monkeypatch):
    seen = _run_h3_load(monkeypatch, planned_scheme = "int8")
    planned = {(r, n) for r, n, _s in seen["loading"].planned_files}
    assert (HOSTED, HOSTED_INT8) in planned
    assert not any(n.startswith("transformer/model-") for _r, n in planned)


def test_loader_dit_switch_replans_the_bar(hub, monkeypatch):
    """The plan priced the hosted int8 DiT, the loader reads the bf16 shards (hosted file missing at load time):
    the loader's announcement re-plans, so the bar does not wait forever for a file that never comes."""

    def during(backend, token):
        backend._h3_image_dit_source_hook(token)(None)

    seen = _run_h3_load(monkeypatch, planned_scheme = "int8", during = during)
    planned = {(r, n) for r, n, _s in seen["loading"].planned_files}
    assert (HOSTED, HOSTED_INT8) not in planned
    assert (BASE, "transformer/model-00002-of-00002.safetensors") in planned


def test_unlistable_base_keeps_the_phase_only_report(hub, monkeypatch):
    from core.inference import diffusion as d

    def boom(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(d.hub_reachability, "model_info", boom)
    p = _run_h3_load(monkeypatch)["progress"]
    assert p["phase"] == "downloading" and p["bytes_total"] == 0


def test_progress_plan_never_lists_a_minimaxai_encoder(hub, monkeypatch):
    seen = _run_h3_load(monkeypatch)
    repos = {r for r, _n, _s in seen["loading"].planned_files}
    assert TE_MIRROR in repos and TE_UPSTREAM not in repos


# -- encoder fetch source ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["int8", None])
def test_encoder_fetch_repo_is_the_unsloth_mirror(hub, scheme):
    from core.inference.diffusion_minimax_h3_image import h3_image_te_fetch_repo
    assert h3_image_te_fetch_repo(TE_UPSTREAM, scheme) == TE_MIRROR


def test_encoder_fetch_repo_keeps_a_cached_upstream_and_the_opt_out(hub, monkeypatch, tmp_path):
    from core.inference import diffusion_families as df
    from core.inference.diffusion_minimax_h3_image import h3_image_te_fetch_repo

    monkeypatch.setattr(df, "_upstream_is_cached", lambda *a, **k: True)
    assert h3_image_te_fetch_repo(TE_UPSTREAM, "int8") == TE_UPSTREAM
    monkeypatch.setattr(df, "_upstream_is_cached", lambda *a, **k: False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    assert h3_image_te_fetch_repo(TE_UPSTREAM, "int8") == TE_UPSTREAM
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR")
    assert h3_image_te_fetch_repo(str(tmp_path), "int8") == str(tmp_path)


def test_int8_encoder_reads_its_config_from_the_mirror(hub, monkeypatch):
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference import video_minimax_h3_te as te

    got: list = []

    def fake(base, scheme, **_kw):
        got.append(base)
        return object()

    monkeypatch.setattr(te, "load_h3_quantized_text_encoder", fake)
    enc, engaged = h3i.load_h3_image_text_encoder(
        "int8",
        dtype = None,
        text_encoder_repo = TE_UPSTREAM,
        hf_token = None,
        cache_dir = None,
        local_files_only = False,
    )
    assert engaged == "int8" and got == [TE_MIRROR]


def test_bf16_encoder_reads_from_the_mirror(hub, monkeypatch):
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference import video_minimax_h3_te as te

    got: list = []

    class FakeEncoder:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            got.append((repo, kw.get("subfolder")))
            return SimpleNamespace(eval = lambda: None)

    monkeypatch.setattr(te, "h3_read_layers_text_encoder_class", lambda: FakeEncoder)
    _enc, engaged = h3i.load_h3_image_text_encoder(
        None,
        dtype = None,
        text_encoder_repo = TE_UPSTREAM,
        hf_token = None,
        cache_dir = None,
        local_files_only = False,
    )
    assert engaged is None and got == [(TE_MIRROR, "text_encoder")]


@pytest.mark.parametrize("quant", [None, "none"])
def test_download_plan_encoder_files_come_from_the_mirror(hub, quant):
    from core.inference.diffusion import DiffusionBackend

    planned = DiffusionBackend._h3_image_te_plan_files(quant, None)
    repos = {repo for repo, _files in planned.values()}
    assert TE_UPSTREAM not in repos
    assert TE_MIRROR in repos


def test_encoder_files_carry_blob_keys_for_resumed_downloads(hub, monkeypatch):
    # Without keys a resumed encoder .incomplete counted only the bytes landed after the load started.
    keys = _run_h3_load(monkeypatch)["loading"].planned_blob_keys
    int8_name = LISTINGS[TE_INT8_REPO][0].rfilename
    assert keys.get((TE_INT8_REPO.lower(), int8_name))
    assert keys.get((TE_MIRROR.lower(), "text_encoder/config.json"))


@pytest.mark.parametrize("scheme", ["int8", None])
def test_encoder_fetch_repo_keeps_an_upstream_cached_in_the_loaders_cache_dir(
    hub, tmp_path, scheme
):
    from core.inference.diffusion_minimax_h3_image import (
        H3_IMAGE_TE_CONFIG_FILE,
        H3_IMAGE_TE_INDEX_FILE,
        h3_image_te_fetch_repo,
    )

    cache = tmp_path / "hub"
    assert h3_image_te_fetch_repo(TE_UPSTREAM, scheme, str(cache)) == TE_MIRROR
    repo_dir = cache / ("models--" + TE_UPSTREAM.replace("/", "--"))
    rev = "a" * 40
    (repo_dir / "refs").mkdir(parents = True)
    (repo_dir / "refs" / "main").write_text(rev)
    for name in (H3_IMAGE_TE_CONFIG_FILE, H3_IMAGE_TE_INDEX_FILE):
        path = repo_dir / "snapshots" / rev / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text("{}")
    assert h3_image_te_fetch_repo(TE_UPSTREAM, scheme, str(cache)) == TE_UPSTREAM


def test_deferred_encoder_leaves_the_plan(hub, monkeypatch):
    # Short host memory and the encoder is not on disk (its download failed or was off): the first prompt fetches it.
    def during(backend, token):
        backend._h3_image_te_source_hook(token)("deferred")

    seen = _run_h3_load(monkeypatch, during = during)
    repos = {r for r, _n, _s in seen["loading"].planned_files}
    assert TE_MIRROR not in repos and TE_INT8_REPO not in repos
    want = sum(s.size for s in LISTINGS[BASE] if s.rfilename in DENSE_FILES)
    assert seen["progress"]["bytes_total"] == want


def test_staged_encoder_stays_in_the_plan(hub, monkeypatch):
    # Short host memory, encoder already fetched with the rest: the total must not shrink when the loader defers it.
    hub.cached[(TE_INT8_REPO, LISTINGS[TE_INT8_REPO][0].rfilename)] = 20 * GB
    hub.cached[(TE_MIRROR, "text_encoder/config.json")] = 1474

    def during(backend, token):
        backend._h3_image_te_source_hook(token)("deferred")

    assert (
        _run_h3_load(monkeypatch, during = during)["progress"]
        == (_run_h3_load(monkeypatch)["progress"])
    )


def test_loader_announces_a_deferred_encoder(monkeypatch):
    import inspect

    from core.inference import diffusion_minimax_h3_image as h3i

    src = inspect.getsource(h3i.load_minimax_h3_image_pipeline)
    assert "on_te_source" in inspect.signature(h3i.load_minimax_h3_image_pipeline).parameters
    assert '_announce_te("deferred")' in src
    # The bf16 fallback is announced inside the check that admits it, before the bf16 fetch.
    fits = src[src.index("def _bf16_fits") :][:600]
    assert '_announce_te("bf16")' in fits, fits


def test_int8_encoder_fallback_replans_to_the_bf16_encoder(hub, monkeypatch):
    # The hosted int8 encoder failed and the loader fetches the released bf16 one: the bar counts those shards.
    def during(backend, token):
        backend._h3_image_te_source_hook(token)("bf16")

    seen = _run_h3_load(monkeypatch, during = during)
    planned = {(r, n) for r, n, _s in seen["loading"].planned_files}
    assert (TE_MIRROR, "text_encoder/model-00002-of-00002.safetensors") in planned
    assert not any(r == TE_INT8_REPO for r, _n in planned)
