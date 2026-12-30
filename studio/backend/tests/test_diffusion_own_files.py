# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from core.inference import diffusion as d  # noqa: E402
from core.inference import diffusion_compat as compat  # noqa: E402
from core.inference import diffusion_prequant as pq  # noqa: E402
from core.inference.diffusion_families import detect_family, detect_family_for_pick  # noqa: E402
from core.inference.diffusion_own_files import (  # noqa: E402
    is_own_file,
    own_file_for,
    own_prequant_file,
)
from core.inference.prequant_safetensors import safetensors_prequant_supported  # noqa: E402
from hub.services.models import account_access  # noqa: E402
from models.inference import DiffusionLoadRequest  # noqa: E402
from test_diffusion_int8_rotate_hosted import _inputs, _model_class, build  # noqa: E402,F401
from test_diffusion_pipeline_prequant import (  # noqa: E402,F401
    DENOISER_SHARDS,
    PREQUANT_REPO,
    _FakePipeline,
    _FakeTransformer,
    _load_backend,
    _plan_backend,
    _run_load_backend,
    _target,
    fake_runtime,
    hub,
)
from test_diffusion_routes import client  # noqa: E402,F401

BASE = "Tongyi-MAI/Z-Image-Turbo"
NAME = "Z-Image-Turbo-FP8.safetensors"


def _write(
    path,
    fmt = pq.PREQUANT_FORMAT,
    **stated,
):
    stated = {
        "scheme": "fp8",
        "base_model_id": BASE,
        "family": "z-image",
        "fp8_granularity": "per_row",
        **stated,
    }
    metadata = {"unsloth_format": fmt, "unsloth_metadata": json.dumps(stated)}
    tensor = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}
    raw = json.dumps({"__metadata__": metadata, "layers.0.w._weight_qdata": tensor}).encode()
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(8))
    return path


@pytest.fixture(autouse = True)
def _clean(request, monkeypatch):
    if "build" not in request.fixturenames:
        monkeypatch.setattr(pq, "restricted_prequant_load_supported", lambda *a, **k: True)
    compat._reset_inner_dim_cache()
    yield
    compat._reset_inner_dim_cache()


@pytest.fixture
def picked(tmp_path):
    return _write(tmp_path / "models" / NAME)


def test_a_file_of_our_own_is_told_by_its_header(tmp_path, picked):
    own = own_prequant_file(str(picked.parent), NAME)
    assert (own, own.scheme, own.base) == (str(picked.resolve()), "fp8", BASE)
    assert (own.folder, own.filename) == (str(picked.parent), NAME)
    _write(tmp_path / "models" / "mine.safetensors", pq.PREQUANT_FORMAT_ROTATED, scheme = "int8")
    assert own_prequant_file(str(picked.parent), "mine.safetensors").hosted_name == (
        "mine-ConvRot.safetensors"
    )


def _outside(tmp_path):
    _write(tmp_path / "private" / NAME)
    return "../private/" + NAME


def _absolute(tmp_path):
    return str(_write(tmp_path / "private" / NAME))


def _link_out(tmp_path):
    target = _write(tmp_path / "private" / NAME)
    try:
        (tmp_path / "models" / "link.safetensors").symlink_to(target)
    except OSError:
        pytest.skip("symlinks need a privilege on this Windows host")
    return "link.safetensors"


def _link_to_pickle(tmp_path):
    target = _write(tmp_path / "models" / "weights.pt")
    try:
        (tmp_path / "models" / "link.safetensors").symlink_to(target)
    except OSError:
        pytest.skip("symlinks need a privilege on this Windows host")
    return "link.safetensors"


def _header(
    name = "x.safetensors",
    fmt = pq.PREQUANT_FORMAT,
    **stated,
):
    def make(tmp_path):
        _write(tmp_path / "models" / name, fmt, **stated)
        return name

    return make


@pytest.mark.parametrize(
    "make",
    [
        _outside,
        _absolute,
        _link_out,
        _link_to_pickle,
        _header("weights.pt"),
        _header(fmt = "someone_elses_format"),
        _header(scheme = "int3"),
        _header(scheme = None),
        _header(component = "text_encoder"),
        _header(base_model_id = None),
        _header(base_model_id = "someone/else"),
        _header(base_model_id = "../private"),
        _header(base_model_id = "/etc/models"),
    ],
)
def test_no_other_file_reaches_the_hosted_loader(tmp_path, picked, make):
    assert own_prequant_file(str(picked.parent), make(tmp_path)) is None


def test_a_header_cannot_name_a_folder_as_its_base(tmp_path, picked, monkeypatch):
    (tmp_path / "work" / "models" / "other").mkdir(parents = True)
    monkeypatch.chdir(tmp_path / "work")
    _write(picked.parent / "x.safetensors", base_model_id = "models/other")
    assert own_prequant_file(str(picked.parent), "x.safetensors") is None


def test_a_path_a_request_names_still_meets_the_allowlist(picked, monkeypatch):
    monkeypatch.delenv(pq.ALLOW_LOCAL_PREQUANT_PATH_ENV, raising = False)
    own = own_prequant_file(str(picked.parent), NAME)
    request = DiffusionLoadRequest(model_path = BASE, transformer_prequant_path = own)
    for sent in (
        DiffusionLoadRequest(**json.loads(request.model_dump_json())).transformer_prequant_path,
        json.loads(json.dumps({"transformer_prequant_path": own}))["transformer_prequant_path"],
        str(own),
    ):
        assert sent == str(own) and not is_own_file(sent)
        source = pq.resolve_prequant_source(
            detect_family(BASE), "fp8", path_override = sent, base_repo = BASE
        )
        assert (source.kind, source.local_file) == ("path", None)
        assert pq._local_prequant_path_allowed(sent) is False
        assert (
            pq.load_prequantized_transformer(
                object, BASE, source, device = "cpu", dtype = None, scheme = "fp8"
            )
            is None
        )
        assert "refused" in pq.last_prequant_failure()


def test_the_picked_file_stands_in_for_the_hosted_one(picked):
    own = own_prequant_file(str(picked.parent), NAME)
    fam = detect_family(BASE)
    source = pq.resolve_prequant_source(fam, "fp8", path_override = own, base_repo = BASE)
    assert (source.kind, source.local_file) == ("repo", str(own))
    assert pq.cached_checkpoint_path(source) == str(own)
    assert pq._resolve_checkpoint_path(source, None, scheme = "fp8") == str(own)
    assert pq.resolve_prequant_source(fam, "int8", path_override = own, base_repo = BASE) is None


def _sources(picked):
    own = own_prequant_file(str(picked.parent), NAME)
    source = pq.resolve_prequant_source(
        detect_family(BASE), "fp8", path_override = own, base_repo = BASE
    )
    assert pq._resolve_checkpoint_path(source, None, scheme = "fp8") == str(own)
    return source


def test_a_file_replaced_by_a_link_after_the_check_is_not_opened(tmp_path, picked):
    source = _sources(picked)
    private = _write(tmp_path / "private" / NAME)
    picked.unlink()
    try:
        picked.symlink_to(private)
    except OSError:
        pytest.skip("symlinks need a privilege on this Windows host")
    with pytest.raises(FileNotFoundError, match = "no longer the file that was picked"):
        pq._resolve_checkpoint_path(source, None, scheme = "fp8")
    model = pq.load_prequantized_transformer(
        object, BASE, source, device = "cpu", dtype = None, scheme = "fp8"
    )
    assert model is None and "no longer the file" in pq.last_prequant_failure()


def test_a_folder_replaced_by_a_link_after_the_check_is_not_opened(tmp_path, picked):
    source = _sources(picked)
    private = _write(tmp_path / "private" / NAME)
    picked.parent.rename(tmp_path / "before")
    try:
        picked.parent.symlink_to(private.parent, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks need a privilege on this Windows host")
    with pytest.raises(FileNotFoundError):
        pq._resolve_checkpoint_path(source, None, scheme = "fp8")


def test_a_name_of_another_family_keeps_the_sentence(monkeypatch, tmp_path):
    base, name = "black-forest-labs/flux-3-image-klein", "Qwen-Image-INT8.safetensors"
    folder = str(_write(tmp_path / "models" / name, scheme = "int8", base_model_id = base).parent)
    assert own_file_for(detect_family(base), folder, name) is not None
    assert own_file_for(detect_family("Qwen/Qwen-Image"), folder, name) is None
    backend = _plan_backend(monkeypatch, planned = "int8")
    plan = backend.download_plan(folder, gguf_filename = name, model_kind = "single_file")
    assert f"Pick {base}" in plan["incompatible_reason"]


def test_access_is_checked_for_the_base_the_file_loads(monkeypatch, tmp_path):
    base = "black-forest-labs/FLUX.1-dev"
    folder = str(_write(tmp_path / "models" / NAME, base_model_id = base).parent)
    asked = []
    monkeypatch.setattr(d, "_assert_base_repo_accessible", lambda repo, *a: asked.append(repo))
    monkeypatch.setattr(d, "prefer_ungated_mirror", lambda repo, *a, **k: repo)
    d.DiffusionBackend().preflight_base_access(
        folder, detect_family(base), gguf_filename = NAME, model_kind = "single_file"
    )
    assert asked == [base]


def test_the_header_checks_of_a_download_apply(picked):
    fam = detect_family(BASE)
    good = own_prequant_file(str(picked.parent), NAME)
    assert pq.usable_prequant_source(fam, "fp8", path_override = good, base_repo = BASE) is not None
    _write(picked.parent / "old.safetensors", fp8_granularity = "per_tensor")
    old = own_prequant_file(str(picked.parent), "old.safetensors")
    assert pq.usable_prequant_source(fam, "fp8", path_override = old, base_repo = BASE) is None


def _begin(monkeypatch, folder, **kwargs):
    backend, seen = d.DiffusionBackend(), {}
    monkeypatch.setattr(backend, "_run_load", lambda **kw: seen.update(kw))
    monkeypatch.setattr(
        d,
        "account_thread",
        lambda target, kwargs, daemon: types.SimpleNamespace(start = lambda: target(**kwargs)),
    )
    monkeypatch.setattr(
        d.DiffusionBackend, "_assert_precision_for_target", lambda *a, **k: seen.update(k)
    )
    monkeypatch.setattr(d.DiffusionBackend, "_target_for_ordinal", lambda *a, **k: _target())
    backend.begin_load(folder, model_kind = "single_file", **{"gguf_filename": NAME, **kwargs})
    return backend, seen


@pytest.mark.parametrize("quant", [None, "auto", "fp8"])
@pytest.mark.parametrize("base", [None, BASE])
def test_a_pick_loads_as_its_base_at_the_files_precision(monkeypatch, picked, quant, base):
    folder = str(picked.parent)
    backend, seen = _begin(monkeypatch, folder, transformer_quant = quant, base_repo = base)
    assert (seen["repo_id"], seen["model_kind"], seen["gguf_filename"]) == (BASE, "pipeline", None)
    assert seen["transformer_quant"] == seen["pinned"] == "fp8"
    assert is_own_file(seen["transformer_prequant_path"])
    assert backend._loading.repo_id == folder


def test_a_request_cannot_swap_the_picked_file(monkeypatch, tmp_path, picked):
    other = _write(tmp_path / "private" / "other.safetensors")
    _, seen = _begin(monkeypatch, str(picked.parent), transformer_prequant_path = str(other))
    assert seen["transformer_prequant_path"] == str(picked.resolve())


@pytest.mark.parametrize(
    "asked,said",
    [
        ({"transformer_quant": "int8"}, "already holds FP8 weights"),
        ({"loras": [("style", 1.0)]}, "its weights are already quantized"),
        (
            {"base_repo": "unsloth/Qwen-Image"},
            "holds the FP8 transformer of Tongyi-MAI/Z-Image-Turbo",
        ),
    ],
)
def test_what_the_file_cannot_do_is_said_before_anything_loads(monkeypatch, picked, asked, said):
    with pytest.raises(ValueError, match = said):
        _begin(monkeypatch, str(picked.parent), **asked)


@pytest.mark.parametrize(
    "asked,said",
    [
        ({"loras": [("style", 1.0)]}, "its weights are already quantized"),
        ({"vae_file": "vae.safetensors"}, "separate text encoder or VAE files"),
        ({"base_repo": "unsloth/Qwen-Image"}, "it cannot run with unsloth/Qwen-Image"),
    ],
)
def test_the_plan_reports_a_refusal(monkeypatch, picked, asked, said):
    backend = _plan_backend(monkeypatch, planned = "fp8")
    plan = backend.download_plan(
        str(picked.parent), gguf_filename = NAME, model_kind = "single_file", **asked
    )
    assert plan["entries"] == [] and said in plan["incompatible_reason"]


def test_a_file_of_an_older_build_is_said_before_anything_loads(monkeypatch, picked):
    _write(picked.parent / NAME, fp8_granularity = "per_tensor")
    with pytest.raises(ValueError, match = "made for another version of Unsloth"):
        _begin(monkeypatch, str(picked.parent))


def test_the_plan_downloads_the_base_without_its_transformer(monkeypatch, hub, picked):
    backend = _plan_backend(monkeypatch, planned = "fp8")
    plan = backend.download_plan(str(picked.parent), gguf_filename = NAME, model_kind = "single_file")
    entries = {entry["repo_id"]: entry for entry in plan["entries"]}
    assert list(entries) == [BASE] and plan.get("incompatible") is None
    assert not [f for f in entries[BASE]["files"] if f in DENOISER_SHARDS]
    backend = _plan_backend(monkeypatch, planned = None)
    plan = backend.download_plan(str(picked.parent), gguf_filename = NAME, model_kind = "single_file")
    assert f"{NAME} cannot run on this PC" in json.dumps(plan)


@pytest.mark.parametrize("offline", [False, True])
def test_the_hub_is_never_asked_for_a_picked_file(offline, picked, monkeypatch):
    own = own_prequant_file(str(picked.parent), NAME)
    source = pq.resolve_prequant_source(
        detect_family(BASE), "fp8", path_override = own, base_repo = BASE
    )

    def asked(*a, **k):
        raise AssertionError("the Hub was asked about a local file")

    monkeypatch.setattr("huggingface_hub.HfApi", asked)
    monkeypatch.setattr(pq, "_cached_snapshot_current", asked)
    assert d.DiffusionBackend._prequant_source_hub_entry(source, None, scheme = "fp8") is None
    assert pq.hosted_prequant_refusal(source, "fp8", base = BASE, local_files_only = offline) is None


@pytest.mark.parametrize("offline", [False, True])
def test_the_load_fetches_no_transformer_at_all(monkeypatch, hub, picked, offline):
    own = own_prequant_file(str(picked.parent), NAME)
    backend, seen, fetched = _run_load_backend(monkeypatch, planned = "fp8", verified = False)
    monkeypatch.setattr(d, "denoiser_prequant_cached", lambda *a, **k: True)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        transformer_prequant_path = own,
        local_files_only = offline,
        _load_token = 1,
    )
    assert backend._loading is None
    assert seen["_pipeline_prequant_planned"] == "fp8"
    assert [entry for entry in fetched if entry] == []
    if not offline:
        assert seen["_pipeline_prequant_skipped"] == tuple(DENOISER_SHARDS)


def test_a_pc_that_cannot_run_the_file_never_loads_other_weights(monkeypatch, hub, picked):
    own = own_prequant_file(str(picked.parent), NAME)
    backend, seen, _ = _run_load_backend(monkeypatch, planned = None)
    backend._run_load(
        repo_id = BASE, model_kind = "pipeline", transformer_prequant_path = own, _load_token = 1
    )
    assert seen == {} and f"{NAME} cannot run on this PC" in backend._loading.error


def _load(backend, own, **kwargs):
    return backend.load_pipeline(
        BASE,
        model_kind = "pipeline",
        transformer_quant = "fp8",
        transformer_prequant_path = own,
        _pipeline_prequant_skipped = tuple(DENOISER_SHARDS),
        **{"_pipeline_prequant_planned": "fp8", **kwargs},
    )


def test_the_status_and_the_recipe_name_the_file(fake_runtime, monkeypatch, picked):
    own = own_prequant_file(str(picked.parent), NAME)
    backend, spy = _load_backend(monkeypatch)
    status = _load(backend, own)
    assert isinstance(_FakePipeline.last["transformer"], _FakeTransformer)
    assert spy.seeds[0]["source"].local_file == str(own)
    want = {"repo_id": str(picked.parent), "model_kind": "single_file", "gguf_filename": NAME}
    assert {key: status[key] for key in want} == want
    assert status["base_repo"] == BASE and status["transformer_quant"] == "fp8"
    state = backend._state
    assert (state.repo_id, state.gguf_filename, state.kind) == (want["repo_id"], NAME, "pipeline")
    assert PREQUANT_REPO not in json.dumps(status["resolved"])


@pytest.mark.parametrize("name", [NAME, "Qwen-Image-2.1-INT8.safetensors", "my model.safetensors"])
@pytest.mark.parametrize("folder", ["models", "Qwen-Image-2.1"])
def test_a_renamed_file_keeps_the_steps_of_the_model_in_its_header(
    fake_runtime, monkeypatch, tmp_path, folder, name
):
    turbo = "Qwen/Qwen-Image-2.1-Turbo"
    state = types.SimpleNamespace(
        kind = "pipeline",
        picked_kind = "single_file",
        repo_id = str(_write(tmp_path / folder / name, base_model_id = turbo).parent),
        gguf_filename = name,
        base_repo = turbo,
    )
    assert d._state_generation_defaults(state) == {"steps": 8, "guidance": 1.0}
    assert d._header_names_model(state)
    state.picked_kind = None  # any other maker's file: its name is all there is
    assert d._header_names_model(state) is False


@pytest.mark.parametrize("planned", ["fp8", d.PIPELINE_SEED_DECLINED, None])
def test_a_file_that_does_not_load_is_an_error_and_not_a_swap(
    fake_runtime, monkeypatch, picked, planned
):
    own = own_prequant_file(str(picked.parent), NAME)
    backend, spy = _load_backend(monkeypatch, seeded = False)
    with pytest.raises(RuntimeError, match = NAME):
        _load(backend, own, _pipeline_prequant_planned = planned)
    assert spy.quantised == [] and spy.restored == [] and _FakePipeline.last == {}


@pytest.fixture
def find_the_file(monkeypatch):
    real = pq._resolve_checkpoint_path, pq.hosted_prequant_refusal

    def undo():
        monkeypatch.setattr(pq, "_resolve_checkpoint_path", real[0])
        monkeypatch.setattr(pq, "hosted_prequant_refusal", real[1])

    return undo


@pytest.mark.skipif(
    not safetensors_prequant_supported(), reason = "this torchao cannot write the INT8 file"
)
def test_the_folder_and_the_hub_cache_give_the_same_picture(
    find_the_file, build, tmp_path, monkeypatch
):
    import torch

    find_the_file()
    file = next(Path(tmp_path).glob("*.safetensors"))
    base, repo = "krea/Krea-2-Turbo", "unsloth/Krea-2-Turbo-FP8"
    snapshot = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    shutil.copy(file, snapshot / file.name)
    (snapshot.parent.parent / "refs").mkdir()
    (snapshot.parent.parent / "refs" / "main").write_text("a" * 40)
    (tmp_path / "models").mkdir()
    shutil.copy(file, tmp_path / "models" / "renamed.safetensors")
    fam = detect_family(base)
    own = own_prequant_file(str(tmp_path / "models"), "renamed.safetensors")
    assert own.scheme == "int8"
    out, read = [], []
    for source in (
        pq.PrequantSource(kind = "repo", location = repo, filename = file.name),
        pq.resolve_prequant_source(fam, "int8", path_override = own, base_repo = base),
    ):
        model = pq.load_prequantized_transformer(
            _model_class(),
            base,
            source,
            device = "cpu",
            dtype = torch.bfloat16,
            scheme = "int8",
            family = "krea-2",
            cache_dir = str(tmp_path / "hub"),
            local_files_only = True,
        )
        assert model is not None, pq.last_prequant_failure()
        read.append(Path(model._unsloth_prequant_path).name)
        half = {
            k: v.to(torch.bfloat16) if k.endswith("hidden_states") else v
            for k, v in _inputs().items()
        }
        with torch.no_grad():
            out.append(model(**half)[0])
    assert read == [file.name, "renamed.safetensors"] and torch.equal(*out)


@pytest.fixture
def second_account(monkeypatch, tmp_path):
    grants = {account_access._grant_key(BASE, "model")}
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_access, "model_grants", lambda: set(grants))
    monkeypatch.setattr(account_access, "model_allowlist", lambda: None)
    monkeypatch.setattr(account_access, "repo_is_public", lambda *a, **k: False)
    for root in ("workspace_root", "project_workspaces_root"):
        monkeypatch.setattr(account_access, root, lambda: tmp_path / "mine")
    return grants


@pytest.mark.parametrize("route", ["load", "download-plan"])
def test_a_second_account_cannot_pick_a_file_it_may_not_read(
    client, second_account, tmp_path, picked, route
):
    backend = d.get_diffusion_backend()
    private = str(picked)
    mine = _write(tmp_path / "mine" / NAME)
    for body in (
        {"model_path": str(picked.parent), "gguf_filename": NAME},
        {"model_path": str(mine.parent), "gguf_filename": "../models/" + NAME},
        {
            "model_path": str(mine.parent),
            "gguf_filename": NAME,
            "transformer_prequant_path": private,
        },
    ):
        got = client.post(
            f"/api/inference/images/{route}", json = {**body, "model_kind": "single_file"}
        )
        assert got.status_code == 404, got.text
    assert not hasattr(backend, "last_load_kwargs")


def test_an_account_needs_the_base_the_file_loads(client, second_account, tmp_path, monkeypatch):
    real = d.DiffusionBackend().validate_load_request
    monkeypatch.setattr(d.get_diffusion_backend(), "validate_load_request", real)
    mine = _write(tmp_path / "mine" / NAME)
    body = {"model_path": str(mine.parent), "gguf_filename": NAME, "model_kind": "single_file"}
    got = client.post("/api/inference/images/load", json = body)
    assert got.status_code == 200, got.text
    second_account.clear()
    got = client.post("/api/inference/images/load", json = body)
    assert got.status_code == 403 and BASE in got.json()["detail"]


def test_the_file_is_priced_as_it_loads(monkeypatch, tmp_path, picked):
    from core.inference import gpu_residency as gr

    seen = {}
    monkeypatch.setattr(
        "core.inference.mac_native_route.gguf_outgrows_torch", lambda *a, **k: False
    )
    monkeypatch.setattr(
        "core.inference.diffusion_engine_router.predict_engine", lambda *a, **k: "diffusers"
    )
    monkeypatch.setattr(
        d.DiffusionBackend,
        "_union_over_cached_revs",
        staticmethod(lambda repo, grab: grab("snapshot")),
    )
    monkeypatch.setattr(
        d.DiffusionBackend, "_local_dir_weight_sizes", staticmethod(lambda *a, **k: {})
    )
    monkeypatch.setattr(gr, "_planned_root_text_encoder_files", lambda *a, **k: ())
    monkeypatch.setattr(gr, "_pipeline_complete", lambda *a, **k: False)
    monkeypatch.setattr(
        gr,
        "_prequant_transformer_bytes",
        lambda fam, request, *a: seen.update(vars(request)) or None,
    )
    request = DiffusionLoadRequest(
        model_path = str(picked.parent), gguf_filename = NAME, model_kind = "single_file"
    )
    assert gr._image_need(request, 0) is None
    assert (seen["model_path"], seen["transformer_quant"]) == (BASE, "fp8")
    assert is_own_file(seen["transformer_prequant_path"])
    assert request.model_path == str(picked.parent) and request.transformer_prequant_path is None


FLUX3 = "black-forest-labs/flux-3-image-klein"


@pytest.mark.parametrize("base", [FLUX3, f"{FLUX3}-base"])
def test_a_renamed_file_no_layer_name_tells_loads_as_the_model_in_its_header(
    monkeypatch, tmp_path, base
):
    folder = tmp_path / "models"
    _write(folder / "my model.safetensors", base_model_id = base, family = "flux.3-klein")
    _, seen = _begin(monkeypatch, str(folder), gguf_filename = "my model.safetensors")
    assert (seen["repo_id"], seen["model_kind"], seen["transformer_quant"]) == (
        base,
        "pipeline",
        "fp8",
    )
    assert is_own_file(seen["transformer_prequant_path"])


@pytest.mark.parametrize(
    "file",
    [
        "models/LTX-2.5.safetensors",
        "LTX-2.5/model.safetensors",
        "models/HunyuanImage-3.safetensors",
        "HunyuanImage-3/model.safetensors",
        "models/flux-3-image-klein-pup.safetensors",
    ],
)
def test_a_name_of_a_model_the_images_page_lacks_is_still_refused(tmp_path, file):
    path = _write(tmp_path / file, base_model_id = FLUX3)
    assert own_prequant_file(str(path.parent), path.name) is not None
    assert detect_family_for_pick(str(path.parent), path.name) is None
    with pytest.raises(ValueError, match = "not a supported diffusion image model|cannot be loaded"):
        d.DiffusionBackend().validate_load_request(
            str(path.parent), gguf_filename = path.name, model_kind = "single_file"
        )


@pytest.mark.parametrize("error", [OSError("network drive gone"), MemoryError(), ValueError("bad")])
def test_a_header_that_cannot_be_read_names_no_model(monkeypatch, tmp_path, error):
    path = _write(tmp_path / "models" / "my model.safetensors", base_model_id = FLUX3)

    def fail(*a, **k):
        raise error

    monkeypatch.setattr("safetensors.safe_open", fail)
    monkeypatch.setattr("core.inference.diffusion_prequant_cache.read_header_bytes", fail)
    assert detect_family_for_pick(str(path.parent), path.name) is None


def test_the_model_list_offers_a_renamed_flux3_file(tmp_path):
    from hub.services.models.local_inventory import loose_diffusion_checkpoint_rows

    base = "black-forest-labs/flux-3-image-klein-base"
    for name in ("flux-3-image-klein-base-FP8.safetensors", "my model.safetensors"):
        _write(tmp_path / name, base_model_id = base, family = "flux.3-klein-base")
    _write(tmp_path / "other.safetensors", base_model_id = "someone/else")
    rows = loose_diffusion_checkpoint_rows(tmp_path)
    assert {Path(row.path).name for row in rows} == {
        "flux-3-image-klein-base-FP8.safetensors",
        "my model.safetensors",
    }
