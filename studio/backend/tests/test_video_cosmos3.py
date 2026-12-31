# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Card values come from nvidia/Cosmos3-Nano@e59a53c2 and Cosmos3-Edge@344d602b READMEs."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib.machinery
import importlib.util
import inspect
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import video as video_mod
from core.inference import video_cosmos3 as vc3
from core.inference import video_families as vf
from core.inference.diffusion_component_sizes import (
    TABLE_ROUNDING_GB,
    video_family_has_no_text_encoder,
    video_required_roles,
)
from core.inference.diffusion_families import (
    _installed_at_least,
    local_pipeline_components_are_complete,
    pipeline_class_requirement,
)
from core.inference.diffusion_flow_shift import apply_scheduler_overrides
from core.inference.video import VideoBackend
from hub.services.models import catalog_classification as cc
from models.models import LocalModelInfo

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_video_backend import (  # noqa: E402,F401
    _FakeWanDiT,
    _FakeWanVae,
    _assume_the_restricted_load_is_available,
    _data_url,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)

NANO, EDGE = "nvidia/Cosmos3-Nano", "nvidia/Cosmos3-Edge"
NANO_FP8, EDGE_FP8 = "nvidia/Cosmos3-Nano-FP8", "nvidia/Cosmos3-Edge-FP8"
SUPER, EDGE_POLICY = "nvidia/Cosmos3-Super", "nvidia/Cosmos3-Edge-Policy-DROID"
_FAMILY = {NANO: "cosmos3-nano", EDGE: "cosmos3-edge"}
# The cards' scheduler rebuilds: Nano README.md:887, Edge README.md:759-761.
_CARD_SCHEDULER = {
    NANO: {"flow_shift": 10.0},
    EDGE: {"flow_shift": 12.0, "use_karras_sigmas": False},
}
_OPT_OUT_ENV = "UNSLOTH_COSMOS3_SAFETY_CHECKER"
_REASONER = "Cosmos3 Reasoner checkpoint"
_CONDITIONED = "Policy, Sim or Transfer build"
_PIPELINE_ONLY = "loads only as its full Diffusers pipeline"
_CHECKPOINTS = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "cosmos3_checkpoints.json").read_text(
        encoding = "utf-8"
    )
)


def _pinned(repo):
    (key,) = [k for k in _CHECKPOINTS if k.partition("@")[0] == repo]
    return key.partition("@")[2], _CHECKPOINTS[key]


def _ckpt(repo):
    return _pinned(repo)[1]


def _fam(name):
    return vf.detect_video_family("", override = name)


def _snapshot_path(repo, root = "/home/me/.cache/huggingface/hub"):
    return f"{root}/models--{repo.replace('/', '--')}/snapshots/{_pinned(repo)[0]}"


def _write_json(path, payload):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload), encoding = "utf-8")


def _write_configs(folder, repo):
    entry = _ckpt(repo)
    _write_json(folder / "model_index.json", entry["model_index"])
    _write_json(folder / "config.json", entry["config"])
    _write_json(folder / "transformer" / "config.json", entry["transformer_config"])
    return folder


def _planned_files(repo):
    info = SimpleNamespace(
        siblings = [SimpleNamespace(rfilename = n, size = s) for n, s in _ckpt(repo)["listing"]]
    )
    return dict(VideoBackend._base_download_files(info, "pipeline"))


def _write_planned_tree(root, repo):
    """Stub files a pipeline load stages: configs, shard indexes, one byte per weight."""
    names = sorted(_planned_files(repo))
    _write_configs(root, repo)
    _write_json(root / "scheduler" / "scheduler_config.json", _ckpt(repo)["scheduler_config"])
    for name in names:
        path, folder = root / name, name.rpartition("/")[0]
        if path.exists():
            continue
        if name.endswith(".index.json"):
            shards = [
                n.rpartition("/")[2] for n in names if n.startswith(folder + "/") and "-of-" in n
            ]
            _write_json(path, {"weight_map": {f"w{i}": s for i, s in enumerate(shards)}})
        elif name.endswith(".json"):
            _write_json(path, {})
        else:
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(b"\0")
    return root


def _hub_cache(monkeypatch, answer):
    lookups = []

    def try_to_load_from_cache(repo_id, filename, *args, **kwargs):
        lookups.append((repo_id, filename))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", try_to_load_from_cache)
    return lookups


@pytest.fixture(autouse = True)
def _no_guardrail_access_check(monkeypatch):
    """The guardrail access check is a Hub request; test_cosmos3_guardrail_preflight.py covers it."""
    monkeypatch.setattr(vc3, "guardrail_access_preflight", lambda *args, **kwargs: None)


def _set_guardrail(monkeypatch, state):
    """The safety checker is off by default."""
    if state == "opted out":
        monkeypatch.setenv(_OPT_OUT_ENV, "0")
    elif state == "default":
        monkeypatch.delenv(_OPT_OUT_ENV, raising = False)
    else:
        monkeypatch.setenv(_OPT_OUT_ENV, "1")
    module = None
    if state == "installed":
        module = types.ModuleType("cosmos_guardrail")
        module.__spec__ = importlib.machinery.ModuleSpec("cosmos_guardrail", None)
    monkeypatch.setitem(sys.modules, "cosmos_guardrail", module)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, fmt, *args, **kwargs):
        self.lines.append(("info", fmt % args))

    def warning(self, fmt, *args, **kwargs):
        self.lines.append(("warning", fmt % args))


@pytest.mark.parametrize(
    "identifier, override, expected",
    [
        ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", None, "wan2.2-ti2v-5b"),
        ("MiniMaxAI/MiniMax-H3", None, "minimax-h3"),
        (NANO, None, "cosmos3-nano"),
        ("NVIDIA/COSMOS3-EDGE", None, "cosmos3-edge"),
        (_snapshot_path(NANO), None, "cosmos3-nano"),
        (_snapshot_path(EDGE, "C:\\Users\\me\\hub").replace("/", "\\"), None, "cosmos3-edge"),
        ("reasoner-lab/Cosmos3-Edge", None, "cosmos3-edge"),
        ("/srv/cosmos3-edge-fp8/exports/Cosmos3-Edge", None, "cosmos3-edge"),
        ("/data/Cosmos3-Nano-simple", None, "cosmos3-nano"),
        (SUPER, None, None),
        ("nvidia/Cosmos-Reason1-7B", None, None),
        ("/data/models/Cosmos3", None, None),
        ("nvidia/Cosmos3-Nano-Reasoner", None, None),
        (EDGE_POLICY, None, None),
        ("/models/cosmos3_edge_fp8/", None, "cosmos3-edge"),
        (NANO_FP8, None, "cosmos3-nano"),
        (EDGE_FP8, None, "cosmos3-edge"),
        ("/data/COSMOS3.NANO.FP8", None, "cosmos3-nano"),
        ("nvidia/Cosmos3-Super-FP8", None, None),
        ("x", " COSMOS3.EDGE ", "cosmos3-edge"),
        # A bare token would claim Super, the Reasoners and Cosmos-Predict2's "cosmos" GGUF arch alike.
        ("x", "cosmos", None),
        ("x", "cosmos3", None),
        ("x", "cosmos3_omni", None),
    ],
)
def test_detection(identifier, override, expected):
    fam = vf.detect_video_family(identifier, override = override)
    assert (fam.name if fam else None) == expected
    if fam is not None and override is None:
        assert vf.video_checkpoint_refusal(fam, identifier) is None


@pytest.mark.parametrize(
    "repo, kwargs, reason",
    [
        ("/models/Cosmos3-Nano-Reasoner/", {}, _REASONER),
        ("nvidia/Cosmos3-Nano-Policy-DROID", {}, _CONDITIONED),
        ("/data/COSMOS3.NANO.SIM", {"model_kind": "pipeline"}, _CONDITIONED),
        ("nvidia/Cosmos3-Nano-Policy-DROID-FP8", {}, _CONDITIONED),
        ("nvidia/Cosmos3-Nano-Reasoner", {"family_override": "cosmos3-nano"}, _REASONER),
        (EDGE_POLICY, {"family_override": "wan2.2-ti2v-5b"}, _CONDITIONED),
        (EDGE, {"display_repo_id": "nvidia/Cosmos3-Edge-Reasoner"}, _REASONER),
        (
            "someone/files",
            {"gguf_filename": "cosmos3-nano-reasoner-Q4_K_M.gguf", "model_kind": "gguf"},
            _REASONER,
        ),
        (NANO, {"gguf_filename": "cosmos3-edge-Q8_0.gguf"}, _PIPELINE_ONLY),
        (
            NANO,
            {"gguf_filename": "cosmos3_nano.safetensors", "model_kind": "single_file"},
            _PIPELINE_ONLY,
        ),
    ],
)
def test_non_generator_builds_are_refused_by_name(repo, kwargs, reason):
    with pytest.raises(ValueError) as refused:
        VideoBackend().validate_load_request(repo, **kwargs)
    assert all(part in str(refused.value) for part in (reason, NANO, EDGE)), refused.value


@pytest.mark.parametrize(
    "folder, repo, expected",
    [
        ("my-render-model", NANO, "cosmos3-nano"),
        ("my-render-model", EDGE, "cosmos3-edge"),
        ("my-render-model", SUPER, None),
        ("my-render-model", EDGE_POLICY, None),
        # The shipped configs outrank a path naming the other size.
        ("Cosmos3-Nano-exports/checkpoint", EDGE, "cosmos3-edge"),
        ("cosmos3-edge-runs/checkpoint", NANO, "cosmos3-nano"),
    ],
)
def test_a_local_folder_is_named_by_its_shipped_configs(tmp_path, folder, repo, expected):
    from core.inference.video import _detect_load_family
    from core.training.diffusion_train_common import resolve_trainable_family

    path = str(_write_configs(tmp_path / folder, repo))
    by_name = vf.detect_video_family(path)
    assert by_name is None if folder == "my-render-model" else by_name.name != expected
    assert vf.local_cosmos3_pipeline_family(path) == expected
    fam = _detect_load_family(path, None, None)
    assert (fam.name if fam else None) == expected
    if expected:
        named = folder == "my-render-model"
        with pytest.raises(ValueError, match = f"{expected}.*ltx-2" if named else "can't train yet"):
            resolve_trainable_family(path)


@pytest.mark.parametrize("hidden", [4096, 2048, 5120])
@pytest.mark.parametrize("model_type", ["cosmos3_omni", "cosmos3_edge", "qwen3_vl", None])
def test_local_folder_matrix(tmp_path, model_type, hidden):
    entry = _ckpt(NANO)
    _write_json(tmp_path / "model_index.json", entry["model_index"])
    if model_type is not None:
        _write_json(tmp_path / "config.json", {"model_type": model_type})
    transformer = {**entry["transformer_config"], "hidden_size": hidden}
    _write_json(tmp_path / "transformer" / "config.json", transformer)
    served = {
        (t, h): f for t, h, f in (("cosmos3_omni", 4096, "nano"), ("cosmos3_edge", 2048, "edge"))
    }
    served.update({(None, 4096): "nano", (None, 2048): "edge"})
    name = served.get((model_type, hidden))
    assert vf.local_cosmos3_pipeline_family(str(tmp_path)) == (name and f"cosmos3-{name}")


@pytest.mark.parametrize(
    "broken, text",
    [("model_index.json", None), ("model_index.json", '{"_class_name": "WanPipeline"}')]
    + [("model_index.json", "[]"), ("transformer/config.json", "4096")],
)
def test_an_unreadable_or_foreign_folder_is_not_claimed(tmp_path, broken, text):
    folder = _write_configs(tmp_path / "renamed", EDGE)
    if text is None:
        (folder / broken).unlink()
    else:
        (folder / broken).write_text(text, encoding = "utf-8")
    for path in (str(folder), None, "", str(folder / "config.json"), EDGE):
        assert vf.local_cosmos3_pipeline_family(path) is None, path


@pytest.mark.parametrize("scheme", ["fp8", "int8"])
@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_an_explicit_text_encoder_quant_is_refused_at_validation(
    fake_runtime, monkeypatch, repo, scheme
):
    _set_guardrail(monkeypatch, "opted out")
    monkeypatch.setattr(video_mod, "te_quant_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(video_mod, "torchao_quantize_importable", lambda: True)
    with pytest.raises(ValueError) as refused:
        VideoBackend().validate_load_request(repo, model_kind = "pipeline", text_encoder_quant = scheme)
    assert "no separate text" in str(refused.value)
    assert "dense bf16 encoder" not in str(refused.value)


@pytest.mark.parametrize(
    "table, expected",
    [((30.4, 0.0, 1.4), True), ((30.4, 0, 1.4), True), ((30.4, 0.05, 1.4), False)]
    + [((30.4, float("nan"), 1.4), False), ((30.4,), False), (None, False)],
)
def test_no_text_encoder_is_a_zero_text_term(table, expected):
    assert video_family_has_no_text_encoder(SimpleNamespace(bf16_components_gb = table)) is expected
    if table == (30.4, 0.0, 1.4):
        no_encoder = {f.name for f in vf._FAMILIES if video_family_has_no_text_encoder(f)}
        assert no_encoder == set(vf.COSMOS3_FAMILIES)
        assert video_required_roles(_fam("cosmos3-edge")) == ("transformer", "vae")
        assert "text_encoder" in video_required_roles(_fam("wan2.2-ti2v-5b"))


@pytest.mark.parametrize(
    "value, requested",
    [(v, True) for v in ("1", "TRUE", "yes", " On\n")]
    + [(v, False) for v in (None, "", "0", "false", "disabled")],
)
def test_the_safety_checker_runs_only_on_request(monkeypatch, value, requested):
    # Off by default (user decision; OpenMDW 1.1 has no guardrail clause): only an explicit on value turns it on.
    if value is None:
        monkeypatch.delenv(_OPT_OUT_ENV, raising = False)
    else:
        monkeypatch.setenv(_OPT_OUT_ENV, value)
    assert vc3.safety_checker_requested() is requested


@pytest.mark.parametrize(
    "answer, installed",
    [(True, True), (False, False), (ImportError("finder"), False), (ValueError("no spec"), False)],
)
def test_guardrail_presence_is_find_spec_on_cosmos_guardrail(monkeypatch, answer, installed):
    real = importlib.util.find_spec

    def find_spec(name, package = None):
        if name != "cosmos_guardrail":
            return real(name, package)
        if isinstance(answer, Exception):
            raise answer
        return importlib.machinery.ModuleSpec(name, None) if answer else None

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    assert vc3.guardrail_installed() is installed


_NANO_INDEX = json.dumps(_ckpt(NANO)["model_index"])
_EDGE_INDEX = json.dumps(_ckpt(EDGE)["model_index"])
_EDGE_ON = json.dumps({**_ckpt(EDGE)["model_index"], "enable_safety_checker": True})


@pytest.mark.parametrize(
    "source, repo, content, enabled",
    [
        ("index", NANO, _NANO_INDEX, True),
        ("index", EDGE, _EDGE_INDEX, False),
        ("index", EDGE, _EDGE_ON, True),
        ("index", EDGE, _EDGE_INDEX.replace("false", '"false"'), True),
        ("folder", None, _NANO_INDEX, True),
        ("folder", None, _EDGE_INDEX, False),
        ("folder", None, None, True),
        ("folder", None, "{not json", True),
        ("cache", EDGE, _EDGE_ON, True),
        ("cache", NANO, None, True),
        ("cache", EDGE.upper(), None, False),
        ("cache", EDGE, ValueError("bad repo id"), False),
    ],
)
def test_the_checkpoints_index_decides_the_safety_checker(
    monkeypatch, tmp_path, source, repo, content, enabled
):
    monkeypatch.chdir(tmp_path)
    answer = content if isinstance(content, Exception) else None
    if source == "cache" and isinstance(content, str):
        answer = str(tmp_path / "blob.json")
        Path(answer).write_text(content, encoding = "utf-8")
    lookups = _hub_cache(monkeypatch, answer)
    if source == "index":
        assert vc3.checkpoint_enables_safety_checker(repo, json.loads(content)) is enabled
    elif source == "folder":
        folder = tmp_path / "Cosmos3-Edge"
        folder.mkdir()
        if content is not None:
            (folder / "model_index.json").write_text(content, encoding = "utf-8")
        assert vc3.checkpoint_enables_safety_checker(str(folder)) is enabled
    else:
        assert vc3.checkpoint_enables_safety_checker(repo) is enabled
    assert lookups == ([(repo, "model_index.json")] if source == "cache" else [])


@pytest.mark.parametrize("guardrail", ["default", "opted out", "installed", "absent"])
@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_guardrail_refusal_and_pipeline_kwargs(monkeypatch, repo, guardrail):
    _hub_cache(monkeypatch, None)
    _set_guardrail(monkeypatch, guardrail)
    from core.inference import cosmos_guardrail_install

    monkeypatch.setattr(cosmos_guardrail_install, "_uv", lambda: "/opt/uv/bin/uv")
    log = _Log()
    monkeypatch.setattr(vc3, "logger", log)
    refusal = vc3.guardrail_refusal(repo)
    if guardrail == "absent":
        # Turned on, every Cosmos3 checkpoint needs the package.
        for part in (
            f"'{repo}'",
            f"pip install --python {sys.executable} cosmos-guardrail",
            f"https://huggingface.co/{_GUARDRAIL_REPO}",
            "token in Settings",
            f"{_OPT_OUT_ENV}=1",
            "off by default",
        ):
            assert part in refusal, part
    else:
        assert refusal is None
    on = guardrail in ("installed", "absent")
    assert vc3.pipeline_kwargs(repo) == {"sound_tokenizer": None, "enable_safety_checker": on}
    (line,) = [line for level, line in log.lines if level == "info" and "safety checker" in line]
    assert repo in line and _OPT_OUT_ENV in line
    if on:
        assert "is on" in line
    else:
        # Says it is off and how to turn it on; Nano's card runs it, so the line says so.
        assert "is off" in line and f"{_OPT_OUT_ENV}=1" in line
        assert ("model card runs it" in line) is (repo == NANO)


def _listing(repo, *extra):
    return tuple(n for n, _s in _ckpt(repo)["listing"]) + extra


@pytest.mark.parametrize(
    "listing, expected",
    [
        (_listing(NANO), True),
        (_listing(EDGE), True),
        (("model_index.json", "text_encoder/c.json", "tokenizer/t.json"), False),
        (("modular_model_index.json", "text_encoder/c.json", "connectors/c.json"), False),
        (("modular_model_index.json", "text_encoder/m.bin", "transformer_ref/c.json"), False),
        ((), False),
        (_listing(EDGE, "text_encoder/model.safetensors"), False),
        (("model_index.json", "text_tokenizer.json"), False),
    ],
)
def test_is_cosmos3_listing(listing, expected):
    assert vc3.is_cosmos3_listing(iter(sorted(listing))) is expected


@pytest.mark.parametrize("repo", [NANO, EDGE, NANO_FP8, EDGE_FP8])
def test_the_download_plan_stages_every_component_the_pipeline_reads(tmp_path, repo):
    # The root modular_model_index.json once made the planner read it as H3's layout and drop text_tokenizer/.
    planned = _planned_files(repo)
    assert "model_index.json" in planned
    for folder in ("scheduler/", "text_tokenizer/", "transformer/", "vae/"):
        # modelopt_state.pth is training state.
        wanted = {n for n in _listing(repo) if n.startswith(folder) and not n.endswith(".pth")}
        assert wanted and wanted <= set(planned), folder
    root = _write_planned_tree(tmp_path / "snapshot", repo)
    assert local_pipeline_components_are_complete(root, "model_index.json")
    # The video pipeline opens neither; the vision encoder alone is about 1 GB.
    assert any(name.startswith("vision_encoder/") for name in _listing(repo))
    assert not any(name.startswith(("sound_tokenizer/", "vision_encoder/")) for name in planned)
    _write_json(root / "sound_tokenizer" / "config.json", {})
    assert local_pipeline_components_are_complete(root, "model_index.json")


@pytest.mark.parametrize("repo", [NANO, EDGE, NANO_FP8, EDGE_FP8])
@pytest.mark.parametrize("network", ["offline", "lost"])
def test_a_planned_download_loads_without_the_hub(tmp_path, monkeypatch, repo, network):
    """By Hub id, diffusers refuses it: the cached file list names the vision encoder."""
    import huggingface_hub
    from core.inference import diffusion

    monkeypatch.setattr(diffusion, "hub_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    commit = _pinned(repo)[0]
    folder = tmp_path / f"models--{repo.replace('/', '--')}"
    snapshot = _write_planned_tree(folder / "snapshots" / commit, repo)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(commit)

    def _no_route(*_args, **_kwargs):
        raise ConnectionError("no route to the Hub")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", _no_route)
    offline = network == "offline"
    found = VideoBackend()._predownload_base(repo, None, "pipeline", local_files_only = offline)
    assert found == str(snapshot)


@pytest.mark.parametrize("repo", [NANO, EDGE, NANO_FP8, EDGE_FP8])
def test_a_planned_download_counts_as_downloaded_by_name(tmp_path, monkeypatch, repo):
    import huggingface_hub
    from core.inference import diffusion, gpu_arbiter, media_locality
    from core.inference.media_model_index import MediaModelPick
    from routes.models import _snapshot_can_serve_a_load

    def _no_hub(*_args, **_kwargs):
        raise AssertionError("a complete download must not be planned against the Hub")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", _no_hub)
    monkeypatch.setattr(diffusion, "hub_cache_dir", lambda: str(tmp_path))
    # Studio's own download is pinned to a commit and leaves no refs/main.
    root = _write_planned_tree(Path(_snapshot_path(repo, str(tmp_path))), repo)
    # The FP8 copies' modular index names the full repo.
    parts = {
        name: [
            *spec,
            {"pretrained_model_name_or_path": repo.removesuffix("-FP8"), "subfolder": name},
        ]
        for name, spec in _ckpt(repo)["model_index"].items()
        if isinstance(spec, list) and spec[0] and name != "vision_encoder"
    }
    _write_json(
        root / "modular_model_index.json", {"_class_name": "Cosmos3OmniModularPipeline", **parts}
    )
    pick = MediaModelPick(repo, str(root))
    assert media_locality.missing_download_bytes(gpu_arbiter.VIDEO, pick) == 0
    assert _snapshot_can_serve_a_load(root)
    (root / "vae").rename(root / "held")
    assert media_locality.missing_download_bytes(gpu_arbiter.VIDEO, pick) != 0
    assert not _snapshot_can_serve_a_load(root)


class _FakeScheduler:
    def __init__(self, config):
        self.config = dict(config)

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls({**dict(config), **kwargs})


class _RejectingScheduler(_FakeScheduler):
    @classmethod
    def from_config(cls, config, **kwargs):
        raise NotImplementedError("bh3 is not implemented")


@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_scheduler_overrides(repo):
    shipped = _ckpt(repo)["scheduler_config"]
    overrides = _fam(_FAMILY[repo]).scheduler_overrides
    pipe, log = SimpleNamespace(scheduler = _FakeScheduler(shipped)), _Log()
    assert apply_scheduler_overrides(pipe, overrides, log) is True
    assert pipe.scheduler.config == {**shipped, **_CARD_SCHEDULER[repo]}
    rebuilt = pipe.scheduler
    assert apply_scheduler_overrides(pipe, overrides, log) is False and pipe.scheduler is rebuilt
    assert [level for level, _ in log.lines] == ["info"]
    for pipe, given in (
        (SimpleNamespace(scheduler = _FakeScheduler(shipped)), ()),
        (SimpleNamespace(scheduler = _FakeScheduler(shipped)), None),
        (SimpleNamespace(), overrides),
        (SimpleNamespace(scheduler = object()), overrides),
    ):
        before = getattr(pipe, "scheduler", None)
        assert apply_scheduler_overrides(pipe, given) is False
        assert getattr(pipe, "scheduler", None) is before
    pipe, log = SimpleNamespace(scheduler = _RejectingScheduler(shipped)), _Log()
    assert apply_scheduler_overrides(pipe, overrides, log) is False
    assert type(pipe.scheduler) is _RejectingScheduler
    ((level, line),) = log.lines
    assert level == "warning" and "flow_shift" in line and "not implemented" in line


@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_the_overrides_sample_the_cards_schedule_on_the_real_unipc(repo):
    pytest.importorskip("diffusers", reason = "Backend CI installs no diffusers")
    import numpy as np
    import torch
    from diffusers import UniPCMultistepScheduler as UniPC

    shipped, steps = _ckpt(repo)["scheduler_config"], _fam(_FAMILY[repo]).default_steps
    pipe = SimpleNamespace(scheduler = UniPC.from_config(shipped))
    assert apply_scheduler_overrides(pipe, _fam(_FAMILY[repo]).scheduler_overrides) is True
    card = UniPC.from_config(shipped, **_CARD_SCHEDULER[repo])
    assert dict(pipe.scheduler.config) == dict(card.config)
    # Under use_native_flow_schedule (Edge's index) the pipeline passes its own linspace sigmas.
    native = _ckpt(repo)["model_index"].get("use_native_flow_schedule", False)
    t = np.linspace(1.0 - 1.0 / 1000, 0.0, steps + 1)[:-1]

    def sigmas(scheduler):
        scheduler.set_timesteps(steps, device = "cpu", **({"sigmas": t} if native else {}))
        return scheduler.sigmas.clone()

    ours, before = sigmas(pipe.scheduler), sigmas(UniPC.from_config(shipped))
    if repo == EDGE:
        expected = torch.from_numpy(12.0 * t / (1.0 + 11.0 * t))
        assert torch.allclose(ours[:-1].double(), expected, atol = 1e-6)
        assert not torch.equal(ours, before)
    else:
        # Nano's shipped Karras sigmas pre-empt the only branch reading flow_shift: the shift is inert.
        assert torch.equal(ours, before)


class _FakeCosmos3Vae(_FakeWanVae):
    def __init__(self):
        super().__init__()
        self.use_tiling, self.calls, self.encode_raises, self.strides = False, [], [], []
        self.spatial_compression_ratio, self.tile_sample_min_height, self.tile_sample_min_width = (
            16,
            256,
            256,
        )
        self.tile_sample_stride_height = self.tile_sample_stride_width = 192

    def enable_tiling(self):
        super().enable_tiling()
        self.use_tiling = True

    def encode(self, *args, **kwargs):
        self.calls.append("encode tiled" if self.use_tiling else "encode untiled")
        if self.encode_raises:
            raise self.encode_raises.pop(0)
        return ("latents", args, kwargs)

    def decode(self, *args, **kwargs):
        self.calls.append("decode tiled" if self.use_tiling else "decode untiled")
        self.strides.append((self.tile_sample_stride_height, self.tile_sample_stride_width))
        return super().decode(*args, **kwargs)


# torch.OutOfMemoryError by class name, without importing torch; a RuntimeError by its message.
_OOM_CLASS = type("OutOfMemoryError", (RuntimeError,), {})("x")
_OOM = RuntimeError("CUDA out of memory.")
_RETRIED = ["encode untiled", "empty_cache", "encode tiled"]


@pytest.mark.parametrize(
    "tiled, raises, calls, fails",
    [
        (True, [], ["encode untiled"], False),
        (False, [], ["encode untiled"], False),
        (True, [_OOM_CLASS], _RETRIED, False),
        (True, [_OOM], _RETRIED, False),
        (True, [_OOM, _OOM], _RETRIED, True),
        (True, [ValueError("expected a 5-D clip")], ["encode untiled"], True),
        (False, [_OOM_CLASS], ["encode untiled"], True),
    ],
)
def test_untiled_encode(monkeypatch, tiled, raises, calls, fails):
    vae = _FakeCosmos3Vae()
    if tiled:
        vae.enable_tiling()
    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(empty_cache = lambda: vae.calls.append("empty_cache"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    log = _Log()
    assert vc3.install_untiled_encode(SimpleNamespace(vae = vae), logger = log) is True
    vae.encode_raises = list(raises)
    clip = object()
    if fails:
        with pytest.raises(type(raises[-1])) as raised:
            vae.encode(clip)
        assert raised.value is raises[-1]
    else:
        assert vae.encode(clip, return_dict = False) == ("latents", (clip,), {"return_dict": False})
    assert vae.calls == calls
    assert vae.use_tiling is tiled
    assert [level for level, _ in log.lines] == ["info"] + ["warning"] * (calls == _RETRIED)


def test_untiled_encode_installs_once_and_needs_a_callable_encode():
    vae = _FakeCosmos3Vae()
    pipe = SimpleNamespace(vae = vae)
    assert vc3.install_untiled_encode(pipe) is True
    wrapped = vae.encode
    assert vc3.install_untiled_encode(pipe) is True and vae.encode is wrapped
    bad = SimpleNamespace(use_tiling = True, encode = "encode")
    for pipe in (SimpleNamespace(), SimpleNamespace(vae = None), SimpleNamespace(vae = bad)):
        assert vc3.install_untiled_encode(pipe) is False


# Cosmos3OmniPipeline.__call__'s parameters (diffusers 0.41); unknown keywords raise TypeError as there.
_CALL_PARAMS = (
    "prompt negative_prompt image video condition_frame_indexes_vision condition_video_keep num_frames"
    " height width fps num_inference_steps guidance_scale enable_sound generator latents sound_latents"
    " action_latents action output_type return_dict use_system_prompt callback_on_step_end"
    " callback_on_step_end_tensor_inputs add_resolution_template add_duration_template"
    " enable_safety_check mixed_precision_format mixed_precision_first_steps mixed_precision_last_steps"
    " mixed_precision_reasoner_policy"
).split()


class _FakeCosmos3Pipeline:
    loads: list = []

    def __init__(self, scheduler_config):
        self.transformer, self.vae = _FakeWanDiT(), _FakeCosmos3Vae()
        self.scheduler = _FakeScheduler(scheduler_config)
        self.passed, self.outputs, self.steps_computed = None, [], 0
        self.on_step, self._interrupt = None, False

    @property
    def components(self):
        return {"transformer": self.transformer, "vae": self.vae, "scheduler": self.scheduler}

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.loads.append({"source": source, **kwargs})
        pipe = cls(_ckpt(EDGE if str(source).lower() == EDGE.lower() else NANO)["scheduler_config"])
        if kwargs.get("transformer") is not None:
            # as diffusers does: a passed component replaces the one the folder names
            pipe.transformer = kwargs["transformer"]
        return pipe

    def to(self, device):
        return self

    @contextlib.contextmanager
    def progress_bar(self, total = None):
        yield SimpleNamespace(update = lambda n = 1: None)

    def maybe_free_model_hooks(self):
        pass

    def __call__(self, **kwargs):
        if set(kwargs) - set(_CALL_PARAMS):
            raise TypeError(f"unexpected keywords {sorted(set(kwargs) - set(_CALL_PARAMS))}")
        self.passed, self._interrupt = dict(kwargs), False
        steps, callback = (
            int(kwargs.get("num_inference_steps", 35)),
            kwargs.get("callback_on_step_end"),
        )
        self.vae.encode(("clip", kwargs.get("image")))
        latents = object()
        with self.progress_bar(total = steps) as bar:
            for i in range(steps):
                if self._interrupt:
                    continue
                self.steps_computed += 1
                if self.on_step is not None:
                    self.on_step(i)
                if callback is not None:
                    latents = callback(self, i, 1000.0, {"latents": latents}).pop(
                        "latents", latents
                    )
                bar.update()
        self.vae.decode(latents)
        count = 1 + 4 * ((int(kwargs.get("num_frames") or 189) - 1) // 4)
        self.outputs.append(SimpleNamespace(video = [object() for _ in range(count)]))
        return self.outputs[-1]

    __call__.__signature__ = inspect.Signature(
        [
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for n in ("self", *_CALL_PARAMS)
        ]
    )


def test_the_fakes_match_the_installed_pipeline():
    diffusers = pytest.importorskip("diffusers", reason = "Backend CI installs no diffusers")
    minimum, _ = pipeline_class_requirement("Cosmos3OmniPipeline")
    if not _installed_at_least(diffusers.__version__, minimum):
        pytest.skip(f"diffusers {diffusers.__version__} predates Cosmos3OmniPipeline ({minimum})")
    from diffusers.pipelines.cosmos import pipeline_cosmos3_omni as module

    real = diffusers.Cosmos3OmniPipeline
    call = inspect.signature(real.__call__).parameters
    assert list(call)[1:] == _CALL_PARAMS
    assert call["enable_sound"].default is False
    assert {"sound_tokenizer", "enable_safety_checker"} <= set(
        inspect.signature(real.__init__).parameters
    )
    assert "sound_tokenizer" in real._optional_components
    assert "video" in {f.name for f in dataclasses.fields(module.Cosmos3OmniPipelineOutput)}
    assert not hasattr(diffusers.Cosmos3OmniTransformer, "from_single_file")
    tree = ast.parse(inspect.getsource(module))
    imports = {
        (n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    }
    assert ("cosmos_guardrail", "CosmosSafetyChecker") in imports


@pytest.fixture
def cosmos3_runtime(fake_runtime, monkeypatch):
    diffusers = sys.modules["diffusers"]
    monkeypatch.setattr(diffusers, "Cosmos3OmniPipeline", _FakeCosmos3Pipeline, raising = False)
    _FakeCosmos3Pipeline.loads = []
    _set_guardrail(monkeypatch, "default")
    encoded = []

    def _encode(frames, fps, audio, pipe):
        encoded.append({"frames": frames, "fps": fps, "audio": audio})
        return b"MP4"

    monkeypatch.setattr(VideoBackend, "_encode_mp4", staticmethod(_encode))
    yield encoded


def _loaded(repo):
    backend = VideoBackend()
    return backend, backend.load_pipeline(repo, model_kind = "pipeline")


@pytest.mark.parametrize(
    "repo, guardrail, safety",
    [
        (NANO, "default", {"enable_safety_checker": False}),
        (EDGE, "default", {"enable_safety_checker": False}),
        (NANO, "opted out", {"enable_safety_checker": False}),
        (NANO, "installed", {"enable_safety_checker": True}),
        (EDGE, "installed", {"enable_safety_checker": True}),
    ],
)
def test_load(cosmos3_runtime, monkeypatch, repo, guardrail, safety):
    _set_guardrail(monkeypatch, guardrail)
    backend, status = _loaded(repo)
    (load,) = _FakeCosmos3Pipeline.loads
    assert load["source"] == repo and "sound_tokenizer" in load and load["sound_tokenizer"] is None
    assert {k: v for k, v in load.items() if k == "enable_safety_checker"} == safety
    pipe = backend._state.pipe
    assert pipe.scheduler.config == {**_ckpt(repo)["scheduler_config"], **_CARD_SCHEDULER[repo]}
    steps, frames, canvas = {NANO: (35, 189, [1280, 720]), EDGE: (20, 121, [832, 480])}[repo]
    got = status["defaults"]
    assert (got["steps"], got["guidance"], got["num_frames"], got["fps"]) == (
        steps,
        6.0,
        frames,
        24,
    )
    assert got["resolution_presets"][0] == canvas
    assert status["family"] == _FAMILY[repo] and status["has_audio"] is False
    assert status["supports_first_frame"] is True and status["supports_last_frame"] is False
    assert status["vae_tiling"] is True
    assert getattr(pipe.vae.encode, "_unsloth_untiled_encode", False) is True
    reason = status["resolved"]["text_encoder_quant"]["reason"]
    assert reason == "not applicable (no separate text encoder)"


def test_a_wan_load_keeps_the_stock_encode(cosmos3_runtime, monkeypatch):
    monkeypatch.setattr(_FakeWanVae, "encode", lambda self, *a, **k: a, raising = False)
    backend, status = _loaded("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    assert status["vae_tiling"] is True
    assert not getattr(backend._state.pipe.vae.encode, "_unsloth_untiled_encode", False)


_GUARDRAIL_REPO = "nvidia/Cosmos-1.0-Guardrail"


def _gated_load(repo):
    """The guardrail's real 401 text, wrapped in an OSError."""
    from huggingface_hub.errors import GatedRepoError

    class _Gated(GatedRepoError):
        def __init__(self, message):
            Exception.__init__(self, message)

    def from_pretrained(cls, source, **kwargs):
        try:
            raise _Gated(
                f"401 Client Error. Cannot access gated repo for url https://huggingface.co/{repo}/resolve/cf03c03/"
                f"blocklist/custom/notable.\nAccess to model {repo} is restricted. Please log in."
            )
        except _Gated as exc:
            raise OSError("could not build the safety checker") from exc

    return classmethod(from_pretrained)


def test_a_gated_guardrail_download_is_refused_with_the_access_steps(cosmos3_runtime, monkeypatch):
    _set_guardrail(monkeypatch, "installed")
    monkeypatch.setattr(_FakeCosmos3Pipeline, "from_pretrained", _gated_load(_GUARDRAIL_REPO))
    with pytest.raises(ValueError) as refused:
        _loaded(NANO)
    message = str(refused.value)
    for part in (
        f"'{NANO}'",
        f"https://huggingface.co/{_GUARDRAIL_REPO}",
        "token in Settings",
        f"{_OPT_OUT_ENV}=1",
        "off by default",
    ):
        assert part in message, part
    assert "401 Client Error" not in message and "pip install" not in message
    monkeypatch.setattr(_FakeCosmos3Pipeline, "from_pretrained", _gated_load("nvidia/Cosmos3-Nano"))
    with pytest.raises(OSError, match = "safety checker"):
        _loaded(NANO)


def _guardrail_downloads(monkeypatch):
    """Records the token each guardrail snapshot_download sends."""
    seen = []

    def snapshot_download(
        repo_id,
        token = "ambient",
        **kwargs,
    ):
        seen.append(token)
        return "/nonexistent"

    inner = types.ModuleType("cosmos_guardrail.cosmos_guardrail")
    inner.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "cosmos_guardrail.cosmos_guardrail", inner)
    return inner, seen


@pytest.mark.parametrize(
    "token, sent",
    [("hf_settings", "hf_settings"), (False, False), (None, "ambient"), ("  ", "ambient")],
)
def test_the_guardrail_download_gets_the_loads_token(cosmos3_runtime, monkeypatch, token, sent):
    _set_guardrail(monkeypatch, "installed")
    inner, seen = _guardrail_downloads(monkeypatch)
    real_from_pretrained = _FakeCosmos3Pipeline.__dict__["from_pretrained"]

    def from_pretrained(cls, source, **kwargs):
        inner.snapshot_download(_GUARDRAIL_REPO, allow_patterns = ["blocklist/*"])
        return real_from_pretrained.__func__(cls, source, **kwargs)

    monkeypatch.setattr(_FakeCosmos3Pipeline, "from_pretrained", classmethod(from_pretrained))
    VideoBackend().load_pipeline(NANO, model_kind = "pipeline", hf_token = token)
    inner.snapshot_download(_GUARDRAIL_REPO)
    assert seen == [sent, "ambient"]


def test_the_guardrail_token_scope_ends_with_a_failed_load(monkeypatch):
    inner, seen = _guardrail_downloads(monkeypatch)
    with pytest.raises(RuntimeError):
        with vc3.guardrail_hub_token("hf_x"):
            inner.snapshot_download(_GUARDRAIL_REPO)
            raise RuntimeError("load failed")
    inner.snapshot_download(_GUARDRAIL_REPO)
    assert seen == ["hf_x", "ambient"]


def test_overlapping_guardrail_loads_keep_their_own_tokens(monkeypatch):
    """A cancel-and-reload overlaps two loads; exits out of order must not leave either token behind."""
    import threading

    inner, seen = _guardrail_downloads(monkeypatch)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()

    def load_a():
        with vc3.guardrail_hub_token("hf_a"):
            a_in.set()
            b_in.wait(5)
            inner.snapshot_download(_GUARDRAIL_REPO)
        a_out.set()

    def load_b():
        a_in.wait(5)
        with vc3.guardrail_hub_token("hf_b"):
            b_in.set()
            a_out.wait(5)
            inner.snapshot_download(_GUARDRAIL_REPO)

    threads = [threading.Thread(target = load_a), threading.Thread(target = load_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    inner.snapshot_download(_GUARDRAIL_REPO)
    assert seen == ["hf_a", "hf_b", "ambient"]


def test_nano_loads_by_default_without_the_guardrail(cosmos3_runtime, monkeypatch):
    """Off by default: no package, no access check, no refusal; the pipeline is built with the checker off."""
    _set_guardrail(monkeypatch, "default")
    # Not a host RAM test: a CPU-only runner (16 GB on CI) would refuse the float32 load before the load starts.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "0")
    checked = []
    monkeypatch.setattr(vc3, "guardrail_access_preflight", lambda *a, **k: checked.append(a))
    started = []
    monkeypatch.setattr(VideoBackend, "_run_load", lambda self, **kwargs: started.append(kwargs))
    VideoBackend().begin_load(NANO, model_kind = "pipeline")
    assert len(started) == 1
    _FakeCosmos3Pipeline.loads = []
    _loaded(NANO)
    ((load,),) = [_FakeCosmos3Pipeline.loads]
    assert load["enable_safety_checker"] is False


def test_nano_without_the_guardrail_is_refused_before_the_load_starts(cosmos3_runtime, monkeypatch):
    _set_guardrail(monkeypatch, "absent")
    started = []
    monkeypatch.setattr(VideoBackend, "_run_load", lambda self, **kwargs: started.append(kwargs))
    backend = VideoBackend()
    with pytest.raises(ValueError, match = f"{_OPT_OUT_ENV}=1"):
        backend.begin_load(NANO, model_kind = "pipeline")
    assert started == [] and backend.loading_repo_ids() == ()
    with pytest.raises(ValueError, match = "Install guardrail on the Video page"):
        backend.load_pipeline(NANO, model_kind = "pipeline")
    assert _FakeCosmos3Pipeline.loads == []
    with pytest.raises(ValueError, match = "limited to"):
        backend.validate_load_request("someone/cosmos3-nano-repack", model_kind = "pipeline")


@pytest.mark.parametrize("folder", ["named", "renamed", "export", "snapshot"])
@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_a_local_pipeline_folder_validates(
    cosmos3_runtime, monkeypatch, tmp_path_factory, repo, folder
):
    names = {"named": repo.partition("/")[2], "snapshot": _snapshot_path(repo, "hub")}
    root = _write_planned_tree(tmp_path_factory.mktemp("m") / names.get(folder, "my-model"), repo)
    if folder == "export":
        (root / "config.json").unlink()
    _set_guardrail(monkeypatch, "default")
    assert VideoBackend().validate_load_request(str(root)).name == _FAMILY[repo]


def _first_frame(size):
    return {"first_frame": _data_url(*size)} if size else {}


@pytest.mark.parametrize(
    "repo, first_frame, steps, frames, size, stride",
    [
        (NANO, None, 35, 189, (1280, 720), 12),
        (NANO, (1920, 1080), 35, 189, (1280, 720), 12),
        (EDGE, None, 20, 121, (832, 480), 11),
        (EDGE, (1080, 1920), 20, 121, (480, 832), 11),
    ],
)
def test_generate(cosmos3_runtime, monkeypatch, repo, first_frame, steps, frames, size, stride):
    from core.inference import diffusion as diffusion_mod
    from core.inference import video_i2v

    decoded, decode = [], diffusion_mod.decode_b64_image
    monkeypatch.setattr(
        diffusion_mod,
        "decode_b64_image",
        lambda *a, **k: decoded.append(decode(*a, **k)) or decoded[-1],
    )
    offloaded, offload = [], video_i2v.offload_vae_after_encode
    monkeypatch.setattr(
        video_i2v, "offload_vae_after_encode", lambda p: offloaded.append(p) or offload(p)
    )
    backend, _status = _loaded(repo)
    pipe, seen = backend._state.pipe, []
    pipe.on_step = lambda i: seen.append(backend.generate_progress())
    result = backend.generate(prompt = "a robot arm", **_first_frame(first_frame))
    passed = pipe.passed
    assert (passed["num_inference_steps"], passed["guidance_scale"], passed["fps"]) == (
        steps,
        6.0,
        24.0,
    )
    assert (passed["width"], passed["height"], passed["num_frames"]) == (*size, frames)
    assert (result["width"], result["height"], result["num_frames"]) == (*size, frames)
    assert result["conditioning"] == ("i2va" if first_frame else "t2va")
    if first_frame:
        (image,) = decoded
        assert passed["image"] is image and image.size == first_frame
    assert [(g["phase"], g["total_steps"]) for g in seen] == [("denoise", steps)] * steps
    (export,) = cosmos3_runtime
    assert export["frames"] is pipe.outputs[-1].video and export["audio"] is None
    assert offloaded == [pipe] and pipe.vae.calls == ["encode untiled", "decode tiled"]
    assert pipe.vae.strides == [(stride * 16, stride * 16)]
    assert (pipe.vae.tile_sample_stride_height, pipe.vae.tile_sample_stride_width) == (192, 192)

    pipe.on_step = None
    request = {"negative_prompt": "blurry", "steps": 2, "fps": 16, "guidance_2": 3.5}
    result = backend.generate(prompt = "a robot arm", **request, **_first_frame(first_frame))
    passed = pipe.passed
    expected = {"prompt", "negative_prompt", "num_inference_steps", "guidance_scale", "width"}
    expected |= {"height", "num_frames", "fps", "generator", "callback_on_step_end"}
    expected |= {"image"} if first_frame else set()
    off = {"add_resolution_template": False, "add_duration_template": False} if repo == EDGE else {}
    assert set(passed) == expected | set(off) and {k: passed[k] for k in off} == off
    assert passed["fps"] == 16.0 and type(passed["fps"]) is float
    assert passed["negative_prompt"] == "blurry"
    assert result["fps"] == 16 and cosmos3_runtime[-1]["fps"] == 16
    backend.generate(prompt = "p", steps = 1)
    assert "image" not in pipe.passed


@pytest.mark.parametrize("first_frame, recorded", [(None, True), ((1920, 1080), False)])
def test_a_pending_background_compile_records_only_text_to_video(
    cosmos3_runtime, monkeypatch, first_frame, recorded
):
    from core.inference import diffusion_bg_compile as bg_compile

    skipped = []

    @contextlib.contextmanager
    def no_record():
        skipped.append(True)
        yield

    monkeypatch.setattr(bg_compile, "no_record", no_record)
    backend, _status = _loaded(EDGE)
    bg = bg_compile.BackgroundCompile(object())
    assert bg.pending()
    backend._state = dataclasses.replace(backend._state, bg_compile = bg)
    backend.generate(prompt = "a robot arm", steps = 1, **_first_frame(first_frame))
    assert (not skipped) is recorded


@pytest.mark.parametrize(
    "repo, requested, frames", [(NANO, 400, 397), (EDGE, 30, 53), (EDGE, 200, 149)]
)
def test_generate_snaps_frames_and_size_onto_the_family_lattice(
    cosmos3_runtime, repo, requested, frames
):
    backend, _status = _loaded(repo)
    backend.generate(prompt = "p", steps = 1, num_frames = requested, width = 1000, height = 700)
    passed = backend._state.pipe.passed
    assert _ckpt(repo)["vae_config"]["scale_factor_spatial"] == 16
    assert (passed["num_frames"], passed["width"], passed["height"]) == (frames, 992, 688)


def test_call_kwargs_skip_a_key_the_pipeline_does_not_take(cosmos3_runtime):
    backend, _status = _loaded(NANO)
    extra = (("use_resolution_template", False), ("add_duration_template", False))
    family = dataclasses.replace(backend._state.family, call_kwargs = extra)
    backend._state = dataclasses.replace(backend._state, family = family)
    backend.generate(prompt = "p", steps = 2)
    passed = backend._state.pipe.passed
    assert "use_resolution_template" not in passed and passed["add_duration_template"] is False


def test_a_last_frame_is_refused_and_a_cancel_interrupts_the_denoise(cosmos3_runtime):
    from core.inference.video_families import VIDEO_CANCELLED_MSG

    backend, _status = _loaded(EDGE)
    pipe = backend._state.pipe
    frames = {"first_frame": _data_url(64, 64), "last_frame": _data_url(64, 64)}
    for call in (backend.begin_generate, backend.generate):
        with pytest.raises(ValueError, match = "no last frame"):
            call(prompt = "p", steps = 2, **frames)
    assert pipe.passed is None and backend.generate_progress()["active"] is False
    pipe.on_step = lambda i: backend.cancel_generate() if i == 0 else None
    with pytest.raises(RuntimeError, match = VIDEO_CANCELLED_MSG):
        backend.generate(prompt = "p", steps = 4)
    assert pipe.steps_computed == 1 and cosmos3_runtime == []
    assert backend.generate_progress()["active"] is False
    pipe.on_step = None
    backend.generate(prompt = "p", steps = 3)
    assert pipe.steps_computed == 4


# Nano card :887-898, :113 (5-400 frames); Edge card :759-776, :102 (50-150). Windows: the 4k+1 counts inside.
_CARD = {"cosmos3-nano": (NANO, (5, 397)), "cosmos3-edge": (EDGE, (53, 149))}


@pytest.mark.parametrize("name", sorted(_CARD))
def test_rows_follow_the_card_and_the_shipped_checkpoint(name):
    repo, window = _CARD[name]
    fam, vae, listing = _fam(name), _ckpt(repo)["vae_config"], _ckpt(repo)["listing"]
    assert (fam.pipeline_class, fam.i2v_pipeline_class) == ("Cosmos3OmniPipeline",) * 2
    assert fam.base_repo == repo and (fam.min_num_frames, fam.max_num_frames) == window
    assert (fam.frame_step, fam.resolution_multiple) == (
        vae["scale_factor_temporal"],
        vae["scale_factor_spatial"],
    )
    assert fam.trainable is False and fam.i2v_fits_first_frame is False
    for term, folder in ((0, "transformer/"), (2, "vae/")):
        folder_gb = sum(s for n, s in listing if n.startswith(folder)) / 1e9
        assert abs(fam.bf16_components_gb[term] - folder_gb) <= TABLE_ROUNDING_GB, folder
    vf.validate_video_request_shape(fam, *fam.resolution_presets[0], fam.default_num_frames)


@pytest.mark.parametrize(
    "name, shape, fragment",
    [
        ("cosmos3-nano", {"num_frames": 188}, "185 and 189"),
        ("cosmos3-nano", {"num_frames": 1}, "5 to 397"),
        ("cosmos3-edge", {"width": 840, "height": 480}, "multiples of 16"),
        ("cosmos3-edge", {"width": 1280, "height": 720}, "409,600 pixels"),
    ],
)
def test_shapes_off_the_lattice_window_or_grid_are_refused(name, shape, fragment):
    with pytest.raises(vf.VideoShapeError, match = fragment):
        vf.validate_video_request_shape(_fam(name), **shape)


@pytest.mark.parametrize("fam", vf._FAMILIES, ids = lambda f: f.name)
def test_every_window_end_and_duration_preset_is_a_valid_count(fam):
    from routes.video import _frames_for_seconds

    step, offset = max(1, fam.frame_step), max(1, fam.frame_offset)
    floor = max(offset, fam.min_num_frames)
    for end in (floor,) if fam.max_num_frames is None else (floor, fam.max_num_frames):
        assert (end - offset) % step == 0, end
        vf.validate_video_request_shape(fam, num_frames = end)
    defaults = {"fps": fam.default_fps, "frame_step": step, "frame_offset": fam.frame_offset}
    for seconds in fam.duration_presets:
        page = max(1, math.floor((seconds * fam.default_fps - offset) / step + 0.5)) * step + offset
        for frames in {_frames_for_seconds(seconds, defaults), page}:
            vf.validate_video_request_shape(fam, num_frames = frames)


@pytest.mark.parametrize(
    "ids, expected",
    [
        ((None, None, None, _snapshot_path(NANO)), (35, 6.0)),
        ((None, EDGE), (20, 6.0)),
        (("/data/fusionx/Cosmos3-Edge",), (20, 6.0)),
        (("/data/hunyuanvideo/Cosmos3-Nano",), (35, 6.0)),
        (("/models/Cosmos3-Nano/wan2.1-t2v-14b-Q4_K_M.gguf",), (20, 6.0)),
        (("/data/cosmos3-edge/LTX-2",), (40, 4.0)),
    ],
)
def test_generation_defaults(ids, expected):
    assert vf.default_video_generation_params(*ids) == expected


@pytest.mark.parametrize(
    "installed, available",
    [("0.39.0", False), ("0.40.0", False), ("0.41.0", True), ("0.41.0.dev0", True)],
)
def test_rows_hide_on_a_diffusers_without_edges_native_flow_schedule(
    monkeypatch, installed, available
):
    from core.inference import diffusion_families as df

    assert _ckpt(EDGE)["model_index"]["use_native_flow_schedule"] is True
    monkeypatch.delitem(sys.modules, "diffusers", raising = False)
    monkeypatch.setattr(df, "_installed_diffusers_version", lambda: installed)
    assert {df.family_pipeline_available(_fam(n)) for n in vf.COSMOS3_FAMILIES} == {available}


def _imported_diffusers(monkeypatch, version, *classes):
    module = types.ModuleType("diffusers")
    module.__version__ = version
    for name in classes:
        setattr(module, name, type(name, (), {"__module__": "diffusers.pipelines.fake"}))
    monkeypatch.setitem(sys.modules, "diffusers", module)
    return module


@pytest.mark.parametrize(
    "installed, available",
    [
        ("0.39.0", False),
        ("0.40.0", False),
        ("0.41.0", True),
        ("0.41.0.dev0", True),
        ("0.42.1", True),
    ],
)
def test_an_imported_diffusers_below_the_floor_hides_cosmos3_even_though_it_exports_the_class(
    monkeypatch, installed, available
):
    from core.inference import diffusion_families as df
    _imported_diffusers(monkeypatch, installed, "Cosmos3OmniPipeline")
    assert {df.family_pipeline_available(_fam(n)) for n in vf.COSMOS3_FAMILIES} == {available}


@pytest.mark.parametrize("installed", ["0.39.0", "0.40.0"])
def test_the_load_gate_refuses_cosmos3_on_a_diffusers_that_exports_it_below_the_floor(
    monkeypatch, installed
):
    from core.inference import diffusion_families as df

    _imported_diffusers(monkeypatch, installed, "Cosmos3OmniPipeline")
    with pytest.raises(ValueError, match = r"needs diffusers >= 0\.41\.0 \(Cosmos3OmniPipeline\)"):
        df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge")
    with pytest.raises(ValueError, match = rf"has diffusers {installed}\."):
        df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge", strict = True)


@pytest.mark.parametrize("installed", ["0.41.0", "0.41.0.dev0", "0.42.1", "0.42.1+local"])
def test_the_load_gate_accepts_cosmos3_at_or_above_the_floor(monkeypatch, installed):
    from core.inference import diffusion_families as df

    _imported_diffusers(monkeypatch, installed, "Cosmos3OmniPipeline")
    df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge")
    df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge", strict = True)


def test_the_floor_leaves_main_builds_judged_by_presence(monkeypatch):
    from core.inference import diffusion_families as df

    _imported_diffusers(monkeypatch, "0.41.0.dev0", "Flux3ModularPipeline", "Cosmos3OmniPipeline")
    df.assert_pipeline_class_available("Flux3ModularPipeline", "flux3")
    monkeypatch.setattr(df, "_UNRELEASED_MIN_DIFFUSERS", frozenset({"0.43.0"}))
    monkeypatch.setitem(df._PIPELINE_MIN_DIFFUSERS, "Cosmos3OmniPipeline", "0.43.0")
    df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge")
    assert df.family_pipeline_available(_fam("cosmos3-edge"))


def test_an_unreadable_version_keeps_the_present_class_available(monkeypatch):
    from core.inference import diffusion_families as df

    module = _imported_diffusers(monkeypatch, "0.40.0", "Cosmos3OmniPipeline")
    del module.__version__
    df.assert_pipeline_class_available("Cosmos3OmniPipeline", "cosmos3-edge")
    assert df.family_pipeline_available(_fam("cosmos3-edge"))


_PIPELINE = ("model_index.json", "transformer/diffusion_pytorch_model.safetensors")
_SHARDS = ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors")


@pytest.mark.parametrize(
    "repo_id, files, video",
    [
        (EDGE, _PIPELINE, True),
        ("unsloth/Cosmos3-Edge", _PIPELINE, True),
        ("someone/Cosmos3-Edge", _PIPELINE, False),
        (SUPER, _PIPELINE, False),
        (EDGE, _SHARDS, False),
        ("unsloth/Cosmos3-Nano-unsloth-bnb-4bit", _SHARDS, False),
        ("nvidia/Cosmos3-Edge-Reasoner", _SHARDS, False),
    ],
)
def test_the_cached_listing_offers_only_trusted_generator_pipelines_as_video(repo_id, files, video):
    entries = [SimpleNamespace(file_name = n, size_on_disk = 1, blob_path = None) for n in files]
    repo = SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = Path("/hf-cache/x"),
        revisions = [SimpleNamespace(files = entries)],
    )
    assert cc._cached_repo_task(repo) == (cc._VIDEO_GEN_TASK if video else None)
    assert cc._repo_is_diffusers(repo) is (files == _PIPELINE)


def test_the_local_listing_offers_only_generator_pipelines_as_video(tmp_path):
    def row(path, model_id = None):
        kwargs = {"display_name": path.name, "path": str(path), "model_id": model_id}
        return LocalModelInfo(id = str(path), source = "models_dir", **kwargs)

    def shards(path):
        for name in _SHARDS:
            _write_json(path / name, {})
        return path

    video = cc._VIDEO_GEN_TASK
    assert cc._local_model_task(row(_write_planned_tree(tmp_path / "Cosmos3-Edge", EDGE))) == video
    renamed = _write_configs(tmp_path / "my-render-model", NANO)
    assert cc._local_model_task(row(renamed)) == video
    reasoner = shards(tmp_path / "Cosmos3-Nano-Reasoner")
    assert cc._local_model_task(row(reasoner, "nvidia/Cosmos3-Nano-Reasoner")) is None
    assert cc._local_is_diffusers(row(reasoner)) is False
    assert cc._local_model_task(row(shards(tmp_path / "Cosmos3-Nano-finetune"))) is None
    for repo in (NANO_FP8, EDGE_FP8):
        fp8 = _write_planned_tree(tmp_path / repo.partition("/")[2], repo)
        assert cc._local_model_task(row(fp8)) == video, repo


def test_no_cosmos3_gguf_or_loose_file_is_offered_as_video(tmp_path):
    from hub.utils import comfy_models

    assert (
        cc._unhydrated_gguf_task(("unsloth/Cosmos3-Nano-GGUF", "Cosmos3-Nano-Q4_K_M.gguf")) is None
    )
    unsupported = cc._UNSUPPORTED_DIFFUSION_TASK
    assert cc._name_hint_media_task(("Cosmos3-Edge-Q8_0.gguf",), unsupported) == unsupported
    for name, offered in (
        ("cosmos3_edge_bf16.safetensors", False),
        ("wan2.1_t2v_1.3B.safetensors", True),
    ):
        (tmp_path / name).write_bytes(b"weights")
        assert comfy_models._offer_loose_checkpoint(tmp_path / name) is offered, name


@pytest.mark.parametrize("policy", ["none", "model", "group", "streaming", "sequential"])
@pytest.mark.parametrize("speed", ["off", "default"])
def test_cosmos3_decodes_untiled_when_it_fits_even_at_speed_off(policy, speed):
    gate = video_mod._decodes_untiled_when_fits
    placed = policy != "sequential"
    for family in ("cosmos3-edge", "cosmos3-nano"):
        assert gate(family, policy, "cuda", speed) is placed
        assert gate(family, policy, "cpu", speed) is placed
        assert gate(family, policy, "mps", speed) is False
    for device in ("cuda", "cpu"):
        assert gate("wan2.2-ti2v-5b", policy, device, speed) is (placed and speed != "off")


def _diffusers_tiles(length, tile, stride):
    """AutoencoderKLWan.tiled_decode's slices along one axis, in latents."""
    return [(a, min(a + tile, length)) for a in range(0, length, stride)]


@pytest.mark.parametrize("family", sorted(vf.COSMOS3_FAMILIES))
def test_seam_safe_tiles_clear_the_wan_seam_floor(family):
    import test_vae_tile_geometry as G

    _, config = G._family_configs()[family]
    vae, _ = G.build_vae(config, None)
    floor = G.SMALLER_GEOMETRY_OK["AutoencoderKLWan@16x"]
    stock = (vae.tile_sample_min_height, vae.tile_sample_stride_height)
    # Every preset side through the stock tiled decoder; 400 px (25 latents) needs a wider tile.
    for side in sorted({*G._sides(family), 400}):
        with vc3.seam_safe_tile_strides(SimpleNamespace(vae = vae), side, side):
            tiles = G.probe_axis(vae, config, side // 16, G.MIN_SIDE // 16, True)
        assert G.check_axis(tiles, floor) == [], (side, tiles)
        assert (vae.tile_sample_min_height, vae.tile_sample_stride_height) == stock
    for length in range(17, 161):
        tile, stride = vc3.seam_safe_tile(length, 16, 12)
        assert G.check_axis(_diffusers_tiles(length, tile, stride), floor) == [], length
    assert vc3.seam_safe_tile(45, 16, 12) == vc3.seam_safe_tile(80, 16, 12) == (16, 12)
    assert vc3.seam_safe_tile(25, 16, 12) == (17, 13)


def test_wide_tiles_keep_the_seam_floor_for_cosmos3():
    import test_vae_tile_geometry as G
    from core.inference import video_vae_untiled as U

    floor, planned = G.SMALLER_GEOMETRY_OK["AutoencoderKLWan@16x"], 0
    for family in sorted(vf.COSMOS3_FAMILIES):
        for width, height in ((640, 640), (832, 480), (480, 832), (1280, 720), (400, 640)):
            for free_gib in (2, 4, 8, 16, 32):
                shape = (1, 48, 31, height // 16, width // 16)
                plan = U.wide_tile_plan(family, shape, 16, free_gib * 2**30)
                if plan is None:
                    continue
                planned += 1
                tile_h, stride_h, tile_w, stride_w = (v // 16 for v in plan)
                for length, tile, stride in (
                    (height // 16, tile_h, stride_h),
                    (width // 16, tile_w, stride_w),
                ):
                    if tile < length:
                        tiles = _diffusers_tiles(length, tile, stride)
                        assert G.check_axis(tiles, floor) == [], (family, width, height, plan)
    assert planned


# NVIDIA's settings: the pipeline's 256 tier, Edge "12-30 fps", Nano 10/16/24/30 fps (NVIDIA/cosmos models.md).
_256P = [(320, 192), (192, 320), (256, 256), (320, 256), (256, 320)]
_480P = [(832, 480), (480, 832), (640, 640), (736, 544), (544, 736)]


def test_presets_carry_the_pipelines_256p_and_480p_tiers():
    edge, nano = _fam("cosmos3-edge"), _fam("cosmos3-nano")
    assert list(edge.resolution_presets) == _480P + _256P
    assert list(nano.resolution_presets[:5]) == [
        (1280, 720),
        (720, 1280),
        (960, 960),
        (1104, 832),
        (832, 1104),
    ]
    assert set(nano.resolution_presets[5:]) == set(_480P) | set(_256P)
    for fam in (edge, nano):
        assert len(set(fam.resolution_presets)) == len(fam.resolution_presets)
        for w, h in fam.resolution_presets:
            assert w % fam.resolution_multiple == 0 and h % fam.resolution_multiple == 0
            vf.validate_video_request_shape(fam, w, h)


def test_preset_tiers_match_the_pipelines_resolution_bins():
    pytest.importorskip("diffusers", reason = "Backend CI installs no diffusers")
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _ACTION_RESOLUTION_BINS

    tier = lambda key: {(w, h) for h, w in _ACTION_RESOLUTION_BINS[key].values()}  # noqa: E731
    assert set(_256P) == tier("256") and set(_480P) == tier("480")
    assert set(_fam("cosmos3-nano").resolution_presets[:5]) == tier("720")


@pytest.mark.parametrize("name", ["cosmos3-edge", "cosmos3-nano"])
def test_the_video_page_starts_at_the_480p_tier(name):
    # Without a first-render size the page kept its 768x512 fallback, which no Cosmos3 tier trains at.
    fam = _fam(name)
    assert video_mod._ui_default_resolution(fam) == [832, 480]
    assert (768, 512) not in fam.resolution_presets
    # A request without a size still takes resolution_presets[0].
    assert fam.resolution_presets[0] == ((1280, 720) if name == "cosmos3-nano" else (832, 480))


@pytest.mark.parametrize("name", ["cosmos3-edge", "cosmos3-nano"])
@pytest.mark.parametrize("size", [(320, 192), (448, 256), (256, 448), (256, 256)])
def test_256p_and_nvidias_jetson_size_are_accepted(name, size):
    fam = _fam(name)
    assert vf.video_custom_size_bounds(fam)[0] == 192 * 320
    vf.validate_video_request_shape(fam, *size)


@pytest.mark.parametrize(
    "name, size, fragment",
    [
        ("cosmos3-edge", (176, 176), "61,440"),
        ("cosmos3-nano", (240, 160), "61,440"),
        ("cosmos3-edge", (1280, 720), "409,600 pixels"),
        ("cosmos3-edge", (448, 250), "multiples of 16"),
    ],
)
def test_sizes_below_256p_or_above_the_top_tier_are_refused(name, size, fragment):
    with pytest.raises(vf.VideoShapeError, match = fragment):
        vf.validate_video_request_shape(_fam(name), *size)


@pytest.mark.parametrize(
    "name, requested, snapped",
    [
        ("cosmos3-edge", 49, 53),
        ("cosmos3-edge", 50, 53),
        ("cosmos3-edge", 150, 149),
        ("cosmos3-edge", 54, 53),
        ("cosmos3-nano", 400, 397),
        ("cosmos3-nano", 4, 5),
    ],
)
def test_frames_snap_inside_nvidias_window(name, requested, snapped):
    assert vf.snap_num_frames(_fam(name), requested) == snapped


@pytest.mark.parametrize("frames", [49, 153])
def test_lattice_counts_outside_the_cards_window_are_refused(frames):
    with pytest.raises(vf.VideoShapeError, match = "run from 53 to 149"):
        vf.validate_video_request_shape(_fam("cosmos3-edge"), num_frames = frames)


def test_fps_options_follow_nvidias_settings():
    assert vf.video_family_fps_options(_fam("cosmos3-edge")) == tuple(range(12, 31))
    assert vf.video_family_fps_options(_fam("cosmos3-nano")) == (10, 16, 24, 30)
    for name in ("cosmos3-edge", "cosmos3-nano"):
        assert _fam(name).default_fps == 24
    others = [f for f in vf._FAMILIES if f.name not in ("cosmos3-edge", "cosmos3-nano")]
    assert others and all(vf.video_family_fps_options(f) is None for f in others)


@pytest.mark.parametrize(
    "name, fps, ok",
    [
        ("cosmos3-edge", 12, True),
        ("cosmos3-edge", 30, True),
        ("cosmos3-edge", 17, True),
        ("cosmos3-edge", 11, False),
        ("cosmos3-edge", 31, False),
        ("cosmos3-nano", 10, True),
        ("cosmos3-nano", 16, True),
        ("cosmos3-nano", 30, True),
        ("cosmos3-nano", 12, False),
        ("cosmos3-nano", 60, False),
    ],
)
def test_fps_is_validated_against_the_family(name, fps, ok):
    fam = _fam(name)
    if ok:
        vf.validate_video_request_shape(fam, fps = fps)
        return
    expected = "12 to 30" if name == "cosmos3-edge" else "10, 16, 24, 30"
    with pytest.raises(
        vf.VideoShapeError, match = f"{fps} fps is not a supported frame rate.*{expected}"
    ):
        vf.validate_video_request_shape(fam, fps = fps)


@pytest.mark.parametrize(
    "fam",
    [f for f in vf._FAMILIES if vf.video_family_fps_options(f) is None],
    ids = lambda f: f.name,
)
def test_a_family_without_fps_options_takes_any_rate(fam):
    for fps in (None, 1, 7, 24, 60, 120):
        vf.validate_video_fps(fam, fps)


@pytest.mark.parametrize("seconds, fps, frames", [(5.0, 12, 61), (5.0, 30, 149), (4.0, 24, 97)])
def test_duration_converts_at_the_chosen_fps(seconds, fps, frames):
    from routes.video import _frames_for_seconds

    fam = _fam("cosmos3-edge")
    defaults = {"fps": fps, "frame_step": fam.frame_step, "frame_offset": fam.frame_offset}
    assert _frames_for_seconds(seconds, defaults) == frames
    vf.validate_video_request_shape(fam, num_frames = frames, fps = fps)


@pytest.mark.parametrize("repo", [NANO, EDGE])
def test_status_exposes_the_fps_options_and_frame_window(cosmos3_runtime, repo):
    from models.inference import VideoGenerationDefaults

    _backend, status = _loaded(repo)
    got = status["defaults"]
    rng, choices, window = {
        EDGE: ([12, 30], [], (53, 149)),
        NANO: (None, [10, 16, 24, 30], (5, 397)),
    }[repo]
    assert (got["fps"], got["fps_range"], got["fps_choices"]) == (24, rng, choices)
    assert (got["min_num_frames"], got["max_num_frames"]) == window
    assert [320, 192] in got["resolution_presets"] and got["custom_size_min_pixels"] == 61440
    VideoGenerationDefaults(**got)


@pytest.mark.parametrize("repo, fps, bad", [(EDGE, 12, 31), (NANO, 30, 12)])
def test_generate_renders_and_exports_at_the_chosen_fps(cosmos3_runtime, repo, fps, bad):
    backend, _status = _loaded(repo)
    result = backend.generate(prompt = "p", steps = 1, fps = fps, width = 320, height = 192)
    passed = backend._state.pipe.passed
    assert passed["fps"] == float(fps) and (passed["width"], passed["height"]) == (320, 192)
    assert result["fps"] == fps and cosmos3_runtime[-1]["fps"] == fps
    with pytest.raises(vf.VideoShapeError, match = "frame rate"):
        backend.begin_generate(prompt = "p", steps = 1, fps = bad)
    with pytest.raises(vf.VideoShapeError, match = "frame rate"):
        backend.generate(prompt = "p", steps = 1, fps = bad)
    assert backend.generate_progress()["active"] is False


# Video continuation (Cosmos3-Nano only): keep frames from one end of a clip, generate what follows.


def _clip(
    count,
    fps = 24,
    size = (208, 120),
):
    """An mp4 whose frame i is solid gray 20*i, so a decoded frame names its source index."""
    av = pytest.importorskip("av")
    import io

    import numpy as np

    for codec in ("libx264", "mpeg4"):
        buf = io.BytesIO()
        try:
            with av.open(buf, "w", format = "mp4") as container:
                stream = container.add_stream(codec, rate = fps)
                stream.width, stream.height = size
                stream.pix_fmt = "yuv420p"
                if codec == "libx264":
                    stream.options = {"qp": "0"}
                for i in range(count):
                    pixels = np.full((size[1], size[0], 3), (20 * i) % 256, np.uint8)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format = "rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
        except av.error.FFmpegError:
            continue
        return buf.getvalue()
    pytest.skip("PyAV has no mp4 video encoder")


def _clip_url(*args, **kwargs):
    import base64
    return "data:video/mp4;base64," + base64.b64encode(_clip(*args, **kwargs)).decode()


def _indexes(frames):
    import numpy as np
    return [int(round(float(np.asarray(f).mean()) / 20)) for f in frames]


def test_only_nano_continues_a_clip():
    assert {f.name for f in vf._FAMILIES if f.supports_video_continuation} == {"cosmos3-nano"}


@pytest.mark.parametrize(
    "name, kwargs, error, fragment",
    [
        ("cosmos3-nano", dict(has_video = True), None, None),
        ("cosmos3-nano", dict(has_video = True, keep = "first", num_frames = 9), None, None),
        ("cosmos3-nano", dict(has_video = False), None, None),
        ("cosmos3-edge", dict(has_video = False), None, None),
        ("cosmos3-edge", dict(has_video = True), ValueError, "takes no input video"),
        ("wan2.2-ti2v-5b", dict(has_video = True), ValueError, "takes no input video"),
        ("cosmos3-nano", dict(has_video = False, keep = "last"), ValueError, "needs a"),
        ("cosmos3-nano", dict(has_video = True, keep = "middle"), ValueError, "'last' or 'first'"),
        ("cosmos3-nano", dict(has_video = True, has_keyframes = True), ValueError, "start frame"),
        ("cosmos3-nano", dict(has_video = True, has_references = True), ValueError, "references"),
        ("cosmos3-nano", dict(has_video = True, num_frames = 5), vf.VideoShapeError, "more than 5"),
    ],
)
def test_continuation_rules(name, kwargs, error, fragment):
    if error is None:
        vf.validate_video_continuation(_fam(name), **kwargs)
        return
    with pytest.raises(error, match = fragment):
        vf.validate_video_continuation(_fam(name), **kwargs)


@pytest.mark.parametrize(
    "count, source_fps, fps, keep, expected",
    [
        (12, 24, 24, "last", [7, 8, 9, 10, 11]),
        (12, 24, 24, "first", [0, 1, 2, 3, 4]),
        # Resampled onto the output clock: 48 fps source at 24 fps keeps every other frame.
        (12, 48, 24, "last", [2, 4, 6, 8, 10]),
        (12, 12, 24, "first", [0, 0, 1, 1, 2]),
        (5, 24, 24, "last", [0, 1, 2, 3, 4]),
    ],
)
def test_the_clip_keeps_five_frames_from_the_chosen_end(count, source_fps, fps, keep, expected):
    frames = vc3.decode_continuation_clip(_clip(count, fps = source_fps), keep = keep, fps = fps, count = 5)
    assert _indexes(frames) == expected
    assert all(f.mode == "RGB" and f.size == (208, 120) for f in frames)


def _vfr_clip(stamps_ms, size = (208, 120)):
    """An mp4 like _clip, but frame i is shown at stamps_ms[i]."""
    av = pytest.importorskip("av")
    import io

    import numpy as np

    for codec in ("libx264", "mpeg4"):
        buf = io.BytesIO()
        try:
            with av.open(buf, "w", format = "mp4") as container:
                stream = container.add_stream(codec, rate = 1000)
                stream.width, stream.height = size
                stream.pix_fmt = "yuv420p"
                if codec == "libx264":
                    stream.options = {"qp": "0"}
                for i, ms in enumerate(stamps_ms):
                    pixels = np.full((size[1], size[0], 3), (20 * i) % 256, np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format = "rgb24")
                    frame.pts = ms
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
        except av.error.FFmpegError:
            continue
        return buf.getvalue()
    pytest.skip("PyAV has no mp4 video encoder")


def test_a_variable_frame_rate_clip_is_resampled_by_timestamp():
    # 50 fps for 6 frames, then 8 fps: index-based picking at the average rate would give [0, 0, 1, 1, 2].
    clip = _vfr_clip([0, 20, 40, 60, 80, 100, 225, 350, 475, 600, 725, 850])
    frames = vc3.decode_continuation_clip(clip, keep = "first", fps = 24, count = 5)
    assert _indexes(frames) == [0, 2, 4, 5, 5]


def test_a_long_timestamp_gap_is_refused_even_when_the_rate_hides_it(monkeypatch):
    pytest.importorskip("av")
    from core.inference import video_minimax_h3

    real_open = video_minimax_h3._open_reference_media

    class _Stream:
        def __init__(self, stream):
            self._stream = stream
            self.average_rate = 1000  # reported far above the timestamped rate
            self.guessed_rate = None

    class _Container:
        def __init__(self, container):
            self._container = container
            self.streams = types.SimpleNamespace(video = [_Stream(container.streams.video[0])])

        def demux(self, stream):
            return self._container.demux(stream._stream)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._container.__exit__(*exc)

    monkeypatch.setattr(
        video_minimax_h3,
        "_open_reference_media",
        lambda av_mod, blob: _Container(real_open(av_mod, blob)),
    )
    monkeypatch.setattr(vc3, "CONTINUATION_MAX_SECONDS", 0.5)
    clip = _vfr_clip([0, 20, 40, 60, 80, 900])
    with pytest.raises(ValueError, match = "longer than 0.5 seconds"):
        vc3.decode_continuation_clip(clip, keep = "first", fps = 24, count = 5)
    vc3.decode_continuation_clip(_vfr_clip([0, 20, 40, 60, 80, 400]), keep = "first", fps = 24, count = 5)


def test_short_long_and_unreadable_clips_are_refused(monkeypatch):
    with pytest.raises(
        ValueError,
        match = r"^This clip has 4 frames at 24 fps, and continuing it needs at least 5\. Use a longer clip\.$",
    ):
        vc3.decode_continuation_clip(_clip(4), keep = "last", fps = 24, count = 5)
    monkeypatch.setattr(vc3, "CONTINUATION_MAX_SECONDS", 0.5)
    vc3.decode_continuation_clip(_clip(12), keep = "last", fps = 24, count = 5)
    for keep in ("last", "first"):
        with pytest.raises(ValueError, match = "longer than 0.5 seconds"):
            vc3.decode_continuation_clip(_clip(13), keep = keep, fps = 24, count = 5)
    monkeypatch.setattr(vc3, "CONTINUATION_MAX_SIDE", 200)
    with pytest.raises(ValueError, match = "208x120"):
        vc3.decode_continuation_clip(_clip(6), keep = "first", fps = 24, count = 5)
    with pytest.raises(ValueError, match = "could not be"):
        vc3.decode_continuation_clip(b"not a video", keep = "last", fps = 24, count = 5)


@pytest.mark.parametrize("rotation, size", [(90, (120, 208)), (-90, (120, 208)), (180, (208, 120))])
def test_a_phone_clip_is_upright_as_a_player_shows_it(tmp_path, rotation, size):
    # Phones store portrait clips landscape with a display rotation; ffmpeg's autorotate is the reference.
    import shutil
    import subprocess

    import numpy as np
    from PIL import Image

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs the ffmpeg CLI to tag a display rotation")
    plain, rotated, ref = tmp_path / "plain.mp4", tmp_path / "rot.mp4", tmp_path / "ref.png"
    av = pytest.importorskip("av")
    with av.open(str(plain), "w", format = "mp4") as container:
        stream = container.add_stream("mpeg4", rate = 24)
        stream.width, stream.height = 208, 120
        stream.pix_fmt = "yuv420p"
        pixels = np.zeros((120, 208, 3), np.uint8)
        pixels[:40, :64] = 255
        for _ in range(6):
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format = "rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    run = lambda *a: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *a], check = True)
    run("-display_rotation", str(rotation), "-i", str(plain), "-c", "copy", str(rotated))
    run("-i", str(rotated), "-frames:v", "1", str(ref))
    frames = vc3.decode_continuation_clip(rotated.read_bytes(), keep = "first", fps = 24, count = 5)
    assert frames[0].size == size
    want = np.asarray(Image.open(ref).convert("RGB"), np.int16)
    assert np.abs(np.asarray(frames[0], np.int16) - want).mean() < 8


def test_frames_are_cropped_to_the_canvas_aspect_only_when_it_differs():
    from PIL import Image

    same = [Image.new("RGB", (1664, 960))]
    assert vc3.fit_continuation_frames(same, 832, 480)[0] is same[0]
    wide = [Image.new("RGB", (1280, 720))]
    assert vc3.fit_continuation_frames(wide, 832, 480)[0].size == (1248, 720)
    tall = [Image.new("RGB", (720, 720))]
    assert vc3.fit_continuation_frames(tall, 832, 480)[0].size == (720, 415)


def test_status_offers_continuation_on_nano_only(cosmos3_runtime):
    assert VideoBackend().status()["supports_video_continuation"] is False
    for repo, offered in ((NANO, True), (EDGE, False)):
        assert _loaded(repo)[1]["supports_video_continuation"] is offered


@pytest.mark.parametrize(
    "keep, size, canvas, expected",
    [
        (None, None, (832, 480), [7, 8, 9, 10, 11]),
        ("first", None, (832, 480), [0, 1, 2, 3, 4]),
        ("last", (1280, 720), (1280, 720), [7, 8, 9, 10, 11]),
    ],
)
def test_nano_passes_the_kept_frames_to_the_pipeline(cosmos3_runtime, keep, size, canvas, expected):
    backend, _status = _loaded(NANO)
    pipe = backend._state.pipe
    request = {"continuation_video": _clip_url(12), "num_frames": 33, "steps": 2, "seed": 0}
    if keep:
        request["continuation_keep"] = keep
    if size:
        request["width"], request["height"] = size
    result = backend.generate(prompt = "the robot keeps walking", **request)
    passed = pipe.passed
    assert passed["condition_video_keep"] == (keep or "last") and "image" not in passed
    assert _indexes(passed["video"]) == expected
    # 208x120 is the 832x480 aspect; at 1280x720 it is centre-cropped to 16:9 and the pipeline resizes it.
    assert {f.size for f in passed["video"]} == {(208, 120) if canvas == (832, 480) else (208, 117)}
    assert (passed["width"], passed["height"], passed["num_frames"]) == (*canvas, 33)
    assert result["conditioning"] == "v2v"
    backend.generate(prompt = "p", steps = 1)
    assert not {"video", "condition_video_keep"} & set(pipe.passed)


@pytest.mark.parametrize(
    "axis, canvas", [({"width": 832}, (832, 720)), ({"height": 480}, (1280, 480))]
)
def test_one_supplied_axis_is_kept_rather_than_matched_to_the_clip(cosmos3_runtime, axis, canvas):
    backend, _status = _loaded(NANO)
    clip = _clip_url(12, size = (120, 208))
    backend.generate(prompt = "p", steps = 1, num_frames = 9, continuation_video = clip, **axis)
    passed = backend._state.pipe.passed
    assert (passed["width"], passed["height"]) == canvas


def test_begin_generate_resolves_the_clip_before_reserving(cosmos3_runtime):
    backend, _status = _loaded(NANO)
    with pytest.raises(vf.VideoShapeError, match = "more than 5"):
        backend.begin_generate(prompt = "p", continuation_video = _clip_url(12), num_frames = 5)
    with pytest.raises(ValueError, match = "has 3"):
        backend.begin_generate(prompt = "p", continuation_video = _clip_url(3))
    with pytest.raises(ValueError, match = "start frame"):
        backend.begin_generate(
            prompt = "p", continuation_video = _clip_url(12), first_frame = _data_url(64, 64)
        )
    assert backend._state.pipe.passed is None and backend.generate_progress()["active"] is False


def test_edge_refuses_a_clip_without_rendering(cosmos3_runtime):
    backend, _status = _loaded(EDGE)
    for call in (backend.begin_generate, backend.generate):
        with pytest.raises(ValueError, match = "takes no input video"):
            call(prompt = "p", steps = 2, continuation_video = _clip_url(12))
    assert backend._state.pipe.passed is None and backend.generate_progress()["active"] is False


def test_the_request_model_keeps_continuation_apart_from_keyframes_and_references():
    from pydantic import ValidationError

    from models.inference import VideoGenerateRequest

    ok = VideoGenerateRequest(prompt = "p", continuation_video = "data:,x", continuation_keep = "first")
    assert ok.continuation_keep == "first"
    for extra, fragment in (
        ({"continuation_keep": "last"}, "needs a continuation_video"),
        ({"continuation_video": "x", "first_frame": "x"}, "cannot be combined"),
        ({"continuation_video": "x", "reference_images": ["x"]}, "cannot be combined"),
        ({"continuation_video": "x", "continuation_keep": "middle"}, "last"),
    ):
        with pytest.raises(ValidationError, match = fragment):
            VideoGenerateRequest(prompt = "p", **extra)


# --- NVIDIA ModelOpt FP8 builds (nvidia/Cosmos3-Nano-FP8, nvidia/Cosmos3-Edge-FP8) ------------------------------


@pytest.mark.parametrize("repo, family", [(NANO_FP8, "cosmos3-nano"), (EDGE_FP8, "cosmos3-edge")])
def test_the_fp8_builds_validate_as_their_family(cosmos3_runtime, monkeypatch, repo, family):
    _set_guardrail(monkeypatch, "default")
    assert VideoBackend().validate_load_request(repo, model_kind = "pipeline").name == family


@pytest.mark.parametrize("repo", [NANO_FP8, EDGE_FP8])
def test_the_fp8_builds_share_their_familys_pipeline_and_scheduler(repo):
    sibling = {NANO_FP8: NANO, EDGE_FP8: EDGE}[repo]
    assert _ckpt(repo)["scheduler_config"] == _ckpt(sibling)["scheduler_config"]
    assert _ckpt(repo)["model_index"]["transformer"] == _ckpt(sibling)["model_index"]["transformer"]
    arch = dict(_ckpt(repo)["transformer_config"])
    assert arch.pop("quantization_config")["quant_algo"] == "FP8"
    base = {k: v for k, v in _ckpt(sibling)["transformer_config"].items() if not k.startswith("_")}
    assert base and {k: arch.get(k) for k in base} == base
    files = _planned_files(repo)
    assert any(n.startswith("transformer/") and n.endswith(".safetensors") for n in files)
    assert not any(n.endswith(".pth") for n in files)


def _modelopt_fake(monkeypatch, runtime):
    from core.inference import diffusion_modelopt_fp8 as mo

    calls: list = []
    scan = mo.ModelOptFp8Scan(
        folder = "x", layers = {"layers.0.self_attn.to_q": (64, 64)}, fp8_bytes = 10**9, dense_bytes = 10**8
    )

    def _load(transformer_cls, path, **kwargs):
        calls.append({"path": str(path), **kwargs})
        dit = _FakeWanDiT()
        kept = 0 if kwargs["runtime"] == mo.RUNTIME_DEQUANT else 504
        setattr(
            dit,
            mo.MODELOPT_ATTR,
            {"runtime": kwargs["runtime"], "fp8": kept, "dequantized": 504 - kept, "layers": 504},
        )
        return dit

    def _scan(path):
        scan.folder = str(Path(str(path)) / "transformer")
        return scan

    monkeypatch.setattr(mo, "scan_modelopt_fp8", _scan)
    monkeypatch.setattr(mo, "load_modelopt_fp8_transformer", _load)
    monkeypatch.setattr(
        mo,
        "modelopt_runtime",
        lambda target, **kw: runtime if kw.get("keep", True) else mo.RUNTIME_DEQUANT,
    )
    return calls


@pytest.mark.parametrize("runtime, kept", [("static", True), ("stored", True), ("dequant", False)])
@pytest.mark.parametrize("repo", [NANO_FP8, EDGE_FP8])
def test_an_fp8_build_loads_its_transformer_through_the_modelopt_loader(
    cosmos3_runtime, monkeypatch, tmp_path, repo, runtime, kept
):
    calls = _modelopt_fake(monkeypatch, runtime)
    root = _write_planned_tree(tmp_path / repo.partition("/")[2], repo)
    backend = VideoBackend()
    status = backend.load_pipeline(str(root), model_kind = "pipeline")
    (call,) = calls
    assert call["path"] == str(root / "transformer") and call["runtime"] == runtime
    (load,) = _FakeCosmos3Pipeline.loads
    # the pipeline gets the ModelOpt-built transformer; its other components are the repo's own
    assert load["transformer"] is backend._state.pipe.transformer
    assert load["source"] == str(root) and load["sound_tokenizer"] is None
    assert status["family"] == {NANO_FP8: "cosmos3-nano", EDGE_FP8: "cosmos3-edge"}[repo]
    resolved = status["resolved"]["transformer_quant"]
    if kept:
        assert resolved["value"] == "fp8", resolved
        assert "NVIDIA ModelOpt FP8 checkpoint" in str(resolved), resolved
    else:
        assert resolved["value"] != "fp8", resolved


@pytest.mark.parametrize("runtime", ["static", "stored", "dequant"])
def test_a_lora_load_of_an_fp8_build_dequantizes_and_prices_the_bf16_dit(
    cosmos3_runtime, monkeypatch, tmp_path, runtime
):
    """Adapters bake into dense float weights, so a LoRA load uses the bf16 DiT."""
    from core.inference import video_lora

    calls = _modelopt_fake(monkeypatch, runtime)
    priced: list = []
    planned = video_mod._modelopt_planned_gb
    monkeypatch.setattr(
        video_mod,
        "_modelopt_planned_gb",
        lambda *a, **k: priced.append(k["keep"]) or planned(*a, **k),
    )
    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **k: tuple((i, f"/x/{i}.safetensors", w) for i, w in specs),
    )
    baked: list = []

    def _bake(pipe, specs, lora_specs, **k):
        baked.append((pipe.transformer, specs))
        return 1

    monkeypatch.setattr(VideoBackend, "_bake_video_loras", staticmethod(_bake))
    root = _write_planned_tree(tmp_path / "Cosmos3-Edge-FP8", EDGE_FP8)
    backend = VideoBackend()
    backend.load_pipeline(
        str(root), model_kind = "pipeline", loras = [{"id": "my/lora", "weight": 1.0}]
    )
    assert [c["runtime"] for c in calls] == ["dequant"] and priced == [False]
    ((dit, specs),) = baked
    assert dit is backend._state.pipe.transformer and [s[0] for s in specs] == ["my/lora"]


def test_a_pinned_bf16_dit_dequantizes_the_fp8_build(cosmos3_runtime, monkeypatch, tmp_path):
    calls = _modelopt_fake(monkeypatch, "static")
    root = _write_planned_tree(tmp_path / "Cosmos3-Edge-FP8", EDGE_FP8)
    VideoBackend().load_pipeline(str(root), model_kind = "pipeline", transformer_quant = "off")
    assert [c["runtime"] for c in calls] == ["dequant"]


def test_the_bf16_siblings_never_reach_the_modelopt_loader(cosmos3_runtime, monkeypatch, tmp_path):
    from core.inference import diffusion_modelopt_fp8 as mo

    loads: list = []
    monkeypatch.setattr(mo, "load_modelopt_fp8_transformer", lambda *a, **k: loads.append(k))
    for repo in (NANO, EDGE):
        root = _write_planned_tree(tmp_path / repo.partition("/")[2], repo)
        VideoBackend().load_pipeline(str(root), model_kind = "pipeline")
    assert loads == []
    assert all("transformer" not in load for load in _FakeCosmos3Pipeline.loads)


def test_the_planner_prices_the_fp8_dit_at_the_bytes_the_runtime_keeps(monkeypatch):
    from core.inference import diffusion_modelopt_fp8 as mo

    scan = mo.ModelOptFp8Scan(folder = "x", fp8_bytes = 13_892_000_000, dense_bytes = 2_564_000_000)
    fam = vf.detect_video_family(NANO_FP8)
    for runtime, gb in (("static", 16.456), ("stored", 16.456), ("dequant", 30.348)):
        monkeypatch.setattr(mo, "modelopt_runtime", lambda target, _r = runtime, **kw: _r)
        assert video_mod._modelopt_planned_gb(
            scan, fam, NANO_FP8, None, keep = True
        ) == pytest.approx(gb)
