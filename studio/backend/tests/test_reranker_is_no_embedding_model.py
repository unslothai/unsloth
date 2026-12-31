# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A reranker has the tags of an embedding model; a run as one would save it without its scoring head."""

import json
from types import SimpleNamespace

import huggingface_hub
import pytest
from fastapi import HTTPException

import routes.training as tr
from models import TrainingStartRequest


def _request(model_name, is_embedding = True):
    return TrainingStartRequest(
        model_name = model_name,
        training_type = "Full Finetuning",
        format_type = "auto",
        is_embedding = is_embedding,
    )


def _repo(
    monkeypatch,
    task,
    architecture,
    files = (),
):
    calls = []

    def model_info(repo_id, **kwargs):
        calls.append(repo_id)
        return SimpleNamespace(
            pipeline_tag = task,
            tags = ["sentence-transformers"],
            config = {"architectures": [architecture]} if architecture else None,
            siblings = [
                SimpleNamespace(rfilename = name)
                for name in ("config.json", "model.safetensors", *files)
            ],
            gated = False,
        )

    monkeypatch.setattr(huggingface_hub, "model_info", model_info)
    monkeypatch.setattr(tr, "hf_env_offline", lambda: False)
    monkeypatch.setattr(tr, "_hub_unreachable", lambda: False)
    monkeypatch.setattr(tr, "cached_read_refused", lambda *a, **kw: False)
    return calls


def _refused(request):
    with pytest.raises(HTTPException) as error:
        tr._reject_untrainable_model_request(request)
    assert error.value.status_code == 400
    assert error.value.detail["code"] == "training_reranker_unsupported"


@pytest.mark.parametrize(
    "task, architecture, files",
    [
        ("text-ranking", "BertForSequenceClassification", ()),
        ("text-ranking", "Qwen3ForCausalLM", ("modules.json",)),
        ("text-ranking", None, ()),
        ("feature-extraction", "XLMRobertaForSequenceClassification", ()),
        ("text-classification", "JinaVLForRanking", ("modules.json",)),
        ("text-classification", "GemmaForCausalLM", ()),
    ],
)
def test_a_hub_reranker_is_refused_with_the_one_request_of_the_check(
    monkeypatch, task, architecture, files
):
    calls = _repo(monkeypatch, task, architecture, files)
    _refused(_request("org/reranker"))
    assert calls == ["org/reranker"]


@pytest.mark.parametrize(
    "task, architecture, files",
    [
        ("sentence-similarity", "BertModel", ("modules.json",)),
        ("feature-extraction", "Qwen3ForCausalLM", ("modules.json",)),
        ("sentence-similarity", "BertForSequenceClassification", ("modules.json",)),
        ("sentence-similarity", "XLMRobertaModel", ()),
        ("text-classification", "MPNetModel", ("modules.json",)),
        (None, None, ()),
    ],
)
def test_a_hub_embedding_model_still_starts(monkeypatch, task, architecture, files):
    _repo(monkeypatch, task, architecture, files)
    tr._reject_untrainable_model_request(_request("org/encoder"))


def test_a_classifier_that_is_not_trained_as_embedding_model_is_left_alone(monkeypatch):
    _repo(monkeypatch, "text-classification", "LlamaForSequenceClassification")
    tr._reject_untrainable_model_request(_request("org/reward", is_embedding = False))


@pytest.mark.parametrize(
    "architecture, kind, modules, refused",
    [
        ("BertForSequenceClassification", None, False, True),
        ("Qwen3ForCausalLM", "CrossEncoder", True, True),
        ("BertModel", None, True, False),
        ("Qwen3ForCausalLM", "SentenceTransformer", True, False),
        ("BertForSequenceClassification", "SentenceTransformer", True, False),
    ],
)
def test_a_model_on_disk_is_checked_by_its_own_files(
    tmp_path, architecture, kind, modules, refused
):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    if kind:
        (tmp_path / "config_sentence_transformers.json").write_text(
            json.dumps({"model_type": kind})
        )
    if modules:
        (tmp_path / "modules.json").write_text("[]")

    if refused:
        _refused(_request(str(tmp_path)))
    else:
        tr._reject_untrainable_model_request(_request(str(tmp_path)))
    tr._reject_untrainable_model_request(_request(str(tmp_path), is_embedding = False))


@pytest.mark.parametrize("pinned", [False, True])
def test_a_run_of_an_older_release_on_a_reranker_still_resumes(monkeypatch, tmp_path, pinned):
    from hub.utils import hf_cache_state

    _repo(monkeypatch, "text-ranking", "BertForSequenceClassification")
    monkeypatch.setattr(
        hf_cache_state,
        "latest_snapshot_from_cache_path",
        lambda *a, **kw: str(tmp_path) if pinned else None,
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["BertForSequenceClassification"]})
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    request = _request("org/reranker")
    request.model_snapshot_path = str(tmp_path)
    _refused(request)
    request.resume_from_checkpoint = str(tmp_path)
    tr._reject_untrainable_model_request(request)
