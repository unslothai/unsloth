# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import unsloth
from unsloth.models import loader_utils

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.xdist_group("test_model_load_hub_requests"),
    pytest.mark.skipif(
        getattr(unsloth, "_IS_MLX", False), reason = "the MLX loader reads models its own way"
    ),
]
older_transformers = loader_utils._hub_resolve_revision is None  # < 5.18


@pytest.fixture(scope = "module")
def loads():
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_model_hub_requests_worker.py")],
        env = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    return json.loads(found[-1].removeprefix("RESULT "))["FastLanguageModel"]


@pytest.mark.parametrize("name", ["again", "main after branch", "gated"])
def test_a_cached_model_costs_one_request(loads, name):
    assert loads[name]["requests"] == ["GET /api/models/org/model"]


def test_trust_remote_code_alone_does_not_bring_the_questions_back(loads):
    asked = loads["trusted, no code"]["requests"]
    # Later transformers 5 versions ask for this file in each trusted load.
    assert [r for r in asked if not r.endswith("/custom_generate/generate.py")] == [
        "GET /api/models/org/model"
    ]
    assert len(asked) <= 2, asked


@pytest.mark.parametrize("name", ["cold", "changed", "cache_dir", "cache_dir changed"])
def test_a_new_commit_costs_one_question_and_one_listing(loads, name):
    questions = [r for r in loads[name]["requests"] if "/api/" in r]
    by_ref = {r.rsplit("/", 1)[1] for r in loads[name]["requests"] if "/resolve/main/" in r}
    allowed = {"hf_quant_config.json"}  # NVIDIA's own file, asked once per commit
    if older_transformers:
        # The first file read into a cache folder goes by the branch, which records the commit there.
        assert len(questions) <= 3, questions
        allowed |= {"config.json", "modules.json"}
    else:
        assert len(questions) == 2 and "/tree/" in questions[1], questions
    assert by_ref <= allowed, loads[name]


@pytest.mark.skipif(not older_transformers, reason = "transformers >= 5.18 reads the new commit only")
def test_older_transformers_falls_back_to_the_cached_commit_when_access_was_withdrawn(loads):
    assert loads["gated since, newer commit"].get("value") == 6.0, loads[
        "gated since, newer commit"
    ]


@pytest.mark.skipif(not older_transformers, reason = "transformers >= 5.18 resolves by itself")
def test_older_transformers_still_warns_about_new_repo_code(loads):
    seen = {name: loads[name]["new code"] for name in ("remote code", "remote code changed")}
    assert seen == {"remote code": True, "remote code changed": True}
    assert not loads["remote code again"]["new code"]


@pytest.mark.parametrize(
    "name, value",
    [
        ("cold", 1.0),
        ("again", 1.0),
        ("changed", 2.0),
        ("old commit", 1.0),
        ("branch", 3.0),
        ("branch again", 3.0),
        ("main after branch", 2.0),
        ("cache_dir", 1.0),
        ("cache_dir changed", 2.0),
        ("cache_dir local_files_only", 2.0),
        ("local_files_only", 2.0),
        ("offline", 2.0),
        ("no api", 2.0),
        ("private", 5.0),
        ("private again", 5.0),
        ("gated", 2.0),
        ("trusted, no code", 2.0),
    ],
)
def test_weights_and_tokenizer_come_from_the_right_commit(loads, name, value):
    assert loads[name].get("value") == value, loads[name]
    assert loads[name]["template"] == f"template {value}"
    assert loads[name]["ids"] == [1, 5, 99999, 0]


def test_repo_code_comes_from_the_commit_of_its_weights(loads):
    for name, value in (
        ("remote code", 9.0),
        ("remote code again", 9.0),
        ("remote code changed", 10.0),
    ):
        assert (loads[name].get("code"), loads[name].get("value")) == (value, value), loads[name]


@pytest.mark.parametrize("name", ["more templates", "more templates again", "1000 files"])
def test_more_chat_templates_are_found(loads, name):
    # A list of over 1000 files may be cut short: "not in it" is then no answer.
    assert loads[name]["template"]["tools"] == "tools", loads[name]


def test_offline_loads_ask_nothing(loads):
    for name in ("local_files_only", "cache_dir local_files_only", "offline"):
        assert loads[name]["requests"] == []


def test_errors_are_the_repos_own(loads):
    assert "hf_owner" not in loads["private, other token"]["tokens"]
    for name in ("private, other token", "deleted"):
        # The second one: transformers 4.
        texts = ("is not a valid model identifier", "Repository Not Found")
        assert any(text in loads[name]["error"] for text in texts), loads[name]
    for name in ("unknown revision", "gated, not cached", "never existed"):
        assert "Both AutoConfig and PeftConfig loading failed" in loads[name]["error"]
    assert "gated repo" in loads["gated, not cached"]["error"]


class _Api:
    endpoint, token = "http://hub", None

    def __init__(self, files = ("config.json",)):
        self.asked, self.files = [], files

    def model_info(
        self,
        repo_id,
        revision = None,
        token = None,
    ):
        self.asked.append((repo_id, revision, token))
        if len(self.asked) == 1:
            raise RuntimeError("busy")
        siblings = [SimpleNamespace(rfilename = name) for name in self.files]
        return SimpleNamespace(sha = "a" * 40, siblings = siblings)


@pytest.fixture
def online(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(loader_utils, "_env_says_offline", lambda: False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_saved")


def test_an_answer_is_for_one_token_and_ref_and_an_error_is_not_kept(online):
    api = _Api()

    def load():
        def ask(**where):
            return loader_utils._load_model_info("org/model", api = api, **where)

        with pytest.raises(RuntimeError):
            ask()
        first = ask()
        assert ask(revision = "main") is ask(token = "hf_saved") is ask(revision = "a" * 40) is first
        assert len(api.asked) == 2
        for other in ({"token": "hf_other"}, {"token": False}, {"revision": "dev"}):
            count = len(api.asked)
            assert loader_utils._load_repo_files("org/model", api = api, **other) is None
            ask(**other)
            assert len(api.asked) == count + 1

    loader_utils._load_probe_memo_scope(load)()
    count = len(api.asked)
    loader_utils._load_model_info("org/model", api = api)
    loader_utils._load_model_info("org/model", api = api)
    assert len(api.asked) == count + 2, "outside a load nothing is kept"


@pytest.mark.parametrize("count, known", [(0, False), (999, True), (1000, False)])
def test_only_a_whole_file_list_answers(online, count, known):
    api = _Api([f"{i}.txt" for i in range(count)])
    api.asked.append("answer the first question")

    def load():
        loader_utils._load_model_info("org/model", api = api)
        return loader_utils._load_repo_files("org/model", api = api)

    files = loader_utils._load_probe_memo_scope(load)()
    assert (files is not None) == known
