# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

from unsloth.models import loader_utils as L

REPO, COMMIT = "user/lora", "a" * 40
WHOLE = ("tokenizer_config.json", "tokenizer.json")


@pytest.fixture(params = ["online", "offline"])
def resolve(request, tmp_path, monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising = False)
    online = request.param == "online"
    monkeypatch.setattr(L, "_env_says_offline", lambda: not online)
    monkeypatch.setattr(L, "transformers_version", L.Version("5.0.0"))

    def run(
        files,
        require_processor = False,
        revision = None,
        kwargs = None,
        fast_inference = False,
        trust_remote_code = False,
    ):
        files = ("adapter_config.json", "adapter_model.safetensors", *files)
        listing = SimpleNamespace(siblings = [SimpleNamespace(rfilename = name) for name in files])
        monkeypatch.setattr(L, "_load_model_info", lambda *args: listing)
        repo = tmp_path / "models--user--lora"
        snapshot = repo / "snapshots" / COMMIT
        snapshot.mkdir(parents = True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(COMMIT)
        for name in files:
            (snapshot / name).parent.mkdir(exist_ok = True)
            (snapshot / name).write_text("{}")
        hub = dict(
            token = None,
            revision = revision,
            cache_dir = str(tmp_path),
            trust_remote_code = trust_remote_code,
        )
        name = L._resolve_checkpoint_tokenizer_name(
            REPO, {} if kwargs is None else kwargs, require_processor, hub, fast_inference
        )
        return "adapter" if name == (REPO if online else str(snapshot)) else name

    return run


@pytest.mark.parametrize(
    "vocab",
    [
        ["tokenizer.json"],
        ["tokenizer.model"],
        ["vocab.json", "merges.txt"],
        ["vocab.txt"],
        ["spiece.model"],
    ],
)
def test_a_hub_adapter_keeps_the_tokenizer_it_was_pushed_with(resolve, vocab):
    assert resolve(["tokenizer_config.json", *vocab]) == "adapter"


@pytest.mark.parametrize(
    "files",
    [
        (),
        ("tokenizer_config.json",),
        ("tokenizer.json",),
        ("tokenizer_config.json", "vocab.json"),
        ("checkpoint-10/tokenizer_config.json", "checkpoint-10/tokenizer.json"),
    ],
)
def test_a_hub_adapter_without_a_whole_tokenizer_uses_the_base(resolve, files):
    assert resolve(files) is None


def test_a_vision_adapter_also_needs_its_processor(resolve):
    assert resolve(WHOLE, require_processor = True) is None


def test_a_vision_adapter_with_a_processor_keeps_it(resolve):
    assert resolve((*WHOLE, "processor_config.json"), require_processor = True) == "adapter"


def test_fast_inference_keeps_the_engine_tokenizer(resolve):
    assert resolve(WHOLE, fast_inference = True) is None


def test_speech_without_architectures_needs_a_processor(resolve):
    from transformers import AutoModelForCTC, Wav2Vec2Config
    from unsloth.models.loader import _checkpoint_needs_processor

    needs = _checkpoint_needs_processor(Wav2Vec2Config(), AutoModelForCTC, False)
    assert resolve(WHOLE, require_processor = needs) is None


def test_text_classifier_keeps_the_tokenizer(resolve):
    from transformers import AutoModelForSequenceClassification, BartConfig
    from unsloth.models.loader import _checkpoint_needs_processor

    config = BartConfig(architectures = ["BartForConditionalGeneration"])
    needs = _checkpoint_needs_processor(config, AutoModelForSequenceClassification, True)
    assert resolve(WHOLE, require_processor = needs) == "adapter"


def test_seamless_text_and_speech_use_different_files(tmp_path):
    from transformers import AutoModelForSeq2SeqLM, AutoModelForSpeechSeq2Seq, SeamlessM4TConfig
    from unsloth.models.loader import _checkpoint_needs_processor

    for name in WHOLE:
        (tmp_path / name).write_text("{}")
    config = SeamlessM4TConfig()
    for task, expected in (
        (AutoModelForSeq2SeqLM, str(tmp_path)),
        (AutoModelForSpeechSeq2Seq, None),
    ):
        needs = _checkpoint_needs_processor(config, task, False)
        assert L._resolve_checkpoint_tokenizer_name(str(tmp_path), {}, needs) == expected


def test_an_explicit_tokenizer_name_wins(resolve):
    kwargs = {"tokenizer_name": "base/repo"}
    assert resolve(WHOLE, kwargs = kwargs) == "base/repo"
    assert not kwargs


@pytest.mark.parametrize("trusted, readable", [(False, True), (False, False), (True, True)])
def test_transformers_4_uses_the_base_for_a_tokenizer_it_cannot_read(
    resolve, monkeypatch, trusted, readable
):
    import transformers

    seen = []

    def load(*args, **kwargs):
        seen.append(kwargs["trust_remote_code"])
        if not readable:
            raise ValueError("Tokenizer class TokenizersBackend does not exist")

    monkeypatch.setattr(L, "transformers_version", L.Version("4.57.6"))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load)
    assert resolve(WHOLE, trust_remote_code = trusted) == ("adapter" if readable else None)
    assert seen == [trusted]


def test_truncated_siblings_use_the_root_tree(monkeypatch):
    from huggingface_hub.hf_api import HfApi, RepoFile

    def tree(self, repo_id, *, revision, token):
        assert (repo_id, revision, token) == (REPO, COMMIT, False)
        return [RepoFile(path = name, size = 1, oid = COMMIT) for name in WHOLE]

    monkeypatch.setattr(L, "transformers_version", L.Version("5"))
    monkeypatch.setattr(L, "_env_says_offline", lambda: False)
    partial = SimpleNamespace(siblings = [SimpleNamespace(rfilename = "adapter_config.json")])
    monkeypatch.setattr(L, "_LISTING_TRUST_LIMIT", 1)
    monkeypatch.setattr(L, "_load_model_info", lambda *args: partial)
    monkeypatch.setattr(HfApi, "list_repo_tree", tree)
    assert L._hub_adapter_tokenizer_name(REPO, revision = COMMIT, token = False) == REPO


def test_an_offline_load_follows_the_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "transformers_version", L.Version("5.0.0"))
    hub = dict(cache_dir = str(tmp_path), local_files_only = True)
    for commit in ("b" * 40, "c" * 40):
        snapshot = tmp_path / "models--user--lora" / "snapshots" / commit
        snapshot.mkdir(parents = True)
    for name in WHOLE:
        (snapshot / name).write_text("{}")
    found = [
        L._resolve_checkpoint_tokenizer_name(REPO, {}, False, dict(hub, revision = commit))
        for commit in ("b" * 40, "c" * 40)
    ]
    assert found == [None, str(snapshot)]


@pytest.mark.parametrize("cached", [False, True])
def test_a_failed_listing_falls_back_to_the_cache(tmp_path, monkeypatch, cached):
    def refuse(*args):
        raise ConnectionError("429")

    monkeypatch.setattr(L, "_load_model_info", refuse)
    monkeypatch.setattr(L, "_env_says_offline", lambda: False)
    monkeypatch.setattr(L, "transformers_version", L.Version("5.0.0"))
    snapshot = tmp_path / "models--user--lora" / "snapshots" / COMMIT
    if cached:
        snapshot.mkdir(parents = True)
        for name in WHOLE:
            (snapshot / name).write_text("{}")
    hub = dict(cache_dir = str(tmp_path), revision = COMMIT)
    assert L._resolve_checkpoint_tokenizer_name(REPO, {}, False, hub) == (
        str(snapshot) if cached else None
    )
