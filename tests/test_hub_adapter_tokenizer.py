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
            REPO, {} if kwargs is None else kwargs, require_processor, hub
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


def _tokenizer(path, tokens):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(tokens - 1)} | {"<unk>": tokens - 1}
    core = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>").save_pretrained(path)


@pytest.fixture
def for_vllm(tmp_path, monkeypatch):
    from transformers import LlamaConfig, LlavaConfig
    from unsloth_zoo import vllm_utils

    def run(
        tokens = 32,
        from_hub = True,
        old_zoo = False,
        **kwargs,
    ):
        if old_zoo:
            monkeypatch.setattr(vllm_utils, "load_vllm", lambda model_name: None)
        else:
            monkeypatch.setattr(
                vllm_utils, "load_vllm", lambda model_name, tokenizer_path = None: None
            )
        repo = tmp_path / "models--user--lora"
        folder = repo / "snapshots" / COMMIT
        folder.mkdir(parents = True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(COMMIT)
        (folder / "adapter_config.json").write_text("{}")
        _tokenizer(str(folder), tokens)
        hub = dict(token = None, revision = None, cache_dir = str(tmp_path), local_files_only = True)
        config = LlavaConfig(text_config = LlamaConfig(vocab_size = 32))
        name = L._resolve_checkpoint_tokenizer_name(
            REPO if from_hub else str(folder),
            kwargs,
            False,
            hub if from_hub else None,
            True,
            True,
            config,
        )
        return name, kwargs, str(folder)

    return run


@pytest.mark.parametrize("from_hub", [True, False])
def test_vllm_gets_the_tokenizer_of_the_adapter(for_vllm, from_hub):
    name, kwargs, folder = for_vllm(from_hub = from_hub)
    assert name == folder and kwargs == {"tokenizer_path": folder}


@pytest.mark.parametrize("from_hub", [True, False])
def test_token_ids_that_vllm_has_no_rows_for_keep_the_base_tokenizer(for_vllm, from_hub, capsys):
    name, kwargs, _ = for_vllm(tokens = 33, from_hub = from_hub)
    assert name is None and not kwargs
    assert (
        "token ids up to 32, but vLLM runs the base model with 32 tokens" in capsys.readouterr().out
    )


def test_an_older_unsloth_zoo_keeps_what_it_did(for_vllm, capsys):
    name, kwargs, _ = for_vllm(old_zoo = True)
    assert name is None and not kwargs
    assert "pip install --upgrade unsloth_zoo" in capsys.readouterr().out


def test_an_older_unsloth_zoo_and_a_local_adapter(for_vllm):
    name, kwargs, folder = for_vllm(old_zoo = True, from_hub = False)
    assert name == folder and not kwargs


@pytest.mark.parametrize("from_hub", [True, False])
def test_a_tokenizer_that_the_engine_cannot_read(for_vllm, monkeypatch, from_hub, capsys):
    from transformers import AutoTokenizer

    def refuse(
        *args,
        trust_remote_code = None,
        **kwargs,
    ):
        assert trust_remote_code is False  # None would ask on the terminal
        raise ValueError("needs trust_remote_code")

    monkeypatch.setattr(L, "_hub_adapter_tokenizer_name", lambda name, *args, **kwargs: name)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", refuse)
    name, kwargs, folder = for_vllm(from_hub = from_hub)
    assert name == (None if from_hub else folder) and not kwargs
    assert ("could not be read (ValueError) for vLLM" in capsys.readouterr().out) == from_hub


def test_an_explicit_tokenizer_name_wins_for_vllm_too(for_vllm):
    name, kwargs, _ = for_vllm(tokenizer_name = "other/repo")
    assert name == "other/repo" and not kwargs


def test_without_vllm_the_engine_argument_is_dropped():
    from unsloth.models.loader import _drop_vllm_engine_kwargs

    kwargs = {"tokenizer_path": "folder", "cache_dir": "kept"}
    _drop_vllm_engine_kwargs(kwargs)
    assert kwargs == {"cache_dir": "kept"}


@pytest.mark.parametrize("token", [None, "hf_test"])
def test_a_modelscope_adapter_and_its_base_are_read_from_their_folders(
    tmp_path, monkeypatch, token
):
    import json
    import sys
    from types import ModuleType

    from unsloth.models import loader

    class Stop(Exception):
        pass

    def snapshot_download(repo_id, **kwargs):
        folders = {REPO: tmp_path, "user/base": tmp_path / "base"}
        if repo_id not in folders:
            raise OSError(repo_id)
        return str(folders[repo_id])

    def resolve(name, *args):
        raise Stop(name)

    _tokenizer(str(tmp_path / "base"), 32)
    base = dict(model_type = "llama", architectures = ["LlamaForCausalLM"], vocab_size = 32)
    (tmp_path / "base" / "config.json").write_text(json.dumps(base))
    adapter = dict(peft_type = "LORA", base_model_name_or_path = "user/base", r = 2)
    (tmp_path / "adapter_config.json").write_text(json.dumps(adapter))
    modelscope = ModuleType("modelscope")
    modelscope.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "modelscope", modelscope)
    monkeypatch.setattr(loader, "USE_MODELSCOPE", True)
    monkeypatch.setattr(loader, "_resolve_checkpoint_tokenizer_name", resolve)
    for model_class in (loader.FastLanguageModel, loader.FastModel):
        with pytest.raises(Stop, match = str(tmp_path)):
            model_class.from_pretrained(REPO, max_seq_length = 32, load_in_4bit = False, token = token)


def test_the_base_of_a_modelscope_diffusion_adapter_comes_from_its_folder(tmp_path, monkeypatch):
    import json
    from unsloth.models import diffusion, loader

    def stop(name, *args, **kwargs):
        raise InterruptedError(name)

    adapter = dict(peft_type = "LORA", base_model_name_or_path = "user/base", r = 2)
    (tmp_path / "adapter_config.json").write_text(json.dumps(adapter))
    monkeypatch.setattr(loader, "USE_MODELSCOPE", True)
    monkeypatch.setattr(loader, "_modelscope_snapshot_or_none", {"user/base": "folder"}.get)
    monkeypatch.setattr(diffusion, "_load_diffusion_config", stop)
    with pytest.raises(InterruptedError, match = "folder"):
        diffusion.FastDiffusionModel.from_pretrained(str(tmp_path))


def test_a_failed_modelscope_load_does_not_ask_the_hub(monkeypatch):
    from unsloth.models import gguf_packed

    def load(model_name):
        raise OSError("the real error")

    def hub(*args):
        raise AssertionError("asked the Hub")

    monkeypatch.setenv("UNSLOTH_USE_MODELSCOPE", "1")
    monkeypatch.setattr(gguf_packed, "recorded_gguf_retry_kwargs", hub)
    with pytest.raises(OSError, match = "the real error"):
        gguf_packed.gguf_packed_config_scope(load)(REPO)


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
