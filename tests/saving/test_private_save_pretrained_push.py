# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.utils import RepositoryNotFoundError

import unsloth.save as S

PUBLIC, PRIVATE, MISSING = "me/public", "me/private", "me/missing"


@pytest.fixture
def hub(monkeypatch):
    def repo_info(self, repo_id, **kwargs):
        if repo_id == MISSING:
            raise RepositoryNotFoundError("404", response = SimpleNamespace(headers = {}, request = None))
        return SimpleNamespace(private = repo_id == PRIVATE)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(huggingface_hub, "whoami", lambda token = None: {"name": "me"})


class _Pushes:
    def __init__(self):
        self.uploads = []

    def push_to_hub(
        self,
        repo_id,
        *,
        private = None,
        token = None,
        tags = None,
    ):
        """patch_saving_functions copies this docstring."""
        self.uploads.append(repo_id)


class _Model(_Pushes):
    """The signature and Hub destination of transformers' PreTrainedModel.save_pretrained."""

    config = SimpleNamespace(_name_or_path = "base/model", model_type = "llama")

    def save_pretrained(
        self,
        save_directory,
        is_main_process = True,
        state_dict = None,
        push_to_hub = False,
        **kwargs,
    ):
        if push_to_hub:
            self.uploads.append(kwargs.get("repo_id") or save_directory.split("/")[-1])


class _Adapter(_Pushes):
    """PEFT: push_to_hub lands in **kwargs and nothing is uploaded."""

    config = _Model.config

    def save_pretrained(
        self,
        save_directory,
        safe_serialization = True,
        **kwargs,
    ):
        self.saved = save_directory


class _Forwarding(_Model):
    """CSM, Granite Speech, DeepSeek V4.1: the override names no push_to_hub and forwards it."""

    def save_pretrained(self, *args, **kwargs):
        super().save_pretrained(*args, **kwargs)


def _patched(cls):
    model = cls()
    S.patch_saving_functions(model)
    return model


_BY_NAME = [
    (("public",), dict(push_to_hub = True)),
    (("out/public/",), dict(push_to_hub = True)),
    (("out",), dict(push_to_hub = True, repo_id = PUBLIC)),
    ((), dict(save_directory = "public", push_to_hub = True)),
]


@pytest.mark.parametrize(
    "cls, args, kwargs",
    [(cls, *case) for cls in (_Model, _Forwarding) for case in _BY_NAME]
    + [(_Model, ("public", True, None, True), {})],
)
def test_a_private_save_into_a_public_repo_is_refused(hub, cls, args, kwargs):
    model = _patched(cls)
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        model.save_pretrained(*args, private = True, **kwargs)
    assert model.uploads == []


@pytest.mark.parametrize(
    "repo, private",
    [(PUBLIC, None), (PUBLIC, False), (PRIVATE, True), (MISSING, True), (MISSING, None)],
)
@pytest.mark.parametrize("cls", [_Model, _Forwarding])
def test_other_saves_still_upload(hub, cls, repo, private):
    model = _patched(cls)
    model.save_pretrained("out", push_to_hub = True, repo_id = repo, private = private)
    assert model.uploads == [repo]


def test_a_local_save_never_asks_the_hub(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("a local save must not reach the Hub")

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", offline)
    monkeypatch.setattr(huggingface_hub, "whoami", offline)
    _patched(_Model).save_pretrained("public", private = True)
    monkeypatch.setattr(S, "PeftModel", _Adapter)
    adapter = _patched(_Adapter)
    adapter.save_pretrained("public", push_to_hub = True, private = True)
    assert adapter.saved == "public"


@pytest.mark.parametrize("repo", ["public", PUBLIC])
def test_a_private_tokenizer_push_into_a_public_repo_is_refused(hub, repo):
    tokenizer = _patched(_Pushes)
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        tokenizer.push_to_hub(repo, private = True)
    assert tokenizer.uploads == []


@pytest.mark.parametrize("repo, private", [(PUBLIC, None), (PUBLIC, False), (PRIVATE, True)])
def test_other_tokenizer_pushes_still_upload(hub, repo, private):
    tokenizer = _patched(_Pushes)
    tokenizer.push_to_hub(repo, private = private)
    assert tokenizer.uploads == [repo]


def test_a_404_for_an_unresolved_name_stops_a_private_push(monkeypatch):
    def not_found(self, repo_id, **kwargs):
        raise RepositoryNotFoundError("404", response = SimpleNamespace(headers = {}, request = None))

    def rate_limited(token = None):
        raise RuntimeError("429")

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", not_found)
    monkeypatch.setattr(huggingface_hub, "whoami", rate_limited)
    model = _patched(_Model)
    with pytest.raises(RuntimeError, match = "did not say whether 'public' is private"):
        model.save_pretrained("public", push_to_hub = True, private = True)
    assert model.uploads == []
    model.save_pretrained("public", push_to_hub = True)
    assert model.uploads == ["public"]


@pytest.fixture
def processor(monkeypatch):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, ProcessorMixin, processing_utils

    class _Processor(ProcessorMixin):
        attributes = ["tokenizer"]
        tokenizer_class = "PreTrainedTokenizerFast"

        def __init__(
            self,
            tokenizer = None,
            chat_template = None,
        ):
            super().__init__(tokenizer, chat_template = chat_template)

    uploads = []
    monkeypatch.setattr(
        _Processor, "_create_repo", lambda self, repo_id, **kwargs: repo_id, raising = False
    )
    # transformers 5.27 calls HfApi().create_repo, 5.5 the function, 4.57 the method above.
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "create_repo",
        lambda self, repo_id, **kwargs: SimpleNamespace(repo_id = repo_id),
    )
    monkeypatch.setattr(
        processing_utils,
        "create_repo",
        lambda repo_id, **kwargs: SimpleNamespace(repo_id = repo_id),
        raising = False,
    )
    monkeypatch.setattr(
        _Processor,
        "_upload_modified_files",
        lambda self, folder, repo_id, *args, **kwargs: uploads.append(repo_id),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token = "[UNK]"))
    )
    processor = S.patch_saving_functions(S.patch_saving_functions(_Processor(tokenizer)))
    return processor, uploads


def test_a_private_processor_save_into_a_public_repo_is_refused(hub, processor, tmp_path):
    processor, uploads = processor
    with pytest.raises(RuntimeError, match = "already exists and is public"):
        processor.save_pretrained(
            str(tmp_path / "out"), push_to_hub = True, repo_id = PUBLIC, private = True
        )
    assert uploads == []


@pytest.mark.parametrize(
    "repo, private", [(PUBLIC, None), (PUBLIC, False), (PRIVATE, True), (MISSING, True)]
)
def test_other_processor_saves_still_upload(hub, processor, tmp_path, repo, private):
    processor, uploads = processor
    processor.save_pretrained(
        str(tmp_path / "out"), push_to_hub = True, repo_id = repo, private = private
    )
    assert uploads == [repo]


def test_a_patched_processor_saves_the_same_files(processor, tmp_path):
    import copy

    processor, uploads = processor
    processor.save_pretrained(str(tmp_path / "patched"))
    type(processor).save_pretrained(processor, str(tmp_path / "plain"))
    files = {path.name: path.read_bytes() for path in (tmp_path / "plain").iterdir()}
    assert files
    assert {path.name: path.read_bytes() for path in (tmp_path / "patched").iterdir()} == files
    clone = copy.deepcopy(processor)
    assert clone.save_pretrained.__self__ is clone
    assert uploads == []


def test_patching_again_after_the_tensor_parallel_wrapper_does_not_recurse(processor, tmp_path):
    from unsloth.models.tp_replica import mark_world_save

    processor, uploads = processor
    S.patch_saving_functions(mark_world_save(processor))
    assert (
        processor.__dict__["_unsloth_tp_inner_save"].__name__ == "unsloth_processor_save_pretrained"
    )
    processor.__dict__["_unsloth_tp_inner_save"](str(tmp_path / "out"))
    assert (tmp_path / "out").is_dir() and uploads == []
