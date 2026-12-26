# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Transformers' processor.save_pretrained deep-copies the processor's attributes. Unsloth's saving methods are among them."""

import copy
import gc
import pickle
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, ProcessorMixin

import unsloth  # noqa: F401
from unsloth.save import patch_saving_functions

TOKENIZER_METHODS = [
    "push_to_hub",
    "save_pretrained",
    "original_push_to_hub",
    "original_save_pretrained",
]
METHODS = [("tokenizer", name) for name in TOKENIZER_METHODS]
METHODS += [("processor", name) for name in TOKENIZER_METHODS]
METHODS += [
    ("processor", name)
    for name in ("save_pretrained_merged", "push_to_hub_merged", "save_pretrained_gguf")
]


class TinyProcessor(ProcessorMixin):
    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerFast"
    made = 0

    def __new__(cls, *args, **kwargs):
        cls.made += 1
        return super().__new__(cls)

    def __init__(
        self,
        tokenizer,
        chat_template = None,
    ):
        super().__init__(tokenizer, chat_template = chat_template)


def _tokenizer(words = 3):
    vocab = {"<unk>": 0, "hello": 1, "world": 2}
    vocab.update({f"word{i}": i for i in range(3, words)})
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "<unk>")


@pytest.fixture
def processor():
    return patch_saving_functions(TinyProcessor(_tokenizer()), vision = True)


def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _count():
    return sum(type(o) is TinyProcessor for o in gc.get_objects())


def _saves(owner, how, folder, monkeypatch):
    """Saves five times and returns (copies made, copies alive, Python memory blocks kept), without the collector."""
    if how == "push_to_hub":
        from transformers.utils import hub

        # Nothing goes to the Hub: the repo, the card and the upload are left out, the save in between runs.
        card = SimpleNamespace(save = lambda path: None)
        monkeypatch.setattr(hub, "create_and_tag_model_card", lambda *a, **k: card)
        repo = lambda *a, **k: SimpleNamespace(repo_id = "me/it")  # noqa: E731
        monkeypatch.setattr(hub, "create_repo", repo, raising = False)
        monkeypatch.setattr(hub, "hf_api", lambda: SimpleNamespace(create_repo = repo), raising = False)
        monkeypatch.setattr(
            hub.PushToHubMixin, "_create_repo", lambda *a, **k: "me/it", raising = False
        )
        monkeypatch.setattr(hub.PushToHubMixin, "_upload_modified_files", lambda *a, **k: None)

    def save(i):
        if how == "push_to_hub":
            owner.push_to_hub("me/it")
        else:
            owner.save_pretrained(str(folder / str(i)))

    save(0)
    gc.collect()
    made, alive, blocks = TinyProcessor.made, _count(), sys.getallocatedblocks()
    gc.disable()
    try:
        for i in range(1, 6):
            save(i)
        return TinyProcessor.made - made, _count() - alive, sys.getallocatedblocks() - blocks
    finally:
        gc.enable()


@pytest.mark.parametrize("how", ["save_pretrained", "push_to_hub"])
@pytest.mark.parametrize("what", ["processor", "tokenizer"])
def test_five_saves_leave_nothing_behind(what, how, tmp_path, monkeypatch):
    processor = patch_saving_functions(TinyProcessor(_tokenizer(20_000)), vision = True)
    owner = processor if what == "processor" else processor.tokenizer
    made, alive, blocks = _saves(owner, how, tmp_path, monkeypatch)
    assert (made, alive) == (0, 0)
    assert blocks < 20_000  # one kept copy of the vocabulary is more


def test_the_saved_files_do_not_change(processor, tmp_path):
    TinyProcessor(_tokenizer()).save_pretrained(str(tmp_path / "stock"))
    processor.save_pretrained(str(tmp_path / "first"))
    copy.deepcopy(processor).save_pretrained(str(tmp_path / "copy"))
    pickle.loads(pickle.dumps(processor.tokenizer)).save_pretrained(str(tmp_path / "tokenizer"))
    first = _files(tmp_path / "first")
    assert first and first == _files(tmp_path / "copy")
    stock = _files(tmp_path / "stock")
    assert stock.keys() == first.keys()
    name = next(n for n in first if n.name == "tokenizer.json")
    assert first[name] == stock[name] == _files(tmp_path / "tokenizer")[name]


@pytest.mark.parametrize("what, name", METHODS)
def test_a_copy_gets_methods_of_its_own(processor, what, name):
    owner = processor if what == "processor" else processor.tokenizer
    assert name in vars(owner)
    twin = copy.deepcopy(owner)
    assert twin is not owner
    assert getattr(twin, name).__self__ is twin
    assert getattr(owner, name).__self__ is owner
    assert getattr(twin, name).__name__ == getattr(owner, name).__name__


@pytest.mark.parametrize("what", ["processor", "tokenizer"])
def test_a_deep_copy_saves_itself_and_not_the_original(processor, what, tmp_path):
    owner = processor if what == "processor" else processor.tokenizer
    twin = copy.deepcopy(owner)
    tokenizer = twin.tokenizer if what == "processor" else twin
    assert tokenizer is not processor.tokenizer
    assert tokenizer.save_pretrained.__self__ is tokenizer
    tokenizer.add_tokens(["again"])
    twin.save_pretrained(str(tmp_path / "twin"))
    owner.save_pretrained(str(tmp_path / "owner"))
    saved = {
        name: PreTrainedTokenizerFast.from_pretrained(str(tmp_path / name)).get_vocab()
        for name in ("twin", "owner")
    }
    assert "again" in saved["twin"]
    assert "again" not in saved["owner"]


def test_pickled_tokenizer_still_has_the_stock_methods(processor):
    loaded = pickle.loads(pickle.dumps(processor.tokenizer))
    assert loaded.get_vocab() == processor.tokenizer.get_vocab()
    assert loaded.original_push_to_hub.__self__ is loaded
    assert loaded.original_save_pretrained.__func__ is PreTrainedTokenizerFast.save_pretrained
