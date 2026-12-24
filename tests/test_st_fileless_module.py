# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import shutil
import sys

import pytest
import torch

pytest.importorskip("sentence_transformers")

from unsloth import FastSentenceTransformer  # noqa: E402

REPO_ID = "some-org/some-embedder"
TEXTS = ["a", "big red square big blue square a red", "red square"]
RATE_LIMIT = "429 Too Many Requests"


def _saved_model(tmp_path, last = None):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.models import Normalize, Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square", "big", "blue"]
        ),
        encoding = "utf-8",
    )
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size = 10,
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 32,
        max_position_embeddings = 64,
    )
    folder = tmp_path / "model"
    BertModel(config).eval().save_pretrained(folder)
    BertTokenizerFast(vocab_file = str(vocab)).save_pretrained(folder)
    SentenceTransformer(
        modules = [
            Transformer(str(folder)),
            Pooling(16, pooling_mode = "mean"),
            last or Normalize(),
        ],
        device = "cpu",
    ).save(str(folder))
    return folder


def _stock_without_normalize_folder(folder):
    from sentence_transformers import SentenceTransformer

    # EmbeddingGemma and Qwen3-Embedding list N_Normalize in modules.json and hold no such folder.
    shutil.rmtree(folder / "2_Normalize", ignore_errors = True)
    return SentenceTransformer(str(folder), device = "cpu")


def _fast(model_name, folder):
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, BertModel

    model = BertModel.from_pretrained(folder).eval()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    modules, _ = FastSentenceTransformer._load_modules(
        model_name, None, model, tokenizer, None, "mean"
    )
    return SentenceTransformer(modules = modules, device = "cpu")


def _hub(monkeypatch, snapshot_download, hf_hub_download):
    import sentence_transformers.util

    # sentence-transformers resolves both names in the module that defines its loaders.
    file_io = sys.modules[sentence_transformers.util.load_dir_path.__module__]
    monkeypatch.setattr(file_io, "snapshot_download", snapshot_download)
    monkeypatch.setattr(file_io, "hf_hub_download", hf_hub_download)
    unsloth_module = sys.modules[FastSentenceTransformer.__module__]
    monkeypatch.setattr(unsloth_module, "hf_hub_download", hf_hub_download)


def _serve_as_hub_repo(
    monkeypatch,
    folder,
    folders_fail = False,
    files_fail = False,
):
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    from huggingface_hub.utils import validate_repo_id
    from sentence_transformers.models import Transformer

    def snapshot_download(repo_id, **kwargs):
        assert repo_id == REPO_ID
        if folders_fail:
            raise ConnectionError(RATE_LIMIT)
        return str(folder)

    def hf_hub_download(
        repo_id,
        filename,
        subfolder = None,
        **kwargs,
    ):
        validate_repo_id(repo_id)
        assert repo_id == REPO_ID
        if files_fail:
            # hf_hub_download reports rate limits, 5xx and lost connections this way.
            raise LocalEntryNotFoundError(RATE_LIMIT)
        path = folder / (subfolder or "") / filename
        if not path.exists():
            raise EntryNotFoundError(f"{path} is not in the repo")
        return str(path)

    _hub(monkeypatch, snapshot_download, hf_hub_download)
    monkeypatch.setattr(
        FastSentenceTransformer,
        "_module_path",
        staticmethod(lambda *args, **kwargs: str(folder / "modules.json")),
    )
    monkeypatch.setattr(
        FastSentenceTransformer,
        "_create_transformer_module",
        staticmethod(lambda *args, **kwargs: Transformer(str(folder))),
    )


def _module_names(model):
    return [type(module).__name__ for module in model]


def _assert_normalized_like_stock(fast, stock):
    assert _module_names(fast) == ["Transformer", "Pooling", "Normalize"]
    embeddings = fast.encode(TEXTS, convert_to_tensor = True)
    torch.testing.assert_close(
        embeddings, stock.encode(TEXTS, convert_to_tensor = True), atol = 1e-5, rtol = 0
    )
    torch.testing.assert_close(embeddings.norm(dim = -1), torch.ones(len(TEXTS)), atol = 1e-5, rtol = 0)


def test_hub_repo_keeps_a_normalize_that_has_no_folder(tmp_path, monkeypatch):
    folder = _saved_model(tmp_path)
    stock = _stock_without_normalize_folder(folder)
    _serve_as_hub_repo(monkeypatch, folder)

    _assert_normalized_like_stock(_fast(REPO_ID, folder), stock)


def test_relative_local_folder_keeps_a_normalize_that_has_no_folder(tmp_path, monkeypatch):
    folder = _saved_model(tmp_path)
    stock = _stock_without_normalize_folder(folder)
    monkeypatch.chdir(tmp_path)

    def no_hub(repo_id, *args, **kwargs):
        raise AssertionError(f"{repo_id} was looked up on the Hub")

    _hub(monkeypatch, no_hub, no_hub)

    _assert_normalized_like_stock(_fast("model", folder), stock)


@pytest.mark.parametrize("files_fail", [False, True])
def test_a_folder_that_failed_to_download_is_not_replaced_by_defaults(
    tmp_path, monkeypatch, capsys, files_fail
):
    from sentence_transformers.models import Dropout

    folder = _saved_model(tmp_path, last = Dropout(0.5))
    assert (folder / "2_Dropout" / "config.json").is_file()
    _serve_as_hub_repo(monkeypatch, folder, folders_fail = True, files_fail = files_fail)

    fast = _fast(REPO_ID, folder)

    assert _module_names(fast) == ["Transformer"]
    assert f"Could not download module 2_Dropout: {RATE_LIMIT}" in capsys.readouterr().out


def test_an_unreachable_hub_keeps_normalize_with_a_warning(tmp_path, monkeypatch, capsys):
    import sentence_transformers
    from packaging.version import Version

    folder = _saved_model(tmp_path)
    stock = _stock_without_normalize_folder(folder)
    _serve_as_hub_repo(monkeypatch, folder, files_fail = True)

    _assert_normalized_like_stock(_fast(REPO_ID, folder), stock)
    # Older load_dir_path returns the missing path, which Normalize.load handles without a warning.
    if Version(sentence_transformers.__version__) >= Version("6.2.0"):
        assert "Could not check the config of 2_Normalize" in capsys.readouterr().out


@pytest.mark.parametrize("known_from", ["cached absence", "offline mode"])
def test_an_unreachable_hub_keeps_a_normalize_known_to_have_no_folder(
    tmp_path, monkeypatch, known_from
):
    import huggingface_hub

    folder = _saved_model(tmp_path)
    stock = _stock_without_normalize_folder(folder)
    _serve_as_hub_repo(monkeypatch, folder, files_fail = True)
    if known_from == "offline mode":
        monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    else:
        monkeypatch.setattr(
            huggingface_hub,
            "try_to_load_from_cache",
            lambda *args, **kwargs: huggingface_hub._CACHED_NO_EXIST,
        )

    _assert_normalized_like_stock(_fast(REPO_ID, folder), stock)


def test_a_missing_folder_of_a_module_without_defaults_is_reported(tmp_path, monkeypatch, capsys):
    folder = _saved_model(tmp_path)
    shutil.rmtree(folder / "1_Pooling")
    _serve_as_hub_repo(monkeypatch, folder)

    fast = _fast(REPO_ID, folder)

    assert _module_names(fast) == ["Transformer", "Normalize"]
    # "Could not download module 1_Pooling", or "Failed to load module 1" on older versions.
    assert "module 1" in capsys.readouterr().out


def test_a_missing_folder_of_a_module_with_weights_is_not_replaced_by_random_ones(
    tmp_path, monkeypatch, capsys
):
    from sentence_transformers.models import Pooling

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)

        @classmethod
        def load(cls, path, **kwargs):
            raise FileNotFoundError(path)

    folder = _saved_model(tmp_path)
    shutil.rmtree(folder / "2_Normalize", ignore_errors = True)
    _serve_as_hub_repo(monkeypatch, folder)
    monkeypatch.setattr(
        FastSentenceTransformer,
        "_resolve_module_class",
        staticmethod(lambda ref, *args, **kwargs: Pooling if ref.endswith("Pooling") else Head),
    )

    assert _module_names(_fast(REPO_ID, folder)) == ["Transformer", "Pooling"]
    assert "module 2" in capsys.readouterr().out
