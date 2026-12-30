# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Quantized and merged uploads, with a folder in place of the Hub."""

import os
import pathlib
import types

import pytest
import torch

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

import huggingface_hub  # noqa: E402

import unsloth.save as save  # noqa: E402

CLOSE = {"atol": 2e-2, "rtol": 2e-2}


class _Hub:
    def __init__(self, root):
        self.root = pathlib.Path(root)

    def _repo(self, repo_id):
        huggingface_hub.utils.validate_repo_id(repo_id)
        return self.root / (repo_id if "/" in repo_id else f"me/{repo_id}")

    def create_repo(self, repo_id, **kwargs):
        self._repo(repo_id).mkdir(parents = True, exist_ok = True)
        return types.SimpleNamespace(repo_id = self._repo(repo_id).relative_to(self.root).as_posix())

    def _write(self, repo_id, name, data):
        path = self._repo(repo_id) / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(data)

    def create_commit(self, repo_id, operations, **kwargs):
        for operation in operations:
            with operation.as_file() as file:
                self._write(repo_id, operation.path_in_repo, file.read())
        return types.SimpleNamespace(commit_url = "", pr_url = None)

    def upload_folder(self, repo_id, folder_path, **kwargs):
        assert "/" in repo_id
        for path in pathlib.Path(folder_path).rglob("*"):
            if path.is_file():
                self._write(repo_id, path.relative_to(folder_path).as_posix(), path.read_bytes())

    def file_exists(self, repo_id, filename, **kwargs):
        return (self._repo(repo_id) / filename).is_file()

    def whoami(self, *args, **kwargs):
        return {"name": "me"}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    import transformers.utils.hub as transformers_hub

    hub = _Hub(tmp_path / "hub")
    for name in ("create_repo", "create_commit", "upload_folder", "file_exists", "whoami"):
        call = getattr(hub, name)
        monkeypatch.setattr(
            huggingface_hub.HfApi, name, lambda self, *a, _call = call, **k: _call(*a, **k)
        )
        for module in (huggingface_hub, transformers_hub):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, call)
    if hasattr(transformers_hub, "create_and_tag_model_card"):
        card = types.SimpleNamespace(save = lambda path: pathlib.Path(path).write_text("card"))
        monkeypatch.setattr(transformers_hub, "create_and_tag_model_card", lambda *a, **k: card)
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    return hub


def _int8():
    return pytest.importorskip("torchao.quantization").Int8WeightOnlyConfig()


def _is_quantized(weight):
    return type(weight) not in (torch.Tensor, torch.nn.Parameter)


@pytest.fixture
def words(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"])
    )
    transformers.BertTokenizer(str(vocab)).save_pretrained(tmp_path / "words")
    return transformers.AutoTokenizer.from_pretrained(tmp_path / "words")


@pytest.mark.parametrize("name", ["Int8WeightOnlyConfig", "Int8DynamicActivationInt8WeightConfig"])
def test_a_quantized_language_model_is_uploaded(hub, words, capsys, name):
    config = getattr(pytest.importorskip("torchao.quantization"), name)()
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size = 8,
            hidden_size = 64,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 2,
        )
    )
    ids = torch.tensor([[2, 5, 6, 7]])
    want = model.eval()(input_ids = ids).logits.float()
    hub._write("me/model-torchao", "adapter_config.json", b"{}")

    save.unsloth_save_pretrained_torchao(
        model, "me/model", tokenizer = words, torchao_config = config, push_to_hub = True, token = "x"
    )
    assert "me/model-torchao still holds a LoRA adapter" in capsys.readouterr().out
    old = hub._repo("me/model-torchao") / "adapter_config.json"
    assert old.read_bytes() == b"{}"
    old.unlink()
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(old.parent)
    assert _is_quantized(reloaded.model.layers[0].self_attn.q_proj.weight)
    torch.testing.assert_close(reloaded(input_ids = ids).logits.float(), want, atol = 5e-2, rtol = 5e-2)
    assert (old.parent / "tokenizer_config.json").is_file()


@pytest.fixture
def sentence_model(words, tmp_path):
    pytest.importorskip("sentence_transformers")
    from sentence_transformers import SentenceTransformer
    from unsloth import FastSentenceTransformer

    torch.manual_seed(0)
    path = str(tmp_path / "encoder")
    transformers.BertModel(
        transformers.BertConfig(
            vocab_size = 8,
            hidden_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            intermediate_size = 32,
        )
    ).save_pretrained(path)
    words.save_pretrained(path)
    SentenceTransformer(path, device = "cpu").save_pretrained(path)
    model = FastSentenceTransformer.from_pretrained(
        path, max_seq_length = 32, dtype = torch.float32, load_in_4bit = False, device_map = "cpu"
    )
    model = FastSentenceTransformer.get_peft_model(
        model,
        r = 4,
        target_modules = ["query", "value"],
        use_gradient_checkpointing = False,
        task_type = "FEATURE_EXTRACTION",
    )
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(param, 0.3)
    return model


@pytest.mark.parametrize("how", ["quantized", "merged", "merged with push_to_hub"])
@pytest.mark.parametrize("old_adapter", [False, True])
def test_a_sentence_model_is_uploaded_as_a_whole(hub, sentence_model, how, old_adapter, capsys):
    from sentence_transformers import SentenceTransformer

    model = sentence_model
    batch = model.tokenize(["a red square", "red"])
    assert batch["input_ids"][1, 1] == 6
    want = model(dict(batch))["sentence_embedding"].float()
    if old_adapter:
        hub._write("me/model", "adapter_config.json", b"{}")
    if how == "quantized":
        model.save_pretrained_torchao(
            "me/model", torchao_config = _int8(), push_to_hub = True, token = "x"
        )
    elif how == "merged":
        model.push_to_hub_merged("me/model", token = "x")
    else:
        model.save_pretrained_merged("me/model", push_to_hub = True, token = "x")
    assert os.listdir() == []
    assert ("still holds a LoRA adapter" in capsys.readouterr().out) == old_adapter
    old = hub._repo("me/model") / "adapter_config.json"
    assert old.is_file() == old_adapter
    if old_adapter:
        old.unlink()
    reloaded = SentenceTransformer(str(old.parent), device = "cpu")
    query = reloaded[0].auto_model.encoder.layer[0].attention.self.query.weight
    assert _is_quantized(query) == (how == "quantized")
    torch.testing.assert_close(reloaded(dict(batch))["sentence_embedding"].float(), want, **CLOSE)
