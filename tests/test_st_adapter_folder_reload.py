# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

pytest.importorskip("sentence_transformers")
pytest.importorskip("peft")

import peft  # noqa: E402
import transformers  # noqa: E402
from packaging.version import Version  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from unsloth import FastSentenceTransformer  # noqa: E402

TRANSFORMERS = Version(transformers.__version__)
NEW = TRANSFORMERS >= Version("5.4.0")
TEXTS = ["a red square", "square a a red", "red"]


@pytest.fixture
def base_dir(tmp_path):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"]),
        encoding = "utf-8",
    )
    torch.manual_seed(0)
    model = BertModel(
        BertConfig(
            vocab_size = 8,
            hidden_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            intermediate_size = 32,
            max_position_embeddings = 64,
        )
    )
    path = tmp_path / "base"
    model.save_pretrained(path)
    BertTokenizerFast(vocab_file = str(vocab)).save_pretrained(path)
    st = SentenceTransformer(str(path), device = "cpu")
    st.save_pretrained(str(path))
    return str(path)


def _load(path, **kwargs):
    return FastSentenceTransformer.from_pretrained(
        path, max_seq_length = 32, dtype = torch.float32, load_in_4bit = False, device_map = "cpu", **kwargs
    )


def _add_lora(
    model,
    r = 4,
    target_modules = ("query", "value"),
    lora_dropout = 0,
):
    return FastSentenceTransformer.get_peft_model(
        model,
        r = r,
        target_modules = list(target_modules),
        lora_alpha = 8,
        lora_dropout = lora_dropout,
        bias = "none",
        use_gradient_checkpointing = False,
        task_type = "FEATURE_EXTRACTION",
    )


def _fill(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.copy_(torch.linspace(-0.5, 0.5, param.numel()).view_as(param))
            if "lora_B" in name:
                param.fill_(0.3)
    return model


def _trained(base_dir):
    return _fill(_add_lora(_load(base_dir)))


def _encode(model):
    return model.encode(TEXTS, convert_to_tensor = True).float().cpu()


def _forward(model):
    # encode() moves the model inside inference mode, which torchao's tensors refuse.
    with torch.no_grad():
        return model(model.tokenize(TEXTS))["sentence_embedding"].float().cpu()


def _saved(base_dir, tmp_path):
    model = _trained(base_dir)
    folder = str(tmp_path / "lora")
    model.save_pretrained(folder)
    want = _encode(model)
    assert (want - _encode(SentenceTransformer(base_dir, device = "cpu"))).abs().max() > 1e-2
    return folder, want


@pytest.mark.parametrize("for_inference", [False, True])
def test_a_saved_lora_folder_loads_again(base_dir, tmp_path, for_inference):
    folder, want = _saved(base_dir, tmp_path)
    torch.testing.assert_close(
        _encode(_load(folder, for_inference = for_inference)), want, atol = 1e-5, rtol = 1e-5
    )


def test_a_saved_lora_folder_loads_in_sentence_transformers(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    # Older Transformers needs the base config (AutoProcessor falls back to AutoConfig).
    assert os.path.isfile(os.path.join(folder, "config.json")) == (not NEW)
    if Version("5.0.0") <= TRANSFORMERS < Version("5.6.0"):
        pytest.skip("this Transformers drops the weights of a PEFT adapter in AutoModel")
    torch.testing.assert_close(
        _encode(SentenceTransformer(folder, device = "cpu")), want, atol = 1e-5, rtol = 1e-5
    )


@pytest.mark.parametrize("for_inference", [False, True])
def test_a_folder_without_a_config_loads(base_dir, tmp_path, for_inference):
    folder, want = _saved(base_dir, tmp_path)
    config = os.path.join(folder, "config.json")
    if os.path.isfile(config):
        os.remove(config)
    original = transformers.AutoConfig.from_pretrained
    model = _load(folder, for_inference = for_inference)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert getattr(model, "_unsloth_fast_encoder", False) == (not for_inference)
    assert transformers.AutoConfig.from_pretrained == original


def test_reloaded_float16_modules_to_save_train_in_float32(base_dir, tmp_path):
    options = dict(r = 4, target_modules = ["query"], modules_to_save = ["pooler"])
    folder = str(tmp_path / "lora")
    FastSentenceTransformer.get_peft_model(_load(base_dir), **options).save_pretrained(folder)
    model = FastSentenceTransformer.from_pretrained(folder, dtype = torch.float16, device_map = "cpu")
    trainable = {name: p.dtype for name, p in model.named_parameters() if p.requires_grad}
    assert any("pooler" in name for name in trainable)
    assert set(trainable.values()) == {torch.float32}


@pytest.mark.parametrize("for_inference", [False, True])
def test_a_folder_saved_with_the_base_config_loads(base_dir, tmp_path, for_inference):
    folder, want = _saved(base_dir, tmp_path)
    transformers.AutoConfig.from_pretrained(base_dir).save_pretrained(folder)
    original = transformers.AutoModel.from_pretrained
    torch.testing.assert_close(
        _encode(_load(folder, for_inference = for_inference)), want, atol = 1e-5, rtol = 1e-5
    )
    assert transformers.AutoModel.from_pretrained == original


def test_overlapping_loads_restore_auto_model():
    import threading
    from unsloth.models.sentence_transformer import _adapter_base_loader

    original = transformers.AutoModel.from_pretrained
    entered, second_entered, leave = (threading.Event() for _ in range(3))

    def first():
        with _adapter_base_loader("first"):
            entered.set()
            leave.wait(10)

    def second():
        with _adapter_base_loader("second"):
            second_entered.set()

    threads = [threading.Thread(target = first), threading.Thread(target = second)]
    threads[0].start()
    assert entered.wait(10)
    threads[1].start()
    assert not second_entered.wait(0.3)
    leave.set()
    for thread in threads:
        thread.join(10)
    assert second_entered.is_set()
    assert transformers.AutoModel.from_pretrained == original


def test_another_thread_keeps_its_own_load(base_dir, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from unsloth.models.sentence_transformer import _adapter_base_loader

    folder, _ = _saved(base_dir, tmp_path)
    transformers.AutoConfig.from_pretrained(base_dir).save_pretrained(folder)
    with _adapter_base_loader(folder, trainable = True) as left_out, ThreadPoolExecutor(1) as pool:
        error = pool.submit(transformers.AutoModel.from_pretrained, folder).exception()
        assert left_out == [] and (error is not None) == NEW
        transformers.AutoModel.from_pretrained(folder)
        assert left_out == [folder]


def test_a_merged_folder_keeps_its_config(base_dir, tmp_path):
    model = _trained(base_dir)
    folder = str(tmp_path / "merged")
    model.save_pretrained_merged(folder)
    assert os.path.isfile(os.path.join(folder, "config.json"))
    torch.testing.assert_close(
        _encode(SentenceTransformer(folder, device = "cpu")), _encode(model), atol = 1e-4, rtol = 1e-4
    )


def test_a_reloaded_adapter_trains(base_dir, tmp_path):
    folder, _ = _saved(base_dir, tmp_path)
    model = _load(folder)
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert len(trainable) == 4 and all("lora_" in name for name in trainable)
    model(model.preprocess(TEXTS) if hasattr(model, "preprocess") else model.tokenize(TEXTS))[
        "sentence_embedding"
    ].sum().backward()
    assert all(param.grad is not None for param in model.parameters() if param.requires_grad)


def test_a_reloaded_adapter_is_merged(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    merged = str(tmp_path / "merged")
    _load(folder).save_pretrained_merged(merged)
    files = os.listdir(merged)
    assert "model.safetensors" in files and "adapter_config.json" not in files
    torch.testing.assert_close(
        _encode(SentenceTransformer(merged, device = "cpu")), want, atol = 1e-4, rtol = 1e-4
    )


def test_get_peft_model_keeps_a_reloaded_adapter(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    model = _add_lora(_load(folder))
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert sum(param.requires_grad for param in model.parameters()) == 4
    again = str(tmp_path / "again")
    model.save_pretrained(again)
    torch.testing.assert_close(_encode(_load(again)), want, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize(
    "other, error, message",
    [
        (dict(r = 2), TypeError, "already has LoRA adapters"),
        (dict(lora_dropout = 0.1), TypeError, "lora_dropout"),
        (dict(target_modules = ("query", "key")), TypeError, "already has LoRA adapters"),
        (dict(target_modules = ("missing",)), ValueError, "missing"),
    ],
)
def test_a_refused_get_peft_model_keeps_the_adapter(base_dir, tmp_path, other, error, message):
    folder, want = _saved(base_dir, tmp_path)
    model = _load(folder)
    with pytest.raises(error, match = message):
        _add_lora(model, **other)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert sum(param.requires_grad for param in model.parameters()) == 4
    torch.testing.assert_close(_encode(_add_lora(model)), want, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_refused_get_peft_model_keeps_float32_adapters(base_dir, tmp_path, dtype):
    options = dict(r = 4, lora_alpha = 8, modules_to_save = ["pooler"])
    folder = str(tmp_path / "lora")
    model = _load(base_dir)
    model = FastSentenceTransformer.get_peft_model(model, target_modules = ["query"], **options)
    _fill(model).save_pretrained(folder)
    model = FastSentenceTransformer.from_pretrained(folder, dtype = dtype, device_map = "cpu")

    def trainable():
        return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    before = trainable()
    assert before and {p.dtype for p in before.values()} == {torch.float32}
    with pytest.raises(TypeError, match = "other modules"):
        FastSentenceTransformer.get_peft_model(model, target_modules = ["value"], **options)
    after = trainable()
    assert before.keys() == after.keys()
    for name in before:
        torch.testing.assert_close(after[name], before[name], atol = 0, rtol = 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("spare_rows", [0, 4])
def test_a_trained_new_token_loads_again(base_dir, tmp_path, monkeypatch, dtype, spare_rows):
    from unsloth import add_new_tokens
    from unsloth.models import sentence_transformer

    # Without it bfloat16 loads as float16 on a CPU runner.
    monkeypatch.setattr(sentence_transformer, "is_bfloat16_supported", lambda: True)

    def load(path):
        return FastSentenceTransformer.from_pretrained(path, dtype = dtype, device_map = "cpu")

    model = load(base_dir)
    encoder = model[0].auto_model
    encoder.resize_token_embeddings(len(model.tokenizer) + spare_rows)
    encoder.save_pretrained(base_dir)
    model = load(base_dir)
    add_new_tokens(model[0].auto_model, model.tokenizer, ["blue"])
    model = _fill(_add_lora(model))
    table = model[0].auto_model.get_input_embeddings().weight
    assert table.dtype == torch.float32 and table.requires_grad
    with torch.no_grad():
        table[model.tokenizer.convert_tokens_to_ids("blue")] += 1

    folder = str(tmp_path / "lora")
    model.save_pretrained(folder)
    text = ["a blue square"]
    want = model.encode(text)
    served = FastSentenceTransformer.from_pretrained(
        folder, dtype = torch.float32, device_map = "cpu", for_inference = True
    )
    # bfloat16 against float32 arithmetic; a lost row is 0.2 away.
    assert abs(served.encode(text) - want).max() < (1e-2 if dtype == torch.float16 else 1e-1)
    served = FastSentenceTransformer.from_pretrained(
        folder, dtype = dtype, device_map = "cpu", for_inference = True
    )
    assert {p.dtype for p in served[0].auto_model.parameters()} == {dtype}

    again = load(folder)
    for _ in range(2):
        embedding = again[0].auto_model.get_input_embeddings()
        assert embedding.original_module.weight.dtype == dtype
        assert embedding.weight.dtype == torch.float32 and embedding.weight.requires_grad
        assert torch.equal(embedding.weight, table)
        assert abs(again.encode(text) - want).max() < 1e-3
        again = _add_lora(again)

    with torch.no_grad():
        again[0].auto_model.get_input_embeddings().weight[-1 - spare_rows] += 1
    want = again.encode(text)
    again.save_pretrained(str(tmp_path / "second"))
    assert abs(load(str(tmp_path / "second")).encode(text) - want).max() < 1e-3
    # Plain loads add no rows to the base, and Transformers 5 loses modules_to_save with PEFT < 0.20.
    if spare_rows and (TRANSFORMERS.major < 5 or Version(peft.__version__) >= Version("0.20.0")):
        plain = SentenceTransformer(
            str(tmp_path / "second"), device = "cpu", model_kwargs = {"torch_dtype": dtype}
        )
        assert abs(plain.encode(text) - want).max() < 1e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_named_embedding_without_new_tokens(base_dir, dtype):
    model = _load(base_dir)
    model[0].auto_model.to(dtype)
    model = FastSentenceTransformer.get_peft_model(
        model, target_modules = ["query"], modules_to_save = ["word_embeddings"]
    )
    # float16 always trains in float32 (GradScaler).
    want = torch.float32 if dtype == torch.float16 else dtype
    assert model[0].auto_model.get_input_embeddings().weight.dtype == want
    assert _encode(model).isfinite().all()


def test_get_peft_model_refuses_several_adapters(base_dir):
    model = _trained(base_dir)
    encoder = model[0].auto_model
    encoder.add_adapter("other", encoder.peft_config["default"])
    want = _encode(model)
    with pytest.raises(TypeError, match = "several adapters"):
        _add_lora(model)
    assert model[0].auto_model is encoder and list(encoder.peft_config) == ["default", "other"]
    torch.testing.assert_close(_encode(model), want)


def test_get_peft_model_continues_from_a_merged_adapter(base_dir):
    model = _trained(base_dir)
    want = _encode(model)
    model[0].auto_model.merge_adapter()
    torch.testing.assert_close(_encode(_add_lora(model)), want, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("refused", [False, True])
def test_a_continued_pissa_adapter_reloads(base_dir, tmp_path, refused):
    options = dict(r = 4, target_modules = ["query", "value"], lora_alpha = 8)
    model = FastSentenceTransformer.get_peft_model(
        _load(base_dir), init_lora_weights = "pissa", **options
    )
    from unsloth.models._utils import snapshot_residual_lora_init

    snapshot_residual_lora_init(model[0].auto_model, "pissa")  # as the decoder route does
    _fill(model)
    want = _encode(model)
    if refused:
        with pytest.raises(TypeError):
            FastSentenceTransformer.get_peft_model(model, **{**options, "r": 2})
        with pytest.raises(TypeError):
            FastSentenceTransformer.get_peft_model(model, **{**options, "target_modules": ["key"]})
    else:
        FastSentenceTransformer.get_peft_model(model, **options)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    folder = str(tmp_path / "lora")
    model.save_pretrained(folder)
    torch.testing.assert_close(_encode(_load(folder)), want, atol = 1e-4, rtol = 1e-4)
    assert sum(hasattr(m, "_unsloth_initial_lora") for m in model.modules()) == 2
    assert sum(hasattr(m, "_unsloth_initial_scaling") for m in model.modules()) == 2


def test_get_peft_model_compares_the_alpha_pattern(base_dir):
    options = dict(r = 4, target_modules = ["query", "value"], lora_alpha = 8)
    pattern = {"query": 32}
    model = FastSentenceTransformer.get_peft_model(
        _load(base_dir), alpha_pattern = pattern, **options
    )
    want = _encode(_fill(model))
    with pytest.raises(TypeError, match = "alpha_pattern"):
        FastSentenceTransformer.get_peft_model(model, **options)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    FastSentenceTransformer.get_peft_model(model, alpha_pattern = pattern, **options)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)


def test_get_peft_model_keeps_the_adapter_on_the_decoder_route(base_dir, monkeypatch):
    import peft
    from unsloth.models import sentence_transformer as module

    def fast_model_lora(model, r, target_modules, lora_alpha, init_lora_weights, **kwargs):
        return peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                init_lora_weights = init_lora_weights,
                task_type = "FEATURE_EXTRACTION",
            ),
        )

    monkeypatch.setattr(module.FastModel, "get_peft_model", staticmethod(fast_model_lora))
    model = SentenceTransformer(base_dir, device = "cpu")
    model = _fill(_add_lora(model))
    want = _encode(model)
    model = _add_lora(model)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert sum(param.requires_grad for param in model.parameters()) == 4
    assert model[0].auto_model.peft_config["default"].base_model_name_or_path == base_dir


@pytest.mark.parametrize("task_type", ["SEQ_CLS", "FEATURE_EXTRACTION"])
@pytest.mark.parametrize("loader", ["FastModel", "FastLanguageModel"])
def test_a_second_lora_is_refused(monkeypatch, loader, task_type):
    import peft
    from transformers import BertConfig, BertForSequenceClassification
    from transformers.trainer import Trainer
    import unsloth

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError("nothing trains here")

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size = 8,
            hidden_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            intermediate_size = 32,
        )
    )
    model.max_seq_length = 32
    options = dict(r = 4, target_modules = ["query", "value"], lora_alpha = 8, task_type = task_type)
    model = _fill(peft.get_peft_model(model, peft.LoraConfig(**options)))
    if (loader, task_type) == ("FastLanguageModel", "SEQ_CLS"):
        pytest.skip("continues from the adapter instead")
    with pytest.raises(RuntimeError, match = "already added LoRA adapters"):
        getattr(unsloth, loader).get_peft_model(model, **options)
    weights = [param for name, param in model.named_parameters() if "lora_B" in name]
    assert weights and all((weight == 0.3).all() for weight in weights)


@pytest.mark.parametrize("step", ["continue", "refuse"])
def test_a_reloaded_decoder_adapter_trains_and_merges(step):
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("triton")
    tests = Path(__file__).resolve().parent
    result = subprocess.run(
        [sys.executable, str(tests / "_st_decoder_adapter_worker.py"), step],
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tests.parent), str(tests)])},
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert "WORKER OK" in result.stdout, (result.stdout + result.stderr)[-4000:]


def test_a_missing_hub_normalize_folder_keeps_the_module(base_dir, monkeypatch):
    import json
    import sentence_transformers.util as util

    modules_json = os.path.join(base_dir, "modules.json")
    with open(modules_json, encoding = "utf-8") as f:
        entries = json.load(f)
    entries.append(
        dict(idx = 2, name = "2", path = "2_Normalize", type = "sentence_transformers.models.Normalize")
    )
    with open(modules_json, "w", encoding = "utf-8") as f:
        json.dump(entries, f)

    def load_dir_path(repo, folder, **kwargs):
        if folder == "2_Normalize":
            raise OSError("Could not download '2_Normalize'")
        return os.path.join(base_dir, folder)

    monkeypatch.setattr(util, "load_dir_path", load_dir_path)
    monkeypatch.setattr(
        FastSentenceTransformer, "_module_path", staticmethod(lambda *args, **kwargs: modules_json)
    )
    monkeypatch.setattr(
        FastSentenceTransformer,
        "_create_transformer_module",
        staticmethod(lambda *args, **kwargs: torch.nn.Identity()),
    )
    modules, _ = FastSentenceTransformer._load_modules("me/repo", None, None, None, 32, "mean")
    assert type(modules["2"]).__name__ == "Normalize"


@pytest.mark.parametrize("name", ["cache_dir", "cache_folder"])
def test_a_decoder_loads_offline_from_its_own_cache(tmp_path, monkeypatch, name):
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from unsloth.models import sentence_transformer as module

    words = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "red": 2, "square": 3}, "[UNK]"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = words, unk_token = "[UNK]", pad_token = "[UNK]"
    )
    config = Qwen3Config(
        vocab_size = 4,
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        intermediate_size = 32,
        architectures = ["Qwen3Model"],
    )
    repo = tmp_path / "filled" / "models--someone--tiny-decoder"
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text("0" * 40)
    config.save_pretrained(repo / "snapshots" / ("0" * 40))
    tokenizer.save_pretrained(repo / "snapshots" / ("0" * 40))
    given = {}

    def load(**kwargs):
        given.update(kwargs)
        return Qwen3Model(config), tokenizer

    monkeypatch.setattr(module.FastModel, "from_pretrained", staticmethod(load))
    model = _load("someone/tiny-decoder", local_files_only = True, **{name: str(tmp_path / "filled")})
    assert "cache_folder" not in given
    assert given["cache_dir"] == str(tmp_path / "filled")
    assert _encode(model).shape == (3, 16)


@pytest.mark.parametrize("same_folder", [False, True])
def test_a_quantized_export_holds_the_lora_once(base_dir, tmp_path, same_folder):
    quantization = pytest.importorskip("torchao.quantization")
    config = quantization.Int8WeightOnlyConfig
    config = config(version = 2) if "version" in config.__dataclass_fields__ else config()
    folder, _ = _saved(base_dir, tmp_path)
    model = _load(folder)
    out = folder if same_folder else str(tmp_path / "int8")
    batch = model.tokenize(TEXTS)
    with torch.no_grad():
        want = model(dict(batch))["sentence_embedding"].float()
    model.save_pretrained_torchao(out, tokenizer = model.tokenizer, torchao_config = config)
    assert not [name for name in os.listdir(tmp_path) if name.startswith(".unsloth-torchao-")]
    assert not [name for name in os.listdir(out) if name.startswith("adapter_")]
    assert os.path.isdir(os.path.join(out, "lora_adapter_before_merge")) == same_folder
    reloaded = SentenceTransformer(out, device = "cpu")
    assert not [name for name, _ in reloaded.named_parameters() if "lora_" in name]
    assert type(reloaded[0].auto_model.encoder.layer[0].attention.self.query.weight) not in (
        torch.Tensor,
        torch.nn.Parameter,
    )
    with torch.no_grad():
        got = reloaded(dict(batch))["sentence_embedding"].float()
    torch.testing.assert_close(got, want, atol = 2e-2, rtol = 2e-2)


def test_a_merged_export_into_the_lora_folder_holds_the_lora_once(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    model = _load(folder)
    model.save_pretrained_merged(folder, tokenizer = model.tokenizer)
    reloaded = SentenceTransformer(folder, device = "cpu")
    assert not [name for name, _ in reloaded.named_parameters() if "lora_" in name]
    torch.testing.assert_close(_encode(reloaded), want, atol = 1e-5, rtol = 1e-5)
    kept = os.path.join(folder, "lora_adapter_before_merge")
    assert os.path.isfile(os.path.join(kept, "adapter_model.safetensors"))
    assert [name for name, _ in model.named_parameters() if "lora_" in name]


def test_a_quantized_export_leaves_other_exports_alone(base_dir, tmp_path):
    quantization = pytest.importorskip("torchao.quantization")
    model = _trained(base_dir)
    want = _encode(model)
    out, beside = tmp_path / "out", tmp_path / "out-torchao"
    for folder, name in ((out, "adapter_model.bin"), (beside, "model.safetensors")):
        folder.mkdir()
        (folder / name).write_bytes(b"mine")
    torch.save(SentenceTransformer(base_dir)[0].auto_model.state_dict(), out / "pytorch_model.bin")
    model.save_pretrained_torchao(
        str(out),
        tokenizer = model.tokenizer,
        torchao_config = quantization.Int8WeightOnlyConfig(),
    )
    assert [path.name for path in beside.iterdir()] == ["model.safetensors"]
    assert (beside / "model.safetensors").read_bytes() == b"mine"
    torch.testing.assert_close(
        _forward(SentenceTransformer(str(out), device = "cpu")), want, atol = 2e-2, rtol = 2e-2
    )


def test_a_full_model_export_keeps_adapter_weights_it_did_not_write(base_dir, tmp_path):
    quantization = pytest.importorskip("torchao.quantization")
    (tmp_path / "out").mkdir()
    mine = tmp_path / "out" / "adapter_model.safetensors"
    mine.write_bytes(b"mine")
    model = _load(base_dir)
    model.save_pretrained_torchao(
        str(tmp_path / "out"),
        tokenizer = model.tokenizer,
        torchao_config = quantization.Int8WeightOnlyConfig(),
    )
    assert mine.read_bytes() == b"mine"


@pytest.mark.parametrize("quantized", [False, True])
def test_an_encoder_in_its_own_folder_is_exported_there(base_dir, tmp_path, quantized):
    model = _trained(base_dir)
    model[0].save_in_root = False
    want, out = _encode(model), str(tmp_path / "out")
    if quantized:
        config = pytest.importorskip("torchao.quantization").Int8WeightOnlyConfig()
        model.save_pretrained_torchao(out, tokenizer = model.tokenizer, torchao_config = config)
    else:
        model.save_pretrained_merged(out, tokenizer = model.tokenizer)
    files = os.listdir(os.path.join(out, "0_Transformer"))
    assert not [name for name in files if name.startswith("adapter_")]
    reloaded = SentenceTransformer(out, device = "cpu")
    assert not [name for name, _ in reloaded.named_parameters() if "lora_" in name]
    torch.testing.assert_close(_forward(reloaded), want, atol = 2e-2, rtol = 2e-2)


def _with_projection(
    base_dir,
    tmp_path,
    frozen = False,
):
    """EmbeddingGemma has trainable Dense layers after the pooling, outside of the LoRA."""
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.models import Dense

    model = _add_lora(_load(base_dir))
    dense = Dense(16, 8, bias = False, activation_function = torch.nn.Identity())
    dense.requires_grad_(not frozen)
    model.add_module(str(len(model)), dense)
    args = SentenceTransformerTrainingArguments(
        output_dir = str(tmp_path / "run"), use_cpu = True, report_to = "none"
    )
    trainer = SentenceTransformerTrainer(model = model, args = args)
    trainer.create_optimizer()
    folder = str(tmp_path / "checkpoint")
    trainer.save_model(folder)
    return trainer, dense, folder


@pytest.mark.parametrize("frozen", [False, True])
def test_resuming_keeps_the_projection_the_optimizer_trains(base_dir, tmp_path, frozen):
    trainer, dense, folder = _with_projection(base_dir, tmp_path, frozen)
    weight = dense.linear.weight
    saved = weight.detach().clone()
    with torch.no_grad():
        weight.zero_()
    trainer._load_from_checkpoint(folder)
    assert trainer.model[-1] is dense and dense.linear.weight is weight
    torch.testing.assert_close(weight, saved, check_stride = False)
    assert weight.requires_grad is not frozen
    held = any(weight is p for group in trainer.optimizer.param_groups for p in group["params"])
    assert held is not frozen


@pytest.mark.parametrize("change", ["shape", "activation"])
def test_resuming_takes_another_projection_from_the_checkpoint(base_dir, tmp_path, change):
    from sentence_transformers.models import Dense

    trainer, dense, folder = _with_projection(base_dir, tmp_path)
    saved = dense.linear.weight.detach().clone()
    act = torch.nn.Tanh() if change == "activation" else torch.nn.Identity()
    other = Dense(16, 4 if change == "shape" else 8, bias = False, activation_function = act)
    trainer.model[len(trainer.model) - 1] = other
    trainer._load_from_checkpoint(folder)
    now = trainer.model[-1]
    assert now is not other and isinstance(now.activation_function, torch.nn.Identity)
    torch.testing.assert_close(now.linear.weight, saved)
