# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1] / "unsloth"
LIMIT = 30_000
# In a new process, as a user does it, with nothing of Unsloth in it.
RELOAD = """
import sys, torch, transformers
logits = []
for folder in sys.argv[1:]:
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        folder, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    logits.append(model(torch.arange(8)[None]).logits)
    assert torch.isfinite(logits[-1]).all()
assert torch.equal(*logits)
"""


def _model():
    config = transformers.LlamaConfig(
        vocab_size = 65,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 64,
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config).to(torch.bfloat16)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"t{i}": i for i in range(64)}
    vocab["<unk>"] = 64
    tok = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(tokenizer_object = tok, unk_token = "<unk>")


def _files(folder):
    """{file name: bytes of its tensors}. The size limit does not count the header."""
    sizes, names = {}, {}
    for path in Path(folder).glob("*model*"):
        if path.suffix == ".safetensors":
            with open(path, "rb") as file:
                header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
            header.pop("__metadata__", None)
            sizes[path.name] = max(x["data_offsets"][1] for x in header.values())
            names.update(dict.fromkeys(header, path.name))
        elif path.suffix == ".bin":
            state = torch.load(path, weights_only = False)
            sizes[path.name] = sum(map(_bytes, state.values()))
            names.update(dict.fromkeys(state, path.name))
    indexes = list(Path(folder).glob("*.index.json"))
    assert len(indexes) == (len(sizes) > 1)
    for index in indexes:
        assert json.loads(index.read_text())["weight_map"] == names
    return sizes


def _bytes(tensor):
    # A TorchAO tensor gives the size it would have without quantization.
    if type(tensor) in (torch.Tensor, torch.nn.Parameter):
        return tensor.nbytes
    return sum(_bytes(getattr(tensor, name)) for name in tensor.__tensor_flatten__()[0])


def _in_small_files(folder, limit = LIMIT):
    sizes = _files(folder)
    assert len(sizes) > 2, sizes
    assert max(sizes.values()) <= limit, sizes


def _reloads_alike(one, other):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "-1", PYTHONSAFEPATH = "1")
    subprocess.run([sys.executable, "-c", RELOAD, str(one), str(other)], check = True, env = env)


@pytest.fixture
def real_save():
    pytest.importorskip("unsloth_zoo")
    import unsloth.save
    return unsloth.save


@pytest.fixture
def save(monkeypatch, real_save):
    def merge(model, tokenizer, save_directory, **kwargs):
        model.save_pretrained(save_directory)
        tokenizer.save_pretrained(save_directory)

    monkeypatch.setattr(real_save, "unsloth_generic_save", merge)
    return real_save


@pytest.mark.parametrize("kind", ["fp8", "int8"])
def test_torchao_export(tmp_path, save, kind):
    pytest.importorskip("torchao")
    from packaging.version import Version

    def export(size, name):
        return save._unsloth_save_torchao(
            _model(),
            str(tmp_path / name),
            _tokenizer(),
            kind = kind,
            suffix = f"torchao-{kind}",
            max_shard_size = size,
        )

    folders = {size: export(size, f"out-{size}") for size in (LIMIT, "30KB", None)}
    _in_small_files(folders[LIMIT])
    assert _files(folders["30KB"]) == _files(folders[LIMIT])
    assert len(_files(folders[None])) == 1
    # Into the folder of the other layout: no file and no index of it is left.
    for size, name in ((None, f"out-{LIMIT}"), (LIMIT, f"out-{LIMIT}"), (LIMIT, "out-None")):
        assert _files(export(size, name)) == _files(folders["30KB" if size else None])
    folders[None] = export(None, "out-None")
    if kind == "fp8" and Version(transformers.__version__) < Version("5"):
        return  # Transformers 4 cannot read TorchAO's FP8 safetensors, whatever their size.
    _reloads_alike(folders[LIMIT], folders[None])


@pytest.mark.parametrize("method", ["merged_4bit_forced", "merged_16bit"])
@pytest.mark.parametrize("new_zoo", [True, False])
def test_the_limit_reaches_the_4bit_merge(tmp_path, monkeypatch, real_save, method, new_zoo):
    peft = pytest.importorskip("peft")
    from unsloth_zoo import saving_utils

    seen = []

    def merge(
        get_model_name,
        max_shard_size = None,
        **kwargs,
    ):
        seen.append(max_shard_size)

    def older(get_model_name, **kwargs):
        assert "max_shard_size" not in kwargs
        seen.append(None)

    monkeypatch.setattr(saving_utils, "merge_and_overwrite_lora", merge if new_zoo else older)
    model = peft.get_peft_model(_model(), peft.LoraConfig(target_modules = ["q_proj"]))
    real_save.unsloth_generic_save(
        model, None, str(tmp_path / "out"), save_method = method, max_shard_size = "3MB"
    )
    # A 16-bit merge keeps the files of the base model.
    assert seen == [3 * 10**6 if new_zoo and "4bit" in method else None]


def test_sizes(real_save):
    _shard_bytes = real_save._shard_bytes
    want = {
        "3MB": 3e6,
        "1.5 gb": 1.5e9,
        "1TB": 1e12,
        "5GiB": 5 * 2**30,
        " 7KB ": 7e3,
        "123": 123,
        4: 4,
    }
    want.update({None: 5e9, 0: 5e9, "0": 5e9, "0GB": 5e9})
    assert {size: _shard_bytes(size) for size in want} == want
    for wrong in ("", "GB", "5XB", "-1GB", "1.2.3GB"):
        with pytest.raises(ValueError, match = "is not a size"):
            _shard_bytes(wrong)


@pytest.mark.parametrize("kind", ["torchao", "compressed_tensors"])
def test_a_wrong_size_fails_before_the_merge(tmp_path, monkeypatch, save, kind):
    monkeypatch.setattr(save, "unsloth_generic_save", lambda **kwargs: pytest.fail("merged"))
    given = (
        dict(kind = "fp8")
        if kind == "torchao"
        else dict(scheme = "FP8_DYNAMIC", needs_calibration = False)
    )
    if kind == "torchao":
        pytest.importorskip("torchao")
    with pytest.raises(ValueError, match = "is not a size"):
        getattr(save, f"_unsloth_save_{kind}")(
            _model(), str(tmp_path / "out"), None, suffix = "x", max_shard_size = "5 gigs", **given
        )


@pytest.mark.parametrize("push", [False, True])
@pytest.mark.parametrize("size, want", [("1.5GB", 15 * 10**8), (4096, 4096), (None, 5 * 10**9)])
def test_the_limit_reaches_llm_compressor(tmp_path, monkeypatch, save, size, want, push):
    import unsloth.models.quantized_base_export as quantized_base_export

    seen = []

    def quantize(cmd, env, local_dir, out_dir, calib):
        seen.append(int(cmd[cmd.index("--max-shard-size") + 1]))
        Path(out_dir).mkdir(parents = True, exist_ok = True)
        Path(out_dir, "config.json").write_text(json.dumps({"quantization_config": {}}))

    def merge(**kwargs):
        Path(kwargs["save_directory"]).mkdir(parents = True, exist_ok = True)

    class Api:
        def __init__(self, token = None):
            pass

        def create_repo(self, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return types.SimpleNamespace(private = True)

        def upload_folder(self, **kwargs):
            pass

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr(save, "_temporary_merge_parent", lambda beside = None: str(tmp_path))
    monkeypatch.setattr(save, "_compressed_quantize_pythonpath", lambda: "/somewhere")
    monkeypatch.setattr(save, "_lora_factors_for_rounding", lambda model, folder: None)
    monkeypatch.setattr(save, "unsloth_generic_save", merge)
    monkeypatch.setattr(save, "_run_compressed_quantize", quantize)
    monkeypatch.setattr(quantized_base_export, "refuse_packed_merge", lambda *a, **k: None)
    save._unsloth_save_compressed_tensors(
        types.SimpleNamespace(config = types.SimpleNamespace(model_type = "llama")),
        str(tmp_path / "out"),
        None,
        "FP8_DYNAMIC",
        False,
        "FP8-Dynamic",
        push_to_hub = push,
        token = "x",
        max_shard_size = size,
    )
    assert seen == [want]


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16"])
@pytest.mark.parametrize("from_files", [True, False])
def test_llm_compressor_export(tmp_path, from_files, scheme):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "-1", PYTHONSAFEPATH = "1")
    env["UNSLOTH_COMPRESSED_EXPORT_FROM_FILES"] = str(int(from_files))
    # Not here: the stub other tests put in place of Triton stops the import.
    found = subprocess.run([sys.executable, "-c", "import llmcompressor"], env = env)
    if found.returncode:
        pytest.skip("llm-compressor is missing")
    from compressed_tensors import compressors

    if from_files and not hasattr(compressors, "compress_module"):
        pytest.skip("this llm-compressor cannot pack one layer: the export loads the model")
    _model().save_pretrained(tmp_path / "m")
    _tokenizer().save_pretrained(tmp_path / "m")
    for out, more in (("small", ["--max-shard-size", str(LIMIT)]), ("whole", [])):
        cmd = [sys.executable, str(ROOT / "_compressed_quantize.py"), "--scheme", scheme, *more]
        cmd += ["--model", str(tmp_path / "m"), "--out", str(tmp_path / out)]
        said = subprocess.run(cmd, env = env, check = True, stdout = subprocess.PIPE, text = True)
        assert ("one at a time from the files" in said.stdout) == from_files
    _in_small_files(tmp_path / "small")
    assert len(_files(tmp_path / "whole")) == 1
    _reloads_alike(tmp_path / "small", tmp_path / "whole")
