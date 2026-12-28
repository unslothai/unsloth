# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""An FP8 / FP4 export reads the merged files layer by layer, and its files are those of an export of the loaded model."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1] / "unsloth"


def _load(name):
    spec = importlib.util.spec_from_file_location("from_files" + name[:-3], ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _llm_compressor():
    try:
        import llmcompressor  # noqa: F401
    except (ImportError, NotImplementedError):
        # Without Triton, the stub that the other tests install stops it. The export's own process has no stub.
        pytest.skip("llm-compressor is missing, or cannot be imported beside the Triton stub")
    from compressed_tensors import compressors
    if not hasattr(compressors, "compress_module"):
        pytest.skip("llm-compressor before 0.11 cannot pack one layer: the export loads the model")


child, shards = _load("_compressed_quantize.py"), _load("_compressed_shards.py")


def _folder(path, *files):
    path.mkdir(exist_ok = True)
    for i, tensors in enumerate(files):
        save_file(
            tensors, path / ("model.safetensors" if len(files) == 1 else f"part-{i}.safetensors")
        )
    return shards._Files(str(path))


def _read_all(files):
    return {name: files.read(name) for name in files.where}


def _experts(kind, count):
    """A model with one layer of stacked experts of the class name `kind`."""

    def init(self):
        nn.Module.__init__(self)
        self.gate_up_proj = nn.Parameter(torch.empty(count, 1, 1, device = "meta"))

    root = nn.Module()
    root.model = nn.Module()
    root.model.layers = nn.ModuleList([nn.Module()])
    root.model.layers[0].mlp = nn.Module()
    root.model.layers[0].mlp.experts = type(kind, (nn.Module,), {"__init__": init})()
    return root


def test_stacked_experts_are_read_as_one_matrix_each(tmp_path, capsys):
    experts, outer, inner = 3, 8, 5
    gate, up = torch.randn(2, experts, inner, outer)
    down = torch.randn(experts, outer, inner)
    key = "model.layers.0.mlp.experts"
    tensors = {
        "a": torch.ones(2),
        f"{key}.gate_up_proj": torch.cat([gate, up], 1),
        f"{key}.down_proj": down,
    }
    files = _folder(tmp_path / "m", tensors)
    with pytest.raises(shards.CannotStream, match = "OtherExperts"):
        shards._add_experts(_experts("OtherExperts", experts), files)
    # GPT-OSS is only loaded with its stacks.
    net = _experts("GptOssExperts", experts)
    assert shards._add_experts(net, files) == [key]
    assert "stay in 16 bits" in capsys.readouterr().out
    assert not [m for m in net.modules() if isinstance(m, nn.Linear)] and set(files.where) == set(
        tensors
    )
    net = _experts("Gemma4TextExperts", experts)
    assert shards._add_experts(net, files) == []
    linear = {n: m for n, m in net.named_modules() if isinstance(m, nn.Linear)}
    got = _read_all(files)
    assert len(linear) == 9 and len(got) == 1 + 9 and torch.equal(got["a"], tensors["a"])
    for i in range(experts):
        for name, want in (("gate_proj", gate[i]), ("up_proj", up[i]), ("down_proj", down[i])):
            weight = got[f"{key}.{i}.{name}.weight"]
            assert (
                torch.equal(weight, want) and files.shapes[f"{key}.{i}.{name}.weight"] == want.shape
            )
            assert linear[f"{key}.{i}.{name}"].weight.shape == want.shape


@pytest.mark.parametrize(
    "kind, turned",
    [
        ("Llama4TextExperts", True),
        ("Qwen3VLMoeTextExperts", True),
        ("Qwen3VLMoeTextExperts", False),
    ],
)
@pytest.mark.parametrize("outer, inner", [(8, 5), (8, 4), (6, 6)])
def test_stacks_with_turned_matrices(tmp_path, kind, turned, outer, inner):
    gate, up = torch.randn(2, 3, inner, outer)
    down, key = torch.randn(3, outer, inner), "model.layers.0.mlp.experts"
    stacks = {f"{key}.gate_up_proj": torch.cat([gate, up], 1), f"{key}.down_proj": down}
    if turned:
        stacks = {name: x.mT.contiguous() for name, x in stacks.items()}
    files = _folder(tmp_path / "m", stacks)
    assert shards._add_experts(_experts(kind, 3), files) == []
    got = _read_all(files)
    assert len(got) == 9
    try:
        for name, matrix in got.items():
            assert torch.equal(files.read(name, max_rows = 2), matrix[:2])
    finally:
        files.close()
    for i in range(3):
        for name, want in (("gate_proj", gate[i]), ("up_proj", up[i]), ("down_proj", down[i])):
            assert torch.equal(got[f"{key}.{i}.{name}.weight"], want)
    if not turned:
        turned_only = _folder(tmp_path / "n", stacks)
        with pytest.raises(shards.CannotStream, match = "Llama4TextExperts"):
            shards._add_experts(_experts("Llama4TextExperts", 3), turned_only)


def test_only_the_files_of_the_checkpoint_are_read(tmp_path):
    folder = tmp_path / "m"
    old = {"b": torch.ones(1), "old": torch.ones(1)}
    index = folder / "model.safetensors.index.json"
    folder.mkdir()
    save_file(old, folder / "adapter_model.safetensors")
    with pytest.raises(shards.CannotStream, match = "no safetensors"):
        shards._Files(str(folder))
    index.write_text(
        json.dumps({"weight_map": {"a": "part-0.safetensors", "b": "part-1.safetensors"}})
    )
    files = _folder(folder, {"a": torch.zeros(1), "b": torch.ones(1)}, {"b": torch.zeros(1)})
    assert {k: v.item() for k, v in _read_all(files).items()} == {"a": 0, "b": 0}
    index.write_text(json.dumps({"weight_map": {"c": "part-0.safetensors"}}))
    with pytest.raises(shards.CannotStream, match = "do not have"):
        shards._Files(str(folder))


@pytest.mark.parametrize(
    "name", ["../x.safetensors", "a/x.safetensors", "a\\x.safetensors", "..", "", "C:x", "gone"]
)
def test_an_index_cannot_name_a_file_elsewhere(tmp_path, name):
    folder = tmp_path / "m"
    (folder / "a").mkdir(parents = True)
    for place in (tmp_path, folder / "a"):
        save_file({"w": torch.ones(1)}, place / "x.safetensors")
    index = folder / "model.safetensors.index.json"
    for bad in (name, str(tmp_path / "x.safetensors")):
        index.write_text(json.dumps({"weight_map": {"w": bad}}))
        with pytest.raises(shards.CannotStream, match = "not a file of"):
            shards._Files(str(folder))
    index.write_text(json.dumps({"weight_map": {"w": 1}}))
    with pytest.raises(shards.CannotStream, match = "damaged"):
        shards._Files(str(folder))


def _link(link, target):
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("no links here")


@pytest.mark.parametrize("name", ["model.safetensors", "part.safetensors"])
def test_a_link_out_of_the_folder_is_not_followed(tmp_path, name):
    folder = tmp_path / "m"
    folder.mkdir()
    save_file({"w": torch.ones(1)}, tmp_path / "x.safetensors")
    _link(folder / name, tmp_path / "x.safetensors")
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": name}}))
    with pytest.raises(shards.CannotStream, match = "not a file of"):
        shards._Files(str(folder))


_A = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
_B = {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}


@pytest.mark.parametrize(
    "change",
    [
        {"data_offsets": [8, 1 << 50]},
        {"data_offsets": [4, 8]},
        {"data_offsets": [12, 16]},
        {"data_offsets": [8, 4]},
        {"data_offsets": [-4, 0]},
        {"data_offsets": [8.0, 12]},
        {"data_offsets": [8]},
        {"shape": [1 << 60]},
        {"shape": [-1]},
        {"shape": [True]},
        {"shape": None},
        {"dtype": "F64"},
        {"dtype": "X"},
        {"dtype": []},
    ],
)
def test_a_header_that_does_not_fit_its_file_is_refused(tmp_path, change):
    def write(
        header,
        size = None,
        data = b"0" * 12,
    ):
        text = header if isinstance(header, bytes) else json.dumps(header).encode()
        size = len(text) if size is None else size
        (tmp_path / "model.safetensors").write_bytes(size.to_bytes(8, "little") + text + data)

    write({"a": _A, "b": _B, "__metadata__": {"format": "pt"}})
    assert shards._Files(str(tmp_path)).read("b").shape == (1,)
    write({"a": _A, "b": _B | change})
    with pytest.raises(shards.CannotStream):
        shards._Files(str(tmp_path))
    for bad in (dict(size = 1 << 62), dict(size = 0), dict(data = b"0" * 11), dict(data = b"0" * 13)):
        write({"a": _A, "b": _B}, **bad)
        with pytest.raises(shards.CannotStream, match = "damaged"):
            shards._Files(str(tmp_path))
    for bad in (b"[]", b"{", b"\xff\xff", b"[" * 100000, b'{"a": 1}'):
        write(bad)
        with pytest.raises(shards.CannotStream, match = "damaged"):
            shards._Files(str(tmp_path))


def test_files_are_split_and_named_like_a_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(shards, "SHARD_BYTES", 100)
    tensors = {f"w{i}": torch.full((10,), float(i)) for i in range(5)}
    for variant, first in (("", "model-00001-of-00003"), ("fp8", "model.fp8-00001-of-00003")):
        out = tmp_path / f"o{variant}"
        writer = shards._Writer(str(out), variant, 4000)
        for name, tensor in tensors.items():
            writer.add(name, tensor)
        writer.finish()
        index = "model.safetensors.index" + (".fp8" if variant else "") + ".json"
        assert {p.name for p in out.iterdir()} == {
            f"{first.replace('00001', f'0000{i}')}.safetensors" for i in (1, 2, 3)
        } | {index}
        places = json.loads((out / index).read_text())
        assert places["metadata"]["total_size"] == 200
        for name, file in places["weight_map"].items():
            assert torch.equal(load_file(out / file)[name], tensors[name])
        # Fewer files the next time, beside another variant's.
        other = out / "model.int8.safetensors"
        other.write_bytes(b"")
        writer = shards._Writer(str(out), variant, 4000)
        writer.add("w0", tensors["w0"])
        writer.finish()
        assert {p.name for p in out.iterdir()} == {
            first.split("-0")[0] + ".safetensors",
            other.name,
        }
    # A failed export leaves nothing, also in the middle of a file or when the header is too long.
    writer = shards._Writer(str(tmp_path / "one"), "", 100)
    writer.add("a", torch.zeros(20))
    writer.add("b", torch.zeros(20))
    with pytest.raises(ValueError, match = "header"):
        writer.finish()
    writer.abandon()
    assert not list((tmp_path / "one").iterdir())


def test_every_type_is_written_and_read_as_it_is(tmp_path):
    values = torch.randint(0, 2, (3, 4))
    tensors = {name: values.to(getattr(torch, dtype)) for name, dtype in shards._DTYPES.items()}
    tensors |= {
        "empty": torch.zeros(0, 3),
        "one": torch.tensor(2.0),
        "part": torch.arange(12.0).reshape(3, 4)[:, 1:3],
    }
    writer = shards._Writer(str(tmp_path), "", 5000)
    for name, tensor in tensors.items():
        writer.add(name, tensor)
    writer.finish()
    own = _read_all(shards._Files(str(tmp_path)))
    with safe_open(tmp_path / "model.safetensors", "pt") as file:
        assert file.metadata() == {"format": "pt"} and set(file.keys()) == set(tensors)
        for name, tensor in tensors.items():
            for got in (file.get_tensor(name), own[name]):
                assert got.dtype == tensor.dtype and got.shape == tensor.shape
                assert torch.equal(got, tensor), name


def _model(names, scheme):
    root = nn.Module()
    for name, layer in names.items():
        *path, last = name.split(".")
        parent = root
        for part in path:
            if part not in parent._modules:
                parent.add_module(part, nn.Module())
            parent = parent._modules[part]
        parent.add_module(last, layer)
        if scheme is not None and last.endswith("_proj"):
            layer.quantization_scheme = scheme
    return root


def test_the_layers_come_from_the_model_not_from_names(tmp_path):
    scheme = types.SimpleNamespace(weights = 1)
    meta = {"device": "meta", "bias": False}
    names = {
        "model.language_model.layers.0.q_proj": nn.Linear(32, 8, **meta),
        "model.vision_tower.encoder.layers.0.q_proj": nn.Linear(16, 8, **meta),
        "model.language_model.embed": nn.Embedding(4, 32, device = "meta"),
    }
    tensors = {
        # The prefixes of an older checkpoint.
        "language_model.model.layers.0.q_proj.weight": torch.zeros(8, 32),
        "vision_tower.vision_model.encoder.layers.0.q_proj.weight": torch.zeros(8, 16),
        "language_model.model.embed.weight": torch.zeros(4, 32),
        "mtp.layers.0.k_proj.weight": torch.zeros(8, 16),
    }
    files = _folder(tmp_path / "m", tensors)
    taken, todo, ignore = shards.plan(_model(names, scheme), files)
    assert taken == {
        "language_model.model.layers.0.q_proj.weight": "model.language_model.layers.0.q_proj",
        "vision_tower.vision_model.encoder.layers.0.q_proj.weight": "model.vision_tower.encoder.layers.0.q_proj",
    }
    # Not in the model class: it stays in 16 bits and the config says so.
    assert ignore == ["mtp.layers.0.k_proj"]
    for change, why in (
        ({"model.language_model.layers.0.o_proj": nn.Linear(16, 8, **meta)}, "no weight for"),
        ({"model.language_model.layers.0.q_proj": nn.Linear(16, 8, **meta)}, "the model has"),
    ):
        with pytest.raises(shards.CannotStream, match = why):
            shards.plan(_model(names | change, scheme), files)
    names = {"model.language_model.layers.0.q_proj": nn.Linear(32, 8, **meta)}
    with pytest.raises(shards.CannotStream, match = "no layer"):
        shards.plan(_model(names, None), files)


def test_a_layer_that_does_not_divide_into_groups_stays_in_16_bits(monkeypatch, capsys):
    weights = types.SimpleNamespace(group_size = 16)
    fake = types.ModuleType("compressed_tensors.quantization")
    fake.preset_name_to_scheme = lambda name, targets: types.SimpleNamespace(weights = weights)
    monkeypatch.setitem(sys.modules, "compressed_tensors", types.ModuleType("compressed_tensors"))
    monkeypatch.setitem(sys.modules, "compressed_tensors.quantization", fake)
    model = nn.ModuleDict({"patch": nn.Linear(1176, 8), "proj": nn.Linear(32, 8)})
    # Left alone already.
    model["mtp"], model["lm_head"] = nn.Linear(9, 8), nn.Linear(9, 8)
    patterns = child.compressed_ignore_patterns(None)
    assert child._ignored_layers(None, model, "NVFP4A16") == patterns + ["patch"]
    assert "1 layers stay in 16 bits" in capsys.readouterr().out
    weights.group_size = None
    assert child._ignored_layers(None, model, "FP8_DYNAMIC") == patterns
    assert capsys.readouterr().out == ""


_LATENT = dict(
    num_key_value_heads = 2,
    qk_nope_head_dim = 16,
    qk_rope_head_dim = 16,
    v_head_dim = 32,
    kv_lora_rank = 32,
    q_lora_rank = 32,
    n_shared_experts = 1,
    index_n_heads = 2,
    index_head_dim = 32,
    index_topk = 4,
)
_MOE = {
    "gpt_oss": dict(num_local_experts = 3, num_experts_per_tok = 2),
    "mixtral": dict(num_local_experts = 3, num_experts_per_tok = 2),
    "granitemoe": dict(num_local_experts = 3, num_experts_per_tok = 2),
    "llama4_text": dict(
        num_local_experts = 3,
        num_experts_per_tok = 2,
        intermediate_size_mlp = 64,
        interleave_moe_layer_step = 1,
    ),
    "deepseek_v4": dict(
        _LATENT, moe_intermediate_size = 32, n_routed_experts = 3, num_experts_per_tok = 2
    ),
    "deepseek_v41": dict(
        _LATENT,
        moe_intermediate_size = 32,
        n_routed_experts = 3,
        num_experts_per_tok = 2,
        first_k_dense_replace = 0,
        o_lora_rank = 32,
        o_groups = 2,
        sliding_window = 16,
        compress_ratios = [0, 0],
        kv_source_layer_ids = [],
        index_source_layer_ids = [],
        candidate_source_layer_id = 0,
        engram_layer_ids = (),
        dspark_noise_token_id = None,
        image_token_id = None,
    ),
    "muse_glimmer_text": dict(
        num_key_value_heads = 2,
        sliding_window = 16,
        layer_types = ["sliding_attention", "full_attention"],
    ),
    "qwen3": {},
    "falcon": {},
}


def _tiny(
    folder,
    kind,
    dtype = torch.bfloat16,
    **more,
):
    transformers = pytest.importorskip("transformers")
    shared = dict(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        tie_word_embeddings = False,
        pad_token_id = 0,
    )
    moe = dict(moe_intermediate_size = 32, num_experts = 3, num_experts_per_tok = 2)
    moe = _MOE.get(kind, moe)
    if kind == "falcon":
        del shared["head_dim"]  # computed
    config = transformers.AutoConfig.for_model(kind, **(shared | moe | more))
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config).to(dtype)
    with torch.no_grad():
        for param in model.parameters():
            if not param.isfinite().all() or param.abs().max() > 100:
                param.normal_(std = 0.02)  # some classes leave a weight as it was allocated
    model.save_pretrained(folder)
    return model


def _run(
    monkeypatch,
    folder,
    out,
    scheme,
    *flags,
    from_files = True,
):
    monkeypatch.setenv("UNSLOTH_COMPRESSED_EXPORT_FROM_FILES", str(int(from_files)))
    argv = ["x", "--model", str(folder), "--scheme", scheme, "--out", str(out), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    child.main()
    tensors = {}
    for path in out.glob("*.safetensors"):
        tensors.update(load_file(path))
    return tensors, json.loads((out / "config.json").read_text())


def _same(a, b):
    assert a.keys() == b.keys()
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, name
        assert torch.equal(
            a[name].reshape(-1).view(torch.uint8), b[name].reshape(-1).view(torch.uint8)
        ), name


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16", "MXFP8"])
@pytest.mark.parametrize("kind", ["qwen3", "qwen3_moe"])
def test_the_files_are_those_of_the_loaded_model(tmp_path, monkeypatch, capsys, kind, scheme):
    _llm_compressor()
    from compressed_tensors.quantization import is_preset_scheme

    if not is_preset_scheme(scheme):
        pytest.skip(f"no {scheme} in this compressed-tensors")
    # A merge on a card without bf16 is in fp16.
    _tiny(tmp_path / "m", kind, torch.float16 if scheme == "FP8_DYNAMIC" else torch.bfloat16)
    want, config = _run(monkeypatch, tmp_path / "m", tmp_path / "a", scheme, from_files = False)
    assert "from the files" not in capsys.readouterr().out
    got, new_config = _run(monkeypatch, tmp_path / "m", tmp_path / "b", scheme)
    assert "one at a time from the files" in capsys.readouterr().out
    _same(got, want)
    assert new_config["quantization_config"] == config["quantization_config"]


@pytest.mark.skipif(
    importlib.util.find_spec("llmcompressor") is None, reason = "llm-compressor is not installed"
)
def test_the_export_in_its_own_process(tmp_path):
    """As `save_pretrained_merged` runs it, and the environment variable brings the old way back."""
    _tiny(tmp_path / "m", "qwen3")
    tensors = {}
    for from_files in ("1", "0"):
        out = tmp_path / from_files
        run = subprocess.run(
            [sys.executable, str(ROOT / "_compressed_quantize.py"), "--model", str(tmp_path / "m")]
            + ["--scheme", "FP8_DYNAMIC", "--out", str(out)],
            env = {**os.environ, "UNSLOTH_COMPRESSED_EXPORT_FROM_FILES": from_files},
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        assert run.returncode == 0, run.stdout + run.stderr
        streamed = "one at a time from the files" in run.stdout
        too_old = "this llm-compressor cannot do it" in run.stdout
        assert (streamed or too_old) is (from_files == "1"), run.stdout
        tensors[from_files] = load_file(out / "model.safetensors")
    _same(tensors["1"], tensors["0"])


@pytest.mark.parametrize("full", [False, True])
def test_a_lora_is_kept_and_a_full_card_does_not_stop_it(tmp_path, monkeypatch, capsys, full):
    _llm_compressor()
    monkeypatch.setattr(shards, "_quantize", shards._quantize)
    _tiny(tmp_path / "m", "qwen3")
    # A base that already was FP8, plus a LoRA too small for round to nearest.
    base, _ = _run(monkeypatch, tmp_path / "m", tmp_path / "fp8", "FP8_DYNAMIC")
    tensors = load_file(tmp_path / "m" / "model.safetensors")
    name = "model.layers.0.mlp.up_proj"
    on_grid = base[f"{name}.weight"].float() * base[f"{name}.weight_scale"].float()
    torch.manual_seed(1)
    A, B = torch.randn(4, 64), torch.randn(128, 4)
    B *= 0.002 * on_grid.norm() / (B @ A).norm()
    tensors[f"{name}.weight"] = (on_grid + B @ A).to(torch.bfloat16)
    save_file(tensors, tmp_path / "m" / "model.safetensors", metadata = {"format": "pt"})
    save_file({f"{name}.lora_A": A, f"{name}.lora_B": B}, tmp_path / "lora.safetensors")
    lora = ("--lora", str(tmp_path / "lora.safetensors"))
    if full:
        # As a card with no room: every layer goes to the CPU, and after three of them the card is left alone.
        tried = []
        real = _load("_compressed_shards.py")
        quantize = real._quantize

        def fails(names, todo, files, device, keep_lora):
            tried.append(device.type)
            if device.type != "cpu":
                raise torch.OutOfMemoryError("out of memory")
            return quantize(names, todo, files, device, keep_lora)

        real._quantize = fails
        monkeypatch.setattr(child, "_shards", lambda: real)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    got, _ = _run(monkeypatch, tmp_path / "m", tmp_path / "new", "FP8_DYNAMIC", *lora)
    said = capsys.readouterr().out
    assert "rounded them so that the LoRA is kept" in said
    if full:
        assert tried.count("cuda") == 3 and "the card was full, so 14 of 14 layers" in said
        monkeypatch.undo()
    new = got[f"{name}.weight"].float() * got[f"{name}.weight_scale"].float()
    share = ((new - on_grid) * (B @ A)).sum() / (B @ A).square().sum()
    assert 0.8 < share < 1.2
    want, _ = _run(
        monkeypatch, tmp_path / "m", tmp_path / "old", "FP8_DYNAMIC", *lora, from_files = False
    )
    _same(got, want)


def test_a_failed_export_leaves_no_files_and_loads_the_model(tmp_path, monkeypatch, capsys):
    _llm_compressor()
    _tiny(tmp_path / "m", "qwen3")
    real = _load("_compressed_shards.py")
    monkeypatch.setattr(real, "SHARD_BYTES", 1000)
    quantize, calls = real._quantize, []

    def fails(*args):
        calls.append(1)
        if len(calls) == 5:
            raise ValueError("no such luck")
        return quantize(*args)

    monkeypatch.setattr(real, "_quantize", fails)
    monkeypatch.setattr(child, "_shards", lambda: real)
    got, config = _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC")
    said = capsys.readouterr().out
    assert "loading the whole model for this export" in said and "no such luck" in said
    assert sorted(p.name for p in (tmp_path / "o").glob("*.safetensors")) == ["model.safetensors"]
    with safe_open(tmp_path / "o" / "model.safetensors", "pt") as file:
        assert file.metadata() == {"format": "pt"}
    assert got and config["quantization_config"]["format"] == "float-quantized"


@pytest.mark.parametrize("size", [32, 128])
def test_int4_export_restores_the_original_groups(tmp_path, monkeypatch, capsys, size):
    _llm_compressor()
    folder = tmp_path / "m"
    _tiny(
        folder, "qwen3", hidden_size = 128, head_dim = 64, intermediate_size = 192 if size == 32 else 256
    )
    path = folder / "model.safetensors"
    weights = load_file(path)
    scales = {}
    for name, weight in weights.items():
        if not name.endswith("_proj.weight"):
            continue
        groups = weight.float().reshape(len(weight), -1, size)
        scale = (groups.abs().amax(-1) / 7.5).bfloat16()
        scales[name + "_scale"] = scale
        codes = (groups / scale[..., None]).round().clamp(-8, 7)
        weights[name] = (codes * scale[..., None]).reshape_as(weight).bfloat16()
    save_file(weights, path, metadata = {"format": "pt"})
    streamed, config = _run(monkeypatch, folder, tmp_path / "files", "W4A16")
    assert "one at a time from the files" in capsys.readouterr().out
    loaded, other = _run(monkeypatch, folder, tmp_path / "loaded", "W4A16", from_files = False)
    _same(streamed, loaded)
    assert config["quantization_config"] == other["quantization_config"]
    groups = config["quantization_config"]["config_groups"]
    assert next(iter(groups.values()))["weights"]["group_size"] == size
    assert len(scales) == 14
    for name, expected in scales.items():
        assert torch.equal(streamed[name], expected), name


def test_an_odd_width_does_not_stop_a_block_format(tmp_path, monkeypatch):
    """Before, llm-compressor refused the whole export."""
    _llm_compressor()
    _tiny(tmp_path / "m", "qwen3", intermediate_size = 100)
    got = {}
    for name in ("files", "model"):
        got[name] = _run(
            monkeypatch, tmp_path / "m", tmp_path / name, "NVFP4A16", from_files = name == "files"
        )
    _same(got["files"][0], got["model"][0])
    config = got["files"][1]["quantization_config"]
    assert config == got["model"][1]["quantization_config"]
    assert "model.layers.1.mlp.down_proj" in config["ignore"]
    assert "model.layers.1.mlp.down_proj.weight" in got["files"][0]
    assert "model.layers.1.mlp.up_proj.weight_packed" in got["files"][0]


def test_a_gpt_oss_export_can_be_loaded(tmp_path, monkeypatch, capsys):
    """Under Transformers 5 llm-compressor writes one matrix per expert, and the loader then makes up random experts."""
    _llm_compressor()
    transformers = pytest.importorskip("transformers")
    _tiny(tmp_path / "m", "gpt_oss")
    tensors, config = _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC")
    assert "one at a time from the files" in capsys.readouterr().out
    before = load_file(tmp_path / "m" / "model.safetensors")
    stacks = [name for name in before if ".experts." in name]
    assert len(stacks) == 8 and all(torch.equal(tensors[x], before[x]) for x in stacks)
    assert tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    ignore = config["quantization_config"]["ignore"]
    names = ("model.layers.1.mlp.experts", "model.layers.1.mlp.experts.0.gate_proj")
    assert all(any(re.match(x[3:], n) for x in ignore if x.startswith("re:")) for n in names)
    load = transformers.AutoModelForCausalLM.from_pretrained
    _, info = load(tmp_path / "o", output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    if int(transformers.__version__.split(".")[0]) >= 5:
        with pytest.raises(RuntimeError, match = "merged_16bit"):
            _run(monkeypatch, tmp_path / "m", tmp_path / "p", "FP8_DYNAMIC", from_files = False)


def _loads_right(model, folder):
    """Every weight comes from the files, for the loader leaves random numbers where it finds none, and the model says the same."""
    transformers = pytest.importorskip("transformers")
    load = transformers.AutoModelForCausalLM.from_pretrained
    got, info = load(folder, output_loading_info = True, dtype = torch.bfloat16)
    assert not info["missing_keys"]
    assert all("input_global_scale" in x for x in info["unexpected_keys"])
    ids = torch.arange(1, 25)[None]
    with torch.no_grad():
        a, b = (x.eval()(input_ids = ids).logits.float().flatten() for x in (model, got))
    assert torch.nn.functional.cosine_similarity(a, b, dim = 0) > 0.95


def _transformers_5():
    transformers = pytest.importorskip("transformers")
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("Transformers 4 loads one matrix per expert")
    return transformers


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16"])
@pytest.mark.parametrize("kind", ["mixtral", "deepseek_v4", "llama4_text", "granitemoe"])
def test_experts_with_other_names_or_as_stacks_load(tmp_path, monkeypatch, capsys, kind, scheme):
    _llm_compressor(), _transformers_5()
    try:
        model = _tiny(tmp_path / "m", kind)
    except (KeyError, ValueError):
        pytest.skip(f"no {kind} in this Transformers")
    tensors, config = _run(monkeypatch, tmp_path / "m", tmp_path / "o", scheme)
    said = capsys.readouterr().out
    assert "one at a time from the files" in said
    _loads_right(model, tmp_path / "o")
    # vLLM reads the names of the original checkpoint, and Llama 4 also with its stacks split.
    source = {x.rpartition(".")[0] for x in load_file(tmp_path / "m" / "model.safetensors")}
    new = {x.rpartition(".")[0] for x in tensors} - source
    assert all(kind == "llama4_text" and ".experts." in x for x in new), new
    routers = [n for n, m in model.named_modules() if n.endswith(("mlp.gate", "router"))]
    assert not any(f"{x}.weight_scale" in tensors for x in routers)
    if kind == "granitemoe":
        assert "stay in 16 bits" in said and shards.experts_that_stay(model)
    else:
        assert sum(".experts." in x and x.endswith("weight_scale") for x in tensors) == 2 * 3 * 3
        assert shards.experts_that_stay(model) == []
        assert "lm_head" in config["quantization_config"]["ignore"]


@pytest.mark.parametrize("kind", ["mixtral", "deepseek_v4"])
def test_experts_with_other_names_load_after_an_export_of_the_whole_model(
    tmp_path, monkeypatch, capsys, kind
):
    """As with calibration samples: llm-compressor gives its own names to the experts."""
    _llm_compressor(), _transformers_5()
    model = _tiny(tmp_path / "m", kind)
    run = lambda name, files: _run(
        monkeypatch, tmp_path / "m", tmp_path / name, "FP8_DYNAMIC", from_files = files
    )
    got, _ = run("o", False)
    assert "one at a time" not in capsys.readouterr().out
    want, _ = run("p", True)
    assert got.keys() == want.keys()
    _same(*({k: v for k, v in x.items() if ".experts." in k} for x in (got, want)))
    _loads_right(model, tmp_path / "o")


@pytest.mark.parametrize("from_files", [True, False])
def test_a_subclass_of_linear_that_only_multiplies_is_quantized(tmp_path, monkeypatch, from_files):
    """Falcon's `lm_head` is one too: unlisted, the loader waits for its scale and the model says NaN."""
    _llm_compressor(), _transformers_5()
    model = _tiny(tmp_path / "m", "falcon", tie_word_embeddings = False)
    assert shards.own_linears(model) == []
    tensors, config = _run(
        monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", from_files = from_files
    )
    assert sum(x.endswith("weight_scale") for x in tensors) == 2 * 4
    assert config["quantization_config"]["ignore"] == ["lm_head"]
    _loads_right(model, tmp_path / "o")


def test_the_index_of_a_variant_has_the_names_of_the_source(tmp_path, monkeypatch):
    _llm_compressor()
    transformers = _transformers_5()
    _tiny(tmp_path / "m", "mixtral")
    save = transformers.PreTrainedModel.save_pretrained
    small = lambda self, *args, **kwargs: save(self, *args, **{**kwargs, "max_shard_size": "20KB"})
    monkeypatch.setattr(transformers.PreTrainedModel, "save_pretrained", small)
    tensors, _ = _run(
        monkeypatch,
        *(tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", "--variant", "fp8"),
        from_files = False,
    )
    index = json.loads((tmp_path / "o" / "model.safetensors.index.fp8.json").read_text())
    assert index["weight_map"].keys() == tensors.keys()
    assert any(".experts.0.w3." in name for name in tensors)


def test_experts_that_only_load_as_stacks_are_not_split(tmp_path, monkeypatch):
    _llm_compressor(), _transformers_5()
    model = _tiny(tmp_path / "m", "granitemoe")
    with pytest.raises(RuntimeError, match = "granitemoe.*merged_16bit"):
        _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", from_files = False)
    with pytest.raises(RuntimeError, match = "nvfp4a16"):
        child.refuse_unloadable_experts(model)
    child.refuse_unloadable_experts(_tiny(tmp_path / "n", "mixtral"))


@pytest.mark.parametrize("kind", ["mixtral", "qwen3_moe"])
def test_an_export_whose_experts_nobody_finds_is_deleted(tmp_path, monkeypatch, kind):
    _llm_compressor(), _transformers_5()
    _tiny(tmp_path / "m", kind)
    changed = _load("_compressed_shards.py")
    monkeypatch.setattr(child, "_shards", lambda: changed)
    add = changed._Writer.add
    other = lambda name: re.sub(r"(\.experts\.\d+)\.(\w+)\.", r"\1.x\2.", name)
    monkeypatch.setattr(changed._Writer, "add", lambda self, name, x: add(self, other(name), x))
    with pytest.raises(RuntimeError, match = "random numbers.*merged_16bit"):
        _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC")
    assert not list((tmp_path / "o").glob("*.safetensors"))


@pytest.mark.parametrize("kind", ["muse_glimmer_text", "deepseek_v41"])
def test_model_classes_of_unsloth_are_exported_in_their_own_process(tmp_path, kind):
    """The process does not import unsloth, so it did not know them."""
    _llm_compressor(), _transformers_5()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text(json.dumps({"model_type": kind}))
    try:
        assert child._register_own_model(str(tmp_path / "m"))
        model = _tiny(tmp_path / "m", kind)
    except (ImportError, KeyError):
        pytest.skip(f"no {kind} with this Transformers")
    run = subprocess.run(
        [sys.executable, str(ROOT / "_compressed_quantize.py"), "--model", str(tmp_path / "m")]
        + ["--scheme", "FP8_DYNAMIC", "--out", str(tmp_path / "o"), "--is-vlm"],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "one at a time from the files" in run.stdout
    _loads_right(model, tmp_path / "o")


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16"])
def test_deepseek_v41_with_the_names_of_its_release_is_exported_and_loads(
    tmp_path, monkeypatch, scheme
):
    """A merged save writes `layers.0.ffn.experts.0.w1.weight`, without `model.`: the experts counted as lost."""
    _llm_compressor(), _transformers_5()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    try:
        assert child._register_own_model(str(tmp_path / "m"))
        model = _tiny(tmp_path / "m", "deepseek_v41")
    except (ImportError, KeyError):
        pytest.skip("no deepseek_v41 with this Transformers")
    path = tmp_path / "m" / "model.safetensors"
    tensors = {name.removeprefix("model."): x for name, x in load_file(path).items()}
    assert "layers.0.ffn.experts.0.w1.weight" in tensors
    save_file(tensors, path, metadata = {"format": "pt"})
    got, _ = _run(monkeypatch, tmp_path / "m", tmp_path / "o", scheme)
    assert sum(".experts." in x and x.endswith("weight_scale") for x in got) == 2 * 3 * 3
    _loads_right(model, tmp_path / "o")
    assert shards.lost_experts(model, tmp_path / "o") == []
    (path,) = (tmp_path / "o").glob("*.safetensors")
    save_file({x: y for x, y in got.items() if not x.startswith("layers.1.ffn.experts.")}, path)
    assert shards.lost_experts(model, tmp_path / "o") == [
        f"model.layers.1.mlp.experts.{x}" for x in ("gate_up_proj", "down_proj")
    ]


def test_deepseek_v41_leaves_packed_layers_alone_when_it_sets_up_missing_weights():
    modeling = pytest.importorskip("unsloth.models.deepseek_v41.modeling")
    packed = nn.Linear(4, 4)
    del packed.weight
    packed.weight_packed = nn.Parameter(torch.ones(4, 2, dtype = torch.uint8), requires_grad = False)
    config = types.SimpleNamespace(
        get_text_config = lambda: types.SimpleNamespace(initializer_range = 0.02)
    )
    holder = types.SimpleNamespace(config = config)
    modeling.DeepseekV41PreTrainedModel._init_weights(holder, packed)
    assert packed.weight_packed.eq(1).all()


@pytest.mark.parametrize("version, refused", [("4.57.6", False), ("5.27.1", True)])
def test_gpt_oss_with_calibration_samples(version, refused):
    assert child.gpt_oss_needs_its_stacks("gpt_oss", version) is refused
    assert not child.gpt_oss_needs_its_stacks("qwen3", version)
    assert not child.gpt_oss_needs_its_stacks(None, version)


def test_only_code_of_the_folder_itself_is_copied(tmp_path, monkeypatch):
    _llm_compressor()
    _tiny(tmp_path / "m", "qwen3")
    (tmp_path / "secret.txt").write_text("private")
    (tmp_path / "m" / "modeling_x.py").write_text("x = 1")
    (tmp_path / "m" / "folder.py").mkdir()
    _link(tmp_path / "m" / "linked.py", tmp_path / "secret.txt")
    _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", "--trust-remote-code")
    assert {p.name for p in (tmp_path / "o").glob("*.py")} == {"modeling_x.py"}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_export_bounds_reads_of_unquantized_tables(tmp_path, monkeypatch, capsys, dtype):
    _llm_compressor()
    folder = tmp_path / "m"
    _tiny(folder, "qwen3", dtype, vocab_size = 71)
    source = load_file(folder / "model.safetensors")
    monkeypatch.setattr(child, "_shards", lambda: shards)
    monkeypatch.setattr(shards, "_COPY_BYTES", 1024, raising = False)
    monkeypatch.setattr(shards, "SHARD_BYTES", 8192)
    reads = []
    original = shards._Files.read

    def read(files, key):
        reads.append(key)
        return original(files, key)

    monkeypatch.setattr(shards._Files, "read", read)
    got, _ = _run(monkeypatch, folder, tmp_path / "out", "FP8_DYNAMIC")
    assert "one at a time from the files" in capsys.readouterr().out
    assert reads
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        assert torch.equal(got[key], source[key].bfloat16())
        assert got[key].dtype == torch.bfloat16
        assert key not in reads, f"{key} was materialized in full"


def _on_a_disk(monkeypatch, tmp_path, room):
    """Counts the bytes of `tmp_path`: `room` are free at the start. Returns the most that was used at once."""
    real = _load("_compressed_shards.py")
    monkeypatch.setattr(real, "SHARD_BYTES", 60_000)
    monkeypatch.setattr(real, "_DISK_HEADROOM_BYTES", 20_000)  # the headers of small files
    monkeypatch.setattr(child, "_shards", lambda: real)

    def used():
        return sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())

    start, most = used(), [0]

    def disk_usage(path):
        most[0] = max(most[0], used() - start)
        return types.SimpleNamespace(free = start + room - used())

    begin = real._Writer._begin

    def counted(self, *args):
        disk_usage(None)
        begin(self, *args)

    monkeypatch.setattr(real._Writer, "_begin", counted)
    monkeypatch.setattr(real.shutil, "disk_usage", disk_usage)
    return real, most


def _in_shards(folder, kind = "qwen3"):
    _tiny(folder, kind, num_hidden_layers = 4).save_pretrained(folder, max_shard_size = "60KB")
    (folder / "model.safetensors").unlink(missing_ok = True)
    return sorted(folder.glob("*.safetensors"))


@pytest.mark.parametrize("kind", ["qwen3", "qwen3_moe"])
def test_a_temporary_merge_is_deleted_only_when_the_disk_is_too_full(tmp_path, monkeypatch, kind):
    _llm_compressor()
    files = _in_shards(tmp_path / "m", kind)
    assert len(files) > 3
    size = sum(p.stat().st_size for p in files)
    monkeypatch.setattr(shards, "SHARD_BYTES", 60_000)
    monkeypatch.setattr(child, "_shards", lambda: shards)
    want, config = _run(monkeypatch, tmp_path / "m", tmp_path / "want", "FP8_DYNAMIC")

    temporary = "--model-is-temporary"
    for name, flags, room in (("user", (), 0), ("roomy", (temporary,), 2 * size)):
        with monkeypatch.context() as m:
            _, most = _on_a_disk(m, tmp_path, room)
            _same(_run(m, tmp_path / "m", tmp_path / name, "FP8_DYNAMIC", *flags)[0], want)
        assert sorted((tmp_path / "m").glob("*.safetensors")) == files
        assert most[0] > size // 3
    room = size * 2 // 5
    _, most = _on_a_disk(monkeypatch, tmp_path, room)
    got, new_config = _run(
        monkeypatch, tmp_path / "m", tmp_path / "tight", "FP8_DYNAMIC", temporary
    )
    _same(got, want)
    assert new_config["quantization_config"] == config["quantization_config"]
    assert (
        most[0] < room < sum(p.stat().st_size for p in (tmp_path / "tight").glob("*.safetensors"))
    )
    assert set((tmp_path / "m").glob("*.safetensors")) < set(files)


def test_a_merge_file_that_cannot_be_deleted_does_not_stop_the_export(tmp_path, monkeypatch):
    """Windows, while a virus scanner reads the file."""
    _llm_compressor()
    files = _in_shards(tmp_path / "m")
    want, _ = _run(monkeypatch, tmp_path / "m", tmp_path / "want", "FP8_DYNAMIC")
    _on_a_disk(monkeypatch, tmp_path, 1000)
    remove, asked = os.remove, []

    def in_use(path, *args, **kwargs):
        if Path(path) in files:
            asked.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "remove", in_use)
    got, _ = _run(
        monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", "--model-is-temporary"
    )
    _same(got, want)
    assert asked and sorted((tmp_path / "m").glob("*.safetensors")) == files


@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16"])
@pytest.mark.parametrize("kind", ["qwen3", "qwen3_moe"])
def test_layers_spread_over_the_files_are_read_before_their_file_goes(
    tmp_path, monkeypatch, kind, scheme
):
    """q, k and v of a layer share one FP4 scale, and lie in different files here."""
    _llm_compressor()
    folder = tmp_path / "m"
    tensors = {}
    for path in _in_shards(folder, kind):
        tensors.update(load_file(path))
        path.unlink()
    places = {}
    for i in range(5):
        part = dict(list(sorted(tensors.items()))[i::5])
        save_file(part, folder / f"part-{i}.safetensors")
        places.update(dict.fromkeys(part, f"part-{i}.safetensors"))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": places}))
    want, _ = _run(monkeypatch, folder, tmp_path / "want", scheme)
    _on_a_disk(monkeypatch, tmp_path, 1000)
    got, _ = _run(monkeypatch, folder, tmp_path / "o", scheme, "--model-is-temporary")
    _same(got, want)
    left = {x.name for x in folder.glob("*.safetensors")}
    assert left <= {"part-3.safetensors", "part-4.safetensors"}


@pytest.mark.parametrize("why", ["no such luck", "CUDA out of memory"])
def test_a_failure_after_the_merge_is_gone_is_an_error(tmp_path, monkeypatch, capsys, why):
    """Not the exit code that starts the export again on the CPU: its files are gone."""
    _llm_compressor()
    _in_shards(tmp_path / "m")
    real, _ = _on_a_disk(monkeypatch, tmp_path, 1000)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    quantize, calls = real._quantize, []

    def fails(*args):
        calls.append(1)
        if len(calls) == 9:
            raise ValueError(why)
        return quantize(*args)

    monkeypatch.setattr(real, "_quantize", fails)
    flags = ("--model-is-temporary", "--or-cpu")
    with pytest.raises(OSError, match = f"disk was too full.*{why}"):
        _run(monkeypatch, tmp_path / "m", tmp_path / "o", "FP8_DYNAMIC", *flags)
    assert "loading the whole model" not in capsys.readouterr().out
    assert not list((tmp_path / "o").glob("*.safetensors"))
