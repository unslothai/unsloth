# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import shutil
import subprocess
import sys

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import save
from unsloth.kernels.gguf_reference import dequantize_gguf
from unsloth.models import gguf_packed as gp
from unsloth.models import lora_rounding
from unsloth.models.gguf_requant import quantize_rows

peft = pytest.importorskip("peft")

Q4_K, Q6_K, Q8_0 = 12, 14, 8


def _again(weight, ggml_type):
    return dequantize_gguf(
        quantize_rows(weight.float().contiguous(), ggml_type), ggml_type, tuple(weight.shape)
    ).float()


def _on_grid(
    rows,
    cols,
    ggml_type,
    dtype,
    seed = 0,
):
    weight = torch.randn(rows, cols, generator = torch.Generator().manual_seed(seed)) * 0.02
    return _again(weight, ggml_type).to(dtype)


def _delta(
    weight,
    size = 0.004,
    seed = 1,
):
    rng = torch.Generator().manual_seed(seed)
    rows, cols = weight.shape
    B, A = torch.randn(rows, 8, generator = rng), torch.randn(8, cols, generator = rng)
    B *= size * weight.float().norm() / (B @ A).norm()
    return B @ A


def _kept(new, old, delta):
    return float(((new.float() - old.float()) * delta).sum() / delta.square().sum())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ggml_type", [Q4_K, Q6_K, Q8_0])
def test_a_second_quantization_keeps_the_lora_of_moved_weights(ggml_type, dtype):
    weight = _on_grid(256, 1024, ggml_type, dtype)
    delta, before = _delta(weight), weight.clone()
    lost = _kept(_again(weight + delta, ggml_type), weight, delta)
    moved = lora_rounding.keep_lora_for_requant(weight, lambda a, b: delta[a:b], "w")
    assert torch.equal(weight, before), "the live weight was written to"
    assert moved.dtype == dtype
    new = _again(moved + delta, ggml_type)
    assert lost < 0.7 and 0.9 < _kept(new, weight, delta) < 1.1
    assert torch.equal(
        moved, lora_rounding.keep_lora_for_requant(weight, lambda a, b: delta[a:b], "w")
    )
    blurred = lora_rounding.keep_lora_for_requant(weight, None, "w")
    assert 0.85 < _kept(_again(blurred + delta, ggml_type), weight, delta) < 1.15


def test_equal_weights_show_no_grid_and_keep_the_whole_lora():
    weight = _on_grid(256, 1024, Q4_K, torch.float32)
    weight[3], weight[100, 32:64] = 0, 0.01
    delta = _delta(weight)
    moved = lora_rounding.keep_lora_for_requant(weight, lambda a, b: delta[a:b], "w")
    assert torch.equal(moved[3], weight[3])
    assert torch.equal(moved[100, 32:64], weight[100, 32:64])
    assert not torch.equal(moved[4], weight[4])


def test_only_grids_that_need_it_move():
    delta_rows = lambda a, b: delta[a:b]  # noqa: E731
    keep = lora_rounding.keep_lora_for_requant
    weight = _on_grid(256, 1024, Q4_K, torch.bfloat16)
    delta = _delta(weight)
    assert keep(weight, delta_rows, "w", 0.04) is weight
    assert keep(weight, delta_rows, "w", 0.2) is weight
    weight = _on_grid(256, 1024, Q8_0, torch.bfloat16)
    delta = _delta(weight)
    assert keep(weight, delta_rows, "w", 0.04) is not weight
    delta = _delta(weight, size = 2.0)
    assert keep(weight, delta_rows, "w") is weight
    short = weight[:, :1000]
    assert keep(short, None, "w") is short
    weight = torch.randn(256, 1024)
    delta = _delta(weight)
    assert (keep(weight, delta_rows, "w") - weight).norm() < 0.02 * weight.norm()


def _model(dora = False):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        vocab_size = 64,
        tie_word_embeddings = False,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    for seed, module in enumerate(model.modules()):
        if isinstance(module, torch.nn.Linear):
            module.weight.data = _on_grid(*module.weight.shape, Q4_K, torch.bfloat16, seed)
    model._unsloth_gguf_load_args = {"gguf_packed": False}
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r = 8,
            target_modules = ["q_proj", "down_proj"],
            init_lora_weights = False,
            use_dora = dora,
        ),
    )
    for layer in model.modules():
        if hasattr(layer, "get_delta_weight"):
            size = 0.004 * layer.weight.float().norm() / layer.get_delta_weight("default").norm()
            layer.lora_B["default"].weight.data *= size.item()
    return model


_Q, _DOWN = "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"


def _read(folder):
    from safetensors.torch import load_file
    return {k: v for f in folder.glob("*.safetensors") for k, v in load_file(f).items()}


@pytest.mark.parametrize("dora", [False, True])
def test_the_written_merge_base_keeps_it(tmp_path, dora):
    model = _model(dora)
    live = {k: v.clone() for k, v in model.state_dict().items()}
    gp.write_gguf_dense_base(model, tmp_path / "exact")
    with gp.lora_survives_requant(float("inf")):
        gp.write_gguf_dense_base(model, tmp_path / "moved")
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())
    exact, moved = _read(tmp_path / "exact"), _read(tmp_path / "moved")
    assert exact.keys() == moved.keys()
    changed = {k for k in exact if not torch.equal(exact[k], moved[k])}
    assert changed == {f"{_Q}.weight", f"{_DOWN}.weight"}
    for name in (_Q, _DOWN):
        layer = model.get_base_model().get_submodule(name)
        weight = layer.base_layer.weight.detach()
        delta = layer.get_delta_weight("default").detach().float()
        old, new = (_again(x[f"{name}.weight"] + delta, Q4_K) for x in (exact, moved))
        assert _kept(old, weight, delta) < 0.3 and 0.6 < _kept(new, weight, delta) < 1.4


def test_the_merged_files_of_the_cpu_export_keep_it(tmp_path):
    from safetensors.torch import save_file

    model = _model()
    base = model.get_base_model()
    merged, deltas = {"model.embed_tokens.weight": base.model.embed_tokens.weight.detach()}, {}
    for name in (_Q, _DOWN):
        layer = base.get_submodule(name)
        deltas[name] = layer.get_delta_weight("default").detach().float()
        merged[f"{name}.weight"] = (layer.base_layer.weight.float() + deltas[name]).detach()
    for name in ("model.safetensors", "z_backup.safetensors"):
        save_file({k: v.contiguous() for k, v in merged.items()}, tmp_path / name)
    backup = (tmp_path / "z_backup.safetensors").read_bytes()
    with gp.lora_survives_requant(float("inf")):
        assert gp.keep_lora_in_merged_files(model, tmp_path) == []
    assert (tmp_path / "z_backup.safetensors").read_bytes() == backup
    (tmp_path / "z_backup.safetensors").unlink()
    files = _read(tmp_path)
    assert torch.equal(files["model.embed_tokens.weight"], merged["model.embed_tokens.weight"])
    for name, delta in deltas.items():
        weight = base.get_submodule(name).base_layer.weight.detach()
        new = _again(files[f"{name}.weight"], Q4_K)
        assert 0.8 < _kept(new, weight, delta) < 1.2
    save_file({"other.weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    with gp.lora_survives_requant(float("inf")):
        assert sorted(gp.keep_lora_in_merged_files(model, tmp_path)) == [_DOWN, _Q]


def test_a_stack_of_experts_moves_on_its_own_grid():
    experts = pytest.importorskip("tests.test_expert_stack_merge_keeps_a_light_lora")
    _, wrapper, base, delta = experts._lora("gguf", 1e-3)
    stack = wrapper.get_base_layer().down_proj
    with gp.lora_survives_requant(float("inf")):
        moved = gp._moved_for_requant(base, wrapper, stack, "experts.down_proj")
    step = float(torch.tensor(1.7e-4, dtype = torch.float16))
    codes = (moved + delta) / step
    assert (codes - codes.round()).abs().max() < 0.02
    assert 0.9 < _kept(codes.round() * step, base, delta) < 1.1


def test_which_formats_need_it_and_what_the_user_reads(monkeypatch):
    model = _model()
    step, note = save._gguf_requant_step, save._gguf_requant_kept_note
    assert step(model, ["bf16"]) is None and step(model, ["q8_0"]) == 0.04
    assert step(model, ["q6_k", "q8_0"]) == 0.2
    assert step(model, ["q8_0", "bf16"]) is None  # both come from one merge, which stays exact
    for method in ("q4_k_m", "ud-q4_k_xl", "iq4_xs", "q5_k_m", "q2_k"):
        assert step(model, [method, "q6_k"]) == float("inf")
        assert method in note([method, "q6_k"])
        exact = ["q8_0", "bf16", "f16"]
        assert save._split_requant_methods(model, [method, *exact]) == ([method], exact)
    assert note(["q8_0"]) is None
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    assert step(model, ["q4_k_m"]) is None
    assert '"q8_0"' in save._packed_gguf_requant_note(model, ["q4_k_m"])
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING")
    model.get_base_model()._unsloth_gguf_load_args = None
    assert step(model, ["q4_k_m"]) is None


class _Tokenizer:
    chat_template = None


def _stub_export(monkeypatch, merge, to_gguf):
    for name, value in {
        "_is_vlm": lambda model: False,
        "_stream_merged_gguf_export": lambda *args, **kwargs: None,
        "_preflight_gguf_disk": lambda **kwargs: (kwargs["save_directory"], True),
        "fix_tokenizer_bos_token": lambda tokenizer: (False, None),
        "_resolve_imatrix_file": lambda *args, **kwargs: None,
        "create_ollama_modelfile": lambda *args, **kwargs: None,
        "unsloth_generic_save": merge,
        "save_to_gguf": to_gguf,
    }.items():
        monkeypatch.setattr(save, name, value)


@pytest.mark.parametrize("case", ["done", "first pass fails", "file is open"])
def test_two_merges_delete_only_weights_this_call_wrote(tmp_path, monkeypatch, case):
    folder = tmp_path / "out"
    folder.mkdir()
    index = "model.safetensors.index.json"
    mine = {"notes.txt": "a", "adapter_model.safetensors": "b", "model_backup.safetensors": "c"}
    for name, text in {**mine, index: "earlier export", "adapter_config.json": "{}"}.items():
        (folder / name).write_text(text)
    merges, gguf = [], tmp_path / "out_gguf"

    def merge(**kwargs):
        merges.append(gp._REQUANT_STEP.get())
        assert kwargs["state_dict"] == {"x": 1} and kwargs["max_shard_size"] == "1GB"
        if case != "file is open":
            assert len(merges) == 1 or not list(folder.glob("model[.-]*"))
        (folder / "model-00001-of-00001.safetensors").write_text(f"merge {len(merges)}")
        (folder / index).write_text(f"index of merge {len(merges)}")
        (folder / "while_exporting.txt").write_text("written by another program")
        (folder / "other.safetensors").write_text("written by another program")

    def to_gguf(**kwargs):
        gguf.mkdir(exist_ok = True)
        if case == "first pass fails":
            raise RuntimeError("llama-quantize died")
        made = [
            gguf / f"{kwargs['model_name']}.{m.upper()}.gguf" for m in kwargs["quantization_method"]
        ]
        return [str(path) for path in made], False, False

    _stub_export(monkeypatch, merge, to_gguf)
    if case == "file is open":
        remove = os.remove

        def locked(path, *args, **kwargs):
            if str(path).endswith((".safetensors", index)):
                raise PermissionError(32, "used by another process", str(path))
            return remove(path, *args, **kwargs)

        monkeypatch.setattr(os, "remove", locked)

    def export():
        return save.unsloth_save_pretrained_gguf(
            _model(),
            str(folder),
            tokenizer = _Tokenizer(),
            quantization_method = ["q4_k_m", "bf16"],
            state_dict = {"x": 1},
            max_shard_size = "1GB",
        )

    if case == "first pass fails":
        with pytest.raises(RuntimeError, match = "llama-quantize died"):
            export()
        assert merges == [float("inf")] and not list(folder.glob("model[.-]*"))
    else:
        assert len(export()["gguf_files"]) == 2
        assert merges == [float("inf"), None]
        assert (folder / index).read_text() == "index of merge 2"
        assert (folder / "model-00001-of-00001.safetensors").read_text() == "merge 2"
    kept = {path.name: path.read_text() for path in folder.rglob("*") if path.is_file()}
    assert {name: kept.get(name) for name in mine} == mine
    assert "while_exporting.txt" in kept and "other.safetensors" in kept


def test_a_16_bit_or_q8_0_file_of_the_same_call_comes_from_the_exact_merge(
    tmp_path, monkeypatch, capsys
):
    calls = []

    def merge(**kwargs):
        folder = tmp_path / "out"
        assert not list(folder.glob("*.safetensors")), "both merges would be on the disk"
        folder.mkdir(exist_ok = True)
        (folder / "model.safetensors").write_text("merge")
        calls.append(("merge", gp._REQUANT_STEP.get()))

    def to_gguf(**kwargs):
        os.makedirs(kwargs["gguf_directory"], exist_ok = True)
        methods, made = kwargs["quantization_method"], kwargs["already_made"]
        calls.append(("convert", methods, sorted(made)))
        path = os.path.join(kwargs["gguf_directory"], kwargs["model_name"])
        return [f"{path}.{m.upper()}.gguf" for m in methods], False, False

    _stub_export(monkeypatch, merge, to_gguf)
    model = _model()

    def export(methods):
        calls.clear()
        folder = str(tmp_path / "out")
        files = save.unsloth_save_pretrained_gguf(
            model, folder, tokenizer = _Tokenizer(), quantization_method = methods
        )["gguf_files"]
        shutil.rmtree(folder)
        return [os.path.basename(f).split(".")[-2] for f in files]

    wanted = ["q8_0", "q4_k_m", "bf16", "q5_k_m"]
    assert export(wanted) == ["Q8_0", "Q4_K_M", "BF16", "Q5_K_M"]
    assert calls == [
        ("merge", float("inf")),
        ("convert", ["q4_k_m", "q5_k_m"], []),
        ("merge", None),
        ("convert", wanted, ["q4_k_m", "q5_k_m"]),
    ]
    out = capsys.readouterr().out
    assert "q8_0, bf16 comes from the exact merge" in out and "q4_k_m, q5_k_m keeps it" in out
    export(["q4_k_m"])
    assert calls == [("merge", float("inf")), ("convert", ["q4_k_m"], [])]
    export(["bf16", "q8_0"])
    assert calls == [("merge", None), ("convert", ["bf16", "q8_0"], [])]


_CPU_EXPORT = """
import contextlib, io
from types import SimpleNamespace
from tests.test_gguf_requant_keeps_the_lora import _model
from unsloth import _cpu_init
from unsloth.models import gguf_packed as gp
from unsloth_zoo import llama_cpp

order = []
convert = llama_cpp.convert_to_gguf = lambda name, folder: order.append(("convert", folder))
gp.keep_lora_in_merged_files = lambda model, folder: order.append(("move", folder)) or []
out = io.StringIO()
with contextlib.redirect_stdout(out), _cpu_init._lora_survives_requant(_model(), "q4_k_m"):
    llama_cpp.convert_to_gguf("m", "folder")
    llama_cpp.convert_to_gguf("m", "folder")
assert "q4_k_m keeps it" in out.getvalue()
assert order == [("move", "folder"), ("convert", "folder"), ("convert", "folder")], order
assert llama_cpp.convert_to_gguf is convert
made, quantized = {"q4_k_m": "folder/m.Q4_K_M.gguf"}, []
quantize = llama_cpp.quantize_gguf = lambda source, target, method, **kwargs: quantized.append(method)
with _cpu_init._already_quantized(made):
    for method in ("q4_k_m", "q8_0"):
        llama_cpp.quantize_gguf("m.BF16.gguf", f"folder/m.{method.upper()}.gguf", method, print_output = False)
assert quantized == ["q8_0"] and llama_cpp.quantize_gguf is quantize
with _cpu_init._lora_survives_requant(SimpleNamespace(), "q4_k_m"):
    assert llama_cpp.convert_to_gguf is convert
"""


def test_the_cpu_export_moves_the_merge_before_the_converter_reads_it():
    # In a subprocess: `_cpu_init` leaves stand-ins for the GPU modules in sys.modules.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.pathsep.join([root, *filter(None, [os.environ.get("PYTHONPATH")])])
    run = subprocess.run(
        [sys.executable, "-c", _CPU_EXPORT],
        env = {**os.environ, "PYTHONPATH": path, "UNSLOTH_FORCE_CPU": "1"},
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
