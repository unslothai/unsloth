# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import os
import pathlib

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "unsloth" / "models"

accelerate_hooks = pytest.importorskip("accelerate.hooks")


def _load_onload():
    path = MODELS / "_accelerate_onload.py"
    assert path.exists(), "unsloth/models/_accelerate_onload.py is missing"
    spec = importlib.util.spec_from_file_location("_unsloth_accelerate_onload_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Norm(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(dim) + 0.5)
        self.eps = 1e-6

    def forward(self, x):
        return _rms(x, self.weight, self.eps)


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + eps) * w


class _Layer(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.input_layernorm = _Norm(dim)
        self.proj = torch.nn.Linear(dim, dim, bias = False)

    def forward(self, x):
        h = _rms(x, self.input_layernorm.weight, self.input_layernorm.eps)
        return x + torch.nn.functional.linear(h, self.proj.weight)


class _Model(torch.nn.Module):
    def __init__(
        self,
        dim = 16,
        n = 3,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(dim) for _ in range(n))
        self.norm = _Norm(dim)
        self.lm_head = torch.nn.Linear(dim, 32, bias = False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = _rms(x, self.norm.weight, self.norm.eps)
        return torch.nn.functional.linear(x, self.lm_head.weight)


def _offload(model, names):
    from accelerate.utils import OffloadedWeightsLoader

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = OffloadedWeightsLoader(state_dict = state)
    for name in names:
        module = model.get_submodule(name)
        accelerate_hooks.attach_align_device_hook(
            module,
            execution_device = "cpu",
            offload = True,
            weights_map = loader,
            module_name = name,
        )
    return model


def _reference_and_offloaded(names):
    torch.manual_seed(0)
    model = _Model()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        ref = model(x)
    _offload(model, names)
    assert all(
        p.device.type == "meta" for name in names for p in model.get_submodule(name).parameters()
    )
    return model, x, ref


def _forward_or_error(model, x):
    try:
        with torch.no_grad():
            out = model(x)
    except (RuntimeError, NotImplementedError) as e:
        return None, e
    if out.device.type == "meta":
        return None, RuntimeError("output on meta")
    return out, None


def test_direct_weight_reads_see_meta_without_onload():
    model, x, _ = _reference_and_offloaded(["layers.2", "norm", "lm_head"])
    out, err = _forward_or_error(model, x)
    assert out is None and err is not None


@pytest.mark.parametrize(
    "names",
    [["layers.2"], ["layers.1", "layers.2"], ["layers.2", "norm", "lm_head"], ["norm"]],
)
def test_install_onloads_offloaded_layers(names):
    onload = _load_onload()
    model, x, ref = _reference_and_offloaded(names)
    assert onload.install_accelerate_onload(model) > 0
    for _ in range(2):
        out, err = _forward_or_error(model, x)
        assert err is None, err
        torch.testing.assert_close(out, ref)
        for name in names:
            for p in model.get_submodule(name).parameters():
                assert p.device.type == "meta"
            for m in model.get_submodule(name).modules():
                hook = m.__dict__.get("_hf_hook")
                if hook is not None and getattr(hook, "weights_map", None) is not None:
                    assert hook.offload is True


def test_onload_release_pair_for_decode_loops():
    onload = _load_onload()
    model, x, ref = _reference_and_offloaded(["layers.2"])
    onload.install_accelerate_onload(model)
    layer = model.layers[2]
    held = onload.onload_offloaded(layer)
    assert held and layer.input_layernorm.weight.device.type == "cpu"
    layer.input_layernorm(x)
    assert layer.input_layernorm.weight.device.type == "cpu"
    onload.release_offloaded(held)
    assert layer.input_layernorm.weight.device.type == "meta"
    assert onload.onload_offloaded(model.layers[0]) is None


def test_decode_window_left_open_by_an_exception_is_closed_next_time():
    onload = _load_onload()
    model, x, ref = _reference_and_offloaded(["layers.2"])
    onload.install_accelerate_onload(model)
    layer = model.layers[2]
    onload.onload_offloaded(layer)
    held = onload.onload_offloaded(layer)
    assert held and layer.input_layernorm.weight.device.type == "cpu"
    onload.release_offloaded(held)
    assert layer.input_layernorm.weight.device.type == "meta"
    assert layer.input_layernorm._hf_hook.offload is True
    out, err = _forward_or_error(model, x)
    assert err is None, err
    torch.testing.assert_close(out, ref)
    assert layer.input_layernorm.weight.device.type == "meta"


def test_no_offload_installs_nothing():
    onload = _load_onload()
    model = _Model()
    dispatch = accelerate_hooks.AlignDevicesHook(execution_device = "cpu", io_same_device = True)
    accelerate_hooks.add_hook_to_module(model, dispatch)
    assert onload.install_accelerate_onload(model) == 0
    for m in model.modules():
        assert not m._forward_pre_hooks and not m._forward_hooks
        assert "_unsloth_accelerate_onload" not in m.__dict__


def test_gradients_flow_through_onloaded_layer():
    onload = _load_onload()
    torch.manual_seed(0)
    model = _Model()
    x = torch.randn(2, 5, 16, requires_grad = True)
    model(x).square().mean().backward()
    ref_grad = x.grad.clone()
    x.grad = None
    for p in model.parameters():
        p.requires_grad_(False)
    _offload(model, ["layers.2", "norm", "lm_head"])
    onload.install_accelerate_onload(model)
    model(x).square().mean().backward()
    torch.testing.assert_close(x.grad, ref_grad)


class _EmbedModel(_Model):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 16)

    def forward(self, ids):
        return super().forward(self.embed_tokens(ids))


def test_offloaded_embedding_stays_with_its_own_hook():
    onload = _load_onload()
    torch.manual_seed(0)
    model = _EmbedModel()
    ids = torch.randint(0, 32, (2, 5))
    with torch.no_grad():
        ref = model(ids)
    _offload(model, ["embed_tokens", "norm"])
    onload.install_accelerate_onload(model)
    assert model.__dict__["_unsloth_accelerate_onload"] == (model.norm,)
    seen = []
    model.layers[0].register_forward_pre_hook(
        lambda m, a: seen.append(model.embed_tokens.weight.device.type)
    )
    with torch.no_grad():
        torch.testing.assert_close(model(ids), ref)
    assert seen == ["meta"]


class _CheckpointedLayer(_Layer):
    gradient_checkpointing = True


def test_checkpoint_replay_of_forward_onloads(monkeypatch):
    # transformers >= 5.23: Unsloth's checkpoint wrapper replays forward itself, bypassing the module hooks.
    import functools
    import sys
    import types

    onload = _load_onload()
    package = types.ModuleType("_onload_pkg")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "_onload_pkg", package)
    monkeypatch.setitem(sys.modules, "_onload_pkg._accelerate_onload", onload)
    tree = ast.parse((MODELS / "_block_compile.py").read_text(encoding = "utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_checkpointing")
    ns = {
        "functools": functools,
        "torch": torch,
        "_CHECKPOINT_CACHE_KWARGS": (),
        "__package__": "_onload_pkg",
        "__name__": "_onload_pkg._block_compile",
    }
    exec(compile(ast.Module(body = [fn], type_ignores = []), "_block_compile", "exec"), ns)
    torch.manual_seed(0)
    model = _Model()
    for layer in model.layers:
        layer.__class__ = _CheckpointedLayer
    _CheckpointedLayer.forward = ns["_checkpointing"](_Layer.forward, (False, ()))
    monkeypatch.setattr(_CheckpointedLayer, "forward", _CheckpointedLayer.forward)
    for layer in model.layers:
        layer._gradient_checkpointing_func = functools.partial(
            torch.utils.checkpoint.checkpoint, use_reentrant = True
        )
    x = torch.randn(2, 5, 16, requires_grad = True)
    model.train()
    model(x).square().mean().backward()
    ref_grad = x.grad.clone()
    x.grad = None
    for p in model.parameters():
        p.requires_grad_(False)
    _offload(model, ["layers.2"])
    onload.install_accelerate_onload(model)
    model(x).square().mean().backward()
    torch.testing.assert_close(x.grad, ref_grad)
    assert model.layers[2].input_layernorm.weight.device.type == "meta"


def _calls(tree, name):
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == name)
            or (isinstance(n.func, ast.Attribute) and n.func.attr == name)
        )
    ]


@pytest.mark.parametrize(
    "model_file", ["llama", "gemma", "gemma2", "cohere", "granite", "falcon_h1"]
)
def test_decode_loops_onload_each_layer(model_file):
    tree = ast.parse((MODELS / f"{model_file}.py").read_text(encoding = "utf-8"))
    loops = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Tuple)
        and "decoder_layer" in ast.unparse(n.target)
        and "enter"
        in {
            c.func.attr
            for c in ast.walk(n)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
        }
    ]
    assert loops, model_file
    for loop in loops:
        assert _calls(loop, "onload_offloaded") and _calls(loop, "release_offloaded"), model_file


def test_from_pretrained_installs_onload():
    tree = ast.parse((MODELS / "llama.py").read_text(encoding = "utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastLlamaModel")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")
    assert _calls(fn, "install_accelerate_onload")


def _decode_graph_eligible():
    tree = ast.parse((MODELS / "_decode_graphs.py").read_text(encoding = "utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_eligible")
    ns = {"_SUPPORTED_MODEL_TYPES": {"llama"}}
    exec(compile(ast.Module(body = [fn], type_ignores = []), "_decode_graphs", "exec"), ns)
    return ns["_eligible"]


@pytest.mark.parametrize("names", [["norm", "lm_head"], ["layers.2"]])
def test_decode_graphs_refuse_offloaded_models(names):
    eligible = _decode_graph_eligible()
    onload = _load_onload()
    model, _, _ = _reference_and_offloaded(names)
    model.config = type("C", (), {"model_type": "llama"})()
    assert eligible(model, model.layers) is None
    onload.install_accelerate_onload(model)
    assert eligible(model, model.layers) == "accelerate offload"


GPU_REPO = os.environ.get("UNSLOTH_OFFLOAD_TEST_MODEL", "unsloth/Qwen3-0.6B")


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
def test_gpu_last_layer_on_cpu_matches_stock():
    from unsloth import FastLanguageModel
    from transformers import AutoConfig, AutoModelForCausalLM

    n = AutoConfig.from_pretrained(GPU_REPO).num_hidden_layers
    device_map = {"model.embed_tokens": 0, "model.norm": 0, "model.rotary_emb": 0, "lm_head": 0}
    for i in range(n):
        device_map[f"model.layers.{i}"] = "cpu" if i == n - 1 else 0
    model, tok = FastLanguageModel.from_pretrained(
        GPU_REPO,
        max_seq_length = 128,
        load_in_4bit = False,
        dtype = torch.bfloat16,
        device_map = device_map,
    )
    assert next(model.model.layers[n - 1].parameters()).device.type == "meta"
    ids = tok("The capital of France is", return_tensors = "pt").input_ids.to("cuda")
    with torch.no_grad():
        logits = model(input_ids = ids).logits.float()
    del model
    torch.cuda.empty_cache()
    stock = AutoModelForCausalLM.from_pretrained(
        GPU_REPO, dtype = torch.bfloat16, device_map = device_map
    )
    with torch.no_grad():
        ref = stock(input_ids = ids).logits.float()
    assert torch.isfinite(logits).all()
    assert (logits[0, -1].argmax() == ref[0, -1].argmax()).item()
    assert (logits - ref).abs().max().item() < 0.5
