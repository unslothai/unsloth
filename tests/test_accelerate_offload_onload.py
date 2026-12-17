# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A device_map that offloads a decoder layer to cpu / disk leaves its weights on meta until each submodule's own
accelerate hook runs. Unsloth's fast paths read submodule weights directly (fast_rms_layernorm(layer.input_layernorm,
X), fused LoRA, the decode loop), so the Triton kernels got a meta pointer: "illegal memory access". These tests run
on CPU: accelerate offloads to meta with execution device "cpu", and a layer forward that reads its norm weight
directly stands in for the fast path. The GPU test loads a real model with its last layer on cpu."""

import ast
import importlib.util
import os
import pathlib

import pytest
import torch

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
    """Reads its submodules' weights directly, as Unsloth's fast decoder forward does."""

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
        # Direct read of the final norm and head weights, like the fused cross entropy path.
        x = _rms(x, self.norm.weight, self.norm.eps)
        return torch.nn.functional.linear(x, self.lm_head.weight)


def _offload(model, names):
    """accelerate's cpu offload for the named submodules: weights to meta, hooks that onload per submodule."""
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
    # The defect: the direct read bypasses the submodule hook and sees meta.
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
        # Parked back on meta after the forward, hooks re-armed.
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
    # A submodule called normally inside the window keeps its weights (its hook is disarmed).
    layer.input_layernorm(x)
    assert layer.input_layernorm.weight.device.type == "cpu"
    onload.release_offloaded(held)
    assert layer.input_layernorm.weight.device.type == "meta"
    # Not offloaded: one dict lookup, nothing held.
    assert onload.onload_offloaded(model.layers[0]) is None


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
    # Every decode loop that walks self.model.layers and calls layer parts directly brackets them.
    tree = ast.parse((MODELS / f"{model_file}.py").read_text())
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
    tree = ast.parse((MODELS / "llama.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastLlamaModel")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained")
    assert _calls(fn, "install_accelerate_onload")


GPU_REPO = os.environ.get("UNSLOTH_OFFLOAD_TEST_MODEL", "unsloth/Qwen3-0.6B")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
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
