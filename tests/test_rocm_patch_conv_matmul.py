# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm: vision patch embeddings run as a matmul, with the convolution's numbers, weights and gradients. CPU only."""

import copy
import pickle

import pytest
import torch
import torch.nn as nn

import unsloth  # noqa: F401
from unsloth.kernels.rocm_patch_conv import install_patch_conv_matmul, is_tiling_conv
from unsloth.models.vision import FastBaseModel

ENV = "UNSLOTH_PATCH_EMBED_LINEAR"
CONVS = {
    "qwen_vl": (lambda: nn.Conv3d(3, 24, (2, 14, 14), (2, 14, 14), bias = False), (40, 3, 2, 14, 14)),
    "qwen3_vl": (lambda: nn.Conv3d(3, 24, (2, 16, 16), (2, 16, 16)), (40, 3, 2, 16, 16)),
    "video_grid": (lambda: nn.Conv3d(3, 24, (2, 4, 4), (2, 4, 4)), (2, 3, 4, 8, 12)),
    "pixtral": (lambda: nn.Conv2d(3, 24, 14, 14, bias = False), (1, 3, 42, 70)),
    "siglip_valid": (lambda: nn.Conv2d(3, 24, 14, 14, padding = "valid"), (2, 3, 28, 28)),
    "remainder": (lambda: nn.Conv2d(3, 24, 14, 14), (2, 3, 45, 31)),
    "glm_downsample": (lambda: nn.Conv2d(32, 24, 2, 2), (9, 32, 2, 2)),
}


@pytest.fixture
def forced(monkeypatch):
    monkeypatch.setenv(ENV, "1")


def _run(conv, x):
    x = x.clone().requires_grad_(True)
    y = conv(x)
    (y * torch.arange(y.numel(), dtype = y.dtype).view_as(y).cos()).sum().backward()
    return [y.detach(), x.grad] + [p.grad for p in conv.parameters()]


@pytest.mark.parametrize("name", CONVS)
def test_output_and_every_gradient_match(name, forced):
    torch.manual_seed(0)
    make, shape = CONVS[name]
    stock = make().double()
    fast = copy.deepcopy(stock)
    assert install_patch_conv_matmul(nn.Sequential(fast)) == 1
    x = torch.randn(shape, dtype = torch.float64)
    for a, b in zip(_run(stock, x), _run(fast, x)):
        assert a.shape == b.shape and b.is_contiguous()
        torch.testing.assert_close(a, b, rtol = 1e-11, atol = 1e-11)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("name", ["qwen3_vl", "siglip_valid"])
def test_bf16_is_rounded_once_and_keeps_the_dtype(name, autocast, compiled, forced):
    torch.manual_seed(0)
    make, shape = CONVS[name]
    conv = make() if autocast else make().bfloat16()
    exact = copy.deepcopy(conv).double()
    install_patch_conv_matmul(nn.Sequential(conv))
    run = torch.compile(conv, backend = "aot_eager", fullgraph = True) if compiled else conv
    x = torch.randn(shape).bfloat16()
    x = x.float() if autocast else x
    with torch.autocast("cpu", torch.bfloat16, enabled = autocast):
        y = run(x)
    assert y.dtype == torch.bfloat16
    assert (y == exact(x.double()).bfloat16()).double().mean() > 0.99
    y.float().sum().backward()
    assert conv.weight.grad.dtype == conv.weight.dtype


def test_no_convolution_runs(forced, monkeypatch):
    make, shape = CONVS["qwen3_vl"]
    conv = make()
    model = nn.Sequential(conv)
    install_patch_conv_matmul(model)

    def refuse(*args, **kwargs):
        raise AssertionError("a convolution ran")

    monkeypatch.setattr(nn.Conv3d, "_conv_forward", refuse)
    assert model(torch.randn(shape)).shape == (40, 24, 1, 1, 1)


def test_only_on_rocm_unless_forced_and_off_switch(monkeypatch):
    from unsloth.kernels import rocm_patch_conv

    def install(rocm, env):
        monkeypatch.setattr(rocm_patch_conv, "is_rocm_torch", lambda *a: rocm)
        monkeypatch.setenv(ENV, env)
        conv = CONVS["qwen3_vl"][0]()
        return install_patch_conv_matmul(nn.Sequential(conv)), "_conv_forward" in conv.__dict__

    assert install(False, "") == (0, False)
    assert install(True, "") == (1, True)
    assert install(True, "0") == (0, False)
    assert install(False, "1") == (1, True)


def test_a_cpu_tensor_keeps_the_convolution_on_rocm(monkeypatch):
    from unsloth.kernels import rocm_patch_conv

    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(rocm_patch_conv, "is_rocm_torch", lambda *a: True)
    monkeypatch.setattr(
        rocm_patch_conv, "patch_conv_matmul", lambda *a: pytest.fail("matmul on a CPU tensor")
    )
    make, shape = CONVS["pixtral"]
    conv = make()
    x = torch.randn(shape)
    want = conv(x)
    install_patch_conv_matmul(nn.Sequential(conv))
    assert torch.equal(conv(x), want)


@pytest.mark.parametrize(
    "conv",
    [
        nn.Conv2d(3, 8, 3, 1),
        nn.Conv2d(3, 8, 3, 2, padding = 1),
        nn.Conv2d(3, 8, 2, 2, padding = 1),
        nn.Conv2d(3, 8, 2, 2, dilation = 2),
        nn.Conv2d(8, 8, 2, 2, groups = 8),
        nn.Conv2d(3, 8, 1, 1),
        nn.Conv2d(3, 8, 3, 1, padding = "same"),
        nn.ConvTranspose2d(3, 8, 2, 2),
        nn.Conv1d(3, 8, 2, 2),
        nn.Linear(3, 8),
    ],
    ids = str,
)
def test_other_layers_are_left_alone(conv, forced):
    assert not is_tiling_conv(conv)
    assert install_patch_conv_matmul(nn.Sequential(conv)) == 0


def test_errors_and_unbatched_input_stay_the_convolutions(forced):
    conv = nn.Conv2d(3, 8, 14, 14)
    stock = copy.deepcopy(conv)
    install_patch_conv_matmul(nn.Sequential(conv))
    x = torch.randn(3, 28, 28)
    torch.testing.assert_close(conv(x), stock(x))
    for bad in (torch.randn(1, 4, 28, 28), torch.randn(1, 3, 28, 7)):
        with pytest.raises(RuntimeError):
            conv(bad)
    with pytest.raises(RuntimeError):
        conv(torch.randn(1, 3, 28, 28).bfloat16())


@pytest.mark.parametrize("name", CONVS)
def test_an_empty_batch_gives_the_convolutions_empty_output(name, forced):
    make, shape = CONVS[name]
    conv = make()
    x = torch.zeros(0, *shape[1:])
    want = conv(x).shape
    install_patch_conv_matmul(nn.Sequential(conv))
    assert conv(x).shape == want


@pytest.mark.parametrize("env", ["", "1"])
def test_a_meta_tensor_keeps_the_convolution_on_rocm(env, monkeypatch):
    from unsloth.kernels import rocm_patch_conv

    monkeypatch.setenv(ENV, env)
    monkeypatch.setattr(rocm_patch_conv, "is_rocm_torch", lambda *a: True)
    make, shape = CONVS["qwen3_vl"]
    conv = make().to("meta")
    assert install_patch_conv_matmul(nn.Sequential(conv)) == 1
    assert conv(torch.zeros(shape, device = "meta")).shape == (40, 24, 1, 1, 1)


def test_copy_pickle_state_dict_and_second_install(forced):
    make, shape = CONVS["qwen3_vl"]
    conv = make()
    keys = list(conv.state_dict())
    model = nn.Sequential(conv)
    assert install_patch_conv_matmul(model) == 1 and install_patch_conv_matmul(model) == 0
    assert list(conv.state_dict()) == keys and type(conv) is nn.Conv3d
    x = torch.randn(shape)
    want = model(x)
    twin = copy.deepcopy(model)
    with torch.no_grad():
        twin[0].weight.zero_()
    assert torch.equal(model(x), want) and not torch.equal(twin(x), want)
    assert torch.equal(pickle.loads(pickle.dumps(model))(x), want)


def test_torch_compile_one_graph(forced):
    make, shape = CONVS["pixtral"]
    conv = make()
    install_patch_conv_matmul(nn.Sequential(conv))
    x = torch.randn(shape)
    torch.testing.assert_close(torch.compile(conv, backend = "eager", fullgraph = True)(x), conv(x))


def test_accelerate_hook_on_forward_still_runs(forced):
    hooks = pytest.importorskip("accelerate.hooks")
    make, shape = CONVS["qwen3_vl"]
    conv = make()
    seen = []

    class Hook(hooks.ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            seen.append(1)
            return args, kwargs

    hooks.add_hook_to_module(conv, Hook())
    assert install_patch_conv_matmul(nn.Sequential(conv)) == 1
    conv(torch.randn(shape))
    assert seen == [1]


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv3d(3, 24, (2, 16, 16), (2, 16, 16))
        self.head = nn.Linear(24, 4)

    def forward(self, x):
        return self.head(self.proj(x).flatten(1))


def test_lora_on_the_patch_embedding_trains_saves_reloads_and_merges(forced, tmp_path):
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    stock = _Tower()
    fast, plain = copy.deepcopy(stock), copy.deepcopy(stock)
    config = lambda: peft.LoraConfig(
        r = 4, target_modules = ["proj", "head"], init_lora_weights = "gaussian"
    )  # noqa: E731
    install_patch_conv_matmul(fast)
    torch.manual_seed(1)
    stock = peft.get_peft_model(stock, config())
    torch.manual_seed(1)
    fast = peft.get_peft_model(fast, config())
    assert install_patch_conv_matmul(fast) == 1  # lora_A tiles like its base; lora_B is 1x1
    x = torch.randn(12, 3, 2, 16, 16)
    for step in range(3):
        for model in (stock, fast):
            model(x).square().sum().backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p -= 1e-3 * p.grad
                        p.grad = None
    assert list(stock.state_dict()) == list(fast.state_dict())
    for (name, a), b in zip(stock.named_parameters(), fast.parameters()):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-5, msg = name)
    want = fast(x)
    fast.save_pretrained(str(tmp_path))
    again = peft.PeftModel.from_pretrained(copy.deepcopy(plain), str(tmp_path))
    torch.testing.assert_close(again(x), want, rtol = 1e-4, atol = 1e-4)
    merged = fast.merge_and_unload()
    torch.testing.assert_close(merged(x), want, rtol = 1e-4, atol = 1e-4)
    shapes = lambda m: {k: v.shape for k, v in m.state_dict().items()}  # noqa: E731
    assert shapes(merged) == shapes(plain)


def _qwen3_vl():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        text_config = dict(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            pad_token_id = 0,
            rope_scaling = dict(rope_type = "default", mrope_section = [2, 1, 1]),
        ),
        vision_config = dict(
            depth = 2,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 2,
            out_hidden_size = 32,
            patch_size = 16,
            num_position_embeddings = 64,
            deepstack_visual_indexes = [0],
        ),
        image_token_id = 120,
        video_token_id = 121,
        vision_start_token_id = 122,
        vision_end_token_id = 123,
    )
    torch.manual_seed(0)
    return Qwen3VLForConditionalGeneration(config)


def _convs_in_graph(module, x):
    """Convolution calls left in the graph torch.compile captures."""
    seen = []

    def backend(graph, inputs):
        seen.extend(str(n.target) for n in graph.graph.nodes if n.op == "call_function")
        return graph.forward

    torch.compile(module, backend = backend, fullgraph = True)(x)
    return [t for t in seen if "conv" in t]


def test_every_other_build_keeps_the_convolution_also_compiled(monkeypatch):
    from unsloth.kernels import rocm_patch_conv

    make, shape = CONVS["qwen3_vl"]
    x = torch.randn(shape)
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(rocm_patch_conv, "is_rocm_torch", lambda *a: False)
    conv = make()
    before = dict(conv.__dict__)
    assert install_patch_conv_matmul(nn.Sequential(conv)) == 0
    assert conv.__dict__.keys() == before.keys()
    assert len(_convs_in_graph(conv, x)) == 1
    monkeypatch.setenv(ENV, "1")
    assert install_patch_conv_matmul(nn.Sequential(conv)) == 1
    assert _convs_in_graph(conv, x) == []


@pytest.mark.parametrize("checkpointing", [False, True, "unsloth"])
def test_post_patch_model_wires_a_real_vision_model(checkpointing, monkeypatch):
    """The three load paths of FastVisionModel (base, get_peft_model, saved adapter) all go through post_patch_model."""
    from transformers.trainer import Trainer

    def _fast_inner_training_loop(*args, **kwargs):
        """from_pretrained patches the trainer; this test enters after it."""

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    results = {}
    for arm in ("0", "1"):
        monkeypatch.setenv(ENV, arm)
        model = FastBaseModel.post_patch_model(
            _qwen3_vl(), use_gradient_checkpointing = checkpointing
        )
        convs = [m for m in model.modules() if isinstance(m, nn.Conv3d)]
        assert len(convs) == 1 and ("_conv_forward" in convs[0].__dict__) == (arm == "1")
        for p in model.parameters():
            p.requires_grad_(True)
        model.train()
        torch.manual_seed(3)
        grid = torch.tensor([[1, 4, 6]])
        ids = torch.tensor([[5, 122] + [120] * 6 + [123, 7, 9]])
        loss = model(
            input_ids = ids,
            labels = ids,
            attention_mask = torch.ones_like(ids),
            image_grid_thw = grid,
            pixel_values = torch.randn(24, 3 * 2 * 16 * 16),
            mm_token_type_ids = (ids == 120).long(),
        ).loss
        loss.backward()
        results[arm] = loss.detach(), convs[0].weight.grad.clone()
    torch.testing.assert_close(results["0"][0], results["1"][0], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(results["0"][1], results["1"][1], rtol = 1e-3, atol = 1e-6)
    assert results["1"][1].abs().max() > 0
