# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A norm adds its squares in blocks, and another block size is another order of the same float32 sum. Inductor takes
smaller blocks for a kernel with many loads, so the graph with gradients (the DPO policy pass) and the graph without
(the reference pass) rounded the same norm differently. Our regions keep one block size;
UNSLOTH_BLOCK_FIXED_SUM_BLOCKS=0 leaves it to Inductor."""

import importlib.util
import inspect
import os
import re
import sys

import pytest
import torch

pytest.importorskip("triton")

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_block_compile.py",
)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Generated(BaseException):
    """Raised once Inductor has written the kernels: nothing is built or run."""


def _norm(x, weight):
    y = x.float()
    return (y * torch.pow(y.pow(2).mean(-1, keepdim = True) + 1e-6, -0.5) * weight.float()).type_as(x)


class SandwichDecoderLayer(torch.nn.Module):
    """The part of a Gemma 4 layer after its attention: four norms and three residual adds."""

    def __init__(
        self,
        hidden = 1536,
        inner = 6144,
        per_layer = 256,
    ):
        super().__init__()

        def bf16(*shape):
            weight = torch.zeros(*shape, dtype = torch.bfloat16)
            return torch.nn.Parameter(weight, requires_grad = False)

        self.norms = torch.nn.ParameterList([bf16(hidden) for _ in range(4)])
        self.up = torch.nn.ParameterList([bf16(n, hidden) for n in (inner, inner, per_layer)])
        self.down = torch.nn.ParameterList([bf16(hidden, n) for n in (inner, per_layer)])
        self.scalar = bf16(1)
        # One LoRA pair behind the attention and one behind the MLP: their sums join the norm kernels.
        self.lora_a = torch.nn.ParameterList([bf16(16, n) for n in (hidden, inner)])
        self.lora_b = torch.nn.ParameterList([bf16(hidden, 16) for _ in range(2)])

    def forward(self, x, attention, per_layer, adapter):
        linear, gelu = torch.nn.functional.linear, torch.nn.functional.gelu
        if adapter:
            attention = attention + linear(linear(x, self.lora_a[0]), self.lora_b[0])
        x = x + _norm(attention, self.norms[0])
        h = _norm(x, self.norms[1])
        h = gelu(linear(h, self.up[0]), approximate = "tanh") * linear(h, self.up[1])
        down = linear(h, self.down[0])
        if adapter:
            down = down + linear(linear(h, self.lora_a[1]), self.lora_b[1])
        x = x + _norm(down, self.norms[2])
        h = gelu(linear(x, self.up[2]), approximate = "tanh") * per_layer
        return (x + _norm(linear(h, self.down[1]), self.norms[3])) * self.scalar


def _sum_blocks(
    monkeypatch,
    M,
    adapter,
    grad,
    rows = 8,
    tokens = 160,
):
    """Per norm kernel of the layer's Triton code (written for CPU tensors): its block sizes and warps, then whether
    Inductor may still scale them by a timing run."""
    import torch._inductor.config as inductor_config
    import torch.utils._triton as triton_utils
    from torch._inductor.graph import GraphLowering
    from torch._inductor.runtime import triton_heuristics
    from torch._inductor.runtime.hints import DeviceProperties, ReductionHint

    # A torch that renames any of this must fail here, not skip: the fix hangs on the same code.
    assert hasattr(inductor_config, "cpu_backend") and hasattr(
        inductor_config, "dynamic_scale_rblock"
    )
    written = []

    def stop(self):
        code = self.codegen()
        code = code[0] if isinstance(code, tuple) else code
        written.append(getattr(code, "value", code))
        raise _Generated

    monkeypatch.setattr(triton_utils, "triton_hash_with_backend", lambda: "none")
    monkeypatch.setattr(GraphLowering, "compile_to_module", stop)
    torch._dynamo.reset()
    layer = SandwichDecoderLayer()
    options = {k: v for k, v in M._COMPILE_OPTIONS.items() if k != "triton.cudagraphs"}
    options["cpu_backend"] = "triton"
    # What Inductor fuses on a GPU; for a CPU it stores values at other counts.
    options.update(realize_opcount_threshold = 30, realize_acc_reads_threshold = 8)
    compiled = torch.compile(SandwichDecoderLayer.forward, options = options)
    x, attention, per_layer = (
        torch.zeros(rows, tokens, width, dtype = torch.bfloat16) for width in (1536, 1536, 256)
    )
    with torch.set_grad_enabled(grad), pytest.raises(_Generated):
        compiled(layer, x.requires_grad_(grad), attention.requires_grad_(grad), per_layer, adapter)
    torch._dynamo.reset()
    device = dict(
        type = "cuda",
        index = 0,
        multi_processor_count = 128,
        cc = 89,
        major = 8,
        regs_per_multiprocessor = 65536,
        max_threads_per_multi_processor = 2048,
        warp_size = 32,
    )
    device = DeviceProperties(
        **{k: v for k, v in device.items() if k in inspect.signature(DeviceProperties).parameters}
    )
    choose, found = triton_heuristics._reduction_configs, []
    for sizes, meta in re.findall(
        r"@triton_heuristics\.reduction\(\n\s*size_hints=(\{.*?\}),(.*?)\n\)\n@triton\.jit",
        written[0],
        re.S,
    ):
        counts = {k: int(v) for k, v in re.findall(r"'(num_load|num_reduction)': (\d+)", meta)}
        assert set(counts) == {"num_load", "num_reduction"}
        given = dict(
            size_hints = eval(sizes),
            inductor_meta = {"reduction_hint": ReductionHint.INNER, **counts},
            triton_meta = {"device": device},
            num_dynamic = 0,
        )
        known = inspect.signature(choose).parameters
        configs = choose(**{k: v for k, v in given.items() if k in known})
        scaled = re.search(r"'dynamic_scale_rblock': (True|False)", meta)[1] == "True"
        found.append([*((dict(c.kwargs), c.num_warps) for c in configs), scaled])
    return found


def _installed(monkeypatch, name):
    """The module after it has wrapped a model's layers, without a GPU and without compiling."""
    from torch._inductor.codegen.triton import TritonKernel

    # Set to itself: monkeypatch puts the stock method back after the test.
    monkeypatch.setattr(TritonKernel, "codegen_kernel", TritonKernel.codegen_kernel)
    M = _load(name)
    real_compile, real_available = torch.compile, torch.cuda.is_available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # the install gate only
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    layer = SandwichDecoderLayer(8, 8, 8)
    monkeypatch.setattr(M, "_layers", lambda model: [(layer, True)])
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(M, "_zero3_partitioned", lambda *args: False)
    forward = SandwichDecoderLayer.forward
    monkeypatch.setattr(SandwichDecoderLayer, "forward", forward)
    M.patch_block_compile(layer)
    monkeypatch.setattr(SandwichDecoderLayer, "forward", forward)
    monkeypatch.setattr(torch, "compile", real_compile)
    monkeypatch.setattr(torch.cuda, "is_available", real_available)
    return M


def _sizes(kernels):
    return {config[0]["R0_BLOCK"] for kernel in kernels for config in kernel[:-1]}


def test_every_pass_of_a_layer_sums_its_norms_in_the_same_blocks(monkeypatch):
    """adapter + gradients: the training pass. adapter, no gradients: the first pass of a checkpointed layer and GRPO's
    old log-probabilities. No adapter, no gradients: the reference of DPO, KTO and GRPO's KL term."""
    monkeypatch.delenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", raising = False)
    M = _installed(monkeypatch, "_ublock_sum_blocks_on")
    passes = {
        (adapter, grad): _sum_blocks(monkeypatch, M, adapter, grad)
        for adapter in (True, False)
        for grad in (True, False)
    }
    training = passes[True, True]
    assert len(training) >= 2
    assert all(kernels == training for kernels in passes.values()), passes
    # One size per kernel and none added by a timing run: two runs of one script round alike.
    assert all(len(kernel) == 2 and kernel[-1] is False for kernel in training)


def test_opt_out_leaves_the_block_size_to_inductor(monkeypatch):
    monkeypatch.setenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", "0")
    M = _installed(monkeypatch, "_ublock_sum_blocks_off")
    assert "dynamic_scale_rblock" not in M._COMPILE_OPTIONS
    assert _sizes(_sum_blocks(monkeypatch, M, adapter = True, grad = True)) == {1024, 2048}


def test_kernels_outside_our_regions_keep_inductors_choice(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", raising = False)
    M = _installed(monkeypatch, "_ublock_sum_blocks_other")
    M._COMPILE_OPTIONS.pop("dynamic_scale_rblock", None)
    assert _sizes(_sum_blocks(monkeypatch, M, adapter = True, grad = True)) == {1024, 2048}
