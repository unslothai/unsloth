# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A norm adds its squares in blocks, and another block size is another order of the same float32 sum. Inductor picks the
size per kernel, by the number of tensors it reads and by timing two sizes, separately for the graph with gradients (the
DPO policy pass) and the one without (the reference), so the same norm could round differently in the two passes. Our
regions give both one size, untimed; UNSLOTH_BLOCK_FIXED_SUM_BLOCKS=0 leaves it to Inductor. Inductor offers a second
size in two ways: a larger block for models wider than 2048 (Gemma 4 E4B: 2560), half the block where a norm needs many
registers (Gemma 4 E2B: 1536)."""

import contextlib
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
PASSES = [(adapter, grad) for adapter in (True, False) for grad in (True, False)]
WIDTHS = [1536, 2560]
# What Inductor asks of a card: an RTX 3090 and an RTX 50 card, whose default block is smaller.
CARDS = [dict(cc = 86, major = 8), dict(cc = 120, major = 12)]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Generated(BaseException):
    """Raised once Inductor has written the kernels: nothing is built or run."""


class _Layer(torch.nn.Module):
    """A post-attention norm, a residual add and (`norms` = 2) the next norm, which Inductor fuses into one kernel."""

    def __init__(self, width, norms):
        super().__init__()
        self.norms = norms
        self.weight = torch.nn.Parameter(torch.zeros(2, width, dtype = torch.bfloat16), False)
        self.adapter = torch.nn.Parameter(torch.zeros(width, dtype = torch.bfloat16), False)

    def norm(self, x, weight):
        y = x.float()
        return (
            y * torch.pow(y.pow(2).mean(-1, keepdim = True) + 1e-6, -0.5) * weight.float()
        ).type_as(x)

    def forward(self, x, attention, adapter):
        attention = attention + x * self.adapter if adapter else attention
        x = x + self.norm(attention, self.weight[0])
        return x + self.norm(x, self.weight[1]) if self.norms > 1 else x


def _hooked(
    monkeypatch,
    name,
    switch = None,
):
    """The module with its hook installed as patch_block_compile does; monkeypatch removes the hook after the test."""
    from torch._inductor.codegen.triton import TritonKernel

    if switch is None:
        monkeypatch.delenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", switch)
    # Another test in this process may have installed the hook of the real module: start from torch's own method.
    stock = TritonKernel.codegen_kernel
    while getattr(stock, "_unsloth_fixed_sum_blocks", False):
        stock = stock.__wrapped__
    monkeypatch.setattr(TritonKernel, "codegen_kernel", stock)
    M = _load(name)
    getattr(M, "_norm_sums_in_fixed_blocks", lambda: None)()
    return M


def _options(M):
    import torch._inductor.config as inductor_config

    # A torch that renames any of this must fail here, not skip: the fix is one of these options.
    assert hasattr(inductor_config, "cpu_backend") and hasattr(
        inductor_config, "dynamic_scale_rblock"
    )
    options = {k: v for k, v in M._COMPILE_OPTIONS.items() if k != "triton.cudagraphs"}
    # Triton code for CPU tensors, with the values stored that Inductor stores on a GPU.
    return {
        **options,
        "cpu_backend": "triton",
        "realize_opcount_threshold": 30,
        "realize_acc_reads_threshold": 8,
    }


def _norm_kernels(monkeypatch, run):
    """[sizes, half the block too?] of every norm kernel Inductor writes for the first graph `run` compiles, on each of
    CARDS. More than one size, or half the block too: Inductor times them at first use and keeps the fastest."""
    import torch.utils._triton as triton_utils
    from torch._inductor.graph import GraphLowering
    from torch._inductor.runtime import triton_heuristics
    from torch._inductor.runtime.hints import DeviceProperties, ReductionHint

    written = []

    def stop(self):
        code = self.codegen()
        code = code[0] if isinstance(code, tuple) else code
        written.append(getattr(code, "value", code))
        raise _Generated

    with monkeypatch.context() as patch, pytest.raises(_Generated):
        patch.setattr(triton_utils, "triton_hash_with_backend", lambda: "none")
        patch.setattr(GraphLowering, "compile_to_module", stop)
        torch._dynamo.reset()
        run()
    torch._dynamo.reset()
    card = dict(
        type = "cuda",
        index = 0,
        multi_processor_count = 82,
        regs_per_multiprocessor = 65536,
        max_threads_per_multi_processor = 2048,
        warp_size = 32,
    )
    known = inspect.signature(DeviceProperties).parameters
    devices = [
        DeviceProperties(**{k: v for k, v in {**card, **c}.items() if k in known}) for c in CARDS
    ]
    choose, found = triton_heuristics._reduction_configs, []
    known = inspect.signature(choose).parameters
    for kernel in re.findall(
        r"@triton_heuristics\.reduction\(\n(.*?)\n\)\n@triton\.jit", written[0], re.S
    ):
        # The whole record, not only the counts: the offer of a larger block is one of its entries.
        meta = eval(re.search(r"^\s*inductor_meta=(\{.*\}),?$", kernel, re.M)[1])
        assert {"num_load", "num_reduction", "dynamic_scale_rblock"} <= set(meta)
        for device in devices:
            given = dict(
                size_hints = eval(re.search(r"size_hints=(\{.*?\})", kernel)[1]),
                inductor_meta = {**meta, "reduction_hint": ReductionHint.INNER},
                triton_meta = {"device": device},
                num_dynamic = 0,
            )
            configs = choose(**{k: v for k, v in given.items() if k in known})
            found.append(
                ([(dict(c.kwargs), c.num_warps) for c in configs], meta["dynamic_scale_rblock"])
            )
    return found


def _small_layer(monkeypatch, M, width, norms, adapter, grad):
    layer, compiled = _Layer(width, norms), torch.compile(_Layer.forward, options = _options(M))
    x, attention = (torch.zeros(8, 160, width, dtype = torch.bfloat16) for _ in range(2))

    def run():
        with torch.set_grad_enabled(grad):
            compiled(layer, x.requires_grad_(grad), attention.requires_grad_(grad), adapter)

    return _norm_kernels(monkeypatch, run)


def _timed(kernels):
    return any(len(sizes) > 1 or half_too for sizes, half_too in kernels)


@pytest.mark.parametrize("norms", [1, 2])
@pytest.mark.parametrize("width", WIDTHS)
def test_every_pass_gets_the_same_untimed_size(monkeypatch, width, norms):
    M = _hooked(monkeypatch, "_ublock_stock", "0")
    stock = _small_layer(monkeypatch, M, width, norms, True, True)
    assert stock and _timed(stock)
    M = _hooked(monkeypatch, "_ublock_fixed")
    for adapter, grad in PASSES:
        kernels = _small_layer(monkeypatch, M, width, norms, adapter, grad)
        assert not _timed(kernels), (adapter, grad)
        # The size is one that Inductor has for the training graph.
        assert len(kernels) == len(stock), (adapter, grad)
        assert all(k[0][0] in s[0] for k, s in zip(kernels, stock)), (adapter, grad)


def test_models_wider_than_2048_are_offered_two_sizes(monkeypatch):
    """Without this offer the hook would not be needed for them: then the count of 9 in it can go."""
    M = _hooked(monkeypatch, "_ublock_offer", "0")
    M._COMPILE_OPTIONS["dynamic_scale_rblock"] = False
    kernels = _small_layer(monkeypatch, M, 2560, 1, True, True)
    assert len(kernels) == len(CARDS)
    assert all(len(sizes) > 1 and not half_too for sizes, half_too in kernels), kernels


def test_kernels_outside_our_regions_keep_inductors_choice(monkeypatch):
    M = _hooked(monkeypatch, "_ublock_other")
    M._COMPILE_OPTIONS.pop("dynamic_scale_rblock", None)
    assert _timed(_small_layer(monkeypatch, M, 1536, 2, True, True))


@pytest.mark.parametrize("width", WIDTHS)
def test_every_pass_of_a_gemma4_layer_gets_the_same_sizes(monkeypatch, width):
    """adapter + gradients: training. adapter, no gradients: the first pass of a checkpointed layer. No adapter, no
    gradients: the reference of DPO, KTO and GRPO's KL term."""
    gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    peft = pytest.importorskip("peft")
    M = _hooked(monkeypatch, "_ublock_gemma4")
    config = gemma4.Gemma4TextConfig(
        vocab_size = 64,
        vocab_size_per_layer_input = 64,
        hidden_size = width,
        intermediate_size = 4 * width,
        num_hidden_layers = 1,
        num_kv_shared_layers = 0,
        num_attention_heads = 8,
        num_key_value_heads = 1,
        head_dim = 256,
        hidden_size_per_layer_input = 256,
        layer_types = ["sliding_attention"],
        pad_token_id = 0,
        attn_implementation = "sdpa",
    )
    model = peft.get_peft_model(
        gemma4.Gemma4TextModel(config).to(torch.bfloat16),
        peft.LoraConfig(
            r = 16,
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
        autocast_adapter_dtype = False,
    ).train()
    layer = model.base_model.model.layers[0]
    forward, found = layer.forward, {}
    for adapter, grad in PASSES:
        layer.forward = torch.compile(forward, options = _options(M))

        def run():
            embeds = torch.zeros(8, 160, width, dtype = torch.bfloat16, requires_grad = grad)
            ids = torch.ones(8, 160, dtype = torch.long)
            per_layer = torch.zeros(8, 160, 1, 256, dtype = torch.bfloat16)
            off = contextlib.nullcontext() if adapter else model.disable_adapter()
            with off, torch.set_grad_enabled(grad):
                model(
                    inputs_embeds = embeds,
                    per_layer_inputs = per_layer,
                    attention_mask = ids,
                    use_cache = False,
                )

        found[adapter, grad] = _norm_kernels(monkeypatch, run)
    training = found[True, True]
    assert len(training) >= 3 * len(CARDS)
    assert all(kernels == training for kernels in found.values()), found
    assert not _timed(training)
