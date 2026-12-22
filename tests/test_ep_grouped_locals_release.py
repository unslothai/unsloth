"""Grouped local experts under expert parallel (transformers 4.x ModuleList experts with LoRA on every projection):
the packed gate/up output is dead before the down GEMM, and the result matches the per-expert loop."""

import types
import weakref

import pytest
import torch

peft = pytest.importorskip("peft")


def _grouped_ok():
    if not torch.cuda.is_available():
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_supported_on
        return bool(_grouped_mm_supported_on(torch.device("cuda", torch.cuda.current_device())))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _grouped_ok(), reason = "needs a CUDA GPU with torch._grouped_mm")


def _experts(
    n = 4,
    hidden = 64,
    inter = 128,
):
    import transformers.models.qwen3_moe.modeling_qwen3_moe as qwen3_moe
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3MoeConfig

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        hidden_size = hidden, moe_intermediate_size = inter, intermediate_size = inter
    )
    root = torch.nn.Module()
    root.lst = torch.nn.Module()
    for e in range(n):
        root.lst.add_module(str(e), qwen3_moe.Qwen3MoeMLP(config, intermediate_size = inter))
    root = root.to("cuda", torch.bfloat16).requires_grad_(False)
    model = get_peft_model(
        root, LoraConfig(r = 8, lora_alpha = 16, target_modules = ["gate_proj", "up_proj", "down_proj"])
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.05)
    return model.base_model.model.lst


def test_grouped_locals_release_packed_gate_up_before_down(monkeypatch):
    from unsloth.models import ep_expert_lists as lists
    from unsloth_zoo.temporary_patches import moe_grouped_modulelist as zoo

    monkeypatch.delenv(lists._GROUPED_ENV, raising = False)
    lst = _experts()
    counts = [5, 0, 7, 4]
    rows = torch.randn(sum(counts), 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    ids = torch.tensor([e for e, c in enumerate(counts) for _ in range(c)], device = "cuda")
    perm = torch.randperm(ids.numel(), device = "cuda")
    ids = ids[torch.argsort(perm)]
    perm = torch.argsort(ids, stable = True)
    orig, outs, alive_at_down = zoo._grouped_expert_gemm, [], []

    def spy(x, offsets, weight_fn, recompute):
        if outs:  # the second call is the down projection
            alive_at_down.append(outs[0]() is not None)
        out = orig(x, offsets, weight_fn, recompute)
        outs.append(weakref.ref(out))
        return out

    monkeypatch.setattr(zoo, "_grouped_expert_gemm", spy)
    shard = types.SimpleNamespace(lo = 0, hi = 4)
    y = lists._grouped_locals(shard, lst, rows, perm, counts)
    assert y is not None, getattr(shard, "grouped_declined", None)
    assert alive_at_down == [False], alive_at_down
    y.float().sum().backward()
    # The per-expert loop on the same rows (bf16 rounding differs, so a tolerance).
    ref = torch.zeros_like(y)
    for e, c in enumerate(counts):
        if c:
            idx = (ids == e).nonzero().flatten()
            ref[idx] = lst._modules[str(e)](rows.detach()[idx])
    torch.testing.assert_close(y.detach().float(), ref.float(), rtol = 3e-2, atol = 3e-2)
