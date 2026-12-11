# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Grouped fp8 eval must not need the Hub kernel inside forward: offline with an empty kernels cache
(or any load error) it takes the dequant path, also under torch.compile; when the kernel loads it is kept."""

import pytest

torch = pytest.importorskip("torch")

_OFFLINE = (
    "Version 4 of 'kernels-community/finegrained-fp8' is not available in the local cache and "
    "Hugging Face Hub is in offline mode."
)


def _setup(monkeypatch, loader):
    from unsloth.kernels import fp8

    if getattr(fp8, "FP8GroupedLinear", None) is None:
        pytest.skip("this transformers has no FP8GroupedLinear")
    import transformers.integrations.finegrained_fp8 as ff8

    if not hasattr(ff8, "load_finegrained_fp8_kernel"):
        pytest.skip("this transformers loads no Hub kernel for grouped fp8")
    import transformers.integrations.hub_kernels as hk

    monkeypatch.setattr(hk, "is_kernels_available", lambda: True)
    monkeypatch.setattr(ff8, "load_finegrained_fp8_kernel", loader)
    # CPU stands in for an sm89+ GPU: the grouped eval path is then decided by the kernel check alone.
    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *a, **k: False)
    # The value an import with `kernels` installed and the loader above leaves (unresolved on newer code).
    monkeypatch.setattr(
        fp8,
        "_FP8_GROUPED_EVAL_KERNEL_OK",
        None
        if hasattr(fp8, "_fp8_grouped_eval_kernel_ready")
        else fp8._fp8_grouped_eval_kernel_ok(),
        raising = False,
    )
    return fp8


def _layer(
    fp8,
    n_groups = 2,
    out_per = 256,
    hidden = 256,
    bs = 128,
):
    torch.manual_seed(0)
    layer = fp8.FP8GroupedLinear(hidden, n_groups * out_per, n_groups, block_size = (bs, bs))
    with torch.no_grad():
        layer.weight.copy_((torch.randn(n_groups * out_per, hidden) * 0.3).to(torch.float8_e4m3fn))
        layer.weight_scale_inv.copy_(torch.rand(n_groups * out_per // bs, hidden // bs) + 0.5)
    layer.eval()
    w = fp8._blockwise_weight_dequant_any_shape(
        layer.weight, layer.weight_scale_inv, [bs, bs], torch.float32
    ).view(n_groups, out_per, hidden)
    return layer, w


def _offline_loader():
    raise ValueError(_OFFLINE)


@pytest.mark.parametrize("compiled", [False, True])
def test_offline_grouped_eval_uses_the_dequant_path(monkeypatch, compiled):
    fp8 = _setup(monkeypatch, _offline_loader)
    layer, w = _layer(fp8)
    x = torch.randn(3, 2, 256)
    torch._dynamo.reset()
    fwd = torch.compile(layer, backend = "aot_eager") if compiled else layer
    with torch.no_grad():
        out = fwd(x)
    torch.testing.assert_close(out, torch.einsum("bgi,goi->bgo", x, w), rtol = 1e-4, atol = 1e-4)


def test_offline_grouped_eval_compiles_fullgraph_without_loading_in_the_graph(monkeypatch):
    calls = []

    def loader():
        calls.append(1)
        _offline_loader()

    fp8 = _setup(monkeypatch, loader)
    layer, w = _layer(fp8)
    x = torch.randn(3, 2, 256)
    torch._dynamo.reset()
    out = torch.compile(layer, backend = "aot_eager", fullgraph = True)(x)
    out2 = layer(x)
    torch.testing.assert_close(out, torch.einsum("bgi,goi->bgo", x, w), rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(out2, out)
    assert len(calls) == 1, f"kernel load attempted {len(calls)} times, expected once"


def test_loadable_kernel_keeps_the_upstream_eval_path(monkeypatch):
    fp8 = _setup(monkeypatch, lambda: object())
    reached = []

    def _upstream(layer, x):  # traceable stand-in for transformers' eval kernel
        reached.append(1)
        return x * 2

    monkeypatch.setattr(fp8, "_fp8_grouped_forward_orig", _upstream)
    layer, _ = _layer(fp8)
    x = torch.randn(3, 2, 256)
    torch._dynamo.reset()
    out = torch.compile(
        lambda t: fp8._fp8_grouped_forward(layer, t), backend = "eager", fullgraph = True
    )(x)
    torch.testing.assert_close(out, x * 2)
    assert reached, "eval left the Hub kernel path although the kernel loaded"
