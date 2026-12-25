# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA on native int8 layers on Radeon: added inside the int8 GEMM (``diffusion_rdna_lora``), one read of the input
for every layer that shares it, and today's addmm wherever that does not apply. CPU: the launches run as reference
math; the kernels themselves run in Triton's interpreter."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_lora_addmm as addmm  # noqa: E402
from core.inference import diffusion_native_quant as nq  # noqa: E402
from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import diffusion_rdna_lora as rl  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
K, NAMES = 512, ("to_q", "to_k", "to_v", "ff")


@pytest.fixture()
def card(monkeypatch):
    """A card whose check passed; ``seen`` lists the launches."""
    from peft.tuners.lora.layer import Linear

    seen: list = []
    real_addmm = torch.addmm

    def down(x2, a, s, h, m, r, k):
        seen.append(("down", r))
        h.copy_((x2.float() @ a.float().t()) * s)

    def mm(tile, xq, xs, wq, ws, bias, h, up, out):
        seen.append(("mm", up.shape[1]))
        out.copy_(
            rdna.reference_mm(xq, xs, wq, ws, bias, torch.float32) + h.float() @ up.float().t()
        )

    monkeypatch.setattr(Linear, "forward", Linear.forward)  # undone after the test
    assert addmm.install()
    gemm.resolve_peft_forward()
    monkeypatch.setattr(rl, "_launch_down", down)
    monkeypatch.setattr(rl, "_launch_mm", mm)
    monkeypatch.setattr(rl, "_tile", lambda *a: (64, 128, 128, 8, 4, 2))
    ops = rl._ops()
    state = {
        "on": {None: True},
        "why": {},
        "broken": None,
        "down": ops.down,
        "mm": ops.mm,
        "calls": [0],
    }
    monkeypatch.setattr(rl, "_STATE", state)
    rstate = {"devices": {}, "on": {None: True}, "broken": None}
    rstate.update(rotq = rdna.reference_rotq, mm = rdna.reference_mm)
    monkeypatch.setattr(rdna, "_STATE", rstate)
    monkeypatch.setattr(rdna, "prepare", lambda device = None: True)
    monkeypatch.setattr(nq.native_linear_class(), "_rdna_on", lambda self, x: bool(self._rdna))
    monkeypatch.setattr(
        torch, "addmm", lambda *a, **k: seen.append(("addmm", 0)) or real_addmm(*a, **k)
    )
    yield seen
    torch._dynamo.reset()


class _Block(torch.nn.Module):
    def __init__(self, bias, adapters, targets):
        super().__init__()
        from core.inference.diffusion_lora_files import _native_layers_as_linears
        from peft import LoraConfig, inject_adapter_in_model

        torch.manual_seed(0)
        for i, name in enumerate(NAMES):
            lin = torch.nn.Linear(K, 256 * (i + 1), bias = bias, dtype = torch.bfloat16)
            layer = nq.native_linear_class()(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
            layer._rdna = True
            setattr(self, name, layer)
        for name, rank in adapters:
            cfg = LoraConfig(
                r = rank, lora_alpha = rank, target_modules = targets, init_lora_weights = False
            )
            with _native_layers_as_linears(self):
                inject_adapter_in_model(cfg, self, adapter_name = name)
        for m in self.wrappers():
            m.set_adapter([name for name, _ in adapters])
            for name, _ in adapters:
                m.lora_A[name].to(torch.bfloat16)
                m.lora_B[name].to(torch.bfloat16)
                m.scaling[name] = torch.tensor(0.8)

    def wrappers(self):
        return [m for m in self.modules() if isinstance(m.__dict__.get("scaling"), dict)]

    def forward(self, x):
        layers = tuple(getattr(self, n) for n in NAMES)
        return tuple(gemm.shared_rotq_linears(x, layers) or [m(x) for m in layers])


def _block(
    bias = False,
    adapters = (("style", 4),),
    targets = NAMES,
):
    return _Block(bias, adapters, list(targets)).eval().requires_grad_(False)


def _x(rows = 20):
    return torch.randn(1, rows, K, generator = torch.Generator().manual_seed(1)).to(torch.bfloat16)


def _exact(block, x):
    out = []
    for m in (getattr(block, n) for n in NAMES):
        base = getattr(m, "base_layer", m)
        q, s = rdna.reference_rotq(x, base.rot_group)
        ws = base.weight_scale.view(torch.float32)
        y = rdna.reference_mm(q, s, base.weight_q, ws, base.bias, torch.float32)
        for a in getattr(m, "active_adapters", ()) if m is not base else ():
            y = (
                y
                + x.float()
                @ m.lora_A[a].weight.float().t()
                @ m.lora_B[a].weight.float().t()
                * m.scaling[a]
            )
        out.append(y)
    return out


def _run(block, x):
    with torch.no_grad():
        return block(x)


def _err(got, want):
    return max(float((g.float() - w).norm() / w.norm()) for g, w in zip(got, want))


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("adapters", [(("style", 4),), (("style", 4), ("detail", 20))])
def test_layers_on_one_input_read_it_once_and_add_inside_the_gemm(
    card, monkeypatch, bias, adapters
):
    block, x = _block(bias, adapters), _x()
    rank = sum(r for _, r in adapters)
    got = _run(block, x)
    assert card == [("down", 4 * rank)] + [("mm", rank)] * 4
    assert rl._STATE["calls"] == [4]
    card.clear()
    monkeypatch.setitem(rl._STATE, "on", {None: False})
    old = _run(block, x)
    assert card == [("addmm", 0)] * 4
    want = _exact(block, x)
    assert _err(got, want) <= _err(old, want) < 0.01


def test_a_layer_alone_and_a_layer_without_an_adapter(card):
    block, x = _block(targets = ("to_q", "to_v")), _x()
    got = _run(block, x)
    assert card == [("down", 8), ("mm", 4), ("mm", 4)]
    assert _err(got, _exact(block, x)) < 0.01
    card.clear()
    with torch.no_grad():
        alone = (block.to_q(x), block.to_k(x))
    # not bit for bit: a CPU product may round by the width of the stacked A
    assert _err(alone, [y.float() for y in got[:2]]) < 0.01
    assert card == [("down", 4), ("mm", 4)]


def test_strength_zero_runs_the_plain_gemm(card):
    block, x = _block(), _x()
    for m in block.wrappers():
        m.__dict__["_disable_adapters"] = True
    assert _err(_run(block, x), [y.float() for y in _run(_block(adapters = ()), x)]) == 0
    assert card == []


def test_a_strength_change_compiles_nothing(card):
    block, x, graphs = _block(), _x(), []
    target = torch.compile(block, backend = lambda gm, _x: graphs.append(gm) or gm, fullgraph = True)
    first = _run(target, x)
    assert all(map(torch.equal, first, _run(block, x)))
    for m in block.wrappers():
        m.scaling["style"].fill_(0.3)
    card.clear()
    got = _run(target, x)
    assert len(graphs) == 1 and card == [("down", 16)] + [("mm", 4)] * 4
    assert all(map(torch.equal, got, _run(block, x))) and not torch.equal(got[0], first[0])


@pytest.mark.parametrize("fails", ["down", "mm"])
def test_a_failed_launch_gives_the_sum_of_the_addmm(card, monkeypatch, fails):
    def boom(*a, **k):
        raise RuntimeError("no kernel")

    block, x = _block(), _x()
    monkeypatch.setattr(rl, "_launch_" + fails, boom)
    monkeypatch.setattr(rdna, "_mm_launch", rdna.reference_mm)
    for _ in range(2):  # the second call goes straight to the addmm
        assert _err(_run(block, x), _exact(block, x)) < 0.01
    assert "no kernel" in rl._STATE["broken"]


@pytest.mark.parametrize("case", ["dropout", "fp32 adapter", "epilogue off", "hooked base"])
def test_other_adapters_keep_their_own_path(card, monkeypatch, case):
    block, x = _block(), _x()
    if case == "dropout":
        block.to_q.lora_dropout["style"] = torch.nn.Dropout(0.1).eval()
    elif case == "fp32 adapter":
        block.to_q.lora_A["style"].float()
        block.to_q.lora_B["style"].float()
    elif case == "epilogue off":
        monkeypatch.setenv(addmm.LORA_ADDMM_ENV, "0")
    else:
        block.to_q.base_layer.register_forward_hook(lambda *_: None)
    assert _err(_run(block, x), _exact(block, x)) < 0.01
    assert ("down", 16) not in card


def test_the_check_runs_once_per_card_and_a_kill_switch_keeps_the_addmm(monkeypatch):
    checks = []
    monkeypatch.setattr(rl, "_STATE", {**rl._STATE, "on": {}, "why": {}})
    monkeypatch.setattr(rdna, "enabled_for", lambda index: index == 0)
    monkeypatch.setattr(rl, "_kernels", lambda: object())
    monkeypatch.setattr(rl, "_build", lambda device: None)
    monkeypatch.setattr(rl, "_check", lambda device: checks.append(device))
    monkeypatch.setitem(rdna._STATE, "on", {0: True, 1: False})
    rl.prepare_cards()
    rl.prepare_cards()
    assert rl._STATE["on"] == {0: True} and len(checks) == 1
    monkeypatch.setattr(rl, "_STATE", {**rl._STATE, "on": {}, "why": {}})
    monkeypatch.setenv(rl.RDNA_LORA_ENV, "0")
    assert rl.prepare(0) is False and len(checks) == 1
    monkeypatch.delenv(rl.RDNA_LORA_ENV)
    monkeypatch.setattr(rl, "_STATE", {**rl._STATE, "on": {}, "why": {}})
    monkeypatch.setattr(rl, "_check", lambda device: "sum differs")
    assert rl.prepare(0) is False and rl._STATE["why"] == {0: "sum differs"}


@pytest.mark.parametrize(
    "rank, block", [(1, 16), (16, 16), (17, 32), (96, 128), (128, 128), (300, 128)]
)
def test_rank_blocks_hold_the_summed_rank_or_step_through_it(rank, block):
    assert rl._rank_block(rank) == block


def test_the_measured_card_uses_one_tile_for_large_calls(monkeypatch):
    """The plain GEMM's K > 4096 tile was slower with an adapter than main's separate sum on Linux."""
    arch = ["gfx1151"]
    monkeypatch.setattr(rdna, "_card_arch", lambda device: arch[0])
    for k in (3072, 9216, 12288):
        assert rl._tile(4176, k, None) == (64, 128, 128, 8, 4, 2)
        assert rl._tile(80, k, None) == rdna._mm_cfg(80, k, "gfx1151")
    arch[0] = "gfx1201"  # not measured with an adapter: its plain tiles
    assert rl._tile(4176, 9216, None) == rdna._mm_cfg(4176, 9216, "gfx1201")


@pytest.mark.parametrize("fault", [None, "scale", "adapter column", "one row", "nan"])
def test_the_check_takes_bf16_roundings_and_refuses_a_wrong_kernel(card, monkeypatch, fault):
    """The launches as bf16 math with one rounding each, as the kernels do it: a check that refuses those turns the
    whole path off on every card."""
    good_down, good_mm = rl._launch_down, rl._launch_mm

    def down(x2, a, s, h, m, r, k):
        good_down(x2, a, torch.ones_like(s) if fault == "scale" else s, h, m, r, k)

    def mm(tile, xq, xs, wq, ws, bias, h, up, out):
        up = up.roll(1, dims = 1) if fault == "adapter column" else up
        good_mm(tile, xq, xs, wq, ws, bias, h, up, out)
        if fault == "one row":
            out[-1] = out[-2]
        elif fault == "nan":
            out[0, 0] = float("nan")

    monkeypatch.setattr(rl, "_launch_down", down)
    monkeypatch.setattr(rl, "_launch_mm", mm)
    why = rl._check(torch.device("cpu"))
    assert (why is None) == (fault is None), why


_INTERP = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    from core.inference import diffusion_rdna_lora as rl
    torch.cuda.device = lambda d: contextlib.nullcontext()
    torch.manual_seed(0)
    HF = torch.float16  # the interpreter has no bf16
    err = lambda got, want: float((got.double() - want).norm() / want.norm())
    for k, m, ranks, bias in ((768, 70, (32,), False), (3072, 33, (8, 20, 4), True), (200, 20, (130, 16), False)):
        x = (torch.randn(m, k) * 3).to(HF)
        downs = [(torch.randn(q, k) * 0.05).to(HF) for q in ranks]
        ups = [(torch.randn(48, q) * 0.5).to(HF) for q in ranks]
        scales = [torch.tensor(0.5 + i) for i in range(len(ranks))]
        h = rl._down(x, downs, scales)
        want = torch.cat([x.double() @ d.double().t() * float(s) for d, s in zip(downs, scales)], 1)
        assert err(h, want) < 4e-4, (k, m)
        xq, xs = r.reference_rotq(x, 0)
        wq = torch.randint(-127, 128, (48, k), dtype = torch.int8)
        ws = torch.rand(48) * 1e-3 + 1e-4
        b = torch.randn(48).to(HF) if bias else None
        base = xq.double() @ wq.double().t() * xs.double() * ws.double() + (b.double() if bias else 0)
        at = 0
        for up, q in zip(ups, ranks):
            got = rl._mm(xq, xs, wq, ws, b, h, at, [up], HF)
            exact = base + want[:, at : at + q] @ up.double().t()
            old = rl.reference_mm(xq, xs, wq, ws, b, h[:, at : at + q], up, HF)
            assert err(got, exact) < 4e-4 and err(got, exact) <= err(old, exact) * 1.02, (k, m, q)
            at += q
        got = rl._mm(xq, xs, wq, ws, b, h, 0, ups, HF)
        assert err(got, base + want @ torch.cat(ups, 1).double().t()) < 4e-4
    assert not rl._STATE["broken"], rl._STATE["broken"]
    print("INTERP_OK")
    """
)


def test_kernels_in_the_interpreter_are_no_further_from_the_exact_sum(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP, encoding = "utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 600,
        env = dict(os.environ, CUDA_VISIBLE_DEVICES = ""),
    )
    assert "INTERP_OK" in proc.stdout, proc.stderr[-3000:]
