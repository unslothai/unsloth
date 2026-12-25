# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""4-bit decode with LoRA on NVIDIA: the LoRA part is written first and the NF4 kernel adds it to its fp32 sums, so an
update smaller than half a bf16 step of the output is kept. The kernels run in Triton's CPU interpreter, in a fresh
process that loads nf4_gemv.py from this checkout; the routing runs on the CPU with a stand-in kernel."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from real_accelerator import has_real_cuda

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = """
import json, os, sys, types
os.environ["TRITON_INTERPRET"] = "1"
import torch
from packaging.version import Version

root = os.path.join(REPO, "unsloth")
for name, path in [("pkg", root), ("pkg.kernels", os.path.join(root, "kernels")), ("unsloth_zoo", None), ("unsloth_zoo.utils", None)]:
    mod = types.ModuleType(name)
    mod.__path__ = [] if path is None else [path]
    sys.modules[name] = mod
sys.modules["unsloth_zoo.utils"].Version = Version
from pkg.kernels import nf4_gemv as V
assert os.path.realpath(V.__file__) == os.path.realpath(os.path.join(root, "kernels", "nf4_gemv.py")), V.__file__
V._capability = lambda index: (8, 0)
V.launch = lambda kernel, grid, args, n, constexprs, *rest, **options: kernel[grid](*args, **constexprs)

N, K, BLOCK = 24, 256, 64
torch.manual_seed(0)
levels = torch.linspace(-1, 1, 16)
nibbles = torch.randint(0, 16, (N, K))
weight = (nibbles[:, ::2] * 16 + nibbles[:, 1::2]).to(torch.uint8).reshape(-1, 1)
absmax = torch.rand(N * K // BLOCK) + 0.5
W32 = levels[nibbles] * absmax.reshape(N, -1).repeat_interleave(BLOCK, 1)
def run(X, out, bias = None, add_out = False):
    return V._launch(V._KERNELS, X, weight, absmax, None, None, None, levels, out, N, K, BLOCK, 0, max_rows = 8, bias = bias, add_out = add_out)
try:
    run(torch.ones(2, 1, K, dtype = torch.float16), torch.empty((2, 1, N), dtype = torch.float16))
except Exception as error:
    if "mask has unsupported dtype" in repr(error):
        print("SKIP " + repr(error)[:200])
        raise SystemExit(0)
    raise
res = []
for kernel in ("bytes", "words"):
    V._FORCE_KERNEL = kernel
    for M in (1, 2, 3, 4, 8):
        X = torch.randn(M, 1, K).half()
        base = X[:, 0].float() @ W32.t()
        # A twentieth of an fp16 step of the output: lost when added to a rounded output.
        small = base.abs() * 2.0 ** -11 / 5 * torch.where(torch.rand(M, N) < 0.5, -1, 1)
        for bias in (None, torch.randn(N).half()):
            want = base + small + (0 if bias is None else bias.float())
            # A strided out with a sentinel between the rows, as the decode buffers are.
            wide = torch.full((M, 1, N + 5), 7.0, dtype = torch.float16)
            out = wide[:, :, :N]
            out.copy_(small[:, None])
            run(X, out, bias, True)
            plain = run(X, torch.full((M, 1, N), float("nan"), dtype = torch.float16), bias)[:, 0]
            wrong = lambda got: ((got.float() - want).abs() > 0.51 * (torch.nextafter(want.half(), torch.tensor(float("inf"), dtype = torch.float16)) - want.half()).abs() + 1e-5).float().mean().item()
            res.append([kernel, M, bias is not None, wrong(out[:, 0]), bool((wide[:, :, N:] == 7).all()), bool(plain.isfinite().all())])
print("OUT " + json.dumps(res))
"""


def test_kernels_add_what_out_holds_before_rounding():
    code = f"REPO = {REPO!r}\n" + textwrap.dedent(BODY)
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    skipped = [l for l in proc.stdout.splitlines() if l.startswith("SKIP ")]
    if skipped:
        pytest.skip("this Triton's CPU interpreter cannot run the rows kernel: " + skipped[0][5:])
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    results = json.loads(lines[-1][4:])
    assert len(results) == 20
    for kernel, M, bias, wrong, gaps_kept, plain_ok in results:
        # Correctly rounded sums everywhere, nothing written between the rows, and a plain call never reads out.
        assert wrong == 0 and gaps_kept and plain_ok, (kernel, M, bias, wrong)


def _state(utils, N, K):
    class State:
        blocksize, shape, nested, quant_type = 64, (N, K), False, "nf4"

    return State()


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("bias_dtype", [None, "same", "float32"])
def test_lora_is_written_first_and_rounded_once(monkeypatch, rows, bias_dtype):
    U = pytest.importorskip("unsloth.kernels.utils")
    N, K, r, dtype = 96, 128, 4, torch.bfloat16
    g = torch.Generator().manual_seed(rows)
    X = torch.randn(rows, 1, K, generator = g).to(dtype)
    W = torch.randn(N, K, generator = g)
    A, B = (
        (torch.randn(r, K, generator = g) * 0.01).to(dtype),
        torch.randn(N, r, generator = g).to(dtype),
    )
    bias = None if bias_dtype is None else torch.randn(N, generator = g)
    if bias_dtype == "same":
        bias = bias.to(dtype)
    B = B * 0.01

    def kernel(
        X,
        weight,
        quant_state,
        out,
        bias = None,
        add_out = False,
    ):
        assert add_out
        total = X[:, 0].float() @ W.t() + out[:, 0].float() + (0 if bias is None else bias.float())
        out[:, 0].copy_(total)
        return out

    monkeypatch.setattr(U, "_gemv_rows", kernel)
    monkeypatch.setattr(U, "_gemv_rows_cap", lambda device: 4)
    for name in ("_USE_NF4_KERNELS", "_TRITON_GEMV_EAGER"):
        monkeypatch.setattr(U, name, True)
    monkeypatch.setattr(U, "_lora_first_decode", lambda device, rows: True)
    base = X[:, 0].float() @ W.t()
    lora = 2.0 * (X[:, 0].float() @ A.float().t()) @ B.float().t()
    wide = torch.full((rows, 1, N + 7), float("nan"), dtype = dtype)
    out = U._nf4_onto_lora(X, W, _state(U, N, K), A, B, 2.0, bias, wide[:, :, :N])
    assert out.data_ptr() == wide.data_ptr() and wide[:, :, N:].isnan().all()
    fresh = U._nf4_onto_lora(X, W, _state(U, N, K), A, B, 2.0, bias)
    assert torch.equal(fresh, out)
    want = base + (0 if bias is None else bias.float())
    if bias_dtype != "float32":
        # One rounding of the whole sum. Twice rounded, most of an update this small is lost.
        assert torch.equal(out[:, 0], (want + lora.to(dtype).float()).to(dtype))
        twice = (want.to(dtype) + lora.to(dtype)).float()
        error = lambda got: (got - want - lora).norm()
        assert error(out[:, 0].float()) < error(twice)
    # More rows than our kernel takes, or a weight row that ends inside a block: the caller's own path runs.
    monkeypatch.setattr(U, "_gemv_rows_cap", lambda device: rows - 1)
    assert U._nf4_onto_lora(X, W, _state(U, N, K), A, B, 2.0) is None


@pytest.mark.skipif(not has_real_cuda(), reason = "needs an NVIDIA GPU")
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_decode_step_on_a_gpu(rows, monkeypatch):
    import bitsandbytes as bnb

    U = pytest.importorskip("unsloth.kernels.utils")
    monkeypatch.setattr(U, "_lora_first_decode", lambda device, rows: True)
    monkeypatch.setattr(U, "_gemv_rows_cap", lambda device: rows)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    N, K, r = 1536, 2048, 16
    g = torch.Generator("cuda").manual_seed(0)
    draw = lambda *s: torch.randn(s, generator = g, device = "cuda")
    base = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4")
    base.weight = bnb.nn.Params4bit(
        (draw(N, K) * 0.02).cpu(), requires_grad = False, quant_type = "nf4"
    )
    base = base.cuda()
    X = draw(rows, 1, K).to(dtype)
    A, B = (draw(r, K) * 0.02).to(dtype), (draw(N, r) * 0.0002).to(dtype)
    state = base.weight.quant_state
    before = U.LORA_FIRST_STATS["calls"]
    with torch.inference_mode():
        out = U._nf4_onto_lora(X, base.weight, state, A, B, 2.0)
        again = U._nf4_onto_lora(X, base.weight, state, A, B, 2.0, None, torch.empty_like(out))
        exact = (
            X[:, 0].float()
            @ U.fast_dequantize(base.weight, state, dtype = dtype).float().reshape(N, K).t()
        )
    lora = 2.0 * (X[:, 0].float() @ A.float().t()) @ B.float().t()
    assert U.LORA_FIRST_STATS["calls"] == before + 2 and torch.equal(out, again)
    error = (out[:, 0].float() - exact - lora).norm() / exact.norm()
    assert error < (3e-3 if dtype is torch.bfloat16 else 1e-3)


def test_only_a_t4_adds_the_lora_first_in_two_launches(monkeypatch):
    U = pytest.importorskip("unsloth.kernels.utils")
    monkeypatch.setattr(U, "_CAPABILITIES", {0: (7, 5), 1: (8, 9), 2: (12, 0)})
    monkeypatch.setattr(U, "_is_rocm_torch", lambda torch: False)
    for on in (True, False):  # with the one launch kernel, UNSLOTH_NF4_LORA_ROWS_CUDA
        monkeypatch.setattr(
            U, "_nf4_lora_takes", lambda rows, index, lora = True, on = on: on and rows > 1
        )
        cards = [torch.device("cuda", i) for i in range(4)]
        assert [U._lora_first_decode(c, 2) for c in cards] == [on] + [False] * 3
        assert not any(U._lora_first_decode(c, 1) for c in cards)
