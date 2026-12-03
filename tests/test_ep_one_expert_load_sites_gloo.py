# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel at E == ep (gloo CPU, 2 ranks, 2 experts, fp32): one real expert per rank on every load path
that used to refuse fewer than 2 experts per rank and keep the stacks whole.

- packed expert stacks (NVFP4 / MXFP8 / MXFP4) sharded by apply_expert_parallel
- 16-bit stacks cut by expert_parallel_loading, then quantized to packed stacks (UNSLOTH_MOE_EXPERTS_QUANTIZE)
- a 16-bit checkpoint cut by expert_parallel_loading
- a pre-quantized packed checkpoint read through ep_packed_load_cut (only this rank's expert is read)
- block-FP8 experts (FP8Experts) cut by expert_parallel_loading

Each is compared with one process (loss and every gradient), and each rank holds half the routed expert bytes."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import functools  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

E = 2


def _two_experts():
    """Every helper below builds its tiny Qwen3-MoE with E == ep == 2."""
    import test_ep_packed_checkpoint_load_gloo as ckpt
    import test_ep_packed_experts_gloo as packed_ep
    import test_tp_native_oracle as oracle

    packed_ep.NUM_EXPERTS = E
    ckpt.E = E
    if not getattr(oracle.build, "_two_experts", False):
        build = functools.partial(oracle.build, overrides = {"num_experts": E})
        build._two_experts = True
        oracle.build = build
    return packed_ep, ckpt


def _case_packed(
    rank,
    world,
    tmp,
    fmt,
    preload = False,
):
    packed_ep, _ = _two_experts()
    out = packed_ep._case_packed(rank, world, tmp, fmt, preload = preload)
    tpn = packed_ep._modules()[0]
    out["tp_native"] = tpn.__file__
    return out


def _case_checkpoint(
    rank,
    world,
    tmp,
    fmt,
    packed = True,
):
    _, ckpt = _two_experts()
    return ckpt._case_load(rank, world, tmp, fmt, packed = packed)


def _case_sharded_16bit(rank, world, tmp):
    _two_experts()
    import test_ep_sharded_load_gloo as sharded
    return sharded._case_sharded_16bit(rank, world, tmp)


def _case_fp8(rank, world, tmp):
    _two_experts()
    import test_ep_expert_shapes_gloo as shapes
    return shapes._case_fp8(rank, world, tmp)


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _own(path):
    """Each rank ran this checkout's unsloth/models, not an installed copy."""
    assert os.path.abspath(path).startswith(os.path.join(_REPO, "unsloth", "models") + os.sep), path


def _ok(results):
    assert all(r is not None and "error" not in r and "refused" not in r for r in results), results


@pytest.mark.parametrize("preload", (False, True), ids = ("packed", "quantize_after_cut"))
@pytest.mark.parametrize("fmt", ("nvfp4", "mxfp8", "mxfp4"))
def test_ep_packed_experts_one_expert_per_rank(fmt, preload):
    if preload and fmt == "mxfp8":
        pytest.skip(
            reason = "UNSLOTH_MOE_EXPERTS_QUANTIZE has no mxfp8 stack quantizer, so there is no quantize-after-cut path"
        )
    import test_ep_packed_experts_gloo as packed_ep

    packed_ep._requirements()
    results = _spawn("_case_packed", fmt = fmt, preload = preload)
    _ok(results)
    for r in results:
        _own(r["tp_native"])
        assert len(r["packed"]) == 4 and r["tags"] == ["4bit"], (r["packed"], r["tags"])
        for name, shape in r["shapes"].items():
            assert shape[0] == 1, (name, shape)  # one real expert per rank, not the whole stack
        assert r["bitwise"], "a rank's packed expert is not the one-process stack's row"
        assert all(r["engaged"]), r["engaged"]
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-5), r["loss"]
        got, want = r["grads"]
        assert set(got) == set(want) and any(".experts." in k and "lora_" in k for k in want)
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol = 1e-3, atol = 5e-5, msg = k)
    got, want = results[0]["adapter"]
    assert set(got) == set(want) and any(".experts." in k for k in want)
    for k in want:
        assert got[k].shape == want[k].shape, k
        # One SGD step (lr 0.5) on gradients that match to atol 5e-5: the packed GEMM's per-chunk fp32 rounding
        # (1 expert per call here, 2 in one process) moves an attention LoRA factor by up to ~2e-5.
        torch.testing.assert_close(got[k], want[k], rtol = 1e-4, atol = 3e-5, msg = k)


@pytest.mark.parametrize(
    "fmt, packed",
    (("nvfp4", True), ("mxfp8", True), ("nvfp4", False)),
    ids = ("nvfp4", "mxfp8", "16bit"),
)
def test_ep_packed_checkpoint_reads_one_expert_per_rank(fmt, packed):
    import test_ep_packed_checkpoint_load_gloo as ckpt
    import test_ep_packed_experts_gloo as packed_ep

    packed_ep._requirements()
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("transformers.core_model_loading")
    results = _spawn("_case_checkpoint", fmt = fmt, packed = packed)
    ckpt.E = E
    for rank, r in enumerate(results):
        assert r is not None and "error" not in r, r
        _own(r["tp_native"])
        print(f"rank {rank} {fmt} packed={packed}: held {r['held']} of {r['whole']} expert bytes")
        assert r["ep_reads"] == [rank], r[
            "ep_reads"
        ]  # ep_packed_load_cut read only this rank's expert
    ckpt._check(results, packed = packed)


def test_ep_sharded_16bit_load_one_expert_per_rank():
    pytest.importorskip("transformers.core_model_loading")
    results = _spawn("_case_sharded_16bit")
    assert all(r is not None and "error" not in r for r in results), results
    for rank, r in enumerate(results):
        _own(r["ep_native"])
        print(f"rank {rank} 16-bit load: held {r['held']} of {r['whole']} expert elements")
        assert r["experts"] == E and r["per_rank"] == 1 and r["sliced"], r
        assert r["held"] * 2 == r["whole"], (r["held"], r["whole"])
        assert r["stats"]["sharded_expert_stacks"] > 0, r["stats"]
        assert r["lora_equal"]
        assert r["sharded"][0] == r["full"][0], (r["sharded"][0], r["full"][0])
        got, want = r["sharded"][1], r["full"][1]
        assert set(got) == set(want) and any(".experts." in k for k in got)
        for k in want:
            assert torch.equal(got[k], want[k]), k
        assert r["sharded"][0] == pytest.approx(r["ref"][0], rel = 1e-6)
        for k, w in r["ref"][1].items():
            torch.testing.assert_close(got[k], w, rtol = 1e-5, atol = 1e-6, msg = k)


def test_ep_block_fp8_load_one_expert_per_rank():
    pytest.importorskip("transformers.core_model_loading")
    import test_ep_expert_shapes_gloo as shapes

    results = _spawn("_case_fp8")
    assert all(r is not None and "error" not in r for r in results), results
    for rank, r in enumerate(results):
        _own(r["ep_native"])
        print(f"rank {rank} block-FP8 load: held {r['held']} of {r['whole']} expert elements")
        assert r["problem"] is None, r["problem"]
        assert r["local"] == (True, 1, 8) and r["sliced"] == (True, 1, 8), (r["local"], r["sliced"])
        assert r["held"] * 2 == r["whole"]
        assert r["stats"]["sharded_expert_stacks"] == 8 and r["stats"].get("prequantized"), r[
            "stats"
        ]
        assert r["num_experts"] == 1
        assert r["sharded"][0] == r["full"][0]
        shapes._grads_match(r, "sharded", "full", exact = True)
        assert r["full"][0] == pytest.approx(r["ref"][0], rel = 1e-6)
        shapes._grads_match(r, "full", "ref")
