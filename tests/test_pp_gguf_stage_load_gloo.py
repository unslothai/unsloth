# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pipeline_sharded_loading of a `gguf_packed = True` GGUF, gloo world of 2 on the CPU: each rank reads only its
own stage's GGUF tensors (every other layer, and the embedding / head it does not hold, is a storage-free
placeholder that was never read from the file), the tensors it does read are bitwise the whole load's, and one
pipeline step of the LoRA model matches the same model loaded whole in one process (loss and LoRA gradients)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_GGUF_KERNELS", "reference")

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "_shared"))


def _lora(model):
    """The LoRA model test_gguf_packed_parallel_gloo builds, over an already loaded base."""
    from peft import LoraConfig, get_peft_model
    from test_gguf_packed_parallel_gloo import _gp

    _gp().patch_peft_for_gguf_packed_linears()
    lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    torch.manual_seed(1)
    model = get_peft_model(model, lora)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model.train()


def _holds_storage(p):
    return p.numel() <= 1 or any(s != 0 for s in p.stride())


def _case_stage_load(rank, world, tmp, path):
    from torch.distributed.device_mesh import init_device_mesh
    from test_gguf_packed_parallel_gloo import (
        _compare,
        _count_packed_calls,
        _grads,
        _llama_from_gguf,
        _packed_census,
        _rows,
        _sum_loss,
    )
    from unsloth_models_loader import load_models_module

    ppn = load_models_module("pp_native")
    ppl = load_models_module("pp_load")
    whole = _llama_from_gguf(path)
    whole_state = {k: v.detach().clone() for k, v in whole.state_dict().items()}
    whole_bytes = sum(p.numel() * p.element_size() for p in whole.parameters())

    # The one-process reference: pp.step's two micro-batches over the whole LoRA model.
    ref = _lora(whole)
    vocab = ref.config.vocab_size
    ids = torch.cat([_rows(vocab, r)[0][:, :7] for r in range(world)])
    labels = torch.cat([_rows(vocab, r)[1][:, :7] for r in range(world)])
    n = int((labels[:, 1:] != -100).sum())
    ref_loss = 0.0
    for half in (slice(0, 2), slice(2, 4)):
        loss = _sum_loss(ref, ids[half], labels[half]) / n
        loss.backward()
        ref_loss += float(loss.detach())
    want = _grads(ref)

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    with ppl.pipeline_sharded_loading(mesh["pp"]):
        base = _llama_from_gguf(path)
    info = dict(base.__dict__.get(ppl._MARK) or {})
    bounds = info.get("bounds")
    owned = set(range(*bounds[rank])) if bounds else set()
    off_stage, on_stage, mismatched = [], [], []
    for k, p in base.named_parameters():
        layer = k.split(".")[2] if k.startswith("model.layers.") else None
        mine = (
            int(layer) in owned
            if layer is not None
            else (k.startswith("model.embed_tokens") and rank == 0)
            or (k.startswith(("lm_head", "model.norm")) and rank == world - 1)
            or k.startswith("model.norm")
        )
        if mine:
            on_stage.append(k)
            if not _holds_storage(p) or not torch.equal(p.detach(), whole_state[k]):
                mismatched.append(k)
        elif _holds_storage(p) or not ppl.is_placeholder(p):
            off_stage.append(k)  # an off-stage tensor this rank materialized
    stage_bytes = sum(p.numel() * p.element_size() for p in base.parameters() if _holds_storage(p))

    model = _lora(base)
    pp = ppn.apply_pipeline_parallel(model, mesh["pp"], n_microbatches = 2)
    census = _packed_census(model)
    before = _count_packed_calls()
    loss = float(pp.step(ids, labels))
    after = _count_packed_calls()
    got = _grads(model)
    want = {k: v for k, v in want.items() if k in got}  # this stage's parameters
    return dict(
        info = info,
        on_stage = len(on_stage),
        off_stage_materialized = off_stage,
        mismatched = mismatched,
        stage_bytes = stage_bytes,
        whole_bytes = whole_bytes,
        loss = (loss, ref_loss),
        census = census,
        linear_calls = after["linear"] - before["linear"],
        pp_bounds = tuple(pp.bounds),
        lora_grads = sum("lora_" in k for k in got),
        **_compare(got, want),
    )


def _worker(rank, world, tmp, path):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist
    from test_gguf_packed_parallel_gloo import _stub_packages

    _stub_packages()
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = _case_stage_load(rank, world, tmp, path)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def test_pp_sharded_loading_reads_only_this_stages_gguf_packed_tensors(tmp_path):
    from test_gguf_packed_parallel_gloo import _requirements, _routes

    _requirements("llama")
    if "pp" not in _routes():
        pytest.skip("torch without torch.distributed.pipelining")
    from test_gguf_packed_lora import _write_llama_gguf

    path = tmp_path / "tiny.gguf"
    _write_llama_gguf(path)
    file_bytes = os.path.getsize(path)
    world = 2
    with tempfile.TemporaryDirectory() as tmp:
        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, str(path))) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
            if p.is_alive():
                p.terminate()
        results = []
        for r in range(world):
            out = os.path.join(tmp, f"result_{r}.pt")
            results.append(torch.load(out, weights_only = False) if os.path.exists(out) else None)
    for rank, r in enumerate(results):
        assert r is not None and "error" not in r, (rank, r)
        info = r["info"]
        keys = (
            "gguf_read_bytes",
            "gguf_skipped_bytes",
            "gguf_skipped_tensors",
            "placeholder_tensors",
        )
        print(
            f"rank {rank}: file {file_bytes} B",
            {k: info.get(k) for k in keys},
            f"params held {r['stage_bytes']} B of {r['whole_bytes']} B, loss {r['loss']}, grad maxdiff "
            f"{r['maxdiff']}",
        )
        # Loaded per stage, packed: the off-stage GGUF tensors never left the file.
        assert info.get("gguf_packed") and info["bounds"] == [(0, 1), (1, 2)], (rank, info)
        assert info["gguf_skipped_tensors"] > 0 and info["dropped_after_load"] == 0, (rank, info)
        assert info["gguf_read_bytes"] + info["gguf_skipped_bytes"] <= file_bytes, (rank, info)
        assert info["gguf_skipped_bytes"] > 0.3 * file_bytes, (rank, info)
        assert not r["off_stage_materialized"], (rank, r["off_stage_materialized"][:6])
        assert r["on_stage"] > 0 and not r["mismatched"], (rank, r["mismatched"][:6])
        assert r["stage_bytes"] < 0.75 * r["whole_bytes"], (
            rank,
            r["stage_bytes"],
            r["whole_bytes"],
        )
        # Packed on this rank's stage, run by the pipeline, and one step matches one process.
        assert r["census"][0] > 0 and r["linear_calls"] > 0, (rank, r["census"], r["linear_calls"])
        assert r["pp_bounds"] == ((0, 1), (1, 2)), (rank, r["pp_bounds"])
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-5, abs = 1e-6), (rank, r["loss"])
        assert not r["missing"] and r["n"] > 0 and r["lora_grads"] > 0, (rank, r["missing"])
        assert r["maxdiff"] <= 1e-4 * max(r["scale"], 1e-3) + 1e-7, (
            rank,
            r["worst"],
            r["maxdiff"],
            r["worst_scale"],
        )


def test_gguf_packed_stage_load_decision(monkeypatch):
    """Which gguf_file loads read per stage: gguf_packed = True on transformers 5 always under
    pipeline_sharded_loading (UNSLOTH_PP_SHARDED_LOAD=0 keeps the old path), and under UNSLOTH_PP_SIZE (auto) only
    when forced or the GGUF does not fit the GPU; a dense GGUF load keeps the old path (whole load / refusal)."""
    import types

    from test_gguf_packed_parallel_gloo import _gp

    if _gp().gguf_packed_supported() is not None:
        pytest.skip("gguf_packed needs a newer transformers")
    from unsloth.models import pp_load

    packed = {
        "gguf_file": "tiny-Q4_K_M.gguf",
        "quantization_config": _gp().gguf_packed_quantization_config(),
    }
    assert pp_load._gguf_packed_on_load(packed)
    assert not pp_load._gguf_packed_on_load({"gguf_file": "tiny-Q4_K_M.gguf"})
    assert not pp_load._gguf_packed_on_load({"quantization_config": packed["quantization_config"]})
    mesh = types.SimpleNamespace(ndim = 1, size = lambda: 2, device_type = "cpu")
    monkeypatch.delenv("UNSLOTH_PP_SHARDED_LOAD", raising = False)
    assert pp_load._gguf_sharded({"mesh": mesh, "auto": False}, "x", packed)
    # Auto on a CPU mesh: never larger than "the GPU", so the whole load stays the default.
    assert not pp_load._gguf_sharded({"mesh": mesh, "auto": True}, "x", packed)
    monkeypatch.setenv("UNSLOTH_PP_SHARDED_LOAD", "1")
    assert pp_load._gguf_sharded({"mesh": mesh, "auto": True}, "x", packed)
    monkeypatch.setenv("UNSLOTH_PP_SHARDED_LOAD", "0")
    assert not pp_load._gguf_sharded({"mesh": mesh, "auto": False}, "x", packed)
