# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.metadata
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_moe_aux_gloo import (  # noqa: E402
    REPO,
    _load,
    _reference,
    batch,
    build,
    ppn,
)

ppl = _load("pp_load")
assert os.path.realpath(ppl.__file__).startswith(os.path.realpath(REPO))


def _from_pretrained(ckpt):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        ckpt, torch_dtype = torch.float32, attn_implementation = "eager"
    )


def _storage_bytes(model):
    seen, total = set(), 0
    for p in model.parameters():
        storage = p.untyped_storage()
        if storage.data_ptr() in seen or storage.nbytes() <= p.element_size():
            continue
        seen.add(storage.data_ptr())
        total += storage.nbytes()
    return total


def _step(model, pp, ids, labels, attention_mask):
    loss = pp.step(ids, labels, attention_mask = attention_mask)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss), float(pp.last_aux_loss), grads


def _case_load(
    rank,
    world,
    tmp,
    ckpt,
    n_mb = 2,
    schedule = "gpipe",
):
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))["pp"]
    ids, labels, attention_mask = batch()
    ref = _reference(_from_pretrained(ckpt), ids, labels, attention_mask, n_mb, 1)
    full = _from_pretrained(ckpt)
    full_bytes = _storage_bytes(full)
    pp_full = ppn.apply_pipeline_parallel(full, mesh, n_microbatches = n_mb, schedule = schedule)
    kept_bytes = _storage_bytes(full)
    with ppl.pipeline_sharded_loading(mesh, schedule = schedule):
        model = _from_pretrained(ckpt)
    stats = dict(model._unsloth_pp_preload)
    loaded_bytes = _storage_bytes(model)
    pp = ppn.apply_pipeline_parallel(model, mesh, n_microbatches = n_mb, schedule = schedule)
    a, b = full.state_dict(), model.state_dict()
    diffs = sorted(set(a) ^ set(b)) + [k for k in a if k in b and not torch.equal(a[k], b[k])]
    return {
        "stats": stats,
        "bytes": {"full": full_bytes, "kept": kept_bytes, "loaded": loaded_bytes},
        "diffs": diffs,
        "full": _step(full, pp_full, ids, labels, attention_mask),
        "sharded": _step(model, pp, ids, labels, attention_mask),
        "ref": (ref["losses"][0], ref["aux"][0], ref["grads"]),
    }


def _case_refuse_schedule(rank, world, tmp, ckpt):
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))["pp"]
    try:
        with ppl.pipeline_sharded_loading(mesh, schedule = "interleaved1f1b"):
            _from_pretrained(ckpt)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"error": None}


def _case_load_nemochonk(
    rank,
    world,
    tmp,
    ckpt,
    compiled = False,
):
    os.environ["UNSLOTH_FORCE_CPU"] = "1"
    from peft import LoraConfig, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import pp_load, pp_native
    from unsloth.models.nemochonk import register_nemochonk
    from unsloth.models.pp_driver import PipelineDriver

    register_nemochonk()
    if compiled:
        from unsloth_zoo.compiler import unsloth_compile_transformers

        import unsloth.models.nemochonk.modeling  # noqa: F401

        # Here `unsloth` is a stand-in package; the compiler finds the module through its attributes.
        for name in (
            "unsloth.models",
            "unsloth.models.nemochonk",
            "unsloth.models.nemochonk.modeling",
        ):
            parent, _, leaf = name.rpartition(".")
            setattr(sys.modules[parent], leaf, sys.modules[name])
        # Only the rewritten source is under test: Dynamo cannot trace the packed experts on a CPU.
        torch._dynamo.config.disable = True
        os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.join(tmp, f"compiled{rank}")
        unsloth_compile_transformers("nemochonk")
    from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))["pp"]
    ids = torch.randint(4, 128, (4, 24), generator = torch.Generator().manual_seed(1))
    out, models, heads = {}, {}, {}
    for name in ("full", "sharded"):
        if name == "full":
            model = NemoChonkForCausalLM.from_pretrained(ckpt, torch_dtype = torch.bfloat16)
        else:
            with pp_load.pipeline_sharded_loading(mesh, schedule = "1f1b"):
                model = NemoChonkForCausalLM.from_pretrained(ckpt, torch_dtype = torch.bfloat16)
        experts = {k: p for k, p in model.named_parameters() if ".experts." in k}
        elsewhere = [k for k, p in experts.items() if pp_load.is_placeholder(p)]
        torch.manual_seed(3)
        model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "o_proj"]))
        with torch.no_grad():
            for key, p in sorted(model.named_parameters()):
                if "lora_B" in key:
                    p.normal_(0, 0.02, generator = torch.Generator().manual_seed(len(key)))
        before = dict(pp_native.PP_FUSED_CE_STATS)
        pp = pp_native.apply_pipeline_parallel(model, mesh, n_microbatches = 2, schedule = "1f1b")
        loss = float(pp.step(ids, ids.clone()))
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        fused = {k: v - before[k] for k, v in pp_native.PP_FUSED_CE_STATS.items()}
        out[name] = dict(
            loss = loss, grads = grads, experts = list(experts), elsewhere = elsewhere, fused = fused
        )
        models[name], heads[name] = pp, model.get_base_model().lm_head
    full = models["full"]
    # Without the stage's own fused loss, the model's forward computes it.
    os.environ["UNSLOTH_PP_FUSED_CE"] = "0"
    head, before = [], dict(pp_native.PP_FUSED_CE_STATS)
    if rank == world - 1:
        heads["full"].register_forward_hook(lambda m, a, y: head.append(tuple(y.shape)))
    out["own"] = dict(
        loss = float(full.step(ids, ids.clone())),
        head = head,
        fused = {k: v - before[k] for k, v in pp_native.PP_FUSED_CE_STATS.items()},
        code = NemoChonkForCausalLM.forward.__code__.co_filename,
    )
    del os.environ["UNSLOTH_PP_FUSED_CE"]
    packed = torch.arange(12).repeat(4, 2)
    out["packed"] = {}
    own_rows = full.ctx.stage_forward is not None
    driver = SimpleNamespace(stage = full, ctx = full.ctx, own_rows = own_rows)
    for name, call in {
        "step": lambda: full.step(ids, ids.clone(), position_ids = packed),
        "eval_loss": lambda: full.eval_loss(ids, ids.clone(), position_ids = packed),
        "driver": lambda: PipelineDriver.run_decoder(driver, ids, position_ids = packed),
    }.items():
        try:
            call()
            out["packed"][name] = ""
        except Exception as exc:
            out["packed"][name] = f"{exc} {exc.__cause__}"
    return out


CASES = {
    "load": _case_load,
    "load_nemochonk": _case_load_nemochonk,
    "refuse_schedule": _case_refuse_schedule,
}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 180)
    )
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    try:
        ppn._check_torch_pipelining()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def _save(family, directory):
    torch.manual_seed(0)
    model = build(family = family, coef = 1.0, layers = 4)
    model.save_pretrained(directory, max_shard_size = "200KB", safe_serialization = True)


@pytest.mark.parametrize("family,schedule", [("qwen3_moe", "gpipe"), ("mixtral", "1f1b")])
def test_sharded_moe_load_matches_full_load_then_split(family, schedule):
    with tempfile.TemporaryDirectory() as ckpt:
        _save(family, ckpt)
        results = _spawn("load", 2, ckpt = ckpt, schedule = schedule, n_mb = 2)
    for rank, res in enumerate(results):
        stats, nbytes = res["stats"], res["bytes"]
        assert (
            stats["placeholder_numel"] > 0 and stats["read_bytes"] == stats["loaded_numel"] * 4
        ), stats
        assert nbytes["loaded"] == nbytes["kept"] < nbytes["full"], nbytes
        assert res["diffs"] == [], res["diffs"][:6]
        (loss, aux, grads), (full_loss, full_aux, full_grads) = res["sharded"], res["full"]
        assert loss == full_loss and aux == full_aux, (loss, full_loss, aux, full_aux)
        assert set(grads) == set(full_grads) and grads
        assert all(torch.equal(g, full_grads[k]) for k, g in grads.items())
        assert any(".mlp.gate." in k or ".block_sparse_moe.gate." in k for k in grads), sorted(
            grads
        )[:8]
        ref_loss, ref_aux, ref_grads = res["ref"]
        assert aux > 0 and aux == pytest.approx(ref_aux, rel = 1e-5, abs = 1e-6), (aux, ref_aux)
        assert loss == pytest.approx(ref_loss, rel = 1e-5, abs = 1e-6), (loss, ref_loss)
        for k, g in grads.items():
            want = ref_grads[k]
            assert float((g - want).abs().max()) <= 1e-6 + 1e-4 * float(want.abs().max()), k
    total = [r["stats"]["loaded_numel"] + r["stats"]["placeholder_numel"] for r in results]
    assert total[0] == total[1]
    print(
        family,
        [
            (r["stats"]["loaded_numel"], r["stats"]["placeholder_numel"], r["bytes"])
            for r in results
        ],
    )


def test_sharded_moe_load_refuses_a_schedule_without_the_aux_carry_before_reading():
    with tempfile.TemporaryDirectory() as ckpt:
        _save("qwen3_moe", ckpt)
        results = _spawn("refuse_schedule", 2, ckpt = ckpt)
    for res in results:
        assert "'gpipe' / '1f1b'" in (res["error"] or ""), res["error"]


@pytest.mark.parametrize("compiled", (False, True))
def test_nemochonk_stages_load_their_own_layers(tmp_path, compiled):
    pytest.importorskip("transformers.models.nemotron_h")
    if compiled:
        try:
            importlib.metadata.version(
                "triton"
            )  # conftest.py may have put a stand-in into sys.modules
        except importlib.metadata.PackageNotFoundError:
            pytest.skip("the compiler needs triton")
    import _nemochonk_reference
    from unsloth.models.nemochonk.convert import convert_checkpoint

    params = _nemochonk_reference.params(idx_topk = 6)
    params["vocab_size"] = 128
    released, ckpt = str(tmp_path / "released"), str(tmp_path / "model")
    _nemochonk_reference.make(released, params)
    convert_checkpoint(released, ckpt)
    first, last = _spawn("load_nemochonk", 2, ckpt = ckpt, compiled = compiled)
    everything = set(first["full"]["experts"])
    assert len(everything) == 6
    assert set(first["sharded"]["elsewhere"]) | set(last["sharded"]["elsewhere"]) == everything
    assert not set(first["sharded"]["elsewhere"]) & set(last["sharded"]["elsewhere"])
    for res in (first, last):
        assert not res["full"]["elsewhere"]
        assert res["sharded"]["loss"] == res["full"]["loss"]
        want, got = res["full"]["grads"], res["sharded"]["grads"]
        assert set(got) == set(want) and want
        assert all(torch.equal(got[k], want[k]) for k in want)
        for call, error in res["packed"].items():
            assert "one right-padded sequence per row" in error, (call, error)
    assert last["full"]["fused"] == {"fused": 2, "logits": 0, "own": 0}, last["full"]["fused"]
    own = last["own"]
    assert ("unsloth_compiled_module_nemochonk" in own["code"]) is compiled, own["code"]
    assert own["fused"] == {"fused": 0, "logits": 0, "own": 2}
    assert own["loss"] == pytest.approx(last["full"]["loss"], rel = 1e-3)
    # The compiled forward builds no logits of every token.
    assert bool(own["head"]) is not compiled, own["head"]
