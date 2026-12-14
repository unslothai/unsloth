# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import REPO_ID, _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402


def _offloaded(module):
    state = module._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        groups = [state._fsdp_param_group]
    return any(getattr(fp, "offload_to_cpu", False) for g in groups if g for fp in g.fsdp_params)


def _run(native, offload, units):
    from torch.distributed.tensor import DTensor

    rank = int(os.environ["RANK"])
    model = _build(REPO_ID, "AutoModelForCausalLM").train()
    cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False, cpu_offload = offload)
    cfg.cpu_offload_units = units
    native.shard_model(model, cfg)
    blocks = list(model._unsloth_fsdp2_units)
    flags = {"blocks": [_offloaded(b) for b in blocks], "root": _offloaded(model)}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.1)
    losses = []
    for step in range(2):
        ids = torch.randint(
            3, 1000, (2, 16), generator = torch.Generator().manual_seed(10 * rank + step)
        )
        loss = model(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(loss.item())
    weights = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }
    return {"flags": flags, "losses": losses, "weights": weights}


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {
            "none": _run(native, False, None),
            "all": _run(native, True, None),
            "last1": _run(native, True, 1),
            "zero": _run(native, True, 0),
        }
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[-3000:]})
    finally:
        dist.destroy_process_group()


def test_partial_cpu_offload_units(tmp_path):
    pytest.importorskip("transformers")
    path = str(tmp_path / "partial_offload.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    for name, r in res.items():
        print("PARTIAL_OFFLOAD", name, r["flags"], r["losses"])
    assert res["none"]["flags"] == {"blocks": [False, False], "root": False}
    assert res["all"]["flags"] == {"blocks": [True, True], "root": True}
    assert res["last1"]["flags"] == {"blocks": [False, True], "root": False}
    assert res["zero"]["flags"] == {"blocks": [False, False], "root": False}
    for name in ("all", "last1", "zero"):
        assert res[name]["losses"] == res["none"]["losses"], name
        for n, w in res["none"]["weights"].items():
            torch.testing.assert_close(res[name]["weights"][n], w, rtol = 0, atol = 0, msg = n)


def test_partial_cpu_offload_env(monkeypatch):
    native = _load_native()
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "3")
    monkeypatch.delenv("UNSLOTH_FSDP2_CPU_OFFLOAD", raising = False)
    cfg = native.FSDP2Config.from_env()
    assert cfg.cpu_offload is True and cfg.cpu_offload_units == 3
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "all")
    cfg = native.FSDP2Config.from_env()
    assert cfg.cpu_offload is False and cfg.cpu_offload_units is None
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "x")
    with pytest.raises(ValueError):
        native.FSDP2Config.from_env()


def _auto_worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
        res = {}
        for case in ("fits", "one", "none"):
            model = _build(REPO_ID, "AutoModelForCausalLM").train()
            blocks = list(native.find_shard_units(model))
            in_blocks = {id(p) for b in blocks for p in b.parameters()}
            root = sum(p.numel() for p in model.parameters() if id(p) not in in_blocks)
            fixed = root * 16 / world + root * 4
            fixed += 3 * 4 * max(sum(p.numel() for p in b.parameters()) for b in blocks)
            unit = [sum(p.numel() for p in b.parameters()) * 16 / world for b in blocks]
            budget = {
                "fits": fixed + sum(unit),
                "one": fixed + sum(unit) if rank == 0 else fixed + sum(unit[:-1]) + unit[-1] / 2,
                "none": fixed + sum(unit) if rank == 0 else fixed / 2,
            }[case]
            perf._offload_budget_bytes = lambda device, params, budget = budget: int(budget)
            cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False, cpu_offload = True)
            cfg.cpu_offload_units = "auto"
            native.shard_model(model, cfg)
            res[case] = {
                "blocks": [_offloaded(b) for b in model._unsloth_fsdp2_units],
                "root": _offloaded(model),
                "n": model._unsloth_fsdp2_cpu_offload_units,
            }
        model = _build(REPO_ID, "AutoModelForCausalLM").train()
        blocks = list(native.find_shard_units(model))
        in_blocks = {id(p) for b in blocks for p in b.parameters()}
        emb = {
            id(p)
            for m in model.modules()
            if isinstance(m, torch.nn.Embedding)
            for p in m.parameters()
        }
        state = perf._state_size_module().state_bytes_fn("adamw_8bit", model, world = world)
        cost = lambda params: sum(p.numel() * 8 + state(p) for p in params) / world
        root = [p for p in model.parameters() if id(p) not in in_blocks]
        fixed = cost(root) + 4 * sum(p.numel() for p in root)
        fixed += 3 * 4 * max(sum(p.numel() for p in b.parameters()) for b in blocks)
        budget = fixed + sum(cost(list(b.parameters())) for b in blocks)
        assert cost(root) < sum(p.numel() for p in root) * 16 / world
        perf._offload_budget_bytes = lambda device, params, budget = budget: int(budget)
        for optim, case in (("adamw_8bit", "8bit"), ("adamw_torch_fused", "fp32")):
            model = _build(REPO_ID, "AutoModelForCausalLM").train()
            cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False, cpu_offload = True)
            cfg.cpu_offload_units = "auto"
            cfg.optim = optim
            native.shard_model(model, cfg)
            res[case] = model._unsloth_fsdp2_cpu_offload_units
        out.put({"rank": rank, "res": res})
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[-3000:]})
    finally:
        dist.destroy_process_group()


def test_auto_cpu_offload_units_agree_over_ranks(tmp_path):
    pytest.importorskip("transformers")
    payloads = _spawn(_auto_worker, str(tmp_path / "unused"))
    assert len(payloads) == 2 and all("error" not in p for p in payloads), payloads
    for p in payloads:
        res = p["res"]
        print("AUTO_OFFLOAD", p["rank"], res)
        assert res["fits"] == {"blocks": [False, False], "root": False, "n": 0}, p
        assert res["one"] == {"blocks": [False, True], "root": False, "n": 1}, p
        assert res["none"] == {"blocks": [True, True], "root": True, "n": None}, p
        assert res["8bit"] == 0 and res["fp32"] != 0, p


def test_auto_cpu_offload_env_and_plan(monkeypatch):
    native = _load_native()
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "auto")
    monkeypatch.delenv("UNSLOTH_FSDP2_CPU_OFFLOAD", raising = False)
    cfg = native.FSDP2Config.from_env()
    assert cfg.cpu_offload is True and cfg.cpu_offload_units == "auto"
    plan = perf.plan_cpu_offload_units
    assert plan([4, 4, 4], 2, 14) == 0
    assert plan([4, 4, 4], 2, 13) == 1
    assert plan([4, 4, 4], 2, 6) == 2
    assert plan([4, 4, 4], 2, 2) == 3
    assert plan([4, 4, 4], 2, 1) is None
    assert plan([], 2, 1) is None and plan([], 2, 2) == 0


def test_auto_cpu_offload_counts_replicated_frozen_whole(monkeypatch):
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    unit = torch.nn.Linear(8, 8)
    unit.weight.requires_grad_(False)
    model = torch.nn.Sequential(torch.nn.Embedding(16, 8), unit)
    model[0].weight.requires_grad_(False)
    budgets = {}

    def plan(units, fixed, budget):
        budgets["fixed"] = fixed
        return 0

    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: 1 << 40)
    monkeypatch.setattr(perf, "plan_cpu_offload_units", plan)
    layout = perf.FSDP2Layout(replicate_frozen = True)
    perf.auto_cpu_offload_units(model, [unit], layout, set(), None, 4)
    assert budgets["fixed"] == (16 * 8 + 8 * 8) * 4 + 3 * 4 * 8


def test_auto_cpu_offload_skips_cpu_lookup_tables(monkeypatch):
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    unit = torch.nn.Linear(8, 8)
    embed, head = torch.nn.Embedding(16, 8), torch.nn.Linear(8, 16, bias = False)
    model = torch.nn.Sequential(embed, unit, head)
    for p in (embed.weight, head.weight):
        p.requires_grad_(False)
    seen = []
    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: 1 << 40)
    monkeypatch.setattr(
        perf, "plan_cpu_offload_units", lambda units, fixed, budget: seen.append(fixed) or 0
    )
    tables = {embed.weight, head.weight}
    layout = perf.FSDP2Layout()
    perf.auto_cpu_offload_units(model, [unit], layout, tables, None, 2)
    perf.auto_cpu_offload_units(model, [unit], layout, tables, None, 2, on_cpu = {id(embed.weight)})
    assert seen[0] - seen[1] == 16 * 8 * 4


def test_auto_cpu_offload_counts_units_kept_gathered(monkeypatch):
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    units = [torch.nn.Linear(8, 8, bias = False) for _ in range(5)]
    model = torch.nn.Sequential(*units)
    seen = {}

    def plan(unit_bytes, fixed, budget):
        seen.setdefault("fixed", []).append(fixed)
        return 0

    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: 1 << 40)
    monkeypatch.setattr(perf, "plan_cpu_offload_units", plan)
    for reshard in (True, False):
        layout = perf.FSDP2Layout(reshard_after_forward = reshard)
        perf.auto_cpu_offload_units(model, units, layout, set(), None, 2)
    layout = perf.FSDP2Layout(reshard_after_forward = True)
    keep = lambda i, unit: False if i < 2 else None
    perf.auto_cpu_offload_units(
        model, units, layout, set(), None, 2, unit_reshard_after_forward = keep
    )
    perf.auto_cpu_offload_units(model, units, layout, set(), None, 2, prefetch = (4, 1))
    assert seen["fixed"] == [3 * 4 * 64, 5 * 4 * 64, (2 + 3) * 4 * 64, 5 * 4 * 64]


def test_auto_cpu_offload_8bit_adamw_state_bytes(monkeypatch):
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    units = [torch.nn.Linear(128, 64, bias = True) for _ in range(2)]
    model = torch.nn.Sequential(torch.nn.Embedding(64, 128), *units)
    seen = {}

    def plan(unit_bytes, fixed, budget):
        seen.setdefault("units", []).append(unit_bytes)
        seen.setdefault("fixed", []).append(fixed)
        return 0

    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: 1 << 40)
    monkeypatch.setattr(perf, "plan_cpu_offload_units", plan)
    layout = perf.FSDP2Layout(reshard_after_forward = True)
    run = lambda optim: perf.auto_cpu_offload_units(
        model, units, layout, set(), None, 2, prefetch = (1, 1), optim = optim
    )
    gathered = 4 * 64 * 128 + 3 * 4 * (128 * 64 + 64)
    fp32_unit = (128 * 64 + 64) * 16 / 2
    run(None)
    run("adamw_torch_fused")
    run("adamw_8bit")
    run("paged_adamw_8bit")
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_OPTIM_AWARE", "0")
    run("adamw_8bit")
    # Per rank: 8-bit moments (4096 codes + 16 absmax floats) on the weight shard, float32 on the bias shard.
    eight_state = 2 * (2 * (4096 + 16 * 4)) + 2 * (2 * 32 * 4)
    eight_unit = (2 * 4 * (128 * 64 + 64) + eight_state) / 2
    expect_units = [[fp32_unit] * 2] * 2 + [[eight_unit] * 2] * 2 + [[fp32_unit] * 2]
    assert seen["units"] == expect_units
    assert seen["fixed"] == [64 * 128 * 16 / 2 + gathered] * 5


def test_auto_cpu_offload_plan_ignores_optim_under_cls_override():
    native = __import__("importlib").import_module("unsloth.models.fsdp2_native")
    args = types.SimpleNamespace(optim = "adamw_8bit")
    assert native._planned_optim(args) == "adamw_8bit"
    assert native._planned_optim(args, (torch.optim.AdamW, {"lr": 1e-3})) is None
    assert native._planned_optim(types.SimpleNamespace()) is None


def test_auto_cpu_offload_torchao_low_bit_state_bytes():
    """torchao AdamW8bit / AdamW4bit keep about 2.03 / 1.06 bytes of state per element (blocks of 256 / 128 with a
    float32 scale and code map); the planner charged them torch AdamW's 8. Small or odd-sized weights keep
    zeros_like(weight) moments."""
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    model = torch.nn.Sequential(torch.nn.Linear(128, 64, bias = True))
    weight, bias = model[0].weight, model[0].bias
    eight = perf.optimizer_state_bytes(model, "adamw_torch_8bit")
    four = perf.optimizer_state_bytes(model, "adamw_torch_4bit")
    eight_weight = 2 * (8192 + 8192 // 256 * 4 + 256 * 4)
    four_weight = 2 * (8192 // 2 + 8192 // 128 * 4 + 16 * 4)
    assert eight(weight) * weight.numel() == eight_weight
    assert four(weight) * weight.numel() == four_weight
    assert eight(bias) == four(bias) == 2 * 4
    # _static_bytes multiplies the per-element figure by numel: weight + bias, each with 2 x fp32 grads + state.
    grads = 2 * 4 * (8192 + 64)
    assert perf._static_bytes([weight, bias], 1, eight) == grads + eight_weight + 2 * 64 * 4
    assert perf._static_bytes([weight, bias], 1, four) == grads + four_weight + 2 * 64 * 4
    assert perf.optimizer_state_bytes(model, "adamw_torch_fused") is None


@pytest.mark.parametrize("code_dtype", [torch.uint8, getattr(torch, "float8_e4m3fn", torch.uint8)])
def test_auto_cpu_offload_gathers_packed_and_fp8_codes_at_their_byte(monkeypatch, code_dtype):
    """Packed GGUF (uint8) and frozen FP8 codes gather at one byte, not param_dtype."""
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    real_plan = perf.plan_cpu_offload_units

    class Unit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.codes = torch.nn.Parameter(
                torch.zeros(1024, 1024, dtype = code_dtype), requires_grad = False
            )
            self.norm = torch.nn.Parameter(
                torch.ones(1024, dtype = torch.bfloat16), requires_grad = False
            )

    units = [Unit() for _ in range(10)]
    model = torch.nn.Sequential(*units)
    seen = []
    monkeypatch.setattr(
        perf, "plan_cpu_offload_units", lambda u, fixed, budget: seen.append(fixed) or 0
    )
    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: 1 << 40)
    layout = perf.FSDP2Layout(reshard_after_forward = True)
    perf.auto_cpu_offload_units(
        model, units, layout, set(), None, 2, param_dtype = torch.bfloat16, prefetch = (1, 1)
    )
    one_unit = 1024 * 1024 * 1 + 1024 * 2  # gathered: codes at 1 byte, the bf16 norm at 2
    # (1 + prefetch depth) resharded units gathered at once, each at its real gathered size.
    assert seen[0] % one_unit == 0 and 2 <= seen[0] // one_unit <= 4

    # A budget that holds the real gathered bytes and the shards offloads nothing; priced at bf16 it offloaded.
    del seen[:]
    shards = {}

    def spy(unit_bytes, fixed, budget):
        shards["sum"] = sum(unit_bytes)
        seen.append(fixed)
        return 0

    monkeypatch.setattr(perf, "plan_cpu_offload_units", spy)
    perf.auto_cpu_offload_units(
        model, units, layout, set(), None, 2, param_dtype = torch.bfloat16, prefetch = (1, 1)
    )
    budget = seen[0] + shards["sum"]
    monkeypatch.setattr(perf, "plan_cpu_offload_units", real_plan)
    monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: budget)
    n, total, _ = perf.auto_cpu_offload_units(
        model, units, layout, set(), None, 2, param_dtype = torch.bfloat16, prefetch = (1, 1)
    )
    assert (n, total) == (0, 10)


def test_auto_cpu_offload_plan_prices_the_marked_optimizer_the_trainer_builds(monkeypatch):
    """optim = "adamw_torch" plus the adamw_4bit_unsloth optim_args marker builds AdamW4bit: the plan prices its
    packed moments (fewer offloaded blocks), not float32 AdamW's. A shard below min_4bit_numel of a weight above it
    is 4-bit, as AdamW4bit picks the bits on the full weight."""
    native = __import__("importlib").import_module("unsloth.models.fsdp2_native")
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    marked = types.SimpleNamespace(optim = "adamw_torch", optim_args = "unsloth_adamw_4bit")
    assert native._planned_optim(marked) == "adamw_4bit_unsloth"
    assert native._planned_optim(types.SimpleNamespace(optim = "adamw_torch")) == "adamw_torch"
    assert native._planned_optim(marked, (torch.optim.AdamW, {"lr": 1e-3})) is None

    units = [torch.nn.Linear(64, 64, bias = True) for _ in range(3)]
    model = torch.nn.Sequential(*units)
    state = perf.optimizer_state_bytes(model, "adamw_4bit_unsloth", 2)
    weight, bias = units[0].weight, units[0].bias
    # 4096 elements over 2 ranks: per rank 2048 code bytes and two float32 scales per 128 (64 columns: no column
    # scale), not float32 AdamW's 2 * 8 * 2048.
    assert state(weight) * weight.numel() == 2 * (2048 + 2 * 16 * 4)
    assert state(bias) * bias.numel() == 8 * 64  # below min_4bit_numel: float32 moments
    seen = {}
    plan = perf.plan_cpu_offload_units

    def spy(unit_bytes, fixed, budget):
        seen["units"], seen["fixed"] = unit_bytes, fixed
        return plan(unit_bytes, fixed, budget)

    monkeypatch.setattr(perf, "plan_cpu_offload_units", spy)
    layout = perf.FSDP2Layout(reshard_after_forward = True)
    run = lambda optim, budget: (
        monkeypatch.setattr(perf, "_offload_budget_bytes", lambda device, params: budget),
        perf.auto_cpu_offload_units(model, units, layout, set(), None, 2, optim = optim)[0],
    )[1]
    run("adamw_4bit_unsloth", 1 << 40)
    budget = seen["fixed"] + sum(seen["units"])  # all three blocks fit with packed moments
    assert run("adamw_4bit_unsloth", budget) == 0
    assert run("adamw_torch", budget) >= 1  # float32 moments: the same budget offloads blocks


def test_auto_cpu_offload_plan_prices_the_marked_optimizer_with_its_optim_args():
    """embedding_bits / min_4bit_numel in optim_args change what AdamW4bit allocates: the plan reads them too, so
    it never charges less than the optimizer builds."""
    perf = __import__("importlib").import_module("unsloth.models.fsdp2_perf")
    emb, head = torch.nn.Embedding(1000, 64), torch.nn.Linear(64, 1000, bias = False)
    model = torch.nn.Sequential(emb, torch.nn.Linear(64, 128, bias = False), head)
    model.get_input_embeddings = lambda: emb
    model.get_output_embeddings = lambda: head
    charge = lambda optim_args: sum(
        state(p) * p.numel()
        for state in [perf.optimizer_state_bytes(model, "adamw_4bit_unsloth", 2, optim_args)]
        for p in model.parameters()
    )
    packed = charge("unsloth_adamw_4bit")
    assert charge(None) == packed
    body = model[1].weight
    body_bytes = perf.optimizer_state_bytes(model, "adamw_4bit_unsloth", 2)(body) * body.numel()
    # float32 moments for both tables, and for every weight under a 100000-element threshold
    assert charge("unsloth_adamw_4bit,embedding_bits=32") == 8 * 2 * 64000 + body_bytes
    assert charge("unsloth_adamw_4bit,min_4bit_numel=100000") == 8 * sum(
        p.numel() for p in model.parameters()
    )
