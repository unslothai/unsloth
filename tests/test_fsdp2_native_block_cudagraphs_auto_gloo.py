# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Auto block CUDA graphs under native FSDP2 (gloo, world 2): shard_model enrolls the FSDP2 root for the
cross-rank agreement (_block_compile._auto_fsdp2_enroll) with the mesh's process group and a keep switch.
Until graphs go on nothing is held, so the gathered block weights are freed at reshard as without graphs;
keep(True) at the switch holds them at one address for the graphs; keep(False) frees them again. Layout
reasons (the keep budget) reach the agreement as a vote of 0. The block compile module is a stub here; its
agreement is covered by test_block_cudagraphs_auto_fsdp2_gloo.py."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_fsdp2_native_block_cudagraphs_auto_gloo")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_block_cudagraphs_gloo import _gathered, _mark_blocks  # noqa: E402
from test_fsdp2_native_layout_agree_gloo import REPO_ID, _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

PHASE = 3  # steps unarmed, then held, then freed again


def _stub_block_compile(auto_fsdp2):
    calls = []

    def enroll(
        root,
        group,
        why = None,
        keep = None,
        device = None,
    ):
        calls.append({"root": root, "group": group, "why": why, "keep": keep})

    sys.modules["unsloth.models._block_compile"] = types.SimpleNamespace(
        _CUDAGRAPH_MODE = "auto",
        _AUTO_FSDP2 = auto_fsdp2,
        _COMPILE_OPTIONS = {},
        _auto_fsdp2_enroll = enroll,
    )
    return calls


def _run(
    native,
    layout,
    auto_fsdp2 = True,
):
    os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS", None)
    calls = _stub_block_compile(auto_fsdp2)
    rank = int(os.environ["RANK"])
    torch.manual_seed(0)
    model = _build(REPO_ID, "AutoModelForCausalLM")
    restore = _mark_blocks(model)
    try:
        if layout == "lora":
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(
                model, LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear")
            )
            g = torch.Generator().manual_seed(1)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if "lora_B" in n:
                        p.copy_(torch.randn(p.shape, generator = g) * 0.02)
        cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = layout == "lora")
        native.shard_model(model, cfg)
        model.train()
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.5)
        keep = calls[0]["keep"] if calls else None
        losses, gathered = [], []
        for step in range(3 * PHASE):
            if keep is not None and step == PHASE:
                keep(True)
            if keep is not None and step == 2 * PHASE:
                keep(False)
            ids = torch.randint(
                3, 1000, (2, 16), generator = torch.Generator().manual_seed(100 * rank + step)
            )
            loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss.detach()))
            gathered.append(_gathered(model))
        return {
            "losses": losses,
            "gathered": gathered,
            "calls": [
                {
                    "is_root": c["root"] is model,
                    "group_size": None if c["group"] is None else c["group"].size(),
                    "why": c["why"],
                    "keep": callable(c["keep"]),
                }
                for c in calls
            ],
        }
    finally:
        for cls, original in restore.items():
            cls.forward = original
        sys.modules.pop("unsloth.models._block_compile", None)


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {layout: _run(native, layout) for layout in ("lora", "full")}
        res["off"] = _run(native, "lora", auto_fsdp2 = False)
        os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"] = "0"
        try:
            res["over_budget"] = _run(native, "full")
        finally:
            os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", None)
        torch.save(res, f"{path}.rank{rank}")
        out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope = "module")
def ranks(tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    path = str(tmp_path_factory.mktemp("cudagraphs_auto") / "res.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok", "ok"], payloads
    return [torch.load(f"{path}.rank{r}") for r in range(2)]


def _blocks(snap):
    return [g for g in snap if g[0]]


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_shard_model_enrolls_the_root_with_its_group_and_a_keep_switch(ranks, layout):
    for res in ranks:
        assert res[layout]["calls"] == [
            {"is_root": True, "group_size": 2, "why": None, "keep": True}
        ], res[layout]["calls"]


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_gathered_block_weights_are_held_only_while_armed(ranks, layout):
    for res in ranks:
        steps = [_blocks(snap) for snap in res[layout]["gathered"]]
        assert steps[0], "no FSDP-managed block parameters found"
        # Before the switch: freed at reshard, as without graphs.
        for snap in steps[:PHASE]:
            assert any(size == 0 for _, size, _ in snap), snap
        # Armed: one address per gathered weight across steps.
        held = steps[PHASE : 2 * PHASE]
        assert all(size > 0 for snap in held for _, size, _ in snap), held
        assert all(snap == held[0] for snap in held), held
        # Disarmed (graphs off again): freed again.
        assert any(size == 0 for _, size, _ in steps[-1]), steps[-1]


def test_holding_never_changes_the_losses(ranks):
    for res in ranks:
        assert res["lora"]["losses"] == res["off"]["losses"]
        assert len(set(res["lora"]["losses"])) == 3 * PHASE  # the weights did move


def test_fsdp2_opt_out_never_enrolls(ranks):
    for res in ranks:
        assert res["off"]["calls"] == []
        assert any(size == 0 for _, size, _ in _blocks(res["off"]["gathered"][-1]))


def test_over_the_keep_budget_is_a_vote_against_graphs(ranks):
    for res in ranks:
        assert res["over_budget"]["calls"] == [
            {
                "is_root": True,
                "group_size": 2,
                "why": "gathered block weights over UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB",
                "keep": False,
            }
        ], res["over_budget"]["calls"]
