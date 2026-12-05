# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 (gloo world of 2): a trainable, untied input embedding is its own unit, resharded after forward.

The root never reshards after forward (lm_head and the final norm run first in backward). As its own unit
(torchtitan's tok_embeddings unit) the gathered table is freed after the lookup and never gathered in backward:

* during the decoder blocks' backward and its own gradient the table is sharded (a DTensor) instead of gathered
  (a plain tensor): FSDP2's set_unshard_in_backward(False) skips the backward all-gather;
* losses and every gradient match the root placement (UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING=0) exactly,
  also under gradient accumulation (every UNSLOTH_FSDP2_GA_SYNC mode);
* PEFT's trained copy of embed_tokens (modules_to_save) moves, its frozen original does not;
* tied tables and tables below split_large_root_embeddings stay in the root;
* with layer-major windows possible (UNSLOTH_FSDP2_LAYER_MAJOR auto) the table stays in the root unless forced."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import contextlib  # noqa: E402
import datetime  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")

REPO_ID = "hf-internal-testing/tiny-random-LlamaForCausalLM"  # 32000 x 16 untied tables


def _model(tied = False, lora = False):
    import transformers

    config = transformers.AutoConfig.from_pretrained(REPO_ID)
    config.tie_word_embeddings = tied
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype = torch.float32)
    if tied:
        model.tie_weights()
    if lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], modules_to_save = ["embed_tokens"]
        )
        model = get_peft_model(model, cfg)
    return model


def _embed_table(model):
    embed = model.get_input_embeddings()
    if isinstance(embed, torch.nn.Embedding):
        return embed
    return embed.modules_to_save["default"]


def _run_case(native, case):
    from torch.distributed.tensor import DTensor

    rank = torch.distributed.get_rank()
    ga_mode = case[3:] if case.startswith("ga_") else None
    if ga_mode:
        os.environ["UNSLOTH_FSDP2_GA_SYNC"] = ga_mode
    model = _model(tied = case == "tied", lora = case == "lora")
    counter = getattr(native, "INPUT_EMBEDDING_SPLITS", [0])  # absent before this change
    before = counter[0]
    offload = {"offload_units": dict(cpu_offload = True, cpu_offload_units = 1)}.get(case, {})
    model = native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, **offload))
    table = _embed_table(model)
    seen = []
    decoder = model.get_base_model().model if case == "lora" else model.model

    def _during_backward(grad):
        # The last decoder block's output gradient: backward is past lm_head / the norm, before every block.
        seen.append(isinstance(table.weight, DTensor))
        return grad

    def _hook(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        if out.requires_grad:
            out.register_hook(_during_backward)

    decoder.layers[-1].register_forward_hook(_hook)
    at_lookup = []

    def _at_embedding_backward(grad):
        # Runs after FSDP's own pre-backward hook on the lookup output: a backward all-gather would show here.
        at_lookup.append(isinstance(table.weight, DTensor))
        return grad

    lookup_hook_calls = [0]

    def _lookup_hook(module, args, output):
        lookup_hook_calls[0] += 1
        if output.requires_grad:
            output.register_hook(_at_embedding_backward)

    table.register_forward_hook(_lookup_hook)
    unshards = [0]
    group = getattr(table, "_get_fsdp_state", lambda: None)()
    group = getattr(group, "_fsdp_param_group", None)
    if group is not None:
        real_unshard = group.unshard

        def counted_unshard(*args, **kwargs):
            unshards[0] += 1
            return real_unshard(*args, **kwargs)

        group.unshard = counted_unshard
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr = 0.5)
    g = torch.Generator().manual_seed(100 + rank)
    losses, grads = [], {}
    for step in range(3):
        for micro in range(2 if ga_mode else 1):
            ids = torch.randint(0, 32000, (2, 12), generator = g)
            ctx = (
                native._no_grad_sync(model) if ga_mode and micro == 0 else contextlib.nullcontext()
            )
            with ctx:
                loss = model(input_ids = ids, labels = ids).loss
                loss.backward()
            losses.append(loss.item())
        if step == 0:
            for n, p in model.named_parameters():
                if p.grad is not None:
                    gr = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                    grads[n] = (
                        gr.detach().numpy().copy()
                    )  # numpy pickles by value (a tensor would outlive its rank)
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    row = sys.modules.get("unsloth.models.fsdp2_row_embedding")
    return {
        "row_calls": dict(row.ROW_SHARDED_CALLS) if row is not None else None,
        "table_unshards": unshards[0],
        "lookup_hook_calls": lookup_hook_calls[0],
        "splits": counter[0] - before,
        "extra_units": len(model._unsloth_fsdp2_extra_units),
        "reshard_after_forward": bool(model._unsloth_fsdp2_layout.get("reshard_after_forward")),
        "sharded_in_backward": seen,
        "sharded_at_embedding_backward": at_lookup,
        "table_numel": math.prod(table.weight.shape),
        "losses": losses,
        "grads": grads,
    }


def _worker(rank, world, port, out, case, env):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    for name in ("UNSLOTH_FSDP2_LAYER_MAJOR", "UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING"):
        os.environ.pop(name, None)
    os.environ.update(env)
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        out.put((rank, _run_case(_load_native(), case)))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    case,
    env = None,
    timeout = 180,
):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = mp.start_processes(
        _worker,
        args = (2, _free_port(), out, case, dict(env or {})),
        nprocs = 2,
        join = False,
        start_method = "spawn",
    )
    results = {}
    deadline = time.time() + timeout
    try:
        while len(results) < 2:
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(
                    f"{case}: the ranks did not finish within {timeout} s (hung collective)"
                )
            try:
                rank, r = out.get(timeout = 5)
                results[rank] = r
            except Exception:
                pass
        procs.join(timeout = 60)
    except mp.ProcessExitedException as exc:
        pytest.fail(f"{case}: a rank died ({exc})")
    for rank, r in results.items():
        assert "crash" not in r, r["crash"]
    return results


_ON = {"UNSLOTH_FSDP2_LAYER_MAJOR": "0"}
_OFF = {**_ON, "UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING": "0"}


@pytest.mark.parametrize("case", ["full", "lora", "ga_skip", "ga_each", "ga_defer"])
def test_trainable_input_embedding_is_its_own_resharded_unit(case):
    pytest.importorskip("transformers")
    if case == "lora":
        pytest.importorskip("peft")
    split = _run(case, _ON)
    root = _run(case, _OFF)
    for rank in (0, 1):
        s, r = split[rank], root[rank]
        assert s["reshard_after_forward"] and r["reshard_after_forward"], (rank, s, r)
        # Failing before: the table stayed in the root, gathered through every block's backward.
        assert s["splits"] == 1 and s["extra_units"] == 1, (rank, s["splits"], s["extra_units"])
        n = 6 if case.startswith("ga_") else 3
        if case != "ga_defer":  # defer keeps units gathered across micro-batches by design
            assert s["sharded_in_backward"] == [True] * n, (rank, s["sharded_in_backward"])
            assert s["sharded_at_embedding_backward"] == [True] * n, (
                rank,
                s["sharded_at_embedding_backward"],
            )
        assert r["splits"] == 0 and r["extra_units"] == 0, (rank, r["splits"], r["extra_units"])
        assert r["sharded_in_backward"] == [False] * n, (rank, r["sharded_in_backward"])
        assert r["sharded_at_embedding_backward"] == [False] * n, (
            rank,
            r["sharded_at_embedding_backward"],
        )
        assert s["table_numel"] == 32000 * 16
        assert s["losses"] == r["losses"], (rank, s["losses"], r["losses"])
        assert sorted(s["grads"]) == sorted(r["grads"]) and s["grads"], rank
        for name, grad in s["grads"].items():
            torch.testing.assert_close(
                torch.from_numpy(grad), torch.from_numpy(r["grads"][name]), rtol = 0, atol = 0, msg = name
            )


def test_tied_or_small_tables_stay_in_the_root():
    pytest.importorskip("transformers")
    for rank, r in _run("tied", _ON).items():
        assert r["splits"] == 0 and r["extra_units"] == 0, (rank, r["splits"])
    # Below split_large_root_embeddings (the table is ~49% of this tiny model): today's root placement.
    native = _load_native()
    model = _model()
    units = native.find_shard_units(model, set())
    assert native._trainable_input_embedding(model, units, 0.05) is model.model.embed_tokens
    assert native._trainable_input_embedding(model, units, 0.6) is None
    assert native._trainable_input_embedding(model, units, 0) is None
    model.model.embed_tokens.weight.requires_grad_(False)
    assert (
        native._trainable_input_embedding(model, units, 0.05) is None
    )  # frozen: the io-table rules


def test_the_table_is_split_by_default_with_layer_major_windows_on():
    pytest.importorskip("transformers")
    for rank, r in _run("full").items():
        assert r["splits"] == 1 and r["extra_units"] == 1, (rank, r["splits"])
    for rank, r in _run("full", {"UNSLOTH_FSDP2_LAYER_MAJOR": "1"}).items():
        assert r["splits"] == 1 and r["extra_units"] == 1, (rank, r["splits"])
    for rank, r in _run("full", {"UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING": "0"}).items():
        assert r["splits"] == 0 and r["extra_units"] == 0, (rank, r["splits"])


_ROW = {**_ON, "UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING": "1"}


@pytest.mark.parametrize("case", ["full", "lora", "ga_skip", "ga_each", "ga_defer", "layer_major"])
def test_row_sharded_input_embedding_is_never_gathered_and_trains_alike(case):
    pytest.importorskip("transformers")
    if case == "lora":
        pytest.importorskip("peft")
    run_case = "full" if case == "layer_major" else case
    env = dict(_ROW, UNSLOTH_FSDP2_LAYER_MAJOR = "1") if case == "layer_major" else _ROW
    base = dict(_ON, UNSLOTH_FSDP2_LAYER_MAJOR = "1") if case == "layer_major" else _ON
    row = _run(run_case, env)
    split = _run(run_case, base)
    n = 6 if case.startswith("ga_") else 3
    for rank in (0, 1):
        r, s = row[rank], split[rank]
        assert r["splits"] == 1 and r["extra_units"] == 1, (rank, r["splits"])
        assert r["row_calls"]["forward"] == n and r["row_calls"]["backward"] == n, (
            rank,
            r["row_calls"],
        )
        assert r["row_calls"]["plain"] == 0, (rank, r["row_calls"])
        assert r["table_unshards"] == 0, (rank, r["table_unshards"])
        assert r["lookup_hook_calls"] == s["lookup_hook_calls"] == n, (rank, r, s)
        assert r["sharded_at_embedding_backward"] == [True] * n, rank
        assert s["table_unshards"] > 0, (rank, s["table_unshards"])
        assert r["losses"][0] == s["losses"][0], (rank, r["losses"], s["losses"])
        torch.testing.assert_close(
            torch.tensor(r["losses"]), torch.tensor(s["losses"]), rtol = 1e-5, atol = 1e-6
        )
        assert sorted(r["grads"]) == sorted(s["grads"]) and r["grads"], rank
        for name, grad in r["grads"].items():
            torch.testing.assert_close(
                torch.from_numpy(grad),
                torch.from_numpy(s["grads"][name]),
                rtol = 1e-5,
                atol = 1e-7,
                msg = name,
            )


def test_row_sharded_input_embedding_runs_under_partial_cpu_offload():
    """cpu_offload_units = N offloads N decoder units; the input embedding unit stays on the device, so row
    sharding serves it there (it is refused only where the table's own shards live on the host)."""
    pytest.importorskip("transformers")
    row = _run("offload_units", _ROW)
    split = _run("offload_units", _ON)
    for rank in (0, 1):
        r, s = row[rank], split[rank]
        assert r["row_calls"]["forward"] == 3 and r["row_calls"]["backward"] == 3, (
            rank,
            r["row_calls"],
        )
        assert r["table_unshards"] == 0, (rank, r["table_unshards"])
        torch.testing.assert_close(
            torch.tensor(r["losses"]), torch.tensor(s["losses"]), rtol = 1e-5, atol = 1e-6
        )
        for name, grad in r["grads"].items():
            torch.testing.assert_close(
                torch.from_numpy(grad),
                torch.from_numpy(s["grads"][name]),
                rtol = 1e-5,
                atol = 1e-7,
                msg = name,
            )


def test_row_sharded_embedding_refuses_what_it_cannot_serve():
    import types

    from torch.distributed.tensor import Shard

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_row_embedding_test",
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "unsloth",
            "models",
            "fsdp2_row_embedding.py",
        ),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mesh = types.SimpleNamespace(ndim = 1)

    class Scaled(torch.nn.Embedding):
        def forward(self, x):
            return super().forward(x) * 2.0

    plain = torch.nn.Embedding(8, 4)
    assert "not an FSDP2 sharded DTensor" in mod.row_sharded_embedding_problem(plain, mesh)
    assert "overrides" in mod.row_sharded_embedding_problem(Scaled(8, 4), mesh)
    assert "max_norm" in mod.row_sharded_embedding_problem(
        torch.nn.Embedding(8, 4, max_norm = 1.0), mesh
    )
    assert "HSDP" in mod.row_sharded_embedding_problem(plain, types.SimpleNamespace(ndim = 2))
    assert "offload" in mod.row_sharded_embedding_problem(plain, mesh, cpu_offload = True)
    assert Shard(0).is_shard()


def test_row_sharding_fails_closed_when_the_offload_state_is_unreadable(monkeypatch):
    import types

    native = _load_native()
    said = []
    monkeypatch.setattr(native, "_print_rank0", said.append)
    monkeypatch.setenv("UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING", "1")
    mesh = types.SimpleNamespace(ndim = 1)
    for cpu_offload, expect in ((True, "CPU offload"), (False, "not an FSDP2 sharded DTensor")):
        said.clear()
        config = types.SimpleNamespace(cpu_offload = cpu_offload)
        assert not native._maybe_row_shard_input_embedding(
            torch.nn.Embedding(8, 4), mesh, None, config
        )
        assert expect in said[-1], said
