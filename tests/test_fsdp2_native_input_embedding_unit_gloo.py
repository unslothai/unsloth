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
    model = native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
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

    def _lookup_hook(module, args, output):
        if output.requires_grad:
            output.register_hook(_at_embedding_backward)

    table.register_forward_hook(_lookup_hook)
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
    return {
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
    # Failing before: with layer-major windows on (the default) the table stayed in the root, since windows refused
    # any extra unit. They now gather it once per step (tests/test_layer_major_fsdp2_gloo.py).
    for rank, r in _run("full").items():
        assert r["splits"] == 1 and r["extra_units"] == 1, (rank, r["splits"])
    for rank, r in _run("full", {"UNSLOTH_FSDP2_LAYER_MAJOR": "1"}).items():
        assert r["splits"] == 1 and r["extra_units"] == 1, (rank, r["splits"])
    for rank, r in _run("full", {"UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING": "0"}).items():
        assert r["splits"] == 0 and r["extra_units"] == 0, (rank, r["splits"])
