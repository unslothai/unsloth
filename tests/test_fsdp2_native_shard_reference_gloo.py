# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import copy  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _tiny():
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config).float()


def _logps(model, ids):
    with torch.no_grad():
        logits = model(input_ids = ids).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def _local_bytes(model):
    total = 0
    for p in model.parameters():
        t = p.to_local() if hasattr(p, "to_local") else p
        total += t.numel() * t.element_size()
    return total


def _dpo():
    import importlib.util

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "unsloth", "models", "dpo.py"
    )
    spec = importlib.util.spec_from_file_location("_unsloth_dpo_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dense_head(model):
    import ast

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "unsloth", "models", "rl_replacements.py"
    )
    tree = ast.parse(open(path, encoding = "utf-8").read())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_gkd_dense_head"
    )
    ns = {"torch": torch}
    exec(compile(ast.Module(body = [fn], type_ignores = []), path, "exec"), ns)
    return ns["_unsloth_gkd_dense_head"](model)


def _worker(rank, world, port, out, case):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    if case != "default_off":
        os.environ["UNSLOTH_FSDP2_SHARD_REF"] = "1"
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        native = _load_native()
        policy = _tiny()
        ref = copy.deepcopy(policy)
        ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
        before = _logps(ref, ids)
        full_bytes = _local_bytes(ref)
        policy = native.shard_model(policy, native.FSDP2Config(device = "cpu"))
        args = SimpleNamespace(use_cpu = True, sync_ref_model = case == "sync_ref_model")
        trainer = SimpleNamespace(model = policy, ref_model = ref, args = args)
        result = native.native_fsdp2_shard_reference(trainer)
        after = _logps(trainer.ref_model, ids)
        head_err = fused = outside = None
        if case == "on":
            # DPO / KTO chunked logprobs: the reference head is read after its forward, inside compute_loss.
            class Trainer:
                def compute_loss(self, model, inputs):
                    with torch.no_grad():
                        out = self.ref_model(input_ids = inputs, output_hidden_states = True)
                        logits = out.hidden_states[-1] @ self.ref_model.lm_head.weight.T
                    return (logits - out.logits).abs().max().item()

                # DPO's fused route and the KTO / BCO / GKD chunked heads look the head up before the forward.
                def get_batch_loss_metrics(self, model, inputs):
                    _, dpo_head = _dpo()._output_head(self, self.ref_model)
                    dense = _dense_head(self.ref_model)
                    if dense is None or dpo_head is None:
                        return (dense is None, dpo_head is None, None)
                    with torch.no_grad():
                        out = self.ref_model(input_ids = inputs, output_hidden_states = True)
                        logits = (out.hidden_states[-1] @ dense.weight.T)[:, :-1].float()
                    logps = (
                        torch.log_softmax(logits, -1).gather(-1, inputs[:, 1:, None]).squeeze(-1)
                    )
                    return (False, False, (logps - before).abs().max().item())

                def prediction_step(self, model, inputs):
                    return _dense_head(self.ref_model) is None

            native.wrap_native_fsdp2_shard_reference(Trainer)
            held = Trainer()
            held.ref_model = trainer.ref_model
            held.accelerator = SimpleNamespace(unwrap_model = lambda m: m)
            head_err = held.compute_loss(policy, ids)
            head_err = (head_err, hasattr(trainer.ref_model.lm_head.weight, "to_local"))
            fused = held.get_batch_loss_metrics(policy, ids)
            fused = (fused, hasattr(trainer.ref_model.lm_head.weight, "to_local"))
            fused = fused + (held.prediction_step(policy, ids),)
            # Outside a held scoring call nothing is gathered: the head stays sharded.
            outside = (
                _dense_head(trainer.ref_model) is None,
                hasattr(trainer.ref_model.lm_head.weight, "to_local"),
            )
        out.put(
            (
                rank,
                dict(
                    engaged = result is not None,
                    native = native.is_native_fsdp2(trainer.ref_model),
                    dtensor = all(hasattr(p, "to_local") for p in trainer.ref_model.parameters()),
                    plain = [
                        n
                        for n, p in trainer.ref_model.named_parameters()
                        if not hasattr(p, "to_local")
                    ][:6],
                    frac = _local_bytes(trainer.ref_model) / full_bytes,
                    max_err = (after - before).abs().max().item(),
                    grads = any(p.requires_grad for p in trainer.ref_model.parameters()),
                    head_err = head_err,
                    fused = fused,
                    outside = outside,
                ),
            )
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        out.put((rank, dict(error = f"{e!r}\n{traceback.format_exc()}")))
    finally:
        dist.destroy_process_group()


def _run(case):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    mp.start_processes(
        _worker, args = (2, _free_port(), out, case), nprocs = 2, join = True, start_method = "spawn"
    )
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("SHARD_REF", case, rank, r)
        assert "error" not in r, r["error"]
    return results


def test_reference_is_sharded_and_scores_the_same():
    for r in _run("on").values():
        assert r["engaged"] and r["native"] and r["dtensor"]
        assert r["frac"] < 0.55, r["frac"]
        assert r["max_err"] == 0.0, r["max_err"]
        assert not r["grads"]
        head_err, resharded = r["head_err"]
        assert head_err < 1e-5 and resharded, r["head_err"]
        # Both head lookups find a dense head before the forward (else the trainers fall back to full
        # logits), the logprobs match the replicated reference, and the root is resharded afterwards.
        (dense_missing, dpo_missing, logp_err), resharded, dense_alone_missing = r["fused"]
        assert not dense_missing and not dpo_missing and not dense_alone_missing, r["fused"]
        assert logp_err < 1e-5 and resharded, r["fused"]
        assert r["outside"] == (True, True), r["outside"]


@pytest.mark.parametrize("case", ["default_off", "sync_ref_model"])
def test_reference_stays_replicated(case):
    for r in _run(case).values():
        assert not r["engaged"] and not r["native"] and not r["dtensor"]
        assert r["frac"] == 1.0 and r["max_err"] == 0.0
