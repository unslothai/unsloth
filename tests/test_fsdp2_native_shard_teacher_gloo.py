# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ast  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _tiny(seed, layers = 4):
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    torch.manual_seed(seed)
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


def _gkd_trainer():
    """TRL's GKDTrainer: top level up to trl 1.18, only under trl.experimental.gkd from 1.19."""
    try:
        from trl import GKDTrainer
    except ImportError:
        from trl.experimental.gkd import GKDTrainer
    return GKDTrainer


def _gkd_class(native):
    GKDTrainer = _gkd_trainer()

    class Trainer:
        compute_loss = GKDTrainer.compute_loss
        generalized_jsd_loss = staticmethod(GKDTrainer.generalized_jsd_loss)

        def __init__(self, model, teacher_model, args):
            self.model, self.teacher_model, self.args = model, teacher_model, args
            self.use_liger_gkd_loss, self.beta, self.seq_kd = False, 0.5, args.seq_kd

        def prediction_step(self, model, inputs):
            head = self.teacher_model.lm_head.weight
            sharded_before = hasattr(head, "to_local")
            gathered = native.native_fsdp2_gather_frozen_root(self.teacher_model)
            plain = type(self.teacher_model.lm_head.weight) in (torch.Tensor, torch.nn.Parameter)
            with torch.no_grad():
                out = self.teacher_model(input_ids = inputs, output_hidden_states = True)
                logits = out.hidden_states[-1] @ self.teacher_model.lm_head.weight.T
            err = (logits - out.logits).abs().max().item()
            return err, sharded_before and gathered and plain

    native.wrap_native_fsdp2_shard_reference(Trainer)
    return Trainer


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
        GKDTrainer = _gkd_trainer()  # before _load_native's stub unsloth package

        native = _load_native()
        student = _tiny(0, layers = 2)
        teacher = _tiny(1)
        ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1 + rank))
        inputs = dict(
            input_ids = ids,
            attention_mask = torch.ones_like(ids),
            labels = ids.clone(),
            prompts = ids[:, :4],
        )
        before = _logps(teacher, ids)
        full_bytes = _local_bytes(teacher)
        reference_trainer = SimpleNamespace(
            teacher_model = copy.deepcopy(teacher),
            use_liger_gkd_loss = False,
            beta = 0.5,
        )
        student = native.shard_model(student, native.FSDP2Config(device = "cpu"))
        args = SimpleNamespace(use_cpu = True, seq_kd = case == "seq_kd")

        with torch.no_grad():
            loss_replicated = GKDTrainer.compute_loss(
                SimpleNamespace(
                    **vars(reference_trainer), generalized_jsd_loss = GKDTrainer.generalized_jsd_loss
                ),
                student,
                inputs,
            ).item()
        result = {}
        if case == "distillation":
            trainer = SimpleNamespace(model = student, teacher_models = {None: teacher}, args = args)
            native.native_fsdp2_shard_teachers(trainer)
            scored = trainer.teacher_models[None]
        elif case == "multi_teacher":
            other = _tiny(2)
            trainer = SimpleNamespace(
                model = student, teacher_models = {"a": teacher, "b": other}, args = args
            )
            native.native_fsdp2_shard_teachers(trainer)
            scored = trainer.teacher_models["a"]
            result["other_native"] = native.is_native_fsdp2(trainer.teacher_models["b"])
        elif case == "grpo_opd":
            trainer = SimpleNamespace(
                model = student, _unsloth_distillation_teacher = teacher, args = args
            )
            native.native_fsdp2_shard_teachers(trainer)
            scored = trainer._unsloth_distillation_teacher
            from torch.distributed.fsdp import FSDPModule

            # unsloth_zoo grpo_forwards_are_collective keys on this: every rank runs the same teacher forwards.
            result["collective"] = isinstance(scored, FSDPModule)
        else:
            trainer = _gkd_class(native)(student, teacher, args)
            scored = trainer.teacher_model
            with torch.no_grad():
                result["loss"] = trainer.compute_loss(student, inputs).item()
            result["loss_replicated"] = loss_replicated
            result["head_err"], result["gathered_before_forward"] = trainer.prediction_step(
                student, ids
            )
            result["resharded"] = hasattr(scored.lm_head.weight, "to_local")
        after = _logps(scored, ids)
        result.update(
            native = native.is_native_fsdp2(scored),
            dtensor = all(hasattr(p, "to_local") for p in scored.parameters()),
            frac = _local_bytes(scored) / full_bytes,
            max_err = (after - before).abs().max().item(),
            grads = any(p.requires_grad for p in scored.parameters()),
        )
        out.put((rank, result))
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
        print("SHARD_TEACHER", case, rank, r)
        assert "error" not in r, r["error"]
    return results


def _assert_sharded(r):
    assert r["native"] and r["dtensor"], r
    assert r["frac"] < 0.55, r["frac"]
    assert r["max_err"] == 0.0, r["max_err"]
    assert not r["grads"]


def test_gkd_teacher_is_sharded_and_loss_matches():
    for r in _run("gkd").values():
        _assert_sharded(r)
        assert r["loss"] == r["loss_replicated"], (r["loss"], r["loss_replicated"])
        assert r["head_err"] < 1e-5 and r["resharded"] and r["gathered_before_forward"], r


@pytest.mark.parametrize("case", ["distillation", "grpo_opd"])
def test_other_teachers_are_sharded(case):
    for r in _run(case).values():
        _assert_sharded(r)
        if case == "grpo_opd":
            assert r["collective"]


@pytest.mark.parametrize("case", ["default_off", "seq_kd", "multi_teacher"])
def test_teacher_stays_replicated(case):
    for r in _run(case).values():
        assert not r["native"] and not r["dtensor"], r
        assert r["frac"] == 1.0 and r["max_err"] == 0.0
        if case == "multi_teacher":
            assert not r["other_native"], r
        else:
            assert r["loss"] == r["loss_replicated"]


def test_rl_routes_distillation_trainers_through_the_teacher_sharding():
    tree = ast.parse(
        open(os.path.join(REPO, "unsloth", "models", "rl.py"), encoding = "utf-8").read()
    )
    routed = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If) or "wrap_native_fsdp2_shard_reference" not in ast.unparse(
            node
        ):
            continue
        test = node.test
        if isinstance(test, ast.Compare) and isinstance(test.comparators[0], ast.Tuple):
            routed |= {e.value for e in test.comparators[0].elts}
    assert {"gkd_trainer", "distillation_trainer", "grpo_trainer"} <= routed, routed


def test_gkd_chunked_loss_gathers_a_sharded_teacher_before_the_head_check():
    tree = ast.parse(
        open(os.path.join(REPO, "unsloth", "models", "rl_replacements.py"), encoding = "utf-8").read()
    )
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_gkd_chunked_loss"
    )
    calls = [
        ast.unparse(n.func)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "native_fsdp2_gather_frozen_root" in calls
    body = ast.unparse(fn)
    assert body.index("native_fsdp2_gather_frozen_root(unwrapped_teacher)") < body.index(
        "_unsloth_gkd_dense_head(unwrapped_teacher)"
    )
