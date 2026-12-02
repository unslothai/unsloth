# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pure expert parallel shards only the routed experts, so OPD teacher scoring keeps the fused head route: the
replicated lm_head is read directly and the scores match the logits route, with equal forward counts per rank."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ep_expert_rows_gloo import _tiny_moe  # noqa: E402
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

import transformers  # noqa: E402

VOCAB = 128


def _hidden_state_forward(model):
    # Unsloth's forward under UNSLOTH_RETURN_HIDDEN_STATES=1: final hidden states as ``.logits``.
    original = model.forward

    def forward(*args, **kwargs):
        model.forwards += 1
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = True
        out = original(*args, **kwargs)
        keep = kwargs.get("logits_to_keep", 0)
        h = out.hidden_states[-1]
        out.logits = h[:, -keep:] if keep else h
        return out

    model.forwards = 0
    model.forward = forward


def _batch(rank):
    # Unequal rows and lengths per rank: rank 0 runs 3 chunks of 2 rows, rank 1 runs 2.
    rows, P, C = (6, 7, 9) if rank == 0 else (3, 11, 5)
    g = torch.Generator().manual_seed(10 + rank)
    prompt_ids = torch.randint(1, VOCAB, (rows, P), generator = g)
    prompt_mask = torch.ones(rows, P, dtype = torch.long)
    for b in range(rows):
        prompt_mask[b, : b % 3] = 0
    completion_ids = torch.randint(1, VOCAB, (rows, C), generator = g)
    completion_mask = torch.ones(rows, C, dtype = torch.long)
    for b in range(rows):
        completion_mask[b, C - (b % 4) :] = 0
    return prompt_ids * prompt_mask, prompt_mask, completion_ids * completion_mask, completion_mask


def _run(rank):
    from peft import LoraConfig, get_peft_model
    from torch.distributed.tensor import DTensor

    import unsloth
    import unsloth.models._on_policy_distillation as opd
    from unsloth.models import ep_native
    import unsloth_zoo

    model = _tiny_moe("cpu")
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False),
    )
    ep_native.apply_expert_parallel(model)
    assert ep_native.is_expert_parallel(model)
    model.eval()
    inner = model.base_model.model
    _hidden_state_forward(inner)
    head = model.get_output_embeddings()
    res = {
        "files": (unsloth.__file__, unsloth_zoo.__file__),
        "versions": (unsloth.__version__, unsloth_zoo.__version__, transformers.__version__),
        "modes": opd._native_parallel_modes(model),
        "head_type": type(head).__name__,
        "head_dtensor": isinstance(head.weight, DTensor),
        "head_tp_layout": getattr(head.weight, "_unsloth_tp_layout", None),
        "head_tp_style": head.__dict__.get("_unsloth_tp_style"),
        "route": opd._hidden_state_route(model) is not None,
    }
    batch = _batch(rank)
    for arm, env in (("head", "1"), ("logits", "0")):
        os.environ["UNSLOTH_OPD_FUSED_SCORING"] = env
        before = dict(opd.SCORING_ROUTES)
        inner.forwards = 0
        logps = opd.score_completion_logps(
            model, *batch, rows_per_chunk = 2, sync_chunks = True, temperature = 0.8
        )
        res[arm] = {
            "logps": logps,
            "forwards": inner.forwards,
            "routes": {k: opd.SCORING_ROUTES[k] - before[k] for k in before},
        }
    os.environ.pop("UNSLOTH_OPD_FUSED_SCORING", None)
    res["mask"] = batch[3]
    return res


def _worker(rank, world, port, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in (
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_PARALLEL",
        "UNSLOTH_EP_EXPERT_ROWS",
        "UNSLOTH_OPD_FUSED_SCORING",
    ):
        os.environ.pop(key, None)
    torch.set_num_threads(1)
    import torch.distributed as dist

    try:
        error = _import_checkout_unsloth()
        if error is not None:
            res = {"skip": error}
        else:
            from unsloth import context_parallel as cpm

            cpm.DEVICE_TYPE_TORCH = "cpu"
            dist.init_process_group("gloo")
            res = _run(rank)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
            if p.is_alive():
                p.kill()
        results = []
        for r in range(world):
            path = os.path.join(tmp, f"r{r}.pt")
            results.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": f"rank {r} died"}
            )
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_opd_pure_ep_keeps_hidden_state_route():
    pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
    results = _spawn()
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        print(rank, res["files"], res["versions"], res["modes"])
        assert res["modes"] == ["expert parallel"], res["modes"]
        # Pure EP leaves the head a plain replicated nn.Linear.
        assert res["head_type"] == "Linear" and not res["head_dtensor"], res
        assert res["head_tp_layout"] is None and res["head_tp_style"] is None, res
        assert res["route"], (rank, "pure expert parallel dropped the fused head route")
        head, logits = res["head"], res["logits"]
        assert head["routes"]["hidden_states"] > 0 and head["routes"]["logits"] == 0, head["routes"]
        assert logits["routes"]["logits"] > 0 and logits["routes"]["hidden_states"] == 0, logits[
            "routes"
        ]
        assert torch.all(head["logps"][~res["mask"].bool()] == 0)
        assert torch.all(head["logps"][res["mask"].bool()] < 0)
        torch.testing.assert_close(head["logps"], logits["logps"], rtol = 1e-5, atol = 1e-5)
    # sync_chunks pads the shorter rank, so every rank runs the same number of (collective) forwards.
    counts = {(r["head"]["forwards"], r["logits"]["forwards"]) for r in results}
    assert counts == {(3, 3)}, counts


@pytest.mark.parametrize(
    "modes,mark,kept",
    [
        ([], None, True),
        (["expert parallel"], None, True),
        (["expert parallel"], "_unsloth_tp_layout", False),
        (["expert parallel"], "_unsloth_ep", False),
        (["tensor parallel"], None, False),
        (["expert parallel", "tensor parallel"], None, False),
        (["FSDP2"], None, False),
        (["pipeline parallel"], None, False),
    ],
)
def test_hidden_state_route_refuses_all_but_pure_ep_with_a_plain_head(
    monkeypatch, modes, mark, kept
):
    pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
    import unsloth.models._on_policy_distillation as opd
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    model = Qwen3ForCausalLM(config)
    if mark is not None:
        setattr(model.lm_head.weight, mark, ("row", (1,), 0, 2))
    monkeypatch.delenv("UNSLOTH_OPD_FUSED_SCORING", raising = False)
    monkeypatch.setattr(opd, "_native_parallel_modes", lambda m: list(modes))
    assert (opd._hidden_state_route(model) is not None) == kept
