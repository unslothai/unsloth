# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A vocab-parallel lm_head (TPConfig(vocab_parallel_head = True)) under native FSDP2 over the dp dimension of a
(dp, tp) = (2, 2) gloo CPU world, fp32, tiny Qwen3 with an untied head, unequal valid tokens per dp rank, vs one
process on the whole batch: loss, every gradient and two SGD steps, through the whole-logit forward and through
vocab_parallel_cross_entropy inside the model forward (as models/llama.py calls it), for a trainable, a frozen
(also replicated off the root unit) and a LoRA head (plus its adapter save)."""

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
from test_tp_native_oracle import QWEN3, _batch, build, tpn  # noqa: E402
import test_tp_native_gloo as gloo  # noqa: E402


def _labels(ids, dp):
    labels = ids.clone()
    labels[:, :2] = -100
    if dp == 1:
        labels[0, :5] = -100  # fewer valid tokens on dp rank 1
    return labels


def _model(head):
    if head == "lora":
        return build(QWEN3, {}, target_modules = ["q_proj", "v_proj", "down_proj", "lm_head"])
    model = build(QWEN3, {}, target_modules = ["q_proj", "v_proj", "down_proj"])
    tpn._unwrap(model).lm_head.weight.requires_grad_(head == "full")
    return model


def _key(name):
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def _case_dp_tp_vocab(rank, world, tmp, path, head):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from test_fsdp2_native_units import _load_native

    native = _load_native()
    if head == "frozen_replicated":
        os.environ["UNSLOTH_FSDP2_REPLICATE_IO_TABLES"] = "1"
    mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names = ("dp", "tp"))
    dp = mesh["dp"].get_local_rank()
    kind = "frozen" if head == "frozen_replicated" else head
    ref, model = _model(kind), _model(kind)
    ids = _batch(ref, bsz = 4, seq = 9)
    labels = torch.cat([_labels(ids[:2], 0), _labels(ids[2:], 1)])
    n = int((labels[:, 1:] != -100).sum())
    mine, my_labels = ids[2 * dp : 2 * dp + 2], labels[2 * dp : 2 * dp + 2]
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, mesh = mesh["dp"]))
    inner = tpn._unwrap(model)
    assert tpn.is_vocab_parallel_head(inner.get_output_embeddings())
    if path == "ce":

        def forward(
            input_ids = None,
            labels = None,
            **kwargs,
        ):
            hidden = inner.model(input_ids = input_ids, use_cache = False).last_hidden_state
            return tpn.vocab_parallel_cross_entropy(
                inner.get_output_embeddings(), hidden, labels, n_items = torch.tensor(n)
            )

        inner.forward = forward

    def loss_of(m, x, lab, mode):
        if mode == "ce":
            return m(input_ids = x, labels = lab)
        logits = m(input_ids = x, use_cache = False).logits
        shifted = torch.full_like(lab, -100)
        shifted[:, :-1] = lab[:, 1:]
        return (
            torch.nn.functional.cross_entropy(
                logits.flatten(0, 1).float(), shifted.flatten(), ignore_index = -100, reduction = "sum"
            )
            / n
        )

    params = [p for p in model.parameters() if p.requires_grad]
    ref_params = [p for p in ref.parameters() if p.requires_grad]
    opt, ref_opt = torch.optim.SGD(params, lr = 0.5), torch.optim.SGD(ref_params, lr = 0.5)
    losses, ref_losses, engaged = [], [], None
    for step in range(2):
        calls = dict(tpn.VOCAB_PARALLEL_CALLS)
        loss = loss_of(model, mine, my_labels, path)
        (loss * mesh["dp"].size()).backward()  # FSDP2 averages gradients over dp
        ref_loss = loss_of(ref, ids, labels, "hf")
        ref_loss.backward()
        total = loss.detach().clone()
        dist.all_reduce(total, group = mesh["dp"].get_group())
        losses.append(float(total))
        ref_losses.append(float(ref_loss))
        if step == 0:
            engaged = {k: tpn.VOCAB_PARALLEL_CALLS[k] - calls[k] for k in calls}
            grads = {
                _key(k): tpn._full(p.grad, p).detach().clone()
                for k, p in model.named_parameters()
                if p.grad is not None
            }
            ref_grads = {
                k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None
            }
        opt.step(), opt.zero_grad(set_to_none = True)
        ref_opt.step(), ref_opt.zero_grad(set_to_none = True)
    after = {
        _key(k): tpn._full(p).detach().clone()
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    ref_after = {k: p.detach().clone() for k, p in ref.named_parameters() if p.requires_grad}
    # Outside the root forward a trainable head (or its LoRA factor) is still sharded over dp: refused, never a
    # wrong slice; a frozen head FSDP2 keeps whole there gives the one-process loss.
    try:
        with torch.no_grad():
            hidden = inner.model(input_ids = mine, use_cache = False).last_hidden_state
            outside = float(
                tpn.vocab_parallel_cross_entropy(inner.get_output_embeddings(), hidden, my_labels)
            )
            shifted = torch.full_like(my_labels, -100)
            shifted[:, :-1] = my_labels[:, 1:]
            outside = (
                outside,
                float(
                    torch.nn.functional.cross_entropy(
                        ref(input_ids = mine, use_cache = False).logits.flatten(0, 1).float(),
                        shifted.flatten(),
                        ignore_index = -100,
                    )
                ),
            )
    except RuntimeError as e:
        outside = str(e)
    saved = None
    if head == "lora":
        tpn.save_tp_adapter(model, os.path.join(tmp, "tp"))
        ref.save_pretrained(os.path.join(tmp, f"ref{rank}"))
        dist.barrier()
        if rank == 0:
            from safetensors.torch import load_file
            saved = (
                load_file(os.path.join(tmp, "ref0", "adapter_model.safetensors")),
                load_file(os.path.join(tmp, "tp", "adapter_model.safetensors")),
            )
    return {
        "losses": (losses, ref_losses),
        "grads": (grads, ref_grads),
        "after": (after, ref_after),
        "engaged": engaged,
        "outside": outside,
        "saved": saved,
    }


gloo.CASES["dp_tp_vocab"] = _case_dp_tp_vocab


def _worker(*args):
    gloo._worker(
        *args
    )  # a spawned rank imports this module (and so registers the case) to find its target


def _spawn(**kwargs):
    ctx = multiprocessing.get_context("spawn")
    port = gloo._free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, 4, port, "dp_tp_vocab", tmp, kwargs))
            for r in range(4)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * 4, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False) for r in range(4)
        ]


def _atol(want):
    # fp32 sums in another order (dp shards, tp partial sums): elements near zero move by ~1e-6 on some runners.
    return 1e-4 * float(want.abs().max()) + 1e-7


@pytest.mark.parametrize("head", ["full", "frozen", "frozen_replicated", "lora"])
@pytest.mark.parametrize("path", ["hf", "ce"])
def test_vocab_parallel_head_under_fsdp2_dp_x_tp_matches_one_process(path, head):
    results = _spawn(path = path, head = head)
    for res in results:
        assert "error" not in res, res.get("error")
        losses, ref_losses = res["losses"]
        assert losses == pytest.approx(ref_losses, rel = 1e-5)
        grads, ref_grads = res["grads"]
        assert set(grads) == set(ref_grads)
        for name, want in ref_grads.items():
            torch.testing.assert_close(
                grads[name],
                want,
                rtol = 1e-4,
                atol = _atol(want),
                msg = lambda m, name = name: f"{name}: {m}",
            )
        after, ref_after = res["after"]
        for name, want in ref_after.items():
            torch.testing.assert_close(
                after[name],
                want,
                rtol = 1e-4,
                atol = _atol(want),
                msg = lambda m, name = name: f"{name}: {m}",
            )
        if path == "ce":
            assert res["engaged"] == {"gather": 0, "cross_entropy": 1}, res["engaged"]
        else:
            assert res["engaged"]["gather"] == 1, res["engaged"]
        outside = res["outside"]
        if isinstance(outside, str):
            assert head != "frozen" and "inside the model's forward" in outside, outside
        else:
            assert outside[0] == pytest.approx(outside[1], rel = 1e-5), outside
    if head == "lora":
        want, got = results[0]["saved"]
        assert sorted(got) == sorted(want)
        for name in want:
            torch.testing.assert_close(
                got[name],
                want[name],
                rtol = 1e-4,
                atol = _atol(want[name]),
                msg = lambda m, name = name: f"{name}: {m}",
            )
