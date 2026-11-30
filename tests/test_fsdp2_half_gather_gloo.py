# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Float16 all-gather of float32 decoder Linear shards under float16 autocast (fsdp2_half_gather), on two gloo
ranks, with and without CPU offload.

Float16 autocast rounds a Linear weight to float16 before its matmul, so gathering the float16 rounding (widened
back to float32 before FSDP2's copy-out) must leave the losses, every gradient and every optimizer step bitwise
equal to FSDP2's own float32 gather (the switch off, which installs nothing: main's path): with gradient
accumulation, activation checkpointing (backward re-gathers), blocks kept gathered after forward, a fused
optimizer, a DCP save / load mid-run, mixed float16 / float32 buffers with unaligned offsets, and all-float16
units. The gradient reduce-scatter stays float32, the all-gather sends fewer bytes, norms / biases / embeddings /
the head keep the float32 gather, and a gather outside float16 autocast or without grad does too.
"""

from __future__ import annotations

import datetime
import importlib.util
import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
fsdp_pkg = pytest.importorskip("torch.distributed.fsdp")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)
if not hasattr(fsdp_pkg, "CPUOffloadPolicy"):
    pytest.skip("torch without FSDP2 CPUOffloadPolicy", allow_module_level = True)
if not hasattr(torch.cpu.current_stream(), "record_event"):
    # torch 2.6's FSDP2 all-gather records events on a CPU stream that has no record_event.
    pytest.skip("this torch has no CPU FSDP2 path", allow_module_level = True)

_ENV = "UNSLOTH_FSDP2_HALF_GATHER"


def _half_module():
    # Loaded by path: the module needs only torch, and importing the unsloth package wants an accelerator.
    name = "_unsloth_fsdp2_half_gather_under_test"
    if name not in sys.modules:
        path = os.path.join(
            os.path.dirname(__file__), "..", "unsloth", "models", "fsdp2_half_gather.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


class _Norm(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d) + 0.01 * torch.randn(d))

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim = True) + 1e-6) * self.weight).to(
            x.dtype
        )


class _Block(torch.nn.Module):
    # norm (float32 gather), q / up / down / odd_a / odd_b / odd_c weights (float16 gather), up / odd_b biases
    # (float32 gather). odd_b's 13 x 25 rows per rank leave the next float32 input at an unaligned byte offset.
    def __init__(self, d):
        super().__init__()
        self.input_layernorm = _Norm(d)
        self.q_proj = torch.nn.Linear(d, d, bias = False)
        self.up_proj = torch.nn.Linear(d, 2 * d, bias = True)
        self.down_proj = torch.nn.Linear(2 * d, d, bias = False)
        self.odd_a = torch.nn.Linear(d, 25, bias = False)
        self.odd_b = torch.nn.Linear(25, 26, bias = True)
        self.odd_c = torch.nn.Linear(26, d, bias = False)

    def forward(self, x):
        h = self.q_proj(self.input_layernorm(x))
        odd = self.odd_c(torch.nn.functional.gelu(self.odd_b(self.odd_a(h))))
        return x + self.down_proj(torch.nn.functional.silu(self.up_proj(h))) + odd


class _PlainBlock(torch.nn.Module):
    # Only bias-free Linear weights: the whole unit goes out as one float16 buffer. With `frozen16`, a frozen
    # float16 parameter of one element per rank comes first, so the unit is a byte buffer and every widened
    # weight after it lands 2 bytes off float32 alignment.
    def __init__(
        self,
        d,
        frozen16 = False,
    ):
        super().__init__()
        if frozen16:
            self.tag16 = torch.nn.Parameter(
                torch.tensor([1.0, 0.5], dtype = torch.float16), requires_grad = False
            )
        self.gate_proj = torch.nn.Linear(d, 2 * d, bias = False)
        self.down_proj = torch.nn.Linear(2 * d, d, bias = False)

    def forward(self, x):
        out = x + self.down_proj(torch.nn.functional.silu(self.gate_proj(x)))
        tag = getattr(self, "tag16", None)
        return out if tag is None else out * tag.float().sum()


class _Inner(torch.nn.Module):
    def __init__(
        self,
        vocab,
        d,
        frozen16 = False,
    ):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList([_Block(d), _PlainBlock(d, frozen16), _Block(d)])
        self.norm = _Norm(d)


class _Model(torch.nn.Module):
    def __init__(
        self,
        vocab = 61,
        d = 24,
        checkpoint = False,
        frozen16 = False,
    ):
        super().__init__()
        self.model = _Inner(vocab, d, frozen16)
        self.lm_head = torch.nn.Linear(d, vocab, bias = False)
        self.checkpoint = checkpoint

    def forward(self, ids):
        h = self.model.embed_tokens(ids)
        for block in self.model.layers:
            if self.checkpoint:
                # Reentrant checkpointing runs the block forward (and its gathers) under no_grad.
                h = torch.utils.checkpoint.checkpoint(
                    block, h, use_reentrant = self.checkpoint == "reentrant"
                )
            else:
                h = block(h)
        return self.lm_head(self.model.norm(h)).float()


# 2 blocks x 6 weights + the plain block's 2.
_MARKED = 14


def _worker(rank, world, queue, cfg):
    if sys.platform == "darwin":
        # gloo otherwise binds the hostname's interface on macOS runners and the rendezvous never completes.
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    if cfg["enabled"]:
        os.environ.pop(_ENV, None)
    else:
        os.environ[_ENV] = "0"
    # A file rendezvous: no TCP port another process on a busy host can take between pick and bind.
    dist.init_process_group(
        "gloo",
        init_method = "file://" + cfg["store"],
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 600),
    )
    try:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group

        half = _half_module()
        half._SKIP_DEVICE_TYPES = ()  # a CPU mesh stands in for the accelerator
        torch.manual_seed(0)
        model = _Model(checkpoint = cfg["checkpoint"], frozen16 = cfg["frozen16"])
        mp = MixedPrecisionPolicy(param_dtype = None, reduce_dtype = torch.float32)
        kw = dict(mp_policy = mp, reshard_after_forward = cfg["reshard"])
        if cfg["offload"]:
            kw["offload_policy"] = CPUOffloadPolicy(pin_memory = False)
        for block in model.model.layers:
            fully_shard(block, **kw)
        fully_shard(model, **kw)
        marked = half.install_half_gather(model, None, agree = lambda flag: flag)
        # What crosses the wire: every all-gather's dtype and bytes, every reduce-scatter's gradient dtypes.
        wire = {"ag_bytes": 0, "ag_dtypes": set(), "rs_dtypes": set()}

        def _count(real):
            def collective(output_tensor, input_tensor, *a, **k):
                wire["ag_bytes"] += input_tensor.numel() * input_tensor.element_size()
                wire["ag_dtypes"].add(str(input_tensor.dtype))
                return real(output_tensor, input_tensor, *a, **k)

            return collective

        # FSDP2's default all-gather: all_gather_into_tensor, all_gather_single on newer torch.
        for name in ("all_gather_into_tensor", "all_gather_single"):
            if hasattr(dist, name):
                setattr(dist, name, _count(getattr(dist, name)))
        real_reduce = _fsdp_param_group.foreach_reduce

        def foreach_reduce(fsdp_params, unsharded_grads, *a, **k):
            wire["rs_dtypes"].update(str(g.dtype) for g in unsharded_grads)
            return real_reduce(fsdp_params, unsharded_grads, *a, **k)

        _fsdp_param_group.foreach_reduce = foreach_reduce
        # A plain loop: the post-step re-rounding of the float16 host copies comes from the install itself.
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr = 1e-2,
            weight_decay = 0.01,
            fused = cfg["fused"],
        )
        g = torch.Generator().manual_seed(100 + rank)
        out = {"marked": marked, "losses": [], "grads": [], "params": []}
        for step in range(cfg["steps"]):
            if cfg["dcp_at"] == step:
                # Save, scramble the live shards, load back (a resume): every float16 host copy is stale.
                from torch.distributed.checkpoint.state_dict import (
                    get_model_state_dict,
                    set_model_state_dict,
                )
                import torch.distributed.checkpoint as dcp

                path = cfg["dcp_dir"]
                dcp.save({"model": get_model_state_dict(model)}, checkpoint_id = path)
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(1.0)
                state = {"model": get_model_state_dict(model)}
                dcp.load(state, checkpoint_id = path)
                set_model_state_dict(model, state["model"])
            for micro in range(cfg["ga"]):
                ids = torch.randint(0, 61, (2, 7), generator = g)
                with torch.autocast("cpu", dtype = getattr(torch, cfg["autocast"])):
                    logits = model(ids)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.shape[-1]), ids.view(-1)
                )
                (loss / cfg["ga"]).backward()
                out["losses"].append(loss.detach().view(torch.int32).item())
            out["grads"].append(
                [p.grad.to_local().clone() for p in model.parameters() if p.requires_grad]
            )
            opt.step()
            opt.zero_grad()
            out["params"].append([p.to_local().detach().clone() for p in model.parameters()])
        # A no-grad float16-autocast forward (eval) leaves blocks kept gathered holding float16-rounded weights;
        # a float32 forward after it (generate / eval in float32) must still see the float32 masters.
        with torch.no_grad():
            with torch.autocast("cpu", dtype = torch.float16):
                nograd = model(torch.arange(7).view(1, 7))
            before = half.half_gather_stats()["half_gathers"]
            plain = model(torch.arange(7).view(1, 7))
        out["plain_half_gathers"] = half.half_gather_stats()["half_gathers"] - before
        out["plain"] = plain.clone()
        out["nograd"] = nograd.clone()
        out["stats"] = half.half_gather_stats()
        out["wire"] = {k: sorted(v) if isinstance(v, set) else v for k, v in wire.items()}
        import io

        buffer = io.BytesIO()
        torch.save(out, buffer)  # bytes, not shared-memory handles that die with this process
        queue.put((rank, buffer.getvalue()))
    except BaseException as error:  # noqa: BLE001
        import traceback
        queue.put((rank, {"error": repr(error), "tb": traceback.format_exc()}))
    finally:
        dist.destroy_process_group()


def _run(tmp_path, **cfg):
    import uuid

    base = dict(
        enabled = True,
        offload = True,
        reshard = True,
        checkpoint = False,
        steps = 3,
        ga = 2,
        dcp_at = None,
        fused = False,
        autocast = "float16",
        frozen16 = False,
    )
    base.update(cfg)
    world = base.pop("world", 2)
    tag = uuid.uuid4().hex[:8]
    base["dcp_dir"] = str(tmp_path / f"dcp_{base['enabled']}_{tag}")
    base["store"] = str(tmp_path / f"store_{tag}")
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target = _worker, args = (r, world, queue, base)) for r in range(world)]
    for p in procs:
        p.start()
    import io

    results = {}
    for _ in procs:
        rank, payload = queue.get(timeout = 900)
        results[rank] = torch.load(io.BytesIO(payload)) if isinstance(payload, bytes) else payload
    for p in procs:
        p.join(timeout = 120)
    for r, out in results.items():
        assert "error" not in out, out.get("tb")
    return results


def _bitwise(a, b):
    assert a["losses"] == b["losses"]
    for ga, gb in zip(a["grads"], b["grads"]):
        assert all(torch.equal(x, y) for x, y in zip(ga, gb))
    for pa, pb in zip(a["params"], b["params"]):
        assert all(torch.equal(x, y) for x, y in zip(pa, pb))
    assert torch.equal(a["plain"], b["plain"])
    assert torch.equal(a["nograd"], b["nograd"])


@pytest.mark.parametrize(
    "offload,reshard,checkpoint,fused",
    [
        (True, True, False, False),
        (True, True, "nonreentrant", False),
        (True, True, "reentrant", False),
        (
            True,
            True,
            False,
            True,
        ),  # the fused step writes the shards without moving a version counter
        (False, True, False, False),
        (False, True, "nonreentrant", False),
        (False, True, "reentrant", False),
        (False, False, False, True),  # blocks kept gathered after forward (the fit layout)
        (False, False, "reentrant", False),
    ],
)
def test_half_gather_bitwise_vs_float32_gather(tmp_path, offload, reshard, checkpoint, fused):
    kw = dict(offload = offload, reshard = reshard, checkpoint = checkpoint, fused = fused)
    on = _run(tmp_path, enabled = True, **kw)
    off = _run(tmp_path, enabled = False, **kw)
    for rank in (0, 1):
        _bitwise(on[rank], off[rank])
        assert on[rank]["marked"] == _MARKED
        assert off[rank]["marked"] == 0
        stats = on[rank]["stats"]
        # forward + backward re-gather per micro step when blocks reshard after forward, else forward only.
        gathers = 2 if reshard else 1
        # + the no-grad float16-autocast forward after training.
        assert stats["half_gathers"] == _MARKED * (gathers * 3 * 2 + 1)
        assert stats["widened_groups"] == 3 * (gathers * 3 * 2 + 1)
        # Kept gathered after it: the float32 forward reshards the 3 rounded blocks first.
        assert stats["rounded_resharded"] == (0 if reshard else 3)
        assert stats["lazy_refreshes"] == 0
        assert (stats["shadow_bytes"] > 0) == offload
        assert stats["refreshes"] == (_MARKED * 3 if offload else 0)
        assert on[rank]["plain_half_gathers"] == 0
        assert off[rank]["stats"]["half_gathers"] == 0
        # Fewer all-gather bytes, float16 on the wire only in the head arm, and float32 reduce-scatters in both.
        assert on[rank]["wire"]["ag_bytes"] < 0.8 * off[rank]["wire"]["ag_bytes"]
        assert "torch.float16" in on[rank]["wire"]["ag_dtypes"]
        assert "torch.uint8" in on[rank]["wire"]["ag_dtypes"]  # mixed float16 / float32 units
        assert off[rank]["wire"]["ag_dtypes"] == ["torch.float32"]
        assert on[rank]["wire"]["rs_dtypes"] == off[rank]["wire"]["rs_dtypes"] == ["torch.float32"]


@pytest.mark.parametrize("offload", [True, False])
def test_half_gather_dcp_resume(tmp_path, offload):
    on = _run(tmp_path, enabled = True, offload = offload, dcp_at = 2, steps = 4)
    off = _run(tmp_path, enabled = False, offload = offload, dcp_at = 2, steps = 4)
    for rank in (0, 1):
        _bitwise(on[rank], off[rank])
        # The scrambled + reloaded host shards changed after the last refresh: the next gather re-rounds them.
        assert on[rank]["stats"]["lazy_refreshes"] == (_MARKED if offload else 0)


def test_half_gather_stays_float32_outside_float16_autocast(tmp_path):
    # bfloat16 autocast would round the float16-rounded weight a second time: FSDP2's float32 gather stays.
    for offload in (True, False):
        on = _run(tmp_path, enabled = True, offload = offload, autocast = "bfloat16", steps = 2)
        off = _run(tmp_path, enabled = False, offload = offload, autocast = "bfloat16", steps = 2)
        for rank in (0, 1):
            _bitwise(on[rank], off[rank])
            assert on[rank]["marked"] == _MARKED
            # Only the trailing float16-autocast eval forward gathers float16.
            assert on[rank]["stats"]["half_gathers"] == _MARKED
            assert on[rank]["stats"]["widened_groups"] == 3


def test_half_gather_skips_int_reshard_after_forward(tmp_path):
    # reshard_after_forward = 2 on 4 ranks keeps post-forward shards: a float32 forward would gather them, so
    # those units keep FSDP2's float32 gather (nothing marked) and training is unchanged.
    on = _run(tmp_path, enabled = True, offload = False, reshard = 2, world = 4, steps = 2)
    off = _run(tmp_path, enabled = False, offload = False, reshard = 2, world = 4, steps = 2)
    for rank in range(4):
        _bitwise(on[rank], off[rank])
        assert on[rank]["marked"] == 0
        assert on[rank]["stats"]["half_gathers"] == 0


def test_half_gather_skips_peft_adapter_linears():
    # Adapter Linears are read raw by merges / DoRA norms / full-precision eval paths: never marked. The tuner
    # layer here mimics PEFT's (base_layer + lora_A / lora_B ModuleDicts of plain Linears).
    half = _half_module()

    class _Tuner(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.base_layer = torch.nn.Linear(d, d, bias = False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(d, 4, bias = False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(4, d, bias = False)})

    model = _Model()
    model.model.layers[0].q_proj = _Tuner(24)
    names = {id(m): n for n, m in model.named_modules()}
    picked = sorted(names[i] for i in half._eligible_modules(model))
    assert not any(n.startswith("model.layers.0.q_proj") for n in picked)
    assert "model.layers.0.up_proj" in picked and "model.layers.2.q_proj" in picked
    assert not any("lm_head" in n or "embed" in n for n in picked)


@pytest.mark.parametrize("offload", [True, False])
def test_half_gather_unaligned_byte_buffer(tmp_path, offload):
    # A frozen float16 parameter in the plain unit: its widened weights are written into a byte buffer at
    # offsets no float32 view can take.
    on = _run(tmp_path, enabled = True, offload = offload, frozen16 = True, steps = 2)
    off = _run(tmp_path, enabled = False, offload = offload, frozen16 = True, steps = 2)
    for rank in (0, 1):
        _bitwise(on[rank], off[rank])
        assert on[rank]["marked"] == _MARKED
        assert on[rank]["stats"]["half_gathers"] > 0
