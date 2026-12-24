# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Float16 all-gather (fsdp2_half_gather) is bitwise equal to FSDP2's float32 gather, on two gloo ranks."""

from __future__ import annotations

import datetime
import importlib.util
import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
fsdp_pkg = pytest.importorskip("torch.distributed.fsdp")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)
if not hasattr(fsdp_pkg, "CPUOffloadPolicy"):
    pytest.skip("torch without FSDP2 CPUOffloadPolicy", allow_module_level = True)
if not hasattr(torch.cpu.current_stream(), "record_event"):
    # torch 2.6's FSDP2 all-gather records events on a CPU stream without record_event.
    pytest.skip("this torch has no CPU FSDP2 path", allow_module_level = True)

_ENV = "UNSLOTH_FSDP2_HALF_GATHER"


def _half_module():
    # Loaded by path: importing the unsloth package wants an accelerator.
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
    # odd_b's 13 x 25 shard rows leave the next float32 input at an unaligned byte offset: keep the shape.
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
    # frozen16's leading float16 param makes the unit a byte buffer: widened weights land 2 bytes off alignment.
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
                h = torch.utils.checkpoint.checkpoint(
                    block, h, use_reentrant = self.checkpoint == "reentrant"
                )
            else:
                h = block(h)
        return self.lm_head(self.model.norm(h)).float()


_MARKED = 14


def _worker(rank, world, queue, cfg):
    if sys.platform == "darwin":
        # Else gloo binds the hostname's interface on macOS runners and the rendezvous hangs.
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    if cfg["enabled"]:
        os.environ.pop(_ENV, None)
    else:
        os.environ[_ENV] = "0"
    # File rendezvous: no TCP port to race for between picking and binding.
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
        half._SKIP_DEVICE_TYPES = ()
        if not cfg["direct"]:
            half._direct_ok = (
                lambda result, fsdp_params: False
            )  # FSDP2's own copy-out after widening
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
        wire = {"ag_bytes": 0, "ag_dtypes": set(), "rs_dtypes": set()}

        def _count(real):
            def collective(output_tensor, input_tensor, *a, **k):
                wire["ag_bytes"] += input_tensor.numel() * input_tensor.element_size()
                wire["ag_dtypes"].add(str(input_tensor.dtype))
                return real(output_tensor, input_tensor, *a, **k)

            return collective

        for name in ("all_gather_into_tensor", "all_gather_single"):
            if hasattr(dist, name):
                setattr(dist, name, _count(getattr(dist, name)))
        real_reduce = _fsdp_param_group.foreach_reduce

        def foreach_reduce(fsdp_params, unsharded_grads, *a, **k):
            wire["rs_dtypes"].update(str(g.dtype) for g in unsharded_grads)
            return real_reduce(fsdp_params, unsharded_grads, *a, **k)

        _fsdp_param_group.foreach_reduce = foreach_reduce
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
        # A float32 forward after a no-grad float16 forward must still see the float32 masters.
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
        torch.save(out, buffer)  # bytes: shared-memory tensor handles die with this process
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
        direct = True,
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
        (True, True, False, True),
        (False, True, False, False),
        (False, True, "nonreentrant", False),
        (False, True, "reentrant", False),
        (False, False, False, True),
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
        # Forward + backward re-gather per micro step if resharded, else forward only; +1 for the no-grad eval.
        gathers = 2 if reshard else 1
        assert stats["half_gathers"] == _MARKED * (gathers * 3 * 2 + 1)
        assert stats["widened_groups"] == 3 * (gathers * 3 * 2 + 1)
        # Widened straight into FSDP2's parameter buffers, no group-sized float32 temporary.
        assert stats["direct_widened_groups"] == stats["widened_groups"]
        assert stats["rounded_resharded"] == (0 if reshard else 3)
        assert stats["lazy_refreshes"] == 0
        assert (stats["shadow_bytes"] > 0) == offload
        assert stats["refreshes"] == (_MARKED * 3 if offload else 0)
        assert on[rank]["plain_half_gathers"] == 0
        assert off[rank]["stats"]["half_gathers"] == 0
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
        # Reloaded shards moved after the last refresh: the next gather re-rounds them.
        assert on[rank]["stats"]["lazy_refreshes"] == (_MARKED if offload else 0)


def test_half_gather_stays_float32_outside_float16_autocast(tmp_path):
    # bfloat16 would re-round float16-rounded weights, so only the trailing float16 eval forward gathers float16.
    for offload in (True, False):
        on = _run(tmp_path, enabled = True, offload = offload, autocast = "bfloat16", steps = 2)
        off = _run(tmp_path, enabled = False, offload = offload, autocast = "bfloat16", steps = 2)
        for rank in (0, 1):
            _bitwise(on[rank], off[rank])
            assert on[rank]["marked"] == _MARKED
            assert on[rank]["stats"]["half_gathers"] == _MARKED
            assert on[rank]["stats"]["widened_groups"] == 3


def test_half_gather_skips_int_reshard_after_forward(tmp_path):
    on = _run(tmp_path, enabled = True, offload = False, reshard = 2, world = 4, steps = 2)
    off = _run(tmp_path, enabled = False, offload = False, reshard = 2, world = 4, steps = 2)
    for rank in range(4):
        _bitwise(on[rank], off[rank])
        assert on[rank]["marked"] == 0
        assert on[rank]["stats"]["half_gathers"] == 0


def test_half_gather_skips_peft_adapter_linears():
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
    on = _run(tmp_path, enabled = True, offload = offload, frozen16 = True, steps = 2)
    off = _run(tmp_path, enabled = False, offload = offload, frozen16 = True, steps = 2)
    for rank in (0, 1):
        _bitwise(on[rank], off[rank])
        assert on[rank]["marked"] == _MARKED
        assert on[rank]["stats"]["half_gathers"] > 0
        assert on[rank]["stats"]["direct_widened_groups"] == on[rank]["stats"]["widened_groups"] > 0


@pytest.mark.parametrize("checkpoint", [False, "reentrant"])
def test_half_gather_fallback_copy_out_bitwise(tmp_path, checkpoint):
    # Copy-outs the direct widening declines (compile, other shard dims) still widen into a temporary.
    kw = dict(offload = False, frozen16 = True, steps = 2, checkpoint = checkpoint)
    on = _run(tmp_path, enabled = True, direct = False, **kw)
    off = _run(tmp_path, enabled = False, **kw)
    for rank in (0, 1):
        _bitwise(on[rank], off[rank])
        assert on[rank]["stats"]["widened_groups"] > 0
        assert on[rank]["stats"]["direct_widened_groups"] == 0


def test_offload_shadow_freshness_is_not_keyed_on_version_or_pointer():
    import types

    half = _half_module()
    data = torch.full((8,), 0.5)
    fp = types.SimpleNamespace(
        _sharded_param_data = data,
        sharded_param = torch.nn.Parameter(data.clone()),
        offload_to_cpu = True,
        device = torch.device("cpu"),
    )
    lazy = half._STATS["lazy_refreshes"]
    assert torch.equal(half._half_input(fp)[0], data.half())
    data.mul_(1.0)
    data.set_(data.clone())
    fp._sharded_param_data = data
    half._half_input(fp)
    assert half._STATS["lazy_refreshes"] == lazy
    data.fill_(0.25)
    getattr(half, "invalidate_offload_half_shadows", lambda: None)()
    assert torch.equal(half._half_input(fp)[0], data.half())
    assert half._STATS["lazy_refreshes"] == lazy + 1
