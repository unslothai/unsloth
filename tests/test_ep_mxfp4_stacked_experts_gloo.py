# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault(
        "UNSLOTH_ALLOW_CPU", "1"
    )  # unsloth_zoo's import on a host without an accelerator
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

H, I, E, K = 64, 64, 4, 2
_SEQ = (7, 5)

MODELING = """
import torch
import torch.nn as nn
import torch.nn.functional as F


class SituAndMul(nn.Module):
    def forward(self, x):
        d = x.shape[-1] // 2
        gate, up = x[..., :d], x[..., d:]
        return torch.tanh(gate) * torch.sigmoid(gate) * up


class Expert(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.w1 = nn.Linear(hidden, inter, bias=False)
        self.w2 = nn.Linear(inter, hidden, bias=False)
        self.w3 = nn.Linear(hidden, inter, bias=False)
        self.act_fn = SituAndMul()


class Gate(nn.Module):
    def __init__(self, hidden, experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(experts, hidden) * 0.3)

    def forward(self, hidden_states):
        h = hidden_states.view(-1, hidden_states.shape[-1])
        scores = F.linear(h, self.weight).softmax(dim=-1)
        assert not self.training
        weight, idx = scores.topk(self.top_k, dim=-1)
        return idx, weight


class SparseMoe(nn.Module):
    def __init__(self, hidden, inter, experts, top_k):
        super().__init__()
        self.experts = nn.ModuleList([Expert(hidden, inter) for _ in range(experts)])
        self.gate = Gate(hidden, experts, top_k)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, shape[-1])
        if not self.training:
            y = self.moe_infer(hidden_states, topk_idx, topk_weight)
        else:
            raise NotImplementedError("inference only")
        return y.view(*shape)

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        raise NotImplementedError("the packed stack's dispatch replaces this")


class Layer(nn.Module):
    def __init__(self, hidden, inter, experts, top_k):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = SparseMoe(hidden, inter, experts, top_k)

    def forward(self, x):
        return x + self.mlp(self.proj(x))


class TinyMoe(nn.Module):
    def __init__(self, vocab, hidden, inter, experts, top_k, layers):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([Layer(hidden, inter, experts, top_k) for _ in range(layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)
"""


def _requirements():
    pytest.importorskip("unsloth_zoo.mxfp4_stacked_experts")
    pytest.importorskip("peft")
    try:
        torch._grouped_mm(
            torch.randn(4, 32), torch.randn(2, 32, 16), offs = torch.tensor([2, 4], dtype = torch.int32)
        )
    except Exception:
        pytest.skip("no CPU torch._grouped_mm")


def _modules():
    from unsloth_models_loader import load_models_module
    return (
        load_models_module("tp_native"),
        load_models_module("ep_native"),
        load_models_module("remote_moe_shims"),
    )


def _remote():
    name = "transformers_modules.tiny_mxfp4_ep.modeling_tinymoe"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    import linecache

    mod = types.ModuleType(name)
    filename = f"<{name}>"  # the shim reads the block's forward source
    linecache.cache[filename] = (len(MODELING), None, MODELING.splitlines(True), filename)
    exec(compile(MODELING, filename, "exec"), mod.__dict__)
    for value in list(mod.__dict__.values()):
        if isinstance(value, type) and issubclass(value, torch.nn.Module):
            value.__module__ = name
    sys.modules[name] = mod
    return mod


def _zoo_backend():
    from unsloth_zoo.temporary_patches import moe_utils as mu
    from unsloth_zoo.temporary_patches import mxfp4 as mx

    mx.patch_peft_param_wrapper_mxfp4()
    assert mu.patch_param_wrapper_for_moe()
    mu._TORCH_GROUPED_MM_SUPPORTED = True


def _base(seed = 0, set_param = None):
    """`set_param`: set each raw packed tensor of a meta stack as transformers' loader does (one call per tensor)."""
    from unsloth_zoo.mxfp4_stacked_experts import Mxfp4StackedExperts

    mod = _remote()
    torch.manual_seed(seed)
    model = mod.TinyMoe(128, H, I, E, K, 2).float()
    g = torch.Generator().manual_seed(seed + 7)
    # Every layer's stack is swapped in before any tensor loads (compressed_tensors_bnb._swap_in_stacks).
    for layer in model.layers:
        first = layer.mlp.experts[0]
        layer.mlp.experts = Mxfp4StackedExperts(
            E,
            H,
            I,
            first.act_fn,
            True,
            dtype = torch.float32,
            device = "cpu" if set_param is None else "meta",
        )
    for i, layer in enumerate(model.layers):
        experts = layer.mlp.experts
        for name, param in list(experts.named_parameters()):
            if name.endswith("scales"):  # small E8M0 scales (2^-9..2^-5) keep decoded weights small
                value = torch.randint(118, 123, param.shape, dtype = torch.uint8, generator = g)
            else:
                value = torch.randint(0, 256, param.shape, dtype = torch.uint8, generator = g)
            if set_param is None:
                setattr(experts, name, torch.nn.Parameter(value, requires_grad = False))
            else:
                set_param(model, f"layers.{i}.mlp.experts.{name}", value)
        # As compressed_tensors_bnb.finalize_packed_mxfp4_experts after the load.
        layer.mlp.experts = experts.finalize()
    return model


def _load_cut(tpn, mesh):
    """_base under expert parallel loading's converter cut (tp_native._ep_packed_load): each tensor transformers sets
    goes through _cut_converter_stack, so a rank keeps only its experts once a stack is complete."""
    owner = object()
    info = {
        "owner": owner,
        "cls": torch.nn.Module,
        "tp": mesh.size(),
        "rank": mesh.get_local_rank(),
        "ranks": tuple(mesh.mesh.tolist()),
        "sharded_expert_stacks": 0,
        "loaded_bytes": 0,
        "kept_bytes": 0,
        "device_map": None,
        "converter_cut": True,
    }

    def set_param(model, target, value):
        path, _, name = target.rpartition(".")
        model.get_submodule(path)._parameters[name] = torch.nn.Parameter(value, requires_grad = False)
        tpn._cut_converter_stack(model, target)

    owner_token = tpn._TP_QUANTIZE_OWNER.set(owner)
    token = tpn._EP_PACKED_LOAD.set(info)
    try:
        model = _base(set_param = set_param)
    finally:
        tpn._EP_PACKED_LOAD.reset(token)
        tpn._TP_QUANTIZE_OWNER.reset(owner_token)
    if info["sharded_expert_stacks"]:
        tpn._guard_preloaded_modules(model)
        tpn._guard_preloaded_root(model)
    return model, info


def _lora(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["proj"],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            init_lora_weights = False,
        ),
    )
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model.train()


def _build(model = None):
    _, _, shims = _modules()
    model = _base() if model is None else model
    shims.prepare_remote_moe_for_training(model, verbose = False)
    assert getattr(type(model.layers[0].mlp).forward, "_unsloth_remote_moe_shim", False)
    return _lora(model)


def _rows(rank):
    ids = torch.randint(0, 128, (2, _SEQ[rank]), generator = torch.Generator().manual_seed(20 + rank))
    labels = ids.clone()
    labels[0, :2] = -100
    return ids, labels


def _sum_loss(model, ids, labels):
    logits = model(input_ids = ids)
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(),
        labels[:, 1:].flatten(),
        ignore_index = -100,
        reduction = "sum",
    )


def _adapter(path):
    from safetensors.torch import load_file
    return load_file(os.path.join(path, "adapter_model.safetensors"))


def _packed(model):
    from unsloth_zoo.mxfp4_dequant import is_mxfp4_expert_param
    return {n: p for n, p in model.named_parameters() if is_mxfp4_expert_param(p)}


def _case_ep(
    rank,
    world,
    tmp,
    load_cut = False,
):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    _zoo_backend()
    tpn, epn, _ = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]

    ref = _build()
    rows = [_rows(r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    with torch.no_grad():
        want_loss = sum(float(_sum_loss(ref, i, lab)) for i, lab in rows) / n
        for p in ref.parameters():
            if p.grad is not None:
                p.sub_(0.5 * p.grad)
    want_dir = os.path.join(tmp, f"ref_{rank}")
    ref.save_pretrained(want_dir)

    held = lambda m: sum(tpn._held_bytes(p) for p in _packed(m).values())  # noqa: E731
    cut = None
    if load_cut:
        loaded, info = _load_cut(tpn, mesh)
        cut = {
            "stacks": info["sharded_expert_stacks"],
            "held": held(loaded),
            "whole": held(_base()),
        }
        model = _build(loaded)
    else:
        model = _build()
    blocks = tpn.moe_blocks_with_experts(model)
    problems = [tpn.expert_shard_problem(block, world) for block in blocks]
    try:
        epn.apply_expert_parallel(model, mesh)
    except Exception as exc:  # noqa: BLE001
        return {"refused": f"{type(exc).__name__}: {exc}", "problems": problems}
    packed = _packed(model)
    whole = _packed(ref)
    lo = rank * (E // world)
    bitwise = all(
        torch.equal(p.data, whole[k].data[lo : lo + E // world])
        and torch.equal(p.mxfp4_scales, whole[k].mxfp4_scales[lo : lo + E // world])
        for k, p in packed.items()
    )
    calls = sum(
        getattr(block.__dict__.get("_unsloth_tp_expert_shard"), "calls", 0) for block in blocks
    )
    ddp = DistributedDataParallel(model)
    loss = _sum_loss(ddp, *rows[rank]) * world / n
    loss.backward()
    calls = (
        sum(getattr(block.__dict__.get("_unsloth_tp_expert_shard"), "calls", 0) for block in blocks)
        - calls
    )
    epn.ep_sync_expert_grads(model)
    value = loss.detach() / world
    dist.all_reduce(value)
    group = epn._mesh(model).get_group()
    got = {
        k: (epn._gather_expert(p, group, p.grad) if getattr(p, epn._EP, None) else p.grad)
        .detach()
        .clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.sub_(0.5 * p.grad)
    got_dir = os.path.join(tmp, "ep_adapter")
    model.save_pretrained(got_dir)
    dist.barrier()
    return {
        "loss": (float(value), want_loss),
        "grads": (got, want),
        "problems": problems,
        "shapes": {k: tuple(p.shape) for k, p in packed.items()},
        "bitwise": bitwise,
        "cut": cut,
        "zoo": sys.modules["unsloth_zoo.mxfp4_stacked_experts"].__file__,
        "ep_calls": calls,
        "adapter": (_adapter(got_dir), _adapter(want_dir)) if rank == 0 else None,
    }


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    _requirements()
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


@pytest.mark.parametrize("load_cut", [False, True], ids = ["whole_load", "load_cut"])
def test_ep_mxfp4_stacked_experts_match_one_process(load_cut):
    if load_cut:
        stacked = pytest.importorskip("unsloth_zoo.mxfp4_stacked_experts")
        if not hasattr(stacked.Mxfp4StackedExperts, "finalize_packed"):
            pytest.skip(
                reason = "unsloth_zoo without Mxfp4StackedExperts.finalize_packed (the load cut needs it)"
            )
    results = _spawn("_case_ep", load_cut = load_cut)
    print("arm:", [r and (r.get("zoo"), r.get("cut")) for r in results])
    for r in results:
        assert r is not None and "error" not in r and "refused" not in r, r and (
            r.get("error") or r
        )
    for r in results:
        assert r["problems"] == [None, None], r["problems"]
        assert len(r["shapes"]) == 4, r["shapes"]
        for name, shape in r["shapes"].items():
            assert shape[0] == E // 2, (name, shape)
        assert r["bitwise"], "a rank's packed experts are not the one-process stack's rows"
        if load_cut:
            # Expert parallel loading keeps this rank's half of both packed stacks of both layers, not every expert.
            cut = r["cut"]
            assert cut["stacks"] == 4, cut
            assert cut["held"] * 2 == cut["whole"], cut
        assert r["ep_calls"] == 2, r["ep_calls"]
        # The grouped GEMM sums a 2-expert stack per rank vs 4 in one process: fp32 rounding only.
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-5), r["loss"]
        got, want = r["grads"]
        assert set(got) == set(want), sorted(set(got) ^ set(want))[:6]
        assert any(".experts." in k and "lora_" in k for k in want)
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol = 1e-3, atol = 5e-5, msg = k)
    got, want = results[0]["adapter"]
    assert set(got) == set(want) and any(".experts." in k for k in want), sorted(
        set(got) ^ set(want)
    )[:6]
    for k in want:
        assert got[k].shape == want[k].shape, k
        torch.testing.assert_close(got[k], want[k], rtol = 1e-4, atol = 1e-5, msg = k)
