# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon split_fused on sharded weights, gloo CPU, 2 ranks: native FSDP2 (shard_model) and tensor parallel
(apply_tensor_parallel) on tiny Phi3 (fused qkv_proj / gate_up_proj), Qwen3.5-MoE (GatedDeltaNet in_proj_qkv,
3-D expert gate_up_proj) and GPT-OSS (interleaved 3-D gate_up_proj), optimizer built by get_muon_cls_and_kwargs.

Every fused weight must step like the single process run: each block orthogonalized on its own, checked against a
float64 Newton-Schulz oracle on the gathered weight and gradient, and bit for bit against one process Muon fed the
same gradients. Tensor parallel permutes packed parts per rank ([g0, u0, g1, u1]), so its 2-D gate_up_proj keeps
the whole matrix Newton-Schulz (a row slice of that layout is not the gate or the up block)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import copy  # noqa: E402
import datetime  # noqa: E402
import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
STEPS = 3
WORLD = 2
OPTIM_ARGS = {
    "default": "momentum_8bit=false,ns_dtype=float32",
    "plain": "momentum_8bit=false,ns_dtype=float32,batched=false,nesterov=false",
}
# 8-bit momentum needs rows a multiple of 256 wide. One KV head makes qkv_proj 256 + 64 + 64 rows, so the rank
# boundary (row 192) cuts through the q block.
ARCH_8BIT = "phi3_8bit"
OPTIM_ARGS_8BIT = "momentum_8bit=true,ns_dtype=float32"
_SMALL = dict(vocab_size = 128, hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2)
ARCHS = {
    "qwen3_5_moe": (
        "qwen3_5_moe_text",
        dict(
            _SMALL,
            intermediate_size = 128,
            head_dim = 16,
            linear_conv_kernel_dim = 4,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 16,
            linear_value_head_dim = 16,
            tie_word_embeddings = False,
            num_experts = 4,
            num_experts_per_tok = 2,
            moe_intermediate_size = 32,
            shared_expert_intermediate_size = 32,
            num_hidden_layers = 2,
            layer_types = ["linear_attention", "full_attention"],
        ),
    ),
    "phi3": (
        "phi3",
        dict(
            _SMALL,
            intermediate_size = 96,
            num_hidden_layers = 2,
            tie_word_embeddings = False,
            pad_token_id = 0,
        ),
    ),
    ARCH_8BIT: (
        "phi3",
        dict(
            _SMALL,
            hidden_size = 256,
            num_key_value_heads = 1,
            intermediate_size = 160,
            num_hidden_layers = 1,
            tie_word_embeddings = False,
            pad_token_id = 0,
        ),
    ),
    "gpt_oss": (
        "gpt_oss",
        dict(
            _SMALL,
            intermediate_size = 32,
            head_dim = 16,
            num_hidden_layers = 2,
            num_local_experts = 4,
            num_experts_per_tok = 2,
            tie_word_embeddings = False,
            layer_types = ["full_attention"] * 2,
            sliding_window = 8,
        ),
    ),
}


def _load(dotted):
    if dotted in sys.modules:
        return sys.modules[dotted]
    for name in ("unsloth", "unsloth.models", "unsloth.optimizers"):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [os.path.join(REPO, *name.split("."))]
            package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
            package.__spec__.submodule_search_locations = package.__path__
            sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        dotted, os.path.join(REPO, *dotted.split(".")) + ".py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = module
    spec.loader.exec_module(module)
    return module


def _available(arch):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    return ARCHS[arch][0] in CONFIG_MAPPING


def _build(arch):
    from transformers import AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type, kwargs = ARCHS[arch]
    config = CONFIG_MAPPING[model_type](**kwargs)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype = torch.float32)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("gate.weight", "router.weight")) and p.ndim == 2:
                p.normal_(0, 0.5)  # routers start at zero: spread the routing over the experts
    return model


def _args(optim_args):
    return types.SimpleNamespace(
        learning_rate = 2e-3,
        weight_decay = 0.0,
        adam_beta1 = 0.9,
        adam_beta2 = 0.999,
        adam_epsilon = 1e-8,
        optim_args = optim_args,
        fsdp = None,
        deepspeed = None,
    )


def _ns64(x, coefficients, steps):
    a, b, c = coefficients
    y = x.double()
    tall = y.shape[0] > y.shape[1]
    y = y.T if tall else y
    y = y / y.norm().clamp(min = 1e-7)
    for _ in range(steps):
        A = y @ y.T
        y = a * y + (b * A + c * A @ A) @ y
    return y.T if tall else y


def _oracle_update(u, spec, group):
    """float64 Muon update of one weight (a 3-D stack per expert), each spec block on its own."""
    if spec is None:
        parts = [(None, u)]
    else:
        axis, slices = spec
        parts = []
        for s in slices:
            index = [slice(None)] * u.ndim
            index[axis] = s
            parts.append((tuple(index), u[tuple(index)]))
    out = torch.zeros_like(u)
    for index, block in parts:
        m, n = block.shape[-2:]
        mats = block.reshape(-1, m, n)
        o = torch.stack([_ns64(x, group["ns_coefficients"], group["ns_steps"]) for x in mats])
        o = -group["lr"] * 0.2 * math.sqrt(max(m, n)) * o.reshape(block.shape)
        if index is None:
            out = o
        else:
            out[index] = o
    return out


class _Oracle:
    def __init__(self, group, weights, specs):
        self.group, self.specs = group, specs
        self.start = {n: w.detach().double().clone() for n, w in weights.items()}
        self.want = {n: w.clone() for n, w in self.start.items()}
        self.bufs = {n: torch.zeros_like(w) for n, w in self.start.items()}

    def step(self, grads):
        momentum, nesterov = self.group["momentum"], self.group["nesterov"]
        for n, g in grads.items():
            g = g.double()
            self.bufs[n].lerp_(g, 1 - momentum)
            u = g.lerp(self.bufs[n], momentum) if nesterov else self.bufs[n].clone()
            self.want[n] += _oracle_update(u, self.specs[n], self.group)

    def error(self, n, got):
        return ((got.double() - self.want[n]).norm() / (self.want[n] - self.start[n]).norm()).item()


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _run_fsdp(M, arch, optim_args):
    from torch.distributed.tensor import DTensor

    native = _load("unsloth.models.fsdp2_native")
    model = _build(arch)
    ref = copy.deepcopy(model)
    native.shard_model(model, native.FSDP2Config(device = "cpu", fit_layout = False))
    cls, kwargs = M.get_muon_cls_and_kwargs(_args(optim_args), model)
    opt = cls([p for p in model.parameters() if p.requires_grad], **kwargs)
    cls_r, kwargs_r = M.get_muon_cls_and_kwargs(_args(optim_args), ref)
    opt_r = cls_r([p for p in ref.parameters() if p.requires_grad], **kwargs_r)
    sharded = dict(model.named_parameters())
    single = dict(ref.named_parameters())
    muon = {id(p) for g in opt_r.param_groups if g.get("use_muon") for p in g["params"]}
    group = next(g for g in opt_r.param_groups if g.get("use_muon"))
    names = [n for n, p in single.items() if id(p) in muon]
    fused = {n for n in names if id(sharded[n]) in kwargs["fused_blocks"]}
    oracle = _Oracle(
        group,
        {n: single[n] for n in names},
        {n: kwargs_r["fused_blocks"].get(id(single[n])) for n in names},
    )
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    for _ in range(STEPS):
        opt.zero_grad(set_to_none = True)
        opt_r.zero_grad(set_to_none = True)
        model(input_ids = ids, labels = ids).loss.backward()
        # The single process run and the oracle take the FSDP2 gradients (gathered), so only the step differs.
        for n, p in sharded.items():
            if p.grad is not None:
                single[n].grad = _full(p.grad).detach().clone()
        oracle.step({n: single[n].grad for n in names if single[n].grad is not None})
        opt.step()
        opt_r.step()
    out = {}
    for n in names:
        got = _full(sharded[n]).detach()
        out[n] = dict(
            fused = n in fused,
            dtensor = isinstance(sharded[n], DTensor),
            sharded_vs_single = (got - single[n].detach()).abs().max().item(),
            oracle = oracle.error(n, got),
            single_oracle = oracle.error(n, single[n].detach()),
            q8 = "momentum_q" in opt.state[sharded[n]],
        )
    return out


def _run_tp(M, arch, optim_args):
    from torch.distributed.device_mesh import init_device_mesh

    tpn = _load("unsloth.models.tp_native")
    model = _build(arch)
    tpn.apply_tensor_parallel(model, init_device_mesh("cpu", (WORLD,)))
    cls, kwargs = M.get_muon_cls_and_kwargs(_args(optim_args), model)
    opt = cls([p for p in model.parameters() if p.requires_grad], **kwargs)
    params = dict(model.named_parameters())
    group = next(g for g in opt.param_groups if g.get("use_muon"))
    specs, permuted = {}, set()
    for n, p in params.items():
        spec = kwargs["fused_blocks"].get(id(p))
        if spec is None:
            continue
        parts = getattr(p, "_unsloth_tp_parts", None)
        if parts is not None and len(parts[1]) > 1:
            # [part 0, part 1] of each rank side by side: the whole matrix is a row permutation of the logical one,
            # and Newton-Schulz commutes with row permutations, so the whole matrix oracle is layout free.
            permuted.add(n)
            specs[n] = None
        else:
            specs[n] = spec
    oracle = _Oracle(group, {n: _full(params[n]) for n in specs}, specs)
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    for _ in range(STEPS):
        opt.zero_grad(set_to_none = True)
        model(input_ids = ids, labels = ids).loss.backward()
        oracle.step({n: _full(params[n].grad) for n in specs})
        opt.step()
    return {
        n: dict(
            fused = True, permuted = n in permuted, oracle = oracle.error(n, _full(params[n]).detach())
        )
        for n in specs
    }


def _worker(rank, port, out, cases):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(WORLD),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
        # 8-bit momentum on these small weights, rounded to nearest so both runs quantize alike.
        UNSLOTH_MUON_8BIT_MIN_NUMEL = "0",
        UNSLOTH_MUON_8BIT_SR = "0",
    )
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = WORLD, timeout = datetime.timedelta(seconds = 300)
    )
    result = {}
    try:
        M = _load("unsloth.optimizers.muon")
        for arch, mode, key in cases:
            run = _run_fsdp if mode == "fsdp" else _run_tp
            args = OPTIM_ARGS_8BIT if key == "eight" else OPTIM_ARGS[key]
            result[f"{arch}/{mode}/{key}"] = run(M, arch, args)
        result = {"ok": True, "cases": result}
    except Exception:
        result = {"ok": False, "error": traceback.format_exc()[-4000:]}
    with open(f"{out}.{rank}", "w", encoding = "utf-8") as f:
        json.dump(result, f)
    dist.destroy_process_group()


def _spawn(cases):
    import torch.multiprocessing as mp
    from test_pp_native_gloo import _free_port

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "result")
        mp.start_processes(
            _worker, args = (_free_port(), out, cases), nprocs = WORLD, join = True, start_method = "spawn"
        )
        results = []
        for rank in range(WORLD):
            with open(f"{out}.{rank}", encoding = "utf-8") as f:
                results.append(json.load(f))
    for r in results:
        assert r["ok"], r.get("error")
    return results[0]["cases"]


@pytest.fixture(scope = "module")
def results():
    archs = [a for a in ARCHS if _available(a) and a != ARCH_8BIT]
    if not archs:
        pytest.skip("transformers has none of qwen3_5_moe / phi3 / gpt_oss")
    cases = [(a, "fsdp", key) for a in archs for key in OPTIM_ARGS]
    cases += [
        (a, "tp", "default") for a in archs if a != "gpt_oss"
    ]  # GPT-OSS sinks: no tensor parallel rule
    if _available(ARCH_8BIT):
        cases.append((ARCH_8BIT, "fsdp", "eight"))
    return _spawn(cases)


@pytest.mark.parametrize("arch", [a for a in ARCHS if a != ARCH_8BIT])
@pytest.mark.parametrize("key", list(OPTIM_ARGS))
def test_fsdp2_fused_blocks_match_single_process(results, arch, key):
    case = results.get(f"{arch}/fsdp/{key}")
    if case is None:
        pytest.skip(f"{arch} not in this transformers")
    fused = {n: r for n, r in case.items() if r["fused"]}
    assert fused, "no fused weight registered on the FSDP2 model"
    for n, r in case.items():
        assert r["dtensor"], n
        # The single process run tracks the oracle; the sharded run must too, fused or not.
        assert r["single_oracle"] < 1e-4, (n, r)
        assert r["oracle"] < 1e-4, (n, r)
    for n, r in fused.items():
        assert r["sharded_vs_single"] < 1e-6, (n, r)


def test_fsdp2_8bit_momentum_splits_fused_blocks_like_single_process(results):
    # optim = "muon_8bit" under FSDP2: the owner orthogonalizes q / k / v and gate / up on their own, as one process
    # 8-bit Muon does, instead of the whole fused matrix.
    case = results.get(f"{ARCH_8BIT}/fsdp/eight")
    if case is None:
        pytest.skip("phi3 not in this transformers")
    fused = {n: r for n, r in case.items() if r["fused"]}
    assert {n.rsplit(".", 2)[-2] for n in fused} == {"qkv_proj", "gate_up_proj"}
    assert all(r["q8"] for r in fused.values()), fused
    for n, r in case.items():
        assert r["dtensor"], n
        # One process 8-bit Muon splits these blocks (tests/test_muon_split_fused_8bit.py checks it against the
        # float64 oracle); the float-momentum oracle here is off by 8-bit rounding that Newton-Schulz lifts on these
        # low rank gradients, so the sharded run is held to the one process run instead.
        if r["q8"]:
            assert r["sharded_vs_single"] < 1e-6, (n, r)
        else:
            # Rows not 256-aligned keep float32 momentum when sharded.
            assert r["oracle"] < 1e-4, (n, r)


@pytest.mark.parametrize("arch", ["qwen3_5_moe", "phi3"])
def test_tensor_parallel_fused_blocks(results, arch):
    case = results.get(f"{arch}/tp/default")
    if case is None:
        pytest.skip(f"{arch} not in this transformers")
    assert case, "no fused weight registered on the tensor parallel model"
    for n, r in case.items():
        assert r["oracle"] < 1e-4, (n, r)
    if arch == "phi3":
        assert all(r["permuted"] for r in case.values())  # packed gate_up_proj: whole matrix
    else:
        assert not any(
            r["permuted"] for r in case.values()
        )  # expert stacks: blocks split per expert
