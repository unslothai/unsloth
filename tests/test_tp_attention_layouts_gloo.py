# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Attention sinks, latent attention and q / k norms over all heads: tp 2 on gloo CPU ranks against one process."""

import multiprocessing
import importlib.metadata
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_SHAPE = dict(
    vocab_size = 128,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 16,
    tie_word_embeddings = False,
    moe_intermediate_size = 32,
    n_routed_experts = 4,
    num_experts = 4,
    num_local_experts = 4,
    num_experts_per_tok = 2,
    first_k_dense_replace = 1,
    n_shared_experts = 1,
    n_group = 1,
    topk_group = 1,
    pad_token_id = 0,
    bos_token_id = 1,
    eos_token_id = 2,
    max_position_embeddings = 128,
    sliding_window = 8,
)
_LATENT = dict(
    q_lora_rank = 16,
    kv_lora_rank = 16,
    qk_rope_head_dim = 8,
    qk_nope_head_dim = 8,
    v_head_dim = 16,
    num_key_value_heads = 4,
)
SINKS = {
    "gpt_oss": dict(layer_types = ["sliding_attention", "full_attention"]),
    "mimo_v2_flash": {},
    "granite_swa": {},
    "granitemoe_swa": {},
    "flint": {},
}
LATENT = {
    "deepseek_v2": _LATENT,
    "deepseek_v3": _LATENT,
    "deepseek_v3-whole_query": {**_LATENT, "q_lora_rank": None},
    "deepseek_v32": _LATENT,
    "glm4_moe_lite": _LATENT,
    "glm_moe_dsa": _LATENT,
    "minicpm3": _LATENT,
    "mistral4": _LATENT,
    "youtu": _LATENT,
    "axk1": _LATENT,
}
WIDE_NORM = {name: {} for name in ("olmo2", "olmo3", "olmoe", "flex_olmo", "minimax_m2")}
FAMILIES = {**SINKS, **LATENT, **WIDE_NORM}
# The others are refused there: experts styled "local", or a forward that reshapes by the global width.
ON_TRANSFORMERS_4 = ("deepseek_v2", "olmo2", "olmo3", "flex_olmo")


def _model_class(family):
    try:
        module = importlib.import_module(f"transformers.models.{family.split('-')[0]}")
    except ImportError:
        return None
    names = [n for n in dir(module) if n.endswith("ForCausalLM")]
    return getattr(module, min(names, key = len)) if names else None


def _model(family):
    cls = _model_class(family)
    known = set(inspect.signature(cls.config_class.__init__).parameters)
    known |= set(getattr(cls.config_class, "__dataclass_fields__", {}))
    kwargs = {k: v for k, v in {**_SHAPE, **FAMILIES[family]}.items() if k in known}
    config = cls.config_class(**kwargs)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = cls(config).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("sinks") or (p.ndim == 1 and name.endswith("bias")):
                p.normal_(0, 0.5)
            elif name.endswith(("q_norm.weight", "k_norm.weight")):
                p.uniform_(0.5, 1.5)
    return model


def _lora(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    return get_peft_model(model, config)


def _step(model, ids, tpn):
    loss = model(input_ids = ids, labels = ids, use_cache = False).loss
    loss.backward()
    return float(loss.detach()), {
        n: tpn._full(p.grad, p).detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def _case(families, mode, mesh):
    from unsloth.models import tp_native as tpn
    from unsloth.models.tp_replica import gather_replica, release_replica

    ids = torch.randint(3, 128, (2, 13), generator = torch.Generator().manual_seed(3))
    out = {}
    for family in families:
        model = _model(family)
        model = (_lora(model) if mode == "lora" else model).train()
        one = copy.deepcopy(model)
        tpn.apply_tensor_parallel(model, mesh)
        plan = tpn._unwrap(model).__dict__.get("_unsloth_tp_plan") or model._unsloth_tp_plan
        attention = [r for r in plan.regions if r.kind == "attention"]
        res = {
            "attention": len(attention),
            "sinks": sum(
                tpn._local(r.module._parameters["sinks"]).numel()
                for r in attention
                if "sinks" in r.module._parameters
            )
            if family in SINKS
            else None,
            "wide": sum(len(r.wide_norms) for r in attention),
            "one": _step(one, ids, tpn),
            "tp": _step(model, ids, tpn),
        }
        gather_replica(model, "all", keep = True, what = "save")
        with torch.no_grad():
            whole = model.eval()(input_ids = ids, use_cache = False).logits
            res["gathered"] = float(
                (whole - one.eval()(input_ids = ids, use_cache = False).logits).abs().max()
            )
        release_replica(model)
        res["again"] = _step(model.train(), ids, tpn)[0]
        out[family] = res
    return out


def _worker(rank, world, port, tmp, families, mode):
    import datetime

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
    )
    torch.set_num_threads(2)
    from test_tp_native_gloo import _import_checkout_unsloth

    error = _import_checkout_unsloth()
    if error is not None:
        torch.save({"skip": error}, os.path.join(tmp, f"result_{rank}.pt"))
        return
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 300)
    )
    try:
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
        torch.save(_case(families, mode, mesh), os.path.join(tmp, f"result_{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _run(families, mode):
    from test_tp_native_gloo import _free_port
    with tempfile.TemporaryDirectory() as tmp:
        ctx, port = multiprocessing.get_context("spawn"), _free_port()
        args = [(r, 2, port, tmp, families, mode) for r in range(2)]
        procs = [ctx.Process(target = _worker, args = a) for a in args]
        for p in procs:
            p.start()
        for p in procs:
            p.join(900)
        assert [p.exitcode for p in procs] == [0, 0]
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False) for r in range(2)
        ]


@pytest.mark.parametrize("family, order", [("olmo2", "weight first"), ("olmoe", "cast first")])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_a_wide_norm_rounds_like_the_models_own_norm(monkeypatch, family, order, weight_dtype):
    import types

    from unsloth.models import tp_native as tpn

    attention = _model(family).model.layers[0].self_attn
    norm = attention.q_norm.to(weight_dtype)
    features = norm.weight.numel()
    assert tpn._is_rms_norm(norm) == order
    x = torch.randn(2, 64, features, generator = torch.Generator().manual_seed(0)).bfloat16()
    whole_x = x.clone().requires_grad_()
    want = type(norm).forward(norm, whole_x)
    want.float().square().sum().backward()
    # One rank holding every head: the sum over tp is the identity.
    monkeypatch.setattr(tpn, "_all_reduce", lambda t, group: t)
    norm.__dict__["_unsloth_tp_wide_norm"] = dict(
        group = None,
        features = features,
        weight_first = order == "weight first",
        region = lambda: attention,
    )
    wide_x, want_weight_grad = x.clone().requires_grad_(), norm.weight.grad.clone()
    norm.weight.grad = None
    got = types.MethodType(tpn._wide_rms_norm_forward, norm)(wide_x)
    got.float().square().sum().backward()
    assert got.dtype == want.dtype and torch.equal(got, want)
    assert torch.equal(norm.weight.grad, want_weight_grad)
    torch.testing.assert_close(wide_x.grad, whole_x.grad, rtol = 2e-2, atol = 1e-3)


@pytest.mark.parametrize("mode", ["lora", "full"])
@pytest.mark.parametrize("group", ["sinks", "latent", "wide_norm"])
def test_attention_layouts_under_tp2_match_one_process(group, mode):
    wanted = {"sinks": SINKS, "latent": LATENT, "wide_norm": WIDE_NORM}[group]
    families = [f for f in wanted if _model_class(f) is not None]
    if int(importlib.metadata.version("transformers").split(".")[0]) < 5:
        families = [f for f in families if f in ON_TRANSFORMERS_4]
        if not families:
            pytest.skip("transformers 4.x plans for these families are refused")
    assert families, "this transformers has none of the families"
    results = _run(families, mode)
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    for rank, out in enumerate(results):
        for family in families:
            res, what = out[family], (family, mode, rank)
            assert res["attention"] == 2, what
            if family in SINKS:
                assert res["sinks"] in (2, 4), what
            if family in WIDE_NORM:
                assert res["wide"] == 4, what
            (loss, grads), (tp_loss, tp_grads) = res["one"], res["tp"]
            assert tp_loss == pytest.approx(loss, rel = 1e-5), what
            assert set(tp_grads) == set(grads) and grads, what
            if mode == "full" and family in SINKS:
                assert any(k.endswith("sinks") for k in grads), what
            for name, want in grads.items():
                torch.testing.assert_close(
                    tp_grads[name], want, rtol = 1e-4, atol = 1e-6, msg = f"{what} {name}"
                )
            assert res["gathered"] < 1e-4 and res["again"] == pytest.approx(tp_loss, rel = 1e-6), what
