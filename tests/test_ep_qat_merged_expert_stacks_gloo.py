# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Merged QAT-LoRA on MoE expert stacks under expert parallel (gloo CPU, 2 ranks, tiny gpt-oss): its whole-stack
master buffer cannot be sharded, so get_peft_model's "auto" mode falls back to base-only QAT (and expert parallel
shards the stacks, matching one process), while qat_lora_mode = "merged" refuses before changing any stack."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators

    hide_accelerators()  # spawned gloo ranks: CPU only, also on GPU / XPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None or importlib.util.find_spec("peft") is None,
    reason = "require torchao and peft",
)


def _model():
    import peft
    import transformers

    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"],
    )  # fmt: skip
    model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)
    lora = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )  # fmt: skip
    model = peft.get_peft_model(model, lora)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model


def _torchao_config():
    from torchao.quantization import Int4WeightOnlyConfig
    return types.SimpleNamespace(
        qat_scheme = "int4", base_config_and_filter_fns = [(Int4WeightOnlyConfig(group_size = 128), None)]
    )


def _prepare(qes, model, mode):
    """_prepare_model_for_qat's expert stack step: "auto" falls back to base-only where merged cannot apply."""
    ao = _torchao_config()
    merged = mode == "merged" or (
        mode == "auto" and qes.merged_expert_stacks_refusal(model, ao) is None
    )
    return qes.prepare_expert_stacks_for_qat(model, ao, lora_merged = merged)


def _masters(model, prefix):
    """Merged QAT-LoRA masters, a non-persistent buffer beside a GPU stack or a host copy in the module's
    __dict__ (UNSLOTH_QAT_LORA_MASTER=auto keeps a CPU stack's master on the host)."""
    return [
        f"{name}.{key}" if name else key
        for name, module in model.named_modules()
        for key in (*module._buffers, *module.__dict__)
        if key.startswith(prefix)
    ]


def _case(rank, world, tmp, mode):
    from torch.distributed.device_mesh import DeviceMesh

    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    qes = load_models_module("qat_expert_stacks")
    out = {"file": epn.__file__}
    from _roomy_host import pin_roomy_host

    # A busy runner below unsloth_zoo's system reserve refused the ~1 MB host masters; nothing to undo in a rank.
    pin_roomy_host(types.SimpleNamespace(setattr = setattr))
    x = torch.tensor([[3, 17, 42, 99, 5, 7]])
    os.environ["UNSLOTH_EP_SIZE"] = "1"
    ref = _model()
    _prepare(qes, ref, "auto")  # one process: merged QAT-LoRA
    prefix = load_models_module("_qat_lora_merged_experts")._MASTER
    out["ref_merged"] = bool(_masters(ref, prefix))
    os.environ["UNSLOTH_EP_SIZE"] = str(world)
    model = _model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    try:
        _prepare(qes, model, mode)
    except ValueError as exc:
        out["prepare"] = str(exc)
        out["unchanged"] = all(torch.equal(p, before[n]) for n, p in model.named_parameters())
        return out
    out["masters"] = _masters(model, prefix)
    try:
        epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    except (ValueError, NotImplementedError) as exc:
        out["apply"] = f"{type(exc).__name__}: {exc}"
        return out
    out["local"] = tuple(
        model.base_model.model.model.layers[0].mlp.experts.base_layer.base_layer.gate_up_proj.shape
    )
    base = _model()
    os.environ["UNSLOTH_EP_SIZE"] = "1"
    _prepare(qes, base, "base")  # one process, base-only QAT
    with torch.no_grad():
        model.train(), base.train()
        out["max_diff"] = float((model(x).logits - base(x).logits).abs().max())
    return out


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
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


def _ok(results):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:  # each arm imports its own tree
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)


def test_auto_mode_trains_base_only_qat_under_expert_parallel():
    results = _spawn("_case", mode = "auto")
    _ok(results)
    for r in results:
        assert r["ref_merged"], results  # without expert parallel "auto" is merged QAT-LoRA
        assert "apply" not in r and "prepare" not in r, results
        assert r["masters"] == [], results
        assert r["local"][0] == 2, results  # 2 of the 4 experts per rank
        assert r["max_diff"] < 1e-5, results  # matches one process with base-only QAT


def test_merged_mode_refuses_before_changing_any_stack():
    results = _spawn("_case", mode = "merged")
    _ok(results)
    for r in results:
        assert "expert parallel" in r.get("prepare", ""), results
        assert "qat_lora_mode = 'base'" in r["prepare"], results
        assert r["unchanged"], results
