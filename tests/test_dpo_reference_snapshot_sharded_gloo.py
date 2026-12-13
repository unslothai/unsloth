# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO default reference under native tensor parallel / FSDP2 on 2 gloo ranks: the in-memory (trained)
sharded policy is snapshotted into the reference, packed TP layouts in their checkpoint order, not the
checkpoint reloaded from disk."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import ast  # noqa: E402
import copy  # noqa: E402
import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import textwrap  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason = "needs torch.distributed with gloo",
)


def _load_module(name):
    full = f"unsloth.models.{name}"
    if full in sys.modules:
        return sys.modules[full]
    pkg = types.ModuleType("unsloth")
    pkg.__path__ = [os.path.join(REPO, "unsloth")]
    models = types.ModuleType("unsloth.models")
    models.__path__ = [os.path.join(REPO, "unsloth", "models")]
    for package in (pkg, models):
        package.__spec__ = importlib.machinery.ModuleSpec(package.__name__, None, is_package = True)
        package.__spec__.submodule_search_locations = package.__path__
    sys.modules.setdefault("unsloth", pkg)
    sys.modules.setdefault("unsloth.models", models)
    spec = importlib.util.spec_from_file_location(
        full, os.path.join(REPO, "unsloth", "models", f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def _hooks():
    path = os.path.join(REPO, "unsloth", "models", "rl_replacements.py")
    with open(path, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    wanted = {"_unsloth_dpo_reference_loadable", "_unsloth_dpo_copy_policy_into_reference"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    namespace = {"re": re, "textwrap": textwrap, "torch": torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), path, "exec"), namespace)
    return namespace


def _model(arch, tied):
    import transformers

    kw = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = tied,
        pad_token_id = 0,
    )
    if arch == "Llama":
        kw["head_dim"] = 16
    config = getattr(transformers, f"{arch}Config")(**kw)
    return getattr(transformers, f"{arch}ForCausalLM")(config).float().eval()


def _full_weights(model):
    # Whole tensors, packed TP parts (fused qkv / gate_up) back in checkpoint order.
    from torch.distributed.tensor import DTensor

    tpn = sys.modules.get("unsloth.models.tp_native")
    layouts = tpn._param_layouts(model) if tpn is not None else {}
    out = {}
    for k, p in model.named_parameters():
        if isinstance(p, DTensor):
            full = p.full_tensor()
            layout = layouts.get(id(p))
            if layout is not None:
                full = tpn._unpermute(full, *layout[:3])
            p = full
        out[k] = p.detach().clone()
    return out


def _worker(rank, world, port, tmp, mode, arch, tied):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        CUDA_VISIBLE_DEVICES = "",
    )
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    assert not torch.cuda.is_available()
    dist.init_process_group("gloo", rank = rank, world_size = world)
    rec = {}
    try:
        torch.manual_seed(0)
        policy = _model(arch, tied)
        ref = copy.deepcopy(policy)  # what TRL reloads from the policy's checkpoint path
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = (mode,))[mode]
        if mode == "tp":
            tpn = _load_module("tp_native")
            policy = tpn.apply_tensor_parallel(policy, mesh)
            assert tpn.is_tensor_parallel(policy)
            ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(1))
        else:
            native = _load_module("fsdp2_native")
            native.shard_model(
                policy, native.FSDP2Config(device = "cpu", param_dtype = torch.float32, mesh = mesh)
            )
            assert native.is_native_fsdp2(policy)
            ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(1 + rank))
        # Train the sharded policy in memory (the SFT before DPO).
        opt = torch.optim.SGD(policy.parameters(), lr = 0.5)
        for _ in range(2):
            policy(input_ids = ids, labels = ids, use_cache = False).loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
        rec["packed"] = bool(
            _load_module("tp_native")._param_layouts(policy) if mode == "tp" else False
        )
        trained = _full_weights(policy)
        checkpoint = _full_weights(ref)
        rec["trained_differs"] = sum(not torch.equal(trained[k], checkpoint[k]) for k in trained)

        hooks = _hooks()
        policy_sd = torch.nn.Module.state_dict(policy)
        ref_sd = torch.nn.Module.state_dict(ref)
        check = hooks["_unsloth_dpo_reference_loadable"]
        extra = (policy,) if check.__code__.co_argcount > 2 else ()
        loadable = check(policy_sd, ref_sd, *extra)
        rec["loadable"] = bool(loadable)
        if loadable:
            sharded = [k for k, v in policy_sd.items() if type(v) is not torch.Tensor]
            hooks["_unsloth_dpo_copy_policy_into_reference"](ref, policy_sd, policy)
            ref_named = dict(ref.named_parameters(remove_duplicate = False))
            # The temporary state dict holds the reference's own storage, no gathered copies.
            rec["retained_gathers"] = sum(
                policy_sd[k].data_ptr() != ref_named[k].data_ptr() for k in sharded
            )
        got = dict(ref.named_parameters())
        rec["ref_equals_trained"] = all(torch.equal(got[k], trained[k]) for k in got)
        rec["ref_equals_checkpoint"] = all(torch.equal(got[k], checkpoint[k]) for k in got)
        rec["ref_tied"] = ref.get_input_embeddings().weight is ref.get_output_embeddings().weight
        # Independent oracle: the reference forward matches the trained policy's forward.
        probe = torch.randint(0, 128, (2, 10), generator = torch.Generator().manual_seed(7))
        with torch.no_grad():
            want = policy(input_ids = probe, use_cache = False).logits
            have = ref(input_ids = probe, use_cache = False).logits
        if hasattr(want, "full_tensor"):
            want = want.full_tensor()
        rec["logit_diff"] = (want - have).abs().max().item()
    finally:
        torch.save(rec, os.path.join(tmp, f"r{rank}.pt"))
        dist.destroy_process_group()


def _run(mode, arch, tied):
    from _rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, 2, port, tmp, mode, arch, tied)) for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0, 0]
        return [torch.load(os.path.join(tmp, f"r{r}.pt"), weights_only = False) for r in range(2)]


@pytest.mark.parametrize(
    "mode, arch, tied",
    [
        ("tp", "Llama", False),
        ("tp", "Llama", True),
        ("tp", "Phi3", False),  # packed qkv_proj / gate_up_proj
        ("fsdp2", "Llama", False),
        ("fsdp2", "Llama", True),
        ("fsdp2", "Phi3", False),
    ],
)
def test_sharded_policy_snapshot_into_reference(mode, arch, tied):
    for rec in _run(mode, arch, tied):
        assert rec["trained_differs"] > 0, rec
        assert rec["loadable"], rec  # main: rejected as a DTensor, the checkpoint reference kept
        assert rec.get("retained_gathers") == 0, rec
        assert rec["ref_equals_trained"] and not rec["ref_equals_checkpoint"], str(rec)
        assert rec["ref_tied"] == tied, rec
        assert rec["logit_diff"] < 1e-4, str(rec)
