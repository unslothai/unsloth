# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's `prepare_fsdp` under accelerate FSDP2 (unsloth/models/fsdp2.py).

TRL up to 0.28 wraps the DPO / GRPO / RLOO / OnlineDPO reference model with FSDP1 even when the
Accelerator runs FSDP2, handing FSDP1 a bool sharding strategy and FSDP2 policies. After
`fsdp2_trainer_setup`, the reference goes through accelerate's FSDP2 wrap instead: two gloo ranks
on CPU check that it is sharded, frozen, in eval mode, and scores like an unsharded copy. FSDP1 and
TRL versions that already handle FSDP2 are left alone.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("torch.distributed.fsdp")
pytest.importorskip("accelerate")
pytest.importorskip("trl")


def _fsdp1_only_prepare(model, accelerator):
    """TRL <= 0.28's prepare_fsdp, reduced to what matters here: it always builds FSDP1."""
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP

    if not isinstance(model, (FSDP, FSDPModule)):
        plugin = accelerator.state.fsdp_plugin
        model = FSDP(
            model,
            sharding_strategy = plugin.sharding_strategy or plugin.reshard_after_forward,
            cpu_offload = plugin.cpu_offload,
            mixed_precision = plugin.mixed_precision_policy,
            device_id = accelerator.device,
        )
    model.eval()
    return model


def _trainer_module(prepare):
    """A trainer module that imported `prepare_fsdp` by name, like trl.trainer.dpo_trainer."""
    module = types.ModuleType("_unsloth_test_trl_trainer")
    module.prepare_fsdp = prepare

    class FakeTrainer:
        pass

    FakeTrainer.__module__ = module.__name__
    module.FakeTrainer = FakeTrainer
    sys.modules[module.__name__] = module
    return module


def _fake_accelerator(
    plugin,
    mesh = None,
    rank = 0,
):
    return types.SimpleNamespace(
        state = types.SimpleNamespace(fsdp_plugin = plugin),
        torch_device_mesh = mesh,
        parallelism_config = types.SimpleNamespace(fsdp_dim_names = ("dp_shard",)),
        mixed_precision = "no",
        device = torch.device("cpu"),
        is_main_process = rank == 0,
    )


def _build(seed):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = 96,
        tie_word_embeddings = False,
    )
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg)


def _logps(model, ids):
    with torch.no_grad():
        logits = model(input_ids = ids, use_cache = False).logits.float()
    return torch.gather(logits[:, :-1].log_softmax(-1), 2, ids[:, 1:, None]).squeeze(-1).sum(-1)


def _accelerator_less_import():
    # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
    if torch.cuda.is_available():
        return
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _worker(rank, port, out_dir):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
    )
    for key in ("UNSLOTH_FSDP2", "FSDP_VERSION", "ACCELERATE_USE_FSDP"):
        os.environ.pop(key, None)
    import json

    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import FSDPModule
        from torch.distributed.tensor import DTensor

        import trl.models.utils as trl_utils
        from accelerate.utils import FullyShardedDataParallelPlugin
        from unsloth.models import fsdp2

        # Whatever TRL is installed, the trainer below sees an FSDP1-only prepare_fsdp.
        trl_utils.prepare_fsdp = _fsdp1_only_prepare
        module = _trainer_module(_fsdp1_only_prepare)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names = ("dp_shard",))
        plugin = FullyShardedDataParallelPlugin(
            fsdp_version = 2,
            auto_wrap_policy = "TRANSFORMER_BASED_WRAP",
            transformer_cls_names_to_wrap = ["LlamaDecoderLayer"],
            reshard_after_forward = True,
        )
        accelerator = _fake_accelerator(plugin, mesh, rank)
        trainer = module.FakeTrainer()
        trainer.accelerator = accelerator
        fsdp2.fsdp2_trainer_setup(trainer)

        result = {}
        reference = _build(seed = 0)
        ref = _build(seed = 0)
        ref.train()
        try:
            ref = module.prepare_fsdp(ref, accelerator)
            result["error"] = None
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"[:300]
        if result["error"] is None:
            result["fsdp2"] = isinstance(ref, FSDPModule)
            result["sharded"] = all(isinstance(p, DTensor) for p in ref.parameters())
            result["frozen"] = not any(p.requires_grad for p in ref.parameters())
            result["eval"] = not ref.training
            result["trl_utils_rebound"] = trl_utils.prepare_fsdp is not _fsdp1_only_prepare
            torch.manual_seed(1)
            ids = torch.randint(0, 96, (4, 12))
            local = ids[rank * 2 : rank * 2 + 2]
            got = _logps(ref, local)
            gathered = [torch.zeros_like(got) for _ in range(2)]
            dist.all_gather(gathered, got)
            want = _logps(reference.eval(), ids)
            result["logp_max_diff"] = (torch.cat(gathered) - want).abs().max().item()
        if rank == 0:
            with open(os.path.join(out_dir, "result.json"), "w") as f:
                json.dump(result, f)
    finally:
        dist.destroy_process_group()


def test_reference_model_is_wrapped_with_fsdp2_and_scores_like_unsharded(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    import json

    import torch.multiprocessing as mp
    from tests._rendezvous_port import free_port

    mp.spawn(_worker, args = (free_port(), str(tmp_path)), nprocs = 2, join = True)
    with open(tmp_path / "result.json") as f:
        r = json.load(f)
    assert r["error"] is None, f"TRL's prepare_fsdp failed under FSDP2: {r['error']}"
    assert r["fsdp2"] and r["sharded"]
    assert r["frozen"] and r["eval"]
    assert r["trl_utils_rebound"]
    assert r["logp_max_diff"] < 1e-4


@pytest.fixture
def trl_utils(monkeypatch):
    import trl.models.utils as module

    monkeypatch.setattr(module, "prepare_fsdp", _fsdp1_only_prepare)
    yield module
    sys.modules.pop("_unsloth_test_trl_trainer", None)


def test_fsdp1_reference_goes_to_trl_unchanged(trl_utils, monkeypatch):
    from unsloth.models import fsdp2

    calls = []

    def recorder(model, accelerator):
        calls.append((model, accelerator))
        return model

    monkeypatch.setattr(trl_utils, "prepare_fsdp", recorder)
    module = _trainer_module(recorder)
    assert fsdp2.install_fsdp2_trl_prepare_hook(module.FakeTrainer(), import_trl = True)
    assert module.prepare_fsdp is trl_utils.prepare_fsdp is not recorder
    # Installing twice keeps one wrapper.
    wrapped = trl_utils.prepare_fsdp
    assert fsdp2.install_fsdp2_trl_prepare_hook(import_trl = True)
    assert trl_utils.prepare_fsdp is wrapped
    model = torch.nn.Linear(2, 2)
    accelerator = _fake_accelerator(types.SimpleNamespace(fsdp_version = 1))
    assert module.prepare_fsdp(model, accelerator) is model
    assert calls == [(model, accelerator)]
    assert model.weight.requires_grad


def test_trl_that_handles_fsdp2_is_left_alone(trl_utils, monkeypatch):
    from unsloth.models import fsdp2

    def prepare_fsdp(model, accelerator):
        if accelerator.state.fsdp_plugin.fsdp_version == 2:
            return model
        return model

    monkeypatch.setattr(trl_utils, "prepare_fsdp", prepare_fsdp)
    assert fsdp2.install_fsdp2_trl_prepare_hook(import_trl = True) is False
    assert trl_utils.prepare_fsdp is prepare_fsdp
