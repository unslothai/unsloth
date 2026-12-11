# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""End-to-end Trainer + native FSDP2 with optim = 'muon_8bit' on two Gloo CPU ranks.

Verifies the full Trainer path (parallel_capabilities pre-check, native FSDP2 optimizer hooks,
8-bit DTensor momentum allocation, 1-process parity, and full / DCP checkpoint resume).
"""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load():
    # Real checkout modules without the GPU-gated package initializer (spawned CPU ranks).
    package_dir = ROOT / "unsloth"
    for name, directory in (
        ("unsloth", package_dir),
        ("unsloth.models", package_dir / "models"),
        ("unsloth.optimizers", package_dir / "optimizers"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    caps = importlib.import_module("unsloth.parallel_capabilities")
    muon = importlib.import_module("unsloth.optimizers.muon")
    native = importlib.import_module("unsloth.models.fsdp2_native")
    for mod in (caps, muon, native):
        assert Path(mod.__file__).resolve().is_relative_to(package_dir)
    return caps, muon, native


def _model(seed = 0, intermediate_size = 384):
    import transformers

    # hidden_size=256 gives 256-aligned rows on q/k/v/o/gate/up_proj (8-bit DTensor momentum),
    # while intermediate_size=384 keeps down_proj (256, 384) in full-precision momentum.
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 256,
        intermediate_size = intermediate_size,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 64,
    )
    torch.manual_seed(seed)
    return transformers.LlamaForCausalLM(config).to(torch.float32)


def _dataset():
    g = torch.Generator().manual_seed(42)
    rows = []
    for _ in range(16):
        ids = torch.randint(0, 64, (16,), generator = g)
        rows.append({"input_ids": ids, "labels": ids.clone()})
    return rows


def _full_weights(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }


def _make_args(
    muon,
    out_dir,
    mode,
    max_steps,
    save_steps = 0,
):
    import transformers

    common = dict(
        output_dir = out_dir,
        learning_rate = 1e-2,
        per_device_train_batch_size = 2,
        max_steps = max_steps,
        save_strategy = "steps" if save_steps else "no",
        save_steps = save_steps or 500,
        logging_steps = 100,
        report_to = "none",
        use_cpu = True,
        seed = 7,
        data_seed = 7,
        dataloader_drop_last = True,
    )
    if mode == "optim_args":
        return muon.build_training_args(
            transformers.TrainingArguments,
            optim = "muon",
            optim_args = "momentum_8bit=true",
            **common,
        )
    if mode == "prebuilt":
        return transformers.TrainingArguments(**common)
    return muon.build_training_args(transformers.TrainingArguments, optim = "muon_8bit", **common)


def _state_summary(
    model,
    inner_opt,
    sharded = True,
):
    from torch.distributed.tensor import DTensor

    q8, full, adamw = [], [], []
    for n, p in model.named_parameters():
        st = inner_opt.state.get(p, {})
        if "momentum_q" in st:
            if sharded:
                assert isinstance(st["momentum_q"], DTensor), n
                assert isinstance(st["momentum_absmax"], DTensor), n
            q8.append(n)
        elif "momentum_buffer" in st:
            full.append(n)
        elif "exp_avg" in st:
            adamw.append(n)
    return sorted(q8), sorted(full), sorted(adamw)


def _make_trainer_cls(transformers, deterministic = False):
    if not deterministic:
        return transformers.Trainer

    class _DeterministicTrainer(transformers.Trainer):
        def _get_train_sampler(self, train_dataset = None):
            ds = self.train_dataset if train_dataset is None else train_dataset
            return torch.utils.data.SequentialSampler(ds)

    return _DeterministicTrainer


def _worker(
    rank,
    world,
    port,
    out,
    mode,
    intermediate_size = 384,
    deterministic = False,
):
    try:
        os.environ.update(
            OMP_NUM_THREADS = "1",
            MKL_NUM_THREADS = "1",
            UNSLOTH_MUON_8BIT_MIN_NUMEL = "0",
            UNSLOTH_MUON_8BIT_SR = "0",
        )
        if world > 1:
            os.environ.update(
                MASTER_ADDR = "127.0.0.1",
                MASTER_PORT = str(port),
                RANK = str(rank),
                WORLD_SIZE = str(world),
                LOCAL_RANK = str(rank),
                LOCAL_WORLD_SIZE = str(world),
                UNSLOTH_FSDP2 = "1",
            )
            if mode == "dcp":
                os.environ["UNSLOTH_FSDP2_DCP_OPTIM"] = "1"
        torch.set_num_threads(1)
        import torch.distributed as dist
        import transformers

        caps, muon, native = _load()
        data = _dataset()
        run_dir = os.path.join(out, f"run_{mode}")
        trainer_cls = _make_trainer_cls(transformers, deterministic = deterministic)
        if world > 1:
            dist.init_process_group(
                "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
            )
            native.install_native_fsdp2_hooks()
            cfg = native.FSDP2Config(param_dtype = torch.float32, device = "cpu")

        def build_trainer(max_steps, save_steps = 0):
            model = _model(0, intermediate_size = intermediate_size)
            if world > 1:
                model = native.shard_model(model, cfg)
            args = _make_args(muon, run_dir, mode, max_steps, save_steps = save_steps)
            if mode == "prebuilt":
                opt = muon.UnslothMuon(
                    [p for p in model.parameters() if p.requires_grad],
                    lr = 1e-2,
                    momentum_8bit = True,
                    adamw_param_ids = muon.adamw_param_ids_for(model),
                )
                caps.refuse_shard_unaware_optimizer(opt, "fsdp2")
                return trainer_cls(
                    model = model, args = args, train_dataset = data, optimizers = (opt, None)
                )
            if world == 1:
                args.per_device_train_batch_size = 4
            else:
                caps.refuse_shard_unaware_optimizer(caps._optimizer_name(args), "fsdp2")
            return trainer_cls(model = model, args = args, train_dataset = data)

        trainer = build_trainer(max_steps = 4, save_steps = 2 if mode in ("full_ckpt", "dcp") else 0)
        trainer.train()
        inner = native._inner_optimizer(trainer.optimizer)
        assert isinstance(inner, muon.UnslothMuon), type(inner)
        assert inner.momentum_8bit is True
        q8, full, adamw = _state_summary(trainer.model, inner, sharded = world > 1)
        weights = _full_weights(trainer.model)

        resumed_weights = None
        if mode in ("full_ckpt", "dcp"):
            resumed = build_trainer(max_steps = 4, save_steps = 0)
            resumed.train(resume_from_checkpoint = os.path.join(run_dir, "checkpoint-2"))
            resumed_weights = _full_weights(resumed.model)

        if rank == 0:
            torch.save(
                {
                    "q8": q8,
                    "full": full,
                    "adamw": adamw,
                    "weights": weights,
                    "resumed_weights": resumed_weights,
                },
                os.path.join(out, f"{mode}.pt"),
            )
        if world > 1:
            dist.destroy_process_group()
    except BaseException:
        Path(out, f"{mode}_r{rank}.err").write_text(traceback.format_exc())
        raise


def _run(
    mode,
    world = 2,
    intermediate_size = 384,
    deterministic = False,
):
    sys.path.insert(0, str(ROOT))
    from tests._rendezvous_port import free_port

    port = free_port()
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(
                target = _worker,
                args = (r, world, port, tmp, mode, intermediate_size, deterministic),
            )
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(180)
        errs = [Path(tmp, f"{mode}_r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errs), "\n".join(
            e.read_text() for e in errs if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return torch.load(os.path.join(tmp, f"{mode}.pt"))


def _require_gloo_trainer():
    dist = pytest.importorskip("torch.distributed")
    fsdp = pytest.importorskip("torch.distributed.fsdp")
    pytest.importorskip("transformers")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo is not available")
    if not hasattr(fsdp, "fully_shard"):
        pytest.skip("torch has no FSDP2 fully_shard")


@pytest.mark.parametrize("mode", ["full_ckpt", "dcp", "optim_args", "prebuilt"])
def test_trainer_native_fsdp2_muon_8bit(mode):
    _require_gloo_trainer()

    res = _run(mode)
    # 2 layers x 6 256-aligned projections (q/k/v/o/gate/up) take 8-bit DTensor momentum;
    # 2 down_proj weights (256 x 384) keep full momentum; embed_tokens, lm_head, 5 norms use AdamW.
    assert len(res["q8"]) == 12, res["q8"]
    assert res["full"] == [
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ], res["full"]
    assert len(res["adamw"]) == 7, res["adamw"]

    if res["resumed_weights"] is not None:
        for name, expected in res["weights"].items():
            assert torch.equal(res["resumed_weights"][name], expected), name


def test_trainer_native_fsdp2_muon_8bit_matches_one_process():
    _require_gloo_trainer()
    # intermediate_size=256 makes every 2-D hidden weight 256-aligned so all 14 take 8-bit momentum
    # on both 1-process and 2-rank FSDP2.
    sharded = _run("aligned", world = 2, intermediate_size = 256, deterministic = True)
    ref = _run("aligned_ref", world = 1, intermediate_size = 256, deterministic = True)
    assert len(sharded["q8"]) == 14 and sharded["full"] == [], sharded["full"]
    assert len(ref["q8"]) == 14 and ref["full"] == [], ref["full"]
    assert sharded["q8"] == ref["q8"] and sharded["adamw"] == ref["adamw"]
    initial = {
        n: p.detach().clone() for n, p in _model(0, intermediate_size = 256).named_parameters()
    }
    for name, expected in ref["weights"].items():
        assert (sharded["weights"][name] - initial[name]).abs().max() > 1e-3, name
        # Cross-rank gradient reduction differs by ~1e-7, which can flip an occasional 8-bit code near
        # a bin boundary and shift isolated elements through Newton-Schulz (exact gradient parity is
        # checked in test_muon_fsdp2_8bit_gloo.py).
        diff = (sharded["weights"][name] - expected).abs()
        assert float(diff.mean()) < 5e-4, (name, float(diff.mean()))
        torch.testing.assert_close(sharded["weights"][name], expected, rtol = 0, atol = 5e-3)
