# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import (  # noqa: E402
    _Rows,
    _free_port,
    _import_checkout_unsloth,
    _save_checkpoint,
    _trainer_args,
)

_ADAM_EPS = 1e-4  # A large Adam eps keeps fp32 reduction-order noise tiny.
_ENV_KEYS = (
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_PARALLEL",
    "UNSLOTH_FSDP2",
    "UNSLOTH_FSDP2_BACKEND",
    "ACCELERATE_USE_FSDP",
)
OLMOE = "hf-internal-testing/tiny-random-OlmoeForCausalLM"
_STEPS, _SAVE_AT, _BATCH = 4, 2, 2
LAYOUTS = {
    "one": (1, {}),
    "tp2": (2, {"UNSLOTH_TP_SIZE": "2"}),
    "pp2": (2, {"UNSLOTH_PP_SIZE": "2"}),
    "ep2": (2, {"UNSLOTH_PARALLEL": "ep=2"}),
    "fsdp2": (2, {"UNSLOTH_FSDP2": "1"}),
    "dp2tp2": (4, {"UNSLOTH_PARALLEL": "dp=2,tp=2"}),
    "cp2tp2": (4, {"UNSLOTH_PARALLEL": "cp=2,tp=2"}),
}


def _bnb_8bit_everywhere():
    # bitsandbytes keeps 32-bit state below min_8bit_size, which every tiny LoRA factor is.
    import bitsandbytes as bnb
    for cls in (bnb.optim.AdamW, bnb.optim.AdamW8bit):
        init = cls.__init__

        def patched(
            self,
            *args,
            __init = init,
            **kwargs,
        ):
            kwargs["min_8bit_size"] = 0
            __init(self, *args, **kwargs)

        cls.__init__ = patched


def _case(
    rank,
    world,
    tmp,
    ckpt,
    family,
    out,
    resume_from = None,
    optim = "adamw_torch",
    aux = False,
    adapter_name = "default",
    modules_to_save = None,
    data_seed = 1,
    save_only_model = False,
    lora = None,
    full = False,
    best = None,
    lost = None,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from unsloth.models import portable_resume, tp_env
    from unsloth.models.fsdp2_native import _inner_optimizer as _inner
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)
    if optim == "adamw_8bit":
        _bnb_8bit_everywhere()
    calls = {"weights": 0, "optimizer": 0, "named": 0}
    for attr, key in (
        ("portable_load_weights", "weights"),
        ("portable_load_optimizer", "optimizer"),
        ("_load_named", "named"),
    ):
        fn = getattr(portable_resume, attr)

        def counted(
            *args,
            __fn = fn,
            __key = key,
            **kwargs,
        ):
            calls[__key] += 1
            return __fn(*args, **kwargs)

        setattr(portable_resume, attr, counted)

    parallel = os.environ.get("UNSLOTH_PARALLEL", "")
    base_trainer = transformers.Trainer
    if "cp=" in parallel:  # context parallel hooks into TRL's trainers only
        trl = pytest.importorskip("trl")
        base_trainer = trl.SFTTrainer

    class SequentialTrainer(base_trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    grads = {}

    class Grads(transformers.TrainerCallback):
        def on_pre_optimizer_step(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            if world == 1:
                grads[state.global_step + 1] = {
                    n: p.grad.detach().clone()
                    for n, p in model.named_parameters()
                    if p.requires_grad and p.grad is not None
                }

    if family == "olmoe":
        from test_tp_native_oracle import build
        def fresh():
            model = build(OLMOE, lora = False).train()
            config = LoraConfig(
                r = 4,
                lora_alpha = 8,
                target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
                target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
                init_lora_weights = False,
            )
            torch.manual_seed(1)
            return tp_env.tensor_parallel_env_peft(lambda m: get_peft_model(m, config))(model)

        vocab = 64
    else:
        load = tp_env.tensor_parallel_env_load(
            lambda name,
            load_in_4bit = True,
            full_finetuning = False: AutoModelForCausalLM.from_pretrained(
                name, torch_dtype = torch.float32, attn_implementation = "eager"
            )
        )

        def fresh():
            config = LoraConfig(
                r = 4,
                lora_alpha = 8,
                target_modules = "all-linear",
                init_lora_weights = False,
                modules_to_save = modules_to_save,
                **(lora or {}),
            )

            def peft(m):
                torch.manual_seed(1)
                m = get_peft_model(m, config, adapter_name = adapter_name)
                if aux:  # a frozen, inactive second adapter: PEFT saves it in <checkpoint>/aux
                    m.add_adapter("aux", config)
                    if resume_from is None:
                        with torch.no_grad():
                            for n, p in m.named_parameters():
                                if ".aux." in n:
                                    p.fill_(0.25)
                return m

            if full:
                return load(ckpt, load_in_4bit = False, full_finetuning = True)
            return tp_env.tensor_parallel_env_peft(peft)(load(ckpt, load_in_4bit = False))

        vocab = 1000
    g = torch.Generator().manual_seed(data_seed)
    data = _Rows(list(torch.randint(1, vocab, (_STEPS * _BATCH, 9), generator = g)))
    # Expert parallel and FSDP2 ranks read their own rows; tp / pp ranks read the same rows.
    data_parallel = "UNSLOTH_FSDP2" in os.environ or "ep=" in parallel or "dp=" in parallel
    bs = _BATCH // 2 if data_parallel else _BATCH
    extra, sft = {}, {}
    if "cp=" in parallel:
        import datasets

        ids = [row.tolist() for row in data.ids]
        data = datasets.Dataset.from_dict({"input_ids": ids, "labels": ids})
        from tokenizers import Tokenizer, models

        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_object = Tokenizer(models.WordLevel({"<s>": 0}, unk_token = "<s>")),
            pad_token = "<s>",
            eos_token = "<s>",
        )
        extra = {"data_collator": transformers.default_data_collator, "processing_class": tokenizer}
        sft = {"cls": trl.SFTConfig, "dataset_kwargs": {"skip_prepare_dataset": True}}
    args = _trainer_args(
        os.path.join(tmp, out),
        bs,
        **sft,
        optim = optim,
        max_steps = _STEPS,
        gradient_accumulation_steps = 1,
        adam_epsilon = _ADAM_EPS,
        save_strategy = "steps",
        save_steps = _SAVE_AT,
        save_only_model = save_only_model,
    )
    trainer = SequentialTrainer(
        model = fresh(), args = args, train_dataset = data, callbacks = [Grads()], **extra
    )
    if lost is not None and rank == 1:
        os.remove(lost)
    trainer.train(resume_from_checkpoint = resume_from)
    if best is not None:
        trainer.state.best_model_checkpoint = best
        trainer._load_best_model()
    final = os.path.join(tmp, out, "final")
    trainer.save_model(final)  # save_model is collective.
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    aux_state = {}
    if aux:
        import re

        from unsloth.models import pp_native

        stage = pp_native.pipeline_stage_of(trainer.model)
        for k, v in trainer.model.state_dict().items():
            layer = re.search(r"\.layers\.(\d+)\.", k)
            if ".aux." not in k or (
                stage is not None and not stage.start <= int(layer.group(1)) < stage.end
            ):
                continue  # another stage's layer (a stand-in here)
            aux_state[k] = v.detach().clone()
    return {
        "aux": aux_state,
        "steps": [h["step"] for h in logs],
        "losses": [h["loss"] for h in logs],
        "grad_norms": [h["grad_norm"] for h in logs],
        "grads": grads,
        "adapter": load_file(
            os.path.join(
                final,
                "" if adapter_name == "default" else adapter_name,
                "model.safetensors" if full else "adapter_model.safetensors",
            )
        ),
        "calls": calls,
        "optimizer": type(_inner(trainer.optimizer)).__module__
        + "."
        + type(_inner(trainer.optimizer)).__name__,
        "files": sorted(os.listdir(os.path.join(tmp, out, f"checkpoint-{_STEPS}"))),
    }


def _worker(rank, world, port, tmp, env, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    torch.set_num_threads(2)
    import faulthandler

    faulthandler.dump_traceback_later(570, exit = True)
    import torch.distributed as dist

    try:
        res = _case(rank, world, tmp, **kwargs)
    except Exception as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:2000] + traceback.format_exc()[-6000:]}
    torch.save(res, os.path.join(tmp, f"result_{kwargs['out']}_{rank}.pt"))
    if dist.is_initialized():
        dist.destroy_process_group()


def _run(tmp, layout, **kwargs):
    """`tmp` is kept between arms, since later arms read its checkpoints."""
    world, env = LAYOUTS[layout]
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, tmp, env, kwargs)) for r in range(world)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    codes = [p.exitcode for p in procs]
    for p in procs:
        if p.is_alive():
            p.kill()
    assert codes == [0] * world, f"rank exit codes {codes}"
    results = [
        torch.load(os.path.join(tmp, f"result_{kwargs['out']}_{r}.pt"), weights_only = False)
        for r in range(world)
    ]
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    for r in results:
        assert "error" not in r, r["error"]
    return results[0]


def _family_of(layouts):
    return "olmoe" if "ep2" in layouts else "llama"


@pytest.fixture(scope = "module")
def refs(tmp_path_factory):
    """Its checkpoint-2 is the one-process checkpoint."""
    cache = {}

    def get(family, optim = "adamw_torch"):
        if (family, optim) not in cache:
            tmp = str(tmp_path_factory.mktemp(f"{family}_{optim}"))
            if family == "olmoe":
                pytest.importorskip("transformers.models.olmoe")
                import transformers

                if int(transformers.__version__.split(".")[0]) < 5:
                    pytest.skip("expert parallel needs transformers 5 (fused expert stacks)")
                ckpt = None
            else:
                ckpt = _save_checkpoint(
                    "llama", os.path.join(tmp, "base"), {"num_hidden_layers": 4}
                )
            ref = _run(tmp, "one", ckpt = ckpt, family = family, out = "ref", optim = optim)
            cache[(family, optim)] = (tmp, ckpt, ref)
        return cache[(family, optim)]

    return get


def _close(
    got,
    want,
    what,
    rel = 1e-5,
    grads = True,
):
    assert got["steps"] == want["steps"] == [1, 2, 3, 4], (what, got["steps"])
    assert got["losses"][2:] == pytest.approx(want["losses"][2:], rel = rel), (
        what,
        got["losses"],
        want["losses"],
    )
    assert got["grad_norms"][2:] == pytest.approx(want["grad_norms"][2:], rel = 1e-4), (
        what,
        got["grad_norms"],
        want["grad_norms"],
    )
    if grads:
        step = _SAVE_AT + 1
        assert set(got["grads"][step]) == set(want["grads"][step]) and got["grads"][step], what
        for name, g in want["grads"][step].items():
            torch.testing.assert_close(
                got["grads"][step][name], g, rtol = 1e-4, atol = 1e-6, msg = f"{what} {name}"
            )
    assert set(got["adapter"]) == set(want["adapter"]) and want["adapter"], what
    for key, value in want["adapter"].items():
        torch.testing.assert_close(
            got["adapter"][key], value, rtol = 1e-4, atol = 1e-5, msg = f"{what} {key}"
        )


def _needs_pipelining(layouts):
    if any(layout in ("ep2", "fsdp2") for layout in layouts):
        import transformers
        if int(transformers.__version__.split(".")[0]) < 5:
            pytest.skip("transformers 4.x resumes with the checkpoint's per-device batch size")
    if "pp2" not in layouts:
        return
    import inspect

    try:
        from torch.distributed.pipelining import ScheduleGPipe
    except ImportError:
        pytest.skip("torch.distributed.pipelining")
    if "return_outputs" not in inspect.signature(ScheduleGPipe.step).parameters:
        pytest.skip("torch.distributed.pipelining with step(return_outputs) (torch >= 2.10)")


@pytest.mark.parametrize("saved", ["tp2", "pp2", "ep2", "fsdp2"])
def test_parallel_checkpoint_resumes_in_one_process(saved, refs):
    _needs_pipelining([saved])
    tmp, ckpt, ref = refs(_family_of([saved]))
    family = _family_of([saved])
    src = _run(tmp, saved, ckpt = ckpt, family = family, out = f"src_{saved}")
    assert "optimizer.pt" in src["files"], src["files"]
    got = _run(
        tmp,
        "one",
        ckpt = ckpt,
        family = family,
        out = f"to_one_{saved}",
        resume_from = os.path.join(tmp, f"src_{saved}", f"checkpoint-{_SAVE_AT}"),
    )
    assert got["calls"]["named"] == 1, got["calls"]
    _close(got, ref, f"{saved} -> one")


@pytest.mark.parametrize("target", ["tp2", "pp2", "ep2", "fsdp2"])
def test_one_process_checkpoint_resumes_in_parallel(target, refs):
    _needs_pipelining([target])
    family = _family_of([target])
    tmp, ckpt, ref = refs(family)
    got = _run(
        tmp,
        target,
        ckpt = ckpt,
        family = family,
        out = f"from_one_{target}",
        resume_from = os.path.join(tmp, "ref", f"checkpoint-{_SAVE_AT}"),
    )
    if target != "fsdp2":  # native FSDP2 reads a 1-GPU checkpoint with its own loader
        assert got["calls"]["weights"] == 1 and got["calls"]["optimizer"] == 1, got["calls"]
    _close(got, ref, f"one -> {target}", grads = False)


def test_tensor_parallel_checkpoint_resumes_under_pipeline_parallel(refs):
    _needs_pipelining(["pp2"])
    tmp, ckpt, ref = refs("llama")
    if not os.path.isdir(os.path.join(tmp, "src_tp2")):
        _run(tmp, "tp2", ckpt = ckpt, family = "llama", out = "src_tp2")
    got = _run(
        tmp,
        "pp2",
        ckpt = ckpt,
        family = "llama",
        out = "tp2_to_pp2",
        resume_from = os.path.join(tmp, "src_tp2", f"checkpoint-{_SAVE_AT}"),
    )
    assert got["calls"]["weights"] == 1 and got["calls"]["optimizer"] == 1, got["calls"]
    _close(got, ref, "tp2 -> pp2", grads = False)


@pytest.mark.parametrize("layout", ["tp2", "ep2"])
def test_same_layout_resume_keeps_the_rank_files(layout, refs):
    family = _family_of([layout])
    tmp, ckpt, _ = refs(family)
    src_dir = f"src_{layout}"
    if not os.path.isdir(os.path.join(tmp, src_dir)):
        _run(tmp, layout, ckpt = ckpt, family = family, out = src_dir)
    src = _run(tmp, layout, ckpt = ckpt, family = family, out = f"again_{layout}")
    got = _run(
        tmp,
        layout,
        ckpt = ckpt,
        family = family,
        out = f"same_{layout}",
        resume_from = os.path.join(tmp, src_dir, f"checkpoint-{_SAVE_AT}"),
    )
    assert got["calls"] == {"weights": 0, "optimizer": 0, "named": 0}, got["calls"]
    assert (
        got["losses"][2:] == src["losses"][2:] and got["grad_norms"][2:] == src["grad_norms"][2:]
    ), (got, src)
    for key, value in src["adapter"].items():
        assert torch.equal(got["adapter"][key], value), key


def _worst(got, want):
    return max(
        float((got[k] - v).abs().max() / v.abs().max().clamp_min(1e-12)) for k, v in want.items()
    )


def _without_optimizer(tmp, src, name):
    import shutil

    dst = os.path.join(tmp, name)
    shutil.copytree(src, dst)
    for name in ("optimizer.pt", "unsloth_tp"):
        path = os.path.join(dst, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    return dst


@pytest.mark.parametrize("later", ["one", "one_weights_only", "same_layout"])
@pytest.mark.parametrize("layout", ["tp2", "pp2", "ep2", "fsdp2"])
def test_rank_files_of_an_older_run_in_the_same_folder_are_not_resumed(
    layout, later, refs, monkeypatch
):
    """The older run saves first, a run on other rows saves the same folder again, then `layout` resumes it."""
    if layout == "fsdp2":
        if later != "one":
            pytest.skip("the sharded optimizer has no weights to compare with")
        monkeypatch.setenv("UNSLOTH_FSDP2_DCP_OPTIM", "1")
    _needs_pipelining([layout])
    family = _family_of([layout])
    tmp, ckpt, ref = refs(family)
    run = dict(ckpt = ckpt, family = family)
    if not os.path.isdir(os.path.join(tmp, "other")):
        run["whole"] = _run(tmp, "one", out = "other", data_seed = 7, **run)
        torch.save(run.pop("whole"), os.path.join(tmp, "other.pt"))
    want = torch.load(os.path.join(tmp, "other.pt"), weights_only = False)
    out = f"reused_{layout}_{later}"
    folder = os.path.join(tmp, out, f"checkpoint-{_SAVE_AT}")
    _run(tmp, layout, out = out, **run)
    ranks = {"ep2": "unsloth_ep", "fsdp2": "optimizer_dcp"}.get(layout, "unsloth_tp")
    assert os.path.isdir(os.path.join(folder, ranks)), os.listdir(folder)
    _run(
        tmp,
        layout if later == "same_layout" else "one",
        out = out,
        data_seed = 7,
        save_only_model = later == "one_weights_only",
        **run,
    )
    assert os.path.isdir(os.path.join(folder, ranks)), os.listdir(folder)
    if later == "one":  # the later run's files are also what one GPU resumes and what "best" means
        alone = _run(tmp, "one", out = f"{out}_one", data_seed = 7, resume_from = folder, **run)
        _close(alone, want, f"one over {layout}")
        best = _run(tmp, layout, out = f"{out}_best", resume_from = folder, best = folder, **run)
        from safetensors.torch import load_file

        for key, value in load_file(os.path.join(folder, "adapter_model.safetensors")).items():
            assert torch.equal(best["adapter"][key], value), key
    got = _run(tmp, layout, out = f"{out}_resumed", data_seed = 7, resume_from = folder, **run)
    if (
        later == "one_weights_only"
    ):  # the folder has no newer optimizer; its weights are the later run's
        assert got["calls"]["weights"] == 1, got["calls"]
        assert got["losses"][2] == pytest.approx(want["losses"][2], rel = 1e-5)
        return
    if layout != "fsdp2":
        assert got["calls"]["weights"] == (0 if later == "same_layout" else 1), got["calls"]
    _close(got, want, f"{layout} over {later}", grads = False)
    assert got["losses"][2] != pytest.approx(ref["losses"][2], rel = 1e-5)


_ONE_RUN = {
    "pp2": ("pp2", "llama", {}),
    "dp2tp2": ("dp2tp2", "llama", {}),
    "cp2tp2": ("cp2tp2", "llama", {}),
    "dora": ("tp2", "llama", {"lora": {"use_dora": True}}),
    "rslora_head": ("tp2", "llama", {"lora": {"use_rslora": True}, "modules_to_save": ["lm_head"]}),
    "bf16_files": ("tp2", "llama", {}),
    "full": ("tp2", "llama", {"full": True}),
    "full_bf16_files": ("tp2", "llama", {"full": True}),
    "experts": ("tp2", "olmoe", {}),
    "experts_only": ("ep2", "olmoe", {"lora": {"target_modules": []}}),
}


@pytest.mark.parametrize("case", sorted(_ONE_RUN))
def test_a_checkpoint_of_one_run_resumes_from_its_rank_files(case, refs):
    layout, family, options = _ONE_RUN[case]
    _needs_pipelining([layout])
    tmp, ckpt, _ = refs(family)
    run = dict(ckpt = ckpt, family = family, **options)
    want = _run(tmp, layout, out = f"one_run_{case}", **run)
    folder = os.path.join(tmp, f"one_run_{case}", f"checkpoint-{_SAVE_AT}")
    if case.endswith("bf16_files"):
        from safetensors.torch import load_file, save_file

        name = "model.safetensors" if "full" in options else "adapter_model.safetensors"
        path = os.path.join(folder, name)
        files = {k: v.to(torch.bfloat16) for k, v in load_file(path).items()}
        save_file(files, path, metadata = {"format": "pt"})
    got = _run(tmp, layout, out = f"one_run_{case}_resumed", resume_from = folder, **run)
    assert got["calls"] == {"weights": 0, "optimizer": 0, "named": 0}, got["calls"]
    assert got["losses"][2:] == want["losses"][2:], (got["losses"], want["losses"])
    for key, value in want["adapter"].items():
        assert torch.equal(got["adapter"][key], value), key


@pytest.mark.parametrize("layout", ["tp2", "ep2"])
def test_a_rank_without_its_file_and_a_rank_that_compares_agree(layout, refs):
    """MoE expert LoRA: reading the folder's adapter must not vote while the other rank is already voting."""
    _needs_pipelining([layout])
    tmp, ckpt, ref = refs("olmoe")
    run = dict(ckpt = ckpt, family = "olmoe")
    _run(tmp, layout, out = f"lost_{layout}", **run)
    folder = os.path.join(tmp, f"lost_{layout}", f"checkpoint-{_SAVE_AT}")
    lost = os.path.join(folder, "unsloth_" + layout[:2], "rank00001.pt")
    got = _run(tmp, layout, out = f"lost_{layout}_resumed", resume_from = folder, lost = lost, **run)
    assert got["calls"]["weights"] == 1 and got["calls"]["optimizer"] == 1, got["calls"]
    _close(got, ref, f"{layout} without rank 1's file", grads = False)


def test_eight_bit_resume_between_tensor_parallel_and_one_process(refs):
    pytest.importorskip("bitsandbytes")
    tmp, ckpt, ref = refs("llama", "adamw_8bit")
    if not ref["optimizer"].startswith("bitsandbytes"):
        pytest.skip(f"bitsandbytes cannot step CPU tensors here ({ref['optimizer']})")
    kw = dict(ckpt = ckpt, family = "llama", optim = "adamw_8bit")
    src = _run(tmp, "tp2", out = "src_tp2_8bit", **kw)
    saved = os.path.join(tmp, "src_tp2_8bit", f"checkpoint-{_SAVE_AT}")
    to_one = _run(tmp, "one", out = "to_one_8bit", resume_from = saved, **kw)
    from_one = _run(
        tmp,
        "tp2",
        out = "from_one_8bit",
        resume_from = os.path.join(tmp, "ref", f"checkpoint-{_SAVE_AT}"),
        **kw,
    )
    fresh = _run(
        tmp,
        "one",
        out = "fresh_8bit",
        resume_from = _without_optimizer(tmp, saved, "no_optimizer"),
        **kw,
    )
    assert to_one["calls"]["named"] == 1 and from_one["calls"]["optimizer"] == 1, (
        to_one["calls"],
        from_one["calls"],
    )
    assert to_one["optimizer"].startswith("bitsandbytes") and from_one["optimizer"].startswith(
        "bitsandbytes"
    )
    # 8-bit blocks follow each shard, so tp 2 differs from one process even uninterrupted.
    floor = _worst(src["adapter"], ref["adapter"])
    worst = {
        arm: _worst(r["adapter"], ref["adapter"])
        for arm, r in (("to_one", to_one), ("from_one", from_one), ("fresh", fresh))
    }
    print(f"8-bit: tp2 vs one uninterrupted {floor:.3e}, resumed vs one {worst}")
    for arm in ("to_one", "from_one"):
        assert worst[arm] <= 2 * floor + 1e-4, (arm, worst, floor)
        assert worst[arm] < worst["fresh"] / 2, (arm, worst)


def test_frozen_saved_tensors_are_restored_on_another_layout(tmp_path):
    """This runs under pp 2 because tensor parallel takes one adapter."""
    _needs_pipelining(["pp2"])
    tmp = str(tmp_path)
    ckpt = _save_checkpoint("llama", os.path.join(tmp, "base"), {"num_hidden_layers": 4})
    src = _run(tmp, "one", ckpt = ckpt, family = "llama", out = "aux_src", aux = True)
    got = _run(
        tmp,
        "pp2",
        ckpt = ckpt,
        family = "llama",
        out = "aux_pp2",
        aux = True,
        resume_from = os.path.join(tmp, "aux_src", f"checkpoint-{_SAVE_AT}"),
    )
    assert got["aux"] and set(got["aux"]) <= set(src["aux"]), sorted(
        set(got["aux"]) - set(src["aux"])
    )[:4]
    for key, value in got["aux"].items():
        assert float(src["aux"][key].abs().max()) == 0.25, key
        torch.testing.assert_close(value, src["aux"][key], msg = key)


def test_named_adapter_checkpoint_resumes_under_tensor_parallel(tmp_path):
    tmp = str(tmp_path)
    ckpt = _save_checkpoint("llama", os.path.join(tmp, "base"), {"num_hidden_layers": 4})
    kw = dict(ckpt = ckpt, family = "llama", adapter_name = "main")
    src = _run(tmp, "one", out = "named_src", **kw)
    got = _run(
        tmp,
        "tp2",
        out = "named_tp2",
        resume_from = os.path.join(tmp, "named_src", f"checkpoint-{_SAVE_AT}"),
        **kw,
    )
    assert got["calls"]["weights"] == 1 and got["calls"]["optimizer"] == 1, got["calls"]
    _close(got, src, "one -> tp2, adapter 'main'", grads = False)


def _portable_module():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
    from unsloth_models_loader import load_models_module
    return load_models_module("portable_resume")


def test_positional_state_keeps_the_optimizer_parameter_order():
    """A 1-GPU int-keyed optimizer state maps by the optimizer's parameter order, not module order."""
    portable = _portable_module()
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias = False), torch.nn.Linear(2, 2, bias = False)
    )
    first, second = model[0].weight, model[1].weight
    optimizer = torch.optim.AdamW([second, first], lr = 1e-2)
    first.grad, second.grad = torch.ones(2, 2), torch.full((2, 2), 3.0)
    optimizer.step()
    named = portable.as_named_state(model, optimizer, optimizer.state_dict())
    assert named["param_groups"][0]["params"] == ["1.weight", "0.weight"], named["param_groups"]
    assert torch.equal(named["state"]["0.weight"]["exp_avg"], optimizer.state[first]["exp_avg"])
    assert torch.equal(named["state"]["1.weight"]["exp_avg"], optimizer.state[second]["exp_avg"])


def test_one_process_checkpoint_with_modules_to_save_resumes_under_tensor_parallel(tmp_path):
    tmp = str(tmp_path)
    ckpt = _save_checkpoint("llama", os.path.join(tmp, "base"), {"num_hidden_layers": 4})
    kw = dict(ckpt = ckpt, family = "llama", modules_to_save = ["lm_head"])
    src = _run(tmp, "one", out = "mts_src", **kw)
    got = _run(
        tmp,
        "tp2",
        out = "mts_tp2",
        resume_from = os.path.join(tmp, "mts_src", f"checkpoint-{_SAVE_AT}"),
        **kw,
    )
    tp_ref = _run(tmp, "tp2", out = "mts_tp2_ref", **kw)

    assert got["calls"]["weights"] == 1 and got["calls"]["optimizer"] == 1, got["calls"]
    # tp 2's own lm_head gradient spread exceeds the shared tolerance, so compare with uninterrupted tp 2.
    assert got["losses"][2:] == pytest.approx(src["losses"][2:], rel = 1e-5), (
        got["losses"],
        src["losses"],
    )
    _close(got, tp_ref, "one -> tp2, modules_to_save", grads = False)


def _case_save_gate(
    rank,
    world,
    tmp,
    full,
    max_gb,
    rank_r = 4,
    overrides = None,
    repeats = 0,
    check_walks = False,
):
    import time
    import types

    from test_tp_native_oracle import LLAMA, build, tpn
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import portable_resume

    if max_gb is not None:
        os.environ["UNSLOTH_PORTABLE_RESUME_MAX_GB"] = str(max_gb)
    gathers = [0]
    full_value = portable_resume._full_value

    def counted(*args, **kwargs):
        gathers[0] += 1
        return full_value(*args, **kwargs)

    portable_resume._full_value = counted
    walks = [0]
    param_layouts = tpn._param_layouts

    def walked(*args, **kwargs):
        walks[0] += 1
        return param_layouts(*args, **kwargs)

    tpn._param_layouts = walked
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    model = build(LLAMA, overrides, lora = not full, r = rank_r, lora_alpha = 2 * rank_r).train()
    if full:
        for p in model.parameters():
            p.requires_grad_(True)
    tpn.apply_tensor_parallel(model, mesh)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr = 1e-3)
    ids = torch.randint(0, 64, (2, 8), generator = torch.Generator().manual_seed(0))
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    optimizer.step()
    trainer = types.SimpleNamespace(
        model = model,
        optimizer = optimizer,
        lr_scheduler = None,
        args = types.SimpleNamespace(should_save = rank == 0),
    )
    directory = os.path.join(tmp, f"ckpt_{int(full)}_{rank_r}")
    tpn._tp_save_optimizer_and_scheduler(trainer, directory)
    out = {
        "gathers": gathers[0],
        "written": os.path.isfile(os.path.join(directory, "optimizer.pt")),
        "trainable": sum(p.numel() for p in params),
        "walks": walks[0],
    }
    if check_walks:
        import torch.distributed as dist

        dist.barrier()
        walks[0] = 0
        portable_resume._slice_maps(model)
        out["map_walks"] = walks[0]
        written = torch.load(os.path.join(directory, "optimizer.pt"), weights_only = False)["state"]
        out["differ"] = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                for key in ("exp_avg", "exp_avg_sq"):
                    ref = full_value(model, p, optimizer.state[p][key]).cpu()
                    if not torch.equal(ref, written[n][key]):
                        out["differ"].append((n, key))
    if repeats:
        import torch.distributed as dist
        for env in ("0", "1"):
            os.environ["UNSLOTH_PORTABLE_RESUME"] = env
            times = []
            for _ in range(repeats):
                dist.barrier()
                start = time.perf_counter()
                tpn._tp_save_optimizer_and_scheduler(trainer, directory)
                times.append(1000 * (time.perf_counter() - start))
            out[f"ms_{env}"] = sorted(times)
        out["portable_mb"] = os.path.getsize(os.path.join(directory, "optimizer.pt")) / 2**20
    return out


def _gate_worker(rank, world, port, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(world)
    )
    for key in _ENV_KEYS + ("UNSLOTH_PORTABLE_RESUME", "UNSLOTH_PORTABLE_RESUME_MAX_GB"):
        os.environ.pop(key, None)
    torch.set_num_threads(2)
    import torch.distributed as dist

    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        res = _case_save_gate(rank, world, tmp, **kwargs)
    except Exception as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:2000] + traceback.format_exc()[-6000:]}
    torch.save(res, os.path.join(tmp, f"gate_{rank}.pt"))
    dist.destroy_process_group()


def _run_gate(tmp, **kwargs):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    procs = [ctx.Process(target = _gate_worker, args = (r, 2, port, tmp, kwargs)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(600)
    assert [p.exitcode for p in procs] == [0, 0]
    results = [torch.load(os.path.join(tmp, f"gate_{r}.pt"), weights_only = False) for r in range(2)]
    for r in results:
        assert "error" not in r, r["error"]
    return results


@pytest.mark.parametrize("full", [False, True], ids = ["lora", "full_finetuning"])
def test_portable_optimizer_is_skipped_for_full_finetuning(full, tmp_path):
    """max_gb 2**-20 is a 1 KiB budget."""
    for rank, r in enumerate(_run_gate(str(tmp_path), full = full, max_gb = 2**-20)):
        if full:
            assert r["gathers"] == 0 and not r["written"], (rank, r)
        else:
            assert r["gathers"] > 0 and r["written"], (rank, r)


def test_portable_resume_walks_the_modules_once_per_call(tmp_path):
    for rank, r in enumerate(_run_gate(str(tmp_path), full = False, max_gb = None, check_walks = True)):
        assert r["written"] and r["gathers"] > 2, (rank, r)
        assert r["walks"] == 1 and r["map_walks"] == 1, (rank, r)
        assert r["differ"] == [], (rank, r)
