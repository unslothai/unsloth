# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ep=N,pp=2 (gloo, CPU): a stage's ranks split its layers' routed experts; results match one
process. With dp=2,pp=2 every rank holds all experts of its stage.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _same_adapter  # noqa: E402
from _rendezvous_port import free_port  # noqa: E402
from pp_gloo_train import moe_layer_modes, ran_compiled  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(
        sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS"
    ),
]

_PROBE = r"""
import json, os, sys
from pathlib import Path

out, root, name, accumulate, resume, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
fixture = sys.argv[7]
import unsloth
from unsloth import FastModel
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import trl
from datasets import Dataset
from transformers import TrainerCallback

rank = int(os.environ.get("RANK", "0"))
model, tok = FastModel.from_pretrained(
    str(out / fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = "qlora" in mode,
    use_gradient_checkpointing = "gc" in mode, local_files_only = True,
)
model = FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = "gc" in mode,
    target_modules = ["q_proj", "v_proj"] + ([] if "attention" in mode else ["gate_proj", "up_proj", "down_proj"]),
)
if "tower" in mode and resume == "-":  # as after a run on images; a resumed run may only read it from the checkpoint
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "vision" in n and "lora_B" in n:
                p.fill_(0.25)
if "block" in mode:  # aot_eager stands in for inductor, which needs a GPU
    from unsloth.models import _block_compile as bc
    compile_, available = torch.compile, torch.cuda.is_available
    bc.torch.cuda.is_available = lambda: True
    bc.torch.compile = lambda fn, options = None, **kw: compile_(fn, **{**kw, "backend": "aot_eager"})
    assert bc.patch_block_compile(model)
    bc.torch.cuda.is_available, bc.torch.compile = available, compile_
seen, frozen = {}, {}


class Look(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == args.max_steps - 1:
            for n, p in model.named_parameters():
                if hasattr(p, "_unsloth_ep"):
                    (seen if p.requires_grad else frozen)[n] = list(p.shape)


rows = [dict(input_ids = [1] + [(7 * i + (3 + i % 5) * j) % 120 + 4 for j in range(11)]) for i in range(48)]
trainer = trl.SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), callbacks = [Look()],
    args = trl.SFTConfig(
        output_dir = str(out / name), use_cpu = True, bf16 = False, fp16 = False, optim = "adamw_torch", max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = accumulate, max_length = 64,
        dataset_num_proc = 1, learning_rate = 1e-2 if fixture == "qwen3_moe" else 1e-3, report_to = "none", logging_steps = 1, disable_tqdm = True,
        adam_epsilon = 1e-8 if fixture == "qwen3_moe" else 1e-4,  # 1e-8 blows rounding of near-zero gradients up to full steps
        save_strategy = "no" if resume != "-" else "steps", save_steps = 2, seed = 425,
        **(dict(router_aux_loss_coef = None if fixture == "gemma4" else 0.05) if hasattr(trl.SFTConfig, "router_aux_loss_coef") else {}),
    ),
)
if "f32" in mode:  # 4-bit weights, float32 arithmetic: bfloat16 rounds each layout's order of the experts differently
    uses = [m for m in list(sys.modules.values()) if callable(getattr(m, "moe_compute_dtype", None))]
    assert uses
    for m in uses:
        m.moe_compute_dtype = lambda *a, **k: torch.float32
trainer.train(resume_from_checkpoint = None if resume == "-" else resume)
trainer.save_model(str(out / f"{name}_adapter"))
from unsloth.models import ep_native
from unsloth.models._block_compile import get_block_compile_stats
stage = trainer.__dict__.get("_unsloth_pipeline_parallel")
(out / f"{name}.{rank}.json").write_text(json.dumps(dict(
    loss = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h],
    norm = [float(h["grad_norm"]) for h in trainer.state.log_history if "loss" in h],
    compiled = get_block_compile_stats(), kept = ep_native.EP_KEPT_STATS, experts = seen, frozen = frozen, stages = getattr(stage, "num_stages", 1), aux = bool(getattr(trainer, "aux_loss_enabled", False)),
    layers = sorted({n.split(".layers.")[1].split(".")[0] for n in seen}),
)))
if torch.distributed.is_initialized():
    torch.distributed.barrier()  # rank 0 hosts the store the other ranks still read after a save
    torch.distributed.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)  # a gloo thread that outlives its group aborts a normal exit: "terminate called without an active exception"
"""


def _qwen3_moe(path, dense = ()):
    import torch
    import transformers

    torch.manual_seed(190)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 256,  # whole 4-bit blocks per expert
        num_hidden_layers = 4,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = list(dense),
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(path)


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("tokenizers")
    out = tmp_path_factory.mktemp("ep_x_pp")
    _qwen3_moe(out / "qwen3_moe")
    _tokenizer(out / "qwen3_moe", 128)
    (out / "probe.py").write_text(_PROBE)
    return out


def _needs_fused_experts():
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("fused expert stacks (transformers >= 5)")


def _router_loss():
    """An older TRL trains without it."""
    import trl
    return hasattr(trl.SFTConfig, "router_aux_loss_coef")


def _wrapper_fixture(out, family):
    _needs_fused_experts()
    if (out / family / "config.json").exists():
        return
    import torch
    import transformers

    torch.manual_seed(191)
    if family == "gemma4":
        if not hasattr(transformers, "Gemma4Config"):
            pytest.skip("Gemma 4 needs a newer transformers")
        text = transformers.Gemma4TextConfig(
            vocab_size = 512,
            hidden_size = 64,
            intermediate_size = 96,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            enable_moe_block = True,
            num_experts = 4,
            top_k_experts = 2,
            moe_intermediate_size = 256,
            layer_types = ["sliding_attention", "full_attention"] * 2,
            sliding_window = 16,
            hidden_size_per_layer_input = 0,
            num_kv_shared_layers = 0,
            pad_token_id = 0,
            bos_token_id = 1,
            eos_token_id = 2,
        )
        vision = dict(
            hidden_size = 32,
            intermediate_size = 48,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 16,
        )
        config = transformers.Gemma4Config(
            text_config = text.to_dict(),
            vision_config = vision,
            audio_config = None,
            image_token_id = 508,
            video_token_id = 509,
            boi_token_id = 510,
            eoi_token_id = 511,
        )
        model = transformers.Gemma4ForConditionalGeneration(config)
    else:
        import test_pp_mm_moe_aux_gloo as wrappers
        text = wrappers.TEXT
        try:
            wrappers.TEXT = dict(text, vocab_size = 512, moe_intermediate_size = 256)
            model = wrappers.build(family, aux = False, coef = 0.05)
        finally:
            wrappers.TEXT = text
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("gate.weight", "router.weight", "router.proj.weight")):
                p.normal_(0.0, 0.5)  # routes to every expert
    model.save_pretrained(out / family)
    _tokenizer(out / family, 512)


def _tokenizer(path, size):
    import tokenizers
    import transformers

    words = {f"t{i}": i for i in range(size)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "t3"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        unk_token = "t3",
        pad_token = "t0",
        eos_token = "t2",
        bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(path)


def _run(
    out,
    name,
    world,
    layout = None,
    accumulate = 1,
    resume = "-",
    mode = "plain",
    family = "qwen3_moe",
):
    """A run of this name is reused."""
    if not (out / f"{name}.0.json").exists():
        args = [name, str(accumulate), str(resume), mode, family]
        codes, text = _launch(out, name, world, layout, args)
        if any(codes) and "EADDRINUSE" in text:  # another process took the free port first
            codes, text = _launch(out, name, world, layout, args)
        assert not any(codes), text
    return [json.loads((out / f"{name}.{rank}.json").read_text()) for rank in range(world)]


def _launch(out, name, world, layout, args):
    """(exit codes, end of the logs); the first failure ends the others."""
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_CPU_LOAD_IN_4BIT = "1",
        HF_HUB_OFFLINE = "1",
        OMP_NUM_THREADS = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(out / f"cc_{name}"),
    )
    if "keep" in args[3]:
        env["UNSLOTH_EP_KEEP_ROWS"] = "1"
    if layout:
        env["UNSLOTH_PARALLEL"] = layout
    if "block" in args[3]:
        env["UNSLOTH_BLOCK_COMPILE"] = "1"  # too few steps to compile by default
    if world > 1:
        env.update(
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
        )
    logs = [open(out / f"{name}.{rank}.log", "w+") for rank in range(world)]
    procs = [
        subprocess.Popen(
            [sys.executable, "probe.py", str(out), str(_ROOT), *args],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)) if world > 1 else env,
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
            cwd = out,
        )
        for rank in range(world)
    ]
    deadline = time.monotonic() + 900
    try:
        while time.monotonic() < deadline:
            codes = [p.poll() for p in procs]
            if None not in codes or any(codes):
                break
            time.sleep(0.2)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        text = ""
        for log in logs:
            log.seek(0)
            text += log.read()[-3000:]
            log.close()
    return [p.returncode for p in procs], text


@pytest.mark.parametrize(
    "mode, layout, world",
    [
        ("plain", "ep=2,pp=2", 4),
        ("gc", "ep=2,pp=2", 4),
        ("attention", "ep=2,pp=2", 4),
        ("qlora", "ep=2,pp=2", 4),
        ("plain", "dp=2,pp=2", 4),
        ("qlora", "dp=2,pp=2", 4),
        ("attention", "dp=2,pp=2", 4),
        ("plain", "ep=2,dp=4,pp=2", 8),
    ],
    ids = [
        "ep2_pp2",
        "ep2_pp2-checkpointing",
        "ep2_pp2-attention",
        "ep2_pp2-4bit",
        "dp2_pp2",
        "dp2_pp2-4bit",
        "dp2_pp2-attention",
        "ep2_dp4_pp2",
    ],
)
def test_matches_one_process(work, mode, layout, world):
    if mode == "qlora":
        pytest.importorskip("bitsandbytes")
    dp = world // 2
    one = _run(work, f"one{dp}-{mode}", 1, accumulate = dp, mode = mode)[0]
    assert one["aux"] == _router_loss()
    for on in moe_layer_modes() if world == 4 else (False,):
        _check_against_one(work, one, mode, layout, world, on)


def _check_against_one(work, one, mode, layout, world, compiled):
    dp, name = world // 2, f"{layout}-{mode}" + "-block" * compiled
    ranks = _run(work, name, world, layout, mode = mode + "-block" * compiled)
    ran_compiled(ranks, compiled)
    assert all(r["stages"] == 2 and r["aux"] == one["aux"] for r in ranks)
    if "ep=" in layout and mode == "attention":
        assert all(any(".experts." in n for n in r["frozen"]) for r in ranks)
    elif "ep=" in layout:
        # Stages are the outer axis: ranks 0 .. dp - 1 hold the first two layers.
        assert [r["layers"] for r in ranks] == [["0", "1"]] * dp + [["2", "3"]] * dp
    else:
        assert not any(r["experts"] for r in ranks)
    # A rank's half of the 4-bit experts dequantizes in another order.
    tolerance = 2e-3 if mode == "qlora" else 2e-4
    for r in ranks:
        assert r["loss"] == pytest.approx(one["loss"], abs = tolerance)
        assert r["norm"] == pytest.approx(
            one["norm"], rel = 20 * tolerance if mode == "qlora" else 1e-3
        )
    if mode != "qlora":
        _same_adapter(work, f"one{dp}-{mode}", name)


@pytest.mark.parametrize("layout", ["ep=2,pp=2", "dp=2,pp=2"], ids = ["ep2_pp2", "dp2_pp2"])
@pytest.mark.parametrize(
    "mode", ["gc", "qlora-gc-f32", "attention-gc"], ids = ["experts", "4bit", "attention"]
)
@pytest.mark.parametrize("family", ["gemma4", "qwen4_exp", "qwen4_moe"])
def test_multimodal_families_match_one_process(work, family, mode, layout):
    if "qlora" in mode:
        pytest.importorskip("bitsandbytes")
    _wrapper_fixture(work, family)
    kwargs = dict(mode = mode, family = family)
    if "qlora" in mode:
        # One CPU process keeps stacked experts in 16-bit: compare with ep alone.
        reference = f"{family}-ep-{mode}"
        one = _run(work, reference, 2, "ep=2", **kwargs)[0]
    else:
        reference = f"{family}-one-{mode}"
        one = _run(work, reference, 1, accumulate = 2, **kwargs)[0]
    for on in moe_layer_modes():
        name = f"{family}-{layout}-{mode}" + "-block" * on
        ranks = _run(work, name, 4, layout, family = family, mode = mode + "-block" * on)
        ran_compiled(ranks, on)
        _check_family(work, one, ranks, family, layout, reference, name)


def _check_family(work, one, ranks, family, layout, reference, name):
    assert all(
        r["stages"] == 2 and bool(r["experts"] or r["frozen"]) == ("ep=" in layout) for r in ranks
    )
    for r in ranks:
        assert r["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        # One process against itself with its weights moved by 1e-7: up to 15% in Gemma 4's last two norms.
        late = 2e-2 if family == "gemma4" else 3e-3
        assert r["norm"][:2] == pytest.approx(one["norm"][:2], rel = 3e-3)
        assert r["norm"][2:] == pytest.approx(one["norm"][2:], rel = late)
    # Halving one lora_A gradient can move the norms by only 0.005%, but the adapter by 7e-5 (5e-6 without it).
    _same_adapter(work, reference, name, 5e-5)


@pytest.mark.parametrize(
    "name, world, layout, accumulate",
    [
        ("same", 4, "ep=2,pp=2", 1),
        ("replicas", 4, "dp=2,pp=2", 1),
        ("ep_only", 2, "ep=2", 1),
        ("one", 1, None, 2),
    ],
    ids = ["same", "dp2_pp2", "ep2", "one_process"],
)
def test_checkpoint_resumes_on_other_layouts(work, name, world, layout, accumulate):
    one = _run(work, "one2-plain", 1, accumulate = 2)[0]
    _run(work, "ep=2,pp=2-plain", 4, "ep=2,pp=2")
    saved = work / "ep=2,pp=2-plain" / "checkpoint-2"
    resumed = _run(work, f"resumed-{name}", world, layout, accumulate, resume = saved)[0]
    assert resumed["loss"][-2:] == pytest.approx(one["loss"][-2:], abs = 2e-4)
    _same_adapter(work, "one2-plain", f"resumed-{name}")


def test_rows_kept_for_the_recompute_change_nothing(work):
    kept_rows_change_nothing(work, "ep=2,pp=2", "qwen3_moe")


def kept_rows_change_nothing(work, layout, family):
    """Every kept row is used; losses and adapter as without it."""
    _needs_fused_experts()
    sent = _run(work, f"{layout}-gc", 4, layout, mode = "gc", family = family)
    kept = _run(work, f"{layout}-gc-keep", 4, layout, mode = "gc-keep", family = family)
    for a, b in zip(kept, sent):
        assert b["kept"] == {"kept": 0, "reused": 0}
        assert a["kept"]["kept"] == a["kept"]["reused"] > 0, a["kept"]
        assert a["loss"] == b["loss"] and a["norm"] == b["norm"]
    _same_adapter(work, f"{layout}-gc", f"{layout}-gc-keep", 1e-7)


def test_vision_tower_adapter_survives_resume_both_ways(work):
    """Text-only training: the tower's LoRA is in the checkpoint of either layout and in the adapter saved after it."""
    from safetensors.torch import load_file

    _wrapper_fixture(work, "gemma4")
    kwargs = dict(mode = "tower", family = "gemma4")
    layouts = {"one": (1, None, 2), "both": (4, "ep=2,pp=2", 1)}
    runs = [("one", None), ("both", None), ("one", "both"), ("both", "one"), ("both", "both")]
    for here, source in runs:
        world, layout, accumulate = layouts[here]
        name = f"tower-{here}" + (f"-from-{source}" if source else "")
        saved = work / f"tower-{source}" / "checkpoint-2" if source else "-"
        ranks = _run(work, name, world, layout, accumulate, resume = saved, **kwargs)
        one = _run(work, "tower-one", 1, None, 2, **kwargs)[0]
        assert all(r["loss"][-2:] == pytest.approx(one["loss"][-2:], abs = 2e-4) for r in ranks), name
        _same_adapter(work, "tower-one", name)
        adapter = load_file(work / f"{name}_adapter" / "adapter_model.safetensors")
        tower = [v for k, v in adapter.items() if "vision" in k and "lora_B" in k]
        assert tower and all(bool((v == 0.25).all()) for v in tower), name


@pytest.mark.parametrize(
    "spec, world, match",
    [
        ("ep=2,pp=2,cp=2", "8", "both pp=2 and cp=2"),
        ("ep=2,pp=2,fsdp=1", "4", "both pp=2 and fsdp=1"),
        ("ep=2,pp=2,tp=2", "8", "both tp=2 and pp=2"),
        ("ep=4,pp=2", "4", "must divide the number of ranks"),
        ("ep=2,pp=3", "4", "must divide the number of ranks"),
    ],
)
def test_refused_at_launch(spec, world, match):
    from unsloth import parallel_env as pe
    with pytest.raises(ValueError, match = match):
        pe.translate(pe.parse_parallel_spec(spec), {"WORLD_SIZE": world})


def test_an_optimizer_that_holds_the_experts_is_refused(monkeypatch, tmp_path):
    """The split replaces the experts' parameters: such an optimizer would never train them."""
    import torch
    import transformers

    from unsloth.models import _utils, pp_env, tp_env

    for name, value in dict(WORLD_SIZE = "4", UNSLOTH_EP_SIZE = "2", UNSLOTH_PP_SIZE = "2").items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tp_env, "_LAYOUT", tp_env._UNSET)
    monkeypatch.setattr(tp_env, "_LAYOUT_SIGNATURE", None)
    monkeypatch.setattr(pp_env, "pp_trainer_refusals", lambda *args, **kwargs: None)
    _qwen3_moe(tmp_path)
    model = transformers.Qwen3MoeForCausalLM.from_pretrained(tmp_path)
    trainer = object.__new__(transformers.Trainer)
    init = transformers.Trainer.__init__

    def check(**given):
        _utils._pipeline_parallel_env_refusals(trainer, init, (), dict(args = None, **given), model)

    experts = [p for n, p in model.named_parameters() if ".experts." in n]
    others = [p for n, p in model.named_parameters() if ".experts." not in n]
    sgd = torch.optim.SGD
    for given in (
        dict(optimizers = (sgd(experts, 0.1), None)),
        dict(optimizer_cls_and_kwargs = (sgd, dict(params = others))),
    ):
        with pytest.raises(NotImplementedError, match = "experts would never update"):
            check(**given)
    check()
    check(optimizers = (sgd(others, 0.1), None))
