# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import subprocess
import time

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = ("qwen3_moe", "mixtral", "olmoe", "qwen2_moe", "ernie4_5_moe")
ATTENTION = "q_proj,k_proj,v_proj,o_proj"
CASES = {
    "lora_attention": dict(targets = ATTENTION),
    "lora_experts": dict(targets = ATTENTION + ",gate_proj,up_proj,down_proj"),
    "qlora": dict(targets = ATTENTION + ",gate_proj,up_proj,down_proj", four = 1),
}

RUN = r"""
import json, os, sys
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastLanguageModel, FastModel
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
path, out, four, aux = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
targets = sys.argv[5].split(",")
gpu = torch.cuda.is_available()  # test_pp_moe_defaults_nccl.py: what a user gets without choosing anything
gc = {} if gpu else {"use_gradient_checkpointing": os.environ.get("TEST_NO_GC") != "1"}
wrapper = os.environ.get("TEST_WRAPPER") == "1"  # a multimodal checkpoint, trained on text
if wrapper:
    FastLanguageModel = FastModel
if wrapper and not gpu:  # with the class a GPU loads: the CPU loader takes the text-only one
    import transformers
    from unsloth_zoo.cpu import loader
    loader._causal_lm_from_pretrained = lambda name, load, kw: loader._image_text_from_pretrained(
        name, transformers.AutoConfig.from_pretrained(name), load, kw
    )
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
if (four or os.environ.get("TEST_UNSLOTH_EXPERTS") == "1") and not gpu:
    # A one-process CPU load applies these after the load, so the experts would stay 16-bit there.
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    for patch in list(TEMPORARY_PATCHES):
        patch()
model, tok = FastLanguageModel.from_pretrained(
    path, max_seq_length = 1024 if gpu else 128, dtype = getattr(torch, os.environ.get("TEST_DTYPE", "float32")), load_in_4bit = bool(four), **gc
)
model = FastLanguageModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407,
    target_modules = targets,
    **({"finetune_vision_layers": False} if wrapper else {}),
    **gc,
)
if wrapper:  # the processor's tokenizer; AutoTokenizer takes Qwen3.5's own class, which finds none of these words
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(path)
    assert len(tok("t5 t9")["input_ids"]) == 2
if os.environ.get("TEST_BLOCK_COMPILE") == "1" and not gpu:
    # Block compile on CPU ranks: aot_eager stands in for inductor behind an open CUDA gate.
    from unsloth.models import _block_compile as bc
    real, available = torch.compile, torch.cuda.is_available
    built = []
    def refuses(graph, inputs):  # the layer up to its router compiles and runs, the rest does not
        built.append(1)
        if len(built) % int(os.environ["TEST_COMPILE_FAILS"]) == 0:
            raise RuntimeError("no kernel for this layer")
        return graph
    def aot_eager(fn, **kwargs):
        kwargs.pop("options", None)
        fails = bool(os.environ.get("TEST_COMPILE_FAILS"))
        return real(fn, **{**kwargs, "backend": refuses if fails else "aot_eager"})
    torch.cuda.is_available, torch.compile = (lambda: True), aot_eager
    try:
        assert bc.patch_block_compile(model)
    finally:
        torch.cuda.is_available, torch.compile = available, real
gc_stats = {"checkpoint_calls": 0, "offloaded": 0, "restored": 0}
if os.environ.get("TEST_UNSLOTH_GC"):  # Unsloth's checkpoint instead of torch's: on CPU ranks the loader leaves it off
    sys.path.insert(0, os.path.join(os.environ["TEST_REPO"], "tests"))
    from test_parallel_cp_compose_gloo import _install_unsloth_checkpoint
    _install_unsloth_checkpoint(model, os.environ["TEST_UNSLOTH_GC"], gc_stats)
packed = sum(type(p).__name__ == "Params4bit" and "experts" in n for n, p in model.named_parameters())
grads, calls, cp_sizes = {}, [], [1]
from unsloth.context_parallel import get_cp_manager
def named():
    return {n: p for n, p in model.named_parameters() if p.requires_grad}
class Record(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        grads[state.global_step] = {n: None if p.grad is None else p.grad.cpu().clone() for n, p in named().items()}
def words(start, n):
    return " ".join(f"t{5 + (start * 37 + j * (start % 7 + 3)) % 100}" for j in range(n))
first = os.environ.get("TEST_LONGEST_FIRST") == "1"  # the run starts with a micro-batch that has no padding, so no mask
rows = [dict(prompt = words(i, 4 + i % 5) + " ", completion = words(i + 50, 5 + (i * 7 + 19 * first) % 20)) for i in range(int(os.environ.get("TEST_ROWS", "14")))]
chosen = dict(per_device_train_batch_size = 4, max_length = 128)
chosen.update(json.loads(os.environ.get("TEST_ARGS", "{}")))
args = SFTConfig(
    output_dir = out + "_run", gradient_accumulation_steps = 1, max_steps = 4,
    num_train_epochs = 1, learning_rate = 2e-3, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1,
    gradient_checkpointing = bool(gc.get("use_gradient_checkpointing", True)),
    optim = "adamw_torch", adam_epsilon = 1e-5, weight_decay = 0.0, seed = 3407, report_to = "none",
    save_strategy = "no", fp16 = False, bf16 = False, **chosen,
    **({"router_aux_loss_coef": 0.5 if aux else 0.0} if "router_aux_loss_coef" in SFTConfig.__dataclass_fields__ else {}),
)
if "router_aux_loss_coef" not in SFTConfig.__dataclass_fields__ and hasattr(model.config, "output_router_logits"):
    model.config.output_router_logits = bool(aux)  # this TRL leaves the router loss to the model's config
trainer = SFTTrainer(
    model = model, processing_class = tok, args = args, train_dataset = Dataset.from_list(rows), callbacks = [Record()]
)
if first:
    trainer._get_train_sampler = lambda *_: torch.utils.data.SequentialSampler(trainer.train_dataset)
seen, collate = [], trainer.data_collator
def record(examples):
    batch = collate(examples)
    seen.append(sorted(batch.keys()))
    return batch
if "TEST_ARGS" in os.environ:
    trainer.data_collator = record
if not gpu and os.environ.get("TEST_BLOCK_COMPILE") != "1":  # a hook would change what block compile traces
    for name, module in model.named_modules():
        if type(module).__name__.endswith("DecoderLayer"):
            part = next((m for n, m in module.named_children() if "norm" in n or "attn" in n), None)
            if part is not None:
                part.register_forward_pre_hook(lambda *_: calls.append(1))
from unsloth import parallel_capabilities as caps
memory, compiled = caps._memory(model, trainer.args), caps._compile_mode(model)
trainer.model.register_forward_pre_hook(lambda *_: cp_sizes.append(getattr(get_cp_manager(), "size", 1)))
from unsloth.utils import compile_counters
before = compile_counters.snapshot()
if os.environ.get("TEST_OFFLOAD_HOOKS") == "1":  # what the default checkpointing does on a GPU: a recompute gets new tensors
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach(), lambda x: x):
        trainer.train()
else:
    trainer.train()
from unsloth.models._block_compile import get_block_compile_stats
log = [x for x in trainer.state.log_history if "loss" in x]
torch.save(
    dict(
        cp_size = max(cp_sizes), gc_stats = gc_stats, loss = [x["loss"] for x in log], grads = grads, weights = {n: p.detach().cpu().clone() for n, p in named().items()},
        fold = dict(getattr(getattr(trainer, "_unsloth_pipeline_parallel", None), "__dict__", {}).get("_unsloth_fold_stats") or {}),
        seen = seen, calls = len(calls), packed = packed, memory = memory, compiled = compiled,
        blocks = {k: dict(v) for k, v in get_block_compile_stats().items()}, used = compile_counters.since(before), stage = str(getattr(trainer, "_unsloth_pipeline_parallel", None)),
    ),
    out + "." + os.environ.get("RANK", "0"),
)
"""


def _checkpoint(
    family,
    path,
    seed = 0,
):
    import tokenizers
    import transformers

    common = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
        max_position_embeddings = 256,
    )
    prefix, extra = {
        "qwen3": ("Qwen3", dict(head_dim = 16)),
        "qwen3_moe": (
            "Qwen3Moe",
            dict(head_dim = 16, moe_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2),
        ),
        "mixtral": ("Mixtral", dict(head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2)),
        "olmoe": ("Olmoe", dict(num_experts = 4, num_experts_per_tok = 2)),
        "qwen2_moe": (
            "Qwen2Moe",
            dict(
                moe_intermediate_size = 32,
                shared_expert_intermediate_size = 48,
                num_experts = 4,
                num_experts_per_tok = 2,
            ),
        ),
        "ernie4_5_moe": (
            "Ernie4_5_Moe",
            dict(
                moe_intermediate_size = 32,
                moe_num_experts = 4,
                moe_k = 2,
                moe_num_shared_experts = 0,
                moe_layer_start_index = 0,
            ),
        ),
    }[family]
    torch.manual_seed(seed)
    config = getattr(transformers, prefix + "Config")(**common, **extra)
    model = getattr(transformers, prefix + "ForCausalLM")(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("gate.weight"):
                p.normal_(0.0, 0.5)  # uneven routing: a load-balancing loss far from its minimum
    model.save_pretrained(path)
    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>", "</s>", "<s>"])}
    vocab.update({f"t{i}": i for i in range(4, 128)})
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok,
        unk_token = "<unk>",
        pad_token = "<pad>",
        eos_token = "</s>",
        bos_token = "<s>",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(path)


def _train(
    tmp,
    name,
    stages,
    path,
    case,
    aux,
    gpus = "",
    axis = "pp",
    **extra,
):
    from spawned_exit import rank_command

    drop = (
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_FORCE_CPU",
        "UNSLOTH_DISABLE_CPU_FALLBACK",
        "UNSLOTH_FSDP2",
        "UNSLOTH_COMPILE_DISABLE",  # an earlier test's import of unsloth on a CPU leaves it at 1
    )
    env = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("UNSLOTH_P")}
    env.update(
        CUDA_VISIBLE_DEVICES = gpus,
        HIP_VISIBLE_DEVICES = "",
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        UNSLOTH_CPU_LOAD_IN_4BIT = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_BF16 = "0",  # else a CPU with native bf16 computes 4-bit experts in it: rounding past the limits
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        TOKENIZERS_PARALLELISM = "false",
        **extra,
    )
    if stages > 1:
        from tests._rendezvous_port import free_port
        env.update(
            UNSLOTH_PARALLEL = f"{axis}={stages}",
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(free_port()),
            WORLD_SIZE = str(stages),
            LOCAL_WORLD_SIZE = str(stages),
        )
    else:
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            env.pop(key, None)
    script, out = os.path.join(tmp, "run.py"), os.path.join(tmp, name)
    with open(script, "w") as f:
        f.write(RUN)
    logs, procs = [], []
    for rank in range(stages):
        ranked = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)) if stages > 1 else env
        logs.append(open(f"{out}.{rank}.log", "w+"))
        procs.append(
            subprocess.Popen(
                rank_command(
                    script, path, out, str(case.get("four", 0)), str(int(aux)), case["targets"]
                ),
                env = ranked,
                cwd = tmp,
                stdout = logs[-1],
                stderr = subprocess.STDOUT,
            )
        )
    try:
        # A stopped rank leaves the others waiting, so end the run with every log.
        deadline = time.monotonic() + 600
        while None in [p.poll() for p in procs] and time.monotonic() < deadline:
            if any(p.returncode for p in procs):
                deadline = min(deadline, time.monotonic() + 20)
            time.sleep(0.2)
        codes = [p.poll() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        text = []
        for log in logs:
            log.seek(0)
            text.append(log.read()[-12000:])
            log.close()
    assert codes == [0] * stages, "\n".join(text)
    return [torch.load(f"{out}.{rank}", weights_only = False) for rank in range(stages)]


def _close(got, want, limit):
    assert set(got) == set(want), set(got) ^ set(want)
    scale = sum(float(t.double().square().sum()) for t in want.values() if t is not None) ** 0.5
    for name, tensor in want.items():
        assert (got[name] is None) == (tensor is None), name
        if tensor is not None:
            assert float((got[name] - tensor).norm()) <= limit * scale, name


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("family", FAMILIES)
def test_pp2_moe_trainer_matches_one_process(family, case, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    trl = pytest.importorskip("trl")
    transformers = pytest.importorskip("transformers")
    if "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        pytest.skip("this TRL's SFTConfig has no router_aux_loss_coef")
    four = CASES[case].get("four", 0)
    if four:
        pytest.importorskip("bitsandbytes")
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    # transformers 4.x records no router logits for these two, so the split refuses their aux loss.
    refused = family in ("olmoe", "qwen2_moe") and int(transformers.__version__.split(".")[0]) < 5
    for aux in (True, False) if family == "qwen3_moe" else (not refused,):
        [one] = _train(str(tmp_path), f"one{int(aux)}", 1, path, CASES[case], aux)
        two = _train(str(tmp_path), f"two{int(aux)}", 2, path, CASES[case], aux)
        # Rows differ in length per batch size, so 4-bit experts round differently.
        limit = 2e-3 if four else 2e-5
        for rank, res in enumerate(two):
            assert "PipelineParallel" in res["stage"] and f"stage {rank}" in res["stage"], res[
                "stage"
            ]
            assert res["loss"] == pytest.approx(one["loss"], abs = 1e-3 if four else 1e-5)
            assert res["memory"] == "gc"
            assert (res["packed"] > 0) == bool(four)
        assert (one["packed"] > 0) == bool(four)
        # 4 steps (last with 2 rows), 2 layers per stage, up to 4 micro-batches, each layer run twice.
        assert min(res["calls"] for res in two) >= 2 * 2 * (3 * 4 + 2)
        assert len(one["grads"]) == 4
        for step, want in one["grads"].items():
            _close({**two[0]["grads"][step], **two[1]["grads"][step]}, want, limit)
        assert not set(two[0]["weights"]) & set(two[1]["weights"])
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], limit)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("family", ("qwen3", *FAMILIES))
def test_pp2_block_compiled_trainer_matches_one_process(family, case, tmp_path):
    """An unpadded first micro-batch once made its recompute get a later, padded batch's mask."""
    pytest.importorskip("torch.distributed.pipelining")
    trl = pytest.importorskip("trl")
    from packaging.version import Version

    if Version(Version(torch.__version__).base_version) < Version("2.13"):
        pytest.skip("block compile over pipeline stages needs torch 2.13")
    four = CASES[case].get("four", 0)
    if four:
        pytest.importorskip("bitsandbytes")
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    limit = 2e-3 if four else 2e-5
    old = Version(pytest.importorskip("transformers").__version__) < Version("5.0")
    no_aux = family == "qwen3" or (old and family in ("olmoe", "qwen2_moe"))
    # An older TRL checkpoints reentrantly, where the split refuses the router loss.
    no_aux |= "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {})
    for aux in (True, False) if family == "qwen3_moe" and not no_aux else (not no_aux,):
        extra = {"TEST_LONGEST_FIRST": "1"}
        [one] = _train(str(tmp_path), f"one{int(aux)}", 1, path, CASES[case], aux, **extra)
        extra.update(TEST_BLOCK_COMPILE = "1", TEST_OFFLOAD_HOOKS = "1")
        two = _train(str(tmp_path), f"two{int(aux)}", 2, path, CASES[case], aux, **extra)
        for res in two:
            assert res["memory"] == "gc" and res["compiled"] == "block"
            assert (res["packed"] > 0) == (bool(four) and family != "qwen3")
            [blocks] = res["blocks"].values()
            assert blocks["compiled"] == 2 and not blocks["fallback"], blocks
            assert not blocks["recompile_limit"] + blocks["compile_error"], blocks
            # A stage's list of router logits must not become one graph per layer and micro-batch.
            reasons = " ".join(res["used"]["recompile_reasons"])
            assert "router_logits" not in reasons, reasons
            assert res["loss"] == pytest.approx(one["loss"], abs = 1e-3 if four else 1e-5)
        for step, want in one["grads"].items():
            _close({**two[0]["grads"][step], **two[1]["grads"][step]}, want, limit)
        _close({**two[0]["weights"], **two[1]["weights"]}, one["weights"], limit)


def _query(**kw):
    from unsloth import parallel_capabilities as caps
    base = dict(
        trainer = "sft",
        family = "qwen3_moe",
        moe = True,
        router_aux_loss = True,
        expert_lora = True,
        pp = 2,
        pp_schedule = "1f1b",
        memory = "unsloth_offload",
        torch = (2, 15),
    )
    return caps, caps.Query(**{**base, **kw})


@pytest.mark.parametrize("stages, failing_graph", [(1, 3), (2, 2)])
def test_layers_that_do_not_compile_train_eagerly(stages, failing_graph, tmp_path):
    """Router logits from the failed compile attempt must not count as another router's."""
    trl = pytest.importorskip("trl")
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 13):
        pytest.skip("block compile over pipeline stages needs torch 2.13")
    aux = "router_aux_loss_coef" in getattr(trl.SFTConfig, "__dataclass_fields__", {})
    path = str(tmp_path / "model")
    _checkpoint("mixtral", path)
    case, extra = CASES["lora_attention"], {"TEST_NO_GC": "1"} if stages == 1 else {}
    [want] = _train(str(tmp_path), "want", 1, path, case, aux, **extra)
    extra.update(TEST_BLOCK_COMPILE = "1", TEST_COMPILE_FAILS = str(failing_graph))
    got = _train(str(tmp_path), "got", stages, path, case, aux, **extra)
    for res in got:
        [blocks] = res["blocks"].values()
        assert blocks["fallback"], blocks
        assert res["memory"] == ("none" if stages == 1 else "gc"), res["memory"]
        assert res["loss"] == pytest.approx(want["loss"], abs = 1e-5)
    _close({n: w for res in got for n, w in res["weights"].items()}, want["weights"], 2e-5)


@pytest.mark.parametrize("mode", ["lora", "qlora"])
@pytest.mark.parametrize("memory", ["none", "gc", "unsloth_gc", "unsloth_offload"])
@pytest.mark.parametrize("compile", ["eager", "block"])
def test_the_default_run_is_supported(mode, memory, compile):
    for kw in ({}, {"router_aux_loss": False}, {"expert_lora": False}, {"packing": True}):
        kw = {**kw, "compile": compile}
        caps, query = _query(mode = mode, memory = memory, **kw)
        status, cell = caps.cell_status(query)
        assert status == "supported" and "test_pp_moe_checkpoint_gloo" in cell.parity, (kw, cell)


def test_what_no_run_covers_stays_refused():
    for kw in (
        {"pp": 5},
        {"pp": 5, "mode": "qlora"},
        {"pp": 3, "family": "mixtral"},
        {"compile": "block", "torch": (2, 12)},
        {"family": "glm4_moe"},
        {"mode": "full", "pp": 4},
        {"mode": "full", "family": "mixtral"},
        {"tp": 4},
        {"tp": 2, "dp": 2},
    ):
        caps, query = _query(**kw)
        with pytest.raises(NotImplementedError):
            caps.check(query)


class _Layout:
    pp, tp, dp, cp, ep, fsdp2, cp_backend, schedule = 2, 1, 1, 1, 1, False, None, "1f1b"


def _compiled_model(model_type):
    from unsloth.models import _block_compile

    def forward(self, x):
        return x

    setattr(forward, _block_compile._MARK, True)
    Layer = type("Layer", (torch.nn.Module,), {"forward": forward})
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Layer(), Layer()])
    text = dict(
        model_type = model_type,
        num_experts = 8,
        num_hidden_layers = 2,
        output_router_logits = False,
        router_aux_loss_coef = 0.0,
        _attn_implementation = "sdpa",
    )
    model.config = type("Config", (), text)()
    model.peft_config = {"default": type("Lora", (), {"target_parameters": ["experts"]})()}
    return model


def test_block_compile_left_on_by_default_runs_eager_where_only_eager_is_proven(
    monkeypatch, capsys
):
    caps, _ = _query()
    monkeypatch.setattr(
        caps, "_torch_version", lambda: (2, 12)
    )  # block compile is proven from 2.13 on
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setenv("RANK", "0")
    model = _compiled_model("qwen3_moe")
    assert caps._compile_mode(model) == "block"
    assert (
        caps.settle_pipeline_moe_defaults(_Layout(), None, model, None) is False
    )  # a plain query: no SFTTrainer
    sft = type("SFTTrainer", (), {})
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    assert caps.settle_pipeline_moe_defaults(_Layout(), sft, model, None) is True
    assert "without torch.compile" in capsys.readouterr().out.replace("\n", " ")
    assert caps._compile_mode(model) == "eager"
    caps.check(caps.query_from(_Layout(), sft, model, None))


def _start_context_parallel(monkeypatch, size, world, fsdp2, model):
    """What SFTTrainer, DPOTrainer and GRPOTrainer call first."""
    from unsloth import context_parallel, fsdp2_launch

    caps, _ = _query()
    for name in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_EP_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(fsdp2_launch, "unsloth_fsdp2_native_requested", lambda: fsdp2)
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 14))
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    context_parallel._refuse_model_parallel_cp(size, model, object, None, backend = "ulysses")
    return caps._compile_mode(model)


@pytest.mark.parametrize("size, world, fsdp2", [(4, 4, False), (2, 4, True)])
def test_context_parallel_runs_eager_where_only_eager_is_proven(
    size, world, fsdp2, monkeypatch, capsys
):
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE", "1")
    model = _compiled_model("qwen3_moe")
    with pytest.raises(NotImplementedError, match = "runs with UNSLOTH_COMPILE_DISABLE=1"):
        _start_context_parallel(monkeypatch, size, world, fsdp2, model)
    assert not any("_unsloth_block_disabled" in m.__dict__ for m in model.modules())
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE")
    for _ in range(2):
        assert _start_context_parallel(monkeypatch, size, world, fsdp2, model) == "eager"
    assert capsys.readouterr().out.count("context parallel runs the 2 decoder layers") == 1


@pytest.mark.parametrize("world", [2, 4])
def test_context_parallel_keeps_the_layers_compiled_where_that_is_proven(
    world, monkeypatch, capsys
):
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    model = _compiled_model("qwen3_moe")
    assert _start_context_parallel(monkeypatch, 2, world, False, model) == "block"
    assert "without torch.compile" not in capsys.readouterr().out


def test_cp4_trainer_with_default_compile_matches_one_process(tmp_path):
    from tests._cp_tp_rl_runs import close, needs_transformers, run_worker

    needs_transformers("Qwen3Moe")
    pytest.importorskip("trl")
    [one] = run_worker(tmp_path, "sft", 4, "Qwen3Moe", 1, None)
    for res in run_worker(tmp_path, "sft", 4, "Qwen3Moe", 4, "cp=4", compile = True):
        assert res["cp_group"] == [0, 1, 2, 3] and res["ran"]["compile"] == "eager"
        close(res, one, "cp=4")


def test_block_compile_the_user_asked_for_keeps_the_refusal(monkeypatch):
    caps, _ = _query()
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 12))
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE", "1")
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    model = _compiled_model("qwen3_moe")
    assert caps.settle_pipeline_moe_defaults(_Layout(), object, model, None) is False
    with pytest.raises(NotImplementedError, match = "torch >= 2.13 only"):
        caps.check(caps.query_from(_Layout(), object, model, None))


@pytest.mark.parametrize("family", FAMILIES)
def test_block_compile_stays_on_where_it_is_proven(family, monkeypatch, capsys):
    caps, _ = _query()
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 13))
    model = _compiled_model(family)
    assert caps.settle_pipeline_moe_defaults(_Layout(), object, model, None) is False
    assert caps._compile_mode(model) == "block" and "without" not in capsys.readouterr().out
    caps.check(caps.query_from(_Layout(), object, model, None))


def test_an_unproven_family_still_runs_eager_on_new_torch(monkeypatch):
    """gpt-oss ran over stages without compiled blocks only: no refusal for its default run."""
    caps, _ = _query()
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 14))
    model = _compiled_model("gpt_oss")
    model.config._attn_implementation = "eager"
    assert caps.settle_pipeline_moe_defaults(_Layout(), object, model, None) is True
    assert caps._compile_mode(model) == "eager"
    caps.check(caps.query_from(_Layout(), object, model, None))


@pytest.mark.parametrize("asked", [False, True])
@pytest.mark.parametrize("cp", [1, 2])
def test_compiled_layers_keep_the_default_rows_of_each_layout(cp, asked, monkeypatch):
    from unsloth.models import tp_env

    caps, _ = _query()
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 13))
    layout = type("Layout", (_Layout,), {"cp": cp, "cp_backend": "ulysses" if cp > 1 else None})()
    monkeypatch.setattr(tp_env, "env_layout", lambda: layout)
    packs = caps.pipeline_packs_rows(object, _compiled_model("qwen3_moe"), None, asked = asked)
    assert packs == (asked or cp > 1)


def _settled(
    monkeypatch,
    kind,
    switch = None,
    family = "qwen3_moe",
    **layout,
):
    """(trainer, model) as Unsloth leaves them before train()."""
    caps, _ = _query()
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE", switch)
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: kind)
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 13))
    for blocker in ("_tp_blocker", "_ep_blocker"):  # the stand-in model has nothing to shard
        monkeypatch.setattr(caps, blocker, lambda model, size: "")
    layout = type("Layout", (_Layout,), layout)()
    trainer, model = type("Trainer", (), {})(), _compiled_model(family)
    assert caps.settle_pipeline_moe_defaults(layout, object, model, None, trainer) is False
    caps.check(caps.query_from(layout, object, model, None))
    return trainer, model


def _compiles(model):
    modes = {layer.__dict__.get("_unsloth_block_mode") for layer in model.layers}
    assert modes in ({None}, {0}), modes
    return modes == {None}


def _begin(
    monkeypatch,
    trainer,
    model,
    max_steps,
    done = 0,
    others = 1,
):
    """train() reaches on_train_begin; `others`: what the other ranks want."""
    from types import SimpleNamespace

    from unsloth.models import pp_env

    dist = SimpleNamespace(
        ReduceOp = SimpleNamespace(MIN = "min"),
        all_reduce = lambda value, op: value.clamp_(max = others),
    )
    monkeypatch.setattr(pp_env, "_dist", lambda: dist)
    monkeypatch.setattr(pp_env, "_comm_device", lambda stage: "cpu")
    monkeypatch.setattr(pp_env, "_print_rank0", print)
    callbacks = []
    trainer.add_callback = callbacks.append
    pp_env._add_compile_long_runs(trainer, SimpleNamespace(model = model))
    for callback in callbacks:
        callback.on_train_begin(None, SimpleNamespace(max_steps = max_steps, global_step = done), None)
    return _compiles(model)


@pytest.mark.parametrize(
    "kind,layout,saved",
    [
        ("dpo", {}, 10000),
        ("kto", {}, 10000),
        ("orpo", {}, 10000),
        ("grpo", {}, 15000),
        ("other_rl", {}, 15000),
        ("sft", {"pp": 4}, 5000),
        ("sft", {"dp": 2}, 5000),
        ("sft", {"family": "gemma4", "dp": 2, "fsdp2": True}, 5000),
        ("sft", {"family": "gemma4", "tp": 2}, 5000),
        ("sft", {"dp": 2, "ep": 2}, 5000),
        ("grpo", {"family": "gemma4", "tp": 2}, 15000),
        ("grpo", {"dp": 2, "ep": 2}, 15000),
    ],
)
def test_only_runs_with_enough_steps_ahead_compile(kind, layout, saved, monkeypatch, capsys):
    least = saved // 2  # the model has two layers
    # (max_steps, steps of the checkpoint it resumes from, compiles)
    for steps, done, compiles in (
        (60, 0, False),
        (least - 1, 0, False),
        (least, 0, True),
        (-1, 0, True),
        (least + 99, 100, False),
        (least + 100, 100, True),
    ):
        trainer, model = _settled(monkeypatch, kind, **layout)
        assert not _compiles(model)
        assert _begin(monkeypatch, trainer, model, steps, done) == compiles, (steps, done)
        said = capsys.readouterr().out
        assert said.count("without torch.compile") == (not compiles) == said.count("\n"), said
    trainer, model = _settled(monkeypatch, kind, **layout)
    assert not _begin(monkeypatch, trainer, model, 10**6, others = 0), "another rank stays eager"


def test_models_with_more_layers_compile_from_fewer_steps():
    from unsloth.parallel_capabilities import compile_from_steps
    table = {"sft": (1250, 417, 105), "dpo": (2500, 834, 209), "grpo": (3750, 1250, 313)}
    for kind, steps in table.items():
        assert tuple(compile_from_steps(kind, layers) for layers in (4, 12, 48)) == steps, kind


def test_the_switches_and_padded_sft_do_not_count_steps(monkeypatch):
    for kind in ("sft", "dpo", "grpo"):
        trainer, model = _settled(monkeypatch, kind, "1")
        assert _begin(monkeypatch, trainer, model, 60), kind
        trainer, model = _settled(monkeypatch, kind, "0")
        assert not trainer.__dict__.get("_unsloth_compile_from_steps"), kind
    trainer, model = _settled(monkeypatch, "sft")
    assert _compiles(model) and _begin(monkeypatch, trainer, model, 60)


def test_a_later_run_decides_for_itself(monkeypatch):
    trainer, model = _settled(monkeypatch, "dpo")
    assert not _begin(monkeypatch, trainer, model, 60)
    assert _begin(monkeypatch, trainer, model, 5000)
    assert _begin(monkeypatch, trainer, model, 60), "compiled already: nothing left to pay"


def test_layers_another_layout_keeps_eager_still_count_as_block_compiled():
    from unsloth.models import _block_compile

    caps, _ = _query()
    model = _compiled_model("qwen3_moe")
    for layer in model.layers:
        layer.__dict__["_unsloth_block_mode"] = _block_compile._OFF
    assert caps._compile_mode(model) == "block"
    _block_compile.disable_block_compile(model)
    assert caps._compile_mode(model) == "eager"


def test_settling_the_defaults_leaves_every_other_layout_alone(monkeypatch):
    caps, _ = _query()
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    for kw in ({}, {"dp": 2}, {"dp": 2, "fsdp2": True}, {"cp": 2, "cp_backend": "ulysses"}):
        layout = type("Layout", (_Layout,), {"pp": 1, "schedule": None, **kw})()
        model = _compiled_model("qwen3_moe")
        assert caps.settle_pipeline_moe_defaults(layout, object, model, None) is False
        assert caps._compile_mode(model) == "block"
        assert not any("_unsloth_block_mode" in m.__dict__ for m in model.modules())
