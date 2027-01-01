# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate(adapter_names = [...]) answers with one call per adapter: same rows, and nothing left behind."""

import copy
import queue
import threading
import types

import unsloth  # noqa: F401
import peft
import pytest
import torch
import transformers
from packaging.version import Version
from peft import LoraConfig, get_peft_model
from unsloth.models import _mixed_adapters

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EOS = [2, *range(3, 12)]  # several, so that rows end at different steps
PROMPT = 9


@pytest.fixture(scope = "module")
def model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 96, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 4, num_attention_heads = 4,
        num_key_value_heads = 2, max_position_embeddings = 128, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(config).float()
    lora = dict(target_modules = TARGETS, task_type = "CAUSAL_LM")
    model = get_peft_model(model, LoraConfig(r = 8, **lora))
    for name in ("second", "third"):
        model.add_adapter(name, LoraConfig(r = 4, **lora))
    for name, weight in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(weight, std = 0.35)
    return model


most_adapters = _mixed_adapters._most_adapters


@pytest.fixture(autouse = True)
def split(model, monkeypatch):
    # The rule for the speed looks at the device, and these tests run on the CPU.
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 4)
    model.set_adapter("default")
    model.eval()
    before = dict(_mixed_adapters.STATS)
    return lambda: {name: n - before[name] for name, n in _mixed_adapters.STATS.items()}


def batch(rows):
    torch.manual_seed(rows)
    ids, mask = torch.randint(12, 96, (rows, PROMPT)), torch.ones(rows, PROMPT, dtype = torch.long)
    for row in range(rows):  # left padding
        ids[row, : row % 5], mask[row, : row % 5] = 0, 0
    return dict(input_ids = ids, attention_mask = mask)


def settings(**kwargs):
    return dict(max_new_tokens = 24, do_sample = False, eos_token_id = EOS, pad_token_id = 0) | kwargs


def one_call_each(model, names, inputs, **kwargs):
    answers, per_row = [None] * len(names), kwargs.get("num_return_sequences", 1)
    for adapter in dict.fromkeys(names):
        rows = [row for row, name in enumerate(names) if name == adapter]
        mine = {key: value[rows] for key, value in inputs.items()}
        if adapter == "__base__":
            with model.disable_adapter():
                out = model.generate(**mine, **kwargs)
        else:
            model.set_adapter(adapter)
            out = model.generate(**mine, **kwargs)
        for row, answer in zip(rows, out.split(per_row)):
            answers[row] = answer
    model.set_adapter("default")
    return [tuple(line) for answer in answers for line in answer.tolist()]


def state(model):
    layers = [m for m in model.modules() if hasattr(m, "_active_adapter")]
    return (
        [weight.requires_grad for weight in model.parameters()],
        [(str(m._active_adapter), m._disable_adapters) for m in layers],
        (model.active_adapter, str(model.base_model.active_adapter), model.training),
    )


NAMES = {
    "2 adapters": ["default", "second"] * 3,
    "3 uneven": ["second", "default", "second", "third", "second", "second", "default"],
    "with the base": ["__base__", "second", "default", "__base__", "second"],
    "one adapter": ["second"] * 4,
    "only the base": ["__base__"] * 3,
}


@pytest.mark.parametrize("kwargs", [{}, dict(num_beams = 2), dict(num_beams = 3, num_return_sequences = 2)],
    ids = ["greedy", "beams", "2 answers"])  # fmt: skip
@pytest.mark.parametrize("names", NAMES.values(), ids = NAMES)
def test_every_row_is_the_answer_of_its_adapter(model, split, monkeypatch, names, kwargs):
    inputs, kwargs = batch(len(names)), settings(**kwargs)
    before = state(model)
    out = model.generate(**inputs, adapter_names = names, **kwargs)
    assert state(model) == before
    assert split() == {"split": 1, "mixed": 0}
    own = one_call_each(model, names, inputs, **kwargs)
    assert len(out) == len(own)
    # Behind the end of a row there is only filler, as long as the longest row.
    assert all(tuple(row[: len(o)]) == o for row, o in zip(out.tolist(), own))
    assert out.shape[1] == max(map(len, own))
    if "num_beams" in kwargs and peft.__version__.startswith("0.18."):
        return  # refuses beams in a mixed batch on transformers 5
    monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    assert torch.equal(out, model.generate(**inputs, adapter_names = names, **kwargs))
    assert split() == {"split": 1, "mixed": 1}


@pytest.mark.parametrize("sampling", [True, False], ids = ["several samples", "beams in the config"])
def test_calls_a_mixed_batch_refuses(model, split, monkeypatch, sampling):
    names, inputs = NAMES["with the base"], batch(5)
    kwargs = settings(do_sample = True, num_return_sequences = 2) if sampling else None
    if not sampling:
        kwargs = dict(generation_config = transformers.GenerationConfig(**settings(num_beams = 2)))
    assert len(model.generate(**inputs, adapter_names = names, **kwargs)) == (10 if sampling else 5)
    monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    with pytest.raises(ValueError, match = "Length of `adapter_names`"):
        model.generate(**inputs, adapter_names = names, **kwargs)


def test_the_filler_is_what_the_mixed_batch_writes(model, split, monkeypatch):
    names, inputs = NAMES["3 uneven"], batch(7)
    config = transformers.GenerationConfig(**settings(pad_token_id = 5))
    kinds = [settings(pad_token_id = 7), dict(generation_config = config)]
    kinds.append({k: v for k, v in settings().items() if k != "pad_token_id"})
    for kwargs in kinds:
        out = model.generate(**inputs, adapter_names = names, **kwargs)
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
            assert torch.equal(out, model.generate(**inputs, adapter_names = names, **kwargs))
    assert split() == {"split": 3, "mixed": 3}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(return_dict_in_generate = True, output_scores = True),
        dict(max_time = 100.0),
        dict(stopping_criteria = [lambda ids, scores, **kwargs: torch.zeros(len(ids), dtype = bool)]),
        dict(logits_processor = [lambda ids, scores: scores]),
        dict(past_key_values = transformers.DynamicCache()),
        dict(position_ids = torch.arange(PROMPT)[None].repeat(4, 1)),
    ],
    ids = lambda kwargs: next(iter(kwargs)),
)
def test_a_call_that_looks_at_the_whole_batch_stays_mixed(model, split, kwargs):
    names = ["default", "second", "default", "third"]
    model.generate(**batch(4), adapter_names = names, **settings(max_new_tokens = 3, **kwargs))
    assert split() == {"split": 0, "mixed": 1}


@pytest.mark.parametrize("name", ["token_healing", "use_mtp", "assistant_early_exit"])
def test_settings_that_read_the_whole_batch_stay_mixed(model, name):
    call = dict(batch(2), adapter_names = ["default", "second"], max_new_tokens = 9)
    assert _mixed_adapters._rows_per_adapter(model, (), call) == {"default": [0], "second": [1]}
    assert _mixed_adapters._rows_per_adapter(model, (), call | {name: 1}) is None


@pytest.mark.parametrize("where", ["call", "model", "explicit None"])
def test_the_filler_without_a_pad_token_is_the_first_eos(model, split, monkeypatch, where):
    """An adapter whose rows all end early is filled by us, not by transformers."""
    config, names, inputs = model.generation_config, ["default", "second"], batch(2)
    free = model.generate(**inputs, adapter_names = names, **settings(eos_token_id = 1))[:, PROMPT:]
    eos = [token for token in range(2, 96) if token not in free[1]]
    assert free[0, 0] in eos
    monkeypatch.setattr(model.config, "eos_token_id", None)
    monkeypatch.setattr(config, "pad_token_id", 95 if where == "explicit None" else None)
    monkeypatch.setattr(config, "eos_token_id", eos if where == "model" else None)
    kwargs = dict(max_new_tokens = 24, do_sample = False, adapter_names = names)
    if where != "model":
        kwargs["eos_token_id"] = eos
    if where == "explicit None":
        kwargs["pad_token_id"] = None  # as from a tokenizer without one
    out = model.generate(**inputs, **kwargs)
    assert set(out[0, PROMPT + 1 :].tolist()) == {eos[0]}
    monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    assert torch.equal(out, model.generate(**inputs, **kwargs))
    assert split() == {"split": 2, "mixed": 1}


def test_a_call_without_names_is_plain(model, split, monkeypatch):
    def used(*args):
        raise AssertionError("work for a call without adapter_names")

    for name in ("_switching", "_rows_per_adapter", "_adapters_restored", "_mixed_batch"):
        monkeypatch.setattr(_mixed_adapters, name, used)
    model.generate(**batch(2), **settings(max_new_tokens = 2))
    model.generate(**batch(2), adapter_names = None, **settings(max_new_tokens = 2))
    assert split() == {"split": 0, "mixed": 0}


def test_a_call_from_inside_a_mixed_batch(model, split):
    inner = dict(batch(3), adapter_names = ["default"] * 3, **settings(max_new_tokens = 4))
    names, before = ["third", "second", "__base__"], state(model)
    alone, got = model.generate(**inner), []

    def ask(ids, scores, **kwargs):
        got.append(model.generate(**inner))
        return torch.zeros(len(ids), dtype = torch.bool)

    model.generate(
        **batch(3), adapter_names = names, stopping_criteria = [ask], **settings(max_new_tokens = 2)
    )
    assert got and all(torch.equal(out, alone) for out in got)
    assert state(model) == before
    assert split() == {"split": 1, "mixed": 1 + len(got)}
    assert torch.equal(model.generate(**inner), alone)
    assert split()["split"] == 2, "the layers must not keep the mark of a mixed batch"


def test_a_streamed_call_and_one_from_its_reader(model, split):
    class Streamer:
        def __init__(self):
            self.items = queue.Queue()

        def put(self, value):
            self.items.put(value)

        def end(self):
            self.items.put(None)

    streamer, before = Streamer(), state(model)
    call = settings(max_new_tokens = 8, eos_token_id = 1)
    other = dict(batch(2), adapter_names = ["third", "__base__"], **call)
    alone = model.generate(**other)
    kwargs = dict(batch(1), adapter_names = ["second"], streamer = streamer, **call)
    writer = threading.Thread(target = model.generate, kwargs = kwargs, daemon = True)
    writer.start()
    streamer.items.get(timeout = 60)
    out = []
    reader = threading.Thread(target = lambda: out.append(model.generate(**other)), daemon = True)
    reader.start()
    reader.join(60)
    writer.join(60)
    assert not reader.is_alive() and not writer.is_alive()
    assert torch.equal(out[0], alone) and state(model) == before
    assert split() == {"split": 2, "mixed": 1}


def test_an_error_leaves_the_adapters_as_they_were(model, split, monkeypatch):
    model.base_model.set_adapter(["default", "second"])
    before, forward, calls = state(model), model.base_model.model.forward, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("no memory")
        return forward(*args, **kwargs)

    monkeypatch.setattr(model.base_model.model, "forward", failing)
    with pytest.raises(RuntimeError, match = "no memory"):
        model.generate(
            **batch(3),
            adapter_names = ["third", "third", "__base__"],
            **settings(max_new_tokens = 3, eos_token_id = 1),
        )
    assert split() == {"split": 1, "mixed": 0} and state(model) == before


def test_peft_still_refuses_a_wrong_call(model, split):
    for names in (["nope"] * 4, ["default"] * 2):
        with pytest.raises(ValueError):
            model.generate(**batch(4), adapter_names = names, **settings())
    model.train()
    with pytest.raises(ValueError, match = "training mode"):
        model.generate(**batch(4), adapter_names = ["second"] * 4, **settings())
    assert split() == {"split": 0, "mixed": 3}


@pytest.mark.parametrize("kind", ["split", "mixed", "forward"])
def test_two_threads_leave_the_adapters_as_they_were(model, split, monkeypatch, kind):
    """The first call would end while the second still runs, and the second then puts back the first one's adapters."""
    if kind == "mixed":
        monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    calls = {"first": ["second"] * 3, "last": ["third", "third", "__base__"]}
    inputs, forward, before = batch(3), model.base_model.model.forward, state(model)

    def ask(names):
        if kind == "forward":
            with torch.no_grad():
                return model(**inputs, adapter_names = names).logits
        return model.generate(**inputs, adapter_names = names, **settings(max_new_tokens = 4))

    alone = {name: ask(names) for name, names in calls.items()}
    inside, other_inside, first_done = (threading.Event() for _ in range(3))
    out, errors = {}, []

    def meeting(*args, **kwargs):
        if threading.current_thread().name == "first":
            inside.set()
            other_inside.wait(1)  # with a lock the other thread never comes this far
        else:
            other_inside.set()
            first_done.wait(1)
        return forward(*args, **kwargs)

    def run(name):
        try:
            out[name] = ask(calls[name])
        except Exception as error:
            errors.append(error)
        finally:
            if name == "first":
                first_done.set()

    monkeypatch.setattr(model.base_model.model, "forward", meeting)
    first, last = (threading.Thread(target = run, args = (name,), name = name) for name in calls)
    first.start()
    assert inside.wait(60)
    last.start()
    first.join(120)
    last.join(120)
    assert not first.is_alive() and not last.is_alive() and not errors
    assert state(model) == before
    assert all(torch.equal(out[name], alone[name]) for name in calls)


def test_split_only_where_it_is_faster(model, monkeypatch):
    class Linear8bitLt(torch.nn.Linear):
        pass

    ids = batch(3)["input_ids"]
    on_card = types.SimpleNamespace(device = torch.device("cuda"), shape = (3, 9), nbytes = 1e9)

    def layer(nbytes, cls = torch.nn.Linear):
        weight = types.SimpleNamespace(device = torch.device("cuda"), nbytes = nbytes)
        module = cls(1, 1)
        module.parameters = lambda recurse: iter([weight])
        return module

    def most(
        layers,
        ids,
        tokens = 32,
    ):
        return most_adapters(model, layers, ids, (), dict(max_new_tokens = tokens))

    card = [layer(1e9), layer(1.5e9)]
    assert [most(card, on_card, n) for n in (4, 7, 8, 16, 32, 99)] == [1, 1, 2, 4, 8, 8]
    # A large model is read once per adapter and step.
    large = [layer(2e9), layer(1.5e9)]
    assert [most(large, on_card, n) for n in (8, 15, 16, 32, 99)] == [1, 1, 2, 4, 4]
    assert most(card, ids) == 1
    assert most([torch.nn.Linear(1, 1)], on_card) == 1  # a layer kept in host memory
    assert most([layer(1e9, Linear8bitLt)], on_card) == 0
    monkeypatch.setattr(torch.version, "hip", "7.1")
    assert most(card, on_card) == 1  # not timed on a Radeon yet


def lora_on(
    model,
    targets,
    names = ("default", "second"),
):
    for name in names:
        config = LoraConfig(r = 2, target_modules = targets, task_type = "CAUSAL_LM")
        if name == "default":
            model = get_peft_model(model, config)
        else:
            model.add_adapter(name, config)
    return model.eval()


@pytest.fixture(scope = "module")
def folder(tmp_path_factory):
    config = transformers.LlamaConfig(
        vocab_size = 96, hidden_size = 64, intermediate_size = 224, num_hidden_layers = 4, num_attention_heads = 4,
        num_key_value_heads = 2, max_position_embeddings = 128, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )  # fmt: skip
    path = str(tmp_path_factory.mktemp("llama"))
    transformers.LlamaForCausalLM(config).save_pretrained(path)
    return path


@pytest.mark.parametrize("bits", [4, 16])
@pytest.mark.parametrize("targets, kind", [
    (TARGETS, "split"), ("all-linear", "split"), (["q_proj", "v_proj"], "mixed"), (TARGETS[:4], "mixed"),
    (TARGETS[4:], "mixed"),
], ids = ["default", "all-linear", "q and v", "attention", "mlp"])  # fmt: skip
def test_a_lora_on_a_few_layer_types_stays_mixed(folder, split, bits, targets, kind):
    kwargs = {}
    if bits == 4:
        pytest.importorskip("bitsandbytes")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_4bit = True)
        kwargs["device_map"] = "cpu"
    model = transformers.LlamaForCausalLM.from_pretrained(folder, **kwargs)
    model = lora_on(model, targets)
    layer = model.get_base_model().model.layers[0].self_attn.q_proj
    layer = getattr(layer, "base_layer", layer)
    assert type(layer).__name__ == ("Linear4bit" if bits == 4 else "Linear")
    model.generate(**batch(2), adapter_names = ["default", "second"], **settings(max_new_tokens = 2))
    assert split() == {"split": 0, "mixed": 0} | {kind: 1}
    model.generate(**batch(2), adapter_names = ["second"] * 2, **settings(max_new_tokens = 2))
    assert split()["split"] == 1 + (kind == "split"), "one adapter needs no routing at all"


def test_only_the_adapters_of_the_call_count(folder):
    model = transformers.LlamaForCausalLM.from_pretrained(folder)
    model = lora_on(model, ["q_proj", "v_proj"], ["default", "second"])
    for name in ("third", "fourth"):
        model.add_adapter(name, LoraConfig(r = 2, target_modules = TARGETS, task_type = "CAUSAL_LM"))
    covers = _mixed_adapters._covers_the_model
    assert covers(model, {"third", "fourth", "__base__"}) and covers(model, {"third"})
    assert not covers(model, {"default", "second", "__base__"})


@pytest.mark.parametrize("name", ["Llama", "Gemma3", "Gemma4", "Qwen3_5", "Qwen3_5Moe", "Mistral3", "GptOss"])  # fmt: skip
def test_our_default_lora_covers_the_language_model(monkeypatch, name):
    """Real sizes without weights; a vision or audio tower has no LoRA when loaded as text. On a hybrid model
    it reaches half of the layers, and one mixed batch is faster (Qwen3.5-4B on an RTX 3060) if PEFT takes one."""
    config = getattr(transformers, name + "Config", None)
    if config is None:
        pytest.skip(f"transformers {transformers.__version__} has no {name}")
    kinds = ("ForConditionalGeneration", "ForCausalLM")
    cls = next(
        getattr(transformers, name + kind) for kind in kinds if hasattr(transformers, name + kind)
    )
    with torch.device("meta"):
        model, few = cls(config()), cls(config())
    stamps = dict(_saved_temp_tokenizer = None, _unsloth_new_model_path = True, max_seq_length = 128)
    vars(model).update(stamps)  # as from_pretrained does
    ready = staticmethod(lambda model, *args, **kwargs: model)  # it only prepares training
    monkeypatch.setattr(unsloth.models.vision.FastBaseModel, "post_patch_model", ready)
    model = unsloth.FastLanguageModel.get_peft_model(
        model, r = 2, use_gradient_checkpointing = False, random_state = None
    )
    assert _mixed_adapters._covers_the_model(model, {"default"}) == (name != "Qwen3_5")
    few = get_peft_model(few, LoraConfig(r = 2, target_modules = ["q_proj", "v_proj"]))
    assert not _mixed_adapters._covers_the_model(few, {"default"})


@pytest.mark.parametrize("name, kind", [("Qwen3_5", "mixed"), ("Qwen3_5Moe", "split")])
def test_rows_of_a_hybrid_model(split, monkeypatch, name, kind):
    """PEFT refuses the mixed batch on experts, so a MoE must keep one call per adapter."""
    if not hasattr(transformers, name + "ForCausalLM"):
        pytest.skip(f"transformers {transformers.__version__} has no {name}")
    sizes = dict(
        vocab_size = 96, hidden_size = 64, intermediate_size = 512, num_hidden_layers = 4, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
        linear_key_head_dim = 16, linear_value_head_dim = 16, linear_num_key_heads = 4, linear_num_value_heads = 4,
    )  # fmt: skip
    if name == "Qwen3_5Moe":
        if Version(peft.__version__) < Version("0.19"):
            pytest.skip("this PEFT allows one adapter with target_parameters")
        sizes |= dict(moe_intermediate_size = 256, shared_expert_intermediate_size = 64)
        sizes |= dict(num_experts = 8, num_experts_per_tok = 2)
    torch.manual_seed(0)
    model = getattr(transformers, name + "ForCausalLM")(
        getattr(transformers, name + "TextConfig")(**sizes)
    ).float()
    vars(model).update(_saved_temp_tokenizer = None, _unsloth_new_model_path = True, max_seq_length = 128)
    ready = staticmethod(lambda model, *args, **kwargs: model)
    monkeypatch.setattr(unsloth.models.vision.FastBaseModel, "post_patch_model", ready)
    model = unsloth.FastLanguageModel.get_peft_model(
        model, r = 4, use_gradient_checkpointing = False, random_state = None
    )
    model.add_adapter("second", copy.deepcopy(model.peft_config["default"]))
    for weight_name, weight in model.named_parameters():
        if "lora_" in weight_name:
            torch.nn.init.normal_(weight, std = 0.35)
    model.eval()
    inputs, kwargs = batch(4), settings(max_new_tokens = 8)
    for names in (["default", "second"] * 2, ["second"] * 4):
        before = split()
        out = model.generate(**inputs, adapter_names = names, **kwargs).tolist()
        took = kind if len(set(names)) == 2 else "split"
        assert split() == before | {took: before[took] + 1}
        own = one_call_each(model, names, inputs, **kwargs)
        assert all(tuple(row[: len(o)]) == o for row, o in zip(out, own))


HYBRID = dict(
    layer_types = ["linear_attention", "full_attention"], linear_num_key_heads = 2, linear_num_value_heads = 2,
    linear_key_head_dim = 16, linear_value_head_dim = 16, shared_expert_intermediate_size = 24,
)  # fmt: skip
EXPERTS = {
    "qwen3_moe": dict(num_experts = 4, decoder_sparse_step = 1),
    "qwen2_moe": dict(num_experts = 4, decoder_sparse_step = 1, shared_expert_intermediate_size = 24),
    "gpt_oss": dict(num_local_experts = 4),
    "glm4_moe": dict(n_routed_experts = 4, n_shared_experts = 1, first_k_dense_replace = 0),
    "olmoe": dict(num_experts = 4),
    "granitemoe": dict(num_local_experts = 4),
    "minimax_m2": dict(num_local_experts = 4),
    "gemma4_text": dict(enable_moe_block = True, num_experts = 4, top_k_experts = 2),
    "qwen3_5_moe_text": dict(num_experts = 4, **HYBRID),
    "qwen4_moe_text": dict(
        num_experts = 4, hc_count = 2, hc_lowrank = 8, ngram_vocab_size_base = 64, split_ngram_parts = 1,
        make_ngram_vocab_size_divisible_by = 8, heads_per_ngram = 1, ple_embed_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, indexer_head_dim = 16, **HYBRID,
    ),
}  # fmt: skip


def moe_with_adapters(kind, **lora):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if kind not in CONFIG_MAPPING:
        pytest.skip(f"this transformers has no {kind}")
    torch.manual_seed(0)
    config = CONFIG_MAPPING[kind](
        vocab_size = 96, hidden_size = 32, intermediate_size = 48, moe_intermediate_size = 24, num_hidden_layers = 2,
        num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, num_experts_per_tok = 2,
        max_position_embeddings = 64, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2, **EXPERTS[kind],
    )  # fmt: skip
    model = transformers.AutoModelForCausalLM.from_config(config).float()
    if not lora:
        from unsloth.models._utils import get_moe_target_modules, get_moe_target_parameters
        lora = dict(
            target_modules = TARGETS + get_moe_target_modules(model, TARGETS),
            target_parameters = get_moe_target_parameters(model, TARGETS),
        )
    model, names = get_peft_model(model, LoraConfig(r = 2, lora_alpha = 8, **lora)), ["default"]
    try:
        model.add_adapter("second", LoraConfig(r = 2, lora_alpha = 8, **lora))
        names.append("second")
    except ValueError:  # PEFT 0.18: one adapter with target_parameters
        names.append("__base__")
    for name, weight in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(weight, std = 0.3)
    return model.eval(), [names[0], names[1], names[1], names[0]]


@pytest.mark.parametrize("kind", EXPERTS)
def test_a_moe_with_lora_on_its_experts_answers_for_every_adapter(split, monkeypatch, kind):
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 1)
    model, names = moe_with_adapters(kind)
    if not _mixed_adapters._routed_lora(model):
        pytest.skip("our LoRA does not reach these experts on this transformers")
    inputs, kwargs = batch(4), settings(max_new_tokens = 5, eos_token_id = 95)
    out = model.generate(**inputs, adapter_names = names, **kwargs)
    assert split() == {"split": 1, "mixed": 0}
    own = one_call_each(model, names, inputs, **kwargs)
    assert [tuple(row[: len(o)]) for row, o in zip(out.tolist(), own)] == own
    model.set_adapter("default")
    alike = [tuple(row) for row in model.generate(**inputs, **kwargs).tolist()]
    assert alike != own, "the adapters must give different answers"
    monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    with pytest.raises(ValueError, match = "adapter"):
        model.generate(**inputs, adapter_names = names, **kwargs)


@pytest.mark.parametrize("kind, calls", [("qwen2_moe", 1), ("glm4_moe", 0)])
def test_lora_on_a_shared_expert_only(split, monkeypatch, kind, calls):
    """Qwen hands its shared expert the tokens of all rows in one list, GLM the rows."""
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 1)
    model, names = moe_with_adapters(kind, target_modules = r".*shared_expert.*(gate|up|down)_proj")
    inputs, kwargs = batch(4), settings(max_new_tokens = 5, eos_token_id = 95)
    out = model.generate(**inputs, adapter_names = names, **kwargs)
    assert split() == {"split": calls, "mixed": 1}
    own = one_call_each(model, names, inputs, **kwargs)
    assert [tuple(row[: len(o)]) for row, o in zip(out.tolist(), own)] == own


SHARED = dict(target_modules = r".*shared_expert.*(gate|up|down)_proj")


@pytest.mark.parametrize("prompt", [PROMPT, 1])
def test_a_refused_batch_samples_as_if_it_never_ran(split, monkeypatch, prompt):
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 1)
    model, names = moe_with_adapters("qwen2_moe", **SHARED)
    ids = batch(4)["input_ids"][:, -prompt:].clamp(min = 12)
    inputs = dict(input_ids = ids, attention_mask = torch.ones_like(ids))
    kwargs = settings(max_new_tokens = 6, do_sample = True, use_cache = False, eos_token_id = 95)
    outs, ends = [], []
    for routed in (False, True):
        monkeypatch.setattr(_mixed_adapters, "_routed_lora", lambda model: routed)
        torch.manual_seed(5)
        outs.append(model.generate(**inputs, adapter_names = names, **kwargs))
        ends.append(torch.get_rng_state())
    assert split() == {"split": 2, "mixed": 1}
    assert torch.equal(*outs) and torch.equal(*ends)


def test_a_refused_batch_leaves_no_static_cache(split, monkeypatch):
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 1)
    model, names = moe_with_adapters("qwen2_moe", **SHARED)
    inputs, kwargs = batch(4), settings(max_new_tokens = 5, eos_token_id = 95)
    own = one_call_each(model, names, inputs, **kwargs)
    kwargs["cache_implementation"] = "static"
    out = model.generate(**inputs, adapter_names = names, **kwargs)
    assert split() == {"split": 1, "mixed": 1}
    assert [tuple(row) for row in out.tolist()] == own
    monkeypatch.setenv("UNSLOTH_SPLIT_ADAPTER_ROWS", "0")
    with pytest.raises(ValueError, match = "adapter_names"):
        model.generate(**inputs, adapter_names = names, **kwargs)
    assert len(model.generate(**inputs, **kwargs)) == 4


@pytest.mark.parametrize("text, calls", [("boom", 1), ("Length of `adapter_names`", 2)])
def test_an_error_is_raised_as_it_is_and_the_retry_runs_once(model, monkeypatch, text, calls):
    monkeypatch.setattr(_mixed_adapters, "_most_adapters", lambda *args: 1)
    error, seen, before = ValueError(text), [], state(model)

    def fails(self, **kwargs):
        seen.append("adapter_names" in kwargs)
        raise error

    with pytest.raises(ValueError) as raised:
        _mixed_adapters._generate_per_adapter(fails)(
            model, **batch(4), adapter_names = NAMES["2 adapters"][:4], **settings()
        )
    assert raised.value is error and seen == [True, False][:calls]
    assert state(model) == before
