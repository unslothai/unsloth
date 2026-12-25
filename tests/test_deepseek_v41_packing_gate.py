# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""SFT padding-free / packing and GRPO packed forwards stay on for Unsloth's native DeepSeek-V4.1 port, which moves
every packed document to its own row before the engram hash and the compressors run. transformers' deepseek_v4
(row-wide compressors) and any unverified deepseek_v41 implementation stay refused."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

try:
    import unsloth.trainer as trainer_module
except ImportError:
    import unsloth
    if getattr(unsloth, "DEVICE_TYPE", None) != "mlx":
        raise
    pytest.skip(
        reason = "unsloth.trainer is the MLX shim on MLX installs; this gate is CUDA / CPU only",
        allow_module_level = True,
    )

from real_accelerator import has_real_cuda  # noqa: E402
from unsloth.models.deepseek_v41 import transformers_has_deepseek_v41  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402
from unsloth.models.deepseek_v41.configuration import DeepseekV41Config  # noqa: E402
from unsloth.utils import packing  # noqa: E402

RL_SOURCE = Path(packing.__file__).resolve().parents[1] / "models" / "rl_replacements.py"

needs_native = pytest.mark.skipif(
    transformers_has_deepseek_v41(),
    reason = "transformers ships deepseek_v41; Unsloth's native port is not used",
)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "UNSLOTH_RETURN_LOGITS",
        "UNSLOTH_PADDING_CHOICE",
        "UNSLOTH_GRPO_SEQ_PACKING",
        "UNSLOTH_GRPO_ROUTING_REPLAY",
        "UNSLOTH_GRPO_ROUTING_REPLAY_R2",
        "WORLD_SIZE",
    ):
        monkeypatch.delenv(name, raising = False)


def _tiny_native(seed = 0):
    text = dict(
        vocab_size = 512,
        hidden_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 6,
        num_attention_heads = 2,
        head_dim = 32,
        qk_rope_head_dim = 8,
        q_lora_rank = 32,
        o_groups = 2,
        o_lora_rank = 16,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        sliding_window = 8,
        compress_ratios = [0, 0, 2, 2, 1, 1, 0],
        kv_source_layer_ids = [2, 4],
        index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4,
        candidate_topk_blocks = 4,
        candidate_block_size = 2,
        index_n_heads = 16,
        index_head_dim = 16,
        index_topk = 3,
        engram_layer_ids = [1, 4],
        engram_vocab_size = 101,
        engram_max_ngram_size = 3,
        engram_n_heads = 2,
        engram_head_dim = 32,
        engram_compressed_vocab_size = 97,
        num_nextn_predict_layers = 1,
        max_position_embeddings = 1024,
    )
    primes, offsets = dsv41.engram_layout(
        tuple(text["engram_layer_ids"]),
        text["engram_max_ngram_size"],
        text["engram_n_heads"],
        text["engram_vocab_size"],
    )
    text["engram_num_embeddings"] = [o[-1] + p[-1][-1] for o, p in zip(offsets, primes)]
    torch.manual_seed(seed)
    model = dsv41.DeepseekV41ForCausalLM(DeepseekV41Config(text_config = text)).float()
    model.bind_token_map([i % 97 for i in range(512)])
    for rows, layer_id in zip(text["engram_num_embeddings"], text["engram_layer_ids"]):
        model.model.set_engram_table(layer_id, torch.randn(rows, text["engram_head_dim"]) * 0.5)
    for layer in model.model.layers:
        if layer.engram is not None:
            layer.engram.clamp_value = 1e-2
    return model.eval()


def _blind(name):
    return type(name, (torch.nn.Module,), {})()


class _StubTrainer:
    def __init__(
        self,
        model = None,
        args = None,
        **kwargs,
    ):
        self.model = model
        self.args = args


def _sft(
    monkeypatch,
    model,
    processing_class = SimpleNamespace(pad_token_id = 0),
    trainer_class = None,
    train_dataset = None,
    eval_dataset = None,
    **overrides,
):
    args = SimpleNamespace(packing = False, padding_free = None, max_length = 64, eval_packing = None)
    for key, value in overrides.items():
        setattr(args, key, value)
    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)
    module = SimpleNamespace(SFTTrainer = trainer_class or type("SFTTrainer", (_StubTrainer,), {}))
    trainer_module._patch_sft_trainer_auto_packing(module)
    # The composite V4.1 config reads as a VLM; a text tokenizer keeps the processor gates out of the way.
    extra = {
        key: value
        for key, value in (("train_dataset", train_dataset), ("eval_dataset", eval_dataset))
        if value is not None
    }
    module.SFTTrainer(model = model, args = args, processing_class = processing_class, **extra)
    return args


def _grpo_check():
    tree = ast.parse(RL_SOURCE.read_text(encoding = "utf-8"))
    names = (
        "_unsloth_grpo_refuse_boundary_blind_packing",
        "_unsloth_grpo_packing_leaks",
        "_unsloth_grpo_enable_packed_varlen",
    )
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"os": os, "torch": torch, "UNSLOTH_ENABLE_LOGGING": False}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(RL_SOURCE), "exec"), namespace)
    return namespace["_unsloth_grpo_refuse_boundary_blind_packing"]


def _grpo_trainer():
    return SimpleNamespace(
        accelerator = SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m)
    )


@needs_native
def test_native_port_is_not_a_packing_blocker():
    model = _tiny_native()
    names = {type(m).__name__ for m in model.modules()}
    assert {"DeepseekV41NgramHashState", "DeepseekV41Compressor"} <= names
    assert packing.packing_boundary_blocker(model, ("deepseek_v41", "deepseek_v41_text")) is None
    # a string model id resolves to the native port when transformers has no deepseek_v41
    assert (
        packing.packing_boundary_blocker("org/repo", ["deepseek_v41", "deepseek_v41_text"]) is None
    )


def test_deepseek_v4_and_unverified_v41_implementations_stay_blocked(monkeypatch):
    assert packing.packing_boundary_blocker("org/repo", ["deepseek_v4"]) == "deepseek_v4"
    # A module with the V4.1 names but no per-document relayout (another implementation) mixes documents.
    for name in ("DeepseekV41NgramHashState", "DeepseekV41Compressor"):
        holder = torch.nn.Sequential(torch.nn.Linear(2, 2), _blind(name))
        assert packing.packing_boundary_blocker(holder) == name
        holder.config = SimpleNamespace(model_type = "deepseek_v41")
        assert packing.packing_boundary_blocker(holder, ("deepseek_v41",)) == name
    plain = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert packing.packing_boundary_blocker(plain, ("deepseek_v41",)) == "deepseek_v41"
    # transformers shipping its own deepseek_v41: that model is not verified, so packing stays off.
    import importlib.util

    real = importlib.util.find_spec

    def fake(name, *args, **kwargs):
        if name == "transformers.models.deepseek_v41":
            return SimpleNamespace(name = name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake)
    assert (
        packing.packing_boundary_blocker("org/repo", ["deepseek_v41_text"]) == "deepseek_v41_text"
    )
    # A loaded native port still splits rows per document, whatever transformers ships.
    native = _tiny_native()
    assert packing.packing_boundary_blocker(native, ("deepseek_v41",)) is None


def test_native_port_says_it_splits_packed_rows_per_document():
    # GRPO's packed forwards skip their sliding-window length cap only for models that carry this marker.
    model = _tiny_native()
    assert model._unsloth_packed_rows_per_document is True
    assert model.model._unsloth_packed_rows_per_document is True
    assert packing.packs_rows_per_document(model) is True
    assert packing.packs_rows_per_document(torch.nn.Linear(2, 2)) is False
    assert packing.packs_rows_per_document("org/repo") is False


@needs_native
def test_sft_keeps_padding_free_and_packing_on_for_the_native_port(monkeypatch, capsys):
    model = _tiny_native()
    args = _sft(monkeypatch, model)
    assert args.padding_free is True
    assert "mixes tokens across packed documents" not in capsys.readouterr().out
    args = _sft(monkeypatch, model, padding_free = True)
    assert args.padding_free is True
    args = _sft(monkeypatch, model, packing = True)
    assert args.packing is True


@needs_native
def test_multi_gpu_sft_keeps_padding_free_but_not_dataset_packing(monkeypatch):
    # Ranks relayout a whole batch in one forward: packed rows of many short documents would pad past memory.
    monkeypatch.setattr(packing, "_ranks_run_collectives", lambda: True)
    model = _tiny_native()
    args = _sft(monkeypatch, model, packing = True)
    assert args.packing is False
    assert args.padding_free is not False
    args = _sft(monkeypatch, model, padding_free = True)
    assert args.padding_free is True
    monkeypatch.setattr(packing, "_ranks_run_collectives", lambda: False)
    assert _sft(monkeypatch, model, packing = True).packing is True


@needs_native
def test_packing_needs_a_packer_that_keeps_document_lengths(monkeypatch):
    # The model splits documents on the position_ids resets the packer's document lengths produce.
    model = _tiny_native()
    args = _sft(monkeypatch, model, packing = True, packing_strategy = "wrapped")
    assert args.packing is False
    assert _sft(monkeypatch, model, packing = True, packing_strategy = "bfd").packing is True
    monkeypatch.setattr(packing, "_packer_keeps_document_lengths", lambda strategy: False)
    assert _sft(monkeypatch, model, packing = True).packing is False


@needs_native
def test_eval_packing_follows_train_packing(monkeypatch):
    # Without packing the eval collator emits no position resets: eval rows would read as one document.
    model = _tiny_native()
    assert _sft(monkeypatch, model, eval_packing = True).eval_packing is False
    assert _sft(monkeypatch, model, packing = True, eval_packing = True).eval_packing is True


@needs_native
def test_auto_processor_keeps_the_text_only_native_port_packable(monkeypatch):
    model = _tiny_native()
    args = _sft(monkeypatch, model, processing_class = None, packing = True)
    assert args.packing is True


@needs_native
def test_blocked_packing_also_turns_eval_packing_off(monkeypatch):
    # A blocked trainer (here: eval logits wanted) still lets TRL pack the eval set unless eval_packing is cleared.
    model = _tiny_native()
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    args = _sft(monkeypatch, model, packing = True, eval_packing = True)
    assert args.packing is False
    assert args.eval_packing is False


@needs_native
def test_dataset_packing_caps_each_relayout_forward_at_the_input_tokens(monkeypatch):
    # A long document beside short ones in one packed row: no 8 x longest widening.
    assert packing.relayout_groups([1010] + [2] * 7, 1024, min_rows = 1) == [[0], list(range(1, 8))]
    assert packing.relayout_groups([1010] + [2] * 7, 1024) == [list(range(8))]
    model = _tiny_native()
    _sft(monkeypatch, model, packing = True)
    assert model.model._unsloth_relayout_min_rows == 1
    _sft(monkeypatch, model, padding_free = True)
    assert getattr(model.model, "_unsloth_relayout_min_rows", None) is None


@needs_native
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a second device for the hidden states")
def test_relayout_scatters_hidden_states_from_another_device():
    # A device map can leave the decoder's last hidden state on another device than the embeddings (a GPU mask
    # cannot index a tensor on another device).
    text = _tiny_native().model.cuda()
    lengths = [5, 3, 7]
    ids = torch.randint(
        0, 512, (1, sum(lengths)), generator = torch.Generator().manual_seed(3)
    ).cuda()
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
    want = text(input_ids = ids, position_ids = pos, output_hidden_states = True)
    forward = type(text).forward

    def elsewhere(self, *args, **kwargs):
        out = forward(self, *args, **kwargs)
        if kwargs.get("position_ids") is None and kwargs.get("attention_mask") is not None:
            out.last_hidden_state = out.last_hidden_state.cpu()
            out.hidden_states = tuple(h.cpu() for h in out.hidden_states)
        return out

    type(text).forward = elsewhere
    try:
        got = text(input_ids = ids, position_ids = pos, output_hidden_states = True)
    finally:
        type(text).forward = forward
    assert got.last_hidden_state.device.type == "cpu"
    torch.testing.assert_close(got.last_hidden_state, want.last_hidden_state.cpu())
    for a, b in zip(got.hidden_states, want.hidden_states):
        torch.testing.assert_close(a, b.cpu())


def _string_sft(
    monkeypatch,
    auto_map,
    loaded,
    resolvable = True,
    processing_class = SimpleNamespace(pad_token_id = 0),
    datasets = None,
    **overrides,
):
    config = DeepseekV41Config() if resolvable else None
    if auto_map:
        config.auto_map = {"AutoModelForCausalLM": "modeling_remote.DeepseekV41ForCausalLM"}
    monkeypatch.setattr(trainer_module, "_resolve_string_model_config", lambda model, args: config)
    monkeypatch.setattr(trainer_module, "_resolve_string_model_class", lambda *a: None)
    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)

    class Loads(_StubTrainer):
        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            super().__init__(model = loaded, args = args)

    args = SimpleNamespace(
        packing = True,
        padding_free = None,
        max_length = 64,
        eval_packing = None,
        model_init_kwargs = {"trust_remote_code": True},
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    module = SimpleNamespace(SFTTrainer = Loads)
    trainer_module._patch_sft_trainer_auto_packing(module)
    module.SFTTrainer(
        model = "org/v41", args = args, processing_class = processing_class, **(datasets or {})
    )
    return args


@needs_native
def test_remote_code_v41_by_name_is_not_packed(monkeypatch):
    # trust_remote_code with an auto_map loads the checkpoint's own classes, not the native port.
    remote = _tiny_native()
    for module in remote.modules():
        module._unsloth_packed_rows_per_document = False
    assert _string_sft(monkeypatch, auto_map = True, loaded = remote).packing is False
    # Without an auto_map the check runs again on the model the trainer loaded.
    with pytest.raises(ValueError, match = "mixes tokens across packed documents"):
        _string_sft(monkeypatch, auto_map = False, loaded = remote)
    native = _tiny_native()
    assert _string_sft(monkeypatch, auto_map = False, loaded = native).packing is True
    # TRL loading the tokenizer itself: the native port by name is still text only.
    assert (
        _string_sft(
            monkeypatch, auto_map = False, loaded = _tiny_native(), processing_class = None
        ).packing
        is True
    )
    # The loaded native port gets the dataset-packing relayout cap too.
    assert native.model._unsloth_relayout_min_rows == 1
    # Known only once loaded: a packer without document lengths, or eval packing beside unpacked training.
    keeps = packing._packer_keeps_document_lengths
    monkeypatch.setattr(packing, "_packer_keeps_document_lengths", lambda strategy: False)
    with pytest.raises(ValueError, match = "cannot pack here"):
        _string_sft(monkeypatch, auto_map = False, loaded = _tiny_native(), resolvable = False)
    monkeypatch.setattr(packing, "_packer_keeps_document_lengths", keeps)
    with pytest.raises(ValueError, match = "cannot pack here"):
        _string_sft(
            monkeypatch,
            auto_map = False,
            loaded = _tiny_native(),
            resolvable = False,
            packing = False,
            padding_free = False,
            eval_packing = True,
        )
    # No config before loading: the loaded model's own model type still decides.
    with pytest.raises(ValueError, match = "mixes tokens across packed documents"):
        _string_sft(monkeypatch, auto_map = False, loaded = remote, resolvable = False)


@needs_native
def test_padding_free_alignment_tail_is_not_split_into_documents():
    # pad_to_multiple_of fills the row's tail with position 0s; packed_seq_lengths says where documents end.
    model = _tiny_native()
    lengths = [9, 2]
    tail = 5
    ids = torch.randint(
        1, 512, (1, sum(lengths) + tail), generator = torch.Generator().manual_seed(4)
    )
    pos = torch.cat(
        [torch.arange(n) for n in lengths] + [torch.zeros(tail, dtype = torch.long)]
    ).unsqueeze(0)
    rows = []
    forward = type(model.model).forward

    def counting(self, *args, **kwargs):
        if kwargs.get("position_ids") is None and kwargs.get("attention_mask") is not None:
            rows.append(kwargs["inputs_embeds"].shape[0])
        return forward(self, *args, **kwargs)

    type(model.model).forward = counting
    try:
        got = model(
            input_ids = ids, position_ids = pos, packed_seq_lengths = torch.tensor(lengths)
        ).logits
    finally:
        type(model.model).forward = forward
    assert rows == [2]
    real = sum(lengths)
    want = model(input_ids = ids[:, :real], position_ids = pos[:, :real]).logits
    torch.testing.assert_close(got[:, :real], want, rtol = 1e-5, atol = 1e-5)
    # Batch-shaped lengths read the same.
    shaped = model(
        input_ids = ids, position_ids = pos, packed_seq_lengths = torch.tensor([lengths])
    ).logits
    torch.testing.assert_close(shaped, got)


@needs_native
def test_lengths_that_miss_a_document_keep_every_segment():
    # A dispatcher slicing packed_seq_lengths ([4, 4] -> [4]) must not drop the second document.
    model = _tiny_native()
    lengths = [4, 4]
    ids = torch.randint(1, 512, (1, 8), generator = torch.Generator().manual_seed(8))
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    full = model(input_ids = ids, position_ids = pos).logits
    sliced = model(input_ids = ids, position_ids = pos, packed_seq_lengths = torch.tensor([4])).logits
    torch.testing.assert_close(sliced, full)
    assert sliced[0, 4:].abs().sum() > 0
    # A left-padded row's live token sits past the lengths' sum: not an alignment tail.
    mask = torch.tensor([[0, 0, 0, 0, 1]])
    left = model(
        input_ids = ids[:, :5],
        attention_mask = mask,
        position_ids = torch.zeros(1, 5, dtype = torch.long),
        packed_seq_lengths = torch.tensor([1]),
    ).logits
    assert left[0, 4].abs().sum() > 0


@needs_native
def test_packed_rows_report_the_tokens_their_layers_get():
    model, told, seen = _tiny_native(), [], []
    model.model._unsloth_on_relayout = told.append
    model.model.layers[0].register_forward_pre_hook(
        lambda module, args: seen.append(args[0].shape[0] * args[0].shape[1])
    )
    positions = torch.cat([torch.arange(n) for n in [31] + [2] * 20])[None]
    with torch.no_grad():
        model(input_ids = torch.ones_like(positions), position_ids = positions, use_cache = False)
    assert len(seen) == 2 and told == [sum(seen)]


@needs_native
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU beside the CPU token ids")
def test_relayout_reads_token_ids_from_another_device():
    text = _tiny_native().model.cuda()
    lengths = [4, 6]
    ids = torch.randint(0, 512, (1, sum(lengths)), generator = torch.Generator().manual_seed(6))
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
    embeds = text.embed_tokens(ids.cuda())
    got = text(input_ids = ids, inputs_embeds = embeds, position_ids = pos).last_hidden_state
    want = text(input_ids = ids.cuda(), inputs_embeds = embeds, position_ids = pos).last_hidden_state
    torch.testing.assert_close(got, want)


@needs_native
def test_packing_fallback_also_unpacks_eval_and_drops_the_relayout_cap(monkeypatch):
    # TRL refusing packing at __init__: the retry runs unpacked, so eval packing and the packed cap go too.
    class RefusesPackingOnce(_StubTrainer):
        calls = 0

        def __init__(
            self,
            model = None,
            args = None,
            **kwargs,
        ):
            type(self).calls += 1
            if type(self).calls == 1:
                raise ValueError("packing is not supported for this setup")
            super().__init__(model = model, args = args)

    model = _tiny_native()
    args = _sft(
        monkeypatch, model, trainer_class = RefusesPackingOnce, packing = True, eval_packing = True
    )
    assert RefusesPackingOnce.calls == 2
    assert args.packing is False
    assert args.eval_packing is False
    assert getattr(model.model, "_unsloth_relayout_min_rows", None) is None


@needs_native
def test_schema_less_text_dataset_keeps_the_native_port_packable(monkeypatch):
    # The composite config reads as a VLM; a dataset without column names must not read as images for it.
    model = _tiny_native()
    rows = [{"text": "a b c"}, {"text": "d e"}]
    assert _sft(monkeypatch, model, train_dataset = rows, packing = True).packing is True


def _grpo_sliding_window_gate():
    import textwrap

    lines = RL_SOURCE.read_text(encoding = "utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("_pk_sw = getattr("))
    end = next(
        i
        for i in range(start, len(lines))
        if lines[i].strip().startswith("# Skip the packed forward")
    )
    code = compile(textwrap.dedent("\n".join(lines[start:end])), "pk_sw", "exec")

    def run(model, maxseg):
        scope = {"unwrapped_model": model, "_pk_maxseg": maxseg}
        exec(code, {}, scope)
        return scope["_pk_sw_ok"]

    return run


def test_grpo_nograd_packing_skips_the_sliding_window_cap_only_for_per_document_models():
    gate = _grpo_sliding_window_gate()
    windowed = SimpleNamespace(config = SimpleNamespace(sliding_window = 128))
    assert gate(windowed, 100) is True
    assert gate(windowed, 300) is False
    assert gate(SimpleNamespace(config = SimpleNamespace(sliding_window = None)), 300) is True
    marked = SimpleNamespace(config = windowed.config, _unsloth_packed_rows_per_document = True)
    assert gate(marked, 300) is True
    unmarked = SimpleNamespace(config = windowed.config, _unsloth_packed_rows_per_document = False)
    assert gate(unmarked, 300) is False


@needs_native
def test_streaming_datasets_stay_padded(monkeypatch):
    # Accelerate dispatches streaming batches by slicing packed_seq_lengths with the rows: no padding-free.
    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            yield {"input_ids": [1, 2, 3]}

    model = _tiny_native()
    args = _sft(monkeypatch, model, train_dataset = Stream(), padding_free = True)
    assert args.padding_free is False
    assert args.packing is False
    # Accelerate dispatch slices map-style batches the same way.
    args = _sft(
        monkeypatch,
        _tiny_native(),
        padding_free = True,
        accelerator_config = {"dispatch_batches": True, "split_batches": True},
    )
    assert args.padding_free is False
    # Named eval splits.
    args = _sft(monkeypatch, _tiny_native(), eval_dataset = {"val": Stream()}, padding_free = True)
    assert args.padding_free is False
    assert trainer_module._is_streaming_dataset({"val": Stream()}) is True
    assert trainer_module._is_streaming_dataset({"val": [1]}) is False
    # Named model whose config resolves only after loading.
    with pytest.raises(ValueError, match = "streaming dataset"):
        _string_sft(
            monkeypatch,
            auto_map = False,
            loaded = _tiny_native(),
            resolvable = False,
            packing = False,
            padding_free = True,
            datasets = {"train_dataset": Stream()},
        )


@needs_native
def test_grpo_keeps_packed_forwards_on_for_the_native_port():
    model = _tiny_native()
    _grpo_check()(_grpo_trainer(), model)
    assert model.__dict__["_unsloth_packing_boundary_checked"] is True
    assert getattr(model, "_unsloth_seq_packing_grad_ok", True) is True
    assert getattr(model, "_unsloth_seq_packing_nograd_ok", True) is True
    # Scorer bins are token-capped: relayout groups stay within the packed row's tokens.
    assert model.model._unsloth_relayout_min_rows == 1


@needs_native
def test_packed_row_logps_and_grads_equal_per_document_runs():
    """What packing changes for training: per-token log-probs and LoRA-free full grads of a packed row equal
    the per-document runs, and editing one document moves no other."""
    model = _tiny_native().train()
    lengths = [1, 8, 9, 2, 17, 5]
    gen = torch.Generator().manual_seed(5)
    docs = [torch.randint(0, 512, (n,), generator = gen) for n in lengths]
    starts = [sum(lengths[:k]) for k in range(len(lengths))]
    ids = torch.cat(docs).unsqueeze(0)
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)

    def logps(logits, targets):
        return torch.log_softmax(logits.float(), -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    model.zero_grad(set_to_none = True)
    logits = model(input_ids = ids, position_ids = pos).logits[0]
    packed = [
        logps(logits[lo : lo + n - 1], ids[0, lo + 1 : lo + n]) for lo, n in zip(starts, lengths)
    ]
    (-sum(p.sum() for p in packed)).backward()
    want = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none = True)
    for doc, got_packed in zip(docs, packed):
        alone = logps(model(input_ids = doc.unsqueeze(0)).logits[0, :-1], doc[1:])
        torch.testing.assert_close(got_packed.detach(), alone.detach(), rtol = 1e-5, atol = 1e-5)
        (-alone.sum()).backward()
    got = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    assert got.keys() == want.keys()
    # atol: float32 sums run in another order, up to 3.5e-6 apart on torch 2.16.
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 1e-4, atol = 1e-5, msg = name)


def test_relayout_groups_bound_the_padding_of_many_packed_documents():
    # One long document among many short ones: a single relayout would pad all 33 to 64 (2112 tokens for 128).
    lengths = [64] + [2] * 32
    groups = packing.relayout_groups(lengths, budget = 128)
    assert sorted(k for g in groups for k in g) == list(range(len(lengths)))
    for group in groups:
        width = max(lengths[k] for k in group)
        assert len(group) * width <= max(128, packing.RELAYOUT_MIN_ROWS * width)
    assert (
        sum(len(g) * max(lengths[k] for k in g) for g in groups)
        <= 128 + packing.RELAYOUT_MIN_ROWS * 64
    )
    # A padding-free batch (a few documents in one row) and left-padded or plain batches stay one forward.
    # Rows keep their input order (routing replay and the expert-parallel pad mask read that layout).
    assert packing.relayout_groups([300, 20, 45, 7, 120, 9, 64, 3], budget = 568) == [
        [0, 1, 2, 3, 4, 5, 6, 7]
    ]
    assert packing.relayout_groups([7, 3, 9, 9], budget = 4 * 9) == [[0, 1, 2, 3]]
    assert all(g == sorted(g) for g in groups)


def test_relayout_stays_one_forward_across_distributed_ranks(monkeypatch):
    # Ranks with other document lengths must run the same number of forwards (expert all-to-all, FSDP all-gather).
    lengths = [64] + [2] * 32
    assert len(packing.relayout_groups(lengths, budget = 128)) > 1
    monkeypatch.setattr(packing, "_ranks_run_collectives", lambda: True)
    assert packing.relayout_groups(lengths, budget = 128) == [list(range(len(lengths)))]


@pytest.mark.parametrize("env", ["UNSLOTH_GRPO_ROUTING_REPLAY", "UNSLOTH_GRPO_ROUTING_REPLAY_R2"])
def test_routing_replay_keeps_the_native_port_unpacked(monkeypatch, env):
    model = _tiny_native()
    assert packing.packing_boundary_blocker(model, ("deepseek_v41",)) is None
    monkeypatch.setenv(env, "1")
    assert packing.packing_boundary_blocker(model, ("deepseek_v41",)) is not None
    assert packing.packing_boundary_blocker("unsloth/x", ("deepseek_v41",)) is not None


@needs_native
def test_packed_row_split_into_several_relayout_forwards_matches_per_document_runs():
    model = _tiny_native().train()
    lengths = [30, 2, 3, 1, 2, 4, 2, 3, 1, 2, 5, 2, 3]
    assert len(packing.relayout_groups(lengths, sum(lengths))) > 1
    gen = torch.Generator().manual_seed(7)
    docs = [torch.randint(0, 512, (n,), generator = gen) for n in lengths]
    starts = [sum(lengths[:k]) for k in range(len(lengths))]
    ids = torch.cat(docs).unsqueeze(0)
    pos = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    calls = []
    forward = type(model.model).forward

    def counting(self, *args, **kwargs):
        calls.append(kwargs.get("position_ids") is None)
        return forward(self, *args, **kwargs)

    type(model.model).forward = counting
    try:
        out = model(input_ids = ids, position_ids = pos, output_hidden_states = True)
    finally:
        type(model.model).forward = forward
    assert calls.count(True) > 1  # several relayout forwards
    assert len(out.hidden_states) == model.config.get_text_config().num_hidden_layers + 1
    for doc, lo in zip(docs, starts):
        alone = model(input_ids = doc.unsqueeze(0)).logits[0]
        torch.testing.assert_close(out.logits[0, lo : lo + len(doc)], alone, rtol = 1e-5, atol = 1e-5)


def test_relayout_grouping_lives_outside_the_compiled_modeling_module():
    # Unsloth's compiler swaps module-level helpers of modeling.py for fullgraph compiled copies; the grouping sorts
    # Python ints, which Dynamo traces as symbolic and cannot sort.
    assert not hasattr(dsv41, "relayout_groups")
    assert callable(packing.relayout_groups)


def test_a_leftover_document_shares_its_forward():
    # torch.compile builds a second set of graphs for one-row batches.
    assert packing.relayout_groups([43, 36, 43, 42], 164, min_rows = 1) == [[0, 2], [1, 3]]
    assert packing.relayout_groups([9, 9, 9, 8, 8, 7], 27, min_rows = 1) == [[0, 1, 2], [3, 4, 5]]
    assert packing.relayout_groups([20, 20, 20, 13, 13, 9], 60, min_rows = 1) == [
        [0, 1, 2],
        [3, 4, 5],
    ]
    # A document that fills a forward of its own needs those graphs anyway.
    assert packing.relayout_groups([50, 8, 8, 8, 8, 8, 8, 8, 8, 8], 60, min_rows = 1)[0] == [0]
    for lengths in ([30, 29, 28, 27, 26, 25, 24], [12] * 9 + [3], [40, 30, 20, 10], [7, 7, 7, 5]):
        budget = sum(lengths)
        for budget in (budget, budget // 2 + 1):
            groups = packing.relayout_groups(lengths, budget, min_rows = 1)
            assert sorted(k for g in groups for k in g) == list(range(len(lengths)))
            assert all(
                len(g) * max(lengths[k] for k in g) <= max(budget, max(lengths)) for g in groups
            )


def test_the_switch_restores_the_old_groups(monkeypatch):
    monkeypatch.setenv("UNSLOTH_RELAYOUT_SHARE_GRAPHS", "0")
    assert packing.relayout_groups([43, 36, 43, 42], 164, min_rows = 1) == [[0, 2, 3], [1]]


def _count_layer_compiles(model, batches):
    """Graphs torch.compile builds for the attention of every layer over these training batches."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    layers, per_batch = model.model.layers, []
    plain = [layer.self_attn.forward for layer in layers]
    for layer in layers:
        layer.self_attn.forward = torch.compile(
            layer.self_attn.forward, backend = backend, dynamic = True
        )
    try:
        for ids, positions in batches:
            before = len(graphs)
            model(input_ids = ids, position_ids = positions, use_cache = False).logits.sum().backward()
            per_batch.append(len(graphs) - before)
    finally:
        for layer, forward in zip(layers, plain):
            layer.self_attn.forward = forward
        torch._dynamo.reset()
    return per_batch


def _packed_ids(lengths, seed):
    ids = torch.randint(0, 512, (1, sum(lengths)), generator = torch.Generator().manual_seed(seed))
    return ids, torch.cat([torch.arange(n) for n in lengths])[None]


@needs_native
def test_document_lengths_do_not_build_new_graphs():
    model = _tiny_native().train()
    model.model._unsloth_relayout_min_rows = 1  # what GRPO and dataset packing set
    batches = [
        _packed_ids(n, k)
        for k, n in enumerate(([43, 43, 42, 36], [40, 39, 37, 36], [38, 37, 37, 32]))
    ]
    first, *later = _count_layer_compiles(model, batches)
    assert first and later == [0, 0]
    # A plain batch: odd and even widths (none equal to a layer width: dynamo would tie the two).
    rows = [(torch.randint(0, 512, (2, n)), None) for n in (41, 42, 45, 48)]
    first, *later = _count_layer_compiles(model, rows)
    assert first and later == [0, 0, 0]


@needs_native
def test_widened_rows_change_no_number():
    lengths = [23, 23, 22, 17]
    ids, positions = _packed_ids(lengths, 11)
    model = _tiny_native().train()
    model.model._unsloth_relayout_min_rows = 1
    assert model.model._row_multiple() == 2 and model.eval().model._row_multiple() == 1
    model.train()
    out = model(input_ids = ids, position_ids = positions, use_cache = False).logits
    out.float().pow(2).sum().backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none = True)
    model.model._row_multiple = lambda: 1
    start = 0
    for n in lengths:
        alone = model(input_ids = ids[:, start : start + n], use_cache = False).logits
        torch.testing.assert_close(out[:, start : start + n], alone, rtol = 1e-5, atol = 1e-5)
        alone.float().pow(2).sum().backward()
        start += n
    for name, p in model.named_parameters():
        if p.grad is not None:
            # Per weight, not per element: some gradients nearly cancel, and their rounding depends on the row layout
            # (also between two unpadded layouts). A padded token that reaches a real one changes far more.
            off = ((got[name] - p.grad).norm() / p.grad.norm().clamp_min(1e-12)).item()
            assert off < 1e-3, (name, off)


@needs_native
def test_rows_keep_their_width_where_a_table_follows_them(monkeypatch):
    from unsloth.models import ep_native

    model = _tiny_native().train()
    ids = torch.randint(0, 512, (2, 23))
    mask = torch.ones_like(ids)
    mask[1, 18:] = 0
    widths = []
    model.model.layers[0].register_forward_pre_hook(lambda m, args: widths.append(args[0].shape[1]))

    def width(mask = mask):
        model(input_ids = ids, attention_mask = mask, use_cache = False)
        return widths.pop()

    assert width() == width(mask.float()) == 24
    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY", "1")
        assert width() == 23
    with monkeypatch.context() as patch:
        patch.delitem(sys.modules, "unsloth.utils.packing")
        assert width() == 23
        assert "unsloth.utils.packing" not in sys.modules
    assert ep_native._install_padding_mask(model)
    kept = []
    model.model.layers[0].register_forward_pre_hook(
        lambda m, args: kept.append(ep_native._kept_rows(ids.numel(), ids.device))
    )
    with torch.no_grad():
        assert width() == 23
    assert torch.equal(kept[0], mask.bool().flatten())
    kept.clear()
    assert width() == 23
