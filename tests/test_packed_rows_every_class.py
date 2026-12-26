# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")
transformers = pytest.importorskip("transformers")
import torch.nn.functional as F  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

try:
    import unsloth.trainer as trainer_module  # noqa: E402
except ImportError:
    import unsloth
    if getattr(unsloth, "DEVICE_TYPE", None) != "mlx":
        raise
    pytest.skip("unsloth.trainer is the MLX shim here", allow_module_level = True)

VOCAB = 160
TEXT = dict(
    vocab_size = VOCAB,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 16,
)


def _attention(
    module,
    query,
    key,
    value,
    attention_mask,
    documents = None,
    **kwargs,
):
    groups = query.shape[1] // key.shape[1]
    key, value = (x.repeat_interleave(groups, dim = 1) for x in (key, value))
    size = query.shape[2]
    keep = torch.ones(size, size, dtype = torch.bool).tril()
    if documents is not None:
        keep = keep & (documents[:, None] == documents[None])
    out = F.scaled_dot_product_attention(query, key, value, attn_mask = keep)
    return out.transpose(1, 2).contiguous(), None


def _blind_flash(module, query, key, value, attention_mask, **kwargs):
    return _attention(module, query, key, value, attention_mask)


def _varlen_flash(
    module,
    query,
    key,
    value,
    attention_mask,
    position_ids = None,
    **kwargs,
):
    documents = None if position_ids is None else (position_ids[0] == 0).cumsum(0)
    return _attention(module, query, key, value, attention_mask, documents)


def _use_flash(model):
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None:
            config._attn_implementation_internal = "flash_attention_2"
    return model


def _llama(**kwargs):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(**TEXT, attn_implementation = "sdpa", **kwargs)
    return transformers.LlamaForCausalLM(config).float()


def _gemma3():
    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(
        **TEXT, query_pre_attn_scalar = 16, sliding_window = 512, attn_implementation = "sdpa"
    )
    return transformers.Gemma3ForCausalLM(config).float()


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RETURN_LOGITS", raising = False)
    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)


def _trainer(
    model,
    loaded = None,
    data_collator = None,
    **args,
):
    class _Stub:
        def __init__(
            self,
            model = None,
            args = None,
            data_collator = None,
            **kwargs,
        ):
            self.model, self.args, self.data_collator = loaded or model, args, data_collator

    module = SimpleNamespace(SFTTrainer = _Stub)
    trainer_module._patch_sft_trainer_auto_packing(module)
    args = SimpleNamespace(**{"packing": False, "padding_free": None, "max_length": 512, **args})
    ds = datasets.Dataset.from_dict({"input_ids": [[11, 12, 13], [14, 15]]})
    return module.SFTTrainer(
        model = model,
        args = args,
        train_dataset = ds,
        processing_class = object(),
        data_collator = data_collator,
    )


def _second_document_moves(model):
    generator = torch.Generator().manual_seed(1)
    a, a2, b = (torch.randint(10, VOCAB, (n,), generator = generator) for n in (12, 12, 9))
    position_ids = torch.cat([torch.arange(12), torch.arange(9)])[None]
    lengths = torch.tensor([12, 9], dtype = torch.int32)
    with torch.no_grad():
        first, second = (
            model(
                input_ids = torch.cat([x, b])[None],
                position_ids = position_ids,
                packed_seq_lengths = lengths,
                use_cache = False,
            ).logits[0, 12:]
            for x in (a, a2)
        )
    return float((first - second).abs().max())


@pytest.mark.parametrize(
    "asked", [{"packing": True}, {"padding_free": True}, {"padding_free": None}]
)
def test_a_known_class_whose_attention_ignores_documents_trains_on_padded_rows(monkeypatch, asked):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    model = _use_flash(_llama())
    assert _second_document_moves(model) > 1e-3
    trainer = _trainer(model, **asked)
    assert not trainer.args.packing and not trainer.args.padding_free


@pytest.mark.parametrize(
    "asked", [{"packing": True}, {"padding_free": True}, {"padding_free": None}]
)
def test_a_known_class_that_keeps_documents_apart_stays_packed(monkeypatch, asked):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _varlen_flash)
    model = _use_flash(_llama(attention_dropout = 0.5))
    trainer = _trainer(model, **asked)
    assert trainer.args.padding_free is True or trainer.args.packing
    assert all(layer.self_attn.attention_dropout == 0.5 for layer in model.model.layers)
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = 0.0
    assert _second_document_moves(model) < 1e-5


@pytest.mark.parametrize("compiled", [False, True], ids = ["transformers_class", "recompiled_class"])
@pytest.mark.parametrize("impl", ["flash_attention_2", "sdpa", "eager"])
def test_gemma3_never_trains_on_packed_rows_that_mix(monkeypatch, impl, compiled):
    from unsloth_zoo.temporary_patches import gemma

    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gemma3")
    attention = transformers.models.gemma3.modeling_gemma3.Gemma3Attention
    monkeypatch.setattr(attention, "forward", attention.forward)
    gemma.patch_Gemma3Attention_generic()
    model = _gemma3()
    if impl == "flash_attention_2":
        _use_flash(model)
    else:
        model.set_attn_implementation(impl)
    if compiled:
        cls = type(model)
        model.__class__ = type(
            cls.__name__, (cls,), {"__module__": "unsloth_compiled_module_gemma3"}
        )
    args = _trainer(model, packing = True).args
    mixes = _second_document_moves(model) > 1e-5
    assert bool(args.packing) is not mixes
    assert impl == "flash_attention_2" or args.packing


def test_packed_evaluation_alone_is_checked_too(monkeypatch):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    args = _trainer(_use_flash(_llama()), padding_free = False, eval_packing = True).args
    assert not args.eval_packing


def test_a_model_given_by_name_is_checked_once_it_is_loaded(monkeypatch):
    monkeypatch.setattr(trainer_module, "_resolve_string_model_config", lambda *a: _llama().config)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _varlen_flash)
    assert _trainer("name", loaded = _use_flash(_llama()), packing = True).args.packing
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    with pytest.raises(ValueError, match = "mixes tokens across packed documents"):
        _trainer("name", loaded = _use_flash(_llama()), packing = True)


@pytest.mark.parametrize(
    "asked", [{"packing": True}, {"padding_free": True}, {"padding_free": None}]
)
def test_a_check_that_cannot_run_keeps_padded_rows_and_says_why(monkeypatch, capsys, asked):
    def broken(module, *args, **kwargs):
        raise RuntimeError("the shards are not there yet")

    told = []
    monkeypatch.setattr(trainer_module.logger, "warning", told.append)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", broken)
    args = _trainer(_use_flash(_llama()), **asked).args
    assert not args.packing and not args.padding_free
    text = capsys.readouterr().out + "".join(told)
    assert "could not run: RuntimeError: the shards are not there yet" in text
    assert "mixes tokens" not in text


def test_dpo_says_why_the_check_could_not_run(monkeypatch):
    from unsloth import _packed_rows

    def broken(*args, **kwargs):
        raise RuntimeError("the shards are not there yet")

    told = []
    monkeypatch.setattr(_packed_rows.logger, "warning", told.append)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", broken)
    assert not trainer_module._dpo_padding_free_allowed(_use_flash(_llama()))
    assert "could not run: RuntimeError: the shards" in told[0] and "mixes tokens" not in told[0]


def test_the_verdict_follows_the_attention_implementation(monkeypatch):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    model = _llama()
    assert trainer_module._packed_rows_verdict(model, model.config) == "as_is"
    _use_flash(model)
    assert trainer_module._packed_rows_verdict(model, model.config) == "mixes"


def test_dpo_padding_free_is_checked_with_position_ids_alone(monkeypatch):
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _varlen_flash)
    assert trainer_module._dpo_padding_free_allowed(_use_flash(_llama()))
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    assert not trainer_module._dpo_padding_free_allowed(_use_flash(_llama()))


def test_residual_dropout_does_not_read_as_mixing():
    if not hasattr(transformers, "SeedOssConfig"):
        pytest.skip("transformers has no Seed-OSS")
    torch.manual_seed(0)
    config = transformers.SeedOssConfig(
        **TEXT, residual_dropout = 0.1, attention_dropout = 0.1, attn_implementation = "sdpa"
    )
    model = transformers.SeedOssForCausalLM(config).float()
    assert trainer_module._packed_rows_verdict(model, model.config) == "as_is"
    assert model.model.layers[0].self_attn.residual_dropout == 0.1


def test_float32_weights_are_checked_in_float16_on_a_card_without_bfloat16(monkeypatch):
    import inspect

    import unsloth.models.rl as rl

    asked = []

    class Parameter:
        dtype, device = torch.float32, SimpleNamespace(type = "cuda")

    class Stop(Exception):
        pass

    class Backbone:
        config = SimpleNamespace(vocab_size = VOCAB)

        def parameters(self):
            return iter([Parameter()])

        def modules(self):
            return iter(())

        def train(self):
            pass

        def __call__(self, **kwargs):
            raise Stop

    def autocast(
        device_type,
        dtype = None,
        enabled = True,
    ):
        asked.append((device_type, dtype))
        raise Stop

    monkeypatch.setattr(torch, "autocast", autocast)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    real_arange, real_tensor = torch.arange, torch.tensor
    drop = lambda kwargs: {k: v for k, v in kwargs.items() if k != "device"}
    monkeypatch.setattr(torch, "arange", lambda *a, **k: real_arange(*a, **drop(k)))
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: real_tensor(*a, **drop(k)))
    for supported, dtype in ((False, torch.float16), (True, torch.bfloat16)):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, _s = supported, **k: _s)
        with pytest.raises(Stop):
            inspect.unwrap(rl._packing_honored)(Backbone(), packed_lengths = True)
        assert asked.pop() == ("cuda", dtype)


def test_an_offloaded_embedding_is_checked_on_the_decoders_card(monkeypatch):
    import inspect

    import unsloth.models.rl as rl

    asked = []

    class Stop(Exception):
        pass

    class Backbone:
        config = SimpleNamespace(vocab_size = VOCAB, torch_dtype = torch.bfloat16)
        places = ("cpu", "cuda", "cuda")

        def parameters(self):
            places = (SimpleNamespace(type = place) for place in self.places)
            return iter([SimpleNamespace(dtype = torch.bfloat16, device = d) for d in places])

        def modules(self):
            return iter(())

        def train(self):
            pass

    def autocast(
        device_type,
        dtype = None,
        enabled = True,
    ):
        asked.append((device_type, enabled))
        raise Stop

    monkeypatch.setattr(torch, "autocast", autocast)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    real_arange, real_tensor = torch.arange, torch.tensor
    drop = lambda kwargs: {k: v for k, v in kwargs.items() if k != "device"}
    monkeypatch.setattr(torch, "arange", lambda *a, **k: real_arange(*a, **drop(k)))
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: real_tensor(*a, **drop(k)))
    for places, want in ((("cpu", "cuda"), ("cuda", True)), (("cpu", "cpu"), ("cpu", False))):
        Backbone.places = places
        with pytest.raises(Stop):
            inspect.unwrap(rl._packing_honored)(Backbone(), packed_lengths = True)
        assert asked.pop() == want


def _check_raises(monkeypatch, times = None):
    import unsloth.models.rl as rl

    calls, real = [], rl._packing_honored

    def raises(*args, **kwargs):
        calls.append(kwargs.get("autocast", True))
        if times is not None and kwargs.get("autocast") is False:
            return real(*args, **kwargs)
        raise RuntimeError("Expected all tensors to be on the same device")

    monkeypatch.setattr(rl, "_packing_honored", raises)
    monkeypatch.setattr(trainer_module.logger, "propagate", True)
    return calls


def _unlisted(model, module = "transformers.models.tiny"):
    cls = type(model)
    model.__class__ = type("TinyForCausalLM", (cls,), {"__module__": module})
    return model


ASKED = [{"packing": True}, {"padding_free": True}, {}]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("asked", ASKED)
def test_a_measured_class_stays_packed_when_the_check_cannot_run(
    monkeypatch, caplog, asked, compiled
):
    _check_raises(monkeypatch)
    model = _llama()
    if compiled:
        cls = type(model)
        model.__class__ = type(
            cls.__name__, (cls,), {"__module__": "unsloth_compiled_module_llama"}
        )
    with caplog.at_level("WARNING", logger = trainer_module.logger.name):
        args = _trainer(model, **asked).args
    assert all(getattr(args, name) is True for name in asked)
    assert args.padding_free is not False
    assert "mixes" not in caplog.text
    assert "could not be checked" in caplog.text and "same device" in caplog.text
    assert trainer_module._dpo_padding_free_allowed(_llama())


@pytest.mark.parametrize("asked", ASKED)
def test_a_class_that_leaks_is_not_packed_when_the_check_cannot_run(monkeypatch, caplog, asked):
    # Llama is listed, but this flash attention ignores the document borders.
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash)
    model = _use_flash(_llama())
    assert _second_document_moves(model) > 1e-3
    _check_raises(monkeypatch)
    with caplog.at_level("WARNING", logger = trainer_module.logger.name):
        args = _trainer(model, **asked).args
        assert not trainer_module._dpo_padding_free_allowed(model)
    assert not args.packing and not args.padding_free
    assert "could not be checked" in caplog.text and "same device" in caplog.text
    assert "UNSLOTH_PACK_UNCHECKED_ROWS=1" in caplog.text


@pytest.mark.parametrize("module", ["transformers.models.tiny", "transformers_modules.tiny"])
@pytest.mark.parametrize("asked", ASKED)
def test_an_unmeasured_class_is_packed_unchecked_only_when_the_user_forces_it(
    monkeypatch, asked, module
):
    _check_raises(monkeypatch)
    args = _trainer(_unlisted(_llama(), module), **asked).args
    assert not args.packing and not args.padding_free
    monkeypatch.setenv("UNSLOTH_PACK_UNCHECKED_ROWS", "1")
    args = _trainer(_unlisted(_llama(), module), **asked).args
    assert bool(args.packing or args.padding_free) is bool(asked)


@pytest.mark.parametrize("leaks", [False, True])
def test_a_check_that_fails_runs_again_without_autocast_and_that_answer_counts(monkeypatch, leaks):
    monkeypatch.setitem(
        ALL_ATTENTION_FUNCTIONS, "flash_attention_2", _blind_flash if leaks else _varlen_flash
    )
    calls = _check_raises(monkeypatch, times = 1)
    args = _trainer(_unlisted(_use_flash(_llama())), packing = True).args
    assert bool(args.packing) is not leaks
    assert calls[-1] is False


def test_the_vision_collator_pads_when_the_check_cannot_run(monkeypatch):
    monkeypatch.setattr(trainer_module, "_collator_packing_conflict", lambda *args: None)
    monkeypatch.setattr(trainer_module, "_unpacked_for_evaluation", lambda *args: None)
    collator = object.__new__(trainer_module.UnslothVisionDataCollator)
    collator._padding_free = True
    _check_raises(monkeypatch)
    _trainer(_llama(), data_collator = collator)
    assert collator.padding_free
    _trainer(_unlisted(_llama()), data_collator = collator)
    assert not collator.padding_free


def test_a_model_given_by_name_is_not_trained_on_unchecked_packed_rows(monkeypatch):
    monkeypatch.setattr(trainer_module, "_resolve_string_model_config", lambda *a: _llama().config)
    _check_raises(monkeypatch)
    with pytest.raises(ValueError, match = "could not be checked for packed rows"):
        _trainer("tiny/model", loaded = _unlisted(_llama()), packing = True)


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("away", ["offloaded", "zero3"])
def test_weights_that_are_not_here_leave_it_to_the_measured_list(monkeypatch, caplog, listed, away):
    monkeypatch.setattr(trainer_module.logger, "propagate", True)
    if away == "offloaded":
        with torch.device("meta"):
            model = _llama()
    else:
        model = _llama()
        for index, param in enumerate(model.parameters()):
            param.ds_id = index
    if not listed:
        model = _unlisted(model)
    with caplog.at_level("WARNING", logger = trainer_module.logger.name):
        args = _trainer(model, packing = True).args
    assert bool(args.packing) is listed
    assert "offloaded or partitioned" in caplog.text
    if not listed:
        assert "TinyForCausalLM" in caplog.text and "UNSLOTH_PACK_UNCHECKED_ROWS=1" in caplog.text


@pytest.mark.parametrize("listed", [True, False])
def test_a_check_that_fails_on_another_rank_decides_here_too(monkeypatch, listed):
    import unsloth._packed_rows as packed_rows

    monkeypatch.setattr(packed_rows, "_on_any_rank", lambda failed, mixes: (True, mixes))
    model = _llama() if listed else _unlisted(_llama())
    verdict, reason = packed_rows._checked_packed_rows(model, model.config)
    assert (reason is None) is listed
    assert listed or "another rank" in reason
    monkeypatch.setattr(packed_rows, "_on_any_rank", lambda failed, mixes: (False, True))
    assert packed_rows._checked_packed_rows(model, model.config)[0] == "mixes"


@pytest.mark.parametrize(
    "kind, listed",
    [("full_attention", True), ("sliding_attention", True), ("indexed_attention", False)],
)
def test_a_listed_class_is_trusted_only_with_the_layer_kinds_it_was_measured_with(kind, listed):
    from unsloth._packed_rows import _measured_to_keep_rows_apart

    model = _llama()
    model.config.layer_types = [kind, "full_attention"]
    assert _measured_to_keep_rows_apart(model) is listed


def test_the_switch_is_named_only_where_it_works():
    from unsloth._packed_rows import _unchecked_packed_rows

    model = _unlisted(_llama())
    assert "UNSLOTH_PACK_UNCHECKED_ROWS" not in _unchecked_packed_rows(model, "x")
    assert "UNSLOTH_PACK_UNCHECKED_ROWS=1" in _unchecked_packed_rows(model, RuntimeError("x"), True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
