# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO turns packed forwards off when packed documents see each other (OPT's whole-row causal mask)."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
HELPER = "_unsloth_grpo_refuse_boundary_blind_packing"
PROBE = "_unsloth_grpo_packing_leaks"
VARLEN = "_unsloth_grpo_enable_packed_varlen"
FLAGS = (
    "_unsloth_seq_packing_nograd_ok",
    "_unsloth_seq_packing_grad_ok",
    "_unsloth_prefix_grouper_nograd_disabled",
)


@pytest.fixture(autouse = True)
def packing_module(monkeypatch):
    # The helpers import these two files; load them alone (importing unsloth needs unsloth_zoo).
    import importlib.util
    import sys
    import types

    for name in ("unsloth", "unsloth.utils", "unsloth.models"):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = []
            monkeypatch.setitem(sys.modules, name, stub)
    for name in ("unsloth.utils.packing", "unsloth.models._compute_device"):
        path = SOURCE_PATH.parents[2].joinpath(*name.split(".")).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("UNSLOTH_GRPO_PACKING_LEAK_PROBE", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING", raising = False)


def _namespace():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in (HELPER, PROBE, VARLEN)
    ]
    namespace = {"os": os, "torch": torch, "UNSLOTH_ENABLE_LOGGING": False}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), namespace)
    return namespace


def _probe_only(monkeypatch):
    # transformers 4.x OPT is also refused statically (position_ids-blind _update_causal_mask).
    import sys
    packing = sys.modules["unsloth.utils.packing"]
    monkeypatch.setattr(packing, "legacy_causal_mask_blocker", lambda model: None)


def _trainer():
    return SimpleNamespace(
        accelerator = SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m)
    )


def _tiny(kind):
    torch.manual_seed(0)
    if kind == "opt":
        config = transformers.OPTConfig(
            vocab_size = 256,
            hidden_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            ffn_dim = 64,
            max_position_embeddings = 64,
            word_embed_proj_dim = 32,
        )
        cls = transformers.OPTForCausalLM
    elif kind == "gpt2":
        config = transformers.GPT2Config(
            vocab_size = 256, n_embd = 32, n_layer = 2, n_head = 4, n_positions = 64
        )
        cls = transformers.GPT2LMHeadModel
    else:
        config = transformers.LlamaConfig(
            vocab_size = 256,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
        )
        cls = transformers.LlamaForCausalLM
    config._attn_implementation = "sdpa"
    return cls(config).float()


def _packed_doc2(model, first, second):
    ids = torch.cat([first, second]).unsqueeze(0)
    pos = torch.cat([torch.arange(len(first)), torch.arange(len(second))]).unsqueeze(0)
    with torch.no_grad():
        out = model(
            input_ids = ids,
            position_ids = pos,
            packed_seq_lengths = torch.tensor([len(first), len(second)], dtype = torch.int32),
            use_cache = False,
        ).logits
    return out[0, len(first) :]


def _position_ids_blind(model):
    import sys
    packing = sys.modules["unsloth.utils.packing"]
    return any(packing._blind_mask_builder_calls(type(m)) for m in model.modules())


def _blind_opt_mask(monkeypatch):
    # Transformers <= 5.18 OPT builds its causal mask without position_ids, so packed documents
    # see each other; later releases (5.27) pass them. Drop them to keep a leaking model.
    from transformers.models.opt import modeling_opt

    original = getattr(modeling_opt, "create_causal_mask", None)
    if original is None:  # 4.x: _update_causal_mask, which never reads position_ids
        return

    def create_causal_mask(
        *args,
        position_ids = None,
        **kwargs,
    ):
        return original(*args, **kwargs)

    monkeypatch.setattr(modeling_opt, "create_causal_mask", create_causal_mask)


def test_opt_packed_documents_see_each_other(monkeypatch):
    _blind_opt_mask(monkeypatch)
    model = _tiny("opt").eval()
    g = torch.Generator().manual_seed(1)
    a, b, doc = (torch.randint(10, 256, (8,), generator = g) for _ in range(3))
    assert float((_packed_doc2(model, a, doc) - _packed_doc2(model, b, doc)).abs().max()) > 1e-3
    control = _tiny("llama").eval()
    assert float((_packed_doc2(control, a, doc) - _packed_doc2(control, b, doc)).abs().max()) == 0.0


def _no_mask_hook(monkeypatch):
    # A leaking model the position_ids mask hook cannot fix.
    import sys
    packing = sys.modules["unsloth.utils.packing"]
    monkeypatch.setattr(packing, "_install_packed_mask_position_ids", lambda model: None)


def test_leaking_model_has_packing_refused(monkeypatch):
    _no_mask_hook(monkeypatch)
    _blind_opt_mask(monkeypatch)
    model = _tiny("opt").train()
    _namespace()[HELPER](_trainer(), model)
    assert model.__dict__.get("_unsloth_seq_packing_nograd_ok") is False
    assert model.__dict__.get("_unsloth_seq_packing_grad_ok") is False
    assert model.__dict__.get("_unsloth_prefix_grouper_nograd_disabled") is True
    assert model.training


@pytest.mark.parametrize("kind", ["llama", "gpt2"])
def test_isolating_models_keep_packing(kind):
    model = _tiny(kind).eval()
    namespace = _namespace()
    assert namespace[PROBE](_trainer(), model) is False
    namespace[HELPER](_trainer(), model)
    assert not any(flag in model.__dict__ for flag in FLAGS)
    assert not model.training


def _tiny_hookable(model_type):
    small = dict(vocab_size = 256, max_position_embeddings = 64)
    extra = {
        "opt": dict(
            hidden_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            ffn_dim = 64,
            word_embed_proj_dim = 32,
        ),
        "afmoe": dict(
            hidden_size = 32,
            intermediate_size = 64,
            moe_intermediate_size = 16,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 4,
            head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            num_dense_layers = 1,
        ),
        "xglm": dict(d_model = 32, num_layers = 2, attention_heads = 4, ffn_dim = 64, init_std = 0.5),
        "biogpt": dict(
            hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4, intermediate_size = 64
        ),
    }[model_type]
    try:
        config = transformers.AutoConfig.for_model(model_type, **small, **extra)
    except (KeyError, ValueError):
        pytest.skip(reason = f"{model_type} is not in this transformers version")
    torch.manual_seed(0)
    impl = "eager" if model_type == "xglm" else "sdpa"  # XGLM has no SDPA path
    return transformers.AutoModelForCausalLM.from_config(config, attn_implementation = impl).float()


@pytest.mark.parametrize("model_type", ["opt", "afmoe", "xglm", "biogpt"])
def test_hooked_mask_keeps_packing_on(model_type):
    # The probe must see the position_ids mask hook packed forwards run with, not the unhooked whole-row mask.
    import sys

    packing = sys.modules["unsloth.utils.packing"]
    model = _tiny_hookable(model_type).train()
    if packing.packing_boundary_blocker(model, (model.config.model_type,)) is not None:
        pytest.skip(
            reason = f"{model_type} is refused statically by the legacy causal mask check (transformers 4.x)"
        )
    namespace = _namespace()
    if not _position_ids_blind(model):
        # Later transformers (5.27) pass position_ids to this model's mask builders: nothing to hook.
        assert packing.install_packed_mask_position_ids(model) == 0
        assert namespace[PROBE](_trainer(), model) is False
        namespace[HELPER](_trainer(), model)
        assert not any(flag in model.__dict__ for flag in FLAGS)
        assert model.training
        return
    assert namespace[PROBE](_trainer(), model) is True
    namespace[HELPER](_trainer(), model)
    assert packing.install_packed_mask_position_ids(model) >= 1
    assert namespace[PROBE](_trainer(), model) is False
    assert not any(flag in model.__dict__ for flag in FLAGS)
    assert model.training


try:
    from transformers.masking_utils import create_causal_mask
except ImportError:
    create_causal_mask = None


class _BlindAttention(torch.nn.Module):
    # Builds its mask without position_ids, as Bloom / MPT still do on 5.27.
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.proj = torch.nn.Linear(config.hidden_size, config.hidden_size)

    def forward(
        self,
        inputs_embeds,
        attention_mask = None,
        position_ids = None,
    ):
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, None)[:, 0]
        allowed = mask if mask.dtype == torch.bool else mask == 0
        scores = (inputs_embeds @ inputs_embeds.transpose(-1, -2)).masked_fill(
            ~allowed, float("-inf")
        )
        return inputs_embeds + self.proj(scores.softmax(-1) @ inputs_embeds)


class _BlindLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.LlamaConfig(
            vocab_size = 256, hidden_size = 16, num_attention_heads = 2, max_position_embeddings = 64
        )
        self.config._attn_implementation = "eager"
        self.embed = torch.nn.Embedding(256, 16)
        self.attention = _BlindAttention(self.config)
        self.lm_head = torch.nn.Linear(16, 256)

    def get_input_embeddings(self):
        return self.embed

    def forward(
        self,
        input_ids,
        position_ids = None,
        packed_seq_lengths = None,
        use_cache = None,
    ):
        hidden = self.attention(self.embed(input_ids), position_ids = position_ids)
        return SimpleNamespace(logits = self.lm_head(hidden))


def test_blind_but_hookable_model_keeps_packing_on(monkeypatch):
    # Real decoders on 5.27 pass position_ids themselves: keep the hook-then-probe path covered.
    import inspect
    import sys

    if (
        create_causal_mask is None
        or "cache_position" in inspect.signature(create_causal_mask).parameters
    ):
        pytest.skip(reason = "transformers 4.x mask builder signature")
    # The hook wraps this module's global mask builder: restore it afterwards.
    monkeypatch.setitem(globals(), "create_causal_mask", create_causal_mask)
    packing = sys.modules["unsloth.utils.packing"]
    torch.manual_seed(0)
    model = _BlindLM().train()
    namespace = _namespace()
    assert namespace[PROBE](_trainer(), model) is True
    namespace[HELPER](_trainer(), model)
    assert packing.install_packed_mask_position_ids(model) == 1
    assert namespace[PROBE](_trainer(), model) is False
    assert not any(flag in model.__dict__ for flag in FLAGS)
    assert model.training


def test_llama_gets_no_mask_hook():
    import sys

    packing = sys.modules["unsloth.utils.packing"]
    model = _tiny("llama").train()
    namespace = _namespace()
    namespace[HELPER](_trainer(), model)
    assert not any(getattr(m, "_unsloth_mask_position_ids_hooked", False) for m in model.modules())
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())
    assert packing.install_packed_mask_position_ids(model) == 0
    assert not any(flag in model.__dict__ for flag in FLAGS)


@pytest.mark.parametrize("kind", ["opt", "blind"])
def test_packing_off_installs_no_mask_hook(monkeypatch, kind):
    import inspect

    if kind == "blind":
        # OPT passes position_ids itself on 5.27; this model always needs the hook.
        if (
            create_causal_mask is None
            or "cache_position" in inspect.signature(create_causal_mask).parameters
        ):
            pytest.skip(reason = "transformers 4.x mask builder signature")
        monkeypatch.setitem(globals(), "create_causal_mask", create_causal_mask)
        model = _BlindLM()
    else:
        model = _tiny("opt")
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    _namespace()[HELPER](_trainer(), model)
    assert not any(getattr(m, "_unsloth_mask_position_ids_hooked", False) for m in model.modules())


def test_kill_switch_keeps_the_old_behaviour(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_PACKING_LEAK_PROBE", "0")
    _probe_only(monkeypatch)
    _no_mask_hook(monkeypatch)
    _blind_opt_mask(monkeypatch)
    model = _tiny("opt")
    _namespace()[HELPER](_trainer(), model)
    assert not any(flag in model.__dict__ for flag in FLAGS)


def test_probe_runs_once_per_model(monkeypatch):
    _probe_only(monkeypatch)
    model = _tiny("opt")
    namespace = _namespace()
    calls = []
    probe = namespace[PROBE]
    namespace[PROBE] = lambda self, m: calls.append(m) or probe(self, m)
    namespace[HELPER](_trainer(), model)
    model.__dict__["_unsloth_seq_packing_grad_ok"] = True
    namespace[HELPER](_trainer(), model)
    assert len(calls) == 1
    assert model.__dict__["_unsloth_seq_packing_grad_ok"] is True


def test_a_model_the_probe_cannot_run_is_not_packed(capsys):
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(model_type = "llama")
    _namespace()[HELPER](_trainer(), model)
    assert all(model.__dict__[flag] is (flag == FLAGS[2]) for flag in FLAGS)
    said = capsys.readouterr().out
    assert "GRPO does not pack rows for Linear" in said and "AttributeError" in said


@pytest.mark.parametrize("measured", [True, False])
def test_the_shared_rule_decides_when_the_check_cannot_run(measured, monkeypatch):
    from unsloth import _packed_rows

    monkeypatch.setattr(_packed_rows, "_measured_to_keep_rows_apart", lambda model: measured)
    model = _tiny("llama")
    monkeypatch.setattr(model, "forward", lambda **kwargs: 1 / 0)
    _namespace()[HELPER](_trainer(), model)
    assert (model.__dict__.get("_unsloth_seq_packing_grad_ok") is not False) is measured


@pytest.mark.parametrize("failed, mixes", [(True, False), (False, True)])
def test_another_rank_can_turn_packing_off(failed, mixes, monkeypatch, capsys):
    from unsloth import _packed_rows

    votes = []

    def vote(*mine):
        votes.append(mine)
        return failed, mixes

    monkeypatch.setattr(_packed_rows, "_on_any_rank", vote)
    monkeypatch.setattr(_packed_rows, "_measured_to_keep_rows_apart", lambda model: False)
    model = _tiny("llama")
    _namespace()[HELPER](_trainer(), model)
    assert votes == [(False, False)]
    assert model.__dict__["_unsloth_seq_packing_grad_ok"] is False
    assert ("failed on another rank" in capsys.readouterr().out) is failed


def test_a_failed_check_still_stops_the_prefix_grouper_with_packing_off(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    model = _tiny("llama")
    monkeypatch.setattr(model, "forward", lambda **kwargs: 1 / 0)
    _namespace()[HELPER](_trainer(), model)
    assert [model.__dict__.get(flag) for flag in FLAGS] == [False, False, True]
    assert "GRPO" not in capsys.readouterr().out


def test_a_blocked_model_votes_too(monkeypatch):
    # The other ranks wait in the same all-reduce, whichever way this rank came to its answer.
    from unsloth import _packed_rows

    votes = []
    monkeypatch.setattr(_packed_rows, "_on_any_rank", lambda *mine: votes.append(mine) or mine)
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(model_type = "deepseek_v4")
    _namespace()[HELPER](_trainer(), model)
    assert votes == [(False, True)]


def test_the_generated_trainer_carries_the_probe():
    src = SOURCE_PATH.read_text(encoding = "utf-8")
    assert f'RL_PRE_ITEMS["grpo_trainer"].append(inspect.getsource({PROBE}))' in src
    assert src.index(f"inspect.getsource({PROBE})") < src.index(f"inspect.getsource({HELPER})")


@pytest.mark.parametrize("kind", ["opt", "llama"])
def test_probe_restores_every_submodule_mode(kind):
    # A training model with one block deliberately kept in eval mode (its dropout must stay off): the probe's
    # eval() / restore must not flip that block back to training.
    model = _tiny(kind).train()
    frozen = model.model.decoder.layers[0] if kind == "opt" else model.model.layers[0]
    frozen.eval()
    before = {name: m.training for name, m in model.named_modules()}
    _namespace()[PROBE](_trainer(), model)
    assert {name: m.training for name, m in model.named_modules()} == before


def test_probe_restores_int4_quant_state_training():
    # Int4PackedLinear.train() also syncs quant_state.training: the restore must go through it, or the probe's
    # eval() leaves the packed layer's quantization state in inference mode for the rest of training.
    import importlib.util

    path = SOURCE_PATH.parent / "compressed_tensors_int4.py"
    spec = importlib.util.spec_from_file_location("_probe_compressed_tensors_int4", path)
    int4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(int4)
    model = _tiny("llama").train()
    layer = int4.Int4PackedLinear.__new__(int4.Int4PackedLinear)  # as the loader builds its shells
    torch.nn.Module.__init__(layer)
    qs = SimpleNamespace(training = True, _fast = None)
    layer.__dict__["_int4_quant_state"] = qs
    model.model.layers[
        1
    ].int4_layer = layer  # not on the forward path: only the mode bookkeeping is under test
    frozen = model.model.layers[0]
    frozen.eval()
    before = {name: m.training for name, m in model.named_modules()}
    _namespace()[PROBE](_trainer(), model)
    assert {name: m.training for name, m in model.named_modules()} == before
    assert layer.training and qs.training is True


def test_probe_restores_a_child_shared_by_two_parents():
    # One Dropout instance under two blocks: modules() yields it once, so restoring the later (training) block
    # recursively must not leave the shared child, saved in eval mode, in training mode.
    model = _tiny("llama").train()
    shared = torch.nn.Dropout(0.5)
    model.model.layers[0].shared_dropout = shared
    model.model.layers[1].shared_dropout = shared
    shared.eval()
    before = {name: m.training for name, m in model.named_modules(remove_duplicate = False)}
    _namespace()[PROBE](_trainer(), model)
    assert shared.training is False
    assert {name: m.training for name, m in model.named_modules(remove_duplicate = False)} == before
