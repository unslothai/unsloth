# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import json
import os
import subprocess
import sys

import pytest
import torch

from unsloth.models import gguf_packed as gp

gguf = pytest.importorskip("gguf")

_TYPES = {"F32": 0, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14}
_VOCAB = 512
_LEAVES = {
    "attn_q": ("self_attn.q_proj", "Q4_K"),
    "attn_k": ("self_attn.k_proj", "Q4_K"),
    "attn_v": ("self_attn.v_proj", "Q4_K"),
    "attn_output": ("self_attn.o_proj", "Q4_K"),
    "attn_gate": ("self_attn.gate_proj", "Q4_K"),
    "ffn_gate": ("mlp.gate_proj", "Q4_K"),
    "ffn_up": ("mlp.up_proj", "Q4_K"),
    "ffn_down": ("mlp.down_proj", "Q6_K"),
}
_NORMS = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
}


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")


def _config(window = 8):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextConfig
    return MuseGlimmerTextConfig(
        vocab_size = _VOCAB,
        hidden_size = 256,
        intermediate_size = 512,
        num_hidden_layers = 4,
        num_attention_heads = 8,
        num_key_value_heads = 2,
        head_dim = 64,
        sliding_window = window,
        max_position_embeddings = 4096,
        final_logit_softcapping = 20.0,
        output_multiplier = 0.75,
        qk_scale_factor = 2.5,  # not the default: the file only holds it as a constant q norm
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 0,
        tie_word_embeddings = False,
    )


def _unpermuted(value, heads):
    """Rows as transformers keeps them, from the converter's interleaved rows."""
    rows = value.shape[0]
    return value.view(heads, rows // heads // 2, 2, -1).transpose(1, 2).reshape(rows, -1)


def build(window = 8):
    """(config, dense state of the text model, GGUF tensors): random blocks, so nothing is rounded twice."""
    from unsloth_zoo.gguf_kernels import dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    config = _config(window)
    g = torch.Generator().manual_seed(1)
    state, out, seed = {}, {}, [10]

    def packed(name, kind, rows, cols):
        seed[0] += 1
        blocks = random_packed(_TYPES[kind], rows, cols, seed = seed[0], special = False)
        dense = dequantize_reference(blocks.reshape(-1), _TYPES[kind], (rows, cols), torch.float32)
        out[name] = (kind, blocks.view(rows, -1).contiguous())
        return dense

    def norm(name, shift):
        value = torch.randn(config.hidden_size, generator = g) * 0.1 + (0.0 if shift else 1.0)
        out[name] = ("F32", value + 1 if shift else value)
        return out[name][1] - 1 if shift else value

    hidden = config.hidden_size
    state["model.embed_tokens.weight"] = packed("token_embd.weight", "Q4_K", _VOCAB, hidden)
    state["model.norm.weight"] = norm("output_norm.weight", False)
    state["lm_head.weight"] = packed("output.weight", "Q6_K", _VOCAB, hidden)
    q, kv = config.num_attention_heads * 64, config.num_key_value_heads * 64
    ff = config.intermediate_size
    shapes = {
        "attn_q": (q, hidden),
        "attn_k": (kv, hidden),
        "attn_v": (kv, hidden),
        "attn_output": (hidden, q),
        "attn_gate": (q, hidden),
        "ffn_gate": (ff, hidden),
        "ffn_up": (ff, hidden),
        "ffn_down": (hidden, ff),
    }
    for i in range(config.num_hidden_layers):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        for leaf, (name, kind) in _LEAVES.items():
            dense = packed(b + leaf + ".weight", kind, *shapes[leaf])
            if leaf in ("attn_q", "attn_k"):
                heads = (
                    config.num_attention_heads if leaf == "attn_q" else config.num_key_value_heads
                )
                dense = _unpermuted(dense, heads)
            state[p + name + ".weight"] = dense
        for leaf, name in _NORMS.items():
            state[p + name + ".weight"] = norm(b + leaf + ".weight", True)
        out[b + "attn_q_norm.weight"] = ("F32", torch.full((64,), config.qk_scale_factor))
        out[b + "attn_k_norm.weight"] = ("F32", torch.ones(64))
    return config, state, out


def write(path, config, tensors):
    a, T = "muse-glimmer", gguf.GGUFValueType
    w = gguf.GGUFWriter(str(path), a)
    for key, value in {
        "block_count": config.num_hidden_layers,
        "context_length": config.max_position_embeddings,
        "embedding_length": config.hidden_size,
        "feed_forward_length": config.intermediate_size,
        "attention.head_count": config.num_attention_heads,
        "attention.head_count_kv": config.num_key_value_heads,
        "attention.key_length": config.head_dim,
        "attention.value_length": config.head_dim,
        "attention.sliding_window": config.sliding_window,
    }.items():
        w.add_uint32(f"{a}.{key}", int(value))
    for key, value in {
        "rope.freq_base": config.rope_parameters["rope_theta"],
        "attention.layer_norm_rms_epsilon": config.rms_norm_eps,
        "final_logit_softcapping": config.final_logit_softcapping,
        "logit_scale": config.output_multiplier,
    }.items():
        w.add_float32(f"{a}.{key}", float(value))
    sliding = [t == "sliding_attention" for t in config.layer_types]
    w.add_key_value(f"{a}.attention.sliding_window_pattern", sliding, T.ARRAY, T.BOOL)
    w.add_string("tokenizer.ggml.model", "gpt2")
    tokens = [f"<t{i}>" for i in range(_VOCAB)]
    tokens[3:6] = ["<", "t", "<t"]
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * _VOCAB)
    w.add_array("tokenizer.ggml.merges", ["< t"])
    w.add_string("tokenizer.ggml.pre", "inkling2")
    w.add_uint32("tokenizer.ggml.bos_token_id", config.bos_token_id)
    w.add_uint32("tokenizer.ggml.eos_token_id", config.eos_token_id)
    w.add_uint32("tokenizer.ggml.padding_token_id", config.pad_token_id)
    for name, (kind, data) in tensors.items():
        w.add_tensor(name, data.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def reference(config, state):
    """transformers' own image + text class around the same text weights."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    full = mg.MuseGlimmerConfig(text_config = config.to_dict())
    vision = full.vision_config
    vision.hidden_size, vision.intermediate_size, vision.num_attention_heads = 64, 64, 2
    vision.num_hidden_layers, vision.layer_types = 1, vision.layer_types[:1]
    full.out_hidden_size, full.projector_hidden_size = 256, 32
    model = mg.MuseGlimmerForConditionalGeneration(full).float()
    named = {k.replace("model.", "model.language_model.", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(named, strict = False)
    assert not unexpected and all("vision" in k for k in missing), (missing, unexpected)
    return model.eval()


def _load(path, dtype = torch.float32):
    from transformers import AutoModelForCausalLM
    with gp.gguf_packed_load():
        return AutoModelForCausalLM.from_pretrained(
            os.path.dirname(path),
            gguf_file = os.path.basename(path),
            dtype = dtype,
            quantization_config = gp.gguf_packed_quantization_config(),
            attn_implementation = "sdpa",
        ).eval()


def _ids():
    # Longer than the sliding window (8), so the sliding layers mask.
    return torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(1))


@pytest.fixture(scope = "module")
def muse(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401

    tmp = tmp_path_factory.mktemp("muse_glimmer_gguf")
    config, state, tensors = build()
    return tmp, write(tmp / "tiny-UD-Q4_K_XL.gguf", config, tensors), config, state


def test_config_from_the_gguf_metadata(muse):
    _, path, config, _ = muse
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(os.path.dirname(path), gguf_file = os.path.basename(path))
    assert type(got).__name__ == "MuseGlimmerTextConfig"
    for key, value in config.to_dict().items():
        if key in (
            "_name_or_path",
            "transformers_version",
            "architectures",
            "dtype",
            "qk_scale_factor",
        ):
            continue
        have = getattr(got, key)
        same = have == pytest.approx(value) if isinstance(value, float) else have == value
        assert same, (key, have, value)


def test_packed_load_matches_transformers(muse):
    _, path, config, state = muse
    packed = _load(path)
    assert type(packed).__name__ == "MuseGlimmerForCausalLM"
    assert packed._unsloth_gguf_packed_census["packed_linear"] == 32
    assert packed.config.qk_scale_factor == packed.model.layers[0].self_attn.qk_scale_factor == 2.5
    assert type(packed.model.embed_tokens).__name__ == "MuseGlimmerTextNormedEmbedding"
    want = reference(config, state)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(
            packed(input_ids = ids).logits, want(input_ids = ids).logits, rtol = 1e-4, atol = 1e-4
        )
        cached = packed.generate(ids[:1], max_new_tokens = 12, do_sample = False, eos_token_id = -1)
        plain = want.generate(ids[:1], max_new_tokens = 12, do_sample = False, eos_token_id = -1)
    assert cached.tolist() == plain.tolist()


@pytest.mark.parametrize("offloaded", [True, False])
def test_offloaded_embedding_never_sits_dense_on_the_card(muse, monkeypatch, offloaded):
    # The table has its own class, which transformers unpacks itself: whole, where the blocks were read to.
    _, path, _, state = muse
    want = _load(path)
    decoded, rows_of = [], gp._dequantize_gguf_rows

    def spy(packed, ggml_type, rows, cols, *args, **kwargs):
        decoded.append((rows, cols, kwargs.get("device")))
        return rows_of(packed, ggml_type, rows, cols, *args, chunk_elems = 7 * cols, **kwargs)

    monkeypatch.setattr(gp, "_dequantize_gguf_rows", spy)
    monkeypatch.setattr(gp, "_on_accelerator", lambda tensor: tensor.device.type != "meta")
    with gp.gguf_input_embedding_on_host(offloaded):
        model = _load(path)
    table = model.get_input_embeddings()
    assert decoded == ([(_VOCAB, model.config.hidden_size, "cpu")] if offloaded else [])
    home = getattr(model, gp.GGUF_EMBEDDING_HOME, None)
    assert home == (torch.device("cpu") if offloaded else None)
    on_host = model._unsloth_gguf_packed_census.get("embedding_on_host")
    assert on_host == ("model.embed_tokens" if offloaded else None)
    assert type(table).__name__ == "MuseGlimmerTextNormedEmbedding"
    torch.testing.assert_close(table.weight.data, state["model.embed_tokens.weight"])
    with torch.no_grad():
        assert torch.equal(model(input_ids = _ids()).logits, want(input_ids = _ids()).logits)


def test_a_card_with_room_unpacks_the_table_itself(muse, monkeypatch):
    _, path, _, state = muse
    asked = []

    def room(model, table_bytes, ggml_types, device):
        waiting = [n for n, p in model.named_parameters() if p.is_meta]
        asked.append((table_bytes, all(n in ggml_types for n in waiting if "embed" not in n)))
        return True

    monkeypatch.setattr(gp, "_room_for_whole_table", room)
    monkeypatch.setattr(gp, "_on_accelerator", lambda tensor: tensor.device.type != "meta")
    monkeypatch.setattr(gp, "_dequantize_gguf_rows", lambda *a, **k: pytest.fail("rows in RAM"))
    with gp.gguf_input_embedding_on_host(True):
        with pytest.MonkeyPatch.context() as late:
            # What follows the load moves a table that is still on the card: not under test here.
            late.setattr(gp, "_host_decoded_input_embedding", lambda *a: None)
            model = _load(path)
    table = model.get_input_embeddings().weight
    assert asked == [(table.numel() * table.element_size(), True)]
    torch.testing.assert_close(table.data, state["model.embed_tokens.weight"])


@pytest.mark.parametrize("short_by", [0, 1])
def test_room_counts_the_weights_still_to_load(monkeypatch, short_by):
    from unsloth.models import _utils

    model = torch.nn.Module()
    model.done = torch.nn.Parameter(torch.zeros(4096))
    with torch.device("meta"):
        model.packed = torch.nn.Parameter(torch.zeros(64, 32))
        model.other = torch.nn.Parameter(torch.zeros(10))
    need = 64 * (2 + 16) + 10 * 4 + 2 * 1000 + (1 << 30)
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: need - short_by)
    room = gp._room_for_whole_table(model, 1000, {"packed": 2}, torch.device("cuda", 0))
    assert room is not bool(short_by)


def test_lora_gradients_match_transformers(muse):
    _, path, config, state = muse
    import peft

    names = [name for name, _ in _LEAVES.values()]
    grads = []
    for model in (_load(path), reference(config, state)):
        targets = [
            n for n, _ in model.named_modules() if n.endswith(tuple(names)) and "vision" not in n
        ]
        model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = targets))
        g, got = torch.Generator().manual_seed(5), {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(torch.randn(param.shape, generator = g) * 0.05)
        ids = _ids()
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                got[name[name.index("layers.") :]] = param.grad
        grads.append((loss.detach(), got))
    (loss, got), (want_loss, want) = grads
    torch.testing.assert_close(loss, want_loss, rtol = 1e-5, atol = 1e-5)
    assert len(got) == 64 and got.keys() == want.keys()
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 1e-3, atol = 1e-5, msg = name)


def test_trained_qk_norms_are_refused(tmp_path):
    _skip_unless_supported()
    config, _, tensors = build()
    tensors["blk.1.attn_k_norm.weight"] = ("F32", torch.linspace(0.5, 1.5, 64))
    path = write(tmp_path / "trained-norms.gguf", config, tensors)
    with pytest.raises(NotImplementedError, match = "q / k norms"):
        _load(path)


def test_converter_reads_the_published_config(tmp_path):
    _skip_unless_supported()
    from unsloth.save import _gguf_converter_text_only_config

    config = {**_config().to_dict(), "architectures": ["MuseGlimmerForCausalLM"]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    before = path.read_bytes()
    with _gguf_converter_text_only_config(tmp_path):
        during = json.loads(path.read_text())
    assert during["architectures"] == ["MuseGlimmerForConditionalGeneration"]
    assert during["text_config"]["qk_scale_factor"] == 2.5
    assert path.read_bytes() == before


@pytest.mark.parametrize("has_ndim", [False, True])
def test_lora_converter_tensors_have_ndim(tmp_path, has_ndim):
    from unsloth.save import _LORA_CONVERTER_RUNNER

    own = "    @property\n    def ndim(self) -> int:\n        return 7\n\n" if has_ndim else ""
    script = tmp_path / "convert_lora_to_gguf.py"
    script.write_text(
        "import sys\nimport beside\n\nclass LoraTorchTensor:\n    shape = (3, 4)\n\n"
        + own
        + "    def dim(self) -> int:\n        return len(self.shape)\n\n"
        "if __name__ == '__main__':\n    print(LoraTorchTensor().ndim, sys.argv[1:], __file__)\n"
    )
    (tmp_path / "beside.py").write_text("")
    done = subprocess.run(
        [sys.executable, "-c", _LORA_CONVERTER_RUNNER, str(script), "a", "--b"],
        capture_output = True,
        text = True,
    )
    assert done.stdout.strip() == f"{7 if has_ndim else 2} ['a', '--b'] {script}", done.stderr


@pytest.mark.parametrize("route", ["gpu", "cpu"])
def test_gpt2_default_token_past_the_vocabulary_is_dropped(muse, route):
    """transformers adds `<|endoftext|>` to a vocabulary without it: the shared steps of both loaders drop it."""
    _, path, _, _ = muse
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    from unsloth._gguf_load import _drop_tokens_outside_the_gguf

    with gp._extra_gguf_config_archs():
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.dirname(path), gguf_file = os.path.basename(path)
        )
    if route == "gpu":
        tokenizer = _drop_tokens_outside_the_gguf(tokenizer)
    else:
        table = SimpleNamespace(weight = SimpleNamespace(shape = (_VOCAB, 256)))
        gp._drop_added_endoftext(SimpleNamespace(get_input_embeddings = lambda: table), tokenizer)
    assert len(tokenizer) == _VOCAB and max(tokenizer.get_vocab().values()) < _VOCAB


def test_text_only_load_of_the_full_checkpoint(muse, tmp_path):
    """text_only = True: the published checkpoint without its vision tower."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from unsloth.models._utils import (
        _apply_text_only_key_mapping,
        _get_text_only_config,
        _is_family_text_decoder,
        resolve_model_class,
    )
    from unsloth.models.muse_glimmer import muse_glimmer_causal_lm

    _, _, config, state = muse
    full = reference(config, state)
    full.save_pretrained(tmp_path)
    muse_glimmer_causal_lm()
    parent = AutoConfig.from_pretrained(tmp_path)
    text = _get_text_only_config(parent, str(tmp_path))
    assert resolve_model_class(AutoModelForCausalLM, text).__name__ == "MuseGlimmerForCausalLM"
    assert _is_family_text_decoder(parent.model_type, text.model_type)
    kwargs = {}
    _apply_text_only_key_mapping(kwargs, parent, text)
    model, info = AutoModelForCausalLM.from_pretrained(
        tmp_path, config = text, dtype = torch.float32, output_loading_info = True, **kwargs
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(
            model.eval()(input_ids = ids).logits, full(input_ids = ids).logits, rtol = 1e-5, atol = 1e-5
        )


def test_text_class_source_is_what_the_compiler_copies(muse):
    """The zoo's compiler reads the class source and runs it in a file with the names of transformers' module: only then
    does the text class get the fused loss instead of full logits."""
    import ast
    import inspect

    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    from unsloth.models.muse_glimmer import muse_glimmer_causal_lm

    cls = muse_glimmer_causal_lm()
    assert mg.MuseGlimmerForCausalLM is cls
    source = inspect.getsource(cls)
    assert source.startswith("class MuseGlimmerForCausalLM(")
    tree = ast.parse(source)
    own = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    own |= {
        a.arg
        for n in ast.walk(tree)
        if isinstance(n, ast.arguments)
        for a in [*n.args, n.kwarg]
        if a
    }
    read = (
        {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        - own
        - set(dir(__builtins__) if not isinstance(__builtins__, dict) else __builtins__)
    )
    assert not [n for n in read if not hasattr(mg, n)]


def test_loader_builds_the_compiled_text_class(muse, monkeypatch):
    """register() stores the class object: after the compiler swapped its copy in, the Auto class must build that copy."""
    import sys
    import types

    from transformers import AutoModelForCausalLM
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    from unsloth.models.loader import _sync_registered_auto_classes
    from unsloth.models.muse_glimmer import muse_glimmer_causal_lm

    muse_glimmer_causal_lm()
    stock = mg.MuseGlimmerForCausalLM
    extra = AutoModelForCausalLM._model_mapping._extra_content
    monkeypatch.setitem(extra, mg.MuseGlimmerTextConfig, stock)
    compiled = type(stock.__name__, stock.__bases__, dict(stock.__dict__))
    built = types.ModuleType("unsloth_compiled_module_muse_glimmer_test")
    built.MuseGlimmerForCausalLM = compiled
    monkeypatch.setitem(sys.modules, built.__name__, built)
    monkeypatch.setattr(mg, "MuseGlimmerForCausalLM", compiled)
    _sync_registered_auto_classes(AutoModelForCausalLM)
    assert extra[mg.MuseGlimmerTextConfig] is compiled
    # and back, when the stock module is restored
    monkeypatch.setattr(mg, "MuseGlimmerForCausalLM", stock)
    _sync_registered_auto_classes(AutoModelForCausalLM)
    assert extra[mg.MuseGlimmerTextConfig] is stock
