# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load-time dead-tail skip: a text encoder built inside ``tail_skipped`` never reads its unread decoder layers (or
an unread untied lm_head), encodes bit-identically to the full encoder, and anything the probe does not confirm is
reloaded whole."""

from __future__ import annotations

import copy
import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import core.inference.diffusion_te_preload as preload  # noqa: E402
from core.inference.diffusion_te_truncate import (  # noqa: E402
    TRUNCATE_ENV,
    is_passthrough,
    truncate_text_encoders,
)

LAYERS = 8
FAMILY = "tiny-tail"
READ = (2, 4, 6)  # like FLUX.2-klein's (9, 18, 27): the deepest read is hidden_states[6]
PROMPTS = (
    "a photo of a cat",
    "two robots playing chess in a library",
    "x",
    "a much longer prompt " * 3,
)


def _qwen3(tie: bool = False, layers: int = LAYERS):
    cfg = transformers.Qwen3Config(
        vocab_size = 97,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        tie_word_embeddings = tie,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


def _ids(prompt: str, device = None):
    torch.manual_seed(abs(hash(prompt)) % 1000)
    return torch.randint(1, 97, (1, 3 + len(prompt) % 7), device = device)


class _Pipe:
    def __init__(
        self,
        encoder,
        read = READ,
    ):
        self.text_encoder = encoder
        self._read = read

    def encode_prompt(
        self,
        prompt,
        device = None,
        num_images_per_prompt = 1,
    ):
        out = self.text_encoder(input_ids = _ids(prompt, device), output_hidden_states = True)
        return torch.stack([out.hidden_states[k] for k in self._read], 1), torch.ones(3)


def _encode_all(pipe):
    with torch.inference_mode():
        return [pipe.encode_prompt(p)[0].clone() for p in PROMPTS]


def _same(a_list, b_list):
    return all(
        a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(a_list, b_list)
    )


class _ReadLog:
    """Wraps safetensors ``safe_open`` as transformers uses it and records every tensor it materialises."""

    def __init__(self, monkeypatch):
        import transformers.modeling_utils as mu

        self.read: list = []
        original = mu.safe_open
        log = self.read

        class _Slice:
            def __init__(self, inner, key):
                self._inner, self._key = inner, key

            def __getitem__(self, item):
                log.append(self._key)
                return self._inner[item]

            def __getattr__(self, name):
                return getattr(self._inner, name)

        class _Handle:
            def __init__(self, *args, **kwargs):
                self._inner = original(*args, **kwargs)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def get_slice(self, key):
                return _Slice(self._inner.get_slice(key), key)

            def get_tensor(self, key):
                log.append(key)
                return self._inner.get_tensor(key)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        monkeypatch.setattr(mu, "safe_open", _Handle)


@pytest.fixture
def family(monkeypatch):
    monkeypatch.delenv(TRUNCATE_ENV, raising = False)
    monkeypatch.delenv(preload.PRELOAD_ENV, raising = False)
    monkeypatch.setitem(preload.FAMILY_TE_READ_DEPTH, FAMILY, {"text_encoder": (LAYERS, max(READ))})
    monkeypatch.setitem(preload.FAMILY_TE_HEAD_CLASS, FAMILY, "Qwen3ForCausalLM")
    return FAMILY


@pytest.fixture
def saved(tmp_path):
    model = _qwen3()
    path = tmp_path / "text_encoder"
    model.save_pretrained(path, safe_serialization = True)
    return model, str(path)


def _load(path, family_name = None):
    with preload.tail_skipped(family_name):
        return transformers.Qwen3ForCausalLM.from_pretrained(path, dtype = torch.float32).eval()


def test_tail_and_head_are_never_read(family, saved, monkeypatch):
    _, path = saved
    log = _ReadLog(monkeypatch)
    encoder = _load(path, family)
    depth = max(READ)
    tail = [k for k in log.read if any(f"layers.{i}." in k for i in range(depth, LAYERS))]
    assert tail == [], tail
    assert "lm_head.weight" not in log.read
    assert any("layers.0." in k for k in log.read)
    stack = encoder.model.layers
    assert len(stack) == LAYERS
    assert [is_passthrough(m) for m in stack] == [False] * depth + [True] * (LAYERS - depth)
    assert type(encoder.lm_head).__name__ == "NoLogitsHead"
    assert preload.preloaded(encoder)["kept_layers"] == depth


def test_hidden_states_bit_identical_to_full_encoder(family, saved):
    model, path = saved
    full = _Pipe(copy.deepcopy(model))
    reference = _encode_all(full)
    pipe = _Pipe(_load(path, family))
    report = truncate_text_encoders(pipe)
    entry = report["truncated"]["text_encoder"]
    assert entry["kept_layers"] == max(READ) and entry["never_read_layers"] == LAYERS - max(READ)
    assert entry["bytes_freed"] > 0
    assert _same(reference, _encode_all(pipe))
    # and the full encoder, truncated after load as before, agrees too
    truncate_text_encoders(full)
    assert _same(reference, _encode_all(full))


def test_kill_switches_restore_the_full_load(family, saved, monkeypatch):
    _, path = saved
    for env, value in ((preload.PRELOAD_ENV, "0"), (TRUNCATE_ENV, "0")):
        monkeypatch.setenv(env, value)
        log = _ReadLog(monkeypatch)
        encoder = _load(path, family)
        assert not any(is_passthrough(m) for m in encoder.model.layers)
        assert type(encoder.lm_head).__name__ == "Linear"
        assert preload.preloaded(encoder) is None
        assert any(f"layers.{LAYERS - 1}." in k for k in log.read)
        monkeypatch.delenv(env)


def test_outside_a_scope_or_another_family_builds_whole(family, saved):
    _, path = saved
    for name in (None, "flux.1"):
        encoder = _load(path, name)
        assert not any(is_passthrough(m) for m in encoder.model.layers)
    outside = transformers.Qwen3ForCausalLM.from_pretrained(path)
    assert not any(is_passthrough(m) for m in outside.model.layers)


def test_another_depth_is_built_whole(family, tmp_path):
    model = _qwen3(layers = LAYERS + 2)
    model.save_pretrained(tmp_path / "te", safe_serialization = True)
    encoder = _load(str(tmp_path / "te"), family)
    assert not any(is_passthrough(m) for m in encoder.model.layers)


def test_a_read_past_the_skip_reloads_whole(family, saved, monkeypatch):
    model, path = saved
    # The pipeline actually reads one layer deeper than the table says.
    monkeypatch.setitem(
        preload.FAMILY_TE_READ_DEPTH, FAMILY, {"text_encoder": (LAYERS, max(READ) - 1)}
    )
    reference = _encode_all(_Pipe(copy.deepcopy(model)))
    pipe = _Pipe(_load(path, family))
    short = pipe.text_encoder
    report = truncate_text_encoders(pipe)
    assert pipe.text_encoder is not short and preload.preloaded(pipe.text_encoder) is None
    assert report["truncated"]["text_encoder"]["kept_layers"] == max(READ)
    assert _same(reference, _encode_all(pipe))


def test_a_declined_probe_reloads_whole(family, saved):
    model, path = saved

    class _NoProbe(_Pipe):
        def encode_prompt(
            self,
            prompt,
            required_thing,
            device = None,
        ):  # not callable generically
            return super().encode_prompt(prompt, device = device)

    pipe = _NoProbe(_load(path, family))
    report = truncate_text_encoders(pipe)
    assert "skipped" in report
    assert not any(is_passthrough(m) for m in pipe.text_encoder.model.layers)
    with torch.inference_mode():
        got = pipe.text_encoder(input_ids = _ids("x"), output_hidden_states = True).hidden_states
        want = model(input_ids = _ids("x"), output_hidden_states = True).hidden_states
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_hosted_checkpoint_tail_names(family):
    names = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(LAYERS)]
    names += [f"model.layers.{i}.mlp.down_proj.weight_scale" for i in range(LAYERS)]
    names += [f"model.visual.blocks.{i}.attn.qkv.weight" for i in range(LAYERS)]
    names += [f"model.visual.layers.{i}.x" for i in range(LAYERS)]
    names += ["model.norm.weight", "model.embed_tokens.weight"]
    assert preload.tail_checkpoint_names(names, family) == set()  # outside a scope
    with preload.tail_skipped(family):
        tail = preload.tail_checkpoint_names(names, family)
    assert tail == {
        f"model.layers.{i}.mlp.down_proj.{s}"
        for i in range(max(READ), LAYERS)
        for s in ("weight", "weight_scale")
    }
    with preload.tail_skipped(family):
        assert (
            preload.tail_checkpoint_names(names[: LAYERS - 1], family) == set()
        )  # not the release depth


def test_dropped_layers_are_freed_without_a_collection(monkeypatch):
    """The post-load drop leaves no reference cycle: the layers go at refcount zero, so no gc.collect is owed."""
    monkeypatch.delenv(TRUNCATE_ENV, raising = False)
    pipe = _Pipe(_qwen3())
    refs = [weakref.ref(m) for m in pipe.text_encoder.model.layers[max(READ) :]]
    gc.collect()
    gc.disable()
    try:
        truncate_text_encoders(pipe)
        alive = [r() is not None for r in refs]
    finally:
        gc.enable()
    assert not any(alive), alive


def test_hosted_int8_file_never_reads_the_tail(tmp_path, monkeypatch):
    """The hosted INT8 ConvRot reader skips the tail tensors by name and builds the same pass-through slots; the
    whole reload it tags rebuilds every layer."""
    pytest.importorskip("transformers.models.qwen3_vl")
    import importlib

    package = __name__.rpartition(".")[0]
    t8 = importlib.import_module(
        f"{package}.test_diffusion_te_int8_convrot" if package else "test_diffusion_te_int8_convrot"
    )
    import core.inference.diffusion_te_prequant as tpq
    import core.inference.prequant_safetensors as ps
    from core.inference.diffusion_prequant import ALLOW_LOCAL_PREQUANT_PATH_ENV

    monkeypatch.delenv(TRUNCATE_ENV, raising = False)
    monkeypatch.delenv(preload.PRELOAD_ENV, raising = False)
    monkeypatch.setitem(preload.FAMILY_TE_READ_DEPTH, FAMILY, {"text_encoder": (2, 1)})
    monkeypatch.setattr(ps, "_torchao_helpers", lambda: None)
    monkeypatch.setenv(ALLOW_LOCAL_PREQUANT_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *_a, **_k: t8._config())
    state = t8._int8_state(t8._encoder(seed = 5))
    path = t8._container(tmp_path, t8.INT8_NAME, state, tpq.TE_PREQUANT_FORMAT_INT8_CONVROT, "int8")

    read: list = []
    from safetensors import safe_open as original

    class _Handle:
        def __init__(self, *a, **k):
            self._inner = original(*a, **k)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def get_tensor(self, key):
            read.append(key)
            return self._inner.get_tensor(key)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    import safetensors

    monkeypatch.setattr(safetensors, "safe_open", _Handle)
    whole = t8._load(path)
    read.clear()
    with preload.tail_skipped(FAMILY):
        short = t8._load(path)
    assert short is not None and whole is not None
    assert read and not any(".layers.1." in k for k in read), read
    stack = short.model.language_model.layers
    assert [is_passthrough(m) for m in stack] == [False, True]
    ids = torch.randint(0, t8.VOCAB, (1, 9))
    with torch.no_grad():
        got = short(input_ids = ids, output_hidden_states = True).hidden_states[1]
        want = whole(input_ids = ids, output_hidden_states = True).hidden_states[1]
    assert torch.equal(got, want)
    reloaded = getattr(short, preload.RELOAD_ATTR)()
    with preload.tail_skipped(FAMILY):  # the reload ignores an open scope
        again = getattr(short, preload.RELOAD_ATTR)()
    for encoder in (reloaded, again):
        assert not any(is_passthrough(m) for m in encoder.model.language_model.layers)
