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


def test_a_direct_build_in_a_scope_stays_whole(family):
    """ComfyUI component files and cast-cache source names build ``cls(config)`` and fit a full checkpoint to it."""
    config = _qwen3().config
    with preload.tail_skipped(family):
        built = transformers.Qwen3ForCausalLM(config)
    assert preload.preloaded(built) is None and not preload.built_short(built)
    assert not any(is_passthrough(m) for m in built.model.layers)
    assert built.lm_head is not None and "lm_head.weight" in built.state_dict()


def test_a_direct_build_keeps_its_head_and_skips_only_a_dropped_tail(family):
    """The hosted reader opens ``direct_build`` only when its checkpoint already lacks the tail, and never drops a
    head its own ``trim_lm_head`` keeps."""
    config = _qwen3().config
    with preload.tail_skipped(family), preload.direct_build(False):
        whole = transformers.Qwen3ForCausalLM(config)
    with preload.tail_skipped(family), preload.direct_build(True):
        short = transformers.Qwen3ForCausalLM(config)
    assert preload.preloaded(whole) is None
    assert preload.preloaded(short)["kept_layers"] == max(READ)
    assert "lm_head.weight" in short.state_dict()


def test_the_top_level_model_ignores_the_skipped_keys(family, saved):
    """transformers 4.x reads the ignore list of the outer model only: no tail key may come back unexpected."""
    _, path = saved
    with preload.tail_skipped(family):
        encoder, info = transformers.Qwen3ForCausalLM.from_pretrained(
            path, dtype = torch.float32, output_loading_info = True
        )
    entry = preload.preloaded(encoder)
    assert entry["kept_layers"] == max(READ)
    assert not info["unexpected_keys"] and not info["missing_keys"], info
    ignore = encoder._keys_to_ignore_on_load_unexpected
    assert entry["ignore"] in ignore and r"(^|\.)lm_head\.weight$" in ignore, ignore
    # The truncate-cache fingerprint must not follow the per-process string hash: a list (transformers 4.x keeps
    # ours) is digested by repr, so it has to be sorted; transformers 5.x turns it back into a set, which the
    # fingerprint digests by type only.
    from core.inference.diffusion_te_truncate_cache import _simple

    if isinstance(ignore, list):
        assert ignore == sorted(ignore), ignore
    else:
        assert isinstance(ignore, (set, frozenset)) and not _simple(ignore), type(ignore)


def test_the_ignore_list_is_written_sorted_and_merged():
    """What preload writes is a sorted list (transformers 4.x keeps it as is), merged with any set the model had."""
    import types

    model = types.SimpleNamespace(_keys_to_ignore_on_load_unexpected = {"b", "a"})
    preload._add_ignore(model, "c", "a")
    assert model._keys_to_ignore_on_load_unexpected == ["a", "b", "c"]
    empty = types.SimpleNamespace()
    preload._add_ignore(empty, "z", "y")
    assert empty._keys_to_ignore_on_load_unexpected == ["y", "z"]


def test_a_short_encoder_is_never_written_to_the_cast_cache(family, saved):
    from core.inference import diffusion_cast_cache as cast_cache

    _, path = saved

    class _Cand:
        component = "text_encoder"
        class_name = "Qwen3ForCausalLM"
        names = None

    short = _Pipe(_load(path, family))
    whole = _Pipe(_load(path))
    assert cast_cache.capture(short, [_Cand()]) == []
    assert len(cast_cache.capture(whole, [_Cand()])) == 1


def test_the_reload_closure_keeps_the_probe_cache_keyable(family, saved):
    from core.inference import diffusion_te_truncate_cache as verdicts

    _, path = saved
    pipe = _Pipe(_load(path, family))
    assert callable(getattr(pipe.text_encoder, preload.RELOAD_ATTR, None))
    assert verdicts.fingerprint(pipe, family = family, encoder_attrs = ("text_encoder",)) is not None
    # The hosted reader's closure wraps a functools.partial, which has no digestible code.
    import functools

    setattr(pipe.text_encoder, preload.RELOAD_ATTR, functools.partial(print, "reload"))
    assert verdicts.fingerprint(pipe, family = family, encoder_attrs = ("text_encoder",)) is not None
    truncate_text_encoders(pipe)
    # Confirmed: the closure (and the load arguments it holds) is gone.
    assert preload.RELOAD_ATTR not in vars(pipe.text_encoder)


def test_a_subfolder_load_reloads_from_the_same_subfolder(family, tmp_path, monkeypatch):
    """FLUX.3 loads ``from_pretrained(root, subfolder="text_encoder")``: the whole reload replays exactly that."""
    model = _qwen3()
    model.save_pretrained(tmp_path / "root" / "text_encoder", safe_serialization = True)
    monkeypatch.setitem(
        preload.FAMILY_TE_READ_DEPTH, FAMILY, {"text_encoder": (LAYERS, max(READ) - 1)}
    )
    reference = _encode_all(_Pipe(copy.deepcopy(model)))
    with preload.tail_skipped(family):
        short = transformers.Qwen3ForCausalLM.from_pretrained(
            str(tmp_path / "root"), subfolder = "text_encoder", dtype = torch.float32
        ).eval()
    pipe = _Pipe(short)
    truncate_text_encoders(pipe)
    assert pipe.text_encoder is not short and preload.preloaded(pipe.text_encoder) is None
    assert _same(reference, _encode_all(pipe))


def test_the_format_hook_removes_itself(family, saved):
    _, path = saved
    encoder = _load(path, family)
    live = encoder.model.layers[max(READ) - 1]
    ours = [h for h in live._forward_hooks.values() if getattr(h, "__name__", "") == "record"]
    assert len(ours) == 1
    with torch.inference_mode():
        encoder(input_ids = _ids("x"), output_hidden_states = True)
    assert ours[0] not in live._forward_hooks.values()


def test_nested_scopes_pop_their_own_frame():
    with preload.tail_skipped(None) as outer:
        with preload.tail_skipped(None) as inner:
            assert preload._active() is inner
        assert preload._active() is outer
        preload.bind_family("x")
        assert outer["family"] == "x"
    assert preload._active() is None


def _t8():
    pytest.importorskip("transformers.models.qwen3_vl")
    import importlib

    package = __name__.rpartition(".")[0]
    return importlib.import_module(
        f"{package}.test_diffusion_te_int8_convrot" if package else "test_diffusion_te_int8_convrot"
    )


def test_the_reload_keeps_a_skipped_vision_tower_skipped(tmp_path, monkeypatch):
    """FLUX.3 loads its Qwen3-VL encoder inside vision_tower_skipped and drops the stand-in afterwards: the whole
    reload must neither read nor keep the tower."""
    from core.inference.diffusion_te_vision import (
        drop_vision_tower,
        has_vision_tower,
        vision_tower_skipped,
    )

    t8 = _t8()
    monkeypatch.delenv(TRUNCATE_ENV, raising = False)
    monkeypatch.delenv(preload.PRELOAD_ENV, raising = False)
    monkeypatch.setitem(preload.FAMILY_TE_READ_DEPTH, FAMILY, {"text_encoder": (2, 1)})
    cls = transformers.Qwen3VLForConditionalGeneration
    cls(t8._config()).save_pretrained(tmp_path / "te", safe_serialization = True)
    with preload.tail_skipped(FAMILY), vision_tower_skipped(True):
        short = cls.from_pretrained(str(tmp_path / "te"), dtype = torch.float32)
    drop_vision_tower(short)
    assert preload.preloaded(short) is not None and not has_vision_tower(short)

    class _P:
        text_encoder = short

    pipe = _P()
    preload.restore_full(pipe, "text_encoder", reason = "test")
    assert pipe.text_encoder is not short and preload.preloaded(pipe.text_encoder) is None
    assert not has_vision_tower(pipe.text_encoder)


def test_the_reload_keeps_a_manual_cast_load(family, tmp_path):
    """A load at the stored dtype with per-op upcast (FLUX.3 fp16 / fp32) reloads with the same upcast."""
    from core.inference.diffusion_manual_cast import apply_manual_cast_, manual_cast_info

    model = _qwen3().to(torch.bfloat16)
    model.save_pretrained(tmp_path / "te", safe_serialization = True)
    with preload.tail_skipped(family):
        short = transformers.Qwen3ForCausalLM.from_pretrained(
            str(tmp_path / "te"), dtype = torch.bfloat16
        )
    apply_manual_cast_(short, torch.float32)

    class _P:
        text_encoder = short

    pipe = _P()
    with torch.inference_mode():
        before = short(input_ids = _ids("x"), output_hidden_states = True).hidden_states[2]
    preload.restore_full(pipe, "text_encoder", reason = "test")
    assert manual_cast_info(pipe.text_encoder)["compute_dtype"] == "torch.float32"
    with torch.inference_mode():
        after = pipe.text_encoder(input_ids = _ids("x"), output_hidden_states = True).hidden_states[2]
    assert after.dtype == before.dtype == torch.float32 and torch.equal(after, before)
