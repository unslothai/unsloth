# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""transformers wraps every decoder layer's forward in deprecate_kwarg, one code object for all of them."""

import functools
import inspect
import os
import sys
import warnings

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(__file__))

import test_block_compile_packed_recompile as P  # noqa: E402


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


def _transformers_decorator():
    try:
        from transformers.utils.deprecation import deprecate_kwarg
    except ImportError:
        return None
    return deprecate_kwarg("past_key_values", "99.0.0", new_name = "cache")


def _own_decorator(old_name = "past_key_values", new_name = "cache"):
    """The same shape, for transformers versions without it."""

    def wrapper(func):
        @functools.wraps(func)
        def wrapped_func(*args, **kwargs):
            if old_name in kwargs and new_name in kwargs:
                kwargs.pop(old_name)
            elif old_name in kwargs:
                kwargs[new_name] = kwargs.pop(old_name)
            return func(*args, **kwargs)

        return wrapped_func

    return wrapper


@torch.compiler.disable
def _uncompiled(x):
    return x * 1.0


def _layer_class(decorator):
    class MixedDecoderLayer(torch.nn.Module):
        def __init__(self, breaks):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.breaks = breaks

        @decorator
        def forward(
            self,
            hidden_states,
            cache = None,
            **kwargs,
        ):
            if self.breaks:
                hidden_states = _uncompiled(torch.sin(hidden_states))
            return hidden_states + self.proj(hidden_states)

    return MixedDecoderLayer


@pytest.mark.parametrize("name", ["own", "transformers"])
def test_a_graph_break_in_one_layer_keeps_the_graphs_of_the_others(monkeypatch, name):
    decorator = _own_decorator() if name == "own" else _transformers_decorator()
    if decorator is None:
        pytest.skip("this transformers has no deprecate_kwarg")
    M = P._load()
    counter = P._counted_compile(monkeypatch)
    torch._dynamo.reset()
    cls = _layer_class(decorator)
    M._wrap(cls, {})
    whole, broken = cls(False).train(), cls(True).train()
    x = torch.randn(1, 6, 8)
    frames = []
    try:
        for _ in range(3):
            whole(x.clone().requires_grad_()).sum().backward()
            broken(x.clone().requires_grad_()).sum().backward()
            frames.append(counter.frame_count)
    finally:
        torch._dynamo.reset()
    assert frames == [frames[0]] * 3, f"compiled again: graphs after each step {frames}"


def test_the_old_keyword_still_works():
    M = P._load()
    decorator = _own_decorator()
    calls = []

    @decorator
    def forward(
        self,
        hidden_states,
        cache = None,
        **kwargs,
    ):
        calls.append((cache, kwargs))

    bare, renamed = M._without_deprecated_names(forward)
    assert bare is forward.__wrapped__ and renamed == {"past_key_values": "cache"}
    for given in (
        {"past_key_values": 1},
        {"cache": 2},
        {"past_key_values": 1, "cache": 2},
        {"other": 3},
    ):
        forward(None, None, **given)
        bare(None, None, **M._with_new_names(given, renamed))
        assert calls[-1] == calls[-2]
    twice, renamed = M._without_deprecated_names(_own_decorator("layer_past", "cache")(forward))
    assert twice is bare and renamed == {"layer_past": "cache", "past_key_values": "cache"}
    plain = bare
    assert M._without_deprecated_names(plain) == (plain, {})


def test_the_class_keeps_its_decorated_forward():
    M = P._load()
    cls = _layer_class(_own_decorator())
    decorated = cls.forward
    M._wrap(cls, {})
    assert cls.forward._unsloth_block_original is decorated
    assert inspect.signature(cls.forward) == inspect.signature(decorated)


@pytest.mark.parametrize("name", ["own", "transformers"])
def test_a_layer_called_with_the_old_keyword(monkeypatch, name):
    decorator = _own_decorator() if name == "own" else _transformers_decorator()
    if decorator is None:
        pytest.skip("this transformers has no deprecate_kwarg")
    M = P._load()
    P._counted_compile(monkeypatch)
    torch._dynamo.reset()
    got = []

    class KeywordDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        @decorator
        def forward(
            self,
            hidden_states,
            cache = None,
            **kwargs,
        ):
            got.append((cache, sorted(kwargs)))
            return self.proj(hidden_states)

    M._wrap(KeywordDecoderLayer, {})
    layer, value, x = KeywordDecoderLayer(), object(), torch.randn(1, 6, 8)
    for mode in (layer.train(), layer.eval()):
        for old in ({"past_key_values": value}, {"past_key_values": object(), "cache": value}):
            got.clear()
            with pytest.warns(
                FutureWarning, match = "`past_key_values` is deprecated.*Use `cache` instead"
            ):
                mode(x, **old)
            assert got == [(value, [])]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        layer(x, cache = value)
    torch._dynamo.reset()
