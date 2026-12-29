# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""`cache_dir` filled by hand or moved from another computer: an offline load finds every file there."""

import json
import threading
import weakref
from types import SimpleNamespace

import huggingface_hub.constants as constants
import pytest
import transformers.utils.hub as hub
from transformers import AutoConfig

import unsloth  # noqa: F401
from unsloth import _no_network
from unsloth.models.loader_utils import _offline_aware_load

NAME, SHA = "someone/tiny", "0" * 40


def _fill(
    folder,
    size,
    name = NAME,
    weights = True,
):
    repo = folder / ("models--" + name.replace("/", "--"))
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text(SHA)
    (repo / "snapshots" / SHA).mkdir(parents = True)
    config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": size}
    (repo / "snapshots" / SHA / "config.json").write_text(json.dumps(config))
    if weights:
        (repo / "snapshots" / SHA / "model.safetensors").touch()


@pytest.fixture
def caches(tmp_path, monkeypatch):
    default, other = tmp_path / "default", tmp_path / "other"
    default.mkdir(), other.mkdir()
    for owner in (constants, hub):
        for name in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
            if name in vars(owner):
                monkeypatch.setattr(owner, name, str(default))
    return default, other


def _loader(calls, after = None):
    @_offline_aware_load
    def load(
        name,
        cache_dir = None,
        local_files_only = False,
    ):
        calls.append(constants.HF_HUB_CACHE)
        config = AutoConfig.from_pretrained(name)  # passes no cache_dir on
        if after is not None:
            after()
        return config

    return load


def _paths():
    return constants.HF_HUB_CACHE, getattr(hub, "TRANSFORMERS_CACHE", None)


def test_files_only_in_cache_dir(caches, capsys):
    default, other = caches
    _fill(other, 64)
    before, calls = _paths(), []
    config = _loader(calls)(NAME, cache_dir = other, local_files_only = True)
    assert config.hidden_size == 64
    assert calls == [str(default), str(other)]
    assert _paths() == before
    assert capsys.readouterr().out.count("Offline, so every file was read from") == 1


def test_the_default_cache_goes_first(caches, capsys):
    """A config in the default cache with the weights in cache_dir loaded before, and still does."""
    default, other = caches
    _fill(default, 32)
    _fill(other, 64)
    calls = []
    assert _loader(calls)(NAME, cache_dir = other, local_files_only = True).hidden_size == 32
    assert calls == [str(default)]
    assert "Offline" not in capsys.readouterr().out


def test_nested_loaders_try_once(caches):
    default, other = caches
    _fill(other, 64, "someone/else")
    calls = []
    inner = _loader(calls)
    outer = _offline_aware_load(lambda name, **kwargs: inner(name, **kwargs))
    before = _paths()
    with pytest.raises(OSError) as error:
        outer(NAME, cache_dir = other, local_files_only = True)
    assert calls == [str(default), str(other)]
    assert _paths() == before
    assert str(other) in "".join(getattr(error.value, "__notes__", [str(other)]))


@pytest.mark.parametrize("folder", [None, "default", "empty", "missing"])
def test_no_second_try_without_another_cache(caches, folder):
    default, other = caches
    _fill(default, 32, "someone/else")
    cache_dir = {None: None, "default": default, "empty": other, "missing": other / "no"}[folder]
    calls = []
    with pytest.raises(OSError):
        _loader(calls)(NAME, cache_dir = cache_dir, local_files_only = True)
    assert calls == [str(default)]


def test_other_errors_go_out_as_they_are(caches):
    default, other = caches
    _fill(other, 64)
    before, calls = _paths(), []

    def out_of_memory():
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match = "out of memory"):
        _loader(calls, out_of_memory)(NAME, cache_dir = other, local_files_only = True)
    assert len(calls) == 2 and _paths() == before

    _fill(default, 32)
    calls.clear()
    with pytest.raises(RuntimeError, match = "out of memory"):
        _loader(calls, out_of_memory)(NAME, cache_dir = other, local_files_only = True)
    assert len(calls) == 1


def test_the_network_fails_during_the_load(caches):
    default, other = caches
    _fill(other, 64)
    calls = []

    @_offline_aware_load
    def load(
        name,
        cache_dir = None,
        local_files_only = False,
    ):
        calls.append(constants.HF_HUB_CACHE)
        if not local_files_only:
            raise ConnectionError("Failed to resolve 'huggingface.co'")
        return AutoConfig.from_pretrained(name)

    assert load(NAME, cache_dir = other).hidden_size == 64
    assert calls == [str(default), str(default), str(other)]


def test_the_first_model_is_freed_before_the_second_try(caches):
    default, other = caches
    _fill(default, 32)
    _fill(other, 64)
    seen = []

    class Model:
        pass

    @_offline_aware_load
    def load(
        name,
        cache_dir = None,
        local_files_only = False,
    ):
        assert not any(model() for model in seen)
        model = Model()
        model.itself = model
        seen.append(weakref.ref(model))
        if len(seen) == 1:
            try:
                raise FileNotFoundError("tokenizer.json")
            except OSError as error:
                raise RuntimeError("no tokenizer") from error
        return model

    assert load(NAME, cache_dir = other, local_files_only = True) is seen[1]()


def test_a_nested_switch_changes_nothing(caches):
    default, other = caches
    with _no_network.default_cache_is(other):
        with _no_network.default_cache_is(default / "third"):
            assert constants.HF_HUB_CACHE == str(other)
        assert constants.HF_HUB_CACHE == str(other)
    assert constants.HF_HUB_CACHE == str(default)


def _start(load, *args, **kwargs):
    results = []

    def run():
        try:
            results.append(load(*args, local_files_only = True, **kwargs).hidden_size)
        except Exception as error:
            results.append(error)

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    return thread, results


@pytest.mark.parametrize("fails", [False, True])
def test_a_load_that_starts_during_a_second_try_waits_for_the_default_cache(caches, fails):
    default, other = caches
    _fill(default, 32, "someone/else")
    _fill(other, 64)
    inside, go = threading.Event(), threading.Event()

    def pause():
        inside.set()
        assert go.wait(60)
        if fails:
            raise RuntimeError("out of memory")

    first, a = _start(_no_network.loads_without_network(_loader([], pause)), NAME, cache_dir = other)
    assert inside.wait(60)
    calls = []
    second, b = _start(_no_network.loads_without_network(_loader(calls)), "someone/else")
    second.join(0.5)
    assert second.is_alive() and not calls
    go.set()
    first.join(60), second.join(60)
    assert b == [32] and calls == [str(default)]
    assert str(a[0]) == ("out of memory" if fails else "64")
    assert constants.HF_HUB_CACHE == str(default) and not _no_network._LOADING


def test_no_second_try_while_another_thread_loads(caches):
    default, other = caches
    _fill(default, 32, "someone/else")
    _fill(other, 64)
    inside, go = threading.Event(), threading.Event()

    def pause():
        inside.set()
        assert go.wait(60)

    running, b = _start(_no_network.loads_without_network(_loader([], pause)), "someone/else")
    assert inside.wait(60)
    calls = []
    load = _no_network.loads_without_network(_loader(calls))
    with pytest.raises(OSError):
        load(NAME, cache_dir = other, local_files_only = True)
    assert calls == [str(default)]
    go.set()
    running.join(60)
    assert b == [32]
    assert load(NAME, cache_dir = other, local_files_only = True).hidden_size == 64


@pytest.mark.parametrize("name", [NAME, NAME + "-unsloth-bnb-4bit"])
@pytest.mark.parametrize("config_only", [False, True])
def test_an_offline_merge_reads_the_base_from_cache_dir(caches, monkeypatch, name, config_only):
    """An online load with cache_dir puts the config alone into the default cache."""
    default, other = caches
    _fill(other, 64)
    if config_only:
        _fill(default, 32, weights = False)
    model = SimpleNamespace(
        config = SimpleNamespace(_name_or_path = name), _unsloth_hub_cache_dir = str(other)
    )
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    with _no_network.cache_with_the_base_of(model):
        assert constants.HF_HUB_CACHE == str(default)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with _no_network.cache_with_the_base_of(model):
        assert constants.HF_HUB_CACHE == str(other)
    assert constants.HF_HUB_CACHE == str(default)
    if config_only:
        (default / "models--someone--tiny" / "snapshots" / SHA / "model.safetensors").touch()
    else:
        _fill(default, 32)
    with _no_network.cache_with_the_base_of(model):
        assert constants.HF_HUB_CACHE == str(default)
