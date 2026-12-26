# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""FastLanguageModel and FastModel resolve a model and an adapter's base by the same rules. No weights are loaded."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from unsloth.models import loader, loader_utils  # noqa: E402

FP8_BASE = "unsloth/Qwen3-VL-8B-Instruct-FP8"
LOADERS = [loader.FastLanguageModel, loader.FastModel]
both_loaders = pytest.mark.parametrize("cls", LOADERS, ids = lambda c: c.__name__)


class _Stop(Exception):
    pass


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(loader, "hf_login", lambda token: token)  # never a login saved on this host
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)
    monkeypatch.setattr(loader, "ALLOW_PREQUANTIZED_MODELS", True)
    monkeypatch.setattr(loader, "get_transformers_model_type", lambda *a, **k: ["llama"])
    for module in (loader, loader_utils):  # nor a repo cached on it
        monkeypatch.setattr(module, "_prefer_legacy_lowercase_cache", lambda name, *a, **k: name)
    monkeypatch.setattr(loader_utils, "_complete_in_cache", lambda *a, **k: False)


def _adapter(
    tmp_path,
    base,
    name = "adapter",
):
    path = tmp_path / name
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": base, "r": 8})
    )
    return str(path)


def _resolved_base(cls, adapter, **kwargs):
    seen = []

    def report(name):
        seen.append(name)
        if name != adapter:
            raise _Stop

    with pytest.raises(_Stop):
        cls.from_pretrained(adapter, load_in_4bit = False, on_model_resolved = report, **kwargs)
    return seen[-1]


@both_loaders
def test_an_adapter_trained_on_an_fp8_repo_reloads_on_it(offline, tmp_path, cls):
    adapter = _adapter(tmp_path, FP8_BASE)
    assert _resolved_base(cls, adapter, load_in_fp8 = True).lower() == FP8_BASE.lower()
    assert _resolved_base(cls, adapter) == FP8_BASE.removesuffix("-FP8")


@both_loaders
def test_fp8_on_a_4bit_base_takes_its_fp8_or_16bit_copy(offline, monkeypatch, tmp_path, cls):
    # An adapter trained in 4bit records the 4-bit repo, which holds no FP8 or 16-bit weights.
    monkeypatch.setattr(loader, "_fp8_load_as_is", lambda *a: True)
    no_fp8_copy = "unsloth/DeepSeek-R1-0528-Qwen3-8B"
    adapter = _adapter(tmp_path, f"{no_fp8_copy}-unsloth-bnb-4bit", "without")
    assert _resolved_base(cls, adapter, load_in_fp8 = True) == no_fp8_copy
    adapter = _adapter(tmp_path, "unsloth/Llama-3.2-1B-Instruct-bnb-4bit", "with")
    assert loader_utils._is_fp8_checkpoint_name(_resolved_base(cls, adapter, load_in_fp8 = True))


@both_loaders
def test_the_16bit_copy_of_a_4bit_base_is_converted_to_fp8(offline, monkeypatch, tmp_path, cls):
    def convert(name, mode, **kwargs):
        raise _Stop(name, mode, kwargs["revision"])

    monkeypatch.setattr(loader, "_get_fp8_mode_and_check_settings", lambda *a: "row")
    monkeypatch.setattr(loader, "_fp8_load_as_is", lambda name, *a: name != no_fp8_copy)
    monkeypatch.setattr(loader, "_offline_quantize_to_fp8", convert)
    no_fp8_copy = "unsloth/DeepSeek-R1-0528-Qwen3-8B"
    adapter = _adapter(tmp_path, f"{no_fp8_copy}-unsloth-bnb-4bit")
    with pytest.raises(_Stop) as caught:
        cls.from_pretrained(adapter, load_in_4bit = False, load_in_fp8 = True)
    assert caught.value.args == (no_fp8_copy, "row", None)


def test_a_pin_is_dropped_only_with_the_repo_it_belongs_to(offline, monkeypatch):
    def pin_used(base):
        seen = []
        monkeypatch.setattr(
            loader, "_adapter_base_revision", lambda source, *a: seen.append(source)
        )
        source = {"revision": "abc"}
        _resolve(monkeypatch, base, fast_inference = False, vllm_loads = False, fp8_source = source)
        return seen == [source]

    assert pin_used("org/base-bnb-4bit")
    assert not pin_used("unsloth/DeepSeek-R1-0528-Qwen3-8B-unsloth-bnb-4bit")


def _resolve(
    monkeypatch,
    base,
    load_in_4bit = False,
    prequantized = False,
    converted = None,
    **kwargs,
):
    monkeypatch.setattr(loader, "USE_MODELSCOPE", False)
    monkeypatch.setattr(loader, "_adapter_base_is_mistral_format", lambda *a: False)
    monkeypatch.setattr(loader, "_fp8_checkpoint_is_prequantized", lambda *a: prequantized)
    monkeypatch.setattr(
        loader, "_adapter_base_in_fp8", lambda base, mapped, *a, **k: converted or (mapped, None)
    )
    options = dict(
        use_exact_model_name = False,
        fast_inference = True,
        vllm_loads = True,
        full_finetuning = False,
        text_only = False,
        fp8_source = None,
        on_model_resolved = None,
    )
    name, _, _, _, load_in_fp8, *_ = loader._resolve_adapter_base(
        base,
        load_in_4bit,
        False,
        False,
        True,
        {},
        token = None,
        trust_remote_code = False,
        **{**options, **kwargs},
    )
    return name, load_in_fp8


def test_an_fp8_adapter_base_is_not_quantized_to_fp8_again(offline, monkeypatch):
    """A flag left on asks vLLM for online FP8, which refuses GPUs older than the H100."""
    name, left = _resolve(monkeypatch, "unsloth/Llama-3.2-1B-Instruct")
    assert loader_utils._is_fp8_checkpoint_name(name) and left is False
    exact = dict(use_exact_model_name = True, prequantized = True)
    assert _resolve(monkeypatch, "org/base-FP8", **exact) == ("org/base-FP8", False)
    # No FP8 weights anywhere: the request stays for vLLM to serve.
    assert _resolve(monkeypatch, "unsloth/DeepSeek-R1-0528-Qwen3-8B")[1] is True
    # A base converted here is tagged with its FP8 mode by the caller, although its folder is named as an FP8 repo.
    copy = ("/cache/base-fp8-block", "block")
    assert _resolve(monkeypatch, "org/base", converted = copy, fast_inference = False) == (
        copy[0],
        True,
    )
    # The caller's precision check still has to see a conflicting request.
    assert _resolve(monkeypatch, "unsloth/Llama-3.2-1B-Instruct", load_in_4bit = True)[1] is True


@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_fast_language_model_hands_the_fp8_request_to_fast_model(
    offline, monkeypatch, load_in_4bit
):
    def config(name, **kwargs):
        return SimpleNamespace(model_type = "qwen3_vl", architectures = [])

    def adapter(name, **kwargs):
        raise ValueError("Can't find 'adapter_config.json'")

    def delegated(**kwargs):
        raise _Stop(kwargs["model_name"], kwargs["load_in_4bit"], kwargs["load_in_fp8"])

    monkeypatch.setattr(loader, "AutoConfig", SimpleNamespace(from_pretrained = config))
    monkeypatch.setattr(loader, "PeftConfig", SimpleNamespace(from_pretrained = adapter))
    monkeypatch.setattr(loader, "get_transformers_model_type", lambda *a, **k: ["qwen3_vl"])
    monkeypatch.setattr(loader.FastModel, "from_pretrained", staticmethod(delegated))
    name = FP8_BASE.removesuffix("-FP8")
    with pytest.raises(_Stop) as caught:
        loader.FastLanguageModel.from_pretrained(name, load_in_4bit = load_in_4bit, load_in_fp8 = True)
    # load_in_4bit is on by default, and FastModel refuses it next to FP8: that load stays 4-bit.
    assert caught.value.args == (name, load_in_4bit, not load_in_4bit)


@both_loaders
def test_every_read_of_an_adapter_base_uses_the_callers_cache_dir(
    offline, monkeypatch, tmp_path, cls
):
    base, cache, reads = "org/base", str(tmp_path / "cache"), []

    def config(name, **kwargs):
        if name != base:
            raise ValueError("no config.json")
        reads.append(kwargs.get("cache_dir"))
        return transformers.LlamaConfig()

    def after_the_last_read(model_config, model_types):
        if model_config is not None:
            raise _Stop

    monkeypatch.setattr(loader, "AutoConfig", SimpleNamespace(from_pretrained = config))
    monkeypatch.setattr(loader, "_raise_if_modeling_ignores_config", after_the_last_read)
    with pytest.raises(_Stop):
        cls.from_pretrained(
            _adapter(tmp_path, base),
            load_in_4bit = False,
            token = "hf_x",
            cache_dir = cache,
            local_files_only = True,
        )
    assert reads and set(reads) == {cache}


@both_loaders
def test_a_failed_load_leaves_hub_progress_bars_on(offline, tmp_path, cls):
    from huggingface_hub.utils import are_progress_bars_disabled, enable_progress_bars

    enable_progress_bars()
    if are_progress_bars_disabled():
        pytest.skip("HF_HUB_DISABLE_PROGRESS_BARS is set")
    try:
        with pytest.raises(RuntimeError, match = "Both AutoConfig and PeftConfig loading failed"):
            cls.from_pretrained(str(tmp_path), load_in_4bit = False)
        assert not are_progress_bars_disabled()
    finally:
        enable_progress_bars()


def test_only_the_refused_diffusion_type_takes_the_diffusion_loader(offline, monkeypatch, tmp_path):
    def refused(name, **kwargs):
        raise ValueError(
            "The checkpoint you are trying to load has model type `diffusion_gemma` but Transformers "
            "does not recognize this architecture."
        )

    def diffusion(**kwargs):
        raise _Stop

    monkeypatch.setattr(loader.FastDiffusionModel, "from_pretrained", staticmethod(diffusion))
    # A repo that only has the type in its name is an ordinary adapter.
    adapter = _adapter(tmp_path, "unsloth/Llama-3.2-1B-Instruct", "diffusion_gemma-lora")
    assert _resolved_base(loader.FastModel, adapter) == "unsloth/Llama-3.2-1B-Instruct"
    monkeypatch.setattr(loader, "AutoConfig", SimpleNamespace(from_pretrained = refused))
    with pytest.raises(_Stop):
        loader.FastModel.from_pretrained(str(tmp_path), load_in_4bit = False)
    with pytest.raises(ValueError, match = "is not supported yet in `transformers=="):
        loader.FastLanguageModel.from_pretrained(str(tmp_path), load_in_4bit = False)
