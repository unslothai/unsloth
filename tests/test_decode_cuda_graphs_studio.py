# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loaded by file path, since importing unsloth needs an accelerator."""

import importlib.util
import threading
import types
from pathlib import Path

import pytest
import torch
from real_accelerator import has_real_cuda

ENV = "UNSLOTH_DECODE_CUDA_GRAPHS"
_SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_decode_graphs.py"


@pytest.fixture
def G(monkeypatch):
    spec = importlib.util.spec_from_file_location("_unsloth_decode_graphs_studio", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ENABLED = None
    module._STUDIO_DEFAULT_OK = True
    monkeypatch.delenv(ENV, raising = False)
    return module


def test_studio_scope_turns_graphs_on_for_nvidia_cuda(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    assert G.enabled() is False
    with G.studio_generation():
        assert G.enabled() is True
        with G.rl_generation():
            assert G.enabled() is True
        assert G.enabled() is True
    assert G.enabled() is False


def test_studio_scope_honours_the_variable(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    monkeypatch.setenv(ENV, "0")
    with G.studio_generation():
        assert G.enabled() is False
    monkeypatch.setattr(G, "ENABLED", False)
    monkeypatch.setenv(ENV, "1")
    with G.studio_generation():
        assert G.enabled() is False


def test_studio_scope_stays_eager_off_nvidia(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", False)
    with G.studio_generation():
        assert G.enabled() is False
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    assert G._default_ok() is False


def test_studio_scope_is_per_thread(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    seen = []
    with G.studio_generation():
        t = threading.Thread(target = lambda: seen.append(G.enabled()))
        t.start()
        t.join()
        assert G.enabled() is True
    assert seen == [False]


def test_studio_scope_unwinds_on_error(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    with pytest.raises(RuntimeError):
        with G.studio_generation():
            raise RuntimeError("generate failed")
    assert G.enabled() is False


def _on(
    module,
    monkeypatch,
    system = "win32",
    machine = "AMD64",
    hip = None,
    cards = ((12, 0),),
    started = True,
):
    """The module as it is on this system with these cards (their compute capabilities)."""
    monkeypatch.setattr(module.sys, "platform", system)
    monkeypatch.setattr(module.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: started)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: cards[device])
    monkeypatch.setattr(module, "_STUDIO_DEFAULT_OK", module._studio_default_ok())
    monkeypatch.setattr(module, "_DEFAULT_OK", True)


def _model(device = "cuda:0", **places):
    return types.SimpleNamespace(device = torch.device(device), hf_device_map = places or None)


@pytest.mark.parametrize(
    "system, machine, hip, card, on",
    [
        ("linux", "x86_64", None, (8, 6), True),
        ("linux", "aarch64", None, (12, 1), True),
        ("linux", "x86_64", "7.2.0", (11, 0), True),
        ("win32", "AMD64", None, (12, 0), True),
        ("win32", "AMD64", None, (8, 6), False),
        ("win32", "AMD64", None, (8, 9), False),
        ("win32", "AMD64", None, (12, 1), False),
        ("win32", "AMD64", "7.2.0", (12, 0), False),
        ("win32", "ARM64", None, (12, 1), False),
        ("win32", "ARM64", None, (12, 0), False),
    ],
)
def test_where_the_default_is_on(G, monkeypatch, system, machine, hip, card, on):
    _on(G, monkeypatch, system, machine, hip, [card])
    for scope in (G.studio_generation(), G.generate_scope(_model())):
        with scope:
            assert G.enabled() is on
        assert G.enabled() is False


def test_the_variable_turns_graphs_on_for_other_cards_on_windows(G, monkeypatch):
    _on(G, monkeypatch, cards = [(8, 9)])
    monkeypatch.setenv(ENV, "1")
    with G.generate_scope(_model()):
        assert G.enabled() is True


def test_each_card_answers_for_itself_on_windows(G, monkeypatch):
    _on(G, monkeypatch, cards = [(12, 0), (8, 9)])
    assert G.default_on(_model("cuda:0")) is True
    assert G.default_on(_model("cuda")) is True
    assert G.default_on(_model("cuda:1")) is False
    assert G.default_on(_model("cuda:0", embed = 0, layers = "cuda:0", head = "cpu")) is True
    assert G.default_on(_model("cuda:0", embed = 0, layers = 1)) is False
    assert G.default_on(_model("cpu")) is False
    assert G.default_on(_model("cpu", embed = torch.device("cuda", 0), layers = "disk")) is True
    assert G.default_on(_model("cpu", embed = "1", layers = "cuda")) is False
    # Studio's scope knows no model: the generate() inside it asks for its own card.
    with G.studio_generation():
        assert G.enabled() is False
        with G.generate_scope(_model("cuda:0")):
            assert G.enabled() is True
        with G.generate_scope(_model("cuda:1")):
            assert G.enabled() is False


def test_asking_does_not_start_cuda(G, monkeypatch):
    _on(G, monkeypatch, started = False)

    def started(*args):
        raise AssertionError("CUDA was started")

    for name in ("device_count", "current_device", "get_device_capability"):
        monkeypatch.setattr(torch.cuda, name, started)
    assert G._studio_default_ok() is None
    assert G.default_on() is False
    assert G.default_on(_model("cpu")) is False


def test_studio_scope_can_be_off_by_default(G, monkeypatch):
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    monkeypatch.setattr(G, "_STUDIO_DEFAULT_OK", False)
    with G.studio_generation():
        assert G.enabled() is False
        with G.rl_generation():
            assert G.enabled() is True
        assert G.enabled() is False
    assert G.enabled() is False
    monkeypatch.setenv(ENV, "1")
    with G.studio_generation():
        assert G.enabled() is True


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA only")
def test_studio_generate_graphed_plain_generate_eager(monkeypatch):
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import unsloth.models._decode_graphs as G

    if not G._DEFAULT_OK:
        pytest.skip("the default is NVIDIA CUDA only")
    if not G.default_on():
        pytest.skip("the Studio default is off on this system")
    model, tok = FastLanguageModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM", max_seq_length = 2048, load_in_4bit = False
    )
    FastLanguageModel.for_inference(model)
    enc = tok(["Once upon a time there was"], return_tensors = "pt").to("cuda")

    def gen():
        out = model.generate(
            **enc, max_new_tokens = 24, min_new_tokens = 24, do_sample = False,
            output_logits = True, return_dict_in_generate = True,
        )  # fmt: skip
        return out.sequences.cpu(), torch.stack(out.logits).cpu()

    def replays():
        return G.stats(model).get("replays", 0)

    # Plain generate() graphs by default too; =0 is the eager reference.
    monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "0")
    eager = gen()
    assert replays() == 0
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS")
    with G.studio_generation():
        graphed = gen()
    assert replays() == 24 - 2 and G.stats(model)["disabled"] is None
    assert torch.equal(eager[0], graphed[0]) and torch.equal(eager[1], graphed[1])
    assert torch.equal(gen()[1], eager[1]) and replays() == 2 * (24 - 2)
    G.release_for_training(model)
    assert G.stats(model)["graphs"] == 0
    assert not any("paged_attention" in m.__dict__ for m in model.modules())
