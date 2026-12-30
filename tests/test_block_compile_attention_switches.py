# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

# By file path: importing the unsloth package needs an accelerator.
_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_attention_switches", _PATH)
M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(M)

CUDA = torch.backends.cuda


class _SwitchDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(32, 32)

    def forward(self, hidden_states, **kwargs):
        x = self.proj(hidden_states).unflatten(-1, (4, 8)).transpose(1, 2)
        out = F.scaled_dot_product_attention(x, x, x, is_causal = True)
        return hidden_states + out.transpose(1, 2).flatten(2).sin()


@pytest.fixture(autouse = True)
def _clean(monkeypatch, tmp_path):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TORCH_COMPILE_CACHE_KEY_TAG", "")
    switches, original = M._attention_switches(), _SwitchDecoderLayer.forward
    config = getattr(torch.compiler, "config", None)
    tag = getattr(config, "cache_key_tag", None)
    torch._dynamo.reset()
    yield
    M._set_attention_switches(switches)
    if tag is not None:
        config.cache_key_tag = tag
    M._TAGGED_SWITCHES[0] = None
    _SwitchDecoderLayer.forward = original
    torch._dynamo.reset()


def _only_math():
    CUDA.enable_flash_sdp(False)
    CUDA.enable_mem_efficient_sdp(False)


def _kernel(run):
    """Which attention kernel ran: "flash" or "math"."""
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as profile:
        out = run()
    names = {event.key for event in profile.key_averages()}
    return "flash" if any("scaled_dot_product_flash" in n for n in names) else "math", out


def _x():
    return torch.randn(2, 16, 32, generator = torch.Generator().manual_seed(0), requires_grad = True)


def _fresh_layer():
    """What a new process does: no graph in memory, the folder of stored graphs stays."""
    forward = _SwitchDecoderLayer.forward
    _SwitchDecoderLayer.forward = getattr(forward, "_unsloth_block_original", forward)
    torch._dynamo.reset()
    M._TAGGED_SWITCHES[0] = None
    M._wrap(_SwitchDecoderLayer, {})
    return _SwitchDecoderLayer().train()


def test_a_stored_graph_of_another_attention_kernel_is_not_used():
    x = _x()
    assert _kernel(lambda: _fresh_layer()(x))[0] == "flash"
    _only_math()
    assert _kernel(lambda: _fresh_layer()(x))[0] == "math"
    CUDA.enable_flash_sdp(True)
    CUDA.enable_mem_efficient_sdp(True)
    assert _kernel(lambda: _fresh_layer()(x))[0] == "flash"


def test_a_switch_between_two_steps_is_followed_without_new_graphs_each_time():
    layer, x = _fresh_layer(), _x()
    assert _kernel(lambda: layer(x))[0] == "flash"
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        assert _kernel(lambda: layer(x))[0] == "math"
    assert _kernel(lambda: layer(x))[0] == "flash"
    frames = torch._dynamo.utils.counters["frames"]["ok"]
    for _ in range(3):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            assert _kernel(lambda: layer(x))[0] == "math"
        assert _kernel(lambda: layer(x))[0] == "flash"
    assert torch._dynamo.utils.counters["frames"]["ok"] == frames


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_recompute_after_the_scope_takes_the_kernel_of_its_forward(reentrant):
    layer, x = _fresh_layer(), _x()
    _kernel(lambda: layer(x))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        out = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant = reentrant)
    before = M._attention_switches()
    assert _kernel(lambda: out.sum().backward())[0] == "math"
    assert M._attention_switches() == before


@pytest.mark.skipif(
    not isinstance(getattr(getattr(torch.compiler, "config", None), "cache_key_tag", None), str),
    reason = "this torch has no tag in the key of stored graphs",
)
def test_the_key_stays_as_it_is_with_the_switches_of_torch():
    torch.compiler.config.cache_key_tag = "mine"
    M._tag_attention_switches(M._attention_switches())
    assert torch.compiler.config.cache_key_tag == "mine"
    _only_math()
    M._tag_attention_switches(M._attention_switches())
    assert torch.compiler.config.cache_key_tag.startswith("mine," + M._ATTENTION_CACHE_TAG)
    CUDA.enable_flash_sdp(True)
    CUDA.enable_mem_efficient_sdp(True)
    M._tag_attention_switches(M._attention_switches())
    assert torch.compiler.config.cache_key_tag == "mine"
