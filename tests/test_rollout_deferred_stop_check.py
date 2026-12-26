# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""RL rollouts let transformers' DeferredStopCheck defer the per-token stop read on CUDA.

CPU tests check the gate (only inside rl_generation, CUDA, not an assistant, cache rules, kill switch);
the GPU test checks that a sampled generate() returns the same tokens with and without the deferral."""

import importlib.util
import inspect
import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

generation_utils = pytest.importorskip("transformers.generation.utils")
if not hasattr(generation_utils, "DeferredStopCheck"):
    pytest.skip(reason = "transformers < 5.17 has no DeferredStopCheck", allow_module_level = True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_decode_graphs():
    path = os.path.join(ROOT, "unsloth", "models", "_decode_graphs.py")
    spec = importlib.util.spec_from_file_location("_rl12_decode_graphs_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dg(monkeypatch):
    cls = generation_utils.DeferredStopCheck
    # The stock check: an earlier test's own copy of the module may have wrapped it, and only one wrapper is installed.
    monkeypatch.setattr(cls, "is_supported", staticmethod(inspect.unwrap(cls.is_supported)))
    module = _load_decode_graphs()
    yield module


class _Cache:
    def __init__(
        self,
        croppable,
        layers = (),
    ):
        self.is_croppable = croppable
        self.layers = list(layers)


def _supported(
    device,
    cache = None,
    returned = False,
    assistant = False,
):
    return generation_utils.DeferredStopCheck.is_supported(
        torch.device(device), cache, returned, is_assistant = assistant
    )


def test_cuda_defers_only_inside_rollout(dg):
    assert not _supported("cuda")
    with dg.rl_generation():
        assert generation_utils.DeferredStopCheck.is_supported.__dict__.get(
            "_unsloth_rollout_stop_check"
        )
        assert _supported("cuda")
        assert _supported("cuda", _Cache(False), returned = False)
        assert _supported("cuda", _Cache(True), returned = True)
        assert not _supported("cuda", _Cache(False), returned = True)
        assert not _supported("cuda", assistant = True)
        assert not _supported("cpu")
    assert not _supported("cuda")
    assert dg._ROLLOUT_STOP_CHECK["deferred"] == 3


@pytest.mark.skipif(
    not hasattr(generation_utils, "LinearAttentionCacheLayerMixin"),
    reason = "transformers < 5.26 has no compiled CUDA deferral rules to inherit",
)
def test_returned_linear_attention_cache_follows_transformers(dg):
    class _Linear(generation_utils.LinearAttentionCacheLayerMixin):
        def __init__(self):
            pass

    _Linear.__abstractmethods__ = frozenset()
    with dg.rl_generation():
        assert not _supported("cuda", _Cache(True, [_Linear()]), returned = True)
        assert _supported("cuda", _Cache(True, [_Linear()]), returned = False)


def test_returned_tuple_cache_is_not_deferred(dg):
    """The fast decode path returns its KV cache as a tuple (PPO rollouts ask for the dict output)."""
    layer = (torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
    with dg.rl_generation():
        assert not _supported("cuda", (layer,), returned = True)
        assert _supported("cuda", (layer,), returned = False)


def test_studio_and_plain_generate_scopes_unchanged(dg):
    with dg.studio_generation():
        assert not _supported("cuda")
    with dg.generate_scope():
        assert not _supported("cuda")
    # Installed by the first rollout; Studio scopes still do not defer afterwards.
    with dg.rl_generation():
        pass
    with dg.studio_generation():
        assert not _supported("cuda")


def test_kill_switch(dg, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROLLOUT_DEFERRED_STOP", "0")
    with dg.rl_generation():
        assert not _supported("cuda")


def test_original_answers_kept(dg):
    # MPS stays deferred everywhere, as transformers decides.
    with dg.rl_generation():
        pass
    assert _supported("mps") == generation_utils.DeferredStopCheck.is_supported.__wrapped__(
        torch.device("mps"), None, False, is_assistant = False
    )


def test_install_idempotent(dg):
    assert dg.install_rollout_stop_check()
    first = generation_utils.DeferredStopCheck.is_supported
    assert dg.install_rollout_stop_check()
    assert generation_utils.DeferredStopCheck.is_supported is first


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
def test_cuda_generate_same_tokens(dg):
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 256,
        eos_token_id = 3,
        pad_token_id = 0,
        bos_token_id = 1,
    )
    model = AutoModelForCausalLM.from_config(config).cuda().eval()
    ids = torch.randint(4, 64, (6, 5), device = "cuda")
    counts = {"init": 0}
    cls = generation_utils.DeferredStopCheck
    init = cls.__init__

    def counted(self, *args, **kwargs):
        counts["init"] += 1
        return init(self, *args, **kwargs)

    outs = {}
    for eos_bias, tag in ((8.0, "eos"), (0.0, "len")):
        # eos: every row stops on EOS early (the extra step is undone); len: rows run to max_new_tokens.
        with torch.no_grad():
            model.lm_head.weight[3].fill_(0.0)
            model.lm_head.bias = None
        bias = torch.zeros(64, device = "cuda")
        bias[3] = eos_bias

        class _Bias:
            def __call__(self, input_ids, scores):
                return scores + bias

        for deferred in (False, True):
            torch.manual_seed(1234)
            kwargs = dict(
                do_sample = True,
                max_new_tokens = 40,
                logits_processor = [_Bias()],
                temperature = 1.0,
                top_k = 0,
            )
            if deferred:
                cls.__init__ = counted
                try:
                    with dg.rl_generation():
                        out = model.generate(ids, **kwargs)
                finally:
                    cls.__init__ = init
            else:
                out = model.generate(ids, **kwargs)
            outs[(tag, deferred)] = out
        assert torch.equal(outs[(tag, False)], outs[(tag, True)]), tag
    assert counts["init"] == 2
    assert outs[("eos", True)].shape[1] < ids.shape[1] + 40
