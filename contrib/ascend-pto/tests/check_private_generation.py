"""Real CPU HF generation with the device-input gate and synchronization modeled."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import (
    DynamicCache,
    GenerationConfig,
    GenerationMixin,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.cache_utils import DynamicLayer

from unsloth_pto_tokens._session import PrivateTokenGeneration
from unsloth_pto_tokens import generate_tokens


class Wrapped(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.native_calls = 0

    def get_base_model(self):
        return self.base

    def generate(self, *args, **kwargs):
        self.native_calls += 1
        return self.base.generate(*args, **kwargs)


class CPUReference(PrivateTokenGeneration):
    def _standard_wrapper(self):
        return isinstance(self.controller.model, Wrapped)

    def _supported_inputs(self, ids, mask):
        return ids.dtype == torch.long and ids.shape[0] == 4 and bool(mask.eq(1).all())

    def _synchronize(self):
        self.syncs += 1


torch.manual_seed(496)
m = Qwen3ForCausalLM(
    Qwen3Config(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 128,
        eos_token_id = 127,
        pad_token_id = 0,
    )
).eval()
wrapper = Wrapped(m)


@contextmanager
def phase(name):
    assert name == "generation"
    yield


controller = SimpleNamespace(
    model = wrapper,
    counts = Counter(),
    closed = False,
    runtime = object(),
    min_key_length = 5,
    max_key_length = 16,
    backend = SimpleNamespace(phase = phase),
)
session = CPUReference(controller)
session.syncs = 0
ids = torch.tensor([[1, 7, 15, 19]]).expand(4, -1).contiguous()
mask = torch.ones_like(ids)
cfg = GenerationConfig(
    do_sample = True,
    top_p = 0.9,
    top_k = 12,
    temperature = 0.8,
    max_new_tokens = 3,
    use_cache = True,
    cache_implementation = "dynamic",
    eos_token_id = 127,
    pad_token_id = 0,
    disable_compile = True,
)
opts = dict(attention_mask = mask, generation_config = cfg)
initial = torch.get_rng_state()
expected = GenerationMixin.generate(m, ids, **opts)
expected_rng = torch.get_rng_state()
torch.set_rng_state(initial)
orig_prepare = GenerationMixin._prepare_cache_for_generation
seen = []
reentrant = []


def inspect_cache(self, *args, **kwargs):
    result = orig_prepare(self, *args, **kwargs)
    cache = args[1]["past_key_values"]
    seen.append([session.owns(cache), session.owns(DynamicCache(config = m.config))])
    if session.owns(cache) and not reentrant:
        reentrant.append(True)
        # Nested native generate owns a separate cache. Its execution never earns
        # the outer lease and the outer lease is restored on return.
        next_cfg = GenerationConfig(
            max_new_tokens = 1, do_sample = False, pad_token_id = 0, eos_token_id = 127
        )
        session(ids, attention_mask = mask, generation_config = next_cfg)
        reentrant.append(session.owns(cache))
    return result


with patch.object(GenerationMixin, "_prepare_cache_for_generation", inspect_cache):
    controller.generate_tokens = session
    actual = generate_tokens(wrapper, ids, controller = controller, **opts)
checks = {
    "real_HF_samples_equal": torch.equal(actual, expected),
    "final_rng_equal": torch.equal(expected_rng, torch.get_rng_state()),
    "private_and_foreign_cache_distinguished": [True, False] in seen,
    "nested_native_private_lease_excluded": [False, False] in seen and reentrant == [True, True],
    "ownership_cleared_and_drained": session.owner is None
    and session.cache is None
    and session.syncs == 1,
    "caller_config_unchanged": cfg.cache_implementation == "dynamic",
}
prev = wrapper.native_calls
rich = session(ids, attention_mask = mask, generation_config = cfg, return_dict_in_generate = True)
checks["rich_result_delegates_with_cache"] = wrapper.native_calls == prev + 1 and isinstance(
    rich.past_key_values, DynamicCache
)
plain_options = dict(max_new_tokens = 2, pad_token_id = 0, eos_token_id = 127, use_cache = True)
external = DynamicCache(config = m.config)
prev = wrapper.native_calls
user_result = session(
    ids,
    attention_mask = mask,
    past_key_values = external,
    return_dict_in_generate = True,
    **plain_options,
)
checks["external_cache_identity_preserved"] = (
    wrapper.native_calls == prev + 1 and user_result.past_key_values is external
)
prev = wrapper.native_calls
with m.lm_head.register_forward_hook(lambda *args: None):
    session(ids, **opts)
checks["outer_hook_native_fallback"] = wrapper.native_calls == prev + 1
prev = wrapper.native_calls
with patch.object(
    session, "_supported_inputs", wraps = PrivateTokenGeneration._supported_inputs.__get__(session)
):
    session(ids, **opts)
checks["production_cpu_gate_native"] = wrapper.native_calls == prev + 1
prev = wrapper.native_calls
session(ids, attention_mask = mask, generation_config = cfg, streamer = None)
checks["unsupported_callback_key_native"] = wrapper.native_calls == prev + 1
prev = wrapper.native_calls
session(ids, attention_mask = mask, max_new_tokens = 32)
checks["unprepared_lengths_native"] = wrapper.native_calls == prev + 1
with patch.object(GenerationMixin, "generate", side_effect = RuntimeError("fault injection")):
    try:
        session(ids, **opts)
    except RuntimeError as exc:
        assert str(exc) == "fault injection"
checks["failed_session_quarantined"] = (
    session.failed and session.owner is None and session.cache is None and session.syncs == 2
)
prev = wrapper.native_calls
try:
    session(ids, **opts)
except RuntimeError as exc:
    checks["quarantined_runtime_reuse_rejected"] = (
        "quarantined" in str(exc) and wrapper.native_calls == prev
    )
else:
    checks["quarantined_runtime_reuse_rejected"] = False
print(
    json.dumps(
        dict(
            checks = checks,
            counts = dict(controller.counts),
            observed = seen,
            device = "cpu",
            device_arithmetic_executed = False,
        ),
        indent = 2,
    )
)
assert all(checks.values()), [k for k, v in checks.items() if not v]
