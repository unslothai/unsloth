"""Real HF eager forwards with a CPU-only attention double; no device or graph use."""

import contextlib
import json
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from threading import Event, Thread
from unittest.mock import patch
import torch
from torch.nn import functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model
from transformers.models.qwen3 import modeling_qwen3 as hf

root, report = sys.argv[1:]
sys.path.insert(0, str(Path(root).resolve()))
from unsloth_pto_backend import streaming_backend as stream
from unsloth_pto_tokens import generate_tokens
from unsloth_pto_tokens._session import PrivateTokenGeneration
from unsloth_pto_backend.scoped_backend import GenerationBackend

torch.manual_seed(46)
cfg = Qwen3Config(
    vocab_size = 64,
    hidden_size = 256,
    intermediate_size = 64,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 128,
    pad_token_id = 0,
    eos_token_id = 63,
    attn_implementation = "eager",
)
base, other = (Qwen3ForCausalLM(cfg).eval() for _ in range(2))
owner = get_peft_model(
    base, LoraConfig(r = 2, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM")
).eval()
assert owner.config is other.config and base.model.config is other.model.config
controller = None
ids = torch.tensor([[2, 7, 9]])
opts = dict(
    attention_mask = torch.ones_like(ids),
    max_new_tokens = 2,
    do_sample = False,
    eos_token_id = None,
    return_dict_in_generate = True,
    disable_compile = True,
    pad_token_id = 0,
)


def call(model):
    cache = DynamicCache(config = model.config)
    value = generate_tokens(
        model, ids, controller = controller if model is owner else None, past_key_values = cache, **opts
    )
    assert value.past_key_values is cache
    return dict(ids = value.sequences.tolist(), length = cache.get_seq_length())


def capture(model):
    try:
        return call(model)
    except Exception as e:
        return dict(error = type(e).__name__, detail = str(e))


native = {k: call(v) for k, v in [("owner", owner), ("other", other)]}
counts = Counter()


class Attention:
    def attention(self, q, k, v, intervals):
        counts["prefill"] += 1
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim = 1), v.repeat_interleave(2, dim = 1), is_causal = True
        )

    def decode(self, q, k, v, mask):
        counts["decode"] += 1
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim = 1), v.repeat_interleave(2, dim = 1)
        )


from contextvars import ContextVar

b = GenerationBackend.__new__(GenerationBackend)
b._phase = ContextVar("scope", default = "reference")
b._attention_layers = {id(base.model.layers[0].self_attn)}
b._model_ids = {id(base.model)}
b.phase_name = "reference"
b.native_attention = hf.eager_attention_forward
b.mask_cache = {}
b.counts = Counter()
b.shape_counts = Counter()
b.layer_counts = Counter()
b.runtime = b.decode_runtime = Attention()
with (
    patch.object(hf, "eager_attention_forward", b.attention),
    patch.object(hf, "create_causal_mask", b._mask_factory(hf.create_causal_mask)),
):
    controller = SimpleNamespace(
        model = owner, runtime = None, backend = b, closed = False, counts = Counter()
    )
    controller.generate_tokens = PrivateTokenGeneration(controller)
    fallback = capture(owner)
    other_idle = capture(other)
    with b.phase("generation"):
        active_other = capture(other)
        after_foreign = dict(counts)
        fallback_calls = controller.counts["private_native_fallbacks"]
        # A deliberately explicit same-math eager route, independently of the graph wrapper.
        controller.generate_tokens.detach()
        controller = None
        active_owner = capture(owner)
        thread_results = []
        thread = Thread(target = lambda: thread_results.append(capture(owner)))
        before_thread = dict(counts)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
        after_thread = dict(counts)
result = dict(
    native = native,
    attached_external_cache = fallback,
    other_idle = other_idle,
    other_during_generation = active_other,
    counts_after_foreign = after_foreign,
    owner_explicit = active_owner,
    counts_before_thread = before_thread,
    other_thread = thread_results[0],
    counts_after_thread = after_thread,
)
checks = dict(
    external_cache_and_native_ids = fallback == native["owner"] and fallback_calls == 1,
    foreign_idle = other_idle == native["other"],
    foreign_active = active_other == native["other"] and not after_foreign,
    owner_admitted = before_thread == {"prefill": 1, "decode": 1} and active_owner == native["owner"],
    other_thread_native = thread_results == [native["owner"]] and after_thread == before_thread,
)
report = Path(report)
report.write_text(json.dumps(dict(checks = checks, observations = result), indent = 2) + "\n")
print(json.dumps(checks))
assert all(checks.values())
