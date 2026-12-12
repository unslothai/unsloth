"""Exercise actual factory, operator installer and Q/K hook failure on a real meta Qwen3."""

import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

target, out, kind = sys.argv[1:]
sys.path.insert(0, str(Path(target).resolve()))
import unsloth_pto_backend as package
import unsloth_pto_backend.streaming_backend as streaming
import unsloth_pto_backend.decode_attention as decode
import unsloth_pto_backend.grpo_decoder_runtime as gr
import unsloth_pto_backend.qknorm_rope_runtime as qr
from unsloth_pto_backend.w8a16 import W8A16Linear
from transformers.models.qwen3 import modeling_qwen3 as hf

entry = package.native_directory()
methods = gr.load("_p05_methods", entry / "operators-v1/source/module_install.py")
events = []


class Passive:
    def __init__(self, *args, **kw):
        self.pending = []

    def drain(self):
        events.append("runtime-drain")


class Operators(Passive):
    def drain(self):
        events.append("operator-drain")
        if kind == "drainfail":
            raise RuntimeError("pinned cleanup fault")

    def active(self):
        return False


class Queue(Passive):
    def __init__(self, *args, **kw):
        self.native = SimpleNamespace(
            load_qknorm_rope = lambda *args: events.append("qknorm ABI loaded"),
            drain = lambda *args: events.append("qknorm hook drain"),
        )
        self.cap = object()


class Driver:
    def __init__(
        self,
        m,
        b,
        s,
        token_only = False,
    ):
        self.generate_tokens = SimpleNamespace(failed = False)


config = Qwen3Config(
    vocab_size = 151936,
    hidden_size = 2048,
    intermediate_size = 6144,
    num_hidden_layers = 28,
    num_attention_heads = 16,
    num_key_value_heads = 8,
    head_dim = 128,
    attn_implementation = "eager",
)
with torch.device("meta"):
    model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    for layer in model.model.layers:
        for part, names in [
            (layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]),
            (layer.mlp, ["gate_proj", "up_proj", "down_proj"]),
        ]:
            for n in names:
                setattr(
                    part,
                    n,
                    W8A16Linear(
                        torch.zeros((1, 1), dtype = torch.int8),
                        torch.ones((1,), dtype = torch.bfloat16),
                    ),
                )
last = model.model.layers[-1].self_attn


def incompatible(self, *args, **kwargs):
    raise AssertionError("construction should never invoke any attention")


def do_install(*args, **kwargs):
    undo, stats = methods.install(*args, **kwargs)
    events.append("operator-install-succeeded")

    def close():
        events.append("operator-uninstall")
        return undo()

    return close, stats


def fake_operator_module(name, path):
    assert Path(path) == entry / "operators-v1/source/native_operators.py"
    return SimpleNamespace(Runtime = Operators, install = do_install)


def snapshot():
    return {
        m: vars(m).get("forward")
        for m in model.modules()
        if type(m).__name__ in ("Qwen3Attention", "Qwen3MLP", "Qwen3RMSNorm")
    }


def guids():
    return (hf.create_causal_mask, hf.eager_attention_forward)


from unsloth_pto_backend import grpo_decoder_graph

if kind != "healthy":
    last.forward = MethodType(incompatible, last)
prior = snapshot()
globals_before = guids()
raised = None
requested = []
with (
    patch.object(streaming, "Runtime", Passive),
    patch.object(decode, "DecodeRuntime", Passive),
    patch.object(gr, "load", fake_operator_module),
    patch.object(qr, "Queue", Queue),
    patch.object(grpo_decoder_graph, "Controller", Driver),
):
    try:
        with package.decoder(model):
            events.append("public-factory-yield")
            if kind == "healthy":
                try:
                    with package.decoder(model):
                        raise AssertionError("nested factory allowed")
                except RuntimeError as e:
                    requested.append(str(e))
    except Exception as e:
        raised = {"type": type(e).__name__, "detail": str(e), "notes": getattr(e, "__notes__", [])}
    if kind == "drainfail":
        try:
            with package.decoder(model):
                requested.append("got in")
        except Exception as e:
            requested.append(str(e))
changed = [type(m).__name__ for m, old in prior.items() if vars(m).get("forward") is not old]
from collections import Counter

obs = dict(
    kind = kind,
    changes = dict(Counter(changed)),
    events = events,
    exception = raised,
    repeat = requested,
    globals_restored = guids() == globals_before,
)
if kind == "cleanfail":
    ok = (
        raised is not None
        and "Attention forward differs" in raised["detail"]
        and not changed
        and "operator-uninstall" in events
        and obs["globals_restored"]
    )
elif kind == "healthy":
    ok = (
        not changed
        and not raised
        and "public-factory-yield" in events
        and len(requested) == 1
        and obs["globals_restored"]
    )
else:
    ok = (
        raised is not None
        and "Attention forward differs" in raised["detail"]
        and any("pinned cleanup fault" in n for n in raised["notes"])
        and any("already owns" in x for x in requested)
        and "operator-uninstall" not in events
    )
obs["pass"] = ok
Path(out).write_text(json.dumps(obs, indent = 2) + "\n")
print(json.dumps(obs))
assert ok
