# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CPU checks for patch_trl_async_grpo (loaded from rl.py source, TRL's async module replaced by a fake)."""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import inspect
import os
import sys
import types
import warnings
import weakref

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RL_SOURCE_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl.py")
NAMES = (
    "_without_instance_bound_methods",
    "_packed_seq_lengths_from_position_ids",
    "_is_unsloth_fast_backbone",
    "_async_grpo_tree_segment_parents",
    "_forward_tree_unrolled",
    "_unsloth_async_grpo_lm_head",
    "_fast_inference_engine",
    "_async_grpo_uses_fast_inference",
    "_dataset_has_images",
    "_start_async_grpo_vllm_server",
    "_check_async_grpo_fast_inference",
    "_async_grpo_replays_sampling_masks",
    "_pin_async_grpo_server_url",
    "_async_grpo_end_of_turn_stop",
    "_async_grpo_stop_token_ids",
    "_text_prepended_position_ids",
    "_packing_honored",
    "_align_vlm_text_config",
    "_hold_peft_requires_grad",
    "_allow_moe_parameter_lora",
    "_check_async_grpo_adapter_servable",
    "_async_grpo_tensor_save",
    "_async_grpo_tensor_sync_scope",
    "_async_grpo_masked_compute_loss",
    "_async_grpo_topr_compute_loss",
    "_async_grpo_ga_window_tokens",
    "_import_trl_async_grpo_module",
    "_wrap_grpo_vllm_lora_rounding",
    "patch_trl_async_grpo",
)


class _Logger:
    def info(self, *a, **k):
        pass


def _load(fast_backbone_types = ()):
    src = open(RL_SOURCE_PATH, encoding = "utf-8").read()
    ns = {
        "os": os,
        "copy": __import__("copy"),
        "inspect": __import__("inspect"),
        "textwrap": __import__("textwrap"),
        "types": types,
        "torch": torch,
        "functools": functools,
        "importlib": importlib,
        "warnings": warnings,
        "weakref": __import__("weakref"),
        "contextvars": __import__("contextvars"),
        "logger": _Logger(),
        "Version": __import__("packaging.version", fromlist = ["Version"]).Version,
        "importlib_version": __import__("importlib.metadata", fromlist = ["version"]).version,
        "__name__": "unsloth.models.rl",
        "__package__": "unsloth.models",
    }
    # Found in sys.modules by full name, so the GPU-only unsloth package is never imported.
    name = "unsloth.models._routing_replay"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(REPO_ROOT, "unsloth", "models", "_routing_replay.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    for node in ast.parse(src).body:
        is_constant = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith("_ASYNC_GRPO_") for t in node.targets
        )
        # Module-level _async_grpo_* helpers too, so a helper the patch starts calling is lifted with it.
        is_helper = isinstance(node, ast.FunctionDef) and (
            node.name in NAMES or node.name.startswith("_async_grpo_")
        )
        if is_constant or is_helper:
            exec(compile(ast.Module([node], []), RL_SOURCE_PATH, "exec"), ns)
    assert all(n in ns for n in NAMES)
    replacements = os.path.join(REPO_ROOT, "unsloth", "models", "rl_replacements.py")
    for node in ast.parse(open(replacements, encoding = "utf-8").read()).body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_unsloth_chat_template_end_of_turn_id"
        ):
            exec(compile(ast.Module([node], []), replacements, "exec"), ns)
    ns["_is_unsloth_fast_backbone"] = lambda b: isinstance(b, fast_backbone_types)
    return ns


class FastBackbone(torch.nn.Module):
    pass


class CausalLM(torch.nn.Module):
    def __init__(
        self,
        backbone,
        attn = "sdpa",
    ):
        super().__init__()
        self.model = backbone
        self.config = types.SimpleNamespace(
            _attn_implementation = attn, _name_or_path = "org/Tiny-Model"
        )

    @property
    def base_model(self):
        return self.model

    def forward(self, *a, **k):
        return k


class Peft(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @property
    def config(self):  # PeftModel forwards attribute lookups to the wrapped model
        return self.inner.config

    def get_base_model(self):
        return self.inner


@pytest.fixture
def fake_trl(monkeypatch):
    calls = {"fused": [], "create": [], "init": []}
    mod = types.ModuleType("trl.experimental.async_grpo.async_grpo_trainer")

    def create_model_from_path(model_id, **kw):
        calls["create"].append(model_id)
        return CausalLM(torch.nn.Module(), attn = "kernels-community/flash-attn3")

    def add_fused_lm_head(model, **kw):
        calls["fused"].append(model)
        orig = model.forward

        def fused(
            *a,
            fused_lm_head = False,
            **k,
        ):
            return {"fused": fused_lm_head, **orig(*a, **k)}

        model.forward = fused

    class AsyncGRPOConfig:
        def __init__(self, output_dir):
            self.output_dir = output_dir

    class AsyncGRPOTrainer:
        def __init__(
            self,
            model,
            reward_funcs = None,
            args = None,
            **kw,
        ):
            calls["init"].append((model, args))
            mod.add_fused_lm_head(mod.create_model_from_path(model))

    mod.create_model_from_path = create_model_from_path
    mod.add_fused_lm_head = add_fused_lm_head
    mod.AsyncGRPOConfig = AsyncGRPOConfig
    mod.AsyncGRPOTrainer = AsyncGRPOTrainer
    # An empty trl.trainer too, so the real TRL >= 1.18 trl.trainer.async_grpo_trainer is not found first.
    monkeypatch.delitem(sys.modules, "trl.trainer.async_grpo_trainer", raising = False)
    for name in ("trl", "trl.trainer", "trl.experimental", "trl.experimental.async_grpo"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        pkg.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
        monkeypatch.setitem(sys.modules, name, pkg)
    mod.__spec__ = importlib.machinery.ModuleSpec(mod.__name__, None)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sys.modules["trl.experimental.async_grpo"].async_grpo_trainer = mod
    return mod, calls


def test_packed_seq_lengths_from_position_ids():
    f = _load()["_packed_seq_lengths_from_position_ids"]
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3]])
    assert f(pos).tolist() == [3, 2, 4]
    assert f(pos).dtype == torch.int32
    # A lone sequence still gets its length: it also lifts Unsloth's max_seq_length truncation for the row.
    assert f(torch.tensor([[0, 1, 2, 3]])).tolist() == [4]
    assert f(torch.tensor([[1, 2, 0, 1]])) is None  # does not start at a sequence start
    assert f(torch.tensor([[0, 1], [0, 1]])) is None  # padded batch, not one packed row
    assert f(None) is None


def test_unsloth_model_passes_through_and_gets_boundaries(fake_trl):
    mod, calls = fake_trl
    ns = _load(fast_backbone_types = (FastBackbone,))
    ns["patch_trl_async_grpo"]()
    lm = CausalLM(FastBackbone())
    peft = Peft(lm)
    trainer = mod.AsyncGRPOTrainer(peft, None)
    # Fused head goes on the CausalLM under the PEFT wrapper.
    assert calls["create"] == []
    assert calls["fused"] == [lm]
    # Default args derived from the model name instead of crashing on model.split.
    assert calls["init"][0][1].output_dir == "Tiny-Model-AsyncGRPO"
    pos = torch.tensor([[0, 1, 0, 1, 2]])
    out = lm.forward(position_ids = pos, fused_lm_head = True)
    assert out["packed_seq_lengths"].tolist() == [2, 3]
    assert "packed_seq_lengths" not in lm.forward(position_ids = pos)
    mod.AsyncGRPOTrainer(Peft(CausalLM(FastBackbone())), None, None)
    assert calls["init"][1][1].output_dir == "Tiny-Model-AsyncGRPO"
    # TRL-built models (from a string id) have real backbones that pass the packing self-test.
    ns["_packing_honored"] = lambda backbone, transform = None: True
    mod.AsyncGRPOTrainer("org/x", None, args = mod.AsyncGRPOConfig("o"))
    assert calls["create"] == ["org/x"]


def test_non_unsloth_sdpa_model_is_refused(fake_trl):
    mod, _ = fake_trl
    ns = _load()
    ns["patch_trl_async_grpo"]()
    with pytest.raises(ValueError, match = "attend to each other"):
        mod.AsyncGRPOTrainer(
            CausalLM(torch.nn.Module(), attn = "sdpa"), None, args = mod.AsyncGRPOConfig("o")
        )

    # Flash attention honors position_ids resets; TRL builds these models on CPU, where the self-test cannot run.
    def unrunnable(backbone, transform = None):
        raise NotImplementedError("flash varlen kernel on the CPU backend")

    ns["_packing_honored"] = unrunnable
    for attn in ("flash_attention_2", "kernels-community/flash-attn3"):
        lm = CausalLM(torch.nn.Module(), attn = attn)
        mod.AsyncGRPOTrainer(lm, None, args = mod.AsyncGRPOConfig("o"))
    # A self-test that cannot run refuses, like one that fails.
    with pytest.raises(ValueError, match = "keeps them apart failed"):
        mod.AsyncGRPOTrainer(
            CausalLM(torch.nn.Module(), attn = "sdpa"), None, args = mod.AsyncGRPOConfig("o")
        )
    ns["_packing_honored"] = lambda backbone, transform = None: True
    lm = CausalLM(torch.nn.Module(), attn = "flash_attention_2")
    mod.AsyncGRPOTrainer(lm, None, args = mod.AsyncGRPOConfig("o"))
    assert "packed_seq_lengths" not in lm.forward(
        position_ids = torch.tensor([[0, 1, 0, 1]]), fused_lm_head = True
    )


def test_patch_is_idempotent(fake_trl):
    mod, _ = fake_trl
    ns = _load()
    ns["patch_trl_async_grpo"]()
    first = (mod.create_model_from_path, mod.add_fused_lm_head, mod.AsyncGRPOTrainer.__init__)
    ns["patch_trl_async_grpo"]()
    assert (
        mod.create_model_from_path,
        mod.add_fused_lm_head,
        mod.AsyncGRPOTrainer.__init__,
    ) == first


class Tok:
    def __init__(self):
        self.vocab = {"a": 1}

    def save_pretrained(self, d):
        return "plain"

    def encode(self, s):
        return [self.vocab[c] for c in s]


def _unsloth_tokenizer_save_pretrained(self, d):
    return "patched"


def _patch_like_unsloth(tok):
    tok.original_save_pretrained = tok.save_pretrained
    tok.save_pretrained = types.MethodType(_unsloth_tokenizer_save_pretrained, tok)
    return tok


def test_rollout_worker_tokenizer_is_picklable():
    import pickle

    f = _load()["_without_instance_bound_methods"]
    plain = Tok()
    assert f(plain) is plain
    tok = _patch_like_unsloth(Tok())
    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        pickle.loads(pickle.dumps(tok))
    clean = f(tok)
    assert (
        clean is not tok and tok.save_pretrained(".") == "patched"
    )  # the trainer's tokenizer keeps Unsloth's saving
    back = pickle.loads(pickle.dumps(clean))
    assert back.encode("a") == [1] and back.save_pretrained(".") == "plain"
    proc = types.SimpleNamespace(tokenizer = _patch_like_unsloth(Tok()))
    clean_proc = f(proc)
    assert clean_proc is not proc and "save_pretrained" not in vars(clean_proc.tokenizer)
    assert "save_pretrained" in vars(proc.tokenizer)


def test_rollout_worker_subclass_cleans_processing_class(fake_trl):
    mod, _ = fake_trl
    seen = {}

    class AsyncRolloutWorker:
        def __init__(
            self,
            processing_class = None,
            **kw,
        ):
            seen["pc"] = processing_class

    mod.AsyncRolloutWorker = AsyncRolloutWorker
    ns = _load()
    ns["patch_trl_async_grpo"]()
    tok = _patch_like_unsloth(Tok())
    w = mod.AsyncRolloutWorker(processing_class = tok)
    assert (
        isinstance(w, AsyncRolloutWorker)
        and mod.AsyncRolloutWorker.__name__ == "AsyncRolloutWorker"
    )
    assert seen["pc"] is not tok and "save_pretrained" not in vars(seen["pc"])


def test_trl_113_chunked_head_gets_boundaries(fake_trl):
    # TRL 1.13 / 1.14 name the head patch_chunked_lm_head and always score through it.
    mod, calls = fake_trl
    chunked = mod.add_fused_lm_head
    del mod.add_fused_lm_head

    def patch_chunked_lm_head(model, **kw):
        orig = model.forward
        model.forward = lambda *a, **k: {"chunked": True, **orig(*a, **k)}

    mod.patch_chunked_lm_head = patch_chunked_lm_head

    class Trainer:
        def __init__(
            self,
            model,
            reward_funcs = None,
            args = None,
            **kw,
        ):
            mod.patch_chunked_lm_head(mod.create_model_from_path(model))

    mod.AsyncGRPOTrainer = Trainer
    ns = _load(fast_backbone_types = (FastBackbone,))
    ns["patch_trl_async_grpo"]()
    lm = CausalLM(FastBackbone())
    mod.AsyncGRPOTrainer(Peft(lm), None)
    out = lm.forward(position_ids = torch.tensor([[0, 1, 2, 0, 1]]))
    assert out["chunked"] and out["packed_seq_lengths"].tolist() == [3, 2]
    assert chunked is not mod.patch_chunked_lm_head


class _FakeServer:
    started = []

    def __init__(self, model):
        self.url = f"http://127.0.0.1:{len(_FakeServer.started) + 1}/secret"
        self.max_num_seqs = 96
        self.discarded = 0
        self.stopped = 0
        self.aborted = 0
        _FakeServer.started.append(self)

    def stop(self):
        self.stopped += 1

    def abort_all(self):
        self.aborted += 1

    def stage_adapter(self, model, adapter_name, dest_dir):
        self.staged = (model, adapter_name, dest_dir)
        return getattr(self, "stage_result", True)

    def discard_staged(self, model):
        self.discarded += 1


def _fast_inference_peft(lm):
    peft = Peft(lm)
    peft.peft_config = {"default": object()}
    peft.vllm_engine = object()
    peft.load_lora = lambda *a, **k: None
    peft.lora = torch.nn.Parameter(torch.zeros(2))
    peft.frozen = torch.nn.Parameter(torch.zeros(2), requires_grad = False)
    return peft


@pytest.fixture
def fast_inference_trl(fake_trl):
    return _setup_fast_inference(fake_trl)


def _setup_fast_inference(fake_trl, before_patch = None):
    mod, calls = fake_trl
    mod.select_adapter_sync = lambda *a, **k: True
    calls["save"] = []
    mod.save_lora_adapter = lambda *a, **k: calls["save"].append(a)

    class AsyncGRPOConfig:
        def __init__(
            self,
            output_dir,
            vllm_server_base_url = "http://localhost:8000",
            max_inflight_tasks = -1,
        ):
            self.output_dir = output_dir
            self.vllm_server_base_url = vllm_server_base_url
            self.max_inflight_tasks = max_inflight_tasks

    class AsyncGRPOTrainer:
        lora_sync = True
        reshard = False

        def __init__(
            self,
            model,
            reward_funcs = None,
            args = None,
            train_dataset = None,
            **kw,
        ):
            calls["init"].append((model, args))
            self.url_seen = args.vllm_server_base_url
            if AsyncGRPOTrainer.reshard:
                # What native FSDP2 does inside Trainer.__init__: a new parameter object under the same name.
                model.lora = torch.nn.Parameter(model.lora.detach().clone())
            # What TRL does for a VLM: unfreeze the text model.
            model.frozen.requires_grad_(True)
            self._lora_sync = AsyncGRPOTrainer.lora_sync
            # What TRL builds in __init__ from the URL the config holds then.
            self.vllm_client = types.SimpleNamespace(
                server_url = str(args.vllm_server_base_url).rstrip("/")
            )
            self.model = model
            self.accelerator = types.SimpleNamespace(num_processes = 1)
            self.model_version = 1

        def train(self):
            return "trained"

        def _sync_weight_lora(self, t0):
            # TRL's sync calls the module-level save, then loads the directory on its server.
            version = self.model_version + 1
            mod.save_lora_adapter(self.model, self.accelerator, "default", f"/o/policy-v{version}")
            self.model_version = version

    mod.AsyncGRPOConfig = AsyncGRPOConfig
    mod.AsyncGRPOTrainer = AsyncGRPOTrainer
    mod._calls = calls
    _FakeServer.started = []
    if before_patch is not None:
        before_patch(mod)
    ns = _load(fast_backbone_types = (FastBackbone,))
    ns["_start_async_grpo_vllm_server"] = _FakeServer
    ns["patch_trl_async_grpo"]()
    return mod, ns


def calls_args(mod):
    return mod._calls["init"][-1][1]


def test_fast_inference_model_gets_the_in_process_server(fast_inference_trl):
    mod, _ = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    trainer = mod.AsyncGRPOTrainer(
        peft, None, args = mod.AsyncGRPOConfig("o"), train_dataset = [{"prompt": "hi"}]
    )
    (server,) = _FakeServer.started
    assert trainer.url_seen == server.url
    assert calls_args(mod).max_inflight_tasks == 96
    mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())),
        None,
        args = mod.AsyncGRPOConfig("o", max_inflight_tasks = 8),
    )
    assert calls_args(mod).max_inflight_tasks == 8
    assert not peft.frozen.requires_grad and peft.lora.requires_grad
    assert trainer.train() == "trained" and server.aborted == 1


def test_adapter_stays_trainable_when_init_replaces_its_parameters(fast_inference_trl, monkeypatch):
    # Native FSDP2 shards inside Trainer.__init__: the LoRA parameters come back as new objects.
    mod, _ = fast_inference_trl
    monkeypatch.setattr(mod.AsyncGRPOTrainer, "reshard", True)
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    old_lora = peft.lora
    mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    assert peft.lora is not old_lora
    assert (
        peft.lora.requires_grad
    ), "the re-created adapter parameter was frozen: nothing would train"
    assert not peft.frozen.requires_grad


def test_explicit_server_url_keeps_the_external_server(fast_inference_trl):
    mod, _ = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    cfg = mod.AsyncGRPOConfig("o", vllm_server_base_url = "http://gpu-box:8000")
    trainer = mod.AsyncGRPOTrainer(peft, None, args = cfg)
    assert _FakeServer.started == [] and trainer.url_seen == "http://gpu-box:8000"


def test_fast_inference_refusals(fast_inference_trl):
    mod, _ = fast_inference_trl
    lm = CausalLM(FastBackbone())
    lm.vllm_engine = object()
    with pytest.raises(ValueError, match = "get_peft_model"):
        mod.AsyncGRPOTrainer(lm, None, args = mod.AsyncGRPOConfig("o"))
    images = [
        {
            "prompt": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "?"}]}
            ]
        }
    ]
    with pytest.raises(ValueError, match = "image prompts"):
        mod.AsyncGRPOTrainer(
            _fast_inference_peft(CausalLM(FastBackbone())),
            None,
            args = mod.AsyncGRPOConfig("o"),
            train_dataset = images,
        )
    mod.AsyncGRPOTrainer.lora_sync = False
    with pytest.raises(ValueError, match = "plain LoRA adapter"):
        mod.AsyncGRPOTrainer(
            _fast_inference_peft(CausalLM(FastBackbone())), None, args = mod.AsyncGRPOConfig("o")
        )
    assert _FakeServer.started[-1].stopped == 1
    assert _FakeServer.started == [_FakeServer.started[0]] or len(_FakeServer.started) == 1
    del mod.select_adapter_sync
    with pytest.raises(ValueError, match = "TRL >= 1.14"):
        mod.AsyncGRPOTrainer(
            _fast_inference_peft(CausalLM(FastBackbone())), None, args = mod.AsyncGRPOConfig("o")
        )


def _engine(
    tp = 1,
    pp = 1,
    ep = None,
):
    parallel = types.SimpleNamespace(tensor_parallel_size = tp, pipeline_parallel_size = pp)
    llm = types.SimpleNamespace(
        llm_engine = types.SimpleNamespace(
            vllm_config = types.SimpleNamespace(parallel_config = parallel)
        )
    )
    if ep is not None:
        llm._unsloth_expert_parallel = ep
    return llm


@pytest.mark.parametrize(
    "engine, spans",
    [
        (dict(ep = 2), "expert parallel over 2 ranks"),
        (dict(tp = 2), "tensor parallel over 2 ranks"),
        (dict(pp = 2), "pipeline parallel over 2 ranks"),
    ],
)
def test_engine_spanning_ranks_is_refused_before_any_server_starts(
    fast_inference_trl, engine, spans
):
    mod, _ = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    peft.vllm_engine = _engine(**engine)
    with pytest.raises(ValueError, match = spans + ".*would hang"):
        mod.AsyncGRPOTrainer(
            peft, None, args = mod.AsyncGRPOConfig("o"), train_dataset = [{"prompt": "hi"}]
        )
    assert _FakeServer.started == [] and mod._calls["init"] == []


def test_per_rank_engine_still_gets_the_in_process_server(fast_inference_trl):
    mod, _ = fast_inference_trl
    for engine in (_engine(), _engine(ep = 1)):
        peft = _fast_inference_peft(CausalLM(FastBackbone()))
        peft.vllm_engine = engine
        mod.AsyncGRPOTrainer(
            peft, None, args = mod.AsyncGRPOConfig("o"), train_dataset = [{"prompt": "hi"}]
        )
    assert len(_FakeServer.started) == 2


def _vlm(copy_text_config):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        text_config = dict(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            vocab_size = 128,
            rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config = dict(
            depth = 1, hidden_size = 16, intermediate_size = 32, num_heads = 2, out_hidden_size = 16
        ),
    )
    model = Qwen2_5_VLForConditionalGeneration(config)
    language_model = model.model.language_model
    if copy_text_config:
        # Unsloth's loaders hand each level its own config copy.
        language_model.config = __import__("copy").deepcopy(language_model.config)
    return model, model.config, language_model


def test_vlm_text_config_answers_with_the_language_model_config_during_init():
    ns = _load()
    model, top, language_model = _vlm(copy_text_config = True)
    original = top.get_text_config()
    assert language_model.config is not original
    restore = ns["_align_vlm_text_config"](model)
    assert model.config.get_text_config() is language_model.config
    restore()
    assert model.config.get_text_config() is original
    assert "get_text_config" not in vars(top)


def test_vlm_text_config_left_alone_when_identity_already_holds():
    ns = _load()
    model, top, language_model = _vlm(copy_text_config = False)
    restore = ns["_align_vlm_text_config"](model)
    assert "get_text_config" not in vars(top)
    assert model.config.get_text_config() is language_model.config
    restore()


def test_peft_requires_grad_calls_are_held_during_init():
    ns = _load()
    model, _, language_model = _vlm(copy_text_config = True)
    model.peft_config = {"default": object()}
    model.requires_grad_(False)
    for p in model.lm_head.parameters():
        p.requires_grad_(False)
    restore = ns["_hold_peft_requires_grad"](model)
    # What TRL's VLM branch does: unfreeze the text model and LM head.
    model.requires_grad_(False)
    language_model.requires_grad_(True)
    model.get_output_embeddings().requires_grad_(True)
    assert not any(p.requires_grad for p in model.parameters())
    restore()
    assert all("requires_grad_" not in vars(m) for m in model.modules())
    language_model.requires_grad_(True)
    assert all(p.requires_grad for p in language_model.parameters())


def test_non_peft_requires_grad_is_untouched():
    ns = _load()
    model, _, language_model = _vlm(copy_text_config = True)
    restore = ns["_hold_peft_requires_grad"](model)
    model.requires_grad_(False)
    language_model.requires_grad_(True)
    assert all(p.requires_grad for p in language_model.parameters())
    restore()


def test_moe_parameter_lora_passes_validation_only_while_held():
    ns = _load()
    peft_config = types.SimpleNamespace(target_parameters = ["mlp.experts.gate_up_proj"])
    model = types.SimpleNamespace(peft_config = {"default": peft_config})
    seen = []

    def validate(peft_model):
        seen.append(peft_config.target_parameters)
        if peft_config.target_parameters:
            raise ValueError("target_parameters")
        return peft_config

    module = types.SimpleNamespace(validate_lora_for_vllm_sync = validate)
    restore = ns["_allow_moe_parameter_lora"](module, model)
    assert module.validate_lora_for_vllm_sync(model) is peft_config
    assert seen == [None]
    assert peft_config.target_parameters == ["mlp.experts.gate_up_proj"]
    restore()
    assert module.validate_lora_for_vllm_sync is validate


def test_unservable_adapter_fails_at_construction(fast_inference_trl):
    mod, _ = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    seen = []

    def load_lora(directory, load_tensors = False):
        seen.append(
            (os.path.exists(directory), os.path.isdir(os.path.dirname(directory)), load_tensors)
        )
        raise NotImplementedError("cannot serve this LoRA on MoE expert weights")

    peft.load_lora = load_lora
    with pytest.raises(NotImplementedError, match = "MoE expert"):
        mod.AsyncGRPOTrainer(
            peft, None, args = mod.AsyncGRPOConfig("o"), train_dataset = [{"prompt": "hi"}]
        )
    assert seen == [(False, True, True)]
    assert _FakeServer.started == []
    assert mod._calls["init"] == []


def test_a_reused_config_keeps_its_own_server_url(fast_inference_trl):
    mod, _ = fast_inference_trl
    config = mod.AsyncGRPOConfig("o")
    trainer = mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())),
        None,
        args = config,
        train_dataset = [{"prompt": "hi"}],
    )
    assert trainer.url_seen == _FakeServer.started[0].url
    assert config.vllm_server_base_url == "http://localhost:8000"
    mod.AsyncGRPOTrainer.lora_sync = False
    try:
        config = mod.AsyncGRPOConfig("o")
        with pytest.raises(ValueError, match = "plain LoRA adapter"):
            mod.AsyncGRPOTrainer(
                _fast_inference_peft(CausalLM(FastBackbone())),
                None,
                args = config,
                train_dataset = [{"prompt": "hi"}],
            )
    finally:
        mod.AsyncGRPOTrainer.lora_sync = True
    assert (config.vllm_server_base_url, config.max_inflight_tasks) == ("http://localhost:8000", -1)
    assert _FakeServer.started[1].stopped == 1


class _Trl118Config:
    # TRL 1.18 renamed max_inflight_tasks to max_concurrent_rollouts, a plain count (default 512).
    def __init__(
        self,
        output_dir,
        vllm_server_base_url = "http://localhost:8000",
        max_concurrent_rollouts = 512,
        top_k = 0,
        top_p = 1.0,
    ):
        self.output_dir = output_dir
        self.vllm_server_base_url = vllm_server_base_url
        self.max_concurrent_rollouts = max_concurrent_rollouts
        self.top_k = top_k
        self.top_p = top_p


def test_trl_118_config_without_max_inflight_tasks(fast_inference_trl):
    mod, _ = fast_inference_trl
    config = _Trl118Config("o")
    trainer = mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())),
        None,
        args = config,
        train_dataset = [{"prompt": "hi"}],
    )
    assert trainer.url_seen == _FakeServer.started[0].url
    # TRL sizes this cap from the server's /metrics itself; the old field is not invented.
    assert config.max_concurrent_rollouts == 512 and not hasattr(config, "max_inflight_tasks")
    assert config.vllm_server_base_url == "http://localhost:8000"
    mod.AsyncGRPOTrainer.lora_sync = False
    try:
        config = _Trl118Config("o")
        with pytest.raises(ValueError, match = "plain LoRA adapter"):
            mod.AsyncGRPOTrainer(_fast_inference_peft(CausalLM(FastBackbone())), None, args = config)
    finally:
        mod.AsyncGRPOTrainer.lora_sync = True
    assert not hasattr(config, "max_inflight_tasks")
    assert _FakeServer.started[1].stopped == 1


def test_trl_118_rollout_worker_keeps_the_in_process_server_url(fake_trl):
    # TRL 1.18 pickles the config after the user's URL is restored.
    mod, _ = fake_trl
    mod.select_adapter_sync = lambda *a, **k: True
    mod.AsyncGRPOConfig = _Trl118Config

    class AsyncRolloutWorker:
        def __init__(
            self,
            config,
            loop_cls = None,
            **kwargs,
        ):
            self.config = config

    class AsyncGRPOTrainer:
        def __init__(
            self,
            model,
            reward_funcs = None,
            args = None,
            train_dataset = None,
            **kw,
        ):
            self._lora_sync = True
            self.rollout_worker = (
                mod.AsyncRolloutWorker(args, loop_cls = None)
                if kw.get("keyword") is None
                else mod.AsyncRolloutWorker(config = args)
            )

    mod.AsyncRolloutWorker = AsyncRolloutWorker
    mod.AsyncGRPOTrainer = AsyncGRPOTrainer
    _FakeServer.started = []
    ns = _load(fast_backbone_types = (FastBackbone,))
    ns["_start_async_grpo_vllm_server"] = _FakeServer
    ns["patch_trl_async_grpo"]()
    for keyword in (None, True):
        config = _Trl118Config("o")
        trainer = mod.AsyncGRPOTrainer(
            _fast_inference_peft(CausalLM(FastBackbone())),
            None,
            args = config,
            train_dataset = [{"prompt": "hi"}],
            keyword = keyword,
        )
        server = _FakeServer.started[-1]
        assert config.vllm_server_base_url == "http://localhost:8000"
        assert trainer.rollout_worker.config.vllm_server_base_url == server.url
        assert trainer.rollout_worker.config.max_concurrent_rollouts == 512
    external = _Trl118Config("o", vllm_server_base_url = "http://gpu-box:8000")
    trainer = mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())), None, args = external
    )
    assert trainer.rollout_worker.config is external


def test_top_k_and_top_p_refused_when_trl_replays_sampling_masks(fast_inference_trl):
    mod, _ = fast_inference_trl

    class AsyncRolloutLoop:
        async def _check_sampling_replay(self):
            pass

    mod.AsyncRolloutLoop = AsyncRolloutLoop
    for kwargs in ({"top_k": 20}, {"top_k": 50, "top_p": 0.9}):
        with pytest.raises(ValueError, match = "return-sampling-mask"):
            mod.AsyncGRPOTrainer(
                _fast_inference_peft(CausalLM(FastBackbone())),
                None,
                args = _Trl118Config("o", **kwargs),
            )
    assert _FakeServer.started == []
    mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())), None, args = _Trl118Config("o")
    )
    # TRL 1.17 keeps the check on the worker's private loop class.
    del mod.AsyncRolloutLoop

    class AsyncRolloutWorker:
        _loop_cls = AsyncRolloutLoop

    mod.AsyncRolloutWorker = AsyncRolloutWorker
    with pytest.raises(ValueError, match = "return-sampling-mask"):
        mod.AsyncGRPOTrainer(
            _fast_inference_peft(CausalLM(FastBackbone())), None, args = _Trl118Config("o", top_k = 20)
        )
    # TRL <= 1.16 normalizes over the full vocabulary and never asks for the candidate set.
    del mod.AsyncRolloutWorker
    mod.AsyncGRPOTrainer(
        _fast_inference_peft(CausalLM(FastBackbone())), None, args = _Trl118Config("o", top_k = 20)
    )
    assert len(_FakeServer.started) == 2


def test_servable_check_reads_only_a_lone_default_adapter():
    ns = _load()
    calls = []
    model = types.SimpleNamespace(
        peft_config = {"policy": object()}, load_lora = lambda *a, **k: calls.append(a)
    )
    ns["_check_async_grpo_adapter_servable"](model)
    model.peft_config = {"default": object(), "other": object()}
    ns["_check_async_grpo_adapter_servable"](model)
    assert calls == []
    model.peft_config = {"default": object()}
    ns["_check_async_grpo_adapter_servable"](model)
    assert len(calls) == 1


def test_image_check_does_not_consume_an_iterable_dataset():
    ns = _load()

    class OneShot:
        def __init__(self):
            self.rows = iter([{"prompt": "a"}, {"prompt": "b"}])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.rows)

    data = OneShot()
    assert ns["_dataset_has_images"](data) is False
    assert next(data) == {"prompt": "a"}
    assert ns["_dataset_has_images"]([{"image": object()}]) is True
    assert ns["_dataset_has_images"]([{"prompt": "hi"}]) is False


def _ppo_compute_loss(
    self,
    model,
    inputs,
    return_outputs = False,
    num_items_in_batch = None,
):
    # The policy-loss lines of TRL 1.13 to 1.15 AsyncGRPOTrainer.compute_loss, verbatim.
    log_probs = model(inputs)
    advantages = inputs["advantages"]
    log_ratio = log_probs - inputs["old_log_probs"]
    coef_1 = torch.exp(log_ratio)
    coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
    per_token_loss1 = coef_1 * advantages
    per_token_loss2 = coef_2 * advantages
    per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
    with torch.no_grad():
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
        self.clipped = (is_low_clipped | is_high_clipped).tolist()
    return per_token_loss.sum()


def _loss_grad(trainer, ratio, advantages):
    log_probs = torch.zeros(len(ratio), dtype = torch.float64, requires_grad = True)
    inputs = {
        "old_log_probs": -torch.tensor(ratio, dtype = torch.float64).log(),
        "advantages": torch.tensor(advantages, dtype = torch.float64),
    }
    trainer.compute_loss(lambda _: log_probs, inputs).backward()
    return log_probs.grad.tolist()


def test_importance_sampling_mask_gives_the_sao_gradient(fake_trl):
    mod, _ = fake_trl
    mod.AsyncGRPOTrainer.compute_loss = _ppo_compute_loss
    _load(fast_backbone_types = (FastBackbone,))["patch_trl_async_grpo"]()
    ratio = [0.5, 0.7, 0.75, 1.0, 1.3, 5.9, 6.0, 9.0, 9.0, 0.5]
    advantages = [1.0, 1.0, -2.0, 0.5, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
    masked = mod.AsyncGRPOTrainer(
        Peft(CausalLM(FastBackbone())), None, importance_sampling_mask = True
    )
    masked.epsilon_low, masked.epsilon_high = 0.3, 5.0
    # SAO Eq. 1-3: d/dlog pi of -f(r) A log pi, f(r) = r inside the open window (0.7, 6.0), else 0.
    expected = [-(r * a if 0.7 < r < 6.0 else 0.0) for r, a in zip(ratio, advantages)]
    assert _loss_grad(masked, ratio, advantages) == pytest.approx(expected)
    assert masked.clipped == [True, True, False, False, False, False, True, True, True, True]
    # Default stays TRL's PPO loss, on TRL's own method: a negative advantage at r = 9 still gets a gradient.
    plain = mod.AsyncGRPOTrainer(Peft(CausalLM(FastBackbone())), None)
    plain.epsilon_low, plain.epsilon_high = 0.3, 5.0
    assert "compute_loss" not in vars(plain)
    assert _loss_grad(plain, ratio, advantages)[8] == pytest.approx(9.0)
    assert plain.clipped[8] is False


def test_importance_sampling_mask_refuses_an_unknown_loss(fast_inference_trl):
    mod, _ = fast_inference_trl

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        return model(inputs).sum()

    mod.AsyncGRPOTrainer.compute_loss = compute_loss
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    with pytest.raises(ValueError, match = "cannot be masked"):
        mod.AsyncGRPOTrainer(
            peft, None, args = mod.AsyncGRPOConfig("o"), importance_sampling_mask = True
        )
    # Refused before the in-process server starts or TRL's init runs.
    assert _FakeServer.started == [] and mod._calls["init"] == []


def test_importance_sampling_mask_rewrites_the_installed_trl_loss():
    AsyncGRPOTrainer = None
    for name in (
        "trl.trainer.async_grpo_trainer",
        "trl.experimental.async_grpo.async_grpo_trainer",
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                AsyncGRPOTrainer = importlib.import_module(name).AsyncGRPOTrainer
            break
        except Exception as e:
            error = e
    if AsyncGRPOTrainer is None:
        pytest.skip(reason = f"needs TRL >= 1.13, which ships AsyncGRPOTrainer: {error}")
    ns = _load()
    masked = ns["_async_grpo_masked_compute_loss"](AsyncGRPOTrainer.compute_loss)
    code = masked.__code__
    assert masked is ns["_async_grpo_masked_compute_loss"](AsyncGRPOTrainer.compute_loss)
    assert code is not AsyncGRPOTrainer.compute_loss.__code__
    # No torch.min left (TRL 1.18's compute_loss also calls coef_1.min() for metrics).
    loads = [i.argval for i in __import__("dis").get_instructions(code)]
    assert "where" in code.co_names
    assert not any(a == "torch" and b == "min" for a, b in zip(loads, loads[1:]))
    assert masked.__globals__ is AsyncGRPOTrainer.compute_loss.__globals__


def _accelerator(processes = 1):
    return types.SimpleNamespace(num_processes = processes)


def test_weight_sync_hands_the_adapter_to_the_in_process_server(fast_inference_trl):
    mod, ns = fast_inference_trl
    assert mod.save_lora_adapter._unsloth_tensor_sync
    assert mod.AsyncGRPOTrainer._sync_weight_lora._unsloth_tensor_sync
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    trainer = mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    (server,) = _FakeServer.started
    trainer._sync_weight_lora(0.0)
    assert server.staged == (peft, "default", "/o/policy-v2")
    assert (
        mod._calls["save"] == []
    ), "TRL's safetensors save ran although the server took the tensors"
    assert ns["_ASYNC_GRPO_SYNC_SERVER"].get() is None, "the sync left its server in scope"


def test_weight_sync_falls_back_to_trl_files(fast_inference_trl):
    mod, ns = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    trainer = mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    (server,) = _FakeServer.started
    mod.save_lora_adapter(peft, _accelerator(), "default", "/d1")  # outside a sync: a direct save
    trainer.accelerator = _accelerator(2)  # every rank gathers; files as TRL writes them
    trainer._sync_weight_lora(0.0)
    trainer.accelerator = _accelerator()
    server.stage_result = False  # the server declined
    trainer._sync_weight_lora(0.0)
    assert [call[-1] for call in mod._calls["save"]] == ["/d1", "/o/policy-v2", "/o/policy-v3"]
    assert server.discarded == 2, "a file save left an older snapshot pending"


def test_save_hook_routes_each_sync_to_its_own_trainers_server(fast_inference_trl):
    # One model shared by an in-process trainer, a trainer on an external vLLM server and a second in-process
    # trainer: each sync goes to the server its own client talks to, never one looked up by model.
    mod, ns = fast_inference_trl
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    first = mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    external = mod.AsyncGRPOTrainer(
        peft, None, args = mod.AsyncGRPOConfig("o", vllm_server_base_url = "http://10.0.0.2:8000")
    )
    second = mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    server1, server2 = _FakeServer.started
    assert not hasattr(external, "_unsloth_vllm_server")
    external._sync_weight_lora(0.0)
    assert [call[-1] for call in mod._calls["save"]] == [
        "/o/policy-v2"
    ], "the external trainer's sync skipped the files its vLLM server reads"
    first._sync_weight_lora(0.0)
    assert server1.staged[-1] == "/o/policy-v2" and not hasattr(server2, "staged")
    second._sync_weight_lora(0.0)
    assert server2.staged[-1] == "/o/policy-v2"
    # A trainer whose client was pointed elsewhere after init does not hand its sync to the in-process server.
    first.vllm_client.server_url = "http://10.0.0.2:8000"
    first.model_version = 7
    first._sync_weight_lora(0.0)
    assert mod._calls["save"][-1][-1] == "/o/policy-v8"


class _ModelHoldingServer(_FakeServer):
    # Like the real server, whose engine's `load_lora` is a partial bound to the model.
    def __init__(self, model):
        super().__init__(model)
        self.load_lora = functools.partial(lambda m, *a: None, model)


def test_a_discarded_trainer_does_not_keep_its_model_alive(fast_inference_trl):
    import gc

    mod, ns = fast_inference_trl
    ns["_start_async_grpo_vllm_server"] = _ModelHoldingServer
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    trainer = mod.AsyncGRPOTrainer(peft, None, args = mod.AsyncGRPOConfig("o"))
    trainer._sync_weight_lora(0.0)
    model_ref = weakref.ref(peft)
    del trainer, peft
    _FakeServer.started.clear()
    mod._calls["init"].clear()  # the fake TRL trainer records its arguments
    gc.collect()
    assert model_ref() is None, "the tensor sync kept a discarded model (and its GPU memory) alive"


def test_tensor_save_wraps_once():
    ns = _load()
    calls = []
    wrapped = ns["_async_grpo_tensor_save"](lambda *a: calls.append(a))
    assert wrapped._unsloth_tensor_sync
    wrapped(torch.nn.Linear(1, 1), _accelerator(), "default", "/d")
    assert len(calls) == 1


def _topr_oracle(log_probs, old_log_probs, advantages, segment_id, n_tokens):
    seq = {}
    for lp, old, s in zip(log_probs, old_log_probs, segment_id):
        seq[s] = seq.get(s, 0.0) + (lp - old)
    import math

    w = [1.0 if a >= 0 else math.exp(min(0.0, seq[s])) for a, s in zip(advantages, segment_id)]
    loss = sum(-a * wi * lp for a, wi, lp in zip(advantages, w, log_probs)) / n_tokens
    return loss, [-a * wi / n_tokens for a, wi in zip(advantages, w)]


def _trl_async_grpo_trainer():
    for name in (
        "trl.trainer.async_grpo_trainer",
        "trl.experimental.async_grpo.async_grpo_trainer",
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = importlib.import_module(name)
            return module, module.AsyncGRPOTrainer
        except Exception as e:
            error = e
    pytest.skip(reason = f"needs TRL >= 1.16 AsyncGRPOTrainer: {error}")


def _topr_case():
    # Seg 0: A>0, ratio >> 1 (w 1); seg 1: A<0, log ratio -2.5 (w e^-2.5); seg 2: A<0, log ratio +88 (w 1).
    log_probs = [-0.5, -1.0, -2.0, -0.25, -3.0, -0.1, -0.7]
    log_ratio = [20.0, 1e-8, -2.0, -0.5, 1e-4, 87.9999, -1e-4]
    segment_id = [0, 0, 1, 1, 2, 2, 2]
    advantages = [1.5, 1.5, -0.75, -0.75, -2.0, -2.0, -2.0]
    old = [lp - lr for lp, lr in zip(log_probs, log_ratio)]
    return log_probs, old, segment_id, advantages


def _real_trl_inputs(
    log_probs,
    old,
    segment_id,
    advantages,
    ga = 1,
):
    n = len(log_probs)
    f64 = dict(dtype = torch.float64)
    pad = lambda x, v: torch.tensor([list(x) + [v]], **({} if isinstance(v, int) else f64))
    return {
        "attention_mask": torch.ones(1, n + 1, dtype = torch.long),
        "input_ids": torch.zeros(1, n + 1, dtype = torch.long),
        "position_ids": torch.arange(n + 1).unsqueeze(0),
        "shift_labels": torch.zeros(1, n + 1, dtype = torch.long),
        "token_index": pad(range(n), -1),
        "old_log_probs": pad(old, 0.0),
        "advantages": pad(advantages, 9.0),
        "segment_id": pad(segment_id, 0),
        "sampling_mask_counts": torch.zeros(1, n + 1, dtype = torch.long),
        "sampling_mask": torch.full((1, 1), -1, dtype = torch.long),
        "global_n_tokens": torch.tensor([float(n)], **f64),
        "global_n_forward_tokens": torch.tensor([float(n)]),
        "mean_seq_len": torch.tensor([float(n) / 3]),
        # TRL 1.16/1.17 read tree sizes from inputs; 1.18+ use unpad_tree, which is stubbed in _run_real_topr.
        "tree_kv_index": torch.full((1, 1), -1),
        "tree_cu_seqlens_q": torch.full((1, 1), -1),
        "tree_cu_seqlens_k": torch.full((1, 1), -1),
        "tree_max_seqlens": torch.zeros(1, 2, dtype = torch.long),
    }


def _real_trl_self(module, ga = 1):
    import collections
    return types.SimpleNamespace(
        args = types.SimpleNamespace(
            vllm_importance_sampling_clip_min = 0.5,
            vllm_importance_sampling_clip_max = 5.0,
            score_centering = False,
        ),
        epsilon_low = 0.2,
        epsilon_high = 0.2,
        accelerator = types.SimpleNamespace(
            num_processes = 1, reduce = lambda x, reduction = "sum": x, gather = lambda x: x
        ),
        current_gradient_accumulation_steps = ga,
        aux_loss_enabled = False,
        _metrics = collections.defaultdict(lambda: collections.defaultdict(list)),
        _step_forward_tokens = 0.0,
        _step_trained_tokens = 0.0,
        _step_seq_len_weighted = 0.0,
        _step_samples = 0.0,
        _step_forward_s = 0.0,
    )


def _run_real_topr(
    monkeypatch,
    log_probs_tensor,
    old,
    segment_id,
    advantages,
    ga = 1,
):
    module, AsyncGRPOTrainer = _trl_async_grpo_trainer()
    ns = _load()
    if "segment_id" not in inspect.getsource(AsyncGRPOTrainer.compute_loss):
        with pytest.raises(ValueError, match = "TOPR cannot be applied"):
            ns["_async_grpo_topr_compute_loss"](AsyncGRPOTrainer.compute_loss)
        pytest.skip(reason = "installed TRL predates the per-token-sum AsyncGRPO loss (1.16)")
    topr = ns["_async_grpo_topr_compute_loss"](AsyncGRPOTrainer.compute_loss)
    monkeypatch.setitem(topr.__globals__, "unpad_tree", lambda inputs: {})
    n = log_probs_tensor.numel()
    model = lambda **k: types.SimpleNamespace(
        log_probs = torch.cat([log_probs_tensor, log_probs_tensor.new_zeros(1)]).unsqueeze(0),
        entropy = torch.zeros(1, n + 1, dtype = log_probs_tensor.dtype),
    )
    self = _real_trl_self(module, ga)
    inputs = _real_trl_inputs(log_probs_tensor.detach().tolist(), old, segment_id, advantages)
    inputs["old_log_probs"] = inputs["old_log_probs"].to(log_probs_tensor.dtype)
    if _trl_window_normalizes(AsyncGRPOTrainer):
        # TRL >= 1.20: the window holds `ga` micro-batches of this size.
        return topr(self, model, inputs, num_items_in_batch = inputs["global_n_tokens"][0] * ga)
    return topr(self, model, inputs)


def test_topr_matches_the_fp64_oracle_on_the_installed_trl_loss(monkeypatch):
    log_probs, old, segment_id, advantages = _topr_case()
    lp = torch.tensor(log_probs, dtype = torch.float64, requires_grad = True)
    loss = _run_real_topr(monkeypatch, lp, old, segment_id, advantages)
    loss.backward()
    want_loss, want_grad = _topr_oracle(log_probs, old, advantages, segment_id, len(log_probs))
    assert loss.item() == pytest.approx(want_loss, rel = 1e-12, abs = 1e-15)
    assert lp.grad.tolist() == pytest.approx(want_grad, rel = 1e-12, abs = 1e-15)
    assert torch.isfinite(lp.grad).all()
    lp2 = lp.detach().clone().requires_grad_(True)
    _run_real_topr(monkeypatch, lp2, old, segment_id, advantages, ga = 4).backward()
    assert lp2.grad.tolist() == pytest.approx([g / 4 for g in want_grad], rel = 1e-12)


def test_topr_is_reinforce_when_on_policy(monkeypatch):
    log_probs, _, segment_id, advantages = _topr_case()
    lp = torch.tensor(log_probs, dtype = torch.float64, requires_grad = True)
    loss = _run_real_topr(monkeypatch, lp, list(log_probs), segment_id, advantages)
    loss.backward()
    n = len(log_probs)
    assert loss.item() == pytest.approx(
        sum(-a * x for a, x in zip(advantages, log_probs)) / n, rel = 1e-12
    )
    assert lp.grad.tolist() == pytest.approx([-a / n for a in advantages], rel = 1e-12)


def test_topr_gradcheck_and_bf16(monkeypatch):
    log_probs, old, segment_id, advantages = _topr_case()
    # Weight is stop-gradient, so gradcheck only agrees where it is locally constant: seg 1 gets a positive log ratio.
    shifted = [o - 2.0 if s == 1 else o for o, s in zip(old, segment_id)]
    lp = torch.tensor(log_probs, dtype = torch.float64, requires_grad = True)
    assert torch.autograd.gradcheck(
        lambda x: _run_real_topr(monkeypatch, x, shifted, segment_id, advantages), (lp,)
    )
    lpb = torch.tensor(log_probs, dtype = torch.bfloat16, requires_grad = True)
    oldb = torch.tensor(old, dtype = torch.bfloat16).tolist()
    _run_real_topr(monkeypatch, lpb, oldb, segment_id, advantages).backward()
    want = _topr_oracle(
        lpb.detach().double().tolist(), oldb, advantages, segment_id, len(log_probs)
    )[1]
    assert lpb.grad.double().tolist() == pytest.approx(want, rel = 2e-2, abs = 1e-3)


def test_topr_refusals(fake_trl):
    mod, calls = fake_trl
    mod.AsyncGRPOTrainer.compute_loss = _ppo_compute_loss  # TRL 1.13-1.15 shape (no segment_id)
    _load(fast_backbone_types = (FastBackbone,))["patch_trl_async_grpo"]()
    peft = Peft(CausalLM(FastBackbone()))
    cfg = mod.AsyncGRPOConfig("o")
    cfg.score_centering = True
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(peft, None, args = cfg, unsloth_topr = True)
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(peft, None, unsloth_topr = True)
    cfg.score_centering = False
    with pytest.raises(ValueError, match = "cannot be combined"):
        mod.AsyncGRPOTrainer(peft, None, args = cfg, unsloth_topr = True, importance_sampling_mask = True)
    with pytest.raises(ValueError, match = "cannot be combined"):
        mod.AsyncGRPOTrainer(peft, None, args = cfg, unsloth_topr = True, unsloth_sampler_kl_coef = 0.1)
    with pytest.raises(ValueError, match = "TOPR cannot be applied"):
        mod.AsyncGRPOTrainer(peft, None, args = cfg, unsloth_topr = True)
    assert calls["init"] == []
    plain = mod.AsyncGRPOTrainer(peft, None, args = cfg)
    assert "compute_loss" not in vars(plain)


QWEN_EOS, QWEN_IM_END = 151643, 151645


def _trl_119_eos_trainer(mod, end_of_turn_helper = False):
    base_init = mod.AsyncGRPOTrainer.__init__

    def __init__(
        self,
        model,
        reward_funcs = None,
        args = None,
        train_dataset = None,
        processing_class = None,
        **kw,
    ):
        eos = model.generation_config.eos_token_id
        self.eos_token_ids = [eos] if isinstance(eos, int) else list(eos)
        base_init(self, model, reward_funcs, args, train_dataset, **kw)

    mod.AsyncGRPOTrainer.__init__ = __init__
    if end_of_turn_helper:
        mod.get_chat_template_end_of_turn_token_id = lambda *a, **k: QWEN_IM_END


def _qwen_base_fast_inference_peft():
    peft = _fast_inference_peft(CausalLM(FastBackbone()))
    peft.generation_config = types.SimpleNamespace(eos_token_id = QWEN_EOS)
    return peft


@pytest.fixture
def conversational(monkeypatch):
    data_utils = types.ModuleType("trl.data_utils")
    data_utils.is_conversational = lambda example: isinstance(example.get("prompt"), list)
    monkeypatch.setitem(sys.modules, "trl.data_utils", data_utils)
    return [{"prompt": [{"role": "user", "content": "hi"}]}]


class _Tokenizer:
    eos_token_id = QWEN_EOS

    def decode(self, ids):
        return "<|im_end|>"


def _fast_inference_fixture(fake_trl, end_of_turn_helper = False):
    mod, ns = _setup_fast_inference(
        fake_trl, before_patch = lambda m: _trl_119_eos_trainer(m, end_of_turn_helper)
    )
    ns["_unsloth_chat_template_end_of_turn_id"] = lambda processing_class: QWEN_IM_END
    return mod, ns


def test_trl_119_rollouts_stop_on_the_chat_end_of_turn_token(fake_trl, conversational):
    mod, ns = _fast_inference_fixture(fake_trl)
    peft = _qwen_base_fast_inference_peft()
    trainer = mod.AsyncGRPOTrainer(
        peft, None, mod.AsyncGRPOConfig("o"), conversational, processing_class = _Tokenizer()
    )
    (server,) = _FakeServer.started
    assert peft.generation_config.eos_token_id == [QWEN_EOS, QWEN_IM_END]
    assert trainer.eos_token_ids == [QWEN_EOS, QWEN_IM_END]
    assert server.stop_token_ids == [QWEN_EOS, QWEN_IM_END]


def test_end_of_turn_stop_is_left_to_trl_that_adds_it(fake_trl, conversational):
    mod, ns = _fast_inference_fixture(fake_trl, end_of_turn_helper = True)
    peft = _qwen_base_fast_inference_peft()
    mod.AsyncGRPOTrainer(
        peft, None, mod.AsyncGRPOConfig("o"), conversational, processing_class = _Tokenizer()
    )
    assert peft.generation_config.eos_token_id == QWEN_EOS
    assert _FakeServer.started[-1].stop_token_ids == [QWEN_EOS]


def test_end_of_turn_stop_kill_switch(fake_trl, conversational, monkeypatch):
    mod, ns = _fast_inference_fixture(fake_trl)
    monkeypatch.setenv("UNSLOTH_RL_END_OF_TURN_STOP", "0")
    peft = _qwen_base_fast_inference_peft()
    mod.AsyncGRPOTrainer(
        peft, None, mod.AsyncGRPOConfig("o"), conversational, processing_class = _Tokenizer()
    )
    assert peft.generation_config.eos_token_id == QWEN_EOS
    assert _FakeServer.started[-1].stop_token_ids == [QWEN_EOS]


def test_plain_text_prompts_keep_the_checkpoint_eos(fake_trl, conversational):
    mod, ns = _fast_inference_fixture(fake_trl)
    peft = _qwen_base_fast_inference_peft()
    mod.AsyncGRPOTrainer(
        peft, None, mod.AsyncGRPOConfig("o"), [{"prompt": "hi"}], processing_class = _Tokenizer()
    )
    assert peft.generation_config.eos_token_id == QWEN_EOS
    assert _FakeServer.started[-1].stop_token_ids == [QWEN_EOS]


def test_trl_without_eos_token_ids_keeps_the_checkpoint_eos(fake_trl, conversational):
    mod, ns = _setup_fast_inference(fake_trl)
    ns["_unsloth_chat_template_end_of_turn_id"] = lambda processing_class: QWEN_IM_END
    peft = _qwen_base_fast_inference_peft()
    trainer = mod.AsyncGRPOTrainer(
        peft, None, mod.AsyncGRPOConfig("o"), conversational, processing_class = _Tokenizer()
    )
    assert not hasattr(trainer, "eos_token_ids")
    assert peft.generation_config.eos_token_id == QWEN_EOS
    assert _FakeServer.started[-1].stop_token_ids == []


def _ga_case():
    # One micro-batch of 1 token at advantage +1 and one of 7 tokens at -1, on policy (ratio 1).
    advantages = [[1.0], [-1.0] * 7]
    log_probs = [[-0.5], [-0.25, -1.0, -2.0, -0.75, -3.0, -0.1, -0.7]]
    return advantages, log_probs


def _trl_window_normalizes(AsyncGRPOTrainer):
    # TRL >= 1.20: get_batch_samples sums global_n_tokens over the window and compute_loss divides by that.
    try:
        source = inspect.getsource(sys.modules[AsyncGRPOTrainer.__module__])
    except (OSError, TypeError, KeyError):
        return False
    return 'num_items_in_batch = sum((batch["global_n_tokens"]' in source


def _real_trl_ga_grads(monkeypatch, ga_token_mean):
    module, AsyncGRPOTrainer = _trl_async_grpo_trainer()
    ns = _load()
    compute_loss = AsyncGRPOTrainer.compute_loss
    if "segment_id" not in inspect.getsource(compute_loss):
        pytest.skip(reason = "installed TRL predates the inputs this harness builds (1.16)")
    monkeypatch.setitem(compute_loss.__globals__, "unpad_tree", lambda inputs: {})
    advantages, log_probs = _ga_case()
    leaves, batches = [], []
    for adv, lp in zip(advantages, log_probs):
        n = len(lp)
        batches.append(_real_trl_inputs(lp, list(lp), list(range(n)), adv))
        leaves.append(torch.tensor(lp, dtype = torch.float64, requires_grad = True))
    window = _trl_window_normalizes(AsyncGRPOTrainer)
    num_items = sum(float(b["global_n_tokens"][0]) for b in batches)
    if ga_token_mean and not window:
        ns["_async_grpo_ga_window_tokens"](batches)
    self = _real_trl_self(module, ga = len(batches))
    total = 0.0
    for lp, inputs in zip(leaves, batches):
        n = lp.numel()
        model = lambda lp = lp, n = n, **k: types.SimpleNamespace(
            log_probs = torch.cat([lp, lp.new_zeros(1)]).unsqueeze(0),
            entropy = torch.zeros(1, n + 1, dtype = lp.dtype),
        )
        kwargs = {"num_items_in_batch": torch.tensor(num_items)} if window else {}
        loss = compute_loss(self, model, inputs, **kwargs)
        loss.backward()
        total += loss.item()
    return total, [g for lp in leaves for g in lp.grad.tolist()], self


def test_ga_token_mean_matches_one_batch_on_the_installed_trl_loss(monkeypatch):
    advantages, _ = _ga_case()
    flat = [a for adv in advantages for a in adv]
    n = len(flat)
    # fp64 oracle: one batch of all 8 tokens, per-token loss -A * ratio, mean over the 8 tokens.
    want_loss, want_grad = sum(-a for a in flat) / n, [-a / n for a in flat]
    loss, grad, self = _real_trl_ga_grads(monkeypatch, ga_token_mean = True)
    assert loss == pytest.approx(want_loss, rel = 1e-12)
    assert grad == pytest.approx(want_grad, rel = 1e-12)
    # TRL's per-step trained-token metric still sums to the window total.
    assert self._step_trained_tokens == pytest.approx(float(n))
    if _trl_window_normalizes(_trl_async_grpo_trainer()[1]):
        # TRL >= 1.20 takes the window token mean itself, so Unsloth leaves the counts alone.
        base_loss, base_grad, _ = _real_trl_ga_grads(monkeypatch, ga_token_mean = False)
        assert base_loss == pytest.approx(want_loss, rel = 1e-12)
        assert base_grad == pytest.approx(want_grad, rel = 1e-12)
        return
    # TRL's own per micro-batch mean weighs the 1-token batch like the 7-token one.
    base_loss, base_grad, _ = _real_trl_ga_grads(monkeypatch, ga_token_mean = False)
    assert base_loss == pytest.approx(0.0, abs = 1e-12)
    assert base_grad[0] == pytest.approx(-0.5) and base_grad[1] == pytest.approx(0.5 / 7)


def test_ga_window_tokens_step_aside_when_trl_normalizes_by_the_window():
    # TRL >= 1.20 sums global_n_tokens over the window into num_items_in_batch itself.
    check = _load()["_async_grpo_trl_normalizes_by_window"]

    def trl_window(self, epoch_iterator, num_batches, device):
        num_items_in_batch = sum((b["global_n_tokens"][0] for b in []), torch.tensor(0.0))
        return [], num_items_in_batch

    def trl_per_batch(self, epoch_iterator, num_batches, device):
        return [], None

    assert check(trl_window) is True
    assert check(trl_per_batch) is False and check(None) is False

    def unsloth_wrapper(*args):
        return None

    unsloth_wrapper._unsloth_trl_window_mean = True
    assert check(unsloth_wrapper) is True


def test_ga_window_tokens_leaves_single_or_unknown_batches_alone():
    ns = _load()
    window = ns["_async_grpo_ga_window_tokens"]
    one = [{"global_n_tokens": torch.tensor([3.0])}]
    assert window(one)[0]["global_n_tokens"].tolist() == [3.0]
    mixed = [{"global_n_tokens": torch.tensor([3.0])}, {"input_ids": torch.zeros(1)}]
    assert window(mixed)[0]["global_n_tokens"].tolist() == [3.0]
    # Two ranks: each rank's copy holds the micro-batch's global count; all get the window mean.
    two = [
        {"global_n_tokens": torch.tensor([2.0, 2.0])},
        {"global_n_tokens": torch.tensor([6.0, 6.0])},
    ]
    assert [b["global_n_tokens"].tolist() for b in window(two)] == [[4.0, 4.0], [4.0, 4.0]]


def test_ga_token_mean_is_installed_and_can_be_turned_off(fake_trl):
    mod, _ = fake_trl
    seen = []

    class Trainer:
        def get_batch_samples(
            self,
            epoch_iterator,
            num_batches,
            device = None,
        ):
            seen.append(num_batches)
            return [next(epoch_iterator) for _ in range(num_batches)], None

    mod.AsyncGRPOTrainer = type("AsyncGRPOTrainer", (Trainer, mod.AsyncGRPOTrainer), {})
    ns = _load(fast_backbone_types = (FastBackbone,))
    # Not lifted by this harness yet; a fake model has no GGUF weights to sync anyway.
    ns.setdefault("_async_grpo_gguf_merged_sync", lambda *a, **k: None)
    ns["patch_trl_async_grpo"]()
    window = lambda: iter(
        [{"global_n_tokens": torch.tensor([1.0])}, {"global_n_tokens": torch.tensor([7.0])}]
    )
    on = mod.AsyncGRPOTrainer(Peft(CausalLM(FastBackbone())), None)
    batches, _ = on.get_batch_samples(window(), 2)
    assert [b["global_n_tokens"].item() for b in batches] == [4.0, 4.0]
    off = mod.AsyncGRPOTrainer(Peft(CausalLM(FastBackbone())), None, unsloth_ga_token_mean = False)
    batches, _ = off.get_batch_samples(window(), 2)
    assert [b["global_n_tokens"].item() for b in batches] == [1.0, 7.0]
    assert seen == [2, 2]


def test_failed_server_start_keeps_the_checkpoint_eos(fake_trl, conversational):
    mod, ns = _fast_inference_fixture(fake_trl)

    def failing_server(model):
        raise RuntimeError("port in use")

    ns["_start_async_grpo_vllm_server"] = failing_server
    peft = _qwen_base_fast_inference_peft()
    with pytest.raises(RuntimeError, match = "port in use"):
        mod.AsyncGRPOTrainer(
            peft, None, mod.AsyncGRPOConfig("o"), conversational, processing_class = _Tokenizer()
        )
    assert peft.generation_config.eos_token_id == QWEN_EOS
