# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import queue
import sys
import types
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from models.export import ExportRunRequest  # noqa: E402
from routes import export as export_routes  # noqa: E402
from test_export_absolute_paths import (  # noqa: E402
    _install_export_backend_stubs,
    _load_module,
)
from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard  # noqa: E402

install_peft_torchao_dispatch_guard()

LORA = {"save_directory": "out-lora"}
GGUF_LORA = {"save_directory": "out-lora", "gguf": True}
GGUF = {"save_directory": "out-gguf"}
MERGED = [{"save_directory": "out"}]


@pytest.mark.parametrize(
    "exports, adapter_only",
    [
        ({"lora": LORA}, True),
        ({"lora": GGUF_LORA}, True),
        ({"lora": LORA, "gguf": GGUF}, False),
        ({"lora": LORA, "merged": MERGED}, False),
        ({"merged": MERGED}, False),
        ({"gguf": GGUF}, False),
    ],
)
def test_a_run_of_lora_exports_alone_asks_for_no_base(monkeypatch, exports, adapter_only):
    loads = []

    async def load(request, subject, allow_ambient):
        loads.append(request)

    async def export(body, subject, allow_ambient):
        return types.SimpleNamespace(details = None)

    async def cleanup(subject):
        pass

    backend = types.SimpleNamespace(
        start_run = lambda op_id, steps, summary: {"outputs": [], "steps_done": 0},
        get_last_op = lambda: None,
    )
    monkeypatch.setattr(export_routes, "get_export_backend", lambda: backend)
    monkeypatch.setattr(export_routes, "load_checkpoint", load)
    for name in ("export_merged_model", "export_gguf", "export_lora_adapter"):
        monkeypatch.setattr(export_routes, name, export)
    monkeypatch.setattr(export_routes, "cleanup_export_memory", cleanup)
    # A caller's flag must not drop the base from a merged export.
    request = ExportRunRequest(
        op_id = "op",
        load = {"checkpoint_path": "/runs/a", "adapter_only": True},
        **exports,
    )
    run, failure = asyncio.run(export_routes._drive_export_run(request, "alice", True))
    assert failure is None and run["phase"] == "success"
    assert [request.adapter_only for request in loads] == [adapter_only]


@pytest.mark.parametrize("export_type", ["merged", "base", "gguf"])
def test_other_exports_are_refused_after_a_load_without_the_base(export_type):
    from core.export.worker import _handle_export

    responses = queue.Queue()
    backend = types.SimpleNamespace(adapter_only = True)
    # Refuse before pruning, which merges the LoRA into missing weights.
    cmd = {"export_type": export_type, "save_directory": "/tmp/o", "reap": {"ratio": 0.5}}
    _handle_export(backend, cmd, responses)
    answers = [responses.get_nowait() for _ in range(responses.qsize())]
    assert answers[-1]["type"] == f"export_{export_type}_done"
    assert answers[-1]["success"] is False
    assert "Load the checkpoint again" in answers[-1]["message"]


def _tiny_base(folder):
    from transformers import LlamaConfig

    config = LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = True,
        architectures = ["LlamaForCausalLM"],
    )
    config.save_pretrained(folder)
    return config


def _tiny_adapter(
    tmp_path,
    dtype = None,
    **lora,
):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base, adapter = tmp_path / "base", tmp_path / "adapter"
    model = AutoModelForCausalLM.from_config(_tiny_base(base))
    model.config._name_or_path = str(base)
    lora = {"r": 4, "target_modules": ["q_proj", "v_proj"], "task_type": "CAUSAL_LM", **lora}
    model = get_peft_model(model, LoraConfig(**lora))
    for name, param in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(param)
            if dtype is not None:
                param.data = param.data.to(dtype)
    model.peft_config["default"].base_model_name_or_path = str(base)
    model.save_pretrained(adapter)
    return base, adapter


@pytest.fixture
def hf_stack():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    return torch


@pytest.mark.parametrize(
    "lora, unused",
    [
        ({}, True),
        ({"use_rslora": True, "rank_pattern": {"q_proj": 2}}, True),
        ({"init_lora_weights": "gaussian"}, True),
        ({"use_dora": True}, False),
        ({"init_lora_weights": "pissa"}, False),
        ({"modules_to_save": ["lm_head"]}, False),
        ({"trainable_token_indices": [3]}, False),
        ({"target_modules": ["embed_tokens", "q_proj"]}, False),
        ({"bias": "all"}, False),
    ],
)
def test_only_a_plain_lora_goes_without_its_base(hf_stack, tmp_path, lora, unused):
    from core.export.adapter_only import base_weights_unused
    _, adapter = _tiny_adapter(tmp_path, **lora)
    assert base_weights_unused(adapter) is unused


def test_a_half_precision_or_unreadable_adapter_or_one_with_an_mtp_head_loads_the_base(
    hf_stack, tmp_path
):
    from core.export.adapter_only import base_weights_unused

    # A loaded adapter is float32, so the export of a float16 one is not a copy.
    _, half = _tiny_adapter(tmp_path / "half", dtype = hf_stack.float16)
    assert base_weights_unused(half) is False
    _, adapter = _tiny_adapter(tmp_path)
    assert base_weights_unused(adapter) is True
    (adapter / "mtp_head.safetensors").write_bytes(b"")
    assert base_weights_unused(adapter) is False
    (adapter / "mtp_head.safetensors").unlink()
    (adapter / "adapter_model.safetensors").write_bytes(b"cut")
    assert base_weights_unused(adapter) is False
    assert base_weights_unused(tmp_path / "missing") is False


@pytest.mark.parametrize("target, reads_base", [("v_proj", False), ("lm_head", True)])
def test_a_lora_that_peft_saves_with_base_embeddings_is_told_apart(
    hf_stack, tmp_path, monkeypatch, target, reads_base
):
    from core.export.adapter_only import (
        base_weights_unused,
        base_without_weights,
        export_reads_base,
    )
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    _stub_downloads(monkeypatch)
    base, adapter = _tiny_adapter(tmp_path, target_modules = ["q_proj", target])
    # save_embedding_layers = False leaves no embedding tensors in the file.
    weights = adapter / "adapter_model.safetensors"
    tensors = {name: value for name, value in load_file(weights).items() if ".lora_" in name}
    save_file(tensors, weights, metadata = {"format": "pt"})
    assert base_weights_unused(adapter) is True
    with base_without_weights():
        model = AutoModelForCausalLM.from_pretrained(base)
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable = True)
    assert export_reads_base(model) is reads_base


@pytest.mark.parametrize("target, reads_base", [("experts.down_proj", True), ("q_proj", False)])
def test_a_lora_on_gemma4_experts_needs_their_scales(hf_stack, target, reads_base):
    """Zeros in router.per_expert_scale would silence the GGUF LoRA's lora_B."""
    from core.export.adapter_only import export_reads_base
    from peft import LoraConfig, get_peft_model

    nn = hf_stack.nn

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Parameter(hf_stack.zeros(2, 4, 8))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.router = nn.Module()
            self.router.per_expert_scale = nn.Parameter(hf_stack.ones(2))
            self.experts = Experts()

    model = nn.Module()
    model.mlp = Block()
    where = "target_parameters" if "." in target else "target_modules"
    config = LoraConfig(r = 2, **{"target_modules": [], where: [target]})
    assert export_reads_base(get_peft_model(model, config)) is reads_base


def _stub_downloads(monkeypatch):
    calls = []
    downloads = types.ModuleType("unsloth_zoo.hf_xet_fallback")
    downloads.snapshot_download_with_xet_fallback = lambda repo_id, **kwargs: calls.append(repo_id)
    zoo = types.ModuleType("unsloth_zoo")
    zoo.__path__ = []
    zoo.hf_xet_fallback = downloads
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.hf_xet_fallback", downloads)
    return downloads, calls


def test_the_base_is_built_from_its_config_and_the_adapter_saves_unchanged(
    hf_stack, tmp_path, monkeypatch
):
    from core.export.adapter_only import base_without_weights
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, PreTrainedModel

    downloads, calls = _stub_downloads(monkeypatch)
    download = downloads.snapshot_download_with_xet_fallback
    load = PreTrainedModel.__dict__["from_pretrained"]
    base, adapter = _tiny_adapter(tmp_path)
    with pytest.raises(OSError):
        AutoModelForCausalLM.from_pretrained(base)

    with base_without_weights():
        # To Unsloth, a Hub snapshot without weights is an error.
        downloads.snapshot_download_with_xet_fallback("org/base", ignore_patterns = ["*.onnx"])
        model = AutoModelForCausalLM.from_pretrained(base, dtype = hf_stack.float16)
        embedding = model.get_input_embeddings().weight
        with hf_stack.no_grad():
            embedding[3] = 0  # Unsloth clears the padding row (Qwen, Mistral, gpt-oss)
        # A cast of the base must not write it out in full.
        model = model.float()
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable = True)
    assert not calls
    assert PreTrainedModel.__dict__["from_pretrained"] is load
    assert downloads.snapshot_download_with_xet_fallback is download
    with contextlib.suppress(ValueError), base_without_weights():
        raise ValueError
    assert PreTrainedModel.__dict__["from_pretrained"] is load
    assert downloads.snapshot_download_with_xet_fallback is download

    core = model.get_base_model()
    assert core.lm_head.weight is core.model.embed_tokens.weight
    for name, param in model.named_parameters():
        if "lora_" not in name:
            assert param.untyped_storage().nbytes() == param.element_size(), name
            assert param.dtype == hf_stack.float32 and param.device.type == "cpu", name

    model.save_pretrained(tmp_path / "export")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "export" / name).read_bytes() == (adapter / name).read_bytes(), name


def test_custom_model_code_is_not_built_without_weights(hf_stack, tmp_path, monkeypatch):
    from core.export.adapter_only import base_without_weights
    from transformers import LlamaForCausalLM

    _stub_downloads(monkeypatch)
    custom = type(
        "Custom", (LlamaForCausalLM,), {"__module__": "transformers_modules.org.modeling"}
    )
    config = _tiny_base(tmp_path)
    with base_without_weights():
        with pytest.raises(NotImplementedError):
            custom.from_pretrained(tmp_path, config = config)


def test_only_a_missing_or_gated_base_ends_the_export():
    from core.export.adapter_only import base_is_out_of_reach

    errors = pytest.importorskip("huggingface_hub.errors")
    gated = errors.GatedRepoError.__new__(errors.GatedRepoError)
    wrapped = OSError("You are trying to access a gated repo")
    wrapped.__cause__ = gated
    assert base_is_out_of_reach(gated) and base_is_out_of_reach(wrapped)
    assert not base_is_out_of_reach(OSError("incomplete snapshot"))


def _backend(
    monkeypatch,
    loader,
    base = "org/base",
):
    _install_export_backend_stubs(monkeypatch)
    mod = _load_module(
        "test_core_export_backend_adapter_only", "core/export/export.py", monkeypatch
    )
    monkeypatch.setattr(mod, "_IS_MLX", False)
    monkeypatch.setattr(mod, "FastLanguageModel", loader)
    monkeypatch.setattr(mod, "PeftModel", types.SimpleNamespace, raising = False)
    monkeypatch.setattr(mod, "PeftModelForCausalLM", types.SimpleNamespace, raising = False)
    monkeypatch.setattr(mod, "get_base_model_from_lora", lambda *a, **k: base)
    monkeypatch.setattr(mod, "detect_audio_type", lambda *a, **k: None)
    monkeypatch.setattr(mod, "is_vision_model", lambda *a, **k: False)
    monkeypatch.setattr(mod, "_hf_offline", lambda *a, **k: False)
    monkeypatch.setattr(mod, "_offline_window_if", lambda flag: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_multi_gpu_device_map_kwargs", lambda: {"device_map": "balanced"})
    monkeypatch.setattr(mod, "restore_hf_cache_repo_identity", lambda *a: None, raising = False)
    backend = mod.ExportBackend.__new__(mod.ExportBackend)
    backend.cleanup_memory = lambda: None
    return backend


@pytest.mark.parametrize("own_processor", [True, False], ids = ["vision-run", "text-only-run"])
@pytest.mark.parametrize("audio_type", [None, "audio_vlm"])
def test_cpu_export_of_a_vision_adapter_keeps_the_processor(
    monkeypatch, tmp_path, own_processor, audio_type
):
    tokenizer = types.SimpleNamespace(chat_template = "{{ trained }}")

    class Text:
        @staticmethod
        def from_pretrained(**kwargs):
            return types.SimpleNamespace(), tokenizer

    class Processor:
        def __init__(self, source):
            self.source, self.tokenizer, self.chat_template = source, object(), "{{ base }}"

    class AutoProcessor:
        @staticmethod
        def from_pretrained(source, **kwargs):
            # A folder without a processor gives its tokenizer back.
            return Processor(source) if own_processor or source == "org/base" else object()

    backend = _backend(monkeypatch, Text)
    mod = sys.modules[type(backend).__module__]
    monkeypatch.setattr(mod, "_IS_CPU_BACKEND", True)
    monkeypatch.setattr(mod, "is_vision_model", lambda *a, **k: True)
    monkeypatch.setattr(mod, "detect_audio_type", lambda *a, **k: audio_type)
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(AutoProcessor = AutoProcessor)
    )
    (tmp_path / "adapter_config.json").write_text("{}")
    ok, message = backend.load_checkpoint(str(tmp_path))

    assert ok, message
    assert backend.is_peft and not backend.is_vision
    processor = backend.current_tokenizer
    assert processor.source == (str(tmp_path) if own_processor else "org/base")
    assert processor.tokenizer is tokenizer
    assert processor.chat_template == "{{ trained }}"


@pytest.mark.parametrize(
    "adapter_only, unused, reads_base, fails, loads, without_base",
    [
        (True, True, False, None, [True], True),
        # This one's export needs base weights.
        (True, True, True, None, [True, False], False),
        (True, True, False, RuntimeError("needs its weights"), [True, False], False),
        # A missing or gated base would fail a full load too.
        (True, True, False, PermissionError("org/base is gated"), [True], None),
        (True, False, False, None, [False], False),
        (False, True, False, None, [False], False),
    ],
)
@pytest.mark.parametrize(
    "audio_type",
    [None, "csm", "whisper", "snac", "bicodec", "dac", "audio_vlm", "audio_vlm_multimodal"],
)
def test_the_full_load_stays_for_every_other_case(
    monkeypatch, tmp_path, audio_type, adapter_only, unused, reads_base, fails, loads, without_base
):
    seen, state = [], {"inside": False}

    @contextlib.contextmanager
    def base_without_weights():
        state["inside"] = True
        try:
            yield
        finally:
            state["inside"] = False

    module = types.ModuleType("core.export.adapter_only")
    module.base_weights_unused = lambda path: unused
    module.base_without_weights = base_without_weights
    module.export_reads_base = lambda model: reads_base
    module.base_is_out_of_reach = lambda error: isinstance(error, PermissionError)

    class Loader:
        @staticmethod
        def from_pretrained(**kwargs):
            seen.append((state["inside"], kwargs.get("device_map")))
            if state["inside"] and fails is not None:
                raise fails
            return types.SimpleNamespace(), types.SimpleNamespace()

    backend = _backend(monkeypatch, Loader)
    mod = sys.modules[type(backend).__module__]
    monkeypatch.setattr(mod, "torch", types.SimpleNamespace(float32 = "float32"))
    multimodal = audio_type == "audio_vlm_multimodal"
    detected = "audio_vlm" if multimodal else audio_type
    monkeypatch.setattr(mod, "detect_audio_type", lambda *a, **k: detected)
    monkeypatch.setattr(mod, "audio_vlm_multimodal_lm_checked", lambda *a, **k: (multimodal, True))
    monkeypatch.setattr(mod, "_with_base_processor", lambda tokenizer, *a, **k: tokenizer)
    monkeypatch.setattr(sys.modules["unsloth"], "FastModel", Loader, raising = False)
    transformers = types.SimpleNamespace(
        AutoModelForMultimodalLM = object,
        CsmForConditionalGeneration = object,
        WhisperForConditionalGeneration = object,
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spark = types.ModuleType("utils.models.spark_tts_adapter")
    spark.spark_tts_adapter_load_target = lambda path, **kwargs: contextlib.nullcontext(path)
    monkeypatch.setitem(sys.modules, "utils.models.spark_tts_adapter", spark)
    monkeypatch.setitem(sys.modules, "core.export.adapter_only", module)
    (tmp_path / "adapter_config.json").write_text("{}")
    ok, message = backend.load_checkpoint(str(tmp_path), adapter_only = adapter_only)
    assert ok is not isinstance(fails, PermissionError), message
    # Without weights there is nothing to spread over the GPUs.
    assert seen == [(inside, None if inside else "balanced") for inside in loads]
    if ok:
        assert backend.adapter_only is without_base
    else:
        assert "org/base is gated" in message


def test_a_base_that_cannot_be_built_without_weights_is_loaded_in_full(
    hf_stack, tmp_path, monkeypatch
):
    import huggingface_hub.errors  # noqa: F401 - before the stubs below replace the package
    from core.export import adapter_only
    from transformers import PreTrainedModel

    base, adapter = _tiny_adapter(tmp_path)
    load = PreTrainedModel.__dict__["from_pretrained"]
    replaced = []

    class Loader:
        @staticmethod
        def from_pretrained(**kwargs):
            replaced.append(PreTrainedModel.__dict__["from_pretrained"] is not load)
            if replaced[-1]:
                raise RuntimeError("Download for 'org/base' returned an incomplete snapshot")
            return types.SimpleNamespace(), types.SimpleNamespace()

    backend = _backend(monkeypatch, Loader, str(base))
    _stub_downloads(monkeypatch)
    monkeypatch.setitem(sys.modules, "core.export.adapter_only", adapter_only)
    ok, message = backend.load_checkpoint(str(adapter), adapter_only = True)
    assert ok, message
    assert replaced == [True, False]
    assert backend.adapter_only is False
