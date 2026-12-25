# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""LoRA GGUF export errors, run on stand-in converters without `import unsloth` (which wants a GPU)."""

import ast
import collections
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest

_SAVE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "save.py"
_TREE = ast.parse(_SAVE.read_text(encoding = "utf-8"))
_EXPERTS = ["mlp.experts.down_proj", "mlp.experts.gate_up_proj"]
_UNMAPPED = "ValueError: Can not map tensor 'model.layers.0.mlp.experts.base_layer.weight'"

_CONVERTER_TODAY = f"""
import sys
print("INFO:lora-to-gguf:Exporting model...")
print("Traceback (most recent call last):")
print({_UNMAPPED!r})
sys.exit(1)
"""
_CONVERTER_FUTURE = """
import sys
out = sys.argv[sys.argv.index("--outfile") + 1]
open(out, "wb").write(b"GGUF")
print("INFO:lora-to-gguf:Model successfully exported to " + out)
"""


class _Peft:
    def __init__(self, target_parameters = None):
        self.peft_config = {"default": SimpleNamespace(target_parameters = target_parameters)}


def _load(names):
    nodes = []
    for node in _TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "_LORA_GGUF_OUTTYPES" for t in node.targets
        ):
            nodes.append(node)
    return nodes


def _no_hub_push(*args, **kwargs):
    raise AssertionError("these exports never push to the Hub")


def _module_constant(name):
    return next(
        ast.literal_eval(node.value)
        for node in _TREE.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name
    )


def _assert_save_helpers_resolve(nodes, namespace):
    """A save.py helper the lifted code calls but nobody lifted fails here by name, not as a NameError."""
    module_functions = {n.name for n in _TREE.body if isinstance(n, ast.FunctionDef)}
    lifted = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    used = {
        n.id
        for node in nodes
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    missing = sorted((used & module_functions) - lifted - set(namespace))
    assert not missing, f"lift {missing} from save.py (add to names) or stub them in the namespace"


def _writer(
    tmp_path,
    converter_source,
    base = "unsloth/Inkling-2-Mini",
    per_expert = None,
):
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    (llama_dir / "convert_lora_to_gguf.py").write_text(converter_source, encoding = "utf-8")

    def save_lora_to_custom_dir(model, tokenizer, directory):
        (pathlib.Path(directory) / "adapter_model.safetensors").write_bytes(b"x" * 1024)
        (pathlib.Path(directory) / "adapter_config.json").write_text("{}", encoding = "utf-8")

    namespace = {
        "PeftModelForCausalLM": _Peft,
        "PeftModel": _Peft,
        "_clean_save_token": lambda token: None,
        "get_token": lambda: None,
        "_lora_base_model_id": lambda model: base,
        "get_model_name": lambda name, load_in_4bit = False: name,
        "_model_basename": lambda name: name.split("/")[-1],
        "save_lora_to_custom_dir": save_lora_to_custom_dir,
        "install_llama_cpp": lambda **kwargs: None,
        "LLAMA_CPP_DEFAULT_DIR": str(llama_dir),
        "_loaded_via_remote_code": lambda model: False,
        "_refuse_private_push_to_public_repo": _no_hub_push,
        "_base_config_dir": lambda base, token: None,
        "_apply_token_to_child_env": lambda env, token, explicit = False: None,
        "is_inkling2_config": lambda config: False,
        "inkling2_lora_gguf_adapter": None,
        "_lora_gguf_per_expert_adapter": per_expert or (lambda model, adapter_dir, out_dir: None),
        "_lora_gguf_converter_input": lambda model,
        tokenizer,
        lora_dir,
        scratch_dir,
        **kwargs: lora_dir,
        "collections": collections,
        "json": json,
        "os": os,
        "re": re,
        "shutil": shutil,
        "subprocess": subprocess,
        "sys": sys,
        "tempfile": tempfile,
        "Path": pathlib.Path,
        "IS_WINDOWS": False,
        "_LORA_CONVERTER_RUNNER": _module_constant("_LORA_CONVERTER_RUNNER"),
        "_WINDOWS_MAX_PATH_CHARS": 259,
    }
    names = {
        "_unsloth_save_lora_gguf",
        "_lora_target_parameters",
        "_converter_error_line",
        "_lora_gguf_conversion_error",
        "_local_base_config_dir",
        "_live_base_config_dir",
        "_converter_base_config",
        "_converter_text_only_config",
        "_place_gguf_output",
        "_partial_gguf_path",
        "_is_split_kv_b_config",
        "_lora_gguf_split_kv_b_adapter",
        "_lora_gguf_adapter_name",
        "_lora_gguf_adapter_dir",
        "_newer_lora_gguf_converter",
    }
    nodes = _load(names)
    _assert_save_helpers_resolve(nodes, namespace)
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    loader = _SAVE.parent / "models" / "loader_utils.py"
    helpers = [
        n
        for n in ast.parse(loader.read_text(encoding = "utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "checkpoint_folder_quant_method"
    ]
    exec(compile(ast.Module(helpers, []), str(loader), "exec"), namespace)
    return namespace["_unsloth_save_lora_gguf"]


# Stands in for llama.cpp's converter, which indexes every tensor in --base: Inkling2 rejects bnb's packed 4-bit
# weights there (uint8 / quant_state companions), and a LoRA needs only the config.
_CONVERTER_READS_BASE = """
import json, os, sys
base = sys.argv[sys.argv.index("--base") + 1]
names = sorted(os.listdir(base))
config = json.load(open(os.path.join(base, "config.json"), encoding = "utf-8"))
if any(n.endswith(".safetensors") for n in names) or "quantization_config" in config:
    print("ValueError: Inkling2: unexpected packed tensor or orphan companion model.layers.0.attn.attn_sink_proj.weight")
    sys.exit(1)
out = sys.argv[sys.argv.index("--outfile") + 1]
open(out, "w", encoding = "utf-8").write(json.dumps({"base": base, "names": names, "config": config}))
"""


def _local_checkpoint(tmp_path, name, quant):
    import json

    folder = tmp_path / name
    folder.mkdir()
    config = {"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}}
    if quant:
        config["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    (folder / "model.safetensors").write_bytes(b"packed")
    return str(folder)


def test_prequantized_local_base_gives_the_converter_only_its_config(tmp_path):
    import json

    base = _local_checkpoint(tmp_path, "inkling2_bnb", quant = True)
    save = _writer(tmp_path, _CONVERTER_READS_BASE, base = base)
    gguf = save(_Peft(), None, str(tmp_path / "export"), outtype = "q8_0")
    seen = json.loads(pathlib.Path(gguf).read_text(encoding = "utf-8"))
    assert seen["base"] != base and seen["names"] == ["config.json"]
    assert seen["config"] == {
        "model_type": "inkling2_loop",
        "text_config": {"model_type": "inkling2_loop_text"},
    }
    # The config-only folder is temporary; the checkpoint is untouched.
    assert not os.path.exists(seen["base"])
    assert sorted(os.listdir(base)) == ["config.json", "model.safetensors"]


def test_16bit_local_base_is_still_passed_as_is(tmp_path):
    import json

    base = _local_checkpoint(tmp_path, "inkling2_bf16", quant = False)
    os.remove(os.path.join(base, "model.safetensors"))
    save = _writer(tmp_path, _CONVERTER_READS_BASE, base = base)
    gguf = save(_Peft(), None, str(tmp_path / "export"), outtype = "q8_0")
    assert json.loads(pathlib.Path(gguf).read_text(encoding = "utf-8"))["base"] == base


def test_a_newer_converter_replaces_only_the_converter_in_the_command(tmp_path):
    import json

    base = _local_checkpoint(tmp_path, "inkling2_bf16", quant = False)
    os.remove(os.path.join(base, "model.safetensors"))
    save = _writer(tmp_path, "raise SystemExit('the installed converter ran')", base = base)
    newer = tmp_path / "newer" / "convert_lora_to_gguf.py"
    newer.parent.mkdir()
    # The adapter folder is the first argument, as for llama.cpp's own parser.
    first = "import os, sys\nassert os.path.isdir(sys.argv[1]), sys.argv\n"
    newer.write_text(first + _CONVERTER_READS_BASE, encoding = "utf-8")
    save.__globals__["_newer_lora_gguf_converter"] = lambda *args: str(newer)
    gguf = save(_Peft(), None, str(tmp_path / "export"), outtype = "q8_0")
    assert json.loads(pathlib.Path(gguf).read_text(encoding = "utf-8"))["base"] == base


@pytest.mark.parametrize("source", ("local", "hub", "live"))
def test_a_text_only_base_gives_the_converter_the_published_class(tmp_path, source):
    # A LoRA on a merged text-only save: the converter knows only the image + text class.
    pytest.importorskip("unsloth.models.muse_glimmer")
    folder = tmp_path / "base"
    folder.mkdir()
    config = {
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerForCausalLM"],
        "hidden_size": 64,
    }
    original = json.dumps(config)
    (folder / "config.json").write_text(original, encoding = "utf-8")
    save = _writer(
        tmp_path, _CONVERTER_READS_BASE, base = str(folder) if source == "local" else "me/merged"
    )
    save.__globals__["__package__"] = "unsloth"
    if source == "hub":
        hub = tmp_path / "hub"
        shutil.copytree(folder, hub)
        save.__globals__["_base_config_dir"] = lambda base, token: str(hub)
    out = save(_GgufPeft(config, "MuseGlimmerForCausalLM"), None, str(tmp_path / "out"))
    seen = json.loads(pathlib.Path(out).read_text(encoding = "utf-8"))
    assert seen["config"]["architectures"] == ["MuseGlimmerForConditionalGeneration"]
    assert seen["config"]["text_config"]["hidden_size"] == 64
    assert (folder / "config.json").read_text(encoding = "utf-8") == original


class _GgufPeft(_Peft):
    """A LoRA model over a GGUF base: the config exists only in memory, and names no architecture."""

    def __init__(
        self,
        config,
        architecture = "Qwen3_5ForCausalLM",
    ):
        super().__init__()
        self._config = config
        self._architecture = architecture

    def get_base_model(self):
        base = type(self._architecture, (), {})()
        base.config = SimpleNamespace(to_dict = lambda: dict(self._config))
        return base


@pytest.mark.parametrize("local", (False, True))
def test_a_gguf_base_without_config_json_gives_the_converter_the_live_config(tmp_path, local):
    # A GGUF base without config.json failed the export with "Unrecognized model" / FileNotFoundError.
    import json

    folder = tmp_path / "ggufs"
    folder.mkdir()
    (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
    base = str(folder) if local else "unsloth/Qwen3.5-4B-GGUF"
    config = {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "architectures": None,
        "quantization_config": {"quant_method": "gguf"},
    }
    out = _writer(tmp_path, _CONVERTER_READS_BASE, base)(
        _GgufPeft(config), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert seen["names"] == ["config.json"]
    assert seen["config"]["architectures"] == ["Qwen3_5ForCausalLM"]
    assert seen["config"]["mtp_num_hidden_layers"] == 1
    assert "quantization_config" not in seen["config"]
    assert not os.path.exists(seen["base"])  # the temporary config folder is removed


@pytest.mark.parametrize(
    "model_type, architecture",
    (
        ("qwen3_5_text", "Qwen3_5ForCausalLM"),
        ("qwen3_next", "Qwen3NextForCausalLM"),
        ("qwen4_exp_text", "Qwen4ExpForCausalLM"),
    ),
)
def test_a_gguf_base_with_an_mtp_capable_converter_gets_an_mtp_layer_count(
    tmp_path, model_type, architecture
):
    # llama.cpp's Qwen MTP converters assert a nonzero MTP layer count; a GGUF-read config has none.
    import json

    config = {"model_type": model_type, "hidden_size": 64, "architectures": None}
    out = _writer(tmp_path, _CONVERTER_READS_BASE, "unsloth/Qwen3.8-Flash-Next-GGUF")(
        _GgufPeft(config, architecture), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert seen["config"]["architectures"] == [architecture]
    assert seen["config"]["mtp_num_hidden_layers"] == 1


@pytest.mark.parametrize("source", ("local", "hub", "live"))
@pytest.mark.parametrize(
    "config",
    (
        {"model_type": "qwen3_next", "architectures": ["Qwen3NextForCausalLM"]},
        {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": {"model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 0},
        },
    ),
    ids = ("qwen3_next", "qwen3_5_moe"),
)
def test_a_qwen_config_without_an_mtp_layer_count_gets_one(tmp_path, source, config):
    import json

    folder = tmp_path / "base"
    folder.mkdir()
    original = json.dumps(config)
    (folder / "config.json").write_text(original, encoding = "utf-8")
    base = str(folder) if source == "local" else "Qwen/base"
    save = _writer(tmp_path, _CONVERTER_READS_BASE, base = base)
    if source == "hub":
        hub = tmp_path / "hub"
        shutil.copytree(folder, hub)
        save.__globals__["_base_config_dir"] = lambda base, token: str(hub)
    out = save(
        _GgufPeft(json.loads(original), config["architectures"][0]), None, str(tmp_path / "out")
    )
    seen = json.loads(pathlib.Path(out).read_text(encoding = "utf-8"))
    assert {**seen["config"], **seen["config"].get("text_config", {})}["mtp_num_hidden_layers"] == 1
    assert not os.path.exists(seen["base"])
    assert (folder / "config.json").read_text(encoding = "utf-8") == original


def test_a_qwen_base_with_an_mtp_layer_count_is_passed_as_is(tmp_path):
    import json

    folder = tmp_path / "base"
    folder.mkdir()
    config = {
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1},
    }
    (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    save = _writer(tmp_path, _CONVERTER_READS_BASE, base = str(folder))
    seen = json.loads(
        pathlib.Path(save(_Peft(), None, str(tmp_path / "out"))).read_text(encoding = "utf-8")
    )
    assert seen["base"] == str(folder) and seen["config"] == config


def test_a_gguf_inkling2_loop_base_gets_the_converters_loop_config(tmp_path):
    # A GGUF config has only flat loop_* fields; the converter raised KeyError: 'loop_config'.
    import json

    config = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 64,
        "architectures": ["Inkling2LoopForCausalLM"],
        "loop_layer_index_start": 6,
        "loop_layer_index_end": 18,
        "loop_num_passes": 3,
        "loop_gate_rank": 64,
    }
    out = _writer(tmp_path, _CONVERTER_READS_BASE, "unsloth/Inkling-2-Mini-GGUF")(
        _GgufPeft(config, "Inkling2LoopForCausalLM"), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert seen["config"]["loop_config"] == {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "gate_rank": 64,
        "is_varloop": False,
    }
    assert seen["config"]["loop_layer_index_start"] == 6


def test_a_composite_inkling2_loop_config_gets_loop_config_only_in_text_config(tmp_path):
    # llama.cpp lifts text_config to the root; the composite root has no flat loop_* fields.
    import json

    text = {
        "model_type": "inkling2_loop_text",
        "loop_layer_index_start": 6,
        "loop_layer_index_end": 18,
        "loop_num_passes": 3,
        "loop_gate_rank": 64,
    }
    config = {"model_type": "inkling2_loop", "text_config": text}
    out = _writer(tmp_path, _CONVERTER_READS_BASE, "unsloth/Inkling-2-Mini")(
        _GgufPeft(config, "Inkling2LoopForConditionalGeneration"), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert "loop_config" not in seen["config"]
    assert seen["config"]["text_config"]["loop_config"]["core_end"] == 18


def test_a_gguf_inkling2_base_without_loop_gets_no_loop_config(tmp_path):
    import json

    config = {"model_type": "inkling2_text", "hidden_size": 64, "architectures": None}
    out = _writer(tmp_path, _CONVERTER_READS_BASE, "unsloth/Inkling-2-Small-GGUF")(
        _GgufPeft(config, "Inkling2ForCausalLM"), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert "loop_config" not in seen["config"]


def test_a_gguf_base_without_mtp_keeps_its_config(tmp_path):
    import json

    config = {"model_type": "qwen3_text", "hidden_size": 64, "architectures": None}
    out = _writer(tmp_path, _CONVERTER_READS_BASE, "unsloth/Qwen3-4B-GGUF")(
        _GgufPeft(config, "Qwen3ForCausalLM"), None, str(tmp_path / "out")
    )
    with open(out, encoding = "utf-8") as f:
        seen = json.load(f)
    assert "mtp_num_hidden_layers" not in seen["config"]


def test_expert_adapter_stops_with_the_converters_reason(tmp_path):
    out_dir = tmp_path / "export"
    save = _writer(tmp_path, _CONVERTER_TODAY)
    with pytest.raises(NotImplementedError) as raised:
        save(_Peft(_EXPERTS), None, str(out_dir), outtype = "q8_0")
    message = str(raised.value)
    assert "MoE expert weights" in message and "mlp.experts.gate_up_proj" in message
    assert _UNMAPPED in message
    assert "merged model as GGUF" in message


def test_expert_adapter_exports_once_the_converter_can_map_it(tmp_path):
    out_dir = tmp_path / "export"
    save = _writer(tmp_path, _CONVERTER_FUTURE)
    gguf = save(_Peft(_EXPERTS), None, str(out_dir), outtype = "q8_0")
    assert pathlib.Path(gguf).read_bytes() == b"GGUF"
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "Inkling-2-Mini-lora-q8_0.gguf",
        "adapter_config.json",
        "adapter_model.safetensors",
    ]


_CONVERTER_CHECKS_PER_EXPERT_INPUT = """
import os, sys
assert os.path.basename(sys.argv[1]) == "experts", sys.argv[1]
assert open(os.path.join(sys.argv[1], "adapter_model.safetensors")).read() == "per-expert"
out = sys.argv[sys.argv.index("--outfile") + 1]
open(out, "wb").write(b"GGUF")
"""


def test_expert_adapter_reaches_the_converter_split_per_expert(tmp_path):
    def per_expert(model, adapter_dir, out_dir):
        os.makedirs(out_dir)
        pathlib.Path(out_dir, "adapter_model.safetensors").write_text("per-expert")
        return out_dir

    out_dir = tmp_path / "export"
    save = _writer(tmp_path, _CONVERTER_CHECKS_PER_EXPERT_INPUT, per_expert = per_expert)
    gguf = save(_Peft(_EXPERTS), None, str(out_dir), outtype = "q8_0")
    assert pathlib.Path(gguf).read_bytes() == b"GGUF"
    assert (out_dir / "adapter_model.safetensors").read_bytes() == b"x" * 1024


_CONVERTER_KILLED_MIDWAY = """
import sys
out = sys.argv[sys.argv.index("--outfile") + 1]
open(out, "wb").write(b"GG")
sys.exit(-9)
"""


def test_a_failed_reexport_keeps_the_prior_lora_gguf(tmp_path):
    out_dir = tmp_path / "export"
    out_dir.mkdir()
    prior = out_dir / "Inkling-2-Mini-lora-q8_0.gguf"
    prior.write_bytes(b"GGUF prior export")
    save = _writer(tmp_path, _CONVERTER_KILLED_MIDWAY)
    with pytest.raises(RuntimeError):
        save(_Peft(), None, str(out_dir), outtype = "q8_0")
    assert prior.read_bytes() == b"GGUF prior export"
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "Inkling-2-Mini-lora-q8_0.gguf",
        "adapter_config.json",
        "adapter_model.safetensors",
    ]


def test_other_failures_name_the_converters_error():
    namespace = {}
    nodes = _load({"_lora_gguf_conversion_error"})
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    error = namespace["_lora_gguf_conversion_error"]
    plain = error(1, "KeyError: 'lm_head'", [])
    assert type(plain) is RuntimeError and "KeyError: 'lm_head'" in str(plain)
    other = error(1, "KeyError: 'lm_head'", _EXPERTS)
    assert type(other) is RuntimeError
    silent = error(2, "", [])
    assert "See the output above" in str(silent)


def test_converter_error_line_is_the_last_exception_line():
    namespace = {"re": re}
    exec(compile(ast.Module(_load({"_converter_error_line"}), []), str(_SAVE), "exec"), namespace)
    line = namespace["_converter_error_line"]
    assert line(["INFO: start", "Traceback (most recent call last):", _UNMAPPED]) == _UNMAPPED
    assert line(["INFO: nothing went wrong"]) == ""
    assert (
        line(["Traceback (most recent call last):", "NotImplementedError"]) == "NotImplementedError"
    )
    # Unsupported architectures and adapter layouts exit 1 through logger.error, with no traceback.
    logged = [
        "INFO:lora-to-gguf:Loading base model: base",
        "ERROR:lora-to-gguf:Model Foo is not supported",
    ]
    assert line(logged) == "Model Foo is not supported"
    assert line(logged + ["Traceback (most recent call last):", _UNMAPPED]) == _UNMAPPED


def test_requantizing_a_packed_merge_tells_the_user_the_lora_may_be_rounded_away(monkeypatch):
    # A Q4_K_M export of a LoRA trained on packed Q4_K_M weights answered like the untrained model, silently.
    tree = [
        n
        for n in _TREE.body
        if getattr(n, "name", None) == "_packed_gguf_requant_note"
        or (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", None) == "_COARSE_GGUF_QUANT" for t in n.targets)
        )
    ]
    namespace = {"re": re}
    exec(compile(ast.Module(tree, []), str(_SAVE), "exec"), namespace)
    note = namespace["_packed_gguf_requant_note"]
    import types

    packed = types.ModuleType("unsloth.models.gguf_packed")
    packed.is_gguf_packed_model = lambda model: getattr(model, "packed", False)
    monkeypatch.setitem(sys.modules, "unsloth.models.gguf_packed", packed)
    model = _Peft()
    model.modules = lambda: []
    assert note(model, ["q4_k_m"]) is None  # not a packed base
    model.packed = True
    for method in ("q4_k_m", "ud-q3_k_xl", "iq4_xs", "iq1_s", "q5_k_m", "quantized", "q2_k"):
        assert method in note(model, [method, "q8_0"])
    for method in ("q8_0", "q6_k", "bf16", "f16", "fast_quantized", "not_quantized"):
        assert note(model, [method]) is None, method
    # Through the 16-bit copy, Q6_K and Q8_0 lose it when the adapted weights already have that type.
    layer = SimpleNamespace(base_layer = SimpleNamespace(ggml_type = 8))
    model.modules = lambda: [layer]
    assert note(model, ["q6_k"]) is None
    text = note(model, ["q8_0"])
    assert "q8_0" in text and '"q8_0"' not in text
    layer.base_layer.ggml_type = 14
    assert note(model, ["q8_0"]) is None
    assert '"q8_0" or "bf16"' in note(model, ["q6_k"])
    # Written in the base's own types, Q6_K and Q8_0 lose it too, so neither is recommended there.
    for method in ("q8_0", "q6_k", "q4_k_m"):
        text = note(model, [method], same_types = True)
        assert method in text and "--lora" in text and 'quantization_method = "bf16"' in text
        assert '"q8_0"' not in text
    for method in ("bf16", "f16"):
        assert note(model, [method], same_types = True) is None, method


def test_unprocessed_experts_is_the_same_named_refusal():
    # The Qwen MoE converters raise this instead of "Can not map tensor", listing every layer's tensors.
    namespace = {"re": re}
    nodes = _load({"_lora_gguf_conversion_error"})
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    names = [f"model.layers.{i}.mlp.experts.base_layer.weight" for i in range(40)]
    error = namespace["_lora_gguf_conversion_error"](
        1, f"ValueError: Unprocessed experts: {names}", _EXPERTS
    )
    assert isinstance(error, NotImplementedError)
    assert "target_modules" in str(error) and len(str(error)) < 900


_CONVERTER_WRITES_A_LORA_GGUF = """
import sys
import numpy as np
import gguf
out = sys.argv[sys.argv.index("--outfile") + 1]
writer = gguf.GGUFWriter(out, arch = "qwen3")
writer.add_type(gguf.GGUFType.ADAPTER)
writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 16.0)
writer.add_uint32("general.base_model.count", 1)
writer.add_string("general.base_model.0.repo_url", "https://huggingface.co//home/someone/q3")
writer.add_tensor("blk.0.attn_q.weight.lora_a", np.ones((4, 8), dtype = np.float16))
writer.add_tensor("blk.0.attn_q.weight.lora_b", np.ones((8, 4), dtype = np.float16))
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
"""


@pytest.mark.parametrize("packed", [False, True])
def test_a_lora_trained_on_a_packed_gguf_names_that_gguf(tmp_path, capsys, packed):
    gguf = pytest.importorskip("gguf")

    class _PackedPeft(_Peft):
        def __init__(self):
            super().__init__()
            self._base = SimpleNamespace()
            if packed:
                self._base._unsloth_gguf_base = {
                    "file": "Qwen3-0.6B-Q4_K_M.gguf",
                    "size": 3,
                    "sha256": "b" * 64,
                }

        def get_base_model(self):
            return self._base

    save = _writer(tmp_path, _CONVERTER_WRITES_A_LORA_GGUF, base = "unsloth/Qwen3-0.6B-GGUF")
    save.__globals__["__package__"] = (
        "unsloth"  # the stamp is imported from unsloth.models.gguf_packed
    )
    path = save(_PackedPeft(), None, str(tmp_path / "export"))
    reader = gguf.GGUFReader(path)
    fields = {
        k: bytes(f.parts[f.data[0]]).decode()
        if int(f.types[0]) == 8
        else f.parts[f.data[0]].tolist()[0]
        for k, f in reader.fields.items()
        if k.startswith(("general.base_model", "adapter.unsloth"))
    }
    assert [t.name for t in reader.tensors] == [
        "blk.0.attn_q.weight.lora_a",
        "blk.0.attn_q.weight.lora_b",
    ]
    out = capsys.readouterr().out
    if not packed:
        assert "adapter.unsloth.base_gguf" not in fields
        assert "trained on the packed weights" not in out
        return
    assert fields == {
        "general.base_model.count": 1,
        "general.base_model.0.name": "Qwen3-0.6B-Q4_K_M",
        "general.base_model.0.repo_url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF",
        "adapter.unsloth.base_gguf": "Qwen3-0.6B-Q4_K_M.gguf",
        "adapter.unsloth.base_gguf.size": 3,
        "adapter.unsloth.base_gguf.sha256": "b" * 64,
        "adapter.unsloth.base_gguf.repo": "unsloth/Qwen3-0.6B-GGUF",
    }
    assert "trained on the packed weights of Qwen3-0.6B-Q4_K_M.gguf" in out


def test_only_models_whose_converter_splits_kv_b_proj_get_it_split():
    nodes = _load({"_is_split_kv_b_config"})
    namespace = {}
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    split = namespace["_is_split_kv_b_config"]

    def config(model_type):
        text = SimpleNamespace(
            model_type = model_type, kv_lora_rank = 16, qk_nope_head_dim = 24, v_head_dim = 16
        )
        return SimpleNamespace(model_type = "wrapper", get_text_config = lambda: text)

    for name in (
        "glm5_next_text",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "kimi_k2",
        "youtu",
        "glm4_moe_lite",
        "glm_moe_dsa",
        "kimi_linear",
    ):
        assert split(config(name)), name
    assert not split(config("minicpm3"))


_CONVERTER_TOO_OLD = """
import sys
print("INFO:lora-to-gguf:Loading base model: base")
print("ERROR:lora-to-gguf:Model BrandNewForCausalLM is not supported")
sys.exit(1)
"""


def _old_install_and_new_model(
    tmp_path,
    monkeypatch,
    newer,
    config = None,
):
    zoo = ModuleType("unsloth_zoo.llama_cpp")
    if newer is not None:
        zoo._newer_converter_for = newer
    monkeypatch.setitem(sys.modules, "unsloth_zoo", ModuleType("unsloth_zoo"))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.llama_cpp", zoo)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps(config or {"architectures": ["BrandNewForCausalLM"]}), encoding = "utf-8"
    )
    return _writer(tmp_path, _CONVERTER_TOO_OLD, base = str(base))


_NESTED = {
    "architectures": ["KnownWrapper"],
    "text_config": {"architectures": ["BrandNewForCausalLM"]},
}


@pytest.mark.parametrize("config", [None, _NESTED], ids = ["top-level", "text_config"])
def test_an_install_older_than_the_base_model_uses_the_newer_converter(
    tmp_path, monkeypatch, config
):
    stage = tmp_path / "cache" / "b9999"
    stage.mkdir(parents = True)
    (stage / "convert_lora_to_gguf.py").write_text(_CONVERTER_FUTURE, encoding = "utf-8")
    asked = []

    def newer(architecture, converter_location):
        asked.append((architecture, converter_location))
        return str(stage / "unsloth_convert_hf_to_gguf.py"), {architecture}, set()

    save = _old_install_and_new_model(tmp_path, monkeypatch, newer, config)
    out = save(_Peft(), None, str(tmp_path / "out"))
    assert os.path.getsize(out) > 0
    installed = tmp_path / "llama.cpp"
    assert asked == [("BrandNewForCausalLM", str(installed / "convert_hf_to_gguf.py"))]
    assert os.listdir(installed) == ["convert_lora_to_gguf.py"]
    assert (installed / "convert_lora_to_gguf.py").read_text(encoding = "utf-8") == _CONVERTER_TOO_OLD


@pytest.mark.parametrize(
    "newer", [None, lambda *a: None], ids = ["older-unsloth_zoo", "pinned-or-offline"]
)
def test_without_a_newer_converter_the_error_names_the_model(tmp_path, monkeypatch, newer):
    save = _old_install_and_new_model(tmp_path, monkeypatch, newer)
    with pytest.raises(RuntimeError, match = "Model BrandNewForCausalLM is not supported"):
        save(_Peft(), None, str(tmp_path / "out"))
