# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import re
from pathlib import Path

import pytest

LOADER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "loader.py"
MINIMUM = LOADER.with_name("_transformers_minimum.py")
_NAMES = {
    "_MIN_TRANSFORMERS_FOR_MODEL_TYPE",
    "_transformers_model_types",
    "_raise_if_transformers_too_old",
    "raise_if_transformers_too_old_in_chain",
    "_MODEL_TYPE_IN_ERROR",
    "_transformers_release_below",
    "transformers_minimum_error",
}


def _load_helper(registered = (), version = "5.18.0"):
    """The real helper compiled from its source, without importing unsloth (pulls in torch)."""
    tree = ast.parse(MINIMUM.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in _NAMES)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in _NAMES for t in n.targets)
        )
    ]
    assert len(nodes) == 7
    ns = {"re": re, "transformers_version": version}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(MINIMUM), "exec"), ns)
    ns["_transformers_model_types"] = lambda: frozenset(registered)
    return ns["_raise_if_transformers_too_old"]


def _load_chain_helper():
    return _load_helper().__globals__["raise_if_transformers_too_old_in_chain"]


def _unrecognized(model_type):
    # transformers' AutoConfig wording (4.57 through 5.26).
    return (
        f"The checkpoint you are trying to load has model type `{model_type}` but Transformers "
        "does not recognize this architecture."
    )


@pytest.mark.parametrize(
    "model_type, name, minimum",
    [
        ("qwen4_moe", "Qwen4", "5.26.0"),
        ("qwen4", "Qwen4", "5.26.0"),
        ("qwen4_moe_text", "Qwen4", "5.26.0"),
        ("qwen3_5", "Qwen3.5", "5.2.0"),
        ("qwen3_5_moe", "Qwen3.5", "5.2.0"),
        ("qwen3_5_vision", "Qwen3.5 vision", "5.6.0"),
        ("qwen3_5_moe_vision", "Qwen3.5 vision", "5.6.0"),
        ("inkling2", "Inkling 2", "5.24.0"),
        ("inkling2_text", "Inkling 2", "5.24.0"),
        ("inkling2_loop", "Inkling 2", "5.24.0"),
        ("inkling2_loop_text", "Inkling 2", "5.24.0"),
    ],
)
def test_names_minimum_version(model_type, name, minimum):
    with pytest.raises(ImportError) as info:
        _load_helper(version = "5.1.0")(_unrecognized(model_type))
    message = str(info.value)
    assert f"5.1.0 does not support {name}." in message
    assert f"The minimum required version is {minimum}." in message
    assert f'"transformers>={minimum}"' in message
    # transformers 5.23.0 onwards requires Python >= 3.11.
    assert ("Python 3.11 or newer" in message) == (minimum in ("5.24.0", "5.26.0"))


@pytest.mark.parametrize(
    "model_type", ["inkling2_lop", "qwen3_5_moee", "qwen3_5x", "qwen4_moe_txt"]
)
def test_misspelled_type_falls_through(model_type):
    _load_helper()(_unrecognized(model_type))


@pytest.mark.parametrize("model_type", ["inkling2", "qwen4"])
def test_release_at_the_minimum_falls_through(model_type):
    # A released transformers at or above the minimum lacking the type: not a version issue.
    _load_helper(version = "5.30.0")(_unrecognized(model_type))
    with pytest.raises(ImportError):  # a dev build may predate the type
        _load_helper(version = "5.30.0.dev0")(_unrecognized(model_type))


@pytest.mark.parametrize(
    "model_type", ["qwen4_exp", "qwen4_exp_text", "qwen3_moe", "llama", "inkling_text"]
)
def test_other_model_types_fall_through(model_type):
    _load_helper()(_unrecognized(model_type))


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop", "qwen4_moe"])
def test_registered_type_falls_through(model_type):
    # transformers >= 5.24 registers Inkling 2 but its GGUF loader still refuses the architecture.
    gguf = f"GGUF model with architecture {model_type} is not supported yet."
    _load_helper(registered = {model_type})(gguf)
    _load_helper(registered = {model_type})(_unrecognized(model_type))


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
def test_gguf_refusal_names_the_minimum(model_type):
    with pytest.raises(ImportError, match = r'"transformers>=5\.24\.0"'):
        _load_helper()(f"GGUF model with architecture {model_type} is not supported yet.")


@pytest.mark.parametrize(
    "message",
    [
        # A path naming the type is not transformers refusing it.
        "Can't load the configuration of './architecture/inkling2'. config.json is not valid JSON.",
        "Unsloth: `unsloth/qwen4-architecture-test` failed to load.",
    ],
)
def test_type_outside_the_refusal_falls_through(message):
    _load_helper()(message)


def test_error_is_a_picklable_marked_import_error():
    import pickle

    with pytest.raises(ImportError) as info:
        _load_helper()(_unrecognized("inkling2_loop"))
    # A process pool unpickles it in the parent: a builtin type, the marker kept.
    assert type(info.value) is ImportError
    again = pickle.loads(pickle.dumps(info.value))
    assert again._unsloth_transformers_minimum and str(again) == str(info.value)


def test_chain_names_the_minimum_once():
    check = _load_chain_helper()
    # A wrapper (e.g. a saved adapter's base probe) re-raises transformers' refusal under its own message.
    try:
        try:
            raise ValueError(_unrecognized("inkling2_loop"))
        except ValueError as refusal:
            raise ValueError("Unsloth: the adapter's base could not be loaded.") from refusal
    except ValueError as error:
        with pytest.raises(ImportError, match = r'"transformers>=5\.24\.0"') as info:
            check(error)
    with pytest.raises(ImportError) as again:  # already named: re-raised as is, never rewritten
        check(info.value)
    assert again.value is info.value
    check(ValueError("unrelated"))


def test_chain_stops_at_the_callers_error():
    check = _load_chain_helper()
    try:
        raise ValueError(_unrecognized("inkling2_loop"))
    except ValueError as handled:
        # A later load fails on its own (e.g. missing weights) while the caller still handles that refusal.
        try:
            raise OSError("no weights")
        except OSError as error:
            check(error, handled)


def test_registry_probe_reads_transformers():
    ns = {}
    tree = ast.parse(MINIMUM.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_transformers_model_types"
    )
    exec(compile(ast.Module(body = [node], type_ignores = []), str(MINIMUM), "exec"), ns)
    assert "llama" in ns["_transformers_model_types"]()


def test_both_loaders_call_helper_before_generic_error():
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))

    def calls(function, name):
        return [
            n
            for n in ast.walk(function)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
        ]

    for cls in ("FastLanguageModel", "FastModel"):
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        method = next(
            n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained"
        )
        assert len(calls(method, "_probe_checkpoint_configs")) == 1, cls
    probe = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_probe_checkpoint_configs"
    )
    named = calls(probe, "_raise_if_transformers_too_old")
    generic = calls(probe, "_unsupported_architecture_message")
    assert len(named) == 1 and named[0].lineno < min(n.lineno for n in generic)


_CPU_PROBE = r"""
import json, sys
import unsloth
from unsloth import _cpu_init

# A release below the Inkling 2 minimum, whatever is installed.
_cpu_init._load_by_file(
    "_cpu_transformers_minimum", "models", "_transformers_minimum.py"
).transformers_version = "5.18.0"


class _FakeCPUModel:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        raise ValueError(
            "The checkpoint you are trying to load has model type `inkling2_loop` but Transformers "
            "does not recognize this architecture."
        )


_cpu_init.FastCPUModel = _FakeCPUModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

errors = {}
for registered in (False, True):
    if registered:
        CONFIG_MAPPING_NAMES["inkling2_loop"] = "Inkling2LoopConfig"
    else:
        CONFIG_MAPPING_NAMES.pop("inkling2_loop", None)
    try:
        _cpu_init.FastLanguageModel.from_pretrained("unsloth/Inkling-2-Mini")
        errors[str(registered)] = None
    except Exception as e:
        errors[str(registered)] = [type(e).__name__, str(e), isinstance(e, ImportError)]
# The named-minimum path alone; the GGUF case below goes through the CPU loader's GGUF helpers.
gpu_stack = "unsloth.models.loader" in sys.modules
class _FakeMissingWeights:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        raise OSError("no weights")


_cpu_init.FastCPUModel = _FakeMissingWeights
try:
    raise ValueError(
        "The checkpoint you are trying to load has model type `inkling2_loop` but Transformers "
        "does not recognize this architecture."
    )
except ValueError:
    try:  # the caller is still handling an Inkling 2 refusal: this load's own error stays
        _cpu_init.FastLanguageModel.from_pretrained("unsloth/Llama-3.2-1B")
        errors["in_flight"] = None
    except Exception as e:
        errors["in_flight"] = [type(e).__name__, str(e)]

calls = []


class _FakeGGUFModel:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        calls.append(kwargs.get("gguf_packed"))
        raise ValueError("GGUF model with architecture inkling2_loop is not supported yet.")


_cpu_init.FastCPUModel = _FakeGGUFModel
CONFIG_MAPPING_NAMES.pop("inkling2_loop", None)
import importlib.util

try:
    if importlib.util.find_spec("gguf") is None:
        raise ModuleNotFoundError("gguf")
    _cpu_init.FastLanguageModel.from_pretrained(sys.argv[1], gguf_file = "m.gguf")
    errors["gguf"] = None
except Exception as e:
    errors["gguf"] = [type(e).__name__, str(e), isinstance(e, ImportError)]
errors["gguf_calls"] = len(calls)
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "file": unsloth.__file__, "errors": errors,
                             "gpu_stack": gpu_stack}))
"""


def test_cpu_loader_names_the_minimum(tmp_path):
    import json
    import os
    import subprocess
    import sys

    root = LOADER.parents[2]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _CPU_PROBE, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 600,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    if probe is None:
        if "No module named 'unsloth_zoo.cpu" in out.stderr:
            pytest.skip("installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    if probe["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({probe['device_type']})")
    assert Path(probe["file"]).resolve().is_relative_to(root), probe["file"]
    unregistered, registered = probe["errors"]["False"], probe["errors"]["True"]
    assert unregistered[2], unregistered  # an ImportError, as on the GPU loaders
    assert "does not support Inkling 2" in unregistered[1]
    assert '"transformers>=5.24.0"' in unregistered[1]
    assert registered[0] == "ValueError"  # registered: not a version issue
    assert probe["errors"]["in_flight"] == ["OSError", "no weights"], probe["errors"]["in_flight"]
    gguf = probe["errors"]["gguf"]
    if gguf[0] != "ModuleNotFoundError":  # needs the gguf package
        assert gguf[2] and '"transformers>=5.24.0"' in gguf[1], gguf
        assert (
            probe["errors"]["gguf_calls"] == 1
        )  # named before the packed retry, not after a second load
    assert not probe["gpu_stack"]  # the CPU backend never imports the GPU loaders
