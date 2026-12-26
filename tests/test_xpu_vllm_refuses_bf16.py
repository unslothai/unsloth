# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import builtins
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"


def _vllm_gate(name):
    tree = ast.parse((MODELS / name).read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "xpu_vllm_refuses_bf16()" in ast.unparse(node.test):
            return compile(ast.Module(body = [node], type_ignores = []), name, "exec")
    raise AssertionError(f"vLLM bf16 gate not found in {name}")


def _resolve(
    name,
    device_type,
    dtype,
    fast_inference,
    refuses,
    vllm_available = True,
    env = None,
):
    namespace = {
        "torch": torch,
        "dtype": dtype,
        "DEVICE_TYPE": device_type,
        "fast_inference": fast_inference,
        "num_labels": None,
        "_vllm_will_load_weights": lambda fi, nl: bool(fi) and nl is None and vllm_available,
        "is_vLLM_available": lambda: vllm_available,
        "xpu_vllm_refuses_bf16": lambda: refuses,
        "logger": types.SimpleNamespace(warning_once = lambda *a, **k: None),
        "os": types.SimpleNamespace(environ = dict(env or {})),
    }
    exec(_vllm_gate(name), namespace)
    return namespace["dtype"]


@pytest.mark.parametrize("name", ["llama.py", "vision.py"])
def test_refused_bf16_becomes_fp16_only_for_a_vllm_load_on_xpu(name):
    assert _resolve(name, "xpu", torch.bfloat16, True, refuses = True) is torch.float16
    assert _resolve(name, "xpu", torch.bfloat16, True, refuses = False) is torch.bfloat16
    assert _resolve(name, "xpu", torch.bfloat16, False, refuses = True) is torch.bfloat16
    assert (
        _resolve(name, "xpu", torch.bfloat16, True, refuses = True, vllm_available = False)
        is torch.bfloat16
    )
    assert _resolve(name, "cuda", torch.bfloat16, True, refuses = True) is torch.bfloat16
    assert _resolve(name, "xpu", torch.float16, True, refuses = True) is torch.float16
    assert _resolve(name, "xpu", torch.float32, True, refuses = True) is torch.float32


def test_a_stale_forced_float32_env_does_not_fail_a_language_model_load():
    # An earlier FastModel load can leave UNSLOTH_FORCE_FLOAT32=1.
    assert (
        _resolve(
            "llama.py",
            "xpu",
            torch.bfloat16,
            True,
            refuses = True,
            env = {"UNSLOTH_FORCE_FLOAT32": "1"},
        )
        is torch.float16
    )


@pytest.mark.parametrize("name", ["vision.py"])
def test_a_forced_float32_model_refuses_to_load_in_fp16(name):
    # float16 gives these families NaN gradients.
    with pytest.raises(RuntimeError, match = "fast_inference = False"):
        _resolve(
            name, "xpu", torch.bfloat16, True, refuses = True, env = {"UNSLOTH_FORCE_FLOAT32": "1"}
        )
    assert (
        _resolve(
            name, "xpu", torch.bfloat16, True, refuses = False, env = {"UNSLOTH_FORCE_FLOAT32": "1"}
        )
        is torch.bfloat16
    )


def test_helper_follows_the_zoo_check(monkeypatch):
    from unsloth import device_type as dt

    zoo = pytest.importorskip("unsloth_zoo.device_type")
    monkeypatch.setattr(dt, "DEVICE_TYPE", "xpu")
    monkeypatch.setattr(zoo, "_xpu_vllm_refuses_bf16", lambda: True, raising = False)
    assert dt.xpu_vllm_refuses_bf16() is True
    monkeypatch.setattr(zoo, "_xpu_vllm_refuses_bf16", lambda: False, raising = False)
    assert dt.xpu_vllm_refuses_bf16() is False

    def _boom():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(zoo, "_xpu_vllm_refuses_bf16", _boom, raising = False)
    assert dt.xpu_vllm_refuses_bf16() is False
    monkeypatch.delattr(zoo, "_xpu_vllm_refuses_bf16", raising = False)
    assert dt.xpu_vllm_refuses_bf16() is False
    monkeypatch.setattr(zoo, "_xpu_vllm_refuses_bf16", lambda: True, raising = False)
    monkeypatch.setattr(dt, "DEVICE_TYPE", "cuda")
    assert dt.xpu_vllm_refuses_bf16() is False


def _loader_family_gate():
    tree = ast.parse((MODELS / "loader.py").read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if isinstance(stmt, ast.For) and ast.unparse(stmt.iter) == "FORCE_FLOAT32":
                for j in range(i + 1, len(body)):
                    if isinstance(body[j], ast.If) and "xpu_vllm_refuses_bf16()" in ast.unparse(
                        body[j].test
                    ):
                        return ast.Module(body = body[i : j + 1], type_ignores = [])
    raise AssertionError("FORCE_FLOAT32 family gate not found in loader.py")


def _loader_refusal_env_snapshot():
    tree = ast.parse((MODELS / "loader.py").read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == [
            "_refusal_env"
        ]:
            return ast.Module(body = [node], type_ignores = [])
    raise AssertionError("_refusal_env snapshot not found in loader.py")


def _refuse_int8_training_in_float32():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_xpu_gate_float8_training", MODELS / "float8_training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.refuse_int8_training_in_float32


def _free_names(module):
    loaded, bound = set(), set()
    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
    return loaded - bound


def _load_family(
    arch,
    dtype,
    supports_bf16,
    refuses,
    device_type = "xpu",
    fast_inference = True,
    float8_training = None,
    env = None,
):
    env = {} if env is None else env
    namespace = {
        "torch": torch,
        "os": types.SimpleNamespace(environ = env),
        "dtype": dtype,
        "model_type_arch": arch,
        "model_types_all": arch + ",",
        "FORCE_FLOAT32": ["gemma3,", "qwen3_5"],
        "SUPPORTS_BFLOAT16": supports_bf16,
        "do_forced_float32": False,
        "fast_inference": fast_inference,
        "DEVICE_TYPE": device_type,
        "is_vLLM_available": lambda: True,
        "xpu_vllm_refuses_bf16": lambda: refuses,
        # An explicit float32 16-bit load skips forced float32; these loads are not float32.
        "user_float32": dtype == torch.float32,
        "load_in_4bit": False,
        "load_in_8bit": False,
        "quantization_config": None,
        "float8_training": float8_training,
        "refuse_int8_training_in_float32": _refuse_int8_training_in_float32(),
    }
    module = _loader_family_gate()
    if "_refusal_env" in _free_names(module):
        exec(compile(_loader_refusal_env_snapshot(), "loader.py", "exec"), namespace)
    missing = sorted(_free_names(module) - set(namespace) - set(dir(builtins)))
    assert not missing, (
        f"loader.py's FORCE_FLOAT32 gate now reads {missing}, which this harness does not define; add them "
        "to the namespace in _load_family so the gate runs instead of raising NameError"
    )
    exec(compile(module, "loader.py", "exec"), namespace)
    return namespace["dtype"], env.get("UNSLOTH_FORCE_FLOAT32")


@pytest.mark.parametrize(
    "dtype,supports_bf16",
    [(torch.bfloat16, False), (torch.bfloat16, True), (None, True)],
    ids = ["explicit-bf16-emulated", "explicit-bf16-native", "auto-native"],
)
def test_a_fp16_unsafe_family_refuses_vllm_fp16_when_bf16_is_not_forced(dtype, supports_bf16):
    # These loads skip forced float32; FastBaseModel's gate alone would drop Gemma 3 to fp16.
    with pytest.raises(RuntimeError, match = "fast_inference = False"):
        _load_family("gemma3", dtype, supports_bf16, refuses = True)
    assert _load_family("gemma3", dtype, supports_bf16, refuses = False)[0] is dtype
    assert _load_family("gemma3", dtype, supports_bf16, True, fast_inference = False)[0] is dtype
    assert _load_family("gemma3", dtype, supports_bf16, True, device_type = "cuda")[0] is dtype
    assert _load_family("llama", dtype, supports_bf16, refuses = True)[0] is dtype


def test_forced_float32_family_is_left_to_the_fast_base_model_gate():
    assert _load_family("gemma3", torch.float16, True, refuses = True) == (torch.bfloat16, "1")
    assert _load_family("qwen3_5", None, False, refuses = True) == (torch.bfloat16, "1")


def test_int8_training_of_a_forced_float32_family_is_refused_without_bfloat16():
    # The real int8 refusal runs here; a no-op stand-in would fail this.
    env = {"UNSLOTH_MODEL_NAME": "earlier_load"}
    with pytest.raises(ValueError, match = "float8_training = 'int8'"):
        _load_family(
            "gemma3", None, False, refuses = False, float8_training = "int8_rotated_full", env = env
        )
    # The refusal fires after float32 is forced and must leave no family state.
    assert env == {"UNSLOTH_MODEL_NAME": "earlier_load"}
    _load_family("gemma3", None, True, refuses = False, float8_training = "int8_rotated_full")
