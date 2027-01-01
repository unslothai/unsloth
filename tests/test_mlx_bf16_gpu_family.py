# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import inspect
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

INIT = Path(__file__).resolve().parents[1] / "unsloth" / "__init__.py"

CASES = [
    pytest.param({"device_name": "Apple M1 Max", "architecture": "applegpu_g13s"}, False, id = "m1"),
    pytest.param({"device_name": "Apple M2", "architecture": "applegpu_g14g"}, False, id = "m2"),
    pytest.param({"device_name": "Apple M3 Pro", "architecture": "applegpu_g15s"}, True, id = "m3"),
    pytest.param({"device_name": "Apple M4", "architecture": "applegpu_g16g"}, True, id = "m4"),
    pytest.param({"device_name": "Apple M5", "architecture": "applegpu_g17g"}, True, id = "m5"),
    pytest.param(
        {"device_name": "Apple Paravirtual device", "architecture": "applegpu_g14s"},
        False,
        id = "vm-on-m2",
    ),
    pytest.param(
        {"device_name": "Apple Paravirtual device", "architecture": "applegpu_g16s"},
        True,
        id = "vm-on-m4",
    ),
    pytest.param({"device_name": "Apple M1"}, False, id = "name-only-m1"),
    pytest.param({"device_name": "Apple M2 Ultra", "architecture": ""}, False, id = "name-only-m2"),
    pytest.param({"device_name": "Apple M3"}, True, id = "name-only-m3"),
    pytest.param({"device_name": "Apple Paravirtual device"}, True, id = "name-only-vm"),
    pytest.param({}, True, id = "empty"),
    pytest.param(
        {"device_name": "Apple M2", "architecture": "applegpu_g16g"}, True, id = "family-wins"
    ),
    # MLX's device.cpp always reads a class letter after the two family digits; without one, fall back.
    pytest.param(
        {"device_name": "Apple M3", "architecture": "applegpu_g13"},
        True,
        id = "no-class-letter-uses-name",
    ),
]


def _function(name, **namespace):
    tree = ast.parse(INIT.read_text(encoding = "utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body = [node], type_ignores = []), str(INIT), "exec"), namespace)
    return namespace[name]


def _is_bfloat16_supported():
    return _function("is_bfloat16_supported")


def _install_mlx(
    monkeypatch,
    info,
    top_level = True,
    default_device = "gpu",
):
    core = types.ModuleType("mlx.core")
    core.gpu = "gpu"
    core.metal = types.SimpleNamespace(device_info = lambda: dict(info))

    def device_info(device = default_device):
        return dict(info) if device == core.gpu else {"architecture": "arm64", "device_name": "CPU"}

    if top_level:
        core.device_info = device_info
    mlx = types.ModuleType("mlx")
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)


@pytest.mark.parametrize("default_device", ["gpu", "cpu"])
@pytest.mark.parametrize("info,expected", CASES)
def test_bf16_from_gpu_family_then_name(monkeypatch, info, expected, default_device):
    _install_mlx(monkeypatch, info, default_device = default_device)
    assert _is_bfloat16_supported()() is expected


def test_old_mlx_without_top_level_device_info(monkeypatch):
    _install_mlx(monkeypatch, {"device_name": "Apple M1", "architecture": "applegpu_g13g"}, False)
    assert _is_bfloat16_supported()() is False


def test_probe_failure_keeps_true(monkeypatch):
    core = types.ModuleType("mlx.core")

    core.gpu = "gpu"

    def boom(_device):
        raise RuntimeError("no Metal")

    core.device_info = boom
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    assert _is_bfloat16_supported()() is True


def test_memory_stats_describe_the_gpu(monkeypatch):
    _install_mlx(monkeypatch, {"device_name": "Apple M4", "memory_size": 64}, default_device = "cpu")
    stats = _function(
        "get_gpu_memory_stats",
        _UnslothDeviceStats = lambda name, total: (name, total),
        _bytes_to_gb = float,
        _mlx_peak_memory_bytes = lambda: 8,
    )
    assert stats() == (("Apple M4", 64), 8.0, 64.0)


def test_real_mlx_describes_the_gpu_while_another_thread_runs_on_the_cpu():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs a Metal GPU")
    bf16 = _is_bfloat16_supported()
    stats = _function(
        "get_gpu_memory_stats",
        _UnslothDeviceStats = lambda name, total: (name, total),
        _bytes_to_gb = float,
        _mlx_peak_memory_bytes = lambda: 0,
    )
    with ThreadPoolExecutor(1) as other:
        read = lambda: other.submit(lambda: (bf16(), stats())).result()
        want = read()
        assert want[1][0][1] > 0
        with mx.stream(mx.cpu):
            # The default device is one per process: a bare call on the other thread describes the CPU.
            assert "memory_size" not in other.submit(mx.device_info).result()
            assert read() == want


@pytest.mark.parametrize("info,_expected", CASES)
def test_matches_zoo_answer(monkeypatch, info, _expected):
    zoo_dt = pytest.importorskip("unsloth_zoo.device_type")
    if not hasattr(zoo_dt, "_apple_bf16_supported"):
        pytest.skip("installed unsloth_zoo predates _apple_bf16_supported")
    _install_mlx(monkeypatch, info)
    assert _is_bfloat16_supported()() is zoo_dt._apple_bf16_supported()


def _mlx_from_pretrained(
    bf16,
    monkeypatch,
    vllm_utils = None,
):
    tree = ast.parse(INIT.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_mlx_from_pretrained"
    )
    calls = []

    # zoo's FastMLXModel.from_pretrained positional order.
    def signature(
        model_name = None,
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        load_in_fp8 = False,
        load_in_mxfp4 = False,
        load_in_nvfp4 = False,
        full_finetuning = False,
        token = None,
        trust_remote_code = False,
        text_only = None,
        patch_mode = "patched",
        revision = None,
        random_state = 3407,
        **kwargs,
    ):
        pass

    def from_pretrained(*a, **k):
        calls.append((a, k))
        return types.SimpleNamespace(), "tokenizer"

    from_pretrained.__signature__ = inspect.signature(signature)

    if vllm_utils is None:
        vllm_utils = types.SimpleNamespace(use_vllm = lambda fast_inference: False)
    zoo_mlx = types.ModuleType("unsloth_zoo.mlx")
    if vllm_utils is not False:  # False: a zoo build without vllm_utils
        zoo_mlx.vllm_utils = vllm_utils
    monkeypatch.setitem(sys.modules, "unsloth_zoo", types.ModuleType("unsloth_zoo"))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx", zoo_mlx)
    # Load its submodules under their package name without importing the package.
    for name in ("_gguf_load", "_chat_template_repairs"):
        spec = importlib.util.spec_from_file_location(f"unsloth.{name}", INIT.parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, spec.name, module)
    namespace = {
        "__name__": "unsloth",
        "__package__": "unsloth",
        "is_bfloat16_supported": lambda: bf16,
        "_inspect": inspect,
        "_types": types,
        "FastMLXModel": types.SimpleNamespace(from_pretrained = from_pretrained),
    }
    exec(compile(ast.Module(body = [node], type_ignores = []), str(INIT), "exec"), namespace)
    return namespace["_mlx_from_pretrained"], calls


@pytest.mark.parametrize(
    "args,kwargs,bf16,expected",
    [
        pytest.param(("m",), {}, True, (("m",), {}), id = "bf16-untouched"),
        pytest.param(("m",), {}, False, (("m",), {"dtype": "float16"}), id = "default-kw"),
        pytest.param(("m",), {"dtype": None}, False, (("m",), {"dtype": "float16"}), id = "none-kw"),
        pytest.param(
            ("m", 2048, None, True), {}, False, (("m", 2048, "float16", True), {}), id = "none-pos"
        ),
        pytest.param(
            ("m",),
            {"dtype": "bfloat16"},
            False,
            (("m",), {"dtype": "bfloat16"}),
            id = "explicit-wins",
        ),
        pytest.param(
            ("m", 2048, "float32"), {}, False, (("m", 2048, "float32"), {}), id = "explicit-pos-wins"
        ),
        # zoo trains a non-bf16 full finetune in float32: leave its default alone there.
        pytest.param(
            ("m",),
            {"full_finetuning": True},
            False,
            (("m",), {"full_finetuning": True}),
            id = "full-ft-kw-untouched",
        ),
        pytest.param(
            ("m", 2048, None, False, False, False, False, False, False, True),
            {},
            False,
            (("m", 2048, None, False, False, False, False, False, False, True), {}),
            id = "full-ft-pos-untouched",
        ),
        pytest.param(
            ("m",),
            {"full_finetuning": False},
            False,
            (("m",), {"full_finetuning": False, "dtype": "float16"}),
            id = "lora-still-float16",
        ),
    ],
)
def test_loader_default_dtype_follows_gpu_family(monkeypatch, args, kwargs, bf16, expected):
    load, calls = _mlx_from_pretrained(bf16, monkeypatch)
    load(*args, **kwargs)
    assert calls == [expected]


def test_fast_inference_starts_vllm_metal_only_when_zoo_picks_it(monkeypatch):
    events = []
    vllm_utils = types.SimpleNamespace(
        use_vllm = lambda fast_inference: events.append(("use", fast_inference)) or fast_inference,
        load_vllm = lambda model, **options: events.append(("load", options)) or "engine",
        attach_vllm_engine = lambda model, engine: events.append(("attach", engine)),
        load_lora = lambda model, *args: (model, args),
    )
    load, calls = _mlx_from_pretrained(True, monkeypatch, vllm_utils)
    model, tokenizer = load(
        "m",
        max_seq_length = 1024,
        fast_inference = True,
        gpu_memory_utilization = 0.3,
        max_lora_rank = 16,
        full_finetuning = True,
    )
    assert calls == [(("m",), {"max_seq_length": 1024, "full_finetuning": True})]
    options = dict(
        max_seq_length = 1024,
        gpu_memory_utilization = 0.3,
        max_lora_rank = 16,
        enable_lora = False,
        seed = 3407,
    )
    assert events == [("use", True), ("load", options), ("attach", "engine")]
    assert model.load_lora("saved") == (model, ("saved",))
    events.clear()
    model, _ = load("m", random_state = 7)
    assert events == [("use", False)] and not hasattr(model, "load_lora")
    load("m", fast_inference = True)
    assert events[-2][1] == dict(
        max_seq_length = 2048,
        gpu_memory_utilization = 0.5,
        max_lora_rank = 64,
        enable_lora = True,
        seed = 3407,
    )
    load, _ = _mlx_from_pretrained(True, monkeypatch, vllm_utils = False)
    model, _ = load("m", fast_inference = True)
    assert not hasattr(model, "load_lora")


def test_a_gguf_request_on_mlx_fails_before_zoo_loads_anything(monkeypatch):
    """#19947: mlx-lm reads safetensors only, so `gguf_file` must be refused."""
    load, calls = _mlx_from_pretrained(True, monkeypatch)
    with pytest.raises(NotImplementedError, match = "cannot load GGUF"):
        load("unsloth/Qwen3-0.6B-GGUF", gguf_file = "Qwen3-0.6B-Q4_K_M.gguf")
    assert calls == []
    load("unsloth/Qwen3-0.6B")
    assert len(calls) == 1
