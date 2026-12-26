# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AMD's ROCm wheels: the CPU embedder's Linear layers run in oneDNN instead of their OpenBLAS (#14313).

The BLAS lookup and torch.version.hip are faked; the oneDNN op itself is real, so this needs a torch with mkldnn.
"""

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not torch.backends.mkldnn.is_available():
    pytest.skip("torch built without oneDNN", allow_module_level = True)

import core.rag.embeddings as embeddings  # noqa: E402


@pytest.fixture
def rocm_windows(monkeypatch):
    monkeypatch.setattr(embeddings, "runtime_capped_openblas_loaded", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.14.0", raising = False)


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(384, 1536), torch.nn.GELU(), torch.nn.Linear(1536, 384, bias = False)
    )


def test_linears_run_in_onednn_with_the_same_vectors(rocm_windows):
    model = _model()
    x = torch.randn(4, 37, 384)
    with torch.inference_mode():
        expected = model(x)

    assert embeddings._route_linears_through_onednn(model) == 2

    assert all(type(m).__name__ == "OneDnnLinear" for m in model if isinstance(m, torch.nn.Linear))
    with torch.inference_mode():
        got = model(x)
    assert torch.allclose(got, expected, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize(
    "platform, hip, mkl, routed",
    [
        ("linux", "7.13.0", False, 2),
        ("linux", "7.1.0", True, 0),
        ("linux", None, False, 0),
        ("darwin", None, False, 0),
        ("win32", "7.14.0", False, 0),
    ],
    ids = ["AMD's wheel", "PyTorch's ROCm wheel", "no ROCm", "Mac", "Windows without the DLL"],
)
def test_linux_takes_onednn_only_for_amds_own_wheel(monkeypatch, platform, hip, mkl, routed):
    monkeypatch.setattr(embeddings, "runtime_capped_openblas_loaded", lambda: False)
    monkeypatch.setattr(embeddings.sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: mkl)

    model = _model()

    assert embeddings._route_linears_through_onednn(model) == routed
    assert (type(model[0]) is torch.nn.Linear) == (routed == 0)


def test_a_cuda_wheel_on_windows_keeps_its_blas(monkeypatch):
    monkeypatch.setattr(embeddings, "runtime_capped_openblas_loaded", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    model = _model()

    assert embeddings._route_linears_through_onednn(model) == 0
    assert type(model[0]) is torch.nn.Linear


def test_non_fp32_layers_are_left_alone(rocm_windows):
    model = _model().to(torch.bfloat16)

    assert embeddings._route_linears_through_onednn(model) == 0
    assert type(model[0]) is torch.nn.Linear


def test_a_probe_mismatch_keeps_the_stock_path(rocm_windows, monkeypatch):
    monkeypatch.setattr(torch, "allclose", lambda *a, **k: False)
    model = _model()

    assert embeddings._route_linears_through_onednn(model) == 0
    assert type(model[0]) is torch.nn.Linear


def test_a_missing_onednn_op_keeps_the_stock_path(rocm_windows, monkeypatch):
    class _NoMkldnn:
        def __getattr__(self, name):
            raise AttributeError(name)

    monkeypatch.setattr(torch.ops, "mkldnn", _NoMkldnn(), raising = False)
    model = _model()

    assert embeddings._route_linears_through_onednn(model) == 0
    assert type(model[0]) is torch.nn.Linear


def test_a_model_without_modules_is_ignored(rocm_windows):
    assert embeddings._route_linears_through_onednn(object()) == 0


def test_every_load_routes_the_model():
    source = (Path(__file__).resolve().parent.parent / "core/rag/embeddings.py").read_text(
        encoding = "utf-8"
    )
    load = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_load"
    )
    called = [
        node.func.id
        for node in ast.walk(load)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "_route_linears_through_onednn" in called
    assert "fit_torch_to_physical_cores" in called


@pytest.mark.parametrize(
    "threads, cores, quota, env, hip, mkl, want",
    [
        (32, 16, None, None, "7.13.0", False, [16]),
        (32, 16, 4, None, "7.13.0", False, [4]),
        (32, 16, 24, None, "7.13.0", False, [16]),
        (32, 16, None, "24", "7.13.0", False, []),
        (4, 16, None, None, "7.13.0", False, []),
        (8, None, None, None, "7.13.0", False, []),
        (32, 16, None, None, "7.1.0", True, []),
        (32, 16, None, None, None, False, []),
    ],
    ids = [
        "hyperthreads",
        "a smaller quota",
        "a larger quota",
        "user's value",
        "a smaller pool",
        "unknown cores",
        "MKL with the user's MKL_NUM_THREADS",
        "no ROCm",
    ],
)
def test_the_embedder_takes_physical_cores(monkeypatch, threads, cores, quota, env, hip, mkl, want):
    from utils import cpu_threads

    if env is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising = False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", env)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: mkl)
    monkeypatch.setattr(cpu_threads, "_linux_physical_cores", lambda: cores)
    monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", lambda: quota)
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    taken = []
    monkeypatch.setattr(torch, "set_num_threads", taken.append)
    cpu_threads.fit_torch_to_physical_cores()
    assert taken == want


@pytest.mark.parametrize(
    "marker, routed, during",
    [("8", True, 1), (None, True, 8), ("8", False, 8)],
    ids = ["Studio's default", "user's value", "layers still in OpenBLAS"],
)
def test_one_blas_thread_while_embedding_and_the_old_count_after(
    monkeypatch, marker, routed, during
):
    from types import SimpleNamespace

    from utils import cpu_threads

    count = [8]
    lib = SimpleNamespace(
        openblas_get_num_threads = lambda: count[0],
        openblas_set_num_threads = lambda n: count.__setitem__(0, n),
    )
    monkeypatch.setattr(cpu_threads, "_amd_torch_openblas", lambda: lib)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    if marker is None:
        monkeypatch.delenv(cpu_threads._OPENBLAS_DEFAULT_MARKER, raising = False)
    else:
        monkeypatch.setenv(cpu_threads._OPENBLAS_DEFAULT_MARKER, marker)
    seen = []

    def encode(*_args, **_kwargs):
        seen.append(count[0])
        raise ValueError("a failed batch")

    with pytest.raises(ValueError):
        embeddings._encode_with(
            SimpleNamespace(encode = encode, _linears_in_onednn = routed), ["text"], True
        )
    assert seen == [during] and count == [8]


@pytest.mark.parametrize("threads, during", [(16, [8, 16]), (4, [2, 4]), (2, [])])
def test_background_embedding_takes_half_the_threads(monkeypatch, threads, during):
    from types import SimpleNamespace

    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    taken = []
    monkeypatch.setattr(torch, "set_num_threads", taken.append)
    model = SimpleNamespace(encode = lambda *_args, **_kwargs: taken.append("encode"))
    embeddings._encode_with(model, ["text"], True)
    assert taken == ["encode"]
    taken.clear()
    token = embeddings.in_background.set(True)
    try:
        embeddings._encode_with(model, ["text"], True)
    finally:
        embeddings.in_background.reset(token)
    assert taken == [*during[:1], "encode", *during[1:]]
