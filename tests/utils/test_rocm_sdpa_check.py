# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ROCm: AOTriton SDPA kernels that fail Unsloth's self-check on a GPU stay out of its attention (#18403)."""

import ast
import json
import importlib
import pathlib
import signal
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py
import torch.nn.functional as F

ad = pytest.importorskip("unsloth.utils.attention_dispatch")
_CHECK = "unsloth.utils.rocm_sdpa_check"
try:
    check = importlib.import_module(_CHECK)
except ImportError:  # a tree without the check: the routing tests must fail there, not skip
    check = None
needs_check = pytest.mark.skipif(check is None, reason = "tree has no rocm_sdpa_check")


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _flags():
    cuda = torch.backends.cuda
    return (cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled())


def _chunk_at(monkeypatch, size):
    for name in ("_ROCM_MATH_SCORES_BUDGET", "_ROCM_MATH_CHUNK_BYTES"):
        monkeypatch.setattr(ad, name, size, raising = False)


@pytest.fixture
def rocm(monkeypatch):
    """A ROCm build whose device 0 verdict the test sets; every SDPA call records the enabled kernels."""
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", True, raising = False)
    # fp32 packed rows go to xformers where it is installed; these tests are about the SDPA route.
    monkeypatch.setattr(ad, "_packed_fp32_prefers_xformers", lambda *a, **k: False, raising = False)
    verdict = {"flash": True, "efficient": True, "arch": "gfx1200", "source": "check", "detail": ""}
    module = check if check is not None else types.ModuleType(_CHECK)
    monkeypatch.setitem(sys.modules, _CHECK, module)
    monkeypatch.setattr(module, "rocm_sdpa_verdict", lambda index = 0: verdict, raising = False)
    seen = []

    def fake_sdpa(q, k, v, *args, **kwargs):
        seen.append(_flags())
        return torch.zeros_like(q)

    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    ad._sdpa_gqa_choices.cache_clear()
    yield verdict, seen
    ad._sdpa_gqa_choices.cache_clear()


def _context(
    seq_info = None,
    attention_mask = None,
    q_len = 12,
):
    return ad.AttentionContext(
        bsz = 1,
        q_len = q_len,
        kv_seq_len = q_len,
        n_heads = 4,
        head_dim = 8,
        requires_grad = True,
        seq_info = seq_info,
        attention_mask = attention_mask,
        causal_mask = None,
        training = True,
    )


def _qkv(q_len = 12):
    Q = torch.randn(1, 4, q_len, 8).as_subclass(_CudaLooking)
    K = torch.randn(1, 2, q_len, 8).as_subclass(_CudaLooking)
    return Q, K, K.clone()


def _packed(seen):
    Q, K, V = _qkv()
    config = ad.AttentionConfig(backend = ad.SDPA, n_kv_heads = 2, n_groups = 2)
    seq_info = (
        torch.tensor([7, 5], dtype = torch.int32),
        torch.tensor([0, 7, 12], dtype = torch.int32),
        7,
    )
    ad.run_attention(config = config, context = _context(seq_info = seq_info), Q = Q, K = K, V = V)
    return seen


@pytest.mark.parametrize(
    "flash, efficient, expect",
    [
        (False, False, (False, False, True)),
        (False, True, (False, True, True)),
        (True, False, (True, False, True)),
    ],
)
def test_packed_segments_skip_refused_kernels(rocm, monkeypatch, flash, efficient, expect):
    monkeypatch.setattr(ad, "_SDPA_PACKED_SEGMENTS", True)
    verdict, seen = rocm
    verdict.update(flash = flash, efficient = efficient)
    before = _flags()
    _packed(seen)
    assert seen and all(flags == expect for flags in seen), seen
    assert _flags() == before


def test_dense_masked_call_skips_refused_kernels(rocm):
    verdict, seen = rocm
    verdict.update(flash = False, efficient = False)
    Q, K, V = _qkv()
    mask = torch.ones(1, 12, dtype = torch.bool)
    config = ad.AttentionConfig(backend = ad.SDPA, n_kv_heads = 2, n_groups = 2)
    ad.run_attention(config = config, context = _context(attention_mask = mask), Q = Q, K = K, V = V)
    assert seen == [(False, False, True)]


def test_decode_call_skips_refused_kernels(rocm):
    verdict, seen = rocm
    verdict.update(efficient = False)
    Q, K, V = _qkv(1)
    ad.decode_scaled_dot_product_attention(Q, K, V, enable_gqa = True)
    assert seen == [(True, False, True)]


def test_gqa_probe_sees_the_narrowed_kernels(rocm, monkeypatch):
    """enable_gqa vs expanded K/V is decided under the kernels the call will run with."""
    verdict, _ = rocm
    verdict.update(flash = False, efficient = False)
    probed = []

    def choice(*args, **kwargs):
        probed.append(_flags())
        return 0  # MATH

    monkeypatch.setattr(torch, "_fused_sdp_choice", choice)
    Q, K, V = _qkv()
    assert ad._sdpa_takes_gqa(Q, K, True, False, V)
    assert probed and all(flags == (False, False, True) for flags in probed)


def test_passing_device_and_cuda_builds_are_untouched(rocm, monkeypatch):
    verdict, seen = rocm
    before = _flags()
    Q, K, V = _qkv()
    ad.scaled_dot_product_attention(Q, K, V, is_causal = True)
    assert seen == [before]
    # CUDA build: the verdict is never asked.
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", False)
    monkeypatch.setattr(
        sys.modules[_CHECK], "rocm_sdpa_verdict", lambda index = 0: pytest.fail("asked on CUDA")
    )
    ad.scaled_dot_product_attention(Q, K, V, is_causal = True)
    assert seen[-1] == before


def test_rerouted_xformers_call_skips_refused_kernels(rocm):
    """Compiled plain-causal attention rerouted off xformers on ROCm calls _rerouted_sdpa."""
    verdict, seen = rocm
    verdict.update(flash = False)
    Q, K, V = _qkv()
    ad._rerouted_sdpa(Q, K, V, is_causal = True, enable_gqa = True)
    assert seen == [(False, True, True)]


def test_hugging_face_sdpa_skips_refused_kernels(rocm):
    sdpa_attention = pytest.importorskip("transformers.integrations.sdpa_attention")
    verdict, seen = rocm
    getattr(ad, "_install_rocm_sdpa_guard", lambda: None)()
    module = torch.nn.Module()
    module.is_causal = True
    module.num_key_value_groups = 2
    Q, K, V = _qkv()
    sdpa_attention.sdpa_attention_forward(module, Q, K, V, None)
    verdict.update(flash = False, efficient = False)
    sdpa_attention.sdpa_attention_forward(module, Q, K, V, None)
    before = _flags()
    assert seen == [before, (False, False, True)], seen
    assert _flags() == before


def test_dispatch_has_no_unguarded_sdpa_call():
    """Every SDPA call in the dispatch goes through its guarded scaled_dot_product_attention, so a
    new direct torch call (or an alias of it) cannot run kernels the ROCm self-check refused."""
    path = pathlib.Path(ad.__file__)
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def function_of(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None

    direct = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
            a.name == "scaled_dot_product_attention" for a in node.names
        ):
            direct.append((node.lineno, "import"))
        if not (isinstance(node, ast.Attribute) and node.attr == "scaled_dot_product_attention"):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.attr == "__doc__":
            continue  # reads the docstring, runs nothing
        if function_of(node) in ("scaled_dot_product_attention", "_install_rocm_sdpa_guard"):
            continue
        direct.append((node.lineno, function_of(node)))
    assert not direct, f"{path.name}: SDPA reached without the ROCm guard at {direct}"


def test_caller_policy_of_only_refused_kernels_is_kept(rocm):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    verdict, seen = rocm
    verdict.update(flash = False)
    Q, K, V = _qkv()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        ad.scaled_dot_product_attention(Q, K, V, is_causal = True)
    assert seen == [(True, False, False)]


@pytest.fixture
def fresh_verdicts(monkeypatch, tmp_path):
    if check is None:
        pytest.skip("tree has no rocm_sdpa_check")
    monkeypatch.setattr(check, "_VERDICTS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv(check.ROCM_SDPA_CHECK_ENV, raising = False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_ROCM_SDPA_CHECK_CACHE", raising = False)


def _no_children(index):
    pytest.fail("the check ran")


@needs_check
def test_verdict_cuda_build(fresh_verdicts, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(check, "_run_children", _no_children)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (True, True, "not_rocm")


@needs_check
@pytest.mark.parametrize("arch, env, source", [("gfx942", None, "cdna"), ("gfx1200", "0", "env")])
def test_verdict_trusted_without_a_check(fresh_verdicts, monkeypatch, arch, env, source):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(check, "_arch", lambda index: arch)
    monkeypatch.setattr(check, "_run_children", _no_children)
    if env is not None:
        monkeypatch.setenv(check.ROCM_SDPA_CHECK_ENV, env)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (True, True, source)


@needs_check
def test_verdict_refuses_gfx1200_without_a_check(fresh_verdicts, monkeypatch, capsys):
    # On torch 2.14 + ROCm 7.2 both kernels pass the check, then fault in padding-free training.
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1200")
    monkeypatch.setattr(check, "_run_children", _no_children)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (False, False, "arch")
    assert "fault in training on this GPU" in capsys.readouterr().out


@needs_check
def test_gfx1200_refusal_wins_over_a_cached_pass(fresh_verdicts, monkeypatch):
    # A pass cached by a build without the refusal must not revive the kernels.
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1200")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(name = "Radeon RX 9060 XT"),
    )
    check._cache_write(
        check._cache_key(0, "gfx1200"), "flash: 8 cases passed | efficient: 8 cases passed"
    )
    monkeypatch.setattr(check, "_run_children", _no_children)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (False, False, "arch")


@needs_check
def test_gfx1200_hugging_face_sdpa_runs_math_only(fresh_verdicts, monkeypatch):
    sdpa_attention = pytest.importorskip("transformers.integrations.sdpa_attention")
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1200")
    monkeypatch.setattr(check, "_run_children", _no_children)
    monkeypatch.setattr(ad, "_ROCM_SDPA_GUARD", True, raising = False)
    seen = []

    def fake_sdpa(q, k, v, *args, **kwargs):
        seen.append(_flags())
        return torch.zeros_like(q)

    monkeypatch.setattr(F, "scaled_dot_product_attention", fake_sdpa)
    ad._install_rocm_sdpa_guard()
    module = torch.nn.Module()
    module.is_causal = True
    module.num_key_value_groups = 2
    Q, K, V = _qkv()
    sdpa_attention.sdpa_attention_forward(module, Q, K, V, None)
    assert seen == [(False, False, True)], seen


@needs_check
def test_verdict_refuses_failed_backends_once(fresh_verdicts, monkeypatch, capsys):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1201")
    calls = []

    def children(index):
        calls.append(index)
        return {
            "flash": (False, "segments float16 hd128: hipErrorInvalidValue"),
            "efficient": (None, "no start"),
        }

    monkeypatch.setattr(check, "_run_children", children)
    v = check.rocm_sdpa_verdict(0)
    # A check that could not start says nothing about the kernel.
    assert (v["flash"], v["efficient"], v["source"]) == (False, True, "check")
    assert "flash attention failed a self-check" in capsys.readouterr().out
    assert check.rocm_sdpa_verdict(0) is v and calls == [0]


def _rx7900(monkeypatch, children):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1100")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(name = "Radeon RX 7900 XTX"),
    )
    calls = []

    def run(index):
        calls.append(index)
        return children()

    monkeypatch.setattr(check, "_run_children", run)
    return calls


def _new_process(monkeypatch):
    monkeypatch.setattr(check, "_VERDICTS", {})


def _passed():
    return {"flash": (True, "8 cases passed"), "efficient": (True, "8 cases passed")}


@needs_check
def test_passing_check_is_reused_by_the_next_process(fresh_verdicts, monkeypatch, tmp_path):
    calls = _rx7900(monkeypatch, _passed)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (True, True, "check")
    assert (tmp_path / "unsloth" / "rocm_sdpa_check.json").is_file()
    _new_process(monkeypatch)
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"], v["source"]) == (True, True, "cache")
    assert "8 cases passed" in v["detail"] and calls == [0]


@needs_check
@pytest.mark.parametrize(
    "children",
    [
        lambda: {"flash": (False, "hipErrorInvalidValue"), "efficient": (True, "8 cases passed")},
        lambda: {"flash": (True, "8 cases passed"), "efficient": (None, "out of memory")},
        lambda: {
            "flash": (False, "timed out after 240s"),
            "efficient": (False, "timed out after 240s"),
        },
    ],
)
def test_failed_or_inconclusive_check_runs_again(fresh_verdicts, monkeypatch, capsys, children):
    calls = _rx7900(monkeypatch, children)
    first = check.rocm_sdpa_verdict(0)
    _new_process(monkeypatch)
    second = check.rocm_sdpa_verdict(0)
    assert calls == [0, 0] and second["source"] == "check"
    assert (first["flash"], first["efficient"]) == (second["flash"], second["efficient"])


@needs_check
@pytest.mark.parametrize(
    "change",
    [
        lambda mp: mp.setattr(torch, "__version__", torch.__version__ + ".other"),
        lambda mp: mp.setattr(torch.version, "hip", "7.1.0"),
        lambda mp: mp.setattr(
            torch.cuda,
            "get_device_properties",
            lambda index: types.SimpleNamespace(name = "Radeon RX 7800 XT"),
        ),
        lambda mp: mp.setattr(check, "_arch", lambda index: "gfx1101"),
        lambda mp: mp.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0"),
        lambda mp: mp.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0"),
        lambda mp: mp.setattr(check, "_driver_identity", lambda: "amdgpu 6.99"),
        lambda mp: mp.setattr(
            check, "_runtime_identity", lambda: [["/opt/rocm/lib/libamdhip64.so.7", 1, 2]]
        ),
        lambda mp: mp.setattr(check, "_CHILD", check._CHILD + "\n# changed\n"),
        lambda mp: mp.setenv("UNSLOTH_ROCM_SDPA_CHECK_CACHE", "0"),
    ],
)
def test_cache_misses_when_anything_it_depends_on_changes(fresh_verdicts, monkeypatch, change):
    monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", raising = False)
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising = False)
    calls = _rx7900(monkeypatch, _passed)
    check.rocm_sdpa_verdict(0)
    change(monkeypatch)
    _new_process(monkeypatch)
    assert check.rocm_sdpa_verdict(0)["source"] == "check" and calls == [0, 0]


@needs_check
@pytest.mark.parametrize("content", ["", "not json", "[]", '{"x": 1}'])
def test_unreadable_cache_is_a_miss_and_is_rewritten(
    fresh_verdicts, monkeypatch, tmp_path, content
):
    calls = _rx7900(monkeypatch, _passed)
    path = tmp_path / "unsloth" / "rocm_sdpa_check.json"
    path.parent.mkdir(parents = True)
    path.write_text(content)
    assert check.rocm_sdpa_verdict(0)["source"] == "check"
    _new_process(monkeypatch)
    assert check.rocm_sdpa_verdict(0)["source"] == "cache" and calls == [0]


@needs_check
def test_runtime_identity_lists_only_loaded_rocm_libraries(monkeypatch, tmp_path):
    if check is None:
        pytest.skip("tree has no rocm_sdpa_check")
    lib = tmp_path / "libamdhip64.so.7"
    lib.write_bytes(b"x" * 7)
    maps = tmp_path / "maps"
    maps.write_text(
        f"7f00-7f01 r-xp 00000000 08:01 1 {lib}\n"
        f"7f01-7f02 r-xp 00000000 08:01 2 {tmp_path / 'libc.so.6'}\n"
        "7f02-7f03 rw-p 00000000 00:00 0 \n"
    )
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda path, *a, **k: real_open(maps if path == "/proc/self/maps" else path, *a, **k),
    )
    found = check._runtime_identity()
    assert [entry[:2] for entry in found] == [[str(lib), 7]]


@needs_check
def test_stored_refusal_is_never_trusted(fresh_verdicts, monkeypatch, tmp_path):
    calls = _rx7900(monkeypatch, _passed)
    check.rocm_sdpa_verdict(0)
    path = tmp_path / "unsloth" / "rocm_sdpa_check.json"
    table = json.loads(path.read_text())
    for entry in table.values():
        entry["flash"] = False
    path.write_text(json.dumps(table))
    _new_process(monkeypatch)
    assert check.rocm_sdpa_verdict(0)["source"] == "check" and calls == [0, 0]


class _FakeChild:
    def __init__(self, returncode, stdout, stderr):
        self.returncode, self._out = returncode, (stdout, stderr)

    def communicate(self, timeout = None):
        return self._out

    def kill(self):
        pass


def _report(**fields):
    report = {"backend": "flash", "ok": True, "ran": 8, "detail": [], **fields}
    return "UNSLOTH_ROCM_SDPA_CHECK " + json.dumps(report) + "\n"


# Windows has no signal.SIGKILL.
_SIGKILL = getattr(signal, "SIGKILL", 9)
_OOM_TRACE = "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 140.00 MiB. GPU 0 has a total capacity of 15.92 GiB"


@needs_check
@pytest.mark.parametrize(
    "child, usable",
    [
        # Resource exhaustion says nothing about the kernel: kept (inconclusive).
        ((1, "", "Traceback ...\n" + _OOM_TRACE), True),
        pytest.param(
            (-_SIGKILL, "", ""),
            True,
            marks = pytest.mark.skipif(
                sys.platform == "win32", reason = "no out-of-memory killer signal on Windows"
            ),
        ),  # the kernel's out-of-memory killer
        ((0, _report(ran = 3, out_of_memory = ["masked float16 hd128"]), ""), True),
        # Kernel faults and wrong numbers stay refusals.
        ((-signal.SIGABRT, "", "HIP error: an illegal memory access was encountered"), False),
        ((1, "", "RuntimeError: HIP error: invalid argument"), False),
        (
            (0, _report(ok = False, detail = ["segments float16 hd128: worst error / bound 3.1"]), ""),
            False,
        ),
        ((0, _report(ok = False, detail = ["x: bad"], out_of_memory = ["y"]), ""), False),
        ((0, _report(), ""), True),
    ],
)
def test_out_of_memory_check_is_inconclusive(fresh_verdicts, monkeypatch, capsys, child, usable):
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1201")
    monkeypatch.setattr(check.subprocess, "Popen", lambda *a, **k: _FakeChild(*child))
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"]) == (usable, usable), v
    out = capsys.readouterr().out
    assert ("failed a self-check" in out) == (not usable), out
    if usable and child != (0, _report(), ""):
        assert "could not finish" in out, out


@needs_check
def test_timeout_stays_a_refusal(fresh_verdicts, monkeypatch):
    class Hung(_FakeChild):
        def communicate(self, timeout = None):
            if timeout is not None:
                raise check.subprocess.TimeoutExpired("child", timeout)
            return "", ""

    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(check, "_arch", lambda index: "gfx1201")
    monkeypatch.setattr(check.subprocess, "Popen", lambda *a, **k: Hung(-_SIGKILL, "", ""))
    v = check.rocm_sdpa_verdict(0)
    assert (v["flash"], v["efficient"]) == (False, False), v


@needs_check
def test_child_script_compiles():
    compile(check._CHILD, "rocm_sdpa_check_child", "exec")


@needs_check
@pytest.mark.skipif(not has_real_cuda() or not torch.cuda.is_available(), reason = "needs a GPU")
def test_child_passes_on_a_working_gpu():
    """The child's shapes, reference and tolerance accept kernels that are correct."""
    results = check._run_children(0)
    assert all(ok for ok, _ in results.values()), results


@needs_check
@pytest.mark.skipif(not has_real_cuda() or not torch.cuda.is_available(), reason = "needs a GPU")
def test_child_out_of_memory_is_inconclusive(monkeypatch):
    """A child that cannot allocate its tensors (the model is resident) keeps both backends."""
    starved = "import torch\ntorch.cuda.set_per_process_memory_fraction(1e-6, int(__import__('sys').argv[1]))\n"
    monkeypatch.setattr(check, "_CHILD", starved + check._CHILD)
    results = check._run_children(0)
    assert all(ok is None for ok, _ in results.values()), results


@pytest.mark.parametrize(
    "q_len, k_len, case",
    [(37, 37, "causal"), (19, 37, "causal"), (37, 37, "bool"), (37, 37, "float"), (37, 37, "gqa")],
)
def test_chunked_math_sdpa_matches_one_call(monkeypatch, q_len, k_len, case):
    _chunk_at(monkeypatch, 4 * k_len * 4 * 5)  # 5 rows a chunk
    gen = torch.Generator().manual_seed(0)
    kv_heads = 2 if case == "gqa" else 4
    q = torch.randn(1, 4, q_len, 8, generator = gen, dtype = torch.float64)
    k, v = (torch.randn(1, kv_heads, k_len, 8, generator = gen, dtype = torch.float64) for _ in "kv")
    kwargs = {"is_causal": True} if case in ("causal", "gqa") else {}
    if case == "gqa":
        kwargs["enable_gqa"] = True
    if case == "bool":
        kwargs["attn_mask"] = torch.rand(1, 1, q_len, k_len, generator = gen) > 0.3
        kwargs["attn_mask"][..., 0] = True
    if case == "float":
        kwargs["attn_mask"] = torch.randn(1, 4, q_len, k_len, generator = gen, dtype = torch.float64)
    grad = torch.randn(1, 4, q_len, 8, generator = gen, dtype = torch.float64)
    results = []
    for chunked in (False, True):
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        if chunked:
            out = ad._rocm_chunked_math_sdpa(
                F.scaled_dot_product_attention, tuple(leaves), dict(kwargs)
            )
            assert out is not None
        else:
            out = F.scaled_dot_product_attention(*leaves, **kwargs)
        results.append((out, *torch.autograd.grad(out, leaves, grad)))
    for want, got in zip(*results):
        torch.testing.assert_close(got, want)


def test_chunked_math_sdpa_leaves_small_calls_alone():
    q = torch.randn(1, 4, 12, 8)
    assert (
        ad._rocm_chunked_math_sdpa(F.scaled_dot_product_attention, (q, q, q), {"is_causal": True})
        is None
    )


def test_chunked_math_sdpa_leaves_keyword_only_args_to_torch(monkeypatch):
    # scale passed positionally is a TypeError in torch, so chunking must not accept it.
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)
    q = torch.randn(1, 4, 12, 8)
    args = (q, q, q, None, 0.0, True, 0.3)
    assert ad._rocm_chunked_math_sdpa(F.scaled_dot_product_attention, args, {}) is None
    with pytest.raises(TypeError):
        F.scaled_dot_product_attention(*args)


@pytest.mark.parametrize("entry", ["unsloth", "hugging_face"])
def test_refused_rocm_sdpa_runs_math_in_row_chunks(rocm, monkeypatch, entry):
    verdict, seen = rocm
    verdict.update(flash = False, efficient = False, source = "arch")
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)  # 3 of 12 rows a chunk
    rows = []
    fake = F.scaled_dot_product_attention

    def recording(q, k, v, *args, **kwargs):
        rows.append(q.shape[-2])
        return fake(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording)
    Q, K, V = _qkv()
    K, V = (x.repeat_interleave(2, 1) for x in (K, V))
    if entry == "hugging_face":
        ad._install_rocm_sdpa_guard()
        out = F.scaled_dot_product_attention(Q, K, V, is_causal = True)
    else:
        out = ad.scaled_dot_product_attention(Q, K, V, is_causal = True)
    assert rows == [3, 3, 3, 3], rows
    assert set(seen) == {(False, False, True)}, seen
    assert out.shape == Q.shape


@pytest.mark.parametrize("entry", ["unsloth", "hugging_face"])
def test_refused_rocm_sdpa_chunk_replay_stays_on_math(rocm, monkeypatch, entry):
    # Backward recomputes each chunk outside the forward's sdpa_kernel scope; it must stay math only.
    verdict, seen = rocm
    verdict.update(flash = False, efficient = False, source = "arch")
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)

    def squaring(q, k, v, *args, **kwargs):
        seen.append(_flags())
        return q * q  # saves q, so backward replays the chunk

    monkeypatch.setattr(F, "scaled_dot_product_attention", squaring)
    Q, K, V = _qkv()
    Q.requires_grad_(True)
    if entry == "hugging_face":
        ad._install_rocm_sdpa_guard()
        out = F.scaled_dot_product_attention(Q, K, V, is_causal = True)
    else:
        out = ad.scaled_dot_product_attention(Q, K, V, is_causal = True)
    seen.clear()
    out.sum().backward()
    assert len(seen) == 4, seen
    assert set(seen) == {(False, False, True)}, seen


@pytest.mark.parametrize("entry", ["unsloth", "hugging_face"])
def test_math_only_policy_on_refused_arch_is_chunked(rocm, monkeypatch, entry):
    # fix_rocm_windows_fused_sdpa turns flash and efficient off before the guard sees the call.
    verdict, seen = rocm
    verdict.update(flash = False, efficient = False, source = "arch")
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)
    call = ad if entry == "unsloth" else F
    if entry == "hugging_face":
        ad._install_rocm_sdpa_guard()
    Q, _, _ = _qkv()
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        call.scaled_dot_product_attention(Q, Q, Q, is_causal = True)
    assert seen == [(False, False, True)] * 4, seen


def test_chunk_recompute_bypasses_replaced_checkpoint(rocm, monkeypatch):
    import torch.utils.checkpoint as torch_checkpoint

    verdict, seen = rocm
    verdict.update(flash = False, efficient = False, source = "arch")
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)

    def replaced(*args, **kwargs):
        raise AssertionError("chunk went through the replaced checkpoint")

    monkeypatch.setattr(torch_checkpoint, "checkpoint", replaced)
    Q, _, _ = _qkv()
    Q.requires_grad_(True)
    ad.scaled_dot_product_attention(Q, Q, Q, is_causal = True)
    assert len(seen) == 4, seen


@pytest.mark.parametrize("how", ["wraps", "zoo", "unsloth"])
def test_original_checkpoint_found_behind_an_earlier_patch(monkeypatch, how):
    import functools
    import torch.utils.checkpoint as torch_checkpoint

    original = ad._torch_checkpoint
    assert ad._original_checkpoint() is original

    def patched(*args, **kwargs):
        raise AssertionError("not torch's checkpoint")

    if how == "wraps":
        patched = functools.wraps(original)(patched)
        assert patched.__module__ == "torch.utils.checkpoint"
    elif how == "zoo":
        monkeypatch.setattr(torch_checkpoint, "_old_checkpoint", original, raising = False)
    else:
        patched._unsloth_original = original
    for name in ("_unsloth_pristine_checkpoint",) + (() if how == "zoo" else ("_old_checkpoint",)):
        monkeypatch.delattr(torch_checkpoint, name, raising = False)
    monkeypatch.setattr(torch_checkpoint, "checkpoint", patched)
    assert ad._original_checkpoint() is original


def test_chunk_recompute_leaves_the_device_rng_alone(rocm, monkeypatch):
    verdict, seen = rocm
    verdict.update(flash = False, efficient = False, source = "arch")
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)

    def refuse(*args, **kwargs):
        raise AssertionError("the chunk read or restored RNG state")

    for name in ("get_rng_state", "set_rng_state", "fork_rng"):
        monkeypatch.setattr(torch.random, name, refuse)
        monkeypatch.setattr(torch, name, refuse, raising = False)
    Q, _, _ = _qkv()
    Q.requires_grad_(True)
    ad.scaled_dot_product_attention(Q, Q, Q, is_causal = True).sum()
    assert len(seen) == 4, seen


@pytest.mark.parametrize("outer", [None, False, True])
def test_each_chunk_is_recomputed_once_per_backward(monkeypatch, outer):
    # Inside a checkpointed layer: the layer's own recompute plus one replay per chunk.
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)
    calls = []

    def sdpa(*args, **kwargs):
        calls.append(1)
        return F.scaled_dot_product_attention(*args, **kwargs)

    weight = torch.randn(8, requires_grad = True)

    def layer(x):
        x = x * weight
        return ad._rocm_chunked_math_sdpa(sdpa, (x, x, x), {"is_causal": True})

    x = torch.randn(1, 4, 12, 8, requires_grad = True)
    out = layer(x) if outer is None else ad._torch_checkpoint(layer, x, use_reentrant = outer)
    assert len(calls) == 4
    out.sum().backward()
    # The layer's recompute stops early, before the last chunk, under a non-reentrant checkpoint.
    assert len(calls) == {None: 8, False: 11, True: 12}[outer]


def test_long_rows_leave_the_compiled_block_on_a_refused_card(rocm, monkeypatch):
    # A compiled block would hold the whole score grid: only eager attention runs in chunks.
    from unsloth.models import _block_compile as bc

    verdict, _ = rocm
    monkeypatch.setattr(ad, "_ROCM_MATH_SCORES_BUDGET", 4 * 12 * 12 * 4)
    config = types.SimpleNamespace(num_attention_heads = 4, _attn_implementation = "sdpa")
    layer = types.SimpleNamespace(self_attn = types.SimpleNamespace(config = config))
    short, long = (torch.zeros(1, n, 32).as_subclass(_CudaLooking) for n in (12, 13))
    assert not bc._rocm_math_stays_eager(layer, long)  # nothing refused
    verdict.update(flash = False)
    assert not bc._rocm_math_stays_eager(layer, long)  # efficient attention still runs
    verdict.update(efficient = False)
    assert bc._rocm_math_stays_eager(layer, long)
    assert not bc._rocm_math_stays_eager(layer, short)
    config._attn_implementation = "flex_attention"
    assert not bc._rocm_math_stays_eager(layer, long)


def test_block_forward_runs_stock_for_a_row_that_needs_chunks(monkeypatch):
    from unsloth.models import _block_compile as bc

    compiled, stock = [], []

    def fake_compile(fn = None, **kwargs):
        def run(*args, **kw):
            compiled.append(1)
            return fn(*args, **kw)

        return run

    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_rocm_math_stays_eager", lambda layer, x: x.shape[1] > 4)

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            stock.append(hidden_states.shape[1])
            return (hidden_states * 2,)

    bc._wrap(Layer, dict(bc._COMPILE_OPTIONS))
    layer = Layer()
    layer(torch.ones(1, 6, 8, requires_grad = True))
    assert stock == [6] and not compiled
    layer(torch.ones(1, 4, 8, requires_grad = True))
    assert compiled
    layer.eval()
    layer(torch.ones(1, 6, 8))
    assert stock[-1] == 6


def test_a_call_within_the_budget_stays_in_one_piece(monkeypatch):
    # Chunks are smaller than the budget: a call between the two trains faster in one piece.
    monkeypatch.setattr(ad, "_ROCM_MATH_SCORES_BUDGET", 4 * 12 * 12 * 4)
    monkeypatch.setattr(ad, "_ROCM_MATH_CHUNK_BYTES", 4 * 13 * 4 * 3)
    rows = []

    def sdpa(q, *args, **kwargs):
        rows.append(q.shape[-2])
        return F.scaled_dot_product_attention(q, *args, **kwargs)

    q = torch.randn(1, 4, 12, 8)
    assert ad._rocm_chunked_math_sdpa(sdpa, (q, q, q), {"is_causal": True}) is None
    q = torch.randn(1, 4, 13, 8)
    assert ad._rocm_chunked_math_sdpa(sdpa, (q, q, q), {"is_causal": True}) is not None
    assert rows == [3, 3, 3, 3, 1]


@pytest.mark.parametrize("mask", [None, "bool", "float"])
def test_chunk_gradients_add_up_in_fp32(monkeypatch, mask):
    # Uniform attention: every row adds 1 / n to each value's gradient, which stops growing at 16 bits.
    n, dtype = 700, torch.bfloat16
    _chunk_at(monkeypatch, n * 4)  # one row a chunk
    q, k, v = (torch.zeros(1, 1, n, 2, dtype = dtype, requires_grad = True) for _ in "qkv")
    kwargs = {}
    if mask == "bool":
        kwargs["attn_mask"] = torch.ones(n, n, dtype = torch.bool)
    elif mask == "float":
        kwargs["attn_mask"] = torch.zeros(n, n, dtype = dtype)
    out = ad._rocm_chunked_math_sdpa(F.scaled_dot_product_attention, (q, k, v), kwargs)
    assert out.dtype == dtype
    out.sum().backward()
    assert v.grad.dtype == dtype
    torch.testing.assert_close(v.grad, torch.ones_like(v), rtol = 0.01, atol = 0)


@pytest.mark.parametrize("autocast", [None, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_chunks_return_the_dtype_one_call_returns(monkeypatch, dtype, autocast):
    _chunk_at(monkeypatch, 4 * 12 * 4 * 3)
    results = []
    for chunked in (False, True):
        gen = torch.Generator().manual_seed(0)
        q, k, v = (
            torch.randn(1, 4, 12, 8, generator = gen).to(dtype).requires_grad_() for _ in "qkv"
        )
        with torch.autocast("cpu", dtype = autocast, enabled = autocast is not None):
            if chunked:
                out = ad._rocm_chunked_math_sdpa(
                    F.scaled_dot_product_attention, (q, k, v), {"is_causal": True}
                )
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal = True)
        results.append((out, *torch.autograd.grad(out.float().square().sum(), (q, k, v))))
    for want, got in zip(*results):
        torch.testing.assert_close(got, want, rtol = 0.05, atol = 0.05)
