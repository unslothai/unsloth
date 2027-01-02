# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

# Before torch.
import importlib.util as _ilu
import pathlib as _pathlib

_iso = _pathlib.Path(__file__).resolve()
for _up in _iso.parents:
    _candidate = _up / "tests" / "_shared" / "compile_cache_isolation.py"
    if _candidate.is_file():
        _spec = _ilu.spec_from_file_location("_unsloth_compile_cache_isolation", _candidate)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        break

_amx = _iso.parents[1] / "unsloth" / "_onednn_amx_env.py"
if _amx.is_file():
    _spec = _ilu.spec_from_file_location("_unsloth_onednn_amx_env", _amx)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.install()

# Before torch: caps each xdist worker's OpenMP pool.
import os as _os

# GPU-less runners must refuse unsloth.
_os.environ.setdefault("UNSLOTH_DISABLE_CPU_FALLBACK", "1")

_share_path = _iso.parent / "_shared" / "xdist_cpu_share.py"
if _share_path.is_file():
    _spec = _ilu.spec_from_file_location("xdist_cpu_share", _share_path)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.apply(_os.environ)

import sys as _sys

_shared_dir = _iso.parent / "_shared"
if _shared_dir.is_dir() and str(_shared_dir) not in _sys.path:
    _sys.path.insert(0, str(_shared_dir))

from torch_config_guard import install_monkeypatch_fix

install_monkeypatch_fix()

import importlib.util
import os
import sys
import threading
import types
import warnings

import pytest

# Imported under both names.
pytest.register_assert_rewrite("tests._cp_tp_rl_runs", "_cp_tp_rl_runs")

# Else model loads hit Hugging Face's limit of 500 requests in 5 minutes.
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ.setdefault("UNSLOTH_NVIDIA_LIBRARY_PROBE", "0")
os.environ.setdefault("UNSLOTH_VULKAN_DEVICE_PROBE", "0")
os.environ.setdefault("RAG_VEC_ANN_AUTO_INSTALL", "0")


_TESTS_PACKAGE_BEFORE = pytest.StashKey[tuple]()
_REPO_TESTS_INIT = os.path.realpath(os.path.join(os.path.dirname(__file__), "__init__.py"))


def _tests_package_origin() -> str | None:
    import importlib.machinery
    spec = importlib.machinery.PathFinder.find_spec("tests", list(sys.path))
    return getattr(spec, "origin", None)


def pytest_make_parametrize_id(val, argname):
    """pytest puts the test id into PYTEST_CURRENT_TEST, where Windows allows 32,767 characters."""
    return argname if isinstance(val, (str, bytes)) and len(val) > 1000 else None


@pytest.hookimpl(tryfirst = True)
def pytest_runtest_setup(item):
    item.stash[_TESTS_PACKAGE_BEFORE] = (list(sys.path), _tests_package_origin())


def _remove_orphaned_global_torch_hooks() -> list[str]:
    if "torch" not in sys.modules:
        return []
    from global_hook_guard import remove_orphan_hooks
    return remove_orphan_hooks()


@pytest.hookimpl(tryfirst = True, specname = "pytest_runtest_setup")
def pytest_runtest_setup_orphaned_global_torch_hooks(item):
    earlier = _remove_orphaned_global_torch_hooks()
    if earlier:
        import warnings
        warnings.warn(
            "global torch hook(s) from a module that cannot be imported were registered before this test "
            "(at collection, or by a test this guard did not see) and were removed: "
            + "; ".join(earlier),
            stacklevel = 2,
        )


@pytest.hookimpl(wrapper = True, specname = "pytest_runtest_teardown")
def pytest_runtest_teardown_orphaned_global_torch_hooks(item, nextitem):
    try:
        result = yield
    except BaseException:
        _remove_orphaned_global_torch_hooks()
        raise
    leaked = _remove_orphaned_global_torch_hooks()
    if leaked:
        pytest.fail(
            "test left global torch hook(s) whose module cannot be imported (a file executed under a name that "
            "is not registered, or no longer is): "
            + "; ".join(leaked)
            + "; register the module in sys.modules for as long as its hooks live, or do not execute the file",
            pytrace = False,
        )
    return result


@pytest.hookimpl(wrapper = True)
def pytest_runtest_teardown(item, nextitem):
    result = yield
    before, origin = item.stash.get(_TESTS_PACKAGE_BEFORE, (None, None))
    after = _tests_package_origin()
    if (
        before is None
        or after == origin
        or after is None
        or os.path.realpath(after) == _REPO_TESTS_INIT
    ):
        return result
    sys.path[:] = [p for p in sys.path if p in before]


_DYNAMO_RULES = [None]


@pytest.fixture(autouse = True)
def _dynamo_rules_come_from_the_real_torch():
    """Built under a mocked torch function, the rules keep the mock as a torch op for every later test."""
    rules = getattr(sys.modules.get("torch._dynamo.trace_rules"), "get_torch_obj_rule_map", None)
    if hasattr(rules, "cache_clear") and rules() is not _DYNAMO_RULES[0]:
        rules.cache_clear()
        _DYNAMO_RULES[0] = rules()


@pytest.fixture(autouse = True)
def _contain_installer_venv_root(tmp_path_factory, monkeypatch):
    from installer_venv_root import contain_installer_venv_root
    contain_installer_venv_root(monkeypatch, tmp_path_factory)


@pytest.fixture(autouse = True)
def _no_deleted_torch_config_entries():
    from torch_config_guard import check_after_test, install_delete_recorder

    install_delete_recorder()
    yield
    check_after_test()


@pytest.fixture(autouse = True)
def _no_leftover_unsloth_trainer_stand_in():
    from module_identity_guard import after_test, before_test

    before_test()
    yield
    after_test()


@pytest.fixture(autouse = True)
def _no_leftover_torch_function_mode():
    torch = sys.modules.get("torch")
    overrides = getattr(torch, "overrides", None)
    _get_current_function_mode_stack = getattr(overrides, "_get_current_function_mode_stack", None)
    if _get_current_function_mode_stack is None:
        yield
        return

    holder = getattr(torch, "_GLOBAL_DEVICE_CONTEXT", None)
    device_before = getattr(holder, "device_context", None)
    depth_before = len(_get_current_function_mode_stack())
    yield
    leaked = []
    if device_before is None and getattr(holder, "device_context", None) is not None:
        leaked.append(f"default device {torch.get_default_device()}")
        torch.set_default_device(None)
    stack = _get_current_function_mode_stack()
    if len(stack) > depth_before:
        leaked.extend(type(mode).__name__ for mode in stack[depth_before:])
        while len(_get_current_function_mode_stack()) > depth_before:
            torch._C._pop_torch_function_stack()
    if leaked:
        pytest.fail(
            "test left torch function mode(s) active: "
            + ", ".join(leaked)
            + "; restore a default device with set_default_device(None) when none was set",
            pytrace = False,
        )


_MAIN_TORCH_THREADS: list = []


@pytest.fixture(autouse = True)
def _main_torch_threads_reasserted():
    """Threads above a flex_attention kernel's compiled count overrun the heap."""
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "get_num_threads"):
        yield
        return
    if not _MAIN_TORCH_THREADS:
        try:
            openmp = "parallel backend: OpenMP" in torch.__config__.parallel_info()
        except Exception:
            openmp = False
        _MAIN_TORCH_THREADS.extend(
            (torch.get_num_threads(), torch.set_num_threads if openmp else None)
        )
    yield
    count, set_num_threads = _MAIN_TORCH_THREADS
    # Only on a leak: it starts threads gloo tests fork.
    if set_num_threads is not None and (
        torch.get_num_threads() != count or _fresh_thread_torch_threads(torch) != count
    ):
        set_num_threads(count)


_Thread = threading.Thread  # Tests may patch threading.Thread.


def _fresh_thread_torch_threads(torch) -> int:
    out = []
    probe = _Thread(target = lambda: out.append(torch.get_num_threads()))
    probe.start()
    probe.join()
    return out[0] if out else -1


@pytest.fixture(autouse = True)
def _fresh_parallel_layout():
    """If already imported."""
    tp_env = sys.modules.get("unsloth.models.tp_env")
    if tp_env is not None:
        tp_env._reset_env_layout()


@pytest.fixture(autouse = True)
def _fresh_new_mapper_cache():
    loader_utils = sys.modules.get("unsloth.models.loader_utils")
    if loader_utils is not None and hasattr(loader_utils, "_NEW_MAPPER_CACHE"):
        loader_utils._NEW_MAPPER_CACHE["entry"] = None


# On Apple Silicon unsloth_zoo stubs bitsandbytes and triton: a test that needs the real one skips.
_pytest_importorskip = pytest.importorskip


def _importorskip(modname, *args, **kwargs):
    module = _pytest_importorskip(modname, *args, **kwargs)
    package = sys.modules.get(modname.partition(".")[0])
    if getattr(module, "IS_UNSLOTH_STUB", False) is True or getattr(
        package, "__name__", ""
    ).startswith("unsloth_zoo.stubs."):
        pytest.skip(f"{modname} is unsloth_zoo's stub", allow_module_level = True)
    return module


pytest.importorskip = _importorskip


@pytest.fixture(autouse = True)
def _fresh_bitsandbytes_overrides():
    optimizer = sys.modules.get("bitsandbytes.optim.optimizer")
    if getattr(optimizer, "IS_UNSLOTH_STUB", False):
        return
    manager = getattr(getattr(optimizer, "GlobalOptimManager", None), "_instance", None)
    if manager is not None:
        manager.initialize()


_ENV_SET_BY_IMPORTS = {
    "UNSLOTH_BNB_ROCM_VERSION_SOURCE",
    "UNSLOTH_FORCE_SINGLE_COMPILE_WORKER",
    "UNSLOTH_HAS_FBGEMM",
    "UNSLOTH_IGNORED_TOKENIZER_NAMES",
    "UNSLOTH_IS_PRESENT",
    "UNSLOTH_PATCHED",
    "UNSLOTH_TRITON_LIBHIP",
}
_ENV_SET_BY_LOADS = {
    "UNSLOTH_FORCE_FLOAT32",
    "UNSLOTH_MIXED_PRECISION",
    "UNSLOTH_MODEL_NAME",
    "UNSLOTH_RETURN_HIDDEN_STATES",
    "UNSLOTH_RETURN_LOGITS",
}


def _unsloth_env() -> dict:
    return {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("UNSLOTH_", "ACCELERATE_")) and name not in _ENV_SET_BY_IMPORTS
    }


@pytest.fixture(autouse = True)
def _a_test_leaves_no_unsloth_env(request):
    """Named `_a` to tear down after monkeypatch."""
    before = _unsloth_env()
    yield
    after = _unsloth_env()
    changed = sorted(n for n in {*before, *after} if before.get(n) != after.get(n))
    for name in changed:
        if name in before:
            os.environ[name] = before[name]
        else:
            del os.environ[name]
    # Transformers 4's TrainingArguments leaves ACCELERATE_MIXED_PRECISION = bf16 for every later trainer.
    named = [n for n in changed if n not in _ENV_SET_BY_LOADS and not n.startswith("ACCELERATE_")]
    if named:
        left = ", ".join(f"{name}={after.get(name)}" for name in named)
        warnings.warn(f"{request.node.nodeid} left {left} (restored)", stacklevel = 1)


@pytest.fixture
def own_unsloth_import():
    """For a test that imports unsloth again."""
    from module_identity_guard import kept_unsloth_modules
    with kept_unsloth_modules():
        yield


_DEVICE_ROUTE_ENV = (
    "UNSLOTH_FORCE_CPU",
    "UNSLOTH_ALLOW_CPU",
    "UNSLOTH_DISABLE_CPU_FALLBACK",
    "UNSLOTH_FORCE_GPU_PATH",
    "CUDA_VISIBLE_DEVICES",
    "ZE_AFFINITY_MASK",
)


def _device_route() -> dict:
    return {name: os.environ.get(name) for name in _DEVICE_ROUTE_ENV}


def device_route_changes(
    before: dict,
    after: dict,
    platform = sys.platform,
) -> list[str]:
    def hides_on_windows(name):  # `import unsloth` turns "" into "-1" on Windows
        return (
            platform == "win32"
            and name == "CUDA_VISIBLE_DEVICES"
            and (before[name], after[name]) == ("", "-1")
        )

    return [
        f"{name}: {before[name]!r} -> {after[name]!r}"
        for name in before
        if before[name] != after[name] and not hides_on_windows(name)
    ]


@pytest.hookimpl(hookwrapper = True)
def pytest_make_collect_report(collector):
    before = _device_route()  # a conftest.py below may have set one by now
    outcome = yield
    if not isinstance(collector, pytest.Module):
        return
    changed = device_route_changes(before, _device_route())
    if not changed:
        return
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    report = outcome.get_result()
    report.outcome = "failed"
    report.longrepr = (
        f"{collector.nodeid} changed the device route for every later test while it was imported "
        f"({'; '.join(changed)}). Set it only inside a test (monkeypatch.setenv) or a child's env=, "
        "or restore it once the import that needs it is done."
    )


def skip_on_request_runs(config, items):
    """CI passes an -m of its own, which replaces the `not slow` of pyproject.toml."""
    expression = config.getoption("markexpr")
    if "slow" in expression or "on_request" in expression:
        return
    for item in items:
        if item.get_closest_marker("on_request"):
            item.add_marker(pytest.mark.skip(reason = "on request: -m 'slow or not slow'"))


@pytest.hookimpl(trylast = True)
def pytest_collection_modifyitems(config, items):
    skip_on_request_runs(config, items)
    from shard_split import select
    from xdist_group_check import check

    select(config, items)
    check(config, items)


class _ScansEachFolderOnce:
    """pytest scans a folder again for each file named in it: 426 names out of 2,700 files took minutes."""

    @pytest.hookimpl(wrapper = True, optionalhook = True)
    def pytest_collect_directory(self, path, parent):
        folder = yield
        if folder is not None:
            scan, found = folder.collect, []

            def collect():
                if not found:
                    found.append(list(scan()))
                return found[0]

            folder.collect = collect
        return folder


def pytest_configure(config):
    # A conftest.py's own hook is not called for the folder it is in.
    config.pluginmanager.register(_ScansEachFolderOnce(), "scans_each_folder_once")


def _has_real_accelerator() -> bool:
    """Call before spoofs; a test reads this AST for the name."""
    from real_accelerator import has_real_accelerator
    return has_real_accelerator()


def _preload_device_type(package: str, prereqs: tuple[str, ...] = ()) -> bool:
    target = f"{package}.device_type"
    if target in sys.modules:
        return True
    pkg_spec = importlib.util.find_spec(package)
    if pkg_spec is None or not pkg_spec.submodule_search_locations:
        return False
    pkg_path = pkg_spec.submodule_search_locations[0]

    skeleton_already = package in sys.modules
    if not skeleton_already:
        skel = types.ModuleType(package)
        skel.__path__ = [pkg_path]
        skel.__spec__ = pkg_spec
        skel.__package__ = package
        sys.modules[package] = skel

    try:
        for prereq in prereqs:
            full = f"{package}.{prereq}"
            if full in sys.modules:
                continue
            prereq_path = os.path.join(pkg_path, f"{prereq}.py")
            prereq_spec = importlib.util.spec_from_file_location(full, prereq_path)
            prereq_mod = importlib.util.module_from_spec(prereq_spec)
            sys.modules[full] = prereq_mod
            prereq_spec.loader.exec_module(prereq_mod)

        device_type_path = os.path.join(pkg_path, "device_type.py")
        dt_spec = importlib.util.spec_from_file_location(target, device_type_path)
        dt_mod = importlib.util.module_from_spec(dt_spec)
        sys.modules[target] = dt_mod

        import torch

        _orig_is_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: True  # type: ignore[assignment]
        try:
            dt_spec.loader.exec_module(dt_mod)
        finally:
            torch.cuda.is_available = _orig_is_avail
    except Exception:
        sys.modules.pop(target, None)
        return False
    finally:
        if not skeleton_already:
            sys.modules.pop(package, None)

    return True


def _patch_torch_cuda_for_import() -> None:
    try:
        import torch.cuda.memory as _cuda_memory  # type: ignore
        _cuda_memory.mem_get_info = lambda *a, **k: (60 * 1024**3, 80 * 1024**3)
    except Exception:
        pass
    try:
        import torch
        torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
        torch.cuda.is_bf16_supported = lambda *a, **k: True
    except Exception:
        pass


def _install_device_type_stub(name: str) -> None:
    stub = types.ModuleType(name)
    stub.DEVICE_TYPE = "cuda"
    stub.DEVICE_TYPE_TORCH = "cuda"
    stub.DEVICE_COUNT = 1
    stub.ALLOW_PREQUANTIZED_MODELS = False
    stub.is_hip = lambda: False
    stub.get_device_type = lambda: "cuda"
    stub.get_device_count = lambda: 1
    stub.device_synchronize = lambda *a, **k: None
    stub.device_empty_cache = lambda *a, **k: None
    stub.device_is_bf16_supported = lambda *a, **k: False
    stub.arch_lacks_bf16 = lambda arch: (
        str(arch or "").split(":", 1)[0].strip().lower().startswith("gfx10")
    )
    stub.arch_lacks_buffer_ops = lambda arch: (
        str(arch or "").split(":", 1)[0].strip().lower().startswith("gfx101")
    )
    stub.apply_gfx101x_triton_workaround = lambda *a, **k: False
    stub.gfx101x_triton_workaround_applied = lambda: False
    stub.hip_visible_archs = lambda: []
    stub.cuda_visible_capabilities = lambda *a, **k: []
    stub.cuda_gate_capabilities = lambda: []
    stub.cuda_current_capability = lambda: None
    stub.cuda_bf16_capability = lambda: None
    stub.distributed_launch = lambda: False
    stub.apply_pre_volta_compile_workaround = lambda *a, **k: False
    stub.hip_current_arch = lambda: ""
    stub.arch_breaks_compile = lambda arch: False
    stub.cuda_order_mismatch_names = lambda: []
    stub.xpu_supports_native_bf16 = lambda: True
    stub.zoo_shares_xpu_bf16 = lambda: False
    sys.modules[name] = stub


def _preimport_bitsandbytes() -> None:
    """Must precede CPU torch's CUDA spoof."""
    try:
        import bitsandbytes
    except Exception:
        pass


if not _has_real_accelerator():
    _preimport_bitsandbytes()
    if not _preload_device_type("unsloth_zoo", prereqs = ("utils",)):
        _install_device_type_stub("unsloth_zoo.device_type")
    if not _preload_device_type("unsloth"):
        _install_device_type_stub("unsloth.device_type")
    _patch_torch_cuda_for_import()


def _apply_upstream_import_fixes_for_tests() -> None:
    try:
        import unsloth  # noqa: F401  # runs unsloth/import_fixes.py
    except Exception:
        pass


_apply_upstream_import_fixes_for_tests()


def _avx2_gets_its_own_compile_cache() -> None:
    """Loops cached for AVX512 skip elements on AVX2. Only Unsloth's CPU path asks for this; the tests load the GPU path."""
    fixes = sys.modules.get("unsloth.import_fixes")
    if fixes is not None:
        fixes.separate_avx2_compile_cache()


_avx2_gets_its_own_compile_cache()


def _torchao_lost_a_class_of_peft() -> bool:
    if "unsloth.import_fixes" not in sys.modules or not importlib.util.find_spec("torchao"):
        return False
    try:
        return bool(sys.modules["unsloth.import_fixes"]._peft_torchao_tensor_subclasses()[1])
    except Exception:
        return False


def _spawned_processes_get_the_fixes() -> None:
    """`import unsloth` repairs this process only, and many spawned ranks load single files of it."""
    fixes = []
    shim = sys.modules.get("unsloth.bnb_shim")
    if shim is not None and shim.is_active():
        fixes.append("bitsandbytes")
    if _torchao_lost_a_class_of_peft():
        fixes.append("peft_torchao")
    if fixes:
        os.environ["TEST_RANK_FIXES"] = ",".join(fixes)
        path = [
            str(_pathlib.Path(__file__).resolve().parent / "_spawned_ranks"),
            os.environ.get("PYTHONPATH"),
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, path))


_spawned_processes_get_the_fixes()


@pytest.fixture(scope = "session")
def _kernel_lock_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("kernel-locks"))


@pytest.fixture(autouse = True)
def _isolated_kernel_install_locks(monkeypatch, _kernel_lock_dir):
    # Not the real install lock.
    monkeypatch.setenv("UNSLOTH_KERNEL_LOCK_DIR", _kernel_lock_dir)


if os.environ.get("UNSLOTH_TEST_RANK_ZYGOTE") == "1":
    import rank_zygote
    rank_zygote.install()
else:
    import spawned_exit
    spawned_exit.install()
