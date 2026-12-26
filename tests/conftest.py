# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pre-load unsloth_zoo.device_type with torch.cuda.is_available mocked, so its @cache captures cuda."""

from __future__ import annotations

# Must run before torch is imported anywhere below, so it is not a fixture.
import importlib.util as _ilu  # noqa: E402
import pathlib as _pathlib  # noqa: E402

_iso = _pathlib.Path(__file__).resolve()
for _up in _iso.parents:
    _candidate = _up / "tests" / "_shared" / "compile_cache_isolation.py"
    if _candidate.is_file():
        _spec = _ilu.spec_from_file_location("_unsloth_compile_cache_isolation", _candidate)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)  # sets the env vars on import
        break

_amx = _iso.parents[1] / "unsloth" / "_onednn_amx_env.py"
if _amx.is_file():
    _spec = _ilu.spec_from_file_location("_unsloth_onednn_amx_env", _amx)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.install()

# One CPU share per xdist worker, set before torch import or each worker's OpenMP pool spans the
# machine; an explicit thread setting wins; loaded by path, as tests/_shared is not on sys.path.
import os as _os  # noqa: E402

# The suite predates the CPU training backend: a GPU-less runner must keep refusing `import unsloth`
# (so GPU-path tests skip there, as before) and stubbed-torch tests must not inherit this host's
# CPU-fallback answer. tests/test_cpu_backend_init.py removes it to exercise the backend itself.
_os.environ.setdefault("UNSLOTH_DISABLE_CPU_FALLBACK", "1")

_share_path = _iso.parent / "_shared" / "xdist_cpu_share.py"
if _share_path.is_file():
    _spec = _ilu.spec_from_file_location("xdist_cpu_share", _share_path)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.apply(_os.environ)

# --- shared test helpers on sys.path -----------------------------------------------
# tests/_shared holds no package marker and pytest only puts a *test file's* own
# directory on sys.path, so tests/python/, tests/studio/install/ and tests/security/
# cannot reach it by import. Adding it here (this conftest is collected for anything
# under tests/) is what lets all four levels share one module rather than each growing
# a private copy -- see tests/_shared/unsloth_pwsh_runner.py for the case that forced it.
import sys as _sys  # noqa: E402

_shared_dir = _iso.parent / "_shared"
if _shared_dir.is_dir() and str(_shared_dir) not in _sys.path:
    _sys.path.insert(0, str(_shared_dir))

# pytest 9.2's monkeypatch deletes a torch config entry on undo instead of restoring it; see torch_config_guard.py.
from torch_config_guard import install_monkeypatch_fix  # noqa: E402

install_monkeypatch_fix()

import importlib.util
import os
import sys
import threading
import types

import pytest

# A test that hides nvidia-smi to fake a CPU host must not find the real GPUs through NVML.
os.environ.setdefault("UNSLOTH_NVIDIA_LIBRARY_PROBE", "0")
# A fake CPU host must not take the Vulkan route through this machine's real GPUs.
os.environ.setdefault("UNSLOTH_VULKAN_DEVICE_PROBE", "0")
# Installer tests mock subprocess, not downloads: never fetch the HNSW pair into this venv.
os.environ.setdefault("RAG_VEC_ANN_AUTO_INSTALL", "0")


_TESTS_PACKAGE_BEFORE = pytest.StashKey[tuple]()
_REPO_TESTS_INIT = os.path.realpath(os.path.join(os.path.dirname(__file__), "__init__.py"))


def _tests_package_origin() -> str | None:
    import importlib.machinery
    spec = importlib.machinery.PathFinder.find_spec("tests", list(sys.path))
    return getattr(spec, "origin", None)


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
    """A test that leaves a global optimizer / nn.Module hook from a module that cannot be imported (a file executed
    under a private name) errors at its own teardown, and the hook is removed: a later compiled optimizer step in the
    worker would inline it and fail to import it. After the fixtures, so a monkeypatched sys.modules is restored.
    See tests/_shared/global_hook_guard.py."""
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
    # studio/backend (put first on sys.path by the CLI) holds another `tests` package: left there, later spawn
    # children in the worker cannot import `tests.<file>`. Checked once monkeypatch has been undone.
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
    # Restore rather than fail: Studio's helpers put studio/backend on sys.path by design.
    sys.path[:] = [p for p in sys.path if p in before]


@pytest.fixture(autouse = True)
def _contain_installer_venv_root(tmp_path_factory, monkeypatch):
    """Imported in the body because tests/_shared is added to sys.path further down this file."""
    from installer_venv_root import contain_installer_venv_root
    contain_installer_venv_root(monkeypatch, tmp_path_factory)


@pytest.fixture(autouse = True)
def _no_deleted_torch_config_entries():
    """A test that leaves a dynamo / inductor config entry deleted errors at its own teardown; see
    tests/_shared/torch_config_guard.py."""
    from torch_config_guard import check_after_test, install_delete_recorder

    install_delete_recorder()
    yield
    check_after_test()


@pytest.fixture(autouse = True)
def _no_leftover_unsloth_trainer_stand_in():
    """A test that leaves a stand-in for unsloth.trainer in sys.modules errors at its own teardown; see
    tests/_shared/module_identity_guard.py."""
    from module_identity_guard import after_test, before_test

    before_test()
    yield
    after_test()


@pytest.fixture(autouse = True)
def _no_leftover_torch_function_mode():
    """A test that leaves a default device or TorchFunctionMode active (set_default_device("meta") restored
    with set_default_device(<cpu>) keeps a DeviceContext pushed) makes later tests in its worker see a
    mode: offload_layers then refuses its windows. Fail the leaking test at its teardown and pop the mode."""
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


_MAIN_TORCH_THREADS: list = []  # [count, setter], recorded at the first test that finds torch imported


@pytest.fixture(autouse = True)
def _main_torch_threads_reasserted():
    """Re-set this worker's torch thread count after every test. torch.set_num_threads on any thread
    (CpuStepEngine's worker sets its own) also stores ATen's process-wide count, and every Inductor CPU
    kernel module re-initialises the calling thread from that count on its first call. A flex_attention
    kernel sizes its per-thread scratch for the count it was compiled with, so a later call that runs
    wider overruns the heap and aborts the worker (tests/test_gemma3_generate_off_flex.py after
    tests/test_cpu_optimizer_step_ga_stage_cap.py). Calling it from the main thread rewrites both."""
    torch = sys.modules.get("torch")
    if torch is None or not hasattr(torch, "get_num_threads"):
        yield
        return
    if not _MAIN_TORCH_THREADS:
        # Only OpenMP keeps a per-thread count; the native backend fixes its one count on the first set call.
        try:
            openmp = "parallel backend: OpenMP" in torch.__config__.parallel_info()
        except Exception:
            openmp = False
        _MAIN_TORCH_THREADS.extend(
            (torch.get_num_threads(), torch.set_num_threads if openmp else None)
        )
    yield
    count, set_num_threads = _MAIN_TORCH_THREADS
    # Only on a leak: set_num_threads also starts ATen's pthreadpool, native threads the gloo tests then fork.
    if set_num_threads is not None and (
        torch.get_num_threads() != count or _fresh_thread_torch_threads(torch) != count
    ):
        set_num_threads(count)


_Thread = (
    threading.Thread
)  # bound now: a test's monkeypatched threading.Thread may still be in place at teardown


def _fresh_thread_torch_threads(torch) -> int:
    """The count a newly started thread takes: ATen's process-wide value, which the main thread cannot read."""
    out = []
    probe = _Thread(target = lambda: out.append(torch.get_num_threads()))
    probe.start()
    probe.join()
    return out[0] if out else -1


@pytest.fixture(autouse = True)
def _fresh_parallel_layout():
    """unsloth.models.tp_env reads the UNSLOTH_TP_SIZE / UNSLOTH_PARALLEL layout once per process. A test
    that read it under another environment would hand every later test in its worker that stale layout,
    so each test starts with it unread. Only when the module is already imported: no unsloth import here."""
    tp_env = sys.modules.get("unsloth.models.tp_env")
    if tp_env is not None:
        tp_env._reset_env_layout()


@pytest.fixture(autouse = True)
def _fresh_new_mapper_cache():
    """Reset loader_utils' process-wide mapper cache; never imports unsloth."""
    loader_utils = sys.modules.get("unsloth.models.loader_utils")
    if loader_utils is not None and hasattr(loader_utils, "_NEW_MAPPER_CACHE"):
        loader_utils._NEW_MAPPER_CACHE["entry"] = None


@pytest.fixture(autouse = True)
def _fresh_bitsandbytes_overrides():
    """Reset bitsandbytes' process-wide overrides if it is already loaded; never imports it."""
    optimizer = sys.modules.get("bitsandbytes.optim.optimizer")
    manager = getattr(getattr(optimizer, "GlobalOptimManager", None), "_instance", None)
    if manager is not None:
        manager.initialize()


@pytest.fixture(autouse = True)
def _mode_switch_env_restored():
    """Undo the env writes of for_inference / for_training so the next test in the worker does not inherit them."""
    names = ("UNSLOTH_RETURN_LOGITS", "UNSLOTH_RETURN_HIDDEN_STATES")
    before = {name: os.environ.get(name) for name in names}
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


# The variables that pick unsloth's device route. Every test in a worker, and every interpreter it spawns,
# inherits them, so a test module that sets one while it is collected decides the route for all of them
# (tests/test_pp_native_fused_ce.py once left UNSLOTH_FORCE_CPU=1: 14 tests elsewhere in its shard failed).
_DEVICE_ROUTE_ENV = (
    "UNSLOTH_FORCE_CPU",
    "UNSLOTH_ALLOW_CPU",
    "UNSLOTH_DISABLE_CPU_FALLBACK",
    "UNSLOTH_FORCE_GPU_PATH",
    "CUDA_VISIBLE_DEVICES",
    "ZE_AFFINITY_MASK",
)
_DEVICE_ROUTE_AT_START = {name: os.environ.get(name) for name in _DEVICE_ROUTE_ENV}


def device_route_changes(
    before: dict,
    after: dict,
    platform = sys.platform,
) -> list[str]:
    def hides_on_windows(
        name,
    ):  # `import unsloth` turns "" into "-1" there: no GPU, before and after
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
    """Fails the collection of a test module that leaves a device route variable changed, and puts it back."""
    outcome = yield
    if not isinstance(collector, pytest.Module):
        return
    changed = device_route_changes(
        _DEVICE_ROUTE_AT_START, {name: os.environ.get(name) for name in _DEVICE_ROUTE_ENV}
    )
    if not changed:
        return
    for name, value in _DEVICE_ROUTE_AT_START.items():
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


@pytest.hookimpl(trylast = True)
def pytest_collection_modifyitems(config, items):
    """After xdist tags grouped tests; see tests/_shared/xdist_group_check.py; then UNSLOTH_TEST_SPLIT."""
    from shard_split import select
    from xdist_group_check import check

    select(config, items)
    check(config, items)


def _has_real_accelerator() -> bool:
    """Calls the probe before any spoof; the name is pinned by a test that reads this file's AST."""
    from real_accelerator import has_real_accelerator
    return has_real_accelerator()


def _preload_device_type(package: str, prereqs: tuple[str, ...] = ()) -> bool:
    """Mocks is_available() True so @cache captures cuda; prereqs first; False if unimportable."""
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
    """Stub torch.cuda import probes (DEVICE_TYPE=cuda) with Ampere values; tests run on CPU."""
    try:
        import torch.cuda.memory as _cuda_memory  # type: ignore

        # Zero free is an exhausted card, which callers treat as fatal.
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
    # gfx101x (RDNA1) only; gfx103x (RDNA2) must not match.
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
    """Import bitsandbytes before the CUDA spoof; inside it, a CPU-only torch raises AttributeError."""
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        pass


if not _has_real_accelerator():
    _preimport_bitsandbytes()
    if not _preload_device_type("unsloth_zoo", prereqs = ("utils",)):
        _install_device_type_stub("unsloth_zoo.device_type")
    if not _preload_device_type("unsloth"):
        _install_device_type_stub("unsloth.device_type")
    _patch_torch_cuda_for_import()


# Import unsloth to apply its import-time upstream-drift fixes; ImportError is swallowed.


def _apply_upstream_import_fixes_for_tests() -> None:
    try:
        import unsloth  # noqa: F401  # runs unsloth/import_fixes.py
    except Exception:
        pass


_apply_upstream_import_fixes_for_tests()


def _spawned_processes_get_the_stand_in() -> None:
    """Without the bitsandbytes package, `import unsloth` puts its stand-in into this process only."""
    shim = sys.modules.get("unsloth.bnb_shim")
    if shim is not None and shim.is_active():
        path = [
            str(_pathlib.Path(__file__).resolve().parent / "_spawned_ranks"),
            os.environ.get("PYTHONPATH"),
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, path))


_spawned_processes_get_the_stand_in()


@pytest.fixture(scope = "session")
def _kernel_lock_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("kernel-locks"))


@pytest.fixture(autouse = True)
def _isolated_kernel_install_locks(monkeypatch, _kernel_lock_dir):
    # Tests never take (or create) the environment's real kernel install locks.
    monkeypatch.setenv("UNSLOTH_KERNEL_LOCK_DIR", _kernel_lock_dir)


# Gloo ranks fork from a zygote that already ran this file and imported unsloth.
if os.environ.get("UNSLOTH_TEST_RANK_ZYGOTE") == "1":
    import rank_zygote
    rank_zygote.install()
else:
    import spawned_exit
    spawned_exit.install()
