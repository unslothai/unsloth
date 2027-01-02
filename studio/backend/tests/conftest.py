# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Must precede torch import.
import importlib.util as _ilu  # noqa: E402
import pathlib as _pathlib  # noqa: E402

_iso = _pathlib.Path(__file__).resolve()
for _up in _iso.parents:
    _candidate = _up / "tests" / "_shared" / "compile_cache_isolation.py"
    if _candidate.is_file():
        _spec = _ilu.spec_from_file_location("_unsloth_compile_cache_isolation", _candidate)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        break

_amx = _iso.parents[3] / "unsloth" / "_onednn_amx_env.py"
if _amx.is_file():
    _spec = _ilu.spec_from_file_location("_unsloth_onednn_amx_env", _amx)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.install()

import collections
import contextlib
import errno
import functools
import itertools
import os
import shutil
import socketserver
import sys
import tempfile
import threading
import types
from pathlib import Path

import pytest

_importorskip = pytest.importorskip


@functools.wraps(_importorskip)
def _importorskip_no_stand_in(modname, *args, **kwargs):
    __tracebackhide__ = True
    module = _importorskip(modname, *args, **kwargs)
    held = sys.modules.get("triton") if modname.partition(".")[0] == "triton" else None
    if getattr(held, "__name__", None) == "unsloth_zoo.stubs.triton_stub":
        raise pytest.skip.Exception(
            "needs triton, this is unsloth_zoo's stand-in", allow_module_level = True
        )
    return module


pytest.importorskip = _importorskip_no_stand_in

_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))
# Last, so no helper hides a real module.
if str(_backend_root / "tests") not in sys.path:
    sys.path.append(str(_backend_root / "tests"))

os.environ.setdefault("UNSLOTH_STUDIO_PDF_WORKER", "0")

# Import real loggers package before a test stub takes its slot.
try:
    import loggers  # noqa: E402
except ImportError:
    pass
else:
    assert hasattr(loggers, "__path__"), (
        f"the 'loggers' slot holds a non-package ({loggers!r}); a ModuleType stub from some "
        "test module got there first, so `from loggers.media_progress import ...` will fail"
    )

for _up in Path(__file__).resolve().parents:
    _repo_shared = _up / "tests" / "_shared"
    if (_repo_shared / "growth.py").is_file():
        if str(_repo_shared) not in sys.path:
            sys.path.insert(0, str(_repo_shared))
        break

# Must precede torch import or driver load.
import hidden_gpu_guard  # noqa: E402

hidden_gpu_guard.install()

# pytest 9.2 monkeypatch undo deletes torch config entries.
from torch_config_guard import install_monkeypatch_fix  # noqa: E402

install_monkeypatch_fix()

# Import psutil before tests fake win32.
try:
    import psutil  # noqa: E402,F401
except ImportError:
    pass

from mkl_first_call import install as _settle_mkl_vector_math  # noqa: E402

_settle_mkl_vector_math()

# serve_forever polls for shutdown every 0.5 s by default; tests stopping one waited that long.
socketserver.BaseServer.serve_forever.__defaults__ = (0.02,)

if os.environ.get("UNSLOTH_BACKEND_READS"):
    pytest_plugins = ("backend_reads",)

# Lets CPU-only test hosts import unsloth_zoo.
os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
# unsloth_zoo needs this to import; mirrors run.py and main.py.
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
# Load-time check would disable Triton on fake CUDA cards.
os.environ.setdefault("UNSLOTH_TRITON_GUARD", "0")
# `import unsloth` under a faked GPU would leak its bitsandbytes stand-in into later PEFT tests.
if sys.platform != "win32":
    os.environ.setdefault("UNSLOTH_BNB_SHIM", "0")
# Avoid real pip installs for attention backends.
os.environ.setdefault("UNSLOTH_DIFFUSION_ATTENTION_INSTALL", "0")
os.environ.setdefault("UNSLOTH_STUDIO_DISABLE_DEVICE_PROBE", "1")
os.environ.setdefault("UNSLOTH_NVIDIA_LIBRARY_PROBE", "0")
os.environ.setdefault("UNSLOTH_VULKAN_DEVICE_PROBE", "0")
os.environ.setdefault("UNSLOTH_SETTLE_DELAY_S", "0")
# Placement tests plan for made-up cards; a Windows test machine has its own page file.
os.environ.setdefault("UNSLOTH_DIFFUSION_WINDOWS_COMMIT_BLOCKS", "0")


@pytest.fixture(scope = "session")
def _studio_home_root(tmp_path_factory):
    """Session-wide: per-test mktemp is quadratic."""
    return tmp_path_factory.mktemp("studio_homes")


_studio_home_counter = itertools.count()


@pytest.fixture(scope = "session")
def _skills_home_root(tmp_path_factory):
    return tmp_path_factory.mktemp("skills_homes")


_skills_home_counter = itertools.count()


@pytest.fixture(params = [True])
def readable_pagemap(request):
    """tools.py clears PR_SET_DUMPABLE process-wide, which makes /proc/self/pagemap unreadable."""
    if not sys.platform.startswith("linux"):
        yield request.param
        return
    import ctypes

    prctl = ctypes.CDLL(None, use_errno = True).prctl
    before = prctl(3, 0, 0, 0, 0)  # PR_GET_DUMPABLE
    prctl(4, int(request.param), 0, 0, 0)  # PR_SET_DUMPABLE
    try:
        yield request.param
    finally:
        prctl(4, before, 0, 0, 0)


@pytest.fixture
def one_plan_per_load(monkeypatch):
    """Hand-set values are not compared with Auto's."""
    monkeypatch.setenv("UNSLOTH_OWN_VALUES_AS_AUTO", "0")


@pytest.fixture
def tmp_cache_home_allowed(monkeypatch, tmp_path_factory):
    from hub.storage import scan_folders

    base = os.path.realpath(str(tmp_path_factory.getbasetemp()))
    real = scan_folders.is_denied_system_path

    def is_denied_system_path(path):
        return False if scan_folders.is_within_any(path, [base]) else real(path)

    monkeypatch.setattr(scan_folders, "is_denied_system_path", is_denied_system_path)


@pytest.fixture
def tmp_grants_allowed(monkeypatch, tmp_path_factory):
    from storage import studio_db

    base = os.path.realpath(str(tmp_path_factory.getbasetemp()))
    real = studio_db.is_denied_system_path

    def is_denied_system_path(path):
        try:
            inside = os.path.commonpath([base, path]) == base
        except ValueError:
            inside = False
        return False if inside else real(path)

    monkeypatch.setattr(studio_db, "is_denied_system_path", is_denied_system_path)


@pytest.fixture(scope = "session", autouse = True)
def _plain_structlog_tracebacks():
    try:
        import structlog
        from structlog import _config as structlog_config
    except ImportError:
        yield
        return
    renderer_cls = structlog.dev.ConsoleRenderer
    plain = structlog.dev.plain_traceback
    # reset_defaults() shallow-copies the builtin list, reviving its renderer.
    candidates = [
        *getattr(structlog_config, "_BUILTIN_DEFAULT_PROCESSORS", ()),
        *structlog.get_config()["processors"],
    ]
    renderers = list({id(p): p for p in candidates if isinstance(p, renderer_cls)}.values())
    # structlog 24.1 to 25.4 lack 25.5's public property.
    attr = (
        "exception_formatter"
        if isinstance(getattr(renderer_cls, "exception_formatter", None), property)
        else "_exception_formatter"
    )
    previous = [
        (renderer, getattr(renderer, attr)) for renderer in renderers if hasattr(renderer, attr)
    ]
    for renderer, _ in previous:
        setattr(renderer, attr, plain)

    try:
        yield
    finally:
        for renderer, formatter in previous:
            setattr(renderer, attr, formatter)


@functools.lru_cache(maxsize = 1)
def _unsloth_zoo_installed() -> bool:
    from importlib.metadata import PackageNotFoundError, version
    try:
        version("unsloth_zoo")
    except PackageNotFoundError:
        return False
    return True


def pytest_make_parametrize_id(val, argname):
    """pytest puts the test id into PYTEST_CURRENT_TEST, where Windows allows 32,767 characters."""
    return argname if isinstance(val, (str, bytes)) and len(val) > 1000 else None


@pytest.hookimpl(wrapper = True)
def pytest_make_collect_report(collector):
    report = yield
    if isinstance(collector, pytest.Module):
        fake = sys.modules.get("unsloth")
        if fake is not None and getattr(fake, "__spec__", None) is None:
            for name in [n for n in sys.modules if n == "unsloth" or n.startswith("unsloth.")]:
                del sys.modules[name]
    return report


@pytest.fixture(autouse = True)
def _muon_stand_in_without_unsloth():
    if "unsloth.optimizers.muon" in sys.modules or _unsloth_zoo_installed():
        yield
        return
    try:
        from ._muon_stand_in import use_muon_stand_in
    except ImportError:
        from _muon_stand_in import use_muon_stand_in
    with pytest.MonkeyPatch.context() as mp:
        use_muon_stand_in(mp)
        yield


_TORCH_MISSING = "torch" not in sys.modules and _ilu.find_spec("torch") is None

if _TORCH_MISSING:

    @pytest.fixture(autouse = True)
    def _torch_counts_as_installed(monkeypatch):
        from core.inference import torch_free
        monkeypatch.setattr(torch_free, "_torch_spec", object)


@pytest.fixture
def torch_stand_in_where_missing(monkeypatch):
    """The embedding model loader stops without torch (#28091); its tests replace what would use it."""
    if _TORCH_MISSING:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))


@pytest.fixture(autouse = True)
def _a_worker_run_in_a_test_keeps_its_backend_choice_there():
    # Studio's workers choose the CPU backend for their whole process; a test that runs one shares its own.
    before = {name: os.environ.get(name) for name in ("UNSLOTH_FORCE_CPU", "UNSLOTH_ALLOW_CPU")}
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse = True)
def _no_hub_pause_left_by_an_earlier_test(monkeypatch):
    """With one a load takes the file on the disk without asking."""
    module = sys.modules.get("core.inference.hub_pause")
    if module is not None:
        older = set(threading.enumerate()) - {threading.current_thread()}
        note_failure = module.note_failure
        note_answer = module.note_answer

        def _note_failure(*args, **kwargs):
            if threading.current_thread() not in older:
                return note_failure(*args, **kwargs)

        def _note_answer(*args, **kwargs):
            if threading.current_thread() not in older:
                return note_answer(*args, **kwargs)

        monkeypatch.setattr(module, "note_failure", _note_failure)
        monkeypatch.setattr(module, "note_answer", _note_answer)
        module.reset()
    yield
    module = sys.modules.get("core.inference.hub_pause")
    if module is not None:
        module.reset()


@pytest.fixture(autouse = True)
def _no_real_windows_commit_reading(monkeypatch):
    module = sys.modules.get("core.inference.llama_cpp")
    if module is not None and hasattr(module, "_windows_host_commit_headroom_mib"):
        monkeypatch.setattr(module, "_windows_host_commit_headroom_mib", lambda: None)


@pytest.fixture(autouse = True)
def _windows_gpu_listing(monkeypatch, _no_real_cuda_device_query):
    module = sys.modules.get("utils.hardware.nvidia")
    if module is not None:
        monkeypatch.setattr(
            module, "_windows_has_no_nvidia_pci_device", lambda: False, raising = False
        )


@pytest.fixture(autouse = True)
def _no_real_data_recipes_install(monkeypatch):
    try:
        from core.data_recipe import packages
    except ImportError:
        return
    monkeypatch.setattr(packages, "_ready", True)


@pytest.fixture(autouse = True)
def _no_model_list_left_by_another_test():
    module = sys.modules.get("routes.inference")
    if module is not None and hasattr(module, "_CATALOG_CACHE"):
        module._CATALOG_CACHE.pop("listed", None)


@pytest.fixture(autouse = True)
def _no_leaked_archive_ingest_failure(monkeypatch):
    module = sys.modules.get("core.rag.conversation_archive")
    if module is not None and hasattr(module, "_INGEST_FAILED"):
        monkeypatch.setattr(module, "_INGEST_FAILED", False)
        monkeypatch.setattr(module, "_UNREACHABLE", False, raising = False)


@pytest.fixture(autouse = True)
def _no_silent_hub_left_by_another_test(monkeypatch):
    module = sys.modules.get("utils.models.model_config")
    if module is not None and hasattr(module, "_hub_silent_since"):
        monkeypatch.setattr(module, "_hub_silent_since", {})


@pytest.fixture(autouse = True)
def _no_preview_owner_left_by_another_test(monkeypatch):
    module = sys.modules.get("routes.inference")
    if module is not None and hasattr(module, "_preview_resident_ident"):
        monkeypatch.setattr(module, "_preview_resident_ident", None)


@pytest.fixture(autouse = True)
def _no_tool_room_left_by_another_test():
    module = sys.modules.get("core.inference.tools")
    if module is not None and hasattr(module, "_REQUEST_RESULT_BUDGET"):
        module._REQUEST_CONTEXT_TOKENS.set(module._UNSET_CONTEXT_TOKENS)
        module._REQUEST_RESULT_BUDGET.set(None)


@pytest.fixture(autouse = True)
def _dspark_auto_build_gate_open(request):
    module = sys.modules.get("core.inference.llama_cpp")
    backend = getattr(module, "LlamaCppBackend", None)
    if "dspark_auto_build_gate" in request.node.nodeid or not hasattr(
        backend, "_dspark_auto_build_allowed"
    ):
        yield
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            backend, "_dspark_auto_build_allowed", classmethod(lambda cls, binary = None: True)
        )
        yield


@pytest.fixture(autouse = True)
def _no_windows_driver_answer_left_by_another_test():
    module = sys.modules.get("core.inference.llama_cpp")
    answers = getattr(getattr(module, "LlamaCppBackend", None), "_SYSMEM_FALLBACK_RISK", None)
    if answers:
        answers.clear()


@pytest.fixture(autouse = True)
def _no_compile_answer_left_by_another_test():
    """Cached per process: a test posing as Windows would answer for all later ones."""
    module = sys.modules.get("core.inference.diffusion_speed")
    forget = getattr(getattr(module, "torch_compile_runtime_available", None), "cache_clear", None)
    if forget is not None:
        forget()


@pytest.fixture(autouse = True)
def _no_leaked_missing_patch_helpers():
    yield
    module = sys.modules.get("core.inference.diffusion_patch_backend")
    if getattr(module, "_HELPERS", None) == {}:
        module._HELPERS = None


@pytest.fixture
def tool_clock(monkeypatch):
    from types import SimpleNamespace

    from core.inference import tool_loop_controller

    now = [0.0]
    monkeypatch.setattr(tool_loop_controller, "time", SimpleNamespace(perf_counter = lambda: now[0]))
    return now


@pytest.fixture
def safe_torch_swap():
    try:
        import torch as real
    except Exception:  # noqa: BLE001 - the backend shards run without torch
        real = None
    before = set(sys.modules)
    # Own patch: some tests call monkeypatch.undo().
    with pytest.MonkeyPatch.context() as mp:
        for name, start in (
            ("core.inference.video", "_start_compile_prewarm"),
            ("core.inference.diffusion_bg_compile", "start_deferred_prewarm"),
        ):
            if name in sys.modules:
                mp.setattr(sys.modules[name], start, lambda logger = None: False)
        # Process-wide caches: real and fake torch must not share answers.
        from core.inference import diffusion_attention, diffusion_lora_dora, diffusion_sdpa_pin

        mp.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
        mp.setattr(
            diffusion_sdpa_pin, "_KNOWN", dict.fromkeys(diffusion_sdpa_pin._OPERATORS, False)
        )
        # peft cannot import beside a fake torch, and a patch made here would keep the fake in real peft.
        mp.setattr(diffusion_lora_dora, "install", lambda: False)
        yield
    # Modules imported here bound fake torch; re-import them.
    new = [n for n in set(sys.modules) - before if n.startswith(("transformers.", "diffusers."))]
    if any(getattr(sys.modules[n], "__dict__", {}).get("torch", real) is not real for n in new):
        dropped = {name: sys.modules.pop(name) for name in new}
        # Kept lazy packages cache names; forget dropped modules'.
        for package in list(sys.modules.values()):
            if "_class_to_module" not in getattr(package, "__dict__", ()):
                continue
            for attr, value in list(vars(package).items()):
                source = value.__name__ if isinstance(value, types.ModuleType) else None
                if (source or getattr(value, "__module__", None)) in dropped:
                    delattr(package, attr)


@pytest.fixture(autouse = True)
def _no_vae_structural_verdict_cache(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VAE_FUSED_STRUCTURAL_CACHE", "0")


@pytest.fixture(autouse = True)
def _no_stored_vae_decode_plans(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VIDEO_VAE_PLAN_STORE", "0")


def _cuda_device_info_from_the_test_torch():
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    props = getattr(cuda, "get_device_properties", None)
    if props is None or str(getattr(props, "__module__", "") or "").startswith("torch"):
        return []
    try:
        count = int(cuda.device_count())
    except Exception:
        return None
    devices = []
    for ordinal in range(count):
        try:
            p = props(ordinal)
        except Exception:
            devices.append(None)
            continue
        integrated = bool(getattr(p, "is_integrated", False) or getattr(p, "integrated", False))
        devices.append(
            (
                f"0000:{ordinal + 1:02x}:00.0",
                integrated,
                int(getattr(p, "total_memory", 0) or 0),
                str(getattr(p, "name", "") or ""),
            )
        )
    return devices


@pytest.fixture(autouse = True)
def _no_cuda_context_from_a_cpu_test():
    hidden_gpu_guard.attempts.clear()
    yield
    if hidden_gpu_guard.attempts:
        mask, stack = hidden_gpu_guard.attempts[0]
        pytest.fail(
            f"this test initialised CUDA with CUDA_VISIBLE_DEVICES={mask!r} after the run had hidden every GPU. "
            "Fake the device query (torch.cuda, utils.hardware.nvidia.get_cuda_device_info). "
            f"First call:\n{stack}",
            pytrace = False,
        )


@pytest.fixture(autouse = True)
def _no_real_cuda_device_query(monkeypatch):
    try:
        from utils.hardware import nvidia
    except Exception:
        return
    monkeypatch.setattr(
        nvidia, "get_cuda_device_info", _cuda_device_info_from_the_test_torch, raising = False
    )
    monkeypatch.setattr(nvidia, "_CUDA_DEVICE_INFO_CACHE", {}, raising = False)
    monkeypatch.setattr(nvidia, "get_cuda_memory", lambda: None, raising = False)


@pytest.hookimpl(trylast = True)
def pytest_collection_modifyitems(config, items):
    from xdist_group_check import check
    check(config, items)


@pytest.fixture(autouse = True)
def _no_deleted_torch_config_entries():
    from torch_config_guard import check_after_test, install_delete_recorder

    install_delete_recorder()
    yield
    check_after_test()


@pytest.fixture(autouse = True)
def _zoo_without_gdn_decode_kernel(monkeypatch):
    ssm_runtime = sys.modules.get("utils.ssm_runtime")
    if ssm_runtime is None:
        try:
            from utils import ssm_runtime
        except Exception:
            return
    monkeypatch.setattr(ssm_runtime, "_zoo_gdn_decode_kernel_present", lambda: False, raising = False)


@pytest.fixture(autouse = True)
def _sd_cpp_windows_rocm_ignores_the_host_dlls(monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_WINDOWS_ROCM", "1")


@pytest.fixture(autouse = True)
def _cpu_test_host_is_not_a_cpu_only_studio(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")


@pytest.fixture(autouse = True)
def _linux_idle_card_limits(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_USED_MIB", "1024")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_UTIL_PCT", "5")


@pytest.fixture(autouse = True)
def _no_real_codex_release_lookup(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CODEX_CLIENT_VERSION", "0.172.0")


@pytest.fixture(autouse = True)
def _no_real_mxc_drive_aliases(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MXC_DRIVE_ALIAS", "0")


@pytest.fixture(autouse = True)
def _no_sdpa_align_wrapper_left_installed():
    yield
    sdpa_align = sys.modules.get("core.training.diffusion_sdpa_align")
    if sdpa_align is not None and sdpa_align.installed():
        sdpa_align.uninstall_sdpa_align_without_guard()


@pytest.fixture(autouse = True)
def _no_nvfp4_weight_quant_patch_left_installed():
    yield
    weight_quant = sys.modules.get("core.inference.diffusion_nvfp4_weight_quant")
    if weight_quant is not None:
        weight_quant.uninstall_nvfp4_weight_quant_patch()


@pytest.fixture(autouse = True)
def _forget_multigpu_card_names():
    def _forget():
        multigpu = sys.modules.get("core.inference.diffusion_multigpu")
        if multigpu is not None:
            multigpu._NAMES.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_hub_unreachable_verdict(monkeypatch):
    reach = sys.modules.get("core.inference.hub_reachability")
    if reach is not None:
        # clear() alone does not stop a thread that an earlier test left running.
        older = set(threading.enumerate()) - {threading.current_thread()}
        note = reach.note_hub_failure

        def _note_hub_failure(exc, at = None):
            if threading.current_thread() in older:
                return reach.connection_failed(exc)
            return note(exc, at)

        monkeypatch.setattr(reach, "note_hub_failure", _note_hub_failure)

    def _forget():
        reach = sys.modules.get("core.inference.hub_reachability")
        if reach is not None:
            reach._UNREACHABLE.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_hub_gguf_listings():
    def _forget():
        gguf = sys.modules.get("hub.utils.gguf")
        if gguf is not None:
            gguf._hub_listings.clear()
            gguf._hub_rate_limited.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_provider_connections():
    # Setup, not teardown: clients built under test patches keep them.
    provider = sys.modules.get("core.inference.external_provider")
    if provider is None:
        return
    for name, create in (
        ("_http_client", lambda: provider._create_shared_http_client()),
        ("_loopback_http_client", lambda: provider.httpx.AsyncClient(trust_env = False)),
    ):
        transport = getattr(getattr(provider, name, None), "_transport", None)
        if getattr(getattr(transport, "_pool", None), "connections", None):
            setattr(provider, name, create())
    getattr(provider, "_managed_clients", {}).clear()


@pytest.fixture(autouse = True)
def _forget_mcp_discovery_state():
    def _forget():
        client = sys.modules.get("core.inference.mcp_client")
        if client is not None:
            client._tool_cache.clear()
            client._probe_cooloff_until.clear()
            client._probe_refusals.clear()
            if client._mcp_sessions:
                try:
                    client.close_mcp_sessions(all_accounts = True)
                except AttributeError:
                    pass

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _restore_diffusers_active_attention_backend():
    dispatch = sys.modules.get("diffusers.models.attention_dispatch")
    registry = getattr(dispatch, "_AttentionBackendRegistry", None)
    before = getattr(registry, "_active_backend", None)
    yield
    if registry is None:
        dispatch = sys.modules.get("diffusers.models.attention_dispatch")
        registry = getattr(dispatch, "_AttentionBackendRegistry", None)
        if registry is None:
            return
        try:
            before = dispatch.AttentionBackendName(dispatch.DIFFUSERS_ATTN_BACKEND)
        except Exception:
            return
    if getattr(registry, "_active_backend", None) != before:
        registry._active_backend = before


_DYNAMO_PROCESS_KNOBS = ("suppress_errors", "recompile_limit", "cache_size_limit")


def _dynamo_own_knobs(cfg):
    # Own entries only: reading aliases imports torch.
    entries = getattr(cfg, "_config", None) or {}
    return [
        k
        for k in _DYNAMO_PROCESS_KNOBS
        if k in entries and getattr(entries[k], "alias", None) is None
    ]


@pytest.fixture(autouse = True)
def _restore_dynamo_process_knobs():
    dynamo = sys.modules.get("torch._dynamo")
    cfg = getattr(dynamo, "config", None)
    before = {k: getattr(cfg, k) for k in _dynamo_own_knobs(cfg)} if cfg is not None else None
    yield
    if cfg is None:
        dynamo = sys.modules.get("torch._dynamo")
        cfg = getattr(dynamo, "config", None)
        if cfg is None:
            return
        before = {}
        for k in _dynamo_own_knobs(cfg):
            default = cfg._config[k].default
            if isinstance(default, (bool, int)):
                before[k] = default
    for k, v in before.items():
        if getattr(cfg, k, v) != v:
            setattr(cfg, k, v)


@pytest.fixture(autouse = True)
def _uninstall_sdpa_align_wrapper():
    yield
    align = sys.modules.get("core.training.diffusion_sdpa_align")
    if align is not None and align.installed():
        align.uninstall_sdpa_align_without_guard()


_DEVICE_MODULE = "core.inference.diffusion_device"
_modules_seen: dict[str, object] = {}


def _give_back_the_real_device_reader():
    """A module first imported while a test replaces resolve_diffusion_device_target would keep the replacement for good."""
    real = getattr(sys.modules.get(_DEVICE_MODULE), "resolve_diffusion_device_target", None)
    if getattr(real, "__module__", None) != _DEVICE_MODULE or hasattr(real, "__wrapped__"):
        return
    for name in list(_modules_seen):
        if sys.modules.get(name) is not _modules_seen[name]:
            del _modules_seen[name]
    for name, module in list(sys.modules.items()):
        if not name.startswith(("core.", "routes.", "utils.")) or name in _modules_seen:
            continue
        held = getattr(module, "__dict__", None)
        if held is None:
            continue
        if held.get("resolve_diffusion_device_target", real) is not real:
            held["resolve_diffusion_device_target"] = real
        _modules_seen[name] = module


@pytest.hookimpl(wrapper = True, tryfirst = True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        _give_back_the_real_device_reader()


@pytest.fixture(autouse = True)
def _forget_queued_media_requests():
    def _forget():
        video_routes = sys.modules.get("routes.video")
        if video_routes is not None:
            video_routes._VIDEO_QUEUE.clear()
            video_routes._page_outcomes.clear()
            video_routes._admitting.clear()
        video_queue = sys.modules.get("core.inference.video_queue")
        if video_queue is not None:
            video_queue.reset()
        batching = sys.modules.get("core.inference.image_request_batching")
        if batching is not None:
            batching._OPEN.clear()

    _forget()
    yield
    _forget()


def _loaded_modules(*parts):
    names = "\n" + "\n".join(sys.modules) + "\n"
    found = []
    for part in parts:
        at = names.find(part)
        while at >= 0:
            end = names.index("\n", at + 1)
            found.append(sys.modules.get(names[names.rfind("\n", 0, at + 1) + 1 : end]))
            at = names.find(part, end)
    return found


@pytest.fixture(autouse = True)
def _forget_load_budget_snapshots():
    def _forget():
        for module in _loaded_modules("core.inference.diffusion_memory\n"):
            getattr(module, "_LOAD_BUDGET_FRACTIONS", {}).clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_gpu_residents():
    """A model a test left on the GPU belongs to the owner, so another account's request gets a 404."""

    def _forget():
        arbiter = sys.modules.get("core.inference.gpu_arbiter")
        if not hasattr(arbiter, "_media_need_rollback"):
            return
        arbiter._owner = arbiter._owner_account = arbiter._prior_account = None
        for held in ("_residents", "_accounts", "_media_needs", "_media_need_rollback"):
            getattr(arbiter, held).clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_wsl2_pin_switches():
    def _forget():
        for module in _loaded_modules("core.inference.diffusion_memory\n"):
            for switch in ("_WSL2_PIN_REFUSED", "_WSL2_VIDEO_LOAD"):
                event = getattr(module, switch, None)
                if event is not None:
                    event.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_mxc_isolation_settings():
    def _forget():
        settings = sys.modules.get("utils.mxc_isolation_settings")
        if settings is not None:
            settings.forget_cached_setting()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_embedding_device_setting():
    def _forget():
        settings = sys.modules.get("utils.embedding_model_settings")
        if settings is not None:
            settings.forget_cached_embedding_device()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_stt_device_setting():
    def _forget():
        settings = sys.modules.get("utils.stt_device_settings")
        if settings is not None:
            settings.forget_cached_stt_device()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _no_background_sandbox_probes(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_SANDBOX_WARMUP", "1")

    def _forget():
        os_sandbox = sys.modules.get("core.inference.os_sandbox")
        if os_sandbox is not None:
            os_sandbox.forget_tool_isolation()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _no_restricted_region_defaults(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MIRROR_FALLBACK", "0")


@pytest.fixture(autouse = True)
def _isolate_agent_skills(_skills_home_root, monkeypatch):
    from core.inference import skills as _skills

    home = _skills_home_root / f"h{next(_skills_home_counter)}"
    home.mkdir()
    monkeypatch.delenv("UNSLOTH_STUDIO_SKILLS_HOME", raising = False)
    monkeypatch.setattr(_skills, "_owner_home", lambda: home)
    monkeypatch.setattr(_skills, "_BUNDLED_ROOT", ("bundled", home / "bundled-absent"))
    try:
        from routes import inference as _inference_routes
    except Exception:
        return
    monkeypatch.setattr(_inference_routes, "_AGENT_SKILLS_CACHE", {})


@pytest.fixture(autouse = True)
def _contain_installer_venv_root(tmp_path_factory, monkeypatch):
    """Stops test_torchao_select's in-process install_python_stack rewriting the venv manifest."""
    for _up in _iso.parents:
        _shared = _up / "tests" / "_shared"
        if (_shared / "installer_venv_root.py").is_file():
            if str(_shared) not in sys.path:
                sys.path.insert(0, str(_shared))
            break
    else:
        return
    from installer_venv_root import contain_installer_venv_root

    contain_installer_venv_root(monkeypatch, tmp_path_factory)


_HUB_SETTINGS_ENV = (
    "UNSLOTH_STUDIO_HUB_SOURCE",
    "HF_ENDPOINT",
    "HF_DATASETS_SERVER",
    "NO_PROXY",
    "no_proxy",
    "USE_HUB_KERNELS",
)


@pytest.fixture(autouse = True)
def _restore_hub_settings_env():
    saved = {name: os.environ.get(name) for name in _HUB_SETTINGS_ENV}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse = True)
def _reset_gpu_query_cache():
    # Only if already imported: spares import-order tests.
    def _reset():
        gpu_query = sys.modules.get("utils.hardware.gpu_query")
        reset = getattr(gpu_query, "reset", None)
        if reset is not None:
            reset()
        hw = sys.modules.get("utils.hardware.hardware")
        if hw is not None and hasattr(hw, "_last_good_visible_info"):
            with hw._last_good_visible_lock:
                hw._last_good_visible_info.clear()
        amd = sys.modules.get("utils.hardware.amd")
        if amd is not None and hasattr(amd, "_hip_id_map_lock"):
            with amd._hip_id_map_lock:
                amd._hip_id_map_cache = None
        # An /api/system call on a host without a GPU leaves "no GPU" here; memory estimates read it.
        main = sys.modules.get("main")
        if getattr(main, "_system_gpu_cache", None) is not None:
            main._system_gpu_cache = None
        llama = sys.modules.get("core.inference.llama_cpp")
        backend = getattr(llama, "LlamaCppBackend", None)
        if backend is not None and "_NVML_ROWS" in vars(backend):
            backend._NVML_ROWS = []

    _reset()
    yield
    _reset()


@pytest.fixture(autouse = True)
def _restore_fp32_matmul_precision():
    def _get():
        getter = getattr(sys.modules.get("torch"), "get_float32_matmul_precision", None)
        return getter() if getter is not None else None

    before = _get() or "highest"
    yield
    after = _get()
    if after is not None and after != before:
        sys.modules["torch"].set_float32_matmul_precision(before)


@pytest.fixture(autouse = True)
def _one_torch_thread_count():
    yield
    # A CPU render's count reaches later threads but not this one, and AMD CPUs then round differently.
    torch = sys.modules.get("torch")
    if hasattr(torch, "get_num_threads") and hasattr(torch, "set_num_threads"):
        torch.set_num_threads(torch.get_num_threads())


@pytest.fixture(autouse = True)
def _reset_media_import_window(monkeypatch):
    warm = sys.modules.get("utils.torch_warmup")
    if warm is not None and hasattr(warm, "_media_import_claimed"):
        monkeypatch.setattr(warm, "_media_import_claimed", False)
        monkeypatch.setattr(warm, "_media_import_owner", None)


@pytest.fixture(autouse = True)
def _isolate_studio_home(_studio_home_root, monkeypatch):
    home = _studio_home_root / f"home-{next(_studio_home_counter)}"
    home.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
    for module in _loaded_modules("\nstorage.", "\nhub.storage."):
        if hasattr(module, "_schema_ready"):
            monkeypatch.setattr(module, "_schema_ready", set())


def _drain_sandbox_movers(timeout: float = 30.0) -> None:
    import threading

    from .thread_drain import join_when_started
    for thread in threading.enumerate():
        if thread.name == "sandbox-migrate" and not join_when_started(thread, timeout = timeout):
            raise RuntimeError("a background sandbox migration did not finish within 30s")


@pytest.fixture(autouse = True)
def _no_sandbox_mover_outlives_its_test(monkeypatch):
    # monkeypatch makes sandbox movers drain before HOME is restored.
    _drain_sandbox_movers()
    yield
    _drain_sandbox_movers()


_REAL_WAITS = tuple((cls, cls.wait) for cls in (threading.Condition, threading.Event))


@pytest.fixture(autouse = True)
def _no_token_count_outlives_its_test(monkeypatch):
    yield
    ledger = getattr(sys.modules.get("core.inference.usage_cap"), "_ledger", None)
    if ledger is None or not ledger._threads:
        return
    with pytest.MonkeyPatch.context() as real:
        # Some tests make every wait raise, and their patches are still in place here.
        for cls, wait in _REAL_WAITS:
            real.setattr(cls, "wait", wait)
        # Twice: a call cancelled while it opens books its refund from the ledger thread.
        for _ in range(2):
            ledger.submit(lambda: None).result(timeout = 30)


@pytest.fixture(autouse = True)
def _no_encoder_kernel_check_outlives_its_test(monkeypatch):
    """Its thread looks the check up when it starts, so a late one calls the stand-in of the next test."""
    yield
    if "core.inference.diffusion_te_fused" in sys.modules:
        from .thread_drain import join_when_started
        for thread in threading.enumerate():
            if thread.name == "unsloth-te-kernels" and not join_when_started(thread, timeout = 60):
                raise RuntimeError("a text encoder kernel check did not finish within 60s")


@pytest.fixture(autouse = True)
def _no_idle_gc_outlives_its_test():
    """A media load collects garbage a moment later, which would stop a later test for a second."""
    yield
    settle = sys.modules.get("core.inference.diffusion_gc_settle")
    if settle is not None and settle._STATE[0]:
        with settle._LOCK:
            settle._STATE[0] = False
            if settle._HOLD[0] == 0:
                settle._give_threshold_back_locked()


@pytest.fixture(autouse = True)
def _no_crash_watchdog_outlives_its_test(monkeypatch):
    llama = sys.modules.get("core.inference.llama_cpp")
    backend = getattr(llama, "LlamaCppBackend", None)
    if backend is None:
        yield
        return
    armed = []
    start = backend._start_mtp_crash_watchdog

    @functools.wraps(start)
    def _tracked(self):
        armed.append(self)
        return start(self)

    monkeypatch.setattr(backend, "_start_mtp_crash_watchdog", _tracked)
    yield
    for armed_backend in armed:
        armed_backend._stop_mtp_crash_watchdog()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "allow_network: let this test make non-loopback connections (see _no_outbound_network)",
    )
    config.addinivalue_line(
        "markers",
        "stages_switch_waiter: this test leaves routes.inference._auto_switch_waiters populated "
        "on purpose (see the autouse fixture in test_openai_auto_switch.py)",
    )


def pytest_addoption(parser):
    group = parser.getgroup(
        "unsloth-e2e",
        "Unsloth Studio end-to-end test options",
    )
    group.addoption(
        "--unsloth-model",
        action = "store",
        default = None,
        help = (
            "GGUF model id used when starting a server for e2e tests. "
            "Ignored if UNSLOTH_E2E_BASE_URL is set. Overrides "
            "UNSLOTH_E2E_MODEL env var. Defaults to test_studio_api.py's "
            "DEFAULT_MODEL."
        ),
    )
    group.addoption(
        "--unsloth-gguf-variant",
        action = "store",
        default = None,
        help = (
            "GGUF variant used when starting a server for e2e tests. "
            "Ignored if UNSLOTH_E2E_BASE_URL is set. Overrides "
            "UNSLOTH_E2E_VARIANT env var. Defaults to test_studio_api.py's "
            "DEFAULT_VARIANT."
        ),
    )


@pytest.fixture(scope = "session", autouse = True)
def _isolate_xet_health_home(tmp_path_factory):
    """Session scope: studio_server's os.environ snapshot misses later HF_HOME."""
    from _pytest.monkeypatch import MonkeyPatch

    from huggingface_hub import constants as hf_constants

    mp = MonkeyPatch()
    mp.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path_factory.mktemp("studio_home_session")))
    # Pin hub paths first, or E2E server gets empty cache and token store.
    mp.setenv("HF_HUB_CACHE", hf_constants.HF_HUB_CACHE)
    mp.setenv("HF_TOKEN_PATH", hf_constants.HF_TOKEN_PATH)
    xet_cache = getattr(hf_constants, "HF_XET_CACHE", None)
    if xet_cache:
        mp.setenv("HF_XET_CACHE", xet_cache)
    mp.setenv("HF_HOME", str(tmp_path_factory.mktemp("xet_health_home")))
    yield
    mp.undo()


@pytest.fixture(autouse = True)
def _isolate_xet_health_state():
    # Bare unsloth_zoo import raises on CPU-only hosts.
    from utils.hf_xet_fallback import _load_optional

    hf_xet_health = _load_optional("unsloth_zoo.hf_xet_health")
    if hf_xet_health is None:
        yield
        return
    hf_xet_health.clear_xet_health()
    yield
    hf_xet_health.clear_xet_health()


@pytest.fixture(autouse = True)
def _no_background_whisper_install(monkeypatch):
    from utils import whisper_cpp_update
    monkeypatch.setattr(whisper_cpp_update, "_heal_not_before", float("inf"), raising = False)


@pytest.fixture(autouse = True)
def _confine_prequant_registration_memo():
    from core.inference import diffusion_prequant

    registered = diffusion_prequant._SAFE_GLOBALS_REGISTERED
    resolved = set(diffusion_prequant._RESOLVED_SAFE_GLOBALS)
    yield
    diffusion_prequant._SAFE_GLOBALS_REGISTERED = registered
    diffusion_prequant._RESOLVED_SAFE_GLOBALS.clear()
    diffusion_prequant._RESOLVED_SAFE_GLOBALS.update(resolved)


@pytest.fixture(autouse = True)
def _isolate_generation_state():
    from state import active_generations

    active_generations.reset_for_tests()
    yield
    active_generations.reset_for_tests()


@pytest.fixture(autouse = True)
def _forget_the_managed_provider_url_setting():
    settings = sys.modules.get("utils.managed_provider_url_settings")
    if settings is not None:
        settings.forget_cached_setting()
    yield
    settings = sys.modules.get("utils.managed_provider_url_settings")
    if settings is not None:
        settings.forget_cached_setting()


@pytest.fixture(autouse = True)
def _forget_the_cached_owner_identity():
    yield
    lifetime = sys.modules.get("utils.process_lifetime")
    if lifetime is not None:
        lifetime._owner_identity = None


_REAL_OS_NAME = os.name


@pytest.fixture(autouse = True)
def _isolate_wal_keepers():
    from storage import rag_db, studio_db

    before = set(studio_db._wal_keepers)
    unsupported = set(studio_db._wal_unsupported)
    rag_before = set(rag_db._wal_keepers)
    rag_enabled = rag_db._wal_keepers_enabled
    rag_db.start_wal_keepers()
    yield
    # Before monkeypatch undoes fake os.name: can't build WindowsPath here.
    patched_os_name, os.name = os.name, _REAL_OS_NAME
    try:
        for path in set(studio_db._wal_keepers) - before:
            studio_db.close_wal_keeper_for(path)
        studio_db._wal_unsupported.intersection_update(unsupported)
        for path in set(rag_db._wal_keepers) - rag_before:
            rag_db.close_wal_keeper_for(path)
        if rag_enabled:
            rag_db.start_wal_keepers()
        else:
            rag_db.close_wal_keeper()
        studio_db.close_settings_readers()
    finally:
        os.name = patched_os_name


@pytest.fixture(autouse = True)
def _isolate_auth_wal_keeper():
    auth_storage = sys.modules.get("auth.storage")
    before = auth_storage._wal_keeper if auth_storage is not None else None
    yield
    auth_storage = sys.modules.get("auth.storage")
    if auth_storage is not None and auth_storage._wal_keeper is not before:
        auth_storage.close_wal_keeper()
    if auth_storage is not None and hasattr(auth_storage, "close_auth_readers"):
        auth_storage.close_auth_readers()


@pytest.fixture(scope = "session")
def _audio_home_root(tmp_path_factory):
    return tmp_path_factory.mktemp("audio_homes")


_audio_home_counter = itertools.count()


@pytest.fixture(autouse = True)
def _isolate_audio_gallery(monkeypatch, request, _audio_home_root):
    from core.inference import audio_gallery

    if "tmp_path" in request.fixturenames:
        home = request.getfixturevalue("tmp_path")
    else:
        # Not tmp_path: pytest lists all earlier ones for each new one.
        home = _audio_home_root / f"h{next(_audio_home_counter)}"
        home.mkdir()
    monkeypatch.setattr(audio_gallery, "studio_root", lambda: home)
    yield


@pytest.fixture(autouse = True)
def _no_background_model_scan(monkeypatch):
    import time

    from core.inference import local_model_resolver

    monkeypatch.setattr(local_model_resolver, "warm_index_soon", lambda: None)
    # Prebuilt empty index, else cold path walks caches in admission wait.
    monkeypatch.setattr(local_model_resolver, "_scan", (time.monotonic(), {}))
    monkeypatch.setattr(local_model_resolver, "_misses", {})


@pytest.fixture(scope = "session")
def _empty_hf_hub_cache(tmp_path_factory):
    return str(tmp_path_factory.mktemp("hf_hub_cache_empty"))


@pytest.fixture(autouse = True)
def _hf_cache_is_empty(_empty_hf_hub_cache, monkeypatch):
    from utils import hf_cache_settings

    monkeypatch.setitem(hf_cache_settings._EXPLICIT_CACHE_ENV, "HF_HUB_CACHE", _empty_hf_hub_cache)
    monkeypatch.setenv("HF_HUB_CACHE", _empty_hf_hub_cache)
    try:
        from huggingface_hub import constants
    except Exception:
        return
    monkeypatch.setattr(constants, "HF_HUB_CACHE", _empty_hf_hub_cache)


_REAL_APPLE_METAL_BUDGET = None


@pytest.fixture(autouse = True)
def _no_live_metal_wired_ceiling(monkeypatch):
    import inspect

    from core.inference.llama_cpp import LlamaCppBackend

    global _REAL_APPLE_METAL_BUDGET
    if _REAL_APPLE_METAL_BUDGET is None:
        _REAL_APPLE_METAL_BUDGET = inspect.getattr_static(
            LlamaCppBackend, "_apple_metal_memory_budget_bytes"
        )
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_wired_ceiling_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_wired_headroom_bytes", staticmethod(lambda: None)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda **_kw: 0)
    )


@pytest.fixture
def real_apple_metal_budget(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", _REAL_APPLE_METAL_BUDGET
    )


# Below ephemeral ports (Linux 32768+, macOS/Windows 49152+).
_ENGINE_PORT_BASE = 21000
_ENGINE_PORT_SPAN = 10000
_ENGINE_PORTS_PER_WORKER = 250
_engine_port_counter = itertools.count()


_engine_port_slots = {}


def _engine_port_block(slot, worker_count):
    count = max(worker_count, 1)
    size = min(_ENGINE_PORTS_PER_WORKER, _ENGINE_PORT_SPAN // count)
    if size < 1:
        raise RuntimeError(f"{count} xdist workers do not fit {_ENGINE_PORT_SPAN} engine ports")
    return _ENGINE_PORT_BASE + (slot % (_ENGINE_PORT_SPAN // size)) * size, size


@pytest.hookimpl(optionalhook = True)
def pytest_configure_node(node):
    taken = set(_engine_port_slots.values())
    slot = next(i for i in itertools.count() if i not in taken)
    _engine_port_slots[node.gateway.id] = slot
    node.workerinput["engine_port_slot"] = slot


@pytest.hookimpl(optionalhook = True)
def pytest_testnodedown(node, error):
    _engine_port_slots.pop(node.gateway.id, None)


@pytest.fixture
def engine_port_block():
    return _engine_port_block


@pytest.fixture
def engine_port_slot_hooks(monkeypatch):
    monkeypatch.setitem(globals(), "_engine_port_slots", {})
    return pytest_configure_node, pytest_testnodedown


@pytest.fixture(autouse = True)
def _engine_ports_no_other_worker_can_take(monkeypatch, request):
    module = sys.modules.get("core.inference.managed_engine")
    if module is None:
        return
    import socket

    count = os.environ.get("PYTEST_XDIST_WORKER_COUNT", "")
    slot = getattr(request.config, "workerinput", {}).get("engine_port_slot")
    if slot is None:
        worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")[2:]
        slot = int(worker) if worker.isdigit() else 0
    base, size = _engine_port_block(slot, int(count) if count.isdigit() else 1)

    def _worker_port(limit = None):
        for _ in range(size):
            port = base + next(_engine_port_counter) % size
            with socket.socket() as sock:
                try:
                    sock.bind(("127.0.0.1", port))
                except OSError:
                    continue
            return port
        raise RuntimeError("no free engine port left in this worker's block")

    _worker_port.__wrapped__ = module._free_port
    monkeypatch.setattr(module, "_free_port", _worker_port)


@pytest.fixture
def real_engine_free_port(monkeypatch):
    from core.inference import managed_engine
    monkeypatch.setattr(managed_engine, "_free_port", managed_engine._free_port.__wrapped__)


@pytest.fixture(autouse = True)
def _not_on_metal(monkeypatch):
    from core.inference import gpu_residency
    monkeypatch.setattr(gpu_residency, "_on_metal", lambda: False)


@pytest.fixture(autouse = True)
def _no_leftover_generation_account(monkeypatch):
    routes_video = sys.modules.get("routes.video")
    if routes_video is None:
        return
    monkeypatch.setattr(routes_video, "_generation_account", None, raising = False)


@pytest.fixture(autouse = True)
def _assume_bare_metal(monkeypatch):
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_metal_device_is_paravirtual", lambda: False)
    monkeypatch.setattr(llama_cpp, "_metal_device_looks_paravirtual_quick", lambda: False)
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "_metal_framework_working_set_bytes", lambda: 0)
    # Route rebinds the detector: patching only llama_cpp is not enough.
    try:
        from routes import inference as routes_inference
    except Exception:
        return
    monkeypatch.setattr(
        routes_inference, "_metal_device_is_paravirtual", lambda: False, raising = False
    )


_LOOPBACK_HOSTS = frozenset({"::1", "localhost", "localhost.localdomain", "0.0.0.0", "::", ""})

_LOOPBACK_PROXY_BYPASS = ("localhost", "localhost.localdomain", "127.0.0.1", "::1")

_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)


def no_proxy_with_test_servers(*existing) -> str:
    bypass = list(_LOOPBACK_PROXY_BYPASS) + sorted(_configured_server_hosts())
    parts = [
        part.strip() for value in existing for part in (value or "").split(",") if part.strip()
    ]
    return ",".join(dict.fromkeys(parts + bypass))


_EXTERNAL_SERVER_ENV_VARS = ("UNSLOTH_E2E_BASE_URL", "STUDIO_TEST_URL")


def _configured_server_hosts() -> frozenset:
    from urllib.parse import urlsplit

    hosts = set()
    for name in _EXTERNAL_SERVER_ENV_VARS:
        raw = (os.environ.get(name) or "").strip()
        if not raw:
            continue
        try:
            host = urlsplit(raw).hostname
        except ValueError:
            continue
        if host:
            hosts.add(host.lower())
    return frozenset(hosts)


# create_connection dials resolved addresses.
_RESOLVED_SERVER_ADDRESSES: set = set()

_outbound_permitted = False


@contextlib.contextmanager
def allow_outbound():
    """Session/module fixtures must call this; allow_network marker is too late."""
    global _outbound_permitted

    previous = _outbound_permitted
    _outbound_permitted = True
    try:
        yield
    finally:
        _outbound_permitted = previous


def _decoded_host(host):
    if isinstance(host, (bytes, bytearray)):
        try:
            return bytes(host).decode("ascii")
        except UnicodeDecodeError:
            return None
    if isinstance(host, str):
        return host
    return None


def _host_is_allowed(host) -> bool:
    """Refuse unreadable hosts, or byte strings bypass the guard."""
    if host is None:
        return True
    decoded = _decoded_host(host)
    if decoded is None:
        return False
    lowered = decoded.strip().lower()
    return (
        lowered.startswith("127.")
        or lowered in _LOOPBACK_HOSTS
        or lowered in _configured_server_hosts()
        or lowered in _RESOLVED_SERVER_ADDRESSES
    )


def _is_ip_literal(host) -> bool:
    import ipaddress

    decoded = _decoded_host(host)
    if decoded is None:
        return False
    try:
        ipaddress.ip_address(decoded.strip().strip("[]"))
    except ValueError:
        return False
    return True


def _is_local_endpoint(sock, address) -> bool:
    import socket as _socket

    if getattr(sock, "family", None) not in (_socket.AF_INET, _socket.AF_INET6):
        return True
    try:
        host = address[0]
    except Exception:
        return True
    return _host_is_allowed(host)


class _RealSocketCalls:
    def __init__(self, connect, connect_ex, getaddrinfo):
        self.connect = connect
        self.connect_ex = connect_ex
        self.getaddrinfo = getaddrinfo


@pytest.fixture(scope = "session", autouse = True)
def _outbound_network_guard():
    import socket

    real = _RealSocketCalls(socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)
    patch = pytest.MonkeyPatch()

    def blocked_connect(self, address, *args, **kwargs):
        if _outbound_permitted or _is_local_endpoint(self, address):
            return real.connect(self, address, *args, **kwargs)
        raise OSError(
            errno.ENETUNREACH,
            f"outbound network blocked in tests (tried {address!r}); "
            f"stub the call, or mark the test with @pytest.mark.allow_network",
        )

    def blocked_connect_ex(self, address, *args, **kwargs):
        if _outbound_permitted or _is_local_endpoint(self, address):
            return real.connect_ex(self, address, *args, **kwargs)
        # Return, not raise: connect_ex callers check errno.
        return errno.ENETUNREACH

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        # SSRF tests purposely resolve private literals.
        allowed_by_name = _outbound_permitted or _host_is_allowed(host)
        if not (allowed_by_name or _is_ip_literal(host)):
            raise socket.gaierror(
                socket.EAI_NONAME,
                f"name resolution blocked in tests ({host!r}); "
                f"stub the call, or mark the test with @pytest.mark.allow_network",
            )
        infos = real.getaddrinfo(host, port, *args, **kwargs)
        if allowed_by_name and not _outbound_permitted:
            for info in infos:
                try:
                    _RESOLVED_SERVER_ADDRESSES.add(str(info[4][0]).lower())
                except Exception:
                    continue
        return infos

    patch.setattr(socket.socket, "connect", blocked_connect)
    patch.setattr(socket.socket, "connect_ex", blocked_connect_ex)
    patch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    try:
        from huggingface_hub.utils import _http as hf_http
    except Exception:
        hf_http = None
    if hf_http is not None and getattr(hf_http, "time", None) is not None:
        import time as _time
        class _NoBackoffClock:
            def __getattr__(self, name):
                return getattr(_time, name)

            @staticmethod
            def sleep(_seconds):
                return None

        patch.setattr(hf_http, "time", _NoBackoffClock())

    from core.inference import hub_reachability

    patch.setattr(hub_reachability, "PAUSES_SECONDS", ())

    # NO_PROXY keeps Hub traffic off the proxy.
    if any(os.environ.get(name) for name in _PROXY_ENV_VARS):
        combined = no_proxy_with_test_servers(
            os.environ.get("NO_PROXY"), os.environ.get("no_proxy")
        )
        for name in ("NO_PROXY", "no_proxy"):
            patch.setenv(name, combined)

    try:
        yield real
    finally:
        patch.undo()


@pytest.fixture
def forget_resolved_servers():
    return _RESOLVED_SERVER_ADDRESSES.clear


@pytest.fixture(scope = "session")
def no_proxy_bypass_value():
    return no_proxy_with_test_servers


@pytest.fixture(scope = "session")
def allow_outbound_network(_outbound_network_guard):
    return allow_outbound


@pytest.fixture(autouse = True)
def _no_outbound_network(request, monkeypatch, _outbound_network_guard):
    _RESOLVED_SERVER_ADDRESSES.clear()

    if request.node.get_closest_marker("allow_network") is not None:
        import socket

        real = _outbound_network_guard
        monkeypatch.setattr(socket.socket, "connect", real.connect)
        monkeypatch.setattr(socket.socket, "connect_ex", real.connect_ex)
        monkeypatch.setattr(socket, "getaddrinfo", real.getaddrinfo)


@pytest.fixture(autouse = True)
def _hub_reachable_without_probing(monkeypatch):
    """hf_dns_dead patches miss bindings already imported."""
    import time

    from utils import utils as utils_utils

    # _reachability_fresh is under test: seed a future stamp.
    monkeypatch.setattr(
        utils_utils, "_hf_reachability", (time.monotonic() + 10**6, False), raising = False
    )


@pytest.fixture(autouse = True)
def _no_hub_mirror_probe(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HUB_PROBE", "0")


@pytest.fixture(scope = "session")
def studio_server(request):
    external_url = os.environ.get("UNSLOTH_E2E_BASE_URL")
    if external_url:
        api_key = os.environ.get("UNSLOTH_E2E_API_KEY")
        if not api_key:
            pytest.skip(
                "UNSLOTH_E2E_BASE_URL is set but UNSLOTH_E2E_API_KEY is "
                "missing — tests that require auth cannot run against an "
                "external server without it.",
            )
        yield external_url, api_key
        return

    import test_studio_api as _e2e

    model = (
        request.config.getoption("--unsloth-model")
        or os.environ.get("UNSLOTH_E2E_MODEL")
        or _e2e.DEFAULT_MODEL
    )
    variant = (
        request.config.getoption("--unsloth-gguf-variant")
        or os.environ.get("UNSLOTH_E2E_VARIANT")
        or _e2e.DEFAULT_VARIANT
    )

    proc, api_key = _e2e._start_server(model, variant)
    try:
        yield f"http://{_e2e.HOST}:{_e2e.PORT}", api_key
    finally:
        _e2e._kill_server(proc)


@pytest.fixture
def base_url(studio_server):
    return studio_server[0]


@pytest.fixture
def api_key(studio_server):
    return studio_server[1]


@pytest.fixture(scope = "session")
def linkable_temp_base():
    root = Path.home() / ".unsloth-test-tmp"
    root.mkdir(parents = True, exist_ok = True)
    base = Path(tempfile.mkdtemp(prefix = "session-", dir = root))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors = True)


@pytest.fixture
def linkable_tmp_path(linkable_temp_base):
    return Path(tempfile.mkdtemp(prefix = "workspace-", dir = linkable_temp_base))


@pytest.fixture
def folder_studio_allows(tmp_path, request):
    """tmp_path, unless Studio refuses it as a model folder: on macOS it is under /private/var."""
    from storage import studio_db

    if studio_db.is_denied_system_path(os.path.realpath(tmp_path)):
        return request.getfixturevalue("linkable_tmp_path")
    return tmp_path


@pytest.fixture
def rag_home(tmp_path, monkeypatch, linkable_temp_base):
    from hub.storage.scan_folders import is_denied_system_path
    from storage import rag_db

    root = tmp_path
    if is_denied_system_path(os.path.realpath(str(tmp_path))):
        root = linkable_temp_base / tmp_path.name
        root.mkdir(parents = True, exist_ok = True)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(root))
    monkeypatch.setattr(rag_db, "_schema_ready", set())
    yield root
    from core.rag import vec_cache

    vec_cache.drain()
    vec_cache.clear()


@pytest.fixture
def rag_conn(rag_home):
    import sqlite3

    from storage import rag_db

    if not rag_db.RAG_AVAILABLE or not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("sqlite-vec cannot be loaded by this Python's sqlite3")
    conn = rag_db.get_connection()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def stub_embeddings(monkeypatch):
    import hashlib
    import math

    from core.rag import config, embeddings

    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: True)
    monkeypatch.setattr(config, "EMBED_BACKEND", "sentence-transformers")
    dim = 32

    def _vec(text: str):
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [seed[i % len(seed)] / 255.0 for i in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    def fake_encode(
        texts,
        *,
        model_name = None,
        normalize = True,
    ):
        return [_vec(t) for t in texts]

    monkeypatch.setattr(embeddings, "encode", fake_encode)
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: dim)
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: None)
    monkeypatch.setattr(
        embeddings,
        "token_counter",
        lambda model_name = None: lambda t: len(t.split()),
    )
    monkeypatch.setattr(embeddings, "warm", lambda model_name = None: None)
    return dim


@pytest.fixture
def dit_train_host(monkeypatch):
    import core.training.diffusion_train_common as dtc

    monkeypatch.setattr(dtc, "dit_accelerator_missing_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(dtc, "bf16_unsupported_reason", lambda *_a, **_k: None)
    return dtc


@pytest.fixture(autouse = True)
def _fresh_archive_vector_cache():
    archive = sys.modules.get("core.rag.conversation_archive")
    if archive is not None:
        archive._vector_cache.clear()
        archive._noted_branches.clear()
    yield
    archive = sys.modules.get("core.rag.conversation_archive")
    if archive is not None:
        with archive._gap:
            archive._gap_missed = False
            archive._noted_branches.clear()
            archive._prewarm_stop.set()
            worker = archive._prewarm_worker
        if worker is not None:
            worker.join(60)
            assert not worker.is_alive(), "the archive's gap worker did not stop"
        archive._vector_cache.clear()
        archive._noted_branches.clear()


@pytest.fixture(autouse = True)
def _reset_optional_module_memo():
    import utils.hf_xet_fallback as _shim

    _shim._reset_optional_module_cache()
    yield
    _shim._reset_optional_module_cache()


@pytest.fixture
def healthy_diffusers(monkeypatch):
    import types

    try:
        import diffusers as _real
    except Exception:  # noqa: BLE001 -- an absent diffusers is exactly what this stands in for
        _real = None

    class _AnyPipeline(types.ModuleType):
        def __getattr__(self, name):
            if _real is not None:
                try:
                    return getattr(_real, name)
                except Exception:  # noqa: BLE001 -- the lazy submodule is what may be broken
                    pass
            if name.endswith("Pipeline") or name.endswith("Model"):
                return object
            raise AttributeError(name)

    from core.inference import diffusion_families as _df

    version = str(getattr(_real, "__version__", "0.39.0"))
    for floor in _df._PIPELINE_MIN_DIFFUSERS.values():
        if not _df._installed_at_least(version, floor):
            version = floor

    proxy = _AnyPipeline("diffusers")
    proxy.__version__ = version
    for attr in ("__path__", "__file__", "__spec__", "__loader__"):
        if _real is not None and hasattr(_real, attr):
            setattr(proxy, attr, getattr(_real, attr))
    monkeypatch.setitem(sys.modules, "diffusers", proxy)


@pytest.fixture
def real_prequant_safe_globals(monkeypatch):
    import core.inference.diffusion_prequant as pq

    resolver = pq._prequant_safe_globals
    resolved = {name: obj for obj, name in resolver()}
    pairs = [
        (resolved.get(f"{module}.{name}") or type(name, (), {}), f"{module}.{name}")
        for module, name in pq._PREQUANT_SAFE_GLOBALS
    ]
    monkeypatch.setattr(pq, "_prequant_safe_globals", lambda: pairs)
    monkeypatch.setattr(pq, "_SAFE_GLOBALS_REGISTERED", None)
    monkeypatch.setattr(pq, "_RESOLVED_SAFE_GLOBALS", set())
    return resolver


@pytest.fixture(autouse = True)
def _no_carried_over_hardware_measurements():
    from utils.hardware import hardware as _hw

    def _clear():
        # Torch lock first, as in refresh.
        with _hw._torch_build_snapshot_lock, _hw._physical_gpu_inventory_lock:
            _hw._torch_build_snapshot_cache = None
            _hw._physical_gpu_inventory_cache = None

    _clear()
    yield
    _clear()


@pytest.fixture(autouse = True)
def _process_shutdown_latch_is_clear():
    from utils import process_lifetime

    def _reopen():
        process_lifetime.begin_process_lifecycle()
        # Only if already imported: spares import-order tests.
        mod = sys.modules.get("routes.inference")
        if mod is not None:
            try:
                mod.begin_load_lifecycle()
            except Exception:
                pass

    _reopen()
    try:
        yield
    finally:
        _reopen()


@pytest.fixture(autouse = True)
def _no_leaked_inventory_handles():
    try:
        from hub.utils import host_paths
    except Exception:
        yield
        return
    token = host_paths._request_handles.set(None)
    try:
        yield
    finally:
        host_paths._request_handles.reset(token)


@pytest.fixture(autouse = True)
def _drop_the_settings_memo_between_tests():
    from utils import openai_auto_switch_settings as _settings
    _settings._cache.clear()
    try:
        yield
    finally:
        _settings._cache.clear()


@pytest.fixture(autouse = True)
def _drop_the_idle_reload_stash_between_tests():
    from core.inference import llama_keepwarm as _keepwarm
    _keepwarm._set_last_unloaded(None)
    try:
        yield
    finally:
        _keepwarm._set_last_unloaded(None)


# test_nvfp4_diffusion_flag, test_build_prequant_checkpoint must stay off.
_NVFP4_ENABLED_TEST_MODULES = frozenset(
    {
        "test_dense_quant_rocm_gate_9396",
        "test_diffusion_auto_policy",
        "test_diffusion_backend",
        "test_diffusion_inference_info",
        "test_diffusion_lora",
        "test_diffusion_more_families",
        "test_diffusion_native_quant",
        "test_diffusion_pipeline_prequant",
        "test_diffusion_precision",
        "test_diffusion_prequant",
        "test_diffusion_quant_pad",
        "test_diffusion_routes",
        "test_diffusion_te_prequant",
        "test_diffusion_transformer_quant",
        "test_train_precision_scheme_contract",
        "test_video_backend",
        "test_video_families",
        "test_video_h3_te_quant",
        "test_video_prequant",
        "test_video_routes",
        "test_xformers_stub_diffusion_parity",
    }
)
_NVFP4_ENABLED_TEST_PREFIX = "test_diffusion_nvfp4_"


@pytest.fixture(autouse = True)
def _nvfp4_diffusion_enabled_for_nvfp4_tests(request, monkeypatch):
    module = getattr(request, "module", None)
    name = getattr(module, "__name__", "").rsplit(".", 1)[-1]
    if name in _NVFP4_ENABLED_TEST_MODULES or name.startswith(_NVFP4_ENABLED_TEST_PREFIX):
        monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    else:
        monkeypatch.delenv("UNSLOTH_NVFP4_DIFFUSION", raising = False)
    yield


_installers_among = ({}, [])


def _loaded_installers():
    global _installers_among
    loaded = {id(module): module for module in list(sys.modules.values())}
    before, installers = _installers_among
    installers = [module for module in installers if id(module) in loaded]
    for key in loaded.keys() - before.keys():
        # __dict__: hasattr would trip a lazy __getattr__.
        if "_rocm_torch_preferred" in (getattr(loaded[key], "__dict__", None) or {}):
            installers.append(loaded[key])
    _installers_among = loaded, installers
    return installers


@pytest.fixture(autouse = True)
def pin_installer_torch_vendor(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    for module in _loaded_installers():
        monkeypatch.setattr(module, "_installed_torch_is_rocm", lambda: None)


@pytest.fixture(autouse = True)
def _clear_github_rate_limit_lockout():
    from utils.prebuilt import freshness_flow

    freshness_flow._api_rate_limited_until = 0.0
    yield
    freshness_flow._api_rate_limited_until = 0.0


@pytest.fixture
def traced_offload_hooks(monkeypatch):
    """diffusers' own hooks for one test: the eager install is process-wide."""
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference.diffusion_memory import install_group_offload_hooks_eager

    install_group_offload_hooks_eager()
    for cls in (
        go.GroupOffloadingHook,
        go.LayerExecutionTrackerHook,
        go.LazyPrefetchGroupOffloadingHook,
    ):
        for name, fn in list(vars(cls).items()):
            orig = getattr(fn, "_unsloth_orig", None)
            if orig is not None:
                monkeypatch.setattr(cls, name, orig)


@pytest.fixture(scope = "session")
def _kernel_lock_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("kernel-locks"))


@pytest.fixture(autouse = True)
def _isolated_kernel_install_locks(monkeypatch, _kernel_lock_dir):
    # Never take the real kernel install lock.
    monkeypatch.setenv("UNSLOTH_KERNEL_LOCK_DIR", _kernel_lock_dir)


@pytest.fixture(autouse = True)
def _fresh_remote_image_cache(monkeypatch):
    route = sys.modules.get("routes.inference")
    if route is not None and hasattr(route, "_REMOTE_IMAGE_CACHE"):
        monkeypatch.setattr(route, "_REMOTE_IMAGE_CACHE", collections.OrderedDict())
        monkeypatch.setattr(route, "_remote_image_cache_chars", 0)
