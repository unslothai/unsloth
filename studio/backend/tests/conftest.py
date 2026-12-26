# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Puts the backend root and this folder on sys.path; studio_server uses UNSLOTH_E2E_BASE_URL or a managed server."""

# Must run before torch is imported; see tests/_shared/compile_cache_isolation.py.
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
import sys
import tempfile
import types
from pathlib import Path

import pytest

_importorskip = pytest.importorskip


@functools.wraps(_importorskip)
def _importorskip_no_stand_in(modname, *args, **kwargs):
    """On Apple Silicon unsloth_zoo puts a stand-in for Triton into this process; child processes have none."""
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
# Last, so no helper here hides a real module.
if str(_backend_root / "tests") not in sys.path:
    sys.path.append(str(_backend_root / "tests"))

# Tests patch the PDF parser in this process; test_pdf_worker.py turns the reader processes on.
os.environ.setdefault("UNSLOTH_STUDIO_PDF_WORKER", "0")

# Import the real loggers package first: test stubs without __path__ break
# 'from loggers.media_progress import' when pytest runs from the repo root.
try:
    import loggers  # noqa: E402
except ImportError:
    pass
else:
    # __path__ is what separates the real package from a stub; the use also feeds verify_import_hoist.py.
    assert hasattr(loggers, "__path__"), (
        f"the 'loggers' slot holds a non-package ({loggers!r}); a ModuleType stub from some "
        "test module got there first, so `from loggers.media_progress import ...` will fail"
    )

# Module scope: test modules import from tests/_shared at collection.
for _up in Path(__file__).resolve().parents:
    _repo_shared = _up / "tests" / "_shared"
    if (_repo_shared / "growth.py").is_file():
        if str(_repo_shared) not in sys.path:
            sys.path.insert(0, str(_repo_shared))
        break

# A run that hides every GPU never opens one; before anything can import torch or load the driver.
import hidden_gpu_guard  # noqa: E402

hidden_gpu_guard.install()

# pytest 9.2's monkeypatch deletes a torch config entry on undo instead of restoring it; see torch_config_guard.py.
from torch_config_guard import install_monkeypatch_fix  # noqa: E402

install_monkeypatch_fix()

# psutil picks its platform at import: first imported inside a test that sets sys.platform to win32, it stays broken
# for the rest of the process, and transformers and diffusers with it.
try:
    import psutil  # noqa: E402,F401
except ImportError:
    pass

from mkl_first_call import install as _settle_mkl_vector_math  # noqa: E402

_settle_mkl_vector_math()

if os.environ.get("UNSLOTH_BACKEND_READS"):
    pytest_plugins = ("backend_reads",)

# Let the diffusion patch backend lazily import unsloth_zoo on a CPU-only test host: unsloth_zoo runs accelerator
# detection at import and raises without a GPU unless this is set. setdefault so an explicit override wins.
os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
# unsloth_zoo refuses to import without this; mirrors run.py and main.py.
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
# Tests fake a CUDA card in this process: the load-time Triton check would find no driver and switch Triton off for
# every later test. test_triton_guard.py runs it in processes of its own.
os.environ.setdefault("UNSLOTH_TRITON_GUARD", "0")
# Avoid real pip installs for attention backends; setdefault so an override wins.
os.environ.setdefault("UNSLOTH_DIFFUSION_ATTENTION_INSTALL", "0")
os.environ.setdefault("UNSLOTH_STUDIO_DISABLE_DEVICE_PROBE", "1")
# Tests that hide nvidia-smi must not find real GPUs via NVML.
os.environ.setdefault("UNSLOTH_NVIDIA_LIBRARY_PROBE", "0")
# A fake CPU host must not take the Vulkan route through this machine's real GPUs.
os.environ.setdefault("UNSLOTH_VULKAN_DEVICE_PROBE", "0")
# settled_snapshot_device_memory spaces its retried VRAM reads a real second apart so a
# transient tenant on a live card has time to clear. Under test the snapshots are stubs
# whose answers do not change with time, so the wait buys nothing and the max() over the
# reads -- which is what the retry is actually for -- is unaffected. Measured on the
# backend suite: 142s of test_diffusion_backend.py's 328s went here, in tests reaching it
# through _plan_memory, which has no way to pass delay_s. setdefault, so a test that wants
# the production spacing can still set it.
os.environ.setdefault("UNSLOTH_SETTLE_DELAY_S", "0")


@pytest.fixture(scope = "session")
def _studio_home_root(tmp_path_factory):
    """Created once per session: mktemp rescans basetemp on every call, so a per-test call is quadratic."""
    return tmp_path_factory.mktemp("studio_homes")


_studio_home_counter = itertools.count()


@pytest.fixture(scope = "session")
def _skills_home_root(tmp_path_factory):
    # One mktemp per session; per-test mktemp is quadratic (see _studio_home_root).
    return tmp_path_factory.mktemp("skills_homes")


_skills_home_counter = itertools.count()


@pytest.fixture
def tmp_cache_home_allowed(monkeypatch, tmp_path_factory):
    """Lets a Hugging Face cache home live under pytest's base temp directory.

    macOS denies /private/var as a system folder, and pytest's tmp_path is always under /private/var/folders,
    so set_hf_cache_home(tmp_path / ...) raises "System folders cannot be used" there. Only paths inside the
    base temp are exempt; every other path keeps the real verdict.
    """
    from hub.storage import scan_folders

    base = os.path.realpath(str(tmp_path_factory.getbasetemp()))
    real = scan_folders.is_denied_system_path

    def is_denied_system_path(path):
        return False if scan_folders.is_within_any(path, [base]) else real(path)

    monkeypatch.setattr(scan_folders, "is_denied_system_path", is_denied_system_path)


@pytest.fixture
def tmp_grants_allowed(monkeypatch, tmp_path_factory):
    """Lets an approved sandbox grant name a path under pytest's base temp (macOS denies /private/var)."""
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
    """Without setup_logging, structlog's default rich formatter lexes each frame's file from line 1:
    seconds per logged exception in the 2 MB llama_cpp.py, which the tool-loop tests log constantly."""
    try:
        import structlog
        from structlog import _config as structlog_config
    except ImportError:
        yield
        return
    renderer_cls = structlog.dev.ConsoleRenderer
    plain = structlog.dev.plain_traceback
    # The builtin list too: reset_defaults() copies it shallowly, so its renderer comes back.
    candidates = [
        *getattr(structlog_config, "_BUILTIN_DEFAULT_PROCESSORS", ()),
        *structlog.get_config()["processors"],
    ]
    renderers = list({id(p): p for p in candidates if isinstance(p, renderer_cls)}.values())
    # structlog 25.5 added the public property; 24.1 to 25.4 keep the formatter in _exception_formatter.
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


@pytest.hookimpl(wrapper = True)
def pytest_make_collect_report(collector):
    """Drop a fake unsloth a test file leaves behind when it is imported: collection imports every file before the
    first test runs, and find_spec("unsloth") raises on a fake, so later tests could not find the real package."""
    report = yield
    if isinstance(collector, pytest.Module):
        fake = sys.modules.get("unsloth")
        if fake is not None and getattr(fake, "__spec__", None) is None:
            for name in [n for n in sys.modules if n == "unsloth" or n.startswith("unsloth.")]:
                del sys.modules[name]
    return report


@pytest.fixture(autouse = True)
def _muon_stand_in_without_unsloth():
    """trainer.py builds every TrainingArguments through unsloth.optimizers.muon. Without unsloth_zoo
    (the Studio backend shards) importing it raises in unsloth/_gpu_init.py, the worker logs that
    instead of building a config, and trainer tests see none. Real modules already loaded win."""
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


@pytest.fixture(autouse = True)
def _no_real_windows_commit_reading(monkeypatch):
    """Tests fake the host's RAM; on a Windows runner the real commit headroom would otherwise leak
    into the llama.cpp pre-launch check (the commit-check tests fake their own)."""
    module = sys.modules.get("core.inference.llama_cpp")
    if module is not None and hasattr(module, "_windows_host_commit_headroom_mib"):
        monkeypatch.setattr(module, "_windows_host_commit_headroom_mib", lambda: None)


@pytest.fixture(autouse = True)
def _no_leaked_archive_ingest_failure(monkeypatch):
    """Reset the ingest-failure flag so one test's failure can't shift a later test's fit cut."""
    module = sys.modules.get("core.rag.conversation_archive")
    if module is not None and hasattr(module, "_INGEST_FAILED"):
        monkeypatch.setattr(module, "_INGEST_FAILED", False)
        monkeypatch.setattr(module, "_UNREACHABLE", False, raising = False)


@pytest.fixture(autouse = True)
def _no_preview_owner_left_by_another_test(monkeypatch):
    """A model switch marks the slot preview-owned for the whole process; later chat requests are then checked early."""
    module = sys.modules.get("routes.inference")
    if module is not None and hasattr(module, "_preview_resident_ident"):
        monkeypatch.setattr(module, "_preview_resident_ident", None)


@pytest.fixture(autouse = True)
def _no_tool_room_left_by_another_test():
    """execute_tool sets both on every call and never resets them; tests share one context, so a helper called
    directly would read the last test's room."""
    module = sys.modules.get("core.inference.tools")
    if module is not None and hasattr(module, "_REQUEST_RESULT_BUDGET"):
        module._REQUEST_CONTEXT_TOKENS.set(module._UNSET_CONTEXT_TOKENS)
        module._REQUEST_RESULT_BUDGET.set(None)


@pytest.fixture(autouse = True)
def _dspark_auto_build_gate_open(request):
    """Open the gate for fake binaries; own MonkeyPatch, as helpers call monkeypatch.undo()."""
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
def _no_compile_answer_left_by_another_test():
    """Whether torch.compile works is asked once per process: a test posing as Windows would answer for all later ones."""
    module = sys.modules.get("core.inference.diffusion_speed")
    forget = getattr(getattr(module, "torch_compile_runtime_available", None), "cache_clear", None)
    if forget is not None:
        forget()


@pytest.fixture(autouse = True)
def _no_leaked_missing_patch_helpers():
    """Forget a patch-helper miss recorded under a fake torch, so it cannot disable patches for later tests."""
    yield
    module = sys.modules.get("core.inference.diffusion_patch_backend")
    if getattr(module, "_HELPERS", None) == {}:
        module._HELPERS = None


@pytest.fixture
def tool_clock(monkeypatch):
    """The clock tool calls are timed with; a fake tool moves ``tool_clock[0]`` to be slow."""
    from types import SimpleNamespace

    from core.inference import tool_loop_controller

    now = [0.0]
    monkeypatch.setattr(tool_loop_controller, "time", SimpleNamespace(perf_counter = lambda: now[0]))
    return now


@pytest.fixture
def safe_torch_swap():
    """Import the real torch first and stop compile prewarm, so the swap never leaves a half-imported torch."""
    try:
        import torch as real
    except Exception:  # noqa: BLE001 - the backend shards run without torch
        real = None
    before = set(sys.modules)
    # Its own patch: some tests call monkeypatch.undo().
    with pytest.MonkeyPatch.context() as mp:
        for name, start in (
            ("core.inference.video", "_start_compile_prewarm"),
            ("core.inference.diffusion_bg_compile", "start_deferred_prewarm"),
        ):
            if name in sys.modules:
                mp.setattr(sys.modules[name], start, lambda logger = None: False)
        # Answers kept for the whole process: neither torch may read the other's (both name the CPU and its dtypes
        # alike), and the fake one has no pinned kernels to ask for.
        from core.inference import diffusion_attention, diffusion_sdpa_pin

        mp.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
        mp.setattr(
            diffusion_sdpa_pin, "_KNOWN", dict.fromkeys(diffusion_sdpa_pin._OPERATORS, False)
        )
        yield
    # What was first imported here bound the fake torch for good: later tests import it again.
    new = [n for n in set(sys.modules) - before if n.startswith(("transformers.", "diffusers."))]
    if any(getattr(sys.modules[n], "__dict__", {}).get("torch", real) is not real for n in new):
        dropped = {name: sys.modules.pop(name) for name in new}
        # The lazy packages that stay keep each name they resolved: forget those from a dropped module.
        for package in list(sys.modules.values()):
            if "_class_to_module" not in getattr(package, "__dict__", ()):
                continue
            for attr, value in list(vars(package).items()):
                source = value.__name__ if isinstance(value, types.ModuleType) else None
                if (source or getattr(value, "__module__", None)) in dropped:
                    delattr(package, attr)


@pytest.fixture(autouse = True)
def _no_vae_structural_verdict_cache(monkeypatch):
    """VAE fusion verdicts persist in Studio's cache root; tests must not touch the real one."""
    monkeypatch.setenv("UNSLOTH_VAE_FUSED_STRUCTURAL_CACHE", "0")


@pytest.fixture(autouse = True)
def _no_stored_vae_decode_plans(monkeypatch):
    """Kept Wan decode plans persist in Studio's cache root; tests opt in with their own file."""
    monkeypatch.setenv("UNSLOTH_VIDEO_VAE_PLAN_STORE", "0")


def _cuda_device_info_from_the_test_torch():
    """The devices the test's fake torch describes; none for the real torch (never this host's driver)."""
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
    """After xdist tags grouped tests; see tests/_shared/xdist_group_check.py."""
    from xdist_group_check import check
    check(config, items)


@pytest.fixture(autouse = True)
def _no_deleted_torch_config_entries():
    """A test that leaves a dynamo / inductor config entry deleted errors at its own teardown; see
    tests/_shared/torch_config_guard.py."""
    from torch_config_guard import check_after_test, install_delete_recorder

    install_delete_recorder()
    yield
    check_after_test()


@pytest.fixture(autouse = True)
def _zoo_without_gdn_decode_kernel(monkeypatch):
    # Pin the older-zoo causal-conv1d answer for Qwen3.5/Qwen3-Next so results ignore the host.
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
    # The CPU-only GGUF rule would refuse mocked GPU-path loads here; tests of the rule delete this env.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")


@pytest.fixture(autouse = True)
def _linux_idle_card_limits(monkeypatch):
    # Multi-GPU decision tables assume Linux idle limits; Windows/WSL-rule tests delete these.
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_USED_MIB", "1024")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_UTIL_PCT", "5")


@pytest.fixture(autouse = True)
def _no_real_codex_release_lookup(monkeypatch):
    # The Codex catalog would ask npm for the latest CLI release; tests of that lookup delete this env.
    monkeypatch.setenv("UNSLOTH_CODEX_CLIENT_VERSION", "0.172.0")


@pytest.fixture(autouse = True)
def _no_real_mxc_drive_aliases(monkeypatch):
    # Windows hosts would map real drive letters; MXC tests opt back in.
    monkeypatch.setenv("UNSLOTH_MXC_DRIVE_ALIAS", "0")


@pytest.fixture(autouse = True)
def _no_sdpa_align_wrapper_left_installed():
    # _maybe_compile_transformer installs it for a compiled diffusion run; tests that drive it never reach the
    # training loop's uninstall, and the wrapper's cache_key_tag suffix then leaks into every later test.
    yield
    sdpa_align = sys.modules.get("core.training.diffusion_sdpa_align")
    if sdpa_align is not None and sdpa_align.installed():
        sdpa_align.uninstall_sdpa_align_without_guard()


@pytest.fixture(autouse = True)
def _no_nvfp4_weight_quant_patch_left_installed():
    # quantize_transformer installs it process-wide for an NVFP4 load. A test that drives the real quantize
    # leaves torchao's NVFP4Tensor.to_nvfp4 rewritten to 4over6, so every later "torchao reference" in that
    # worker is the patch itself and max6 parity fails against it.
    yield
    weight_quant = sys.modules.get("core.inference.diffusion_nvfp4_weight_quant")
    if weight_quant is not None:
        weight_quant.uninstall_nvfp4_weight_quant_patch()


@pytest.fixture(autouse = True)
def _forget_multigpu_card_names():
    # probe_devices caches each ordinal's torch.cuda.get_device_name per process. A test that probes on the
    # CPU runner caches "" for every card, and later tests that fake "Tesla T4" then see a primary and
    # secondary of different models.
    def _forget():
        multigpu = sys.modules.get("core.inference.diffusion_multigpu")
        if multigpu is not None:
            multigpu._NAMES.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_hub_unreachable_verdict():
    # Per-process Hub verdict must not leak between tests.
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
    # Pooled connections from a finished test's event loop fail later requests ("Event loop is closed").
    # Setup, not teardown: a client built while a test's patches are active would keep them.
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
    # Discovery caches key on server id reused as s1 by tests; leftovers make later ones skip.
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
                    # Stand-in sessions lack close(), so AttributeError here is expected.
                    pass

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _restore_diffusers_active_attention_backend():
    # diffusers' ModelMixin.set_attention_backend also sets the process-wide active backend, which every
    # processor without its own backend dispatches to: a test that set "_native_cudnn" left later CPU
    # forwards with no SDPA kernel ("No viable backend for scaled_dot_product_attention").
    dispatch = sys.modules.get("diffusers.models.attention_dispatch")
    registry = getattr(dispatch, "_AttentionBackendRegistry", None)
    before = getattr(registry, "_active_backend", None)
    yield
    if registry is None:
        dispatch = sys.modules.get("diffusers.models.attention_dispatch")
        registry = getattr(dispatch, "_AttentionBackendRegistry", None)
        if registry is None:
            return
        try:  # first imported during this test: its default is the environment's, read at import
            before = dispatch.AttentionBackendName(dispatch.DIFFUSERS_ATTN_BACKEND)
        except Exception:
            return
    if getattr(registry, "_active_backend", None) != before:
        registry._active_backend = before


_DYNAMO_PROCESS_KNOBS = ("suppress_errors", "recompile_limit", "cache_size_limit")


def _dynamo_own_knobs(cfg):
    # Only the config's own entries. Reading an alias (cache_size_limit -> recompile_limit on torch 2.6+) runs
    # importlib.import_module, which at teardown re-imported torch into tests that had taken it out of
    # sys.modules and blocked imports ("_has_torch_function already has a docstring").
    entries = getattr(cfg, "_config", None) or {}
    return [
        k
        for k in _DYNAMO_PROCESS_KNOBS
        if k in entries and getattr(entries[k], "alias", None) is None
    ]


@pytest.fixture(autouse = True)
def _restore_dynamo_process_knobs():
    # The DiT trainer's compile step sets dynamo's suppress_errors (and a 64 recompile limit) process-wide, so a
    # later test on the same xdist worker that turns on fail_on_recompile_limit_hit died with "Dynamo configs
    # suppress_error and fail_on_recompile_limit_hit can not both be active at the same time".
    dynamo = sys.modules.get("torch._dynamo")
    cfg = getattr(dynamo, "config", None)
    before = {k: getattr(cfg, k) for k in _dynamo_own_knobs(cfg)} if cfg is not None else None
    yield
    if cfg is None:
        dynamo = sys.modules.get("torch._dynamo")
        cfg = getattr(dynamo, "config", None)
        if cfg is None:
            return
        # first imported during this test: its defaults are the module's own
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
    # The DiT trainer's compile step wraps inductor's SDPA layout constraint and appends its cache_key_tag; only the
    # full run's finally takes it out. A test that called the compile step alone left both on the xdist worker, and
    # test_diffusion_cache_tag_contexts.py then read "|unsloth_sdpa_align=unguarded;..." for its own tags.
    yield
    align = sys.modules.get("core.training.diffusion_sdpa_align")
    if align is not None and align.installed():
        align.uninstall_sdpa_align_without_guard()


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


@pytest.fixture(autouse = True)
def _forget_load_budget_snapshots():
    def _forget():
        for name, module in list(sys.modules.items()):
            if name.endswith("core.inference.diffusion_memory"):
                getattr(module, "_LOAD_BUDGET_FRACTIONS", {}).clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_wsl2_pin_switches():
    """A video load, or a refused pin, keeps WSL2's streamed weights pageable until the next load."""

    def _forget():
        for name, module in list(sys.modules.items()):
            if name.endswith("core.inference.diffusion_memory"):
                for switch in ("_WSL2_PIN_REFUSED", "_WSL2_VIDEO_LOAD"):
                    event = getattr(module, switch, None)
                    if event is not None:
                        event.clear()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_mxc_isolation_settings():
    # The setting is cached for a second across tests that each get their own Studio home.
    def _forget():
        settings = sys.modules.get("utils.mxc_isolation_settings")
        if settings is not None:
            settings.forget_cached_setting()

    _forget()
    yield
    _forget()


@pytest.fixture(autouse = True)
def _forget_embedding_device_setting():
    # Same one-store-per-test reason as above.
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
    # The developer's own skills must not leak into tool-selection tests.
    from core.inference import skills as _skills

    home = _skills_home_root / f"h{next(_skills_home_counter)}"
    home.mkdir()
    # Owner home under tmp, bundled root empty; managed-account roots stay for the account matrix.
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


# apply_hub_settings() writes these straight into os.environ, and importing the app runs it. A test
# that left ModelScope selected put every later test on its xdist worker on that source, so the
# auth-check probe in test_hub_token_caller_identity.py built huggingface.co URLs for a mirror.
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
    # Only if already imported: importing utils.hardware would change import-order tests.
    def _reset():
        gpu_query = sys.modules.get("utils.hardware.gpu_query")
        # A background probe may still be importing it.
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
        # The last NVML inventory is class state the launch pins the child from: a MIG
        # probe test leaving its slices there pinned later launches to MIG-dddd4444-0.
        llama = sys.modules.get("core.inference.llama_cpp")
        backend = getattr(llama, "LlamaCppBackend", None)
        if backend is not None and "_NVML_ROWS" in vars(backend):
            backend._NVML_ROWS = []

    _reset()
    yield
    _reset()


@pytest.fixture(autouse = True)
def _restore_fp32_matmul_precision():
    # torchao's default config handler sets float32 matmul precision process-wide.
    def _get():
        getter = getattr(sys.modules.get("torch"), "get_float32_matmul_precision", None)
        return getter() if getter is not None else None

    before = _get() or "highest"
    yield
    after = _get()
    if after is not None and after != before:
        sys.modules["torch"].set_float32_matmul_precision(before)


@pytest.fixture(autouse = True)
def _reset_media_import_window(monkeypatch):
    # A load path claims the window for the process; later prewarm tests would skip.
    warm = sys.modules.get("utils.torch_warmup")
    if warm is not None and hasattr(warm, "_media_import_claimed"):
        monkeypatch.setattr(warm, "_media_import_claimed", False)
        monkeypatch.setattr(warm, "_media_import_owner", None)


@pytest.fixture(autouse = True)
def _isolate_studio_home(_studio_home_root, monkeypatch):
    home = _studio_home_root / f"home-{next(_studio_home_counter)}"
    home.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("storage.", "hub.storage.")) and hasattr(module, "_schema_ready"):
            monkeypatch.setattr(module, "_schema_ready", set())


def _drain_sandbox_movers(timeout: float = 30.0) -> None:
    import threading

    from .thread_drain import join_when_started
    for thread in threading.enumerate():
        if thread.name == "sandbox-migrate" and not join_when_started(thread, timeout = timeout):
            raise RuntimeError("a background sandbox migration did not finish within 30s")


@pytest.fixture(autouse = True)
def _no_sandbox_mover_outlives_its_test(monkeypatch):
    # get_sandbox_workdir's background mover reads the legacy root from HOME when scheduled, so one
    # left running moves the next test's legacy folder into the previous test's root; requesting
    # monkeypatch drains it before HOME is restored, so no late mover reads the real home.
    _drain_sandbox_movers()
    yield
    _drain_sandbox_movers()


@pytest.fixture(autouse = True)
def _no_crash_watchdog_outlives_its_test(monkeypatch):
    # Every load arms the crash watchdog, and one left running replays a real load_model in a later test.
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
    """Session scope: a function-scoped HF_HOME would land after studio_server snapshots os.environ."""
    from _pytest.monkeypatch import MonkeyPatch

    from huggingface_hub import constants as hf_constants

    mp = MonkeyPatch()
    mp.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path_factory.mktemp("studio_home_session")))
    # Pin hub paths before moving HF_HOME, or the E2E server gets an empty cache and token store.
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
    """Keep the Xet health verdict out of the real HF home, or stalled machines start on HTTP."""
    # Load like the shim: a bare unsloth_zoo import raises on CPU-only hosts.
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
    """Restore diffusion_prequant's memo after each test: a fake torch can cache a False answer."""
    from core.inference import diffusion_prequant

    registered = diffusion_prequant._SAFE_GLOBALS_REGISTERED
    resolved = set(diffusion_prequant._RESOLVED_SAFE_GLOBALS)
    yield
    diffusion_prequant._SAFE_GLOBALS_REGISTERED = registered
    diffusion_prequant._RESOLVED_SAFE_GLOBALS.clear()
    diffusion_prequant._RESOLVED_SAFE_GLOBALS.update(resolved)


@pytest.fixture(autouse = True)
def _isolate_generation_state():
    """Reset active_generations per test: fenced accounts from one test otherwise leak into the next."""
    from state import active_generations

    active_generations.reset_for_tests()
    yield
    active_generations.reset_for_tests()


@pytest.fixture(autouse = True)
def _forget_the_managed_provider_url_setting():
    """Forget the cached managed-provider URL setting per test, or a stale True answers the next test."""
    settings = sys.modules.get("utils.managed_provider_url_settings")
    if settings is not None:
        settings.forget_cached_setting()
    yield
    settings = sys.modules.get("utils.managed_provider_url_settings")
    if settings is not None:
        settings.forget_cached_setting()


@pytest.fixture(autouse = True)
def _forget_the_cached_owner_identity():
    """Clear process_lifetime's cached owner identity per test, or a fake pid identity leaks onward."""
    yield
    lifetime = sys.modules.get("utils.process_lifetime")
    if lifetime is not None:
        lifetime._owner_identity = None


_REAL_OS_NAME = os.name


@pytest.fixture(autouse = True)
def _isolate_wal_keepers():
    """Close WAL keepers a test opened, so later _wal_keepers assertions see only their own."""
    from storage import rag_db, studio_db

    before = set(studio_db._wal_keepers)
    unsupported = set(studio_db._wal_unsupported)
    rag_before = set(rag_db._wal_keepers)
    rag_enabled = rag_db._wal_keepers_enabled
    rag_db.start_wal_keepers()
    yield
    # Runs before monkeypatch undoes a faked os.name; a WindowsPath cannot be built here.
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
        # Per-test homes: drop the reader so handles never pile up (and Windows can delete the folder).
        studio_db.close_settings_readers()
    finally:
        os.name = patched_os_name


@pytest.fixture(autouse = True)
def _isolate_auth_wal_keeper():
    """Close an auth.db keeper a test opened, so it never outlives that test's DB_PATH."""
    auth_storage = sys.modules.get("auth.storage")
    before = auth_storage._wal_keeper if auth_storage is not None else None
    yield
    auth_storage = sys.modules.get("auth.storage")
    if auth_storage is not None and auth_storage._wal_keeper is not before:
        auth_storage.close_wal_keeper()
    if auth_storage is not None and hasattr(auth_storage, "close_auth_readers"):
        # Pooled readers hold auth.db open, and Windows cannot delete an open file.
        auth_storage.close_auth_readers()


@pytest.fixture(autouse = True)
def _isolate_audio_gallery(monkeypatch, tmp_path):
    """Point audio_gallery's studio_root at tmp_path so generated clips never reach the real gallery."""
    from core.inference import audio_gallery

    monkeypatch.setattr(audio_gallery, "studio_root", lambda: tmp_path)
    yield


@pytest.fixture(autouse = True)
def _no_background_model_scan(monkeypatch):
    """Patch out the /v1 admission hook's background index warm so tests never walk real HF caches."""
    import time

    from core.inference import local_model_resolver

    monkeypatch.setattr(local_model_resolver, "warm_index_soon", lambda: None)
    # Start from a built empty index, or the cold path walks caches inside the admission wait.
    monkeypatch.setattr(local_model_resolver, "_scan", (time.monotonic(), {}))
    monkeypatch.setattr(local_model_resolver, "_misses", {})


@pytest.fixture(scope = "session")
def _empty_hf_hub_cache(tmp_path_factory):
    """One empty hub-cache root for the whole session; per-test mktemp is quadratic."""
    return str(tmp_path_factory.mktemp("hf_hub_cache_empty"))


@pytest.fixture(autouse = True)
def _hf_cache_is_empty(_empty_hf_hub_cache, monkeypatch):
    """Pin HF_HUB_CACHE at the root so every cache read sees an empty hub, not just one probe."""
    from utils import hf_cache_settings

    monkeypatch.setitem(hf_cache_settings._EXPLICIT_CACHE_ENV, "HF_HUB_CACHE", _empty_hf_hub_cache)
    monkeypatch.setenv("HF_HUB_CACHE", _empty_hf_hub_cache)
    try:
        from huggingface_hub import constants
    except Exception:  # optional deps absent on some CI legs
        return
    monkeypatch.setattr(constants, "HF_HUB_CACHE", _empty_hf_hub_cache)


_REAL_APPLE_METAL_BUDGET = None


@pytest.fixture(autouse = True)
def _no_live_metal_wired_ceiling(monkeypatch):
    """Keep Metal context verdicts off the host's live GPU memory."""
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
    # On a Mac the real budget is non-zero, which sends every GGUF load down the Metal
    # context-fit path and adds its "cannot size the KV cache" notice to loads that tests
    # written against a CPU or CUDA host expect to be silent. Tests of the budget itself,
    # or of the Metal path, set it explicitly or ask for real_apple_metal_budget.
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda **_kw: 0)
    )


@pytest.fixture
def real_apple_metal_budget(monkeypatch):
    """The real budget probe, for the tests of the probe itself."""
    from core.inference.llama_cpp import LlamaCppBackend
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", _REAL_APPLE_METAL_BUDGET
    )


# Below the ephemeral range on Linux (32768+), macOS and Windows (49152+), one block per xdist worker.
_ENGINE_PORT_BASE = 21000
_ENGINE_PORT_SPAN = 10000
_ENGINE_PORTS_PER_WORKER = 250
_engine_port_counter = itertools.count()


_engine_port_slots = {}


def _engine_port_block(slot, worker_count):
    """(first port, size); past 40 workers blocks shrink so each stays disjoint inside the span.
    Without a controller slot a replacement gwN (N >= count) uses the span's spare blocks first."""
    count = max(worker_count, 1)
    size = min(_ENGINE_PORTS_PER_WORKER, _ENGINE_PORT_SPAN // count)
    if size < 1:
        raise RuntimeError(f"{count} xdist workers do not fit {_ENGINE_PORT_SPAN} engine ports")
    return _ENGINE_PORT_BASE + (slot % (_ENGINE_PORT_SPAN // size)) * size, size


@pytest.hookimpl(optionalhook = True)
def pytest_configure_node(node):
    """A replacement gets a new gwN, so hand it the lowest free slot, not one derived from N."""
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
    """The controller-side slot hooks, on an empty slot table."""
    monkeypatch.setitem(globals(), "_engine_port_slots", {})
    return pytest_configure_node, pytest_testnodedown


@pytest.fixture(autouse = True)
def _engine_ports_no_other_worker_can_take(monkeypatch, request):
    """_free_port frees a port the engine binds later; bind(0) can take it and answer /health, so a
    timed-out start reads ready; worker ports sit below the range bind(0) never hands out."""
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
    """The real allocator, for the tests of the allocator itself."""
    from core.inference import managed_engine
    monkeypatch.setattr(managed_engine, "_free_port", managed_engine._free_port.__wrapped__)


@pytest.fixture(autouse = True)
def _not_on_metal(monkeypatch):
    """Keep co-residency verdicts off the host's device: on a Mac they take the Metal paths."""
    from core.inference import gpu_residency
    monkeypatch.setattr(gpu_residency, "_on_metal", lambda: False)


@pytest.fixture(autouse = True)
def _no_leftover_generation_account(monkeypatch):
    """Reset routes.video's _generation_account per test, since no route ever clears it."""
    routes_video = sys.modules.get("routes.video")
    if routes_video is None:
        return
    monkeypatch.setattr(routes_video, "_generation_account", None, raising = False)


@pytest.fixture(autouse = True)
def _assume_bare_metal(monkeypatch):
    """Force Metal paravirtual detector False; on macOS runners fixture state would mismatch."""
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_metal_device_is_paravirtual", lambda: False)
    monkeypatch.setattr(llama_cpp, "_metal_device_looks_paravirtual_quick", lambda: False)
    # A test that hides MLX and torch must not reach the host's real Metal device instead.
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "_metal_framework_working_set_bytes", lambda: 0)
    # The route rebinds the detector as a module global, so patching llama_cpp alone is not enough.
    try:
        from routes import inference as routes_inference
    except Exception:  # optional deps absent on some CI legs
        return
    monkeypatch.setattr(
        routes_inference, "_metal_device_is_paravirtual", lambda: False, raising = False
    )


_LOOPBACK_HOSTS = frozenset({"::1", "localhost", "localhost.localdomain", "0.0.0.0", "::", ""})

# Loopback spellings for NO_PROXY (no wildcards or empty string).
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
    """Merge every existing NO_PROXY spelling, so a configured bypass is not lost to lowercase."""
    bypass = list(_LOOPBACK_PROXY_BYPASS) + sorted(_configured_server_hosts())
    parts = [
        part.strip() for value in existing for part in (value or "").split(",") if part.strip()
    ]
    return ",".join(dict.fromkeys(parts + bypass))


# Explicitly configured external servers must stay reachable.
_EXTERNAL_SERVER_ENV_VARS = ("UNSLOTH_E2E_BASE_URL", "STUDIO_TEST_URL")


def _configured_server_hosts() -> frozenset:
    """Hostnames from the external-server env vars, so a configured endpoint stays dialable."""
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


# Addresses allowed names resolved to: create_connection dials the numeric result.
_RESOLVED_SERVER_ADDRESSES: set = set()

# Lifted only by allow_outbound(); a module global since callers run before any per-test fixture.
_outbound_permitted = False


@contextlib.contextmanager
def allow_outbound():
    """Session or module fixtures must call this; an allow_network marker is applied too late for them."""
    global _outbound_permitted

    previous = _outbound_permitted
    _outbound_permitted = True
    try:
        yield
    finally:
        _outbound_permitted = previous


def _decoded_host(host):
    """Decode bytes hostnames to str first; comparing bytes to strings matches no rule."""
    if isinstance(host, (bytes, bytearray)):
        try:
            return bytes(host).decode("ascii")
        except UnicodeDecodeError:
            return None
    if isinstance(host, str):
        return host
    return None


def _host_is_allowed(host) -> bool:
    """Unreadable hosts are refused, since a permissive default let byte-string hosts bypass the guard."""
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
    """True when *host* is already an address, so resolving it consults no resolver."""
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
    """Check the family first: AF_UNIX addresses are paths, not hosts, so address[0] matches no rule."""
    import socket as _socket

    if getattr(sock, "family", None) not in (_socket.AF_INET, _socket.AF_INET6):
        return True
    try:
        host = address[0]
    except Exception:
        return True
    return _host_is_allowed(host)


class _RealSocketCalls:
    """The unpatched socket entry points, kept so a test can hand them back out."""

    def __init__(self, connect, connect_ex, getaddrinfo):
        self.connect = connect
        self.connect_ex = connect_ex
        self.getaddrinfo = getaddrinfo


@pytest.fixture(scope = "session", autouse = True)
def _outbound_network_guard():
    """Block non-loopback sockets so a slow Hub cannot stall a test; the allow_network marker lifts it."""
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
        # Returned, not raised: connect_ex callers branch on the errno.
        return errno.ENETUNREACH

    # Refuse lookups too, or an uncached request can still stall in the host resolver.
    def guarded_getaddrinfo(host, port, *args, **kwargs):
        # Address literals use no resolver; SSRF tests resolve private literals on purpose.
        allowed_by_name = _outbound_permitted or _host_is_allowed(host)
        if not (allowed_by_name or _is_ip_literal(host)):
            raise socket.gaierror(
                socket.EAI_NONAME,
                f"name resolution blocked in tests ({host!r}); "
                f"stub the call, or mark the test with @pytest.mark.allow_network",
            )
        infos = real.getaddrinfo(host, port, *args, **kwargs)
        if allowed_by_name and not _outbound_permitted:
            # Allow the resolved address so it stays dialable; not on the literal branch.
            for info in infos:
                try:
                    _RESOLVED_SERVER_ADDRESSES.add(str(info[4][0]).lower())
                except Exception:
                    continue
        return infos

    patch.setattr(socket.socket, "connect", blocked_connect)
    patch.setattr(socket.socket, "connect_ex", blocked_connect_ex)
    patch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    # huggingface_hub backs off ~23s on refused connects; patch its clock only.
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

    # Bypass, not allow, the configured proxy via NO_PROXY so it cannot carry Hub traffic.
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
    """Drop the addresses resolved so far, so a test can check something is refused."""
    return _RESOLVED_SERVER_ADDRESSES.clear


@pytest.fixture(scope = "session")
def no_proxy_bypass_value():
    """Hand out the NO_PROXY builder, which is otherwise only reachable as a fixture."""
    return no_proxy_with_test_servers


@pytest.fixture(scope = "session")
def allow_outbound_network(_outbound_network_guard):
    """Hand a fixture the context manager that lifts the guard around a real fetch."""
    return allow_outbound


@pytest.fixture(autouse = True)
def _no_outbound_network(request, monkeypatch, _outbound_network_guard):
    """Per-test: clear names the last test pointed at, and lift the guard for allow_network tests."""
    # Per test, so names a test pointed env vars at do not stay dialable.
    _RESOLVED_SERVER_ADDRESSES.clear()

    if request.node.get_closest_marker("allow_network") is not None:
        import socket

        real = _outbound_network_guard
        monkeypatch.setattr(socket.socket, "connect", real.connect)
        monkeypatch.setattr(socket.socket, "connect_ex", real.connect_ex)
        monkeypatch.setattr(socket, "getaddrinfo", real.getaddrinfo)


@pytest.fixture(autouse = True)
def _hub_reachable_without_probing(monkeypatch):
    """Seed the reachability memo as reachable: patching hf_dns_dead misses bindings already imported."""
    import time

    from utils import utils as utils_utils

    # Seed a future stamp instead of overriding _reachability_fresh, which is itself under test.
    monkeypatch.setattr(
        utils_utils, "_hf_reachability", (time.monotonic() + 10**6, False), raising = False
    )


@pytest.fixture(autouse = True)
def _no_hub_mirror_probe(monkeypatch):
    """Saving a mirror endpoint would start a background probe; test_hub_mirror_probe.py turns it back on."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HUB_PROBE", "0")


@pytest.fixture(scope = "session")
def studio_server(request):
    """Yields (base_url, api_key): UNSLOTH_E2E_BASE_URL if set, else a managed server started lazily."""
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
    """Base URL for the e2e Unsloth server (from ``studio_server``)."""
    return studio_server[0]


@pytest.fixture
def api_key(studio_server):
    """API key for the e2e Unsloth server (from ``studio_server``)."""
    return studio_server[1]


@pytest.fixture(scope = "session")
def linkable_temp_base():
    """Scratch under the home dir: macOS temp paths under /private/var are denied as system dirs."""
    root = Path.home() / ".unsloth-test-tmp"
    root.mkdir(parents = True, exist_ok = True)
    # Concurrent pytest sessions (and interrupted runs) must never share cleanup ownership.
    base = Path(tempfile.mkdtemp(prefix = "session-", dir = root))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors = True)


@pytest.fixture
def linkable_tmp_path(linkable_temp_base):
    """An isolated directory accepted by the real local-folder validators on every OS."""
    return Path(tempfile.mkdtemp(prefix = "workspace-", dir = linkable_temp_base))


@pytest.fixture
def rag_home(tmp_path, monkeypatch, linkable_temp_base):
    """Give each test a fresh UNSLOTH_STUDIO_HOME and reset the lazy rag.db schema flag so it starts
    empty."""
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

    # A background build still holding the db would block its removal on Windows.
    vec_cache.drain()
    vec_cache.clear()


@pytest.fixture
def rag_conn(rag_home):
    """A fresh RAG connection bound to the isolated ``rag_home`` database."""
    import sqlite3

    from storage import rag_db

    # Skip if sqlite3 cannot load extensions (macos-15); other sqlite-vec failures still error.
    if not rag_db.RAG_AVAILABLE or not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("sqlite-vec cannot be loaded by this Python's sqlite3")
    conn = rag_db.get_connection()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def stub_embeddings(monkeypatch):
    """Stub core.rag.embeddings with hash vectors, so tests never download a sentence-transformers model."""
    import hashlib
    import math

    from core.rag import config, embeddings

    # Pin the backend: 'auto' probes nvidia-smi for each backend.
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
    """Pin the accelerator and bf16 probes so DiT family metadata does not vary by runner's GPU."""
    import core.training.diffusion_train_common as dtc

    monkeypatch.setattr(dtc, "dit_accelerator_missing_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(dtc, "bf16_unsupported_reason", lambda *_a, **_k: None)
    return dtc


@pytest.fixture(autouse = True)
def _fresh_archive_vector_cache():
    """The archive's pre-embedded vector cache is process-wide; one test's vectors must not answer another's."""
    archive = sys.modules.get("core.rag.conversation_archive")
    if archive is not None:
        archive._vector_cache.clear()
        archive._noted_branches.clear()
    yield
    archive = sys.modules.get("core.rag.conversation_archive")
    if archive is not None:
        archive._prewarm_stop.set()
        if archive._prewarm_worker is not None:
            archive._prewarm_worker.join()
        archive._vector_cache.clear()
        archive._noted_branches.clear()


@pytest.fixture(autouse = True)
def _reset_optional_module_memo():
    """_load_optional caches failures too, so one test's fake module would answer the next question."""
    import utils.hf_xet_fallback as _shim

    _shim._reset_optional_module_cache()
    yield
    _shim._reset_optional_module_cache()


@pytest.fixture
def healthy_diffusers(monkeypatch):
    """Proxy diffusers to answer any pipeline class, since a pin-skewed import raises RuntimeError."""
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
            # Video families name a transformer Model, not a Pipeline.
            if name.endswith("Pipeline") or name.endswith("Model"):
                return object
            raise AttributeError(name)

    from core.inference import diffusion_families as _df

    # A present class below its floor is refused, so a healthy stand-in must also clear every floor.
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
    """Stand in only for allowlist names that do not resolve, so torchao hosts still test real classes."""
    import core.inference.diffusion_prequant as pq

    resolver = pq._prequant_safe_globals
    resolved = {name: obj for obj, name in resolver()}
    pairs = [
        (resolved.get(f"{module}.{name}") or type(name, (), {}), f"{module}.{name}")
        for module, name in pq._PREQUANT_SAFE_GLOBALS
    ]
    monkeypatch.setattr(pq, "_prequant_safe_globals", lambda: pairs)
    # Per test: the memo is a module global.
    monkeypatch.setattr(pq, "_SAFE_GLOBALS_REGISTERED", None)
    monkeypatch.setattr(pq, "_RESOLVED_SAFE_GLOBALS", set())
    return resolver


@pytest.fixture(autouse = True)
def _no_carried_over_hardware_measurements():
    """Clear torch build and GPU inventory caches per test; their 60s TTL outlives a test."""
    from utils.hardware import hardware as _hw

    def _clear():
        # Under the locks (torch lock first, matching the refresh) so a prior test's host cannot land.
        with _hw._torch_build_snapshot_lock, _hw._physical_gpu_inventory_lock:
            _hw._torch_build_snapshot_cache = None
            _hw._physical_gpu_inventory_cache = None

    _clear()
    yield
    _clear()


@pytest.fixture(autouse = True)
def _process_shutdown_latch_is_clear():
    """Reopen the shutdown latch per test: it is sticky in production, so one test would leak it."""
    from utils import process_lifetime

    def _reopen():
        process_lifetime.begin_process_lifecycle()
        # Reset the route latch set by cancel_pending_loads, or later loads get cancelled.
        # Only if already imported, to avoid perturbing import-order tests.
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
    """Empty the handle table per test; its ContextVar is never reset, so handles leak onward."""
    try:
        from hub.utils import host_paths
    except Exception:  # optional deps absent on some CI legs
        yield
        return
    token = host_paths._request_handles.set(None)
    try:
        yield
    finally:
        host_paths._request_handles.reset(token)


@pytest.fixture(autouse = True)
def _drop_the_settings_memo_between_tests():
    """Clear the openai_auto_switch_settings memo per test; its 2 second TTL lets values leak onward."""
    from utils import openai_auto_switch_settings as _settings

    _settings._cache.clear()
    try:
        yield
    finally:
        _settings._cache.clear()


@pytest.fixture(autouse = True)
def _drop_the_idle_reload_stash_between_tests():
    """Clear keepwarm's stash via _set_last_unloaded per test, so no later test reloads another's model."""
    from core.inference import llama_keepwarm as _keepwarm

    _keepwarm._set_last_unloaded(None)
    try:
        yield
    finally:
        _keepwarm._set_last_unloaded(None)


# Run with the NVFP4 switch on; test_nvfp4_diffusion_flag and test_build_prequant_checkpoint must stay off.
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
    """Switch NVFP4 on for the modules above; every other module sees the default (off)."""
    module = getattr(request, "module", None)
    name = getattr(module, "__name__", "").rsplit(".", 1)[-1]
    if name in _NVFP4_ENABLED_TEST_MODULES or name.startswith(_NVFP4_ENABLED_TEST_PREFIX):
        monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    else:
        monkeypatch.delenv("UNSLOTH_NVFP4_DIFFUSION", raising = False)
    yield


@pytest.fixture(autouse = True)
def pin_installer_torch_vendor(monkeypatch):
    """Pin the installer's torch-vendor probe so a ROCm-torch dev box answers like CI."""
    monkeypatch.delenv("UNSLOTH_FORCE_ROCM_TORCH", raising = False)
    for module in list(sys.modules.values()):
        # __dict__: hasattr would trip a lazy __getattr__.
        if "_rocm_torch_preferred" in (getattr(module, "__dict__", None) or {}):
            monkeypatch.setattr(module, "_installed_torch_is_rocm", lambda: None)


@pytest.fixture(autouse = True)
def _clear_github_rate_limit_lockout():
    from utils.prebuilt import freshness_flow

    freshness_flow._api_rate_limited_until = 0.0
    yield
    freshness_flow._api_rate_limited_until = 0.0


@pytest.fixture
def traced_offload_hooks(monkeypatch):
    """diffusers' own group-offload hook methods for one test (install_group_offload_hooks_eager is process-wide)."""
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
    # Tests never take (or create) the environment's real kernel install locks.
    monkeypatch.setenv("UNSLOTH_KERNEL_LOCK_DIR", _kernel_lock_dir)


@pytest.fixture(autouse = True)
def _fresh_remote_image_cache(monkeypatch):
    # Each test owns its fetch stub, so a URL another test fetched must not answer from cache.
    route = sys.modules.get("routes.inference")
    if route is not None and hasattr(route, "_REMOTE_IMAGE_CACHE"):
        monkeypatch.setattr(route, "_REMOTE_IMAGE_CACHE", collections.OrderedDict())
        monkeypatch.setattr(route, "_remote_image_cache_chars", 0)
