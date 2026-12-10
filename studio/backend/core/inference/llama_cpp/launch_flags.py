# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Launch argument and environment inspection."""

import ast
import functools
import os
import re
import sys
import threading

from typing import (
    Iterable,
    List,
    Mapping,
    Optional,
)
from pathlib import Path
from core.inference.llama_server_args import (
    _GPU_LAYER_FLAGS,
    _effective_tensor_parallel,
    _flag_name,
    parse_gpu_layers_override,
    parse_split_mode_override,
)

import hashlib
import struct
from typing import Collection
from .binary_runtime import (
    _LLAMA_LIB_GLOBS,
    _lib_dir_matches,
    _lib_matches,
    _llama_lib_dir,
    _resolve_llama_binary,
)
from .memory_policy import (
    _CPU_FFN_COUNT_FLAGS,
    _CPU_MOE_COUNT_FLAGS,
    _CPU_PLACEMENT_PRESENCE_FLAGS,
    _GENERATION_CPU_AFFINITY_FLAGS,
    _LLAMA_ARG_TRUE_VALUES,
    _THREAD_OVERRIDE_FLAGS,
    _active_vram_fraction,
    _extra_args_set_any_flag,
    _extra_args_set_spec_type,
    _moe_switch,
    _vram_usable_mib,
)


def _linux_math_core_count(
    cpu_root: Path = Path("/sys/devices/system/cpu"),
    logical_cpus: Optional[int] = None,
    vendor_id: Optional[str] = None,
    event_source_root: Path = Path("/sys/bus/event_source/devices"),
    pinnable_cpus: Optional[set[int]] = None,
    probe_affinity: Optional[bool] = None,
) -> Optional[int]:
    """Physical cores as llama.cpp counts them: SMT siblings dropped; hybrid Intel keeps only P-cores; AMD capacity classes keep every physical core."""
    if logical_cpus is not None and logical_cpus < 1:
        return None

    def cpu_list(path: Path) -> Optional[set[int]]:
        try:
            raw = path.read_text(encoding = "utf-8").strip()
            if not raw:
                return set()
            result: set[int] = set()
            for part in raw.split(","):
                bounds = [int(value) for value in part.split("-")]
                if len(bounds) == 1 and bounds[0] >= 0:
                    result.add(bounds[0])
                elif len(bounds) == 2 and 0 <= bounds[0] <= bounds[1]:
                    result.update(range(bounds[0], bounds[1] + 1))
                else:
                    return None
            return result
        except (OSError, ValueError):
            return None

    if vendor_id is None:
        try:
            vendor_match = re.search(
                r"^vendor_id\s*:\s*(\S+)",
                Path("/proc/cpuinfo").read_text(encoding = "utf-8"),
                flags = re.MULTILINE,
            )
            vendor_id = vendor_match.group(1) if vendor_match else ""
        except OSError:
            vendor_id = ""
    siblings: list[str] = []
    capacities: list[Optional[int]] = []
    cpu = 0
    while logical_cpus is None or cpu < logical_cpus:
        cpu_path = cpu_root / f"cpu{cpu}"
        try:
            sibling_set = (
                (cpu_path / "topology" / "thread_siblings").read_text(encoding = "utf-8").strip()
            )
        except OSError:
            break
        if not sibling_set:
            break
        siblings.append(sibling_set)
        try:
            capacities.append(int((cpu_path / "cpu_capacity").read_text(encoding = "utf-8").strip()))
        except (OSError, ValueError):
            capacities.append(None)
        cpu += 1
    if not siblings:
        return None
    online_cpus = cpu_list(cpu_root / "online")
    active_siblings = {
        sibling_set
        for cpu, sibling_set in enumerate(siblings)
        if not online_cpus or cpu in online_cpus
    }
    if not active_siblings:
        return None
    physical_count = len(active_siblings)
    if vendor_id == "GenuineIntel":
        native_count = len(online_cpus) if online_cpus else len(siblings)

        def hybrid_math_count(performance_cpus: set[int]) -> int:
            should_probe = pinnable_cpus is None and (
                cpu_root == Path("/sys/devices/system/cpu")
                if probe_affinity is None
                else probe_affinity
            )

            def count(pin_cpus: bool) -> int:
                result = 0
                cpu = 0
                while cpu < native_count:
                    if online_cpus and cpu not in online_cpus:
                        return physical_count
                    if pinnable_cpus is not None and cpu not in pinnable_cpus:
                        return physical_count
                    if pin_cpus:
                        try:
                            os.sched_setaffinity(0, {cpu})
                        except OSError:
                            return physical_count
                    if cpu not in performance_cpus:
                        cpu += 1
                        continue
                    result += 1
                    cpu += 2
                return result or physical_count

            if not should_probe:
                return count(False)
            if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
                return physical_count

            answer = [physical_count]

            def probe() -> None:
                try:
                    saved_affinity = os.sched_getaffinity(0)
                except OSError:
                    return
                try:
                    answer[0] = count(True)
                finally:
                    try:
                        os.sched_setaffinity(0, saved_affinity)
                    except OSError:
                        pass

            worker = threading.Thread(target = probe)
            try:
                worker.start()
                worker.join()
            except RuntimeError:
                return physical_count
            return answer[0]

        core_mask = cpu_list(event_source_root / "cpu_core" / "cpus")
        atom_path = event_source_root / "cpu_atom"
        lowpower_path = event_source_root / "cpu_lowpower"
        hybrid_pmu = atom_path.exists() or lowpower_path.exists()
        if core_mask:
            return hybrid_math_count(core_mask)
        if hybrid_pmu:
            atom_mask = cpu_list(atom_path / "cpus") or cpu_list(lowpower_path / "cpus")
            if core_mask == set() and atom_mask:
                return physical_count
            return 1
        active_capacities = [
            capacity
            for cpu, capacity in enumerate(capacities)
            if not online_cpus or cpu in online_cpus
        ]
        if (
            all(capacity is not None for capacity in active_capacities)
            and len(set(active_capacities)) > 1
        ):
            fastest = max(capacity for capacity in active_capacities if capacity is not None)
            return hybrid_math_count(
                {
                    cpu
                    for cpu, capacity in enumerate(capacities)
                    if (not online_cpus or cpu in online_cpus) and capacity == fastest
                }
            )
    return physical_count


def _studio_cpu_thread_cap(env: Mapping[str, str]) -> Optional[int]:
    # run.py and main.py reject an invalid value; other callers keep llama.cpp's default.
    try:
        cap = int(env.get("UNSLOTH_CPU_THREADS") or 0)
    except ValueError:
        return None
    return cap if cap > 0 else None


def _spilled_decode_threads(
    n_threads: Optional[int] = None, extra_args: Optional[Iterable[str]] = None
) -> Optional[int]:
    """Physical cores as llama.cpp counts them, not os.cpu_count, capped by an inherited affinity mask or cgroup quota; inherited LLAMA_ARG_THREADS is ignored; explicit -C / --cpu-mask affinity or oversubscription returns None."""
    requested: Optional[int] = None
    if n_threads is not None and n_threads > 0:
        requested = int(n_threads)
    args = [str(arg) for arg in extra_args] if extra_args else []
    if any(arg.partition("=")[0] in _GENERATION_CPU_AFFINITY_FLAGS for arg in args):
        return None
    for i, arg in enumerate(args):
        name, _, inline = arg.partition("=")
        if name not in _THREAD_OVERRIDE_FLAGS:
            continue
        value = inline if inline else (args[i + 1] if i + 1 < len(args) else "")
        try:
            requested = int(value.strip())
        except (TypeError, ValueError):
            continue
    physical: Optional[int] = None
    logical: Optional[int] = None
    affinity_count: Optional[int] = None
    if sys.platform.startswith("linux"):
        if hasattr(os, "sched_getaffinity"):
            try:
                affinity_count = len(os.sched_getaffinity(0))
            except OSError:
                pass
        if os.uname().machine.lower() in ("x86_64", "amd64"):
            physical = _linux_math_core_count()
    try:
        import psutil

        answer = psutil.cpu_count(logical = True)
        if answer and answer > 0:
            logical = int(answer)
        if physical is None:
            answer = psutil.cpu_count(logical = False)
            if answer and answer > 0:
                physical = int(answer)
    except Exception:
        pass
    if logical is None:
        logical = os.cpu_count()
    if physical is None:
        physical = logical if logical and logical <= 4 else (logical // 2 if logical else 4)
    allowed = _restricted_cpu_count(affinity_count, logical)
    if allowed is not None:
        # A cpuset / taskset or cgroup quota caps what decode can use; Studio launches that many threads.
        physical = max(1, min(physical, allowed))
    if requested is None:
        return physical
    actual = requested if requested > 0 else (logical or os.cpu_count() or physical)
    if actual > physical:
        return None
    return max(1, actual)


def _restricted_cpu_count(affinity_count: Optional[int], logical: Optional[int]) -> Optional[int]:
    """CPUs this process may run on when an affinity mask or a cgroup quota leaves fewer than ``logical``; else None."""
    if not logical or not sys.platform.startswith("linux"):
        return None
    try:
        from core.inference.cpu_quota import _cgroup_cpu_limit
        quota = _cgroup_cpu_limit()
    except Exception:
        quota = None
    allowed = [n for n in (affinity_count, quota) if n is not None and 0 < n < logical]
    return min(allowed) if allowed else None


def _small_smt_host_threads(extra_args: Optional[Iterable[str]] = None) -> Optional[int]:
    """Every logical CPU on an unrestricted host with at most 2 physical cores and SMT, where llama.cpp's physical-core
    default leaves the siblings idle; None elsewhere or with an explicit -C / --cpu-mask."""
    args = [str(arg) for arg in extra_args] if extra_args else []
    if any(arg.partition("=")[0] in _GENERATION_CPU_AFFINITY_FLAGS for arg in args):
        return None
    try:
        import psutil
        logical = psutil.cpu_count(logical = True)
        physical = psutil.cpu_count(logical = False)
    except Exception:
        return None
    if not logical or not physical or physical > 2 or logical <= physical:
        return None
    if hasattr(os, "sched_getaffinity"):
        try:
            if len(os.sched_getaffinity(0)) < logical:
                return None
        except OSError:
            return None
    return int(logical)


def _restricted_cpu_default_threads(extra_args: Optional[Iterable[str]] = None) -> Optional[int]:
    """Thread count for a launch that sets none, only on a restricted host (llama.cpp ignores the affinity mask and
    cgroup quota and would oversubscribe); None keeps llama.cpp's default, as does an explicit -C / --cpu-mask."""
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_getaffinity"):
        return None
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except OSError:
        return None
    try:
        import psutil
        logical = psutil.cpu_count(logical = True) or os.cpu_count()
    except Exception:
        logical = os.cpu_count()
    if _restricted_cpu_count(affinity_count, logical) is None:
        return None
    args = [str(arg) for arg in extra_args] if extra_args else []
    if any(arg.partition("=")[0] in _GENERATION_CPU_AFFINITY_FLAGS for arg in args):
        return None
    return _spilled_decode_threads()


def _strip_flag_pairs(args: Iterable[str], flags: frozenset[str]) -> list[str]:
    """Drop each ``flag value`` pair naming one of ``flags``."""
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if str(arg) in flags:
            skip = True
            continue
        out.append(str(arg))
    return out


# common_params defaults in the bundled llama.cpp runtime.
_DEFAULT_LLAMA_N_BATCH = 2048
_DEFAULT_LLAMA_N_UBATCH = 512
# Non-causal image decoding needs one image chunk per micro-batch; limits from clip.cpp.
_MMPROJ_NON_CAUSAL_IMAGE_TOKENS = {
    "gemma4v": 1120,
    "gemma4uv": 1120,
    "gemma3": 256,
    "deepseek4v": 384,
}
# A projector whose family we cannot read gets headroom instead of a ceiling.
_MMPROJ_UNKNOWN_UBATCH = 2048
_GEMMA4V_CAUSAL_TEXT_N_EMBD = frozenset({1536, 2560})  # E2B and E4B
_LLAMA_ARG_FALSE_VALUES = frozenset({"off", "disabled", "false", "0"})
_LLAMA_ARG_AUTO_VALUES = frozenset({"auto", "-1"})
_LLAMA_ARG_TRUE_OR_AUTO_VALUES = _LLAMA_ARG_TRUE_VALUES | _LLAMA_ARG_AUTO_VALUES
_LLAMA_ARG_TRUE_FALSE_AUTO_VALUES = _LLAMA_ARG_TRUE_OR_AUTO_VALUES | _LLAMA_ARG_FALSE_VALUES


def _args_put_experts_on_cpu(argv: Optional[Iterable[str]], env: Mapping[str, str]) -> bool:
    """--cpu-moe or --n-cpu-moe N > 0 (argv, else their LLAMA_ARG_* twins): routed experts stay in host RAM."""
    argv = list(argv or ())
    if _extra_args_set_any_flag(argv, {"--cpu-moe", "-cmoe"}):
        return True
    raw = _extra_args_device(argv, frozenset({"--n-cpu-moe", "-ncmoe"}))
    if raw is None:
        if env.get("LLAMA_ARG_CPU_MOE") in _LLAMA_ARG_TRUE_VALUES:
            return True
        raw = env.get("LLAMA_ARG_N_CPU_MOE")
    return _is_positive_int(raw)


def _args_keep_target_on_cpu(argv: Optional[Iterable[str]], env: Mapping[str, str]) -> bool:
    """-ngl 0 (argv, else LLAMA_ARG_N_GPU_LAYERS) or a CPU device pick: no target layer is offloaded."""
    argv = list(argv or ())
    if _device_selection_is_cpu(argv, env):
        return True
    try:
        requested = parse_gpu_layers_override(argv)
    except ValueError:
        return False
    if requested is None:
        raw = (env.get("LLAMA_ARG_N_GPU_LAYERS") or "").strip()
        requested = int(raw) if raw.lstrip("-").isdigit() else None
    return requested == 0


def _diffusion_manual_ngl(gpu_memory_mode: str, gpu_layers: int) -> Optional[int]:
    """The --ngl the diffusion runner launches with, set only by an explicit manual count, else None; shared with dedup guards so an inert pref cannot loop."""
    return int(gpu_layers) if (gpu_memory_mode == "manual" and int(gpu_layers) >= 0) else None


def _scale_diffusion_required_gb(required_gb: float, ngl: int, n_layers: Optional[int]) -> float:
    """Only ngl resident layers compete for VRAM, so sizing the whole file 409s a split that fits; an unknown layer count keeps the full estimate."""
    if not n_layers or n_layers <= 0 or ngl >= n_layers:
        return required_gb
    return required_gb * (ngl / n_layers)


# The runner's own CUDA context, which the free reading taken before spawn cannot see.
_DIFFUSION_RUNNER_OVERHEAD_MIB = 512.0
# Context the fitted split leaves room for when the runner auto-sizes (maxtok 0).
_DIFFUSION_FIT_CTX = 4096


def _diffusion_auto_ngl(
    file_bytes: int,
    n_layers: Optional[int],
    n_head: Optional[int],
    maxtok: int,
    free_mib: float,
    total_mib: float,
    *,
    sysmem_fallback: bool = False,
) -> Optional[int]:
    """GPU layers for an Auto-mode diffusion load, or None to keep every layer on the GPU.

    Only a GGUF that cannot fit moves: all layers die in cudaMalloc, or on Windows spill into
    shared system memory until RAM and the page file run out (#6456). The split leaves room
    for the compute buffer (measured 1.75x the [n_head, N, N] fp32 scores) and the 8% of VRAM
    the runner's context probe keeps free (diffusion-gemma-visual-server.cpp)."""
    if not file_bytes or not n_layers or n_layers <= 0 or (free_mib <= 0 and total_mib <= 0):
        return None
    usable = _vram_usable_mib(
        free_mib, total_mib, _active_vram_fraction(), sysmem_fallback = sysmem_fallback
    )
    usable -= _DIFFUSION_RUNNER_OVERHEAD_MIB
    file_mib = file_bytes / (1024 * 1024)
    if file_mib <= usable:
        return None
    # Mirrors unsloth_zoo's _canvas_maxtok: larger requests are sent as 0 (auto-size).
    n_ctx = maxtok if 0 < maxtok <= 8192 else _DIFFUSION_FIT_CTX
    scores_mib = max(1, n_head or 1) * n_ctx * n_ctx * 4 / (1024 * 1024)
    ctx_reserve = 1.75 * scores_mib + 0.08 * (total_mib if total_mib > 0 else free_mib)
    # The whole file over the block count also charges token_embd, which stays on the CPU.
    per_layer_mib = file_mib / n_layers
    return max(0, min(n_layers - 1, int((usable - ctx_reserve) // per_layer_mib)))


def _source_declares_option(source: str, option: str) -> bool:
    """Parsed with ast, not grepped (substring hits comments, misses quoted flags); falls back to a substring scan when the file will not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return option in source
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and arg.value == option:
                return True
    return False


def _shim_supports_ngl(shim_cmd: List[str]) -> bool:
    """Reads the source, not a spawned probe; an unsloth_zoo lacking --ngl makes argparse exit."""
    # Key on the command shape, not the suffix, and probe that exact override file.
    if len(shim_cmd) >= 2 and "-m" not in shim_cmd:
        candidates = [Path(shim_cmd[-1])]
    else:
        candidates = []
        try:
            import importlib.util
            spec = importlib.util.find_spec("unsloth_zoo")
            if spec is not None and spec.submodule_search_locations:
                pkg_dir = Path(list(spec.submodule_search_locations)[0])
                candidates.append(pkg_dir / "diffusion_studio" / "shim.py")
        except Exception:
            return False
    for path in candidates:
        try:
            source = path.read_text(encoding = "utf-8", errors = "ignore")
        except OSError:
            continue
        if _source_declares_option(source, "--ngl"):
            return True
    return False


def _visual_server_splits_gpus(visual_bin: Optional[str]) -> bool:
    """Whether the diffusion visual server survives a model split over several GPUs.

    Builds before the fix abort on the first request once split: with the prompt-KV store
    off (it is single-device) every [prompt|canvas] row asked for logits past the server's
    canvas-sized output cap. Fixed builds answer ``--capabilities`` with ``multi_gpu_split``;
    read that literal from the binary rather than spawning it, since an old build takes
    10-30 s to fail on the unknown argument.
    """
    if not visual_bin:
        return False
    try:
        st = os.stat(visual_bin)
    except OSError:
        return False
    return _binary_has_marker(visual_bin, st.st_mtime_ns, st.st_size, b"multi_gpu_split")


@functools.lru_cache(maxsize = 16)
def _binary_has_any_marker(path: str, _mtime_ns: int, _size: int, markers: tuple) -> bool:
    """One read of ``path`` for several markers."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return False
    return any(marker in data for marker in markers)


@functools.lru_cache(maxsize = 16)
def _binary_has_marker(path: str, _mtime_ns: int, _size: int, marker: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            return marker in f.read()
    except OSError:
        return False


# No --help flag or build number announces it: read what the new fit path compiles in. The
# first fork version logged this trace string; the one shipped since (b12588 and later)
# measures every borrowed draft up front in common_fit_draft_target, which logs nothing of
# its own, so its symbol name in the common library is the only trace.
_FIT_MEASURES_BORROWED_DRAFT_MARKERS = (
    b"measuring the extra model next to an allocation-free target context",
    b"common_fit_draft_target",
)
_LLAMA_COMMON_LIB_NAMES = (
    "libllama-common.so.0",
    # The soname moved to 1 with the shared-library version bump the prebuilds ship.
    "libllama-common.so.1",
    "libllama-common.so",
    "libllama-common.0.dylib",
    "libllama-common.1.dylib",
    "libllama-common.dylib",
    "llama-common.dll",
)
# The server links libllama-server-impl, which links libllama-common.
_LLAMA_SERVER_IMPL_LIB_NAMES = (
    "libllama-server-impl.so",
    "libllama-server-impl.dylib",
    "llama-server-impl.dll",
)


# (path, mtime_ns, size) -> embedded library names; the server binary is ~100 MB.
_LINKED_LIB_NAMES_CACHE: dict = {}


def _linked_llama_libs(binary: Path, lib_dir: Path) -> list:
    """Libraries linked by name (DT_NEEDED, LC_LOAD_DYLIB, PE imports), not stray siblings."""
    try:
        st = binary.stat()
        key = (str(binary), st.st_mtime_ns, st.st_size)
    except OSError:
        return []
    embedded = _LINKED_LIB_NAMES_CACHE.get(key)
    if embedded is None:
        try:
            data = binary.read_bytes()
        except OSError:
            return []
        embedded = tuple(
            tuple(n for n in names if n.encode() in data)
            for names in (_LLAMA_SERVER_IMPL_LIB_NAMES, _LLAMA_COMMON_LIB_NAMES)
        )
        _LINKED_LIB_NAMES_CACHE[key] = embedded
    linked = []
    for names in embedded:
        hit = next((n for n in names if (lib_dir / n).exists()), None)
        if hit is not None:
            linked.append(lib_dir / hit)
    return linked


def _swa_full_from_args_or_env(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether llama.cpp receives the enable-only full-size SWA option."""
    if _extra_args_set_any_flag(extra_args, {"--swa-full"}):
        return True
    value = (os.environ if env is None else env).get("LLAMA_ARG_SWA_FULL")
    return value in _LLAMA_ARG_TRUE_VALUES


def _reasoning_from_env(env: Mapping[str, str]) -> Optional[bool]:
    value = env.get("LLAMA_ARG_REASONING")
    if value in _LLAMA_ARG_TRUE_VALUES:
        return True
    if value in _LLAMA_ARG_FALSE_VALUES:
        return False
    return None


def _reasoning_preserve_from_args_or_env(
    extra_args: Optional[Iterable[str]], env: Mapping[str, str]
) -> Optional[bool]:
    """The user's --[no-]reasoning-preserve choice, else None: last flag wins, as in
    llama.cpp's parser, and the extras beat the inherited LLAMA_ARG_REASONING_PRESERVE."""
    choice: Optional[bool] = None
    for raw in extra_args or ():
        flag = _flag_name(str(raw))
        if flag == "--reasoning-preserve":
            choice = True
        elif flag == "--no-reasoning-preserve":
            choice = False
    if choice is not None:
        return choice
    value = env.get("LLAMA_ARG_REASONING_PRESERVE")
    if value in _LLAMA_ARG_TRUE_VALUES:
        return True
    if value in _LLAMA_ARG_FALSE_VALUES:
        return False
    return None


def _template_preserves_thinking_by_default(template: str, context: Mapping) -> bool:
    """Whether ``template`` replays an earlier turn's reasoning with preserve_thinking
    omitted (Qwen3.8's own does, ``|default(false)`` does not); False if unrenderable."""
    from core.inference.chat_template_helpers import compile_runtime_chat_template

    marker = "unsloth-preserve-thinking-probe"
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": marker},
        {"role": "user", "content": "q2"},
    ]
    try:
        rendered = compile_runtime_chat_template(template, trim_blocks = True).render(
            **{**context, "messages": messages, "add_generation_prompt": True}
        )
    except Exception:
        return False
    return marker in rendered


def _reasoning_effort_from_env(env: Mapping[str, str]) -> Optional[str]:
    value = env.get("LLAMA_ARG_REASONING_EFFORT")
    return None if value == "default" else value


def _env_asks_for_the_native_context(env: Optional[Mapping[str, str]] = None) -> bool:
    """LLAMA_ARG_CTX_SIZE=0 pins the native context, as -c 0 does; llama.cpp rejects unparseable ones."""
    value = (os.environ if env is None else env).get("LLAMA_ARG_CTX_SIZE")
    try:
        return int(str(value).strip()) == 0
    except (AttributeError, TypeError, ValueError):
        return False


def _env_ctx_checkpoints_override(env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """Env count is explicit: an emitted --ctx-checkpoints would overrule it, so the auto cap yields."""
    value = (os.environ if env is None else env).get("LLAMA_ARG_CTX_CHECKPOINTS")
    try:
        count = int(str(value).strip())
    except (AttributeError, TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _kv_offload_from_args(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """LLAMA_ARG_NO_KV_OFFLOAD counts by presence, even when empty, and forces KV offload off; a CLI -kvo beats a false LLAMA_ARG_KV_OFFLOAD."""
    source_env = os.environ if env is None else env
    enabled = True
    if source_env.get("LLAMA_ARG_NO_KV_OFFLOAD") is not None:
        enabled = False
    else:
        value = source_env.get("LLAMA_ARG_KV_OFFLOAD")
        if value in _LLAMA_ARG_FALSE_VALUES:
            enabled = False
        elif value in _LLAMA_ARG_TRUE_VALUES:
            enabled = True
    for raw in extra_args or ():
        flag = _flag_name(str(raw))
        if flag in {"-kvo", "--kv-offload"}:
            enabled = True
        elif flag in {"-nkvo", "--no-kv-offload"}:
            enabled = False
    return enabled


def _is_positive_int(value: Optional[str]) -> bool:
    """Whether ``value`` parses as an int > 0 (llama.cpp's std::stoi)."""
    try:
        return int(str(value).strip()) > 0
    except (TypeError, ValueError):
        return False


def _args_place_tensors_on_cpu(extra_args: Optional[Iterable[str]] = None) -> bool:
    """True when extras keep weights on CPU whatever the layer count says; a CPU-MoE or CPU-FFN count counts only when positive (-ncmoe 0 places nothing)."""
    values = [str(raw) for raw in extra_args or ()]
    for i, raw in enumerate(values):
        flag = _flag_name(raw)
        # Any -ot counts, even if it matches nothing: non-empty is enough, and the pattern is not guessed at.
        if flag in _CPU_PLACEMENT_PRESENCE_FLAGS:
            return True
        if flag in _CPU_MOE_COUNT_FLAGS | _CPU_FFN_COUNT_FLAGS:
            _, eq, inline = raw.partition("=")
            if _is_positive_int(inline if eq else (values[i + 1] if i + 1 < len(values) else "")):
                return True
    return False


def _env_places_tensors_on_cpu(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when inherited env keeps weights on CPU whatever argv says; it survives argv stripping, and the host-residency gate must not miss it."""
    source_env = os.environ if env is None else env
    return bool(
        source_env.get("LLAMA_ARG_OVERRIDE_TENSOR")
        or source_env.get("LLAMA_ARG_CPU_MOE") in _LLAMA_ARG_TRUE_VALUES
        or _is_positive_int(source_env.get("LLAMA_ARG_N_CPU_MOE"))
        or _is_positive_int(source_env.get("LLAMA_ARG_N_CPU_FFN"))
    )


def _env_fixes_gpu_layers(env: Optional[Mapping[str, str]] = None) -> bool:
    """Any inherited count but auto/-1 overrides the fit; empty counts as unset (stoi would throw)."""
    raw = (os.environ if env is None else env).get("LLAMA_ARG_N_GPU_LAYERS")
    value = str(raw or "").strip().lower()
    return bool(value) and value not in _LLAMA_ARG_AUTO_VALUES


def _layer_count_keeps_every_layer_on_gpu(
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
    n_layers: Optional[int] = None,
) -> bool:
    """No user or inherited -ngl, or one covering every layer (auto, -1, all, >= n_layers); argv beats env."""
    if _extra_args_set_any_flag(extra_args, _GPU_LAYER_FLAGS):
        try:
            value = parse_gpu_layers_override(extra_args)
        except ValueError:
            return False
        if value is None:
            return False
    else:
        raw = str((os.environ if env is None else env).get("LLAMA_ARG_N_GPU_LAYERS") or "")
        raw = raw.strip().lower()
        if not raw or raw in _LLAMA_ARG_AUTO_VALUES or raw == "all":
            return True
        try:
            value = int(raw)
        except ValueError:
            return False
    # Studio's own full offload is -ngl -1 --fit off; "all" parses to 2**31 - 1.
    if value < 0 or value >= 2**31 - 1:
        return True
    return bool(n_layers) and value >= int(n_layers)


def _pipeline_parallel_disabled_by_args(
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
    n_layers: Optional[int] = None,
) -> bool:
    """Pipelining needs -sm layer, KV offload on, no tensor overrides (-ot, -cmoe, -ncmoe, not -otd); ambiguous input stays pipelined, as under-reserving OOMs."""
    source_env = os.environ if env is None else env
    if _env_places_tensors_on_cpu(source_env):
        return True
    if not _kv_offload_from_args(extra_args, env = env):
        return True
    # -sm tensor reaches here only after a downgrade strips it, so only none/row disable it.
    split_mode = parse_split_mode_override(extra_args)
    if split_mode is not None and split_mode.strip().lower() not in {"layer", "tensor"}:
        return True
    # Pipelining needs n_gpu_layers > n_layer_all (block_count, not the MTP-less hparams n_layer); a user -ngl that cannot exceed it turns it off.
    if n_layers:
        try:
            gpu_layers = parse_gpu_layers_override(extra_args)
        except ValueError:
            gpu_layers = None  # malformed: unknown, so keep the step
        if gpu_layers is not None and 0 <= gpu_layers <= n_layers:
            return True
    # Same predicate as the Model Memory host-residency gate; -ncmoe 0 pushes no override, so pipelining stays on.
    return _args_place_tensors_on_cpu(extra_args)


def _kv_unified_from_args(
    extra_args: Optional[Iterable[str]],
    default: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Resolve llama.cpp's environment and last-wins unified KV flags."""
    enabled = False
    value = (os.environ if env is None else env).get("LLAMA_ARG_KV_UNIFIED")
    if value in _LLAMA_ARG_TRUE_VALUES:
        enabled = True
    elif value in _LLAMA_ARG_FALSE_VALUES:
        enabled = False
    if default:
        # Unsloth's managed --kv-unified is appended after environment parsing and before user extras.
        enabled = True
    for raw in extra_args or ():
        flag = _flag_name(str(raw))
        if flag in {"-kvu", "--kv-unified"}:
            enabled = True
        elif flag in {"-no-kvu", "--no-kv-unified"}:
            enabled = False
    return enabled


# llama.cpp forces flash attention off for Grok (KQ logit softcap).
_FLASH_ATTN_INCOMPATIBLE_ARCHITECTURES = frozenset({"grok"})


def _architecture_forces_flash_attn_off(architecture: Optional[str]) -> bool:
    """Whether llama.cpp will disable flash attention for this architecture on its own."""
    return str(architecture or "").strip().lower() in _FLASH_ATTN_INCOMPATIBLE_ARCHITECTURES


def _planned_flash_attn_state(
    extra_args: Optional[Iterable[str]] = None,
    *,
    planned_cache_types: Optional[tuple[str, str]] = None,
    supports_flash_attn: bool = True,
    tensor_parallel: bool = False,
    architecture: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """One answer for the estimate and argv: with flash attention off the estimator floors V at f16
    and pads it model-wide; resolving separately prices a different load (#9697, #10489)."""
    if not supports_flash_attn:
        return False
    if _architecture_forces_flash_attn_off(architecture):
        # Ahead of every rule below, as llama.cpp puts it ahead of both its own upgrades.
        return False
    v_type = (planned_cache_types[1] if planned_cache_types else "f16") or "f16"
    quantized_v = str(v_type).strip().lower() not in {"f16", "bf16", "f32"}
    if quantized_v:
        # Not a choice: llama.cpp turns it on itself rather than refusing the load.
        return True
    # Prepended: load_model appends a managed --flash-attn on that only user extras beat.
    effective_args = ["--flash-attn", "on", *(str(arg) for arg in extra_args or ())]
    if _asked_for_auto_flash_attn(effective_args, env = env):
        if _effective_tensor_parallel(extra_args, tensor_parallel, env):
            # Not undecided: llama.cpp upgrades AUTO to ENABLED under SPLIT_MODE_TENSOR.
            return True
        # ``auto`` is decided at load time and can come back no; size for the costlier answer.
        return False
    return _flash_attn_enabled_from_args(effective_args, default = True, env = env)


def _user_fit_disabled(
    extra_args: Optional[Iterable[str]] = None, *, env: Optional[Mapping[str, str]] = None
) -> bool:
    """Whether the USER has turned llama.cpp's fitter off, last-wins: Unsloth's own token
    comes first and a retry rewrites it, so only a user's later value survives a re-place."""
    values = [str(arg) for arg in extra_args] if extra_args else []
    asked: Optional[str] = None
    inherited = (os.environ if env is None else env).get("LLAMA_ARG_FIT")
    if inherited is not None and str(inherited).strip():
        asked = str(inherited).strip()
    for i, raw in enumerate(values):
        if _flag_name(raw) not in {"-fit", "--fit"}:
            continue
        _, eq, inline = raw.partition("=")
        value = inline if eq else "on"
        if not eq and i + 1 < len(values):
            value = values[i + 1]
        asked = value
    return str(asked).strip().lower() in {"off", "0", "false", "no", "disabled"}


def _placement_is_fitter_proof(
    extra_args: Optional[Iterable[str]] = None,
    *,
    gpu_layers: Optional[int] = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Whether a layer count llama.cpp's fitter refuses to move owns this placement:
    ``common_params_fit_impl`` throws "n_gpu_layers already set by user" (common/fit.cpp:377)
    for any value but -1, so re-enabling the fitter for a respawn buys nothing."""
    if gpu_layers is not None and gpu_layers >= 0:
        return True
    values = [str(arg) for arg in extra_args] if extra_args else []
    for i, raw in enumerate(values):
        if _flag_name(raw) not in _GPU_LAYER_FLAGS:
            continue
        _, eq, inline = raw.partition("=")
        value = inline if eq else ""
        if not eq and i + 1 < len(values):
            value = values[i + 1]
        value = value.strip().lower()
        if value and value not in _LLAMA_ARG_AUTO_VALUES:
            return True
    return bool(_env_fixes_gpu_layers(env))


def _reserved_flash_attn_state(
    planned: bool,
    extra_args: Optional[Iterable[str]] = None,
    *,
    tensor_parallel: bool = False,
    gpu_layers: Optional[int] = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """A flash-attn respawn pads V model-wide and may not be re-placed, so keep the planned state; tensor mode has no respawn, so skip this."""
    if not planned:
        return planned
    if _effective_tensor_parallel(extra_args, tensor_parallel, env):
        return planned
    if _user_fit_disabled(extra_args, env = env):
        return False
    if _placement_is_fitter_proof(extra_args, gpu_layers = gpu_layers, env = env):
        return False
    return planned


def _asked_for_auto_flash_attn(
    extra_args: Optional[Iterable[str]] = None, *, env: Optional[Mapping[str, str]] = None
) -> bool:
    """``_flash_attn_enabled_from_args`` folds auto into True because it answers what the
    argv will SAY; sizing needs to know nobody has decided yet."""
    asked: Optional[str] = None
    value = (os.environ if env is None else env).get("LLAMA_ARG_FLASH_ATTN")
    if value in _LLAMA_ARG_TRUE_FALSE_AUTO_VALUES:
        asked = value
    values = [str(arg) for arg in extra_args] if extra_args else []
    for i, raw in enumerate(values):
        if _flag_name(raw) not in {"-fa", "--flash-attn"}:
            continue
        _, eq, inline = raw.partition("=")
        value = inline if eq else "on"
        if not eq and i + 1 < len(values) and values[i + 1] in _LLAMA_ARG_TRUE_FALSE_AUTO_VALUES:
            value = values[i + 1]
        asked = value
    return asked in _LLAMA_ARG_AUTO_VALUES


def _flash_attn_enabled_from_args(
    args: Optional[Iterable[str]],
    default: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Resolve llama.cpp's environment and last-wins flash-attention settings."""
    enabled = default
    # llama.cpp applies the env before argv, so the CLI still wins.
    value = (os.environ if env is None else env).get("LLAMA_ARG_FLASH_ATTN")
    if value in _LLAMA_ARG_FALSE_VALUES:
        enabled = False
    elif value in _LLAMA_ARG_TRUE_OR_AUTO_VALUES:
        enabled = True
    values = [str(arg) for arg in args] if args else []
    for i, raw in enumerate(values):
        if _flag_name(raw) not in {"-fa", "--flash-attn"}:
            continue
        _, eq, inline = raw.partition("=")
        value = inline if eq else "on"
        if not eq and i + 1 < len(values) and values[i + 1] in _LLAMA_ARG_TRUE_FALSE_AUTO_VALUES:
            value = values[i + 1]
        if value in _LLAMA_ARG_FALSE_VALUES:
            enabled = False
        elif value in _LLAMA_ARG_TRUE_OR_AUTO_VALUES:
            enabled = True
    return enabled


def _effective_spec_type(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> Optional[str]:
    """Display label only: llama.cpp accumulates spec types, so ask _extra_args_requests_mtp for MTP."""
    args = [str(a) for a in extra_args] if extra_args else []
    cli_present = False
    cli_value: Optional[str] = None
    for i, raw in enumerate(args):
        flag = _flag_name(raw)
        _, eq, inline = raw.partition("=")
        if flag == "--spec-default":
            cli_present = True
            cli_value = "default"
            continue
        if flag != "--spec-type":
            continue
        cli_present = True
        cli_value = inline if eq else (args[i + 1] if i + 1 < len(args) else "")
    if cli_present:
        return cli_value
    return (os.environ if env is None else env).get("LLAMA_ARG_SPEC_TYPE")


def _child_spec_env(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> Mapping[str, str]:
    """Spec env the child sees: empty unless extras name --spec-type (launch scrubs LLAMA_ARG_SPEC_*); predict from this, not os.environ."""
    if not _extra_args_set_spec_type(extra_args):
        return {}
    return os.environ if env is None else env


# Spec types giving the target context recurrent-state rollback snapshots; both MTP spellings are listed since builds advertise either name.
_TARGET_ROLLBACK_SPEC_TYPES = frozenset(
    {"mtp", "draft-mtp", "draft-eagle3", "draft-dflash", "draft-dspark"}
)


# Mirrors llama.cpp is_recr_impl for SSM headers with no full_attention_interval.
_SSM_EVERY_LAYER_ARCHS = frozenset({"mamba", "mamba2", "falcon-h1"})
# The looped Inkling 2 layout in llama.cpp: physical layers in block_count, cache slots expanded at load.
_LOOP_SLOT_ARCHS = frozenset({"inkling2_loop"})
# The visit-indexed Inkling 2 layout: block_count counts visits, the file stores only the physical layers.
_LOOP_VISIT_ARCHS = frozenset({"inkling2"})
# Both GGUF layouts of Inkling 2 run the same relative-bias attention graph.
_INKLING2_ARCHS = frozenset({"inkling2", "inkling2_loop"})


def _dspark_default_draft_n_max(architecture: Optional[str]) -> int:
    """DSpark draft depth when nothing names one. Inkling 2 drafts 2: on B200 it decodes 1.15-1.28x vs 1.04-1.13x
    at 3 (both Studio sampling defaults, UD-Q4_K_XL and UD-IQ1_S), since the third token is rarely accepted."""
    return 2 if architecture in _INKLING2_ARCHS else 3


# Qwen4 MTP draft depth on every platform (see _mtp_default_draft_n_max).
_QWEN4_MTP_DRAFT_N_MAX = 2
# 3 again (12-10): with Auto back on MTP, 2 decoded slower than 3 in a real two-turn coding chat on a Windows
# RTX 5090. PR #22210 measured 3 winning ~1-6% at d0 and losing 2-11% at 16K;
# UNSLOTH_QWEN4_MTP_NEW_HEAD_DRAFT_N_MAX=2 restores 2.
_QWEN4_NEW_HEAD_MTP_DRAFT_N_MAX = 3
# Conservative: nothing between d0 and 16K is measured.
_QWEN4_NEW_HEAD_SHORT_CTX_MAX = 8192
_QWEN4_NEW_HEAD_SHORT_CTX_DRAFT_N_MAX = 3
_QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV = "UNSLOTH_QWEN4_MTP_NEW_HEAD_DRAFT_N_MAX"
_QWEN4_NEW_HEAD_DEEPER_BACKENDS = frozenset({"cuda", "rocm"})
# CUDA / ROCm split across GPUs: each verify crosses the cards, so only the first draft pays (Vulkan unmeasured).
_QWEN4_SPLIT_MTP_DRAFT_N_MAX = 1
# DFlash2 sidecar draft depth when nothing names one, for Qwen4-35B-A3B + the RadixArk DFlash2 drafter (Q8_0), decode
# geomean over chat / code / reasoning / copy / 16K vs depth 3 through Studio's own resident launch (12-09):
# 5 on every resident discrete CUDA card measured: RTX PRO 6000 Blackwell +12%, 4090 +8%, A6000 +5%, 3090 +1%;
# 7 trails 5 on each. With the routed experts spilled to host RAM, 5+ lost 3-20% on every card (12-08), so 3.
# The integrated RTX Spark ("unified") peaks at 5; an AMD APU (Strix Halo, "apu" or "vulkan") peaks at 3.
# Backends not measured resident (ROCm, Vulkan, Metal, SYCL) and splits across GPUs take 3.
# Always clamped to the drafter's trained block size - 1 (dflash.block_size 8 -> 7).
# Only Qwen4 was measured at 5: every other DFlash target keeps the earlier table (resident CUDA 3).
# Fixed 5 is 5-12% slower than 3 (12-09, 5090/4090).
_DFLASH_DRAFT_N_MAX_RESIDENT_QWEN4 = {"cuda": 5, "unified": 5, "apu": 3}
_DFLASH_ADAPTIVE_BACKENDS = frozenset({"cuda"})
_DFLASH_DRAFT_N_MAX_FIXED_QWEN4_CUDA = 3
_DFLASH_DRAFT_N_MAX_RESIDENT = {"cuda": 3, "unified": 5, "apu": 3}
_DFLASH_DRAFT_N_MAX_SPILLED = 3
_DFLASH_DRAFT_N_MAX_SPLIT = 3
_DFLASH_DRAFT_N_MAX_FALLBACK = 3
# Qwen4 only: a positive integer here replaces the class default above (not an explicit depth, which always wins).
_DFLASH_DRAFT_N_MAX_ENV = "UNSLOTH_DFLASH_DRAFT_N_MAX"
# Auto no longer promotes a DFlash sidecar (12-10): on a Windows RTX 5090, DFlash2 decoded slower than MTP depth 3
# in a real two-turn coding chat. Choosing DFlash in the Speculative Decoding dropdown still uses it, and
# UNSLOTH_AUTO_DFLASH=1 restores the previous Auto behaviour (fetch the sidecar and prefer it).
_AUTO_DFLASH_ENV = "UNSLOTH_AUTO_DFLASH"


def _auto_dflash_enabled() -> bool:
    return str(os.environ.get(_AUTO_DFLASH_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _dflash_block_size(path: Optional[str]) -> Optional[int]:
    """dflash.block_size from the drafter header, None when unreadable."""
    if not path:
        return None
    try:
        from utils.models.gguf_metadata import read_gguf_ints  # noqa: PLC0415
        value = read_gguf_ints(str(path), {"dflash.block_size"}).get("dflash.block_size")
        return int(value) if value else None
    except Exception:
        return None


def _dflash_default_draft_n_max(
    path: Optional[str],
    *,
    backend: str,
    spilled: bool,
    split: bool = False,
    qwen4: bool = False,
    adaptive: bool = False,
) -> int:
    override = 0
    if qwen4:
        raw = str(os.environ.get(_DFLASH_DRAFT_N_MAX_ENV) or "").strip()
        try:
            override = int(raw)
        except ValueError:
            override = 0
    if override > 0:
        n = override
    elif spilled:
        n = _DFLASH_DRAFT_N_MAX_SPILLED
    elif split and qwen4:
        n = _DFLASH_DRAFT_N_MAX_SPLIT
    else:
        table = _DFLASH_DRAFT_N_MAX_RESIDENT_QWEN4 if qwen4 else _DFLASH_DRAFT_N_MAX_RESIDENT
        n = table.get(backend, _DFLASH_DRAFT_N_MAX_FALLBACK)
        if qwen4 and backend in _DFLASH_ADAPTIVE_BACKENDS and not adaptive:
            n = _DFLASH_DRAFT_N_MAX_FIXED_QWEN4_CUDA
    block = _dflash_block_size(path)
    return max(1, min(n, block - 1)) if block and block > 1 else n


def _dflash_wants_adaptive(
    *, backend: str, spilled: bool, split: bool, qwen4: bool, adaptive: bool
) -> bool:
    if not (
        adaptive and qwen4 and not spilled and not split and backend in _DFLASH_ADAPTIVE_BACKENDS
    ):
        return False
    try:
        return int(str(os.environ.get(_DFLASH_DRAFT_N_MAX_ENV) or "").strip()) <= 0
    except ValueError:
        return True


# unslothai/llama.cpp#544 tap fix: its getenv kill switch is the only trace, in libllama or a static server.
_DFLASH2_TAP_FIX_ENV = "LLAMA_DFLASH2_HC_MEAN"
_DFLASH2_TAP_FIX_RE = re.compile(re.escape(_DFLASH2_TAP_FIX_ENV.encode()))


def _llama_build_has_dflash2_tap_fix(binary: Optional[str]) -> bool:
    if not binary:
        return False
    try:
        if _lib_dir_matches(_llama_lib_dir(binary), _LLAMA_LIB_GLOBS, _DFLASH2_TAP_FIX_RE):
            return True
        server = _resolve_llama_binary(binary)
        st = server.stat()
        return server.is_file() and _lib_matches(
            str(server), st.st_mtime_ns, st.st_size, _DFLASH2_TAP_FIX_RE
        )
    except Exception:  # noqa: BLE001
        return False


def _dflash2_stream_mean_forced(env: Optional[Mapping[str, str]] = None) -> bool:
    raw = str((os.environ if env is None else env).get(_DFLASH2_TAP_FIX_ENV) or "").strip()
    m = re.match(r"[+-]?\d+", raw)
    return bool(m) and int(m.group(0)) != 0


def _qwen4_dflash2_target(
    model_path: Optional[str], model_names: Iterable[Optional[str]] = ()
) -> bool:
    """Read the GGUF's own header: backend metadata may still describe the resident model."""
    if not model_path:
        return False
    try:
        from utils.models.gguf_metadata import (  # noqa: PLC0415
            _read_gguf_string,
            read_gguf_architecture,
        )

        if read_gguf_architecture(str(model_path)) != "qwen4exp":
            return False
        header = tuple(
            _read_gguf_string(str(model_path), k) for k in ("general.name", "general.basename")
        )
        return _is_qwen4_family((*model_names, model_path), header)
    except Exception:  # noqa: BLE001
        return False


def _qwen4_dflash2_lacks_tap_fix(
    binary: Optional[str],
    model_path: Optional[str],
    model_names: Iterable[Optional[str]] = (),
) -> bool:
    if not _qwen4_dflash2_target(model_path, model_names):
        return False
    return _dflash2_stream_mean_forced() or not _llama_build_has_dflash2_tap_fix(binary)


_HF_CACHE_REPO_RE = re.compile(r"models--[^/\\]+--([^/\\]+)")


def _model_name_tails(name: str) -> List[str]:
    """The parts of a model id or path that name the model: a local file's name, a Hub id's repo (variant
    dropped), and the repo a Hub-cache path caches (a split file there may be named only by its shard).
    Other parent folders never count: a Flash-Next file under a folder called Qwen4-comparisons is not Qwen4."""
    text = str(name).strip().rstrip("/\\")
    # "org/repo:variant", but not a Windows drive letter.
    text = re.sub(r"(?<=..):[^:/\\]*$", "", text)
    tail = re.split(r"[/\\]", text)[-1]
    cache_repo = _HF_CACHE_REPO_RE.search(text)
    if not cache_repo:
        return [tail]
    if tail.lower().endswith(".gguf"):
        return [tail, cache_repo.group(1)]
    return [cache_repo.group(1)]


def _is_qwen4_family(
    model_names: Iterable[Optional[str]] = (), header_names: Iterable[Optional[str]] = ()
) -> bool:
    """Qwen4 by the sampling-defaults family of its id / repo / file name (_model_name_tails), or a GGUF
    general.name / basename starting with Qwen4; never by architecture, which other models share. Any name of
    another family vetoes it. Every Qwen4-only rule goes through this."""
    from utils.inference.inference_config import get_inference_family

    model_names = [t for n in model_names if n for t in _model_name_tails(n)]
    header_names = [str(n) for n in header_names if n]
    families = {get_inference_family(n) for n in model_names + header_names} - {None}
    if families - {"qwen4"}:
        return False
    return any(get_inference_family(n) == "qwen4" for n in model_names) or any(
        n.strip().lower().startswith("qwen4") for n in header_names
    )


def _qwen4_new_head_draft_n_max(planned_ctx: Optional[int] = None) -> int:
    raw = str(os.environ.get(_QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV) or "").strip()
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n > 0:
        return n
    if planned_ctx and 0 < int(planned_ctx) <= _QWEN4_NEW_HEAD_SHORT_CTX_MAX:
        return _QWEN4_NEW_HEAD_SHORT_CTX_DRAFT_N_MAX
    return _QWEN4_NEW_HEAD_MTP_DRAFT_N_MAX


def _mtp_default_draft_n_max(
    has_gpu: bool,
    model_names: Iterable[Optional[str]] = (),
    header_names: Iterable[Optional[str]] = (),
    *,
    new_head: bool = False,
    planned_ctx: Optional[int] = None,
) -> int:
    """Qwen4 drafts 2, or _qwen4_new_head_draft_n_max with new_head (the 12-07 head on a discrete CUDA / ROCm GPU)."""
    if _is_qwen4_family(model_names, header_names):
        if new_head and has_gpu:
            return _qwen4_new_head_draft_n_max(planned_ctx)
        return _QWEN4_MTP_DRAFT_N_MAX
    return 2 if has_gpu else 3


# Qwen4's 12-07 MTP regraft kept the GGUF header byte-identical, so the head is told apart by one F32[128]
# norm's bytes. "off" keeps the old depths, "on" assumes the new head, unset reads the file.
_QWEN4_MTP_NEW_HEAD_ENV = "UNSLOTH_QWEN4_MTP_NEW_HEAD"
_QWEN4_MTP_HEAD_TENSOR = b"blk.40.indexer.k_norm.weight"
_QWEN4_MTP_HEAD_SHAPE = (128,)
# sha256 of that tensor in the 12-07 head (the 12-04 head hashes to c5c5166e08c3984b...).
_QWEN4_NEW_MTP_HEAD_SHA256 = "871dd0254ed1662b16a25c1c3db349da073d8f11723a8dd15480397c016ade0b"


@functools.lru_cache(maxsize = 64)
def _qwen4_mtp_head_sha256(path: str, _size: int, _mtime_ns: int) -> Optional[str]:
    """sha256 of the head's F32[128] norm in one GGUF, "" when the tensor is there in another type or shape,
    None when it is absent. Cached per file identity: one header walk plus 512 bytes."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF" or struct.unpack("<I", f.read(4))[0] < 2:
            return None
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        alignment = 32  # GGUF's default when general.alignment is absent
        for _ in range(n_kv):
            key = f.read(struct.unpack("<Q", f.read(8))[0])
            value_type = struct.unpack("<I", f.read(4))[0]
            if key == b"general.alignment" and value_type == 4:
                alignment = max(1, struct.unpack("<I", f.read(4))[0])
                continue
            LlamaCppBackend._gguf_skip_value(f, value_type)
        hit = None
        for _ in range(n_tensors):
            name = f.read(struct.unpack("<Q", f.read(8))[0])
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            if name == _QWEN4_MTP_HEAD_TENSOR:
                hit = (ggml_type, dims, offset)
        if hit is None:
            return None
        if hit[0] != 0 or hit[1] != _QWEN4_MTP_HEAD_SHAPE:  # F32 in every published quant
            return ""
        f.seek(-(-f.tell() // alignment) * alignment + hit[2])
        data = f.read(4 * _QWEN4_MTP_HEAD_SHAPE[0])
        return hashlib.sha256(data).hexdigest() if len(data) == 4 * _QWEN4_MTP_HEAD_SHAPE[0] else ""


def _qwen4_mtp_head_updated(path: Optional[str]) -> bool:
    """True when the GGUF llama-server drafts from (every shard of a split) carries Qwen4's 12-07 MTP head;
    an old, unknown, missing or unreadable head is False. _QWEN4_MTP_NEW_HEAD_ENV overrides."""
    switch = _moe_switch(_QWEN4_MTP_NEW_HEAD_ENV)
    if switch != "auto":
        return switch == "on"
    if not path:
        return False
    from core.inference.offload_layout import split_shard_paths

    for shard in split_shard_paths(path) or [path]:
        try:
            st = os.stat(shard)
            digest = _qwen4_mtp_head_sha256(shard, st.st_size, st.st_mtime_ns)
        except Exception:  # noqa: BLE001 -- unreadable shard: not proven new
            continue
        if digest is not None:
            return digest == _QWEN4_NEW_MTP_HEAD_SHA256
    return False


# Nemotron-H also zeroes head_count_kv on its MLP/MoE layers; its SSM layers have no FFN.
_SSM_FFN_FREE_LAYER_ARCHS = frozenset({"nemotron_h", "nemotron_h_moe"})


# Listed archs drop MTP/NextN from target KV; unlisted keep all, since under-reserving OOMs.
_TARGET_KV_EXCLUDES_NEXTN_ARCHS = frozenset(
    {
        # Hybrid attention + recurrent, llama-model.cpp:2289
        "qwen3next",
        "qwen35",
        "qwen35moe",
        "minimax-01",
        "nemotron_h",
        "nemotron_h_moe",
        # MLA/DSA trunk with a dense MTP head, llama-model.cpp:2129
        "glm-dsa",
        "deepseek32",
        # Hybrid KDA + DSA trunk; both GLM-5.3-Flash ports filter blk.45 out
        "glm5next",
        "glm5-next",
        # Plain attention trunk with an explicit nextn filter, llama-model.cpp:2356
        "step35",
        "hy_v3",
        "mimo2",
    }
)


def _accumulated_spec_types(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> set:
    """Types accumulate rather than replace, and even --spec-type none only appends, so read them all."""
    values = []
    args = [str(a) for a in extra_args] if extra_args else []
    for i, raw in enumerate(args):
        _, eq, inline = raw.partition("=")
        if _flag_name(raw) == "--spec-type":
            values.append(inline if eq else (args[i + 1] if i + 1 < len(args) else ""))
    env_value = (os.environ if env is None else env).get("LLAMA_ARG_SPEC_TYPE")
    if env_value:
        values.append(env_value)
    return {p.strip().lower() for v in values for p in v.split(",") if p.strip()}


def _extra_args_requests_mtp(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """True if MTP is a spec type: budget reserves for it, slots clamp, and any source counts."""
    return bool(_accumulated_spec_types(extra_args, env) & {"mtp", "draft-mtp"})


def _extra_args_requests_dspark(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """True if DSpark lands in llama.cpp's accumulated spec-type vector."""
    return "draft-dspark" in _accumulated_spec_types(extra_args, env)


def _dflash_drafter_breaks_on_images(
    model_path: Optional[str], dflash_path: Optional[str], projector: Optional[str]
) -> bool:
    """#13511: llama.cpp skips an M-RoPE image in the DFlash drafter (its rows share one
    position) and a NeoX drafter then rejects the jump, so the first image sent after any
    text fails the slot. Unreadable headers fail open."""
    if not (model_path and dflash_path and projector):
        return False
    try:
        from utils.models.gguf_metadata import gguf_has_mrope_sections, mmproj_accepts_image
        return bool(
            mmproj_accepts_image(projector)
            and gguf_has_mrope_sections(model_path) is True
            and gguf_has_mrope_sections(dflash_path) is False
        )
    except Exception:
        return False


def _extra_args_requests_dflash(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """True if DFlash lands in llama.cpp's accumulated spec-type vector."""
    return "draft-dflash" in _accumulated_spec_types(extra_args, env)


def _extra_args_device(
    extra_args: Optional[Iterable[str]], flags: Collection[str]
) -> Optional[str]:
    """Return the last value for any device flag in ``flags``."""
    args = [str(a) for a in extra_args] if extra_args else []
    value: Optional[str] = None
    for i, raw in enumerate(args):
        flag = _flag_name(raw)
        _, eq, inline = raw.partition("=")
        if flag in flags:
            value = inline if eq else (args[i + 1] if i + 1 < len(args) else "")
    return value


def _extra_args_main_device(extra_args: Optional[Iterable[str]]) -> Optional[str]:
    """Return the last explicit main-device value, if any."""
    return _extra_args_device(extra_args, {"--device", "-dev"})


_CPU_DEVICE_VALUES = frozenset({"cpu", "none"})


def _device_selection_is_cpu(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]] = None
) -> bool:
    """argv beats the env twin; an unreadable value answers True, like every other unknown in the gate."""
    value = _extra_args_main_device(extra_args)
    if value is None and env:
        value = env.get("LLAMA_ARG_DEVICE")
    if value is None:
        return False
    devices = [d.strip().lower() for d in str(value).split(",") if d.strip()]
    return not devices or all(d in _CPU_DEVICE_VALUES for d in devices)
