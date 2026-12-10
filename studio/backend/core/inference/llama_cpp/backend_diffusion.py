# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LlamaCppBackend: diffusion runner (DiffusionGemma)."""

import os
import re
import subprocess
import sys
import threading
import time

from typing import (
    Callable,
    List,
    Literal,
    Optional,
)
from pathlib import Path
from utils.process_lifetime import child_popen_kwargs as _child_popen_kwargs
from utils.gpu_memory_events import invalidate_gpu_memory as _invalidate_gpu_memory
from utils.subprocess_compat import (
    windows_hidden_subprocess_kwargs as _windows_hidden_subprocess_kwargs,
)
from utils.native_path_leases import child_env_without_native_path_secret
from utils.log_retention import prune_log_dir
from utils.paths.storage_roots import studio_root
from utils.child_stdio import utf8_child_env

from .launch_flags import (
    _DIFFUSION_FIT_CTX,
    _DIFFUSION_RUNNER_OVERHEAD_MIB,
    _diffusion_auto_ngl,
    _diffusion_manual_ngl,
    _shim_supports_ngl,
    _visual_server_splits_gpus,
)
from .log import (
    logger,
)
from .memory_policy import (
    _active_vram_fraction,
    _vram_usable_mib,
)
from .placement_args import (
    _metal_device_is_paravirtual,
)
from .server_log import (
    _PARAVIRTUAL_DIFFUSION_NO_NGL_ERROR,
)


class _DiffusionRunnerMixin:
    # ── Diffusion runner (DiffusionGemma) ──

    def _find_diffusion_assets(self) -> Optional[tuple[list, str, Optional[str]]]:
        """Shim: UNSLOTH_DG_SHIM (.py) first, else the installed unsloth_zoo shim; binary: DG_VISUAL_BIN first, else beside llama-server; None if neither."""
        import importlib.util

        # Visual-server binary: env override, else beside llama-server or in build/bin.
        visual_bin = os.environ.get("DG_VISUAL_BIN")
        if not visual_bin:
            name = "llama-diffusion-gemma-visual-server" + (".exe" if os.name == "nt" else "")
            # include_denied: a transiently locked llama-server still pins the install dir.
            base = self._find_llama_server_binary(include_denied = True)
            if base:
                base_dir = Path(base).parent
                for cand in (
                    base_dir / name,
                    base_dir / "build" / "bin" / name,
                    base_dir / "build" / "bin" / "Release" / name,
                ):
                    if cand.is_file():
                        visual_bin = str(cand)
                        break
        if not (visual_bin and Path(visual_bin).is_file()):
            return None

        # Shim: a file override (its dir goes on PYTHONPATH), else the zoo package via -m.
        shim_file = os.environ.get("UNSLOTH_DG_SHIM")
        if shim_file and Path(shim_file).is_file():
            return ([sys.executable, shim_file], visual_bin, str(Path(shim_file).parent))

        # find_spec on the top-level package does not run its __init__.
        try:
            spec = importlib.util.find_spec("unsloth_zoo")
        except Exception:
            spec = None
        if spec is not None and spec.submodule_search_locations:
            pkg_dir = Path(list(spec.submodule_search_locations)[0])
            if (pkg_dir / "diffusion_studio" / "shim.py").is_file():
                return (
                    [sys.executable, "-m", "unsloth_zoo.diffusion_studio.shim"],
                    visual_bin,
                    None,
                )

        return None

    def diffusion_split_supported(self) -> bool:
        """Whether a launch honours --ngl, mirroring the launch gate: a split the launcher drops must be guarded as GPU-resident; False if no shim or probe fails."""
        try:
            assets = self._find_diffusion_assets()
        except Exception:
            return False
        if assets is None:
            return False
        shim_cmd, _visual_bin, _extra_pythonpath = assets
        return _shim_supports_ngl(shim_cmd)

    @staticmethod
    def _mig_pinned_gpu_token(gpu: str) -> str:
        """On an R570+ MIG host, numeric ``gpu`` ids become the instance UUIDs; anything else as is."""
        if gpu and all(token.strip().isdigit() for token in gpu.split(",")):
            from utils.hardware import mig
            return mig.mask_for([int(token) for token in gpu.split(",")]) or gpu
        return gpu

    @staticmethod
    def _diffusion_gpu_arg(
        gpu_ids: Optional[List[int]],
        *,
        cpu_only: bool = False,
        force_cpu: bool = False,
    ) -> str:
        """Forward the first token of the parent mask, not a new ordinal; force_cpu outranks the picker, else the child holds a GPU while _gpu_offload_active is False."""
        if force_cpu:
            return ""
        if gpu_ids:
            return str(sorted(gpu_ids)[0])
        if cpu_only:
            return ""
        if "DG_GPU" in os.environ:
            return os.environ["DG_GPU"]
        parent_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if parent_mask:
            first = next((token.strip() for token in parent_mask.split(",") if token.strip()), "")
            if first and first != "-1":
                return first
        return "0"

    @classmethod
    def _diffusion_fit_gpus(
        cls,
        model_size_bytes: int,
        gpu_ids: Optional[List[int]],
        gpu: str,
        visual_bin: Optional[str],
    ) -> Optional[List[int]]:
        """Physical GPUs to layer-split a diffusion GGUF over, else None; pool is the explicit pick
        or all GPUs, only if too big for one (Windows hang, issue 6347); no subset fits: one
        device; non-splitting runner keeps one device; training guard shares _diffusion_auto_ngl."""
        if not gpu.isdigit() or not model_size_bytes or not _visual_server_splits_gpus(visual_bin):
            return None
        # Unpinned: needs PCI order and no inherited mask, as for llama-server auto fits.
        if not gpu_ids and ("DG_GPU" in os.environ or "CUDA_VISIBLE_DEVICES" in os.environ):
            return None
        try:
            binary = cls._find_llama_server_binary()
            # Vulkan ordinals are not the CUDA ids the runner's mask takes.
            if binary and cls._is_vulkan_backend(binary):
                return None
            memory = cls._get_gpu_memory(binary)
        except Exception as e:
            logger.debug(f"DiffusionGemma GPU fit skipped: {e}")
            return None
        if not gpu_ids and cls._GPU_IDS_ARE_PCI_INDICES is not True:
            return None
        pool = set(int(i) for i in gpu_ids) if gpu_ids else None
        gpus = [(idx, free) for idx, free, _ in memory if pool is None or idx in pool]
        total_by_idx = {idx: total for idx, _, total in memory}
        first = [(idx, free) for idx, free in gpus if idx == int(gpu)]
        if len(gpus) < 2 or not first:
            return None
        overhead = int(_DIFFUSION_RUNNER_OVERHEAD_MIB * 1024 * 1024)
        need = model_size_bytes + overhead
        if cls._select_gpus(need, first, total_by_idx = total_by_idx)[0]:
            return None
        picked, _ = cls._select_gpus(
            need, gpus, total_by_idx = total_by_idx, per_device_overhead_bytes = overhead
        )
        if not picked or sorted(picked) == [int(gpu)]:
            return None
        return sorted(picked)

    def _diffusion_fit_ngl(
        self, model_path: str, gpu: str, maxtok: int, *, pinned: bool
    ) -> Optional[int]:
        """Auto-mode ``--ngl`` for the runner's device ``gpu``, or None to keep its default."""
        # An NGL in the environment is the zoo runner's own override: leave it in charge.
        if not gpu.isdigit() or "NGL" in os.environ:
            return None
        try:
            binary = self._find_llama_server_binary()
            # Vulkan ordinals are not the CUDA ids the runner's mask takes.
            if binary and self._is_vulkan_backend(binary):
                return None
            rows = self._get_gpu_memory(binary)
            file_bytes = self._get_gguf_size_bytes(model_path)
            sysmem_fallback = self._sysmem_fallback_risk(binary)
        except Exception as e:
            logger.debug(f"DiffusionGemma layer fit skipped: {e}")
            return None
        row = next((r for r in rows if r[0] == int(gpu)), None)
        # Unpinned, the child's 0 is CUDA's fastest-first device unless PCI order is set, not
        # nvidia-smi's index 0; size against the roomiest card so no load that fits today is cut.
        if not pinned and len(rows) > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            row = max(
                rows,
                key = lambda r: _vram_usable_mib(
                    r[1], r[2], _active_vram_fraction(), sysmem_fallback = sysmem_fallback
                ),
            )
        if row is None:
            return None
        return _diffusion_auto_ngl(
            file_bytes,
            self._n_layers,
            self._n_heads,
            maxtok,
            row[1],
            row[2],
            sysmem_fallback = sysmem_fallback,
        )

    def _start_diffusion_server(
        self,
        *,
        model_path: str,
        gguf_path: Optional[str],
        hf_repo: Optional[str],
        hf_variant: Optional[str],
        model_identifier: str,
        n_ctx: int,
        extra_args: Optional[List[str]],
        gpu_ids: Optional[List[int]] = None,
        gpu_memory_mode: Literal["auto", "manual"] = "auto",
        gpu_layers: int = -1,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Starts the OpenAI-compat diffusion shim and waits for health; same /v1 and /health as
        llama-server (callers unchanged); manual mode forwards gpu_layers as --ngl to split a
        GGUF larger than VRAM over GPU and RAM, auto keeps layers on GPU unless they don't fit."""
        assets = self._find_diffusion_assets()
        if assets is None:
            raise RuntimeError(
                "DiffusionGemma runner not found. Install unsloth_zoo (which ships "
                "unsloth_zoo.diffusion_studio.shim) or set UNSLOTH_DG_SHIM to a shim "
                "file, and provide the visual-server binary via DG_VISUAL_BIN or next "
                "to llama-server in the install tree."
            )
        shim_cmd, visual_bin, extra_pythonpath = assets
        self._diffusion_visual_bin = visual_bin

        self._kill_process()
        self._port = self._find_free_port()
        # 0 = the visual server auto-sizes context to VRAM, capped at the training context; an in-range n_ctx overrides.
        maxtok = n_ctx if (n_ctx and 0 < n_ctx <= 65536) else 0
        # Honour the manual split (unpinned, every layer goes to GPU and a GGUF over VRAM dies in cudaMalloc even at 0 layers); drop --ngl for an old shim.
        manual_ngl = _diffusion_manual_ngl(gpu_memory_mode, gpu_layers)
        if manual_ngl is not None and not _shim_supports_ngl(shim_cmd):
            # cpu_only is torch.cuda only, so on a paravirtual Mac only the split keeps weights off Metal;
            # refuse rather than serve possibly corrupt output.
            if manual_ngl == 0 and _metal_device_is_paravirtual():
                raise ValueError(_PARAVIRTUAL_DIFFUSION_NO_NGL_ERROR)
            logger.warning(
                "DiffusionGemma: ignoring the %d GPU-layer split; the installed "
                "unsloth_zoo shim has no --ngl. Upgrade unsloth_zoo to set the split.",
                manual_ngl,
            )
            manual_ngl = None
        # No visible CUDA GPU: keep the child CPU-masked with an empty --gpu, else the shim defaults to GPU 0.
        cpu_only = self._effective_gpu_count() == 0
        # Not derived from cpu_only (torch.cuda only): only a zero-layer split keeps weights off every backend, else a GPU is held while _gpu_offload_active is False.
        holds_no_gpu = manual_ngl == 0
        # Starts from the lowest selected GPU, else the CPU-only mask or DG_GPU / 0; a manual split
        # already places layers; a GGUF too big for one device is layer-split over the pool (#6347).
        gpu = self._diffusion_gpu_arg(gpu_ids, cpu_only = cpu_only, force_cpu = holds_no_gpu)
        # Too big for one device: pool layer-split if able (#6347), else GPU/CPU fit (#6456).
        fit_ngl = None
        fit_gpus = None
        if manual_ngl is None:
            fit_ngl = self._diffusion_fit_ngl(model_path, gpu, maxtok, pinned = bool(gpu_ids))
            try:
                fit_gpus = self._diffusion_fit_gpus(
                    self._get_gguf_size_bytes(model_path),
                    gpu_ids,
                    gpu,
                    visual_bin,
                )
            except OSError as e:
                logger.debug(f"DiffusionGemma GPU fit skipped: {e}")
            # The probe runs under the load lock and can be slow: honour a Stop that came in.
            if cancelled is not None and cancelled():
                logger.info("Load cancelled before diffusion server start")
                self._health_wait_cancelled = True
                return False
            if fit_gpus:
                fit_ngl = None
                gpu = ",".join(str(i) for i in fit_gpus)
                logger.info(
                    f"DiffusionGemma does not fit one GPU; splitting layers over GPUs {gpu}"
                )
            if fit_ngl is not None and not _shim_supports_ngl(shim_cmd):
                logger.warning(
                    "DiffusionGemma does not fit GPU %s and the installed unsloth_zoo shim "
                    "has no --ngl to split it. Run 'unsloth studio update'.",
                    gpu,
                )
                fit_ngl = None
            # Pin the context the split was sized for: auto-size's second probe would size against
            # host RAM, which the Windows driver backs with shared memory instead of refusing.
            if fit_ngl is not None and not 0 < maxtok <= 8192:
                maxtok = _DIFFUSION_FIT_CTX
            # Nothing fits: use CPU like a zero-layer split, not a GPU context without room.
            if fit_ngl == 0:
                holds_no_gpu = True
                gpu = self._diffusion_gpu_arg(gpu_ids, cpu_only = cpu_only, force_cpu = True)

        gpu = self._mig_pinned_gpu_token(gpu)
        cmd = list(shim_cmd) + [
            "--gguf",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "--gpu",
            gpu,
            "--maxtok",
            str(maxtok),
        ]
        if manual_ngl is not None:
            cmd += ["--ngl", str(manual_ngl)]
            # Block diffusion is compute-bound, so CPU layers are far slower; make that visible.
            logger.warning(
                "DiffusionGemma: %d GPU layers requested. Layers left on CPU are much "
                "slower for block diffusion than for a regular model; prefer a smaller "
                "quant over a large CPU split if throughput matters.",
                manual_ngl,
            )
        elif fit_ngl is not None:
            cmd += ["--ngl", str(fit_ngl)]
            logger.warning(
                "DiffusionGemma does not fit GPU %s: keeping %d of %s layers on it and the "
                "rest on CPU, which is much slower for block diffusion. A smaller quant "
                "that fits the GPU is faster.",
                gpu,
                fit_ngl,
                self._n_layers,
            )

        env = child_env_without_native_path_secret()
        # The shim imports unsloth_zoo, which refuses to load without UNSLOTH_IS_PRESENT; the shim never imports unsloth, so set it here.
        env["UNSLOTH_IS_PRESENT"] = "1"
        # unsloth_zoo import aborts with no accelerator; allow CPU since the shim does no torch GPU work.
        if cpu_only:
            env.setdefault("UNSLOTH_ALLOW_CPU", "1")
        env["DG_VISUAL_BIN"] = visual_bin
        env["DG_GPU"] = gpu
        if gpu_ids or fit_gpus:
            # The visual server remasks via CUDA_VISIBLE_DEVICES=<gpu>; pin PCI
            # order (as the llama-server path does) so the picked physical id maps
            # to the GPU the picker showed, not CUDA's default fastest-first order.
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        # The file-override shim imports its sibling visual_engine.
        if extra_pythonpath:
            existing = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                (extra_pythonpath + os.pathsep + existing) if existing else extra_pythonpath
            )

        logger.info(f"Starting DiffusionGemma runner: {' '.join(cmd)}")
        self._stdout_lines = []
        self._llama_log_fh = None
        self._llama_log_path = None
        try:
            log_dir = studio_root() / "logs" / "diffusion-server"
            log_dir.mkdir(parents = True, exist_ok = True)
            self._llama_log_path = log_dir / f"diffusion-{int(time.time())}-port-{self._port}.log"
            self._llama_log_fh = open(self._llama_log_path, "w", encoding = "utf-8", buffering = 1)
            # After the open, so the cap counts this file and can never delete it.
            prune_log_dir(log_dir, "diffusion-*.log", protect = self._llama_log_path)
            logger.info(f"diffusion runner stdout/stderr -> {self._llama_log_path}")
        except (OSError, UnicodeDecodeError) as e:
            logger.debug(f"Could not open diffusion runner log file: {e}")

        # Shim dies with this backend so a crash never orphans a GPU process; with no parent-death backstop everywhere, a runner started after the sweep outlives it.
        with self._spawn_lock:
            if self._spawn_is_stale():
                logger.info("app is shutting down; not starting the diffusion runner")
                self._close_attempt_log()
                self._health_wait_cancelled = True
                return False
            _spawned = subprocess.Popen(
                cmd,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                env = utf8_child_env(env),
                # Not start_new_session: the desktop signals the process group, force-kills after 5 s; a separate session leaves the shim and visual server holding the GPU.
                **_windows_hidden_subprocess_kwargs(),
                **_child_popen_kwargs(),
            )
            self._process = _spawned
            _invalidate_gpu_memory("llama-server spawned")
            # No parent-death signal on macOS: adopt under lock so a swept pid is not re-added.
            try:
                from utils.process_lifetime import adopt_pid
                adopt_pid(_spawned.pid)
            except Exception as e:
                logger.debug(f"Could not track diffusion runner for lifetime sweep: {e}")
        # Post-adoption recheck as for llama-server: teardown never marks a helper-owned backend, so a late latch would leave the runner alive through the health wait.
        if self._spawn_is_stale():
            logger.info("shutdown began during the spawn; killing the new diffusion runner")
            self._kill_process()
            self._close_attempt_log()
            self._health_wait_cancelled = True
            return False
        self._stdout_thread = threading.Thread(
            target = self._drain_stdout, daemon = True, name = "diffusion-stdout"
        )
        self._stdout_thread.start()

        # Publish state before the health wait (mirrors the llama-server path).
        self._gguf_path = model_path
        self._gguf_load_identity = self._gguf_load_source_identity(model_path)
        self._hf_repo = hf_repo
        self._is_vision = False
        # A diffusion model must not report the last model's vision state.
        self._disable_vision = False
        self._engram_precision = None
        self._gguf_lora_path = None
        self._gguf_lora_identity = None
        self._vision_disabled_by_user = False
        self._is_audio = False  # clear any prior TTS/audio model's routing flag
        self._model_identifier = model_identifier
        self._cache_type_kv = None
        self._effective_cache_type_kv = None
        self._cache_type_kv_auto_stepped = False
        self._reasoning_budget = -1
        self._reasoning_budget_message = ""
        self._requested_reasoning_budget = -1
        self._requested_reasoning_budget_message = ""
        self._swa_full = False
        self._kv_cache_unified = False
        self._memory_state = None
        self._memory_direct_io = None
        self._memory_dio_applicable = False
        self._memory_dio_flags = []
        self._memory_dio_user_tokens = []
        self._memory_policy_active = False
        self._memory_policy_extras_touched = False
        self._memory_mlock_applicable = True
        self._fit_load_mode_flags = []
        self._lazy_mode_flags = []
        self._apple_lazy_flags = []
        self._mixed_split_flags = []
        self._memory_pending_launch = None
        self._n_ubatch = self._DEFAULT_N_UBATCH
        self._launched_batch_sizes = None
        self._requested_n_batch = None
        self._requested_n_ubatch = None
        # The runner passes none of these, so a previous GGUF's values must not be reported.
        self._requested_load_mode = None
        self._requested_spec_draft_cache_type = None
        self._requested_ctx_checkpoints = None
        self._requested_cache_ram = None
        self._idle_slot_clearing_active = False
        self._flash_attn_enabled = True
        self._effective_cache_types = ("f16", "f16")
        self._requested_cache_types = ("f16", "f16")
        self._requested_cache_type_kv = None
        self._kv_cache_context_total = None
        # False means confirmed to hold no VRAM and makes the coordinator skip the unload, so claim it only for a zero-layer split.
        self._gpu_offload_active = not holds_no_gpu
        # A runner crash must neither replay the replaced chat load nor meet its Metal OOM latch.
        self._last_load_intent = None
        self._mtp_runtime_fallback_active = False
        self._metal_oom_strikes = None
        self._metal_oom_terminal_key = None
        self._gpu_oom_strikes = None
        # Record the applied split and reset the other knobs so status and reload dedup agree.
        self._gpu_memory_mode = gpu_memory_mode if manual_ngl is not None else "auto"
        self._gpu_layers = manual_ngl if manual_ngl is not None else -1
        # What was asked for, not what was applied (_gpu_layers): dedup guards must compare like with like, or the same request reloads on every /load.
        self._diffusion_requested_ngl = _diffusion_manual_ngl(gpu_memory_mode, gpu_layers)
        self._n_cpu_moe = 0
        self._tensor_split = None
        self._auto_tensor_split = None
        self._auto_tensor_split_emitted = None
        self._spill_plan_flags = []
        # Diffusion is never tensor-parallel: clear prior TP state, since phase 1 only kills the process; else /status misreports TP and re-Apply reloads.
        self._tensor_parallel = False
        self._auto_tensor_parallel = False
        # A diffusion runner holds VRAM; a leftover arch-gate flag would claim it does not, letting the arbiter run a competing workload into it.
        self._arch_gate_forced_cpu = False
        # Record devices the runner got (lowest selected GPU or the split); drop unused members of a
        # single-device pick or /status misreports and dedup reloads; zero-layer split on
        # virtualised Metal records no pin (devices masked) or /status names an unused device; any
        # prior chat pin is cleared.
        _pv_diffusion_cpu = manual_ngl == 0 and _metal_device_is_paravirtual()
        _pinned = (fit_gpus or [sorted(gpu_ids)[0]]) if gpu_ids else None
        self._gpu_ids = _pinned if not _pv_diffusion_cpu else None
        # The frontend prefers requested_gpu_ids when hydrating the picker.
        self._requested_gpu_ids = (
            sorted(int(i) for i in gpu_ids) if gpu_ids and fit_gpus else _pinned
        )
        if hf_variant:
            self._hf_variant = hf_variant
        elif gguf_path:
            try:
                from utils.models.model_config import _extract_quant_label
                self._hf_variant = _extract_quant_label(gguf_path)
            except Exception:
                self._hf_variant = None
        else:
            self._hf_variant = None
        # Provisional until the server reports the budget it resolved (auto-size picks it from VRAM).
        self._effective_context_length = maxtok or self._context_length
        self._max_context_length = self._context_length or maxtok or None
        self._vram_fit_context_length = None

        healthy = self._wait_for_health(timeout = self._HEALTH_STALL_TIMEOUT_S, cancelled = cancelled)
        if healthy:
            if not self._publish_healthy():
                # A teardown between the probe and this commit is already killing the runner; publishing would advertise a dead server.
                self._kill_process()
                return False
            self._gpu_offload_active = not holds_no_gpu
            if extra_args is not None:
                self._extra_args = list(extra_args)
                # No spec block to drop, so launched equals requested; rebind so a record from a prior GGUF load cannot outlive it.
                self._requested_extra_args = list(extra_args)
                self._extra_args_source = (model_identifier, hf_variant)
            # The visual server logs MAXTOK=<N>, the context it resolved; read it back for the UI.
            chosen = maxtok
            try:
                for _ln in reversed(self._stdout_lines):
                    _m = re.search(r"MAXTOK=(\d+)", _ln)
                    if _m:
                        chosen = int(_m.group(1))
                        break
            except Exception:
                pass
            if chosen and chosen > 0:
                self._effective_context_length = chosen
                self._max_context_length = chosen
            if n_ctx and n_ctx > 0 and self._effective_context_length != n_ctx:
                logger.warning(
                    "DiffusionGemma is running with a %s-token context, not the requested %d: "
                    "the runner did not apply that value and sized the context to fit memory.",
                    self._effective_context_length,
                    n_ctx,
                )
            self._requested_n_ctx = int(n_ctx)
            if cancelled is not None and cancelled():
                logger.info("DiffusionGemma start cancelled after it became healthy")
                self._healthy = False
                self._kill_process()
                return False
        else:
            self._healthy = False
            if getattr(self, "_health_wait_cancelled", False):
                # An automatic switch cancels without unloading, so nothing else reaps the shim and visual server, which would keep loading and holding memory.
                logger.info("DiffusionGemma start cancelled; stopping the runner")
                self._kill_process()
            else:
                logger.error("DiffusionGemma runner failed to become healthy")
        return healthy
