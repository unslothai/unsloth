# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Neuron activation capture for training visualization.

Hooks into decoder layer outputs during finetuning to compile lightweight
per-channel statistics to animate a 2D or 3D block of neurons and show how
finetuning reshapes the model.

Output layout (written to ``output_dir/``):
    metadata.json          — model config, capture config, channel indices
    activation_log.jsonl   — one JSON record per captured step (stream-friendly)

Each JSONL record has the shape::

    {
        "step": 100,
        "loss": 1.234,
        "layers": {
            "0": {"mean_abs": [float, ...N_CHANNELS], "mean": [float, ...N_CHANNELS]},
            "1": {...},
            ...
        }
    }

``mean_abs`` encodes brightness / activity level of each neuron channel.
``mean``     encodes polarity (positive vs negative activation direction).

Both are averaged across (batch × sequence_length) for the captured step.

Usage::

    from unsloth import FastLanguageModel
    from unsloth.activation_capture import (
        ActivationCaptureConfig,
        ActivationCapture,
        ActivationCaptureCallback,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(...)
    model = FastLanguageModel.get_peft_model(model, ...)

    capture_config = ActivationCaptureConfig(
        output_dir = "my_run/activations",
        capture_interval = 10,   # record every 10 steps
        max_channels = 64,       # channels per layer kept in the log
    )
    capture = ActivationCapture(model, capture_config)
    callback = ActivationCaptureCallback(capture)

    trainer = SFTTrainer(model=model, ..., callbacks=[callback])
    trainer.train()
    # -> my_run/activations/metadata.json
    # -> my_run/activations/activation_log.jsonl
"""

__all__ = [
    "ActivationCaptureConfig",
    "ActivationCapture",
    "ActivationCaptureCallback",
]

import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

logger = logging.getLogger(__name__)

_GRAD_NORM_ROWS = 512
_FULL_COVERAGE_ROWS = 2048
_CAN_TELL_BACKWARD = hasattr(torch._C, "_current_graph_task_id")


def _in_backward() -> bool:
    return torch._C._current_graph_task_id() != -1


def _finite_or_null(value):
    # JSON has no NaN or Infinity; a strict reader rejects the whole line.
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_or_null(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_or_null(v) for v in value]
    return value


_NON_TEXT_PARTS = (
    "vision",
    "visual",
    "image",
    "audio",
    "speech",
    "vit",
    "siglip",
    "mm_projector",
    "multi_modal",
)


def _text_decoder_layers(model):
    found = []
    for name, module in model.named_modules():
        parts = name.split(".")
        if parts[-1] != "layers" or not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        if any(tag in part.lower() for part in parts[:-1] for tag in _NON_TEXT_PARTS):
            continue
        found.append((name, module))
    if not found:
        return None
    # A multimodal model's text stack sits under language_model; otherwise the outermost list wins.
    found.sort(key = lambda nm: ("language_model" not in nm[0], nm[0].count("."), -len(nm[1])))
    return found[0][1]


@dataclass
class ActivationCaptureConfig:
    """Configuration for the activation capture system.

    Attributes:
        output_dir:        Directory where ``metadata.json`` and
                           ``activation_log.jsonl`` are written.
        capture_interval:  Record activations every N optimizer steps.
                           Lower values give smoother animations but larger files.
                           Default: 10.
        max_channels:      Number of hidden-state channels (dimensions) to
                           track per layer. Channels are sampled once at init
                           and kept fixed for the whole run so the JS side can
                           display a stable grid.  Default: 64. A uniform
                           random sample: an outlier or dead channel outside it
                           never shows, so dead-neuron and outlier readings
                           cover only the sampled channels.
        capture_mlp_out:   If True, hook the MLP sub-module output in addition
                           to the full decoder-layer output.  Gives a more
                           "neuron-level" view but doubles storage.
                           Default: False.
        capture_gradients: If True, capture gradient norms per layer during
                           backward pass. Shows which layers are actively learning.
                           Default: True.
        capture_lora_norms: If True, capture LoRA adapter norms ||B @ A||_F per
                            layer. Shows which adapters are claiming capacity.
                            Only meaningful for PEFT/LoRA models.
                            Default: True.
        seed:              Random seed for reproducible channel sampling.
        full_coverage:     If True, reduce every hidden channel on each capture
                           and record per-layer dead / constant / outlier counts
                           over all of them, not just the sampled ones. The
                           sampled values are read from the same reduction.
        pinned_channels:   With full_coverage, how many of the max_channels
                           columns go to the strongest outlier channels seen at
                           the first capture; the rest stay random.
        outlier_ratio:     A channel is an outlier when its mean |activation|
                           exceeds this multiple of its layer's median.
        target_captures:   If set, the callback re-derives capture_interval at
                           train start as max(1, max_steps // target_captures),
                           so a run sized in epochs still gets about this many
                           snapshots. capture_interval stays the fallback when
                           the trainer does not know its step count.
    """

    output_dir: str = "activation_logs"
    capture_interval: int = 10
    max_channels: int = 64
    capture_mlp_out: bool = False
    capture_gradients: bool = True
    capture_lora_norms: bool = True
    seed: int = 42
    full_coverage: bool = True
    pinned_channels: int = 8
    outlier_ratio: float = 6.0
    # The same rules the Interpretability tab applies to the sampled channels.
    dead_threshold: float = 0.01
    constant_cv: float = 0.05
    min_captures_for_constant: int = 5
    target_captures: Optional[int] = None

    def __post_init__(self):
        if self.capture_interval < 1:
            raise ValueError(f"capture_interval must be at least 1, got {self.capture_interval}")
        if self.target_captures is not None and self.target_captures < 1:
            raise ValueError(f"target_captures must be at least 1, got {self.target_captures}")


class ActivationCapture:
    """Registers PyTorch forward hooks on transformer decoder layers and
    accumulates lightweight activation statistics during training.

    The hook fires on every forward pass but only stores data when
    ``mark_capture()`` has been called since the last ``flush()``.  This
    means there is zero overhead (a single bool check) on uncaptured steps,
    and gradient-checkpointing re-runs are deduplicated automatically.
    """

    def __init__(self, model, config: ActivationCaptureConfig):
        self.config = config
        self._model = model
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._grad_hooks: List[torch.utils.hooks.RemovableHook] = []
        self._buffer: Dict[int, Dict[str, List[float]]] = {}
        self._grad_buffer: Dict[int, float] = {}
        # Per-step sums across gradient-accumulation microbatches, {layer: {device: sums}}: DataParallel replicas
        # run these hooks in parallel threads, one per device.
        self._act_sums: Dict = {}
        self._grad_sq: Dict[int, Dict] = {}
        # Fallback dedup of checkpoint recomputes when torch cannot say it is inside backward.
        self._captured_layers: set = set()
        self._should_capture: bool = False
        self._step: int = 0
        self._loss: Optional[float] = None
        self._grad_scale: float = 1.0
        self._lora_modules: Dict[int, List[tuple]] = {}
        self._lora_targets: List[str] = []

        # A VLM has a text decoder's `.layers` and its encoders' too, so look at every `layers` list
        # instead of the first one an unwrap reaches, and skip the vision and audio towers.
        layers = _text_decoder_layers(model)

        if layers is None:
            raise ValueError(
                "ActivationCapture: could not locate '.layers' on the model. "
                "Expected a standard HuggingFace causal LM (possibly wrapped by PEFT). "
                "Check that the model has a model.model.layers (or similar) structure."
            )
        self._layers = layers

        raw_cfg = None
        cfg_candidates = [model]
        _c = model
        for _attr in (
            "base_model",
            "model",
            "language_model",
            "transformer",
            "decoder",
        ):
            _next = getattr(_c, _attr, None)
            if _next is not None and _next is not _c:
                cfg_candidates.append(_next)
                _c = _next
        for obj in cfg_candidates:
            if obj is not None and hasattr(obj, "config"):
                raw_cfg = obj.config
                break

        self._hidden_size = getattr(raw_cfg, "hidden_size", None)
        # VLM configs (e.g. Gemma4) nest text dims under raw_cfg.text_config
        if self._hidden_size is None:
            _text_cfg = getattr(raw_cfg, "text_config", None)
            self._hidden_size = getattr(_text_cfg, "hidden_size", None)
        self._intermediate_size = getattr(raw_cfg, "intermediate_size", None)
        if self._intermediate_size is None:
            _text_cfg = getattr(raw_cfg, "text_config", None)
            self._intermediate_size = getattr(_text_cfg, "intermediate_size", None)
        model_name = getattr(raw_cfg, "_name_or_path", "unknown")

        n_total = self._hidden_size or config.max_channels
        rng = random.Random(config.seed)
        if n_total > config.max_channels:
            self._sampled_channels = sorted(rng.sample(range(n_total), config.max_channels))
        else:
            self._sampled_channels = list(range(n_total))

        if config.capture_lora_norms:
            self._discover_lora_modules()

        self._model_name = model_name
        metadata = {
            "model_name": model_name,
            "num_layers": len(self._layers),
            "hidden_size": self._hidden_size,
            "intermediate_size": self._intermediate_size,
            "captured_channels": self._sampled_channels,
            "capture_interval": config.capture_interval,
            "max_channels": config.max_channels,
            "capture_mlp_out": config.capture_mlp_out,
            "capture_gradients": config.capture_gradients,
            "capture_lora_norms": config.capture_lora_norms,
            "lora_targets": self._lora_targets,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._metadata = metadata
        # Running per-channel state for full coverage: [layers, H] tensors on the model's device.
        self._run = None
        self._captures = 0
        self._pinned: List[int] = []
        if not config.full_coverage:
            self._write_metadata(metadata)

        logger.info(
            "ActivationCapture: %d channels × %d layers → %s",
            len(self._sampled_channels),
            len(self._layers),
            config.output_dir,
        )

    def _discover_lora_modules(self):
        """Find LoRA adapters (lora_A, lora_B pairs) for each decoder layer.

        Populates ``self._lora_modules`` as:
            { layer_idx: [(target_name, lora_A, lora_B), ...] }

        where target_name is e.g. "q_proj", "v_proj", etc.
        """
        for idx, layer in enumerate(self._layers):
            layer_loras = []
            for name, module in layer.named_modules():
                lora_A = getattr(module, "lora_A", None)
                lora_B = getattr(module, "lora_B", None)
                # PEFT packs a 3-D expert stack's factors into the rank axis: B @ A would mix the experts.
                if (getattr(module, "num_experts", None) or 1) > 1:
                    continue
                if lora_A is not None and lora_B is not None:
                    parts = name.split(".")
                    target_name = parts[-1] if parts else name
                    if isinstance(lora_A, torch.nn.ModuleDict):
                        active = getattr(module, "active_adapters", None) or list(lora_A.keys())
                        adapter = next((a for a in active if a in lora_A and a in lora_B), None)
                        if adapter is None:
                            continue
                        lora_A, lora_B = lora_A[adapter], lora_B[adapter]
                    layer_loras.append((target_name, lora_A, lora_B))
            if layer_loras:
                self._lora_modules[idx] = layer_loras
        self._lora_targets = sorted(
            {name for mods in self._lora_modules.values() for name, _, _ in mods}
        )

        if self._lora_modules:
            total_adapters = sum(len(v) for v in self._lora_modules.values())
            logger.info(
                "ActivationCapture: Found %d LoRA adapters across %d layers",
                total_adapters,
                len(self._lora_modules),
            )
        else:
            logger.info("ActivationCapture: No LoRA adapters found (non-PEFT model?)")

    def _compute_lora_norms(self) -> Dict[int, Dict[str, float]]:
        """Compute ||B @ A||_F for each LoRA adapter per layer.

        Returns:
            { layer_idx: { target_name: frobenius_norm, ... }, ... }
        """
        lora_norms = {}
        for layer_idx, adapters in self._lora_modules.items():
            layer_norms = {}
            for target_name, lora_A, lora_B in adapters:
                # Reducing a sharded adapter is a collective, and only one rank captures: it would hang.
                if "DTensor" in (type(lora_A.weight).__name__, type(lora_B.weight).__name__):
                    continue
                try:
                    with torch.no_grad():
                        A = lora_A.weight.float()
                        B = lora_B.weight.float()
                        BtB = B.T @ B
                        AAt = A @ A.T
                        # ||BA||_F^2 = tr(BtB @ AAt), without building [out_features, in_features].
                        norm = (BtB * AAt).sum().clamp(min = 0).sqrt().item()
                        # Experts in one layer share a target name: report the norm over all of them.
                        layer_norms[target_name] = math.hypot(
                            layer_norms.get(target_name, 0.0), norm
                        )
                except Exception as e:
                    logger.debug(
                        f"Could not compute LoRA norm for layer {layer_idx} {target_name}: {e}"
                    )
            if layer_norms:
                lora_norms[layer_idx] = layer_norms
        return lora_norms

    def attach(self):
        """Register forward hooks on all decoder layers (and optionally MLPs).

        Also registers backward hooks for gradient capture if enabled. Hooks left by a run that
        ended without ``on_train_end`` are removed first, so a retry never doubles them.
        """
        self.detach()
        self._should_capture = False
        for idx, layer in enumerate(self._layers):
            h = layer.register_forward_hook(self._make_layer_hook(idx, kind = "layer"))
            self._hooks.append(h)
            if self.config.capture_mlp_out:
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    h2 = mlp.register_forward_hook(self._make_layer_hook(idx, kind = "mlp"))
                    self._hooks.append(h2)

            if self.config.capture_gradients:
                gh = layer.register_full_backward_hook(self._make_grad_hook(idx))
                self._grad_hooks.append(gh)

        logger.debug(
            "ActivationCapture: %d forward hooks, %d backward hooks attached.",
            len(self._hooks),
            len(self._grad_hooks),
        )

    def detach(self):
        """Remove all registered hooks (call after training finishes)."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        for hook in self._grad_hooks:
            hook.remove()
        self._grad_hooks.clear()
        logger.debug("ActivationCapture: all hooks removed.")

    def _make_layer_hook(self, layer_idx: int, kind: str):
        """Return a forward hook closure for the given layer index and kind."""

        def hook(module, inputs, output):
            if not self._should_capture:
                return
            # Gradient checkpointing re-runs the forward inside backward; that is the same microbatch again.
            if _CAN_TELL_BACKWARD and _in_backward():
                return

            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor):
                return
            key = (layer_idx, kind, hidden.device)
            if not _CAN_TELL_BACKWARD and key in self._captured_layers:
                return

            if self.config.full_coverage and kind == "layer":
                with torch.no_grad():
                    # Every channel, reduced in fp32 row chunks; no host sync until flush.
                    rows = hidden.detach().flatten(0, -2)
                    sum_abs = total = 0.0
                    for c in rows.split(_FULL_COVERAGE_ROWS):
                        sum_abs = sum_abs + c.abs().sum(dim = 0, dtype = torch.float32)
                        total = total + c.sum(dim = 0, dtype = torch.float32)
                    self._add_sums(layer_idx, rows.device, rows.shape[0], sum_abs, total)
                self._captured_layers.add(key)
                return

            with torch.no_grad():
                # Index the channels before casting: only [B, S, K] is copied to fp32.
                # Read at call time: full coverage re-picks the columns at the first flush.
                flat = hidden.detach().flatten(0, -2)[..., self._sampled_channels].float()  # [*, K]
                buf_key = layer_idx if kind == "layer" else f"{layer_idx}_mlp"
                self._add_sums(
                    buf_key, flat.device, flat.shape[0], flat.abs().sum(dim = 0), flat.sum(dim = 0)
                )
            self._captured_layers.add(key)

        return hook

    def _add_sums(self, key, device, n, sum_abs, total):
        per_device = self._act_sums.setdefault(key, {})
        n0, a0, t0 = per_device.get(device, (0, 0.0, 0.0))
        per_device[device] = (n0 + n, a0 + sum_abs, t0 + total)

    def _merged_sums(self, key):
        parts = list(self._act_sums[key].values())
        dev = parts[0][1].device
        return tuple(sum(p[i].to(dev) if i else p[i] for p in parts) for i in range(3))

    def _make_grad_hook(self, layer_idx: int):
        """Return a backward hook closure to capture gradient norms.

        Captures the L2 norm of the gradient w.r.t. the layer output,
        which indicates how much this layer is contributing to the loss
        gradient — i.e., how much it's "learning" this step.
        """

        def hook(module, grad_input, grad_output):
            if not self._should_capture:
                return

            grad = grad_output[0] if isinstance(grad_output, tuple) else grad_output
            if grad is None or not isinstance(grad, torch.Tensor):
                return

            with torch.no_grad():
                # One backward per microbatch: the step's norm is over all of them.
                rows = grad.detach().flatten(0, -2)
                part = sum(
                    torch.linalg.vector_norm(c, dtype = torch.float32).square()
                    for c in rows.split(_GRAD_NORM_ROWS)
                )
                per_device = self._grad_sq.setdefault(layer_idx, {})
                per_device[rows.device] = per_device.get(rows.device, 0.0) + float(part)

        return hook

    def set_capture_interval(self, interval: int):
        """Change the capture interval before the first snapshot is written."""
        self.config.capture_interval = interval
        if self._metadata is not None:
            self._metadata["capture_interval"] = interval
            if not self.config.full_coverage:
                # Metadata already went out in __init__; nothing is logged yet, so rewrite it.
                self._write_metadata(self._metadata)

    def mark_capture(
        self,
        step: int,
        loss: Optional[float] = None,
        grad_scale: float = 1.0,
    ):
        """Arm the hooks to capture on the next forward pass.

        Called by :class:`ActivationCaptureCallback` before each scheduled step.
        """
        self._should_capture = True
        self._step = step
        self._loss = loss
        self._grad_scale = grad_scale or 1.0
        self._captured_layers.clear()
        self._act_sums.clear()
        self._grad_sq.clear()

    def flush(self):
        """Hand the buffered stats to ``_write_record`` and reset capture state.

        Called by :class:`ActivationCaptureCallback` after each step completes.
        """
        full = self.config.full_coverage and any(isinstance(k, int) for k in self._act_sums)
        if not self._act_sums and not self._grad_sq:
            self._should_capture = False
            return

        for key in self._act_sums:
            if self.config.full_coverage and isinstance(key, int):
                continue
            n, sum_abs, total = self._merged_sums(key)
            self._buffer[key] = {
                "mean_abs": (sum_abs / n).tolist(),
                "mean": (total / n).tolist(),
            }
        for layer_idx, parts in self._grad_sq.items():
            self._grad_buffer[layer_idx] = math.sqrt(sum(parts.values())) / self._grad_scale
        coverage = self._reduce_full_coverage() if full else None
        record = {
            "step": self._step,
            "loss": self._loss,
            "layers": {str(k): v for k, v in self._buffer.items()},
        }
        if coverage:
            record["coverage"] = coverage

        if self._grad_buffer:
            record["grad_norms"] = {str(k): v for k, v in self._grad_buffer.items()}

        if self.config.capture_lora_norms and self._lora_modules:
            lora_norms = self._compute_lora_norms()
            if lora_norms:
                record["lora_norms"] = {
                    f"{layer_idx}.{target}": norm
                    for layer_idx, targets in lora_norms.items()
                    for target, norm in targets.items()
                }

        self._buffer.clear()
        self._grad_buffer.clear()
        self._act_sums.clear()
        self._grad_sq.clear()
        self._should_capture = False
        if self._metadata is not None and self.config.full_coverage:
            # Written once the first capture has chosen the pinned columns.
            self._metadata["captured_channels"] = self._sampled_channels
            self._metadata["pinned_channels"] = self._pinned
            self._metadata["full_coverage"] = True
            self._write_metadata(self._metadata)
            self._metadata = None
        self._write_record(record)

    def _reduce_full_coverage(self) -> Optional[dict]:
        cfg = self.config
        ids = sorted(k for k in self._act_sums if isinstance(k, int))
        sums = [self._merged_sums(i) for i in ids]
        if len({s[1].shape for s in sums}) != 1:
            return None  # layers of different widths; the sampled path below still covers them
        # A sharded model keeps each layer's sums on its own GPU, and DataParallel replicas finish in any order.
        dev = sums[0][1].device if self._run is None else self._run["max"].device
        mean_abs = torch.stack([(a / n).to(dev) for n, a, _ in sums])  # [L, H]
        mean = torch.stack([(t / n).to(dev) for n, _, t in sums])
        h = mean_abs.shape[1]
        # A NaN or inf channel (unstable step) is missing for this capture, not a measurement.
        finite = torch.isfinite(mean_abs)
        clean = torch.where(finite, mean_abs, torch.zeros_like(mean_abs))
        median = torch.where(finite, mean_abs, torch.full_like(mean_abs, float("nan")))
        median = median.nanmedian(dim = 1, keepdim = True).values.nan_to_num(0.0).clamp_min(1e-12)
        ratio = torch.where(finite, mean_abs / median, torch.zeros_like(mean_abs))

        if self._captures == 0 and h > cfg.max_channels:
            pins = min(cfg.pinned_channels, cfg.max_channels)
            top = ratio.amax(dim = 0).topk(pins).indices.tolist() if pins else []
            rest = [c for c in range(h) if c not in set(top)]
            fill = random.Random(cfg.seed).sample(rest, cfg.max_channels - len(top))
            self._pinned = sorted(top)
            self._sampled_channels = sorted(top + fill)
            # MLP outputs this step were sampled on the old columns; drop them rather than mislabel them.
            for k in [k for k in self._buffer if not isinstance(k, int)]:
                del self._buffer[k]

        if self._run is None:
            zeros = torch.zeros_like(mean_abs)
            self._run = {
                "max": zeros.clone(),
                "sum": zeros.clone(),
                "sumsq": zeros.clone(),
                "n": zeros,
            }
        run = self._run
        torch.maximum(run["max"], clean, out = run["max"])
        run["sum"] += clean
        run["sumsq"] += clean * clean
        run["n"] += finite
        self._captures += 1

        seen = run["n"] > 0
        dead = seen & (run["max"] < cfg.dead_threshold)
        n = run["n"].clamp_min(1)
        avg = run["sum"] / n
        std = (run["sumsq"] / n - avg * avg).clamp_min(0).sqrt()
        cv = torch.where(avg > 0, std / avg.clamp_min(1e-12), torch.zeros_like(avg))
        constant = (run["n"] >= cfg.min_captures_for_constant) & (cv < cfg.constant_cv) & ~dead
        outlier = ratio > cfg.outlier_ratio
        k = min(3, h)
        top_ratio, top_idx = ratio.topk(k, dim = 1)
        idx = torch.tensor(self._sampled_channels, device = mean_abs.device)

        # One host transfer for the whole step.
        counts = torch.stack(
            [seen.sum(1), dead.sum(1), constant.sum(1), outlier.sum(1)], dim = 1
        ).float()
        packed = (
            torch.cat(
                [
                    counts.flatten(),
                    top_ratio.flatten(),
                    top_idx.float().flatten(),
                    mean_abs[:, idx].flatten(),
                    mean[:, idx].flatten(),
                ]
            )
            .cpu()
            .tolist()
        )
        n_layers, n_k = len(ids), len(self._sampled_channels)
        off = 0

        def take(count):
            nonlocal off
            out = packed[off : off + count]
            off += count
            return out

        counts_l, ratio_l, idx_l = take(n_layers * 4), take(n_layers * k), take(n_layers * k)
        abs_l, mean_l = take(n_layers * n_k), take(n_layers * n_k)
        coverage = {}
        for j, layer in enumerate(ids):
            self._buffer[layer] = {
                "mean_abs": abs_l[j * n_k : (j + 1) * n_k],
                "mean": mean_l[j * n_k : (j + 1) * n_k],
            }
            coverage[str(layer)] = {
                "channels": int(counts_l[j * 4]),
                "dead": int(counts_l[j * 4 + 1]),
                "constant": int(counts_l[j * 4 + 2]),
                "outliers": int(counts_l[j * 4 + 3]),
                "top_outliers": [[int(idx_l[j * k + i]), ratio_l[j * k + i]] for i in range(k)],
            }
        return coverage

    # Where records go; a subclass that stores them elsewhere overrides these two.
    def _write_metadata(self, metadata: dict):
        os.makedirs(self.config.output_dir, exist_ok = True)
        with open(
            os.path.join(self.config.output_dir, "metadata.json"), "w", encoding = "utf-8"
        ) as f:
            json.dump(metadata, f, indent = 2)
        self._log_path = os.path.join(self.config.output_dir, "activation_log.jsonl")
        open(self._log_path, "w", encoding = "utf-8").close()  # truncate / create

    def _write_record(self, record: dict):
        with open(self._log_path, "a", encoding = "utf-8") as f:
            f.write(
                json.dumps(_finite_or_null(record), separators = (",", ":"), allow_nan = False) + "\n"
            )


class ActivationCaptureCallback(TrainerCallback):
    """Drives an :class:`ActivationCapture` instance from a HuggingFace Trainer.

    Pass an instance of this class in the ``callbacks`` list when constructing
    any HF-compatible trainer (``SFTTrainer``, ``GRPOTrainer``, etc.).

    The callback:
    * attaches hooks at the start of ``on_train_begin``
    * arms capture every ``capture_interval`` steps (and always on the last step)
    * flushes statistics after each step
    * detaches hooks on ``on_train_end``

    Example::

        from unsloth.activation_capture import (
            ActivationCaptureConfig, ActivationCapture, ActivationCaptureCallback
        )

        capture_cfg = ActivationCaptureConfig(output_dir="run/activations", capture_interval=5)
        capture     = ActivationCapture(model, capture_cfg)
        callback    = ActivationCaptureCallback(capture)

        trainer = SFTTrainer(model=model, ..., callbacks=[callback])
        trainer.train()
    """

    def __init__(self, capture: ActivationCapture):
        self.capture = capture
        self._pending = False
        self._steps_since_loss = 0

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        self._pending = False
        self._steps_since_loss = 0
        target = self.capture.config.target_captures
        if target and state.max_steps > 0:
            # An epoch-sized run only learns its step count here.
            self.capture.set_capture_interval(max(1, state.max_steps // target))
        self.capture.attach()
        # Arm capture for step 0 so the pre-finetune baseline is recorded; a resumed run has none.
        if state.global_step == 0:
            self.capture.mark_capture(step = 0, loss = None)

    def on_step_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        # A step whose log never came still gets written, without a loss rather than a stale one.
        self._flush_pending()
        step = state.global_step
        interval = self.capture.config.capture_interval
        is_on_interval = step % interval == 0
        is_last_step = state.max_steps > 0 and step == state.max_steps - 1

        if is_on_interval or is_last_step:
            # fp16 backward hooks see gradients of the scaled loss; the scale only changes after the step.
            scaler = getattr(kwargs.get("optimizer"), "scaler", None)
            grad_scale = scaler.get_scale() if scaler is not None else 1.0
            self.capture.mark_capture(step = step, loss = None, grad_scale = grad_scale)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        # The step's loss is logged after on_step_end, so hold the snapshot until on_log.
        self._pending = self.capture._should_capture
        self.capture._should_capture = False
        self._steps_since_loss += 1

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs = None,
        **kwargs,
    ):
        if not logs or "loss" not in logs:
            return
        # The Trainer logs the mean over the steps since its last log: only a one-step window is this step's loss.
        one_step, self._steps_since_loss = self._steps_since_loss == 1, 0
        # global_step has advanced past the captured step index by now.
        if self._pending and state.global_step == self.capture._step + 1:
            self.capture._loss = logs["loss"] if one_step else None
            self._flush_pending()

    def _flush_pending(self):
        if self._pending:
            self._pending = False
            self.capture.flush()

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        self._flush_pending()
        self.capture.flush()
        self.capture.detach()
        print(
            f"🦥 Unsloth: Activation log saved to "
            f"'{self.capture.config.output_dir}' "
            f"(metadata.json + activation_log.jsonl)"
        )
