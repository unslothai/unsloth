# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import platform
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


GB = 1024**3


def _fake_host(monkeypatch, *, apple: bool, mps: bool) -> None:
    """Pins the platform check and the server-safe MPS host check together."""
    import core.training.diffusion_train_common as dtc
    import core.training.training as training_mod

    monkeypatch.setattr(training_mod, "is_apple_silicon_training_platform", lambda: apple)
    monkeypatch.setattr(dtc, "_apple_mps_train_host", lambda: apple and mps)


def _fake_mps_probe(monkeypatch, *, bf16: bool, total_ram) -> None:
    import core.inference.diffusion_device as dd

    monkeypatch.setattr(dd, "_mps_supports_bfloat16", lambda _torch: bf16)
    monkeypatch.setattr(dd, "_total_ram_bytes", lambda: total_ram)


def _mps_config(tmp_path: Path, **overrides):
    from core.training.diffusion_train_common import DiffusionLoraConfig

    data = tmp_path / "data"
    data.mkdir(exist_ok = True)
    defaults = dict(
        base_model = "krea/Krea-2-Raw",
        data_dir = str(data),
        output_dir = str(tmp_path / "out"),
        instance_prompt = "a photo of a test",
        model_family = "krea-2",
        resolution = 64,
        train_steps = 4,
        cache_variants = 1,
    )
    defaults.update(overrides)
    return DiffusionLoraConfig(**defaults)


# Gate tests: the Apple branch opens, everything else stays unchanged.
def test_apple_mps_host_opens_the_gates(monkeypatch):
    _fake_host(monkeypatch, apple = True, mps = True)
    _fake_mps_probe(monkeypatch, bf16 = True, total_ram = 64 * GB)
    from core.training.diffusion_train_common import (
        bf16_unsupported_reason,
        dit_accelerator_missing_reason,
        training_precision_preflight_error,
    )

    assert bf16_unsupported_reason("krea-2") is None
    assert dit_accelerator_missing_reason("krea-2") is None
    assert training_precision_preflight_error("krea-2", "bf16") is None


def test_apple_host_with_broken_mps_is_refused(monkeypatch):
    _fake_host(monkeypatch, apple = True, mps = False)
    from core.training.diffusion_train_common import dit_accelerator_missing_reason

    reason = dit_accelerator_missing_reason("krea-2")
    assert reason is not None
    assert "MPS backend" in reason


def test_non_apple_host_outputs_are_unchanged(monkeypatch):
    _fake_host(monkeypatch, apple = False, mps = False)
    from core.training.diffusion_dit_trainer import run_dit_lora_training
    from core.training.diffusion_train_common import (
        bf16_unsupported_reason,
        dit_accelerator_missing_reason,
        get_trainer,
    )

    # No CUDA/XPU/MPS path: the generic no-accelerator refusal, as before the MPS work.
    reason = dit_accelerator_missing_reason("krea-2")
    assert reason is not None
    assert "NVIDIA, AMD or Intel GPU" in reason
    assert bf16_unsupported_reason("krea-2") is None
    assert get_trainer("krea-2") is run_dit_lora_training
    # A family that was never in the allowlist keeps the DiT trainer everywhere.
    assert get_trainer("flux.1") is run_dit_lora_training


def test_family_train_infos_apple_mps_branch(monkeypatch):
    _fake_host(monkeypatch, apple = True, mps = True)
    from core.training.diffusion_train_common import family_train_infos

    infos = {i["name"]: i for i in family_train_infos()}
    info = infos["krea-2"]
    # Dense bf16 only on Apple Silicon; the note carries the RAM floor.
    assert info["precision_modes"] == ["bf16"]
    assert info["recommended_precision"] == "bf16"
    assert info["supports_compile"] is False
    assert info["supports_block_swap"] is False
    assert "30 GB" in info["vram_note"]
    # Non-allowlisted DiT families keep their pre-MPS presentation on this host.
    assert infos["flux.1"]["precision_modes"] == []


def test_family_train_infos_non_apple_unchanged(monkeypatch):
    _fake_host(monkeypatch, apple = False, mps = False)
    from core.training.diffusion_train_common import family_train_infos

    infos = {i["name"]: i for i in family_train_infos()}
    # Without an MPS path the DiT gates refuse krea-2 on a CPU host, as before.
    assert infos["krea-2"]["precision_modes"] == []
    assert infos["krea-2"]["supports_compile"] is False


# Preflight/trainer parity: every preflight refusal has a trainer twin.
def test_preflight_quant_refusals_mirror_the_trainer(tmp_path, monkeypatch):
    _fake_host(monkeypatch, apple = True, mps = True)
    _fake_mps_probe(monkeypatch, bf16 = True, total_ram = 64 * GB)
    from core.training.diffusion_train_common import training_precision_preflight_error

    for mode in ("nf4", "int8", "fp8", "mxfp8"):
        reason = training_precision_preflight_error("krea-2", mode)
        assert reason is not None, mode
        assert "bf16" in reason
        # The trainer refuses the same base with its own error.
        from core.training.diffusion_mps_trainer import run_krea2_mps_lora_training

        with pytest.raises(ValueError, match = "bitsandbytes"):
            run_krea2_mps_lora_training(_mps_config(tmp_path, base_precision = mode))


def test_preflight_fp16_refusal_mirrors_config_validation(tmp_path):
    from core.training.diffusion_train_common import training_precision_preflight_error

    reason = training_precision_preflight_error(
        "krea-2", "bf16", SimpleNamespace(mixed_precision = "fp16")
    )
    assert reason is not None
    assert "bf16" in reason
    # normalized() (which the trainer runs first) refuses the same combination.
    cfg = _mps_config(tmp_path, mixed_precision = "fp16")
    with pytest.raises(ValueError, match = "bf16"):
        cfg.normalized()


def test_preflight_ram_floors(monkeypatch):
    _fake_host(monkeypatch, apple = True, mps = True)
    from core.training.diffusion_train_common import training_precision_preflight_error

    _fake_mps_probe(monkeypatch, bf16 = True, total_ram = 16 * GB)
    reason = training_precision_preflight_error("krea-2", "bf16")
    assert reason is not None
    assert "30 GB" in reason

    # bf16 probe fails: the fp32 fallback needs the 64 GB floor, or a known total at all.
    _fake_mps_probe(monkeypatch, bf16 = False, total_ram = 64 * GB)
    assert training_precision_preflight_error("krea-2", "bf16") is None
    _fake_mps_probe(monkeypatch, bf16 = False, total_ram = 32 * GB)
    reason = training_precision_preflight_error("krea-2", "bf16")
    assert reason is not None
    assert "64 GB" in reason
    _fake_mps_probe(monkeypatch, bf16 = False, total_ram = None)
    assert training_precision_preflight_error("krea-2", "bf16") is not None


def test_trainer_ram_floor_matches_preflight(tmp_path, monkeypatch):
    if not torch.backends.mps.is_available():
        pytest.skip("the trainer probes the real MPS backend before its RAM floor")
    _fake_host(monkeypatch, apple = True, mps = True)
    _fake_mps_probe(monkeypatch, bf16 = True, total_ram = 16 * GB)
    monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising = False)
    from core.training.diffusion_mps_trainer import run_krea2_mps_lora_training

    with pytest.raises(ValueError, match = "30 GB"):
        run_krea2_mps_lora_training(_mps_config(tmp_path, base_precision = "bf16"))


def test_trainer_refuses_wrong_family_and_uncached_runs(tmp_path):
    from core.training.diffusion_mps_trainer import run_krea2_mps_lora_training

    with pytest.raises(ValueError, match = "krea-2"):
        run_krea2_mps_lora_training(_mps_config(tmp_path, model_family = "sdxl"))
    with pytest.raises(ValueError, match = "cache_latents"):
        run_krea2_mps_lora_training(_mps_config(tmp_path, cache_latents = False))


# Resume: checkpoint -> resume must continue exactly where an uninterrupted run
# would have been (deterministic batch stream + micro-batch fast-forward).
@pytest.mark.skipif(
    not (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and torch.backends.mps.is_available()
    ),
    reason = "the MPS trainer hardcodes device='mps'",
)
def test_resume_continuation_matches_uninterrupted_run(tmp_path, monkeypatch):
    import diffusers

    import core.training.diffusion_dit_trainer as dit_mod
    import core.training.diffusion_mps_trainer as mps_mod

    _fake_host(monkeypatch, apple = True, mps = True)
    _fake_mps_probe(monkeypatch, bf16 = True, total_ram = 64 * GB)
    monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising = False)

    # The fast-forward replays batches without redrawing noise, so pin the RNG:
    # batch-stream identity is the property under test, not noise reproduction.
    monkeypatch.setattr(torch, "rand", lambda *shape, **kw: torch.full(shape, 0.25))
    monkeypatch.setattr(torch, "randn_like", lambda tensor, **kw: torch.zeros_like(tensor))

    from PIL import Image

    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 64), color = (i * 60, 0, 0)).save(data / f"img{i}.png")

    # Faked components: tiny, deterministic, fingerprinted by image.
    class _FakeVAE:
        def to(self, *args, **kwargs):
            return self

    class _FakeScheduler:
        def __init__(self):
            self.config = SimpleNamespace(num_train_timesteps = 100)
            self.timesteps = torch.arange(100, dtype = torch.float32) * 10.0
            self.sigmas = 1.0 - self.timesteps / 1000.0

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(4, 4)
            self.to_gate = torch.nn.Linear(4, 4)
            self.ff = torch.nn.Module()
            self.ff.up = torch.nn.Linear(4, 4)

    class _FakeTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.img_in = torch.nn.Linear(4, 4)
            self.blocks = torch.nn.ModuleList([_Block() for _ in range(2)])

        def enable_gradient_checkpointing(self):
            return None

        def add_adapter(self, config):
            # The trainer calls add_adapter directly (PreTrainedModel sugar); peft's
            # inject helper is the plain-Module equivalent.
            from peft import inject_adapter_in_model

            inject_adapter_in_model(config, self)
            return self

    class _FakeTransformerModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _FakeTransformer()

    monkeypatch.setattr(
        diffusers, "Krea2Transformer2DModel", _FakeTransformerModel, raising = False
    )
    monkeypatch.setattr(
        diffusers, "FlowMatchEulerDiscreteScheduler", _FakeScheduler, raising = False
    )
    monkeypatch.setattr(
        diffusers,
        "Krea2Pipeline",
        SimpleNamespace(save_lora_weights = staticmethod(lambda *a, **k: None)),
        raising = False,
    )

    monkeypatch.setattr(
        dit_mod,
        "_krea2_load_conditioners",
        lambda cfg, device, dtype: (SimpleNamespace(text_encoder = object()), _FakeVAE()),
    )
    monkeypatch.setattr(
        dit_mod,
        "_krea2_encode_prompts",
        lambda pipe, prompts, device: [torch.zeros(1, 4, 4) for _ in prompts],
    )

    def _fake_encode_latents(vae, px):
        # The pixel mean fingerprints the image: it identifies each trained batch.
        return (torch.full((16, 1, 8, 8), float(px.mean())),)

    monkeypatch.setattr(dit_mod, "_krea2_encode_latents", _fake_encode_latents)
    monkeypatch.setattr(
        dit_mod, "_krea2_collate", lambda entries, device, dtype: torch.stack(entries)
    )

    forward_calls: list = []
    exported: dict = {}

    def _fake_forward(transformer, noisy, timesteps, sigmas, embeds, cfg, device, dtype):
        forward_calls.append((round(float(noisy.mean()), 6), tuple(timesteps.tolist())))
        # Touch an injected LoRA parameter so the loss carries a gradient.
        trainable = next(p for p in transformer.parameters() if p.requires_grad)
        return noisy * 0.5 + trainable.sum() * 0.0

    monkeypatch.setattr(dit_mod, "_krea2_forward", _fake_forward)
    monkeypatch.setattr(
        dit_mod,
        "_save_transformer_lora",
        lambda save, out_dir, layers, *a, **k: exported.update(
            {k2: v.detach().cpu().clone() for k2, v in layers.items()}
        ),
    )
    monkeypatch.setattr(mps_mod, "_publish_to_lora_catalog", lambda *a, **k: None)

    from core.training.diffusion_train_common import DiffusionLoraConfig

    def _cfg(out: Path, **overrides) -> DiffusionLoraConfig:
        defaults = dict(
            base_model = "krea/Krea-2-Raw",
            data_dir = str(data),
            output_dir = str(out),
            instance_prompt = "a photo of a test",
            model_family = "krea-2",
            fetch_base_model = "fake/krea2",
            resolution = 64,
            train_steps = 10,
            save_steps = 5,
            cache_variants = 1,
            lora_rank = 4,
            learning_rate = 1e-3,
            base_precision = "bf16",
        )
        defaults.update(overrides)
        return DiffusionLoraConfig(**defaults)

    def _run(cfg, *, stop_after = None):
        events: list[dict] = []
        forward_calls.clear()
        exported.clear()

        def should_stop():
            return stop_after is not None and any(
                e["type"] == "progress" and e["step"] >= stop_after for e in events
            )

        mps_mod.run_krea2_mps_lora_training(
            cfg, on_event = events.append, should_stop = should_stop
        )
        return events, list(forward_calls), dict(exported)

    # The resume containment resolver only accepts paths under the outputs root
    # (same rule as tests/test_diffusion_checkpoint_resume.py::run_dir).
    import shutil
    import uuid

    from utils.paths import outputs_root

    base = outputs_root() / f"mps-resume-test-{uuid.uuid4().hex[:8]}"
    try:
        cfg_a = _cfg(base / "a")

        # Run A: stop after 5 steps with a saved checkpoint (save_steps = 5).
        events_a, calls_a, _ = _run(cfg_a, stop_after = 5)
        complete_a = next(e for e in events_a if e["type"] == "complete")
        assert complete_a["stopped"] is True
        assert complete_a["steps_run"] == 5
        ckpt_event = next(e for e in events_a if e["type"] == "checkpoint_saved")
        assert ckpt_event["step"] == 5

        # Run B: resume from that checkpoint to the full 10 steps.
        cfg_b = replace(
            cfg_a, resume_from_checkpoint = ckpt_event["checkpoint_path"], save_steps = 0
        )
        events_b, calls_b, layers_b = _run(cfg_b)
        complete_b = next(e for e in events_b if e["type"] == "complete")
        assert complete_b["stopped"] is False
        assert complete_b["steps_run"] == 10
        assert complete_b["resumed_from_step"] == 5

        # Control run C: one uninterrupted 10-step run.
        cfg_c = _cfg(base / "c", save_steps = 0)
        _, calls_c, layers_c = _run(cfg_c)
    finally:
        shutil.rmtree(base, ignore_errors = True)

    # The resumed run must continue exactly where the uninterrupted run was:
    # same batches, same timesteps, same final adapter weights.
    assert calls_a == calls_c[:5]
    assert calls_a + calls_b == calls_c
    assert len(calls_b) == 5
    assert set(layers_b) == set(layers_c)
    for key in layers_b:
        assert torch.equal(layers_b[key], layers_c[key]), key


# Export contract: the MPS export must be load-identical to the DiT path.
def test_mps_export_matches_dit_export_contract(tmp_path):
    """The load contract is backend-independent: both paths export through _save_transformer_lora."""
    import json

    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model
    from safetensors import safe_open
    from safetensors.torch import load_file

    import core.training.diffusion_dit_trainer as dit_mod

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.Module()
            self.blocks.attn = torch.nn.Module()
            self.blocks.attn.to_q = torch.nn.Linear(8, 8)
            self.blocks.attn.to_k = torch.nn.Linear(8, 8)

    model = _Tiny()
    inject_adapter_in_model(
        LoraConfig(r = 4, lora_alpha = 8, target_modules = ["to_q", "to_k"]), model
    )
    layers = get_peft_model_state_dict(model)

    # The DiT path wraps the saver with the peft config as adapter metadata.
    metadata = dit_mod._lora_adapter_metadata(model)
    assert metadata is not None and metadata["r"] == 4 and metadata["lora_alpha"] == 8

    # The MPS trainer now does the same thing (peft_config["default"].to_dict()).
    # Export both through the shared helper into separate dirs and compare files.
    out_dit, out_mps = tmp_path / "dit", tmp_path / "mps"
    dit_mod._save_transformer_lora(
        _capturing_save(), str(out_dit), layers, metadata
    )

    # MPS trainer path: same helper, metadata from peft_config directly.
    dit_mod._save_transformer_lora(
        _capturing_save(), str(out_mps), layers, model.peft_config["default"].to_dict()
    )

    name = "pytorch_lora_weights.safetensors"
    dit_file, mps_file = out_dit / name, out_mps / name
    assert dit_file.exists() and mps_file.exists()

    dit_sd = load_file(str(dit_file))
    mps_sd = load_file(str(mps_file))
    # Identical key structure: transformer.-prefixed lora_A/lora_B pairs.
    assert set(dit_sd) == set(mps_sd)
    assert all(k.startswith("transformer.") for k in dit_sd)
    assert all(k.endswith((".lora_A.weight", ".lora_B.weight")) for k in dit_sd)
    for key in dit_sd:
        assert torch.equal(dit_sd[key], mps_sd[key]), key

    # The embedded metadata carries r/alpha/targets so loaders restore the exact
    # config (diffusers assumes lora_alpha == rank without it).
    with safe_open(str(mps_file), "pt") as f:
        embedded = json.loads(f.metadata()["lora_adapter_metadata"])
    trimmed = {k.removeprefix("transformer."): v for k, v in embedded.items()}
    assert trimmed["r"] == 4
    assert trimmed["lora_alpha"] == 8
    assert set(trimmed["target_modules"]) == {"to_q", "to_k"}


def _capturing_save():
    """Stands in for Krea2Pipeline.save_lora_weights, writing through safetensors."""
    from safetensors.torch import save_file

    def _save(save_directory, transformer_lora_layers = None, weight_name = None,
              transformer_lora_adapter_metadata = None, **kwargs):
        import json
        import os

        weights = {}
        for comp, layers in (("transformer", transformer_lora_layers),):
            for key, value in layers.items():
                weights[f"{comp}.{key}" if comp else key] = value
        metadata = {"format": "pt"}
        if transformer_lora_adapter_metadata:
            # Mirror diffusers' own save path: sets are not JSON-serialisable.
            for key, value in transformer_lora_adapter_metadata.items():
                if isinstance(value, set):
                    transformer_lora_adapter_metadata[key] = list(value)
            metadata["lora_adapter_metadata"] = json.dumps(
                transformer_lora_adapter_metadata, indent = 2, sort_keys = True
            )
        os.makedirs(save_directory, exist_ok = True)
        save_file(weights, os.path.join(save_directory, weight_name), metadata = metadata)

    return _save
