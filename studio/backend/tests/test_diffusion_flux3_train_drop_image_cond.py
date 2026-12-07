# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests: FLUX.3 Klein Base text-to-image LoRA training drops the reference-image (image_cond) stream once the
adapter is attached. The stream only runs with image_cond_hidden_states, which training never passes, so the
prediction and every trained LoRA gradient must stay bitwise identical while its weights, LoRA layers and block-swap
list disappear."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from core.training import diffusion_dit_trainer as dit
from core.training.diffusion_block_swap import swap_block_lists

FAMILY = "flux.3-klein-base"
C = 16
CTX = 32


def _transformer_cls():
    try:
        from diffusers import Flux3Transformer2DModel
    except Exception as exc:  # noqa: BLE001 -- diffusers older than 0.42 (the CPU CI shard)
        pytest.skip(f"diffusers FLUX.3 classes unavailable: {exc}")
    return Flux3Transformer2DModel


def _adapted(seed = 0, rank = 4):
    """A random tiny FLUX.3 with the trainer's LoRA attached (same seed = same base and same LoRA init draws)."""
    from peft import LoraConfig

    T = _transformer_cls()
    torch.manual_seed(seed)
    t = T(
        in_channels = C,
        cond_in_channels = C,
        num_layers = 2,
        num_single_layers = 2,
        attention_head_dim = 8,
        num_attention_heads = 2,
        joint_attention_dim = CTX,
        timestep_channels = 32,
        axes_dims_rope = (2, 2, 2, 2),
    )
    t.requires_grad_(False)
    t.add_adapter(
        LoraConfig(
            r = rank,
            lora_alpha = rank,
            init_lora_weights = "gaussian",
            target_modules = list(dit._FLUX3_TARGETS),
        )
    )
    return t


def _step(t):
    """One training-style forward + backward through the trainer's FLUX.3 forward; returns (pred, {name: grad})."""
    g = torch.Generator().manual_seed(7)
    noisy = torch.randn(2, C, 4, 4, generator = g)
    pes = [torch.randn(1, 80, CTX, generator = g), torch.randn(1, 80, CTX, generator = g)]
    target = torch.randn(2, C, 4, 4, generator = g)
    timesteps = torch.tensor([250.0, 750.0])
    t.zero_grad(set_to_none = True)
    pred = dit._flux3_forward(t, noisy, timesteps, None, (pes,), None, "cpu", torch.float32)
    torch.nn.functional.mse_loss(pred, target).backward()
    return pred.detach(), {n: p.grad.clone() for n, p in t.named_parameters() if p.grad is not None}


def _train_b(t):
    # Trained B (non-zero) so every LoRA layer shapes the prediction and receives a gradient.
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        for n, p in sorted(t.named_parameters()):
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)


def test_the_flux3_spec_drops_image_cond_after_the_adapter():
    assert dit._SPECS[FAMILY].after_adapter is dit._flux3_drop_image_cond
    # Every other family keeps its modules.
    assert all(s.after_adapter is None for f, s in dit._SPECS.items() if f != FAMILY)


def test_dropping_keeps_the_prediction_and_every_lora_gradient_bitwise(monkeypatch):
    monkeypatch.delenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, raising = False)
    full, dropped = _adapted(), _adapted()
    # Attached first, so the LoRA init draws are the ones the full model got.
    removed = dit._flux3_drop_image_cond(dropped)
    assert removed > 0
    full_lora = {n: p for n, p in full.named_parameters() if "lora_" in n}
    for n, p in dropped.named_parameters():
        if "lora_" in n:
            assert torch.equal(p, full_lora[n]), n
    _train_b(full)
    # Same B on the layers both keep.
    with torch.no_grad():
        for n, p in dropped.named_parameters():
            if "lora_B" in n:
                p.copy_(dict(full.named_parameters())[n])
    for t in (full, dropped):
        for n, p in t.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
    pred_full, grads_full = _step(full)
    pred_drop, grads_drop = _step(dropped)
    assert torch.equal(pred_full, pred_drop)
    # The image_cond LoRA layers never got a gradient in the full model either.
    assert not any(".image_cond." in n for n in grads_full)
    assert grads_full.keys() == grads_drop.keys() and grads_full
    for n in grads_full:
        assert torch.equal(grads_full[n], grads_drop[n]), n


def test_dropping_removes_the_stream_weights_lora_layers_and_swap_list(monkeypatch):
    monkeypatch.delenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, raising = False)
    t = _adapted()
    before = sum(p.numel() for p in t.parameters())
    cond = sum(
        p.numel()
        for n, p in t.named_parameters()
        if ".image_cond." in f".{n}" or n.startswith("mode_blocks.image_cond")
    )
    assert cond > 0
    assert any(name == "mode_blocks.image_cond" for name, _ in swap_block_lists(t))
    removed = dit._flux3_drop_image_cond(t)
    assert removed == cond
    assert sum(p.numel() for p in t.parameters()) == before - cond
    assert not any("image_cond" in n for n, _ in t.named_parameters())
    assert not any("image_cond" in n for n, m in t.named_modules() if hasattr(m, "lora_A"))
    assert [name for name, _ in swap_block_lists(t)] == [
        "mode_blocks.image",
        "txt_mode_blocks",
        "single_transformer_blocks",
    ]
    assert t._unsloth_image_cond_dropped == cond
    # Idempotent.
    assert dit._flux3_drop_image_cond(t) == 0


def test_a_reference_image_call_after_the_drop_refuses_with_the_switch(monkeypatch):
    monkeypatch.delenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, raising = False)
    t = _adapted()
    dit._flux3_drop_image_cond(t)
    with pytest.raises(RuntimeError, match = dit.FLUX3_TRAIN_IMAGE_COND_ENV):
        t(
            hidden_states = torch.randn(1, 16, C),
            encoder_hidden_states = torch.randn(1, 8, CTX),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(16, 4),
            txt_ids = torch.zeros(8, 4),
            image_cond_hidden_states = torch.randn(1, 16, C),
            image_cond_ids = torch.zeros(16, 4),
        )
    with pytest.raises(RuntimeError, match = dit.FLUX3_TRAIN_IMAGE_COND_ENV):
        list(t.mode_blocks["image_cond"])


def test_the_switch_keeps_the_stream(monkeypatch):
    monkeypatch.setenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, "1")
    t = _adapted()
    n = sum(p.numel() for p in t.parameters())
    assert dit._flux3_drop_image_cond(t) == 0
    assert sum(p.numel() for p in t.parameters()) == n


@pytest.mark.parametrize(
    "names, keeps",
    [
        (["mode_blocks.image_cond.0.attn.to_q.lora_A.default.weight", "x"], True),
        (None, True),  # an older bundle without recorded names: keep its layout
        (["mode_blocks.image.0.attn.to_q.lora_A.default.weight"], False),
    ],
)
def test_resuming_keeps_the_stream_only_when_the_bundle_trained_it(
    monkeypatch, tmp_path, names, keeps
):
    import core.training.diffusion_checkpoint as ck

    monkeypatch.delenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, raising = False)
    manifest = {"step": 4} if names is None else {"step": 4, "optimizer_param_names": names}
    monkeypatch.setattr(ck, "resolve_resume_dir", lambda p: tmp_path)
    monkeypatch.setattr(ck, "checkpoint_step", lambda p: 4)
    monkeypatch.setattr(ck, "read_checkpoint", lambda p: manifest)
    cfg = SimpleNamespace(resume_from_checkpoint = str(tmp_path))
    t = _adapted()
    assert (dit._flux3_drop_image_cond(t, cfg) == 0) == keeps
    # A fresh run never looks at checkpoints.
    assert dit._flux3_drop_image_cond(_adapted(), SimpleNamespace(resume_from_checkpoint = None)) > 0


def test_the_saved_adapter_loads_and_matches_the_full_runs_adapter(tmp_path, monkeypatch):
    """The dropped run's adapter lacks only the image_cond layers, which were B = 0 (no-op) in the full run: both
    load into a fresh model and give the same prediction, with and without a reference image."""
    try:
        from diffusers.loaders import Flux3LoraLoaderMixin
    except ImportError as exc:
        pytest.skip(f"diffusers FLUX.3 LoRA loader unavailable: {exc}")
    from peft.utils import get_peft_model_state_dict

    monkeypatch.delenv(dit.FLUX3_TRAIN_IMAGE_COND_ENV, raising = False)
    full, dropped = _adapted(), _adapted()
    dit._flux3_drop_image_cond(dropped)
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        for n, p in sorted(full.named_parameters()):
            # Training leaves the image_cond B at zero: no gradient ever reaches it.
            if "lora_B" in n and ".image_cond." not in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)
        for n, p in dropped.named_parameters():
            if "lora_" in n:
                p.copy_(dict(full.named_parameters())[n])
    outs = []
    for i, t in enumerate((full, dropped)):
        d = tmp_path / str(i)
        dit._flux3_save(
            None,
            str(d),
            get_peft_model_state_dict(t),
            adapter_metadata = dit._lora_adapter_metadata(t),
        )
        from core.training.diffusion_train_common import DEFAULT_LORA_FILENAME

        sd, meta = Flux3LoraLoaderMixin.lora_state_dict(
            str(d / DEFAULT_LORA_FILENAME), return_lora_metadata = True
        )
        assert any(".image_cond." in k for k in sd) == (i == 0)
        # The dropped run's config targets only the layers its file holds: a loader adds none and stays quiet.
        if i == 1:
            targets = next(v for k, v in meta.items() if k.endswith("target_modules"))
            assert targets and not any(".image_cond." in str(n) for n in targets)
        torch.manual_seed(11)
        fresh = _transformer_cls()(
            in_channels = C,
            cond_in_channels = C,
            num_layers = 2,
            num_single_layers = 2,
            attention_head_dim = 8,
            num_attention_heads = 2,
            joint_attention_dim = CTX,
            timestep_channels = 32,
            axes_dims_rope = (2, 2, 2, 2),
        )
        import warnings

        with warnings.catch_warnings(record = True) as caught:
            warnings.simplefilter("always")
            Flux3LoraLoaderMixin.load_lora_into_transformer(
                sd, transformer = fresh, adapter_name = "trained", metadata = meta
            )
        adapted = {n for n, m in fresh.named_modules() if hasattr(m, "lora_A")}
        assert any(".image_cond." in n for n in adapted) == (i == 0)
        if i == 1:
            assert not [
                w
                for w in caught
                if "target modules" in str(w.message) or "exclude_modules" in str(w.message)
            ]
        g = torch.Generator().manual_seed(5)
        kw = dict(
            hidden_states = torch.randn(1, 16, C, generator = g),
            encoder_hidden_states = torch.randn(1, 8, CTX, generator = g),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(16, 4),
            txt_ids = torch.zeros(8, 4),
        )
        with torch.no_grad():
            t2i = fresh(**kw, return_dict = False)[0]
            edit = fresh(
                **kw,
                image_cond_hidden_states = torch.randn(1, 16, C, generator = g),
                image_cond_ids = torch.zeros(16, 4),
                return_dict = False,
            )[0]
        outs.append((t2i, edit))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])
