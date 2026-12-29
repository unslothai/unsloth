# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rows each layer sees on one card and on each of two cards, at the smallest request Studio takes (256 x 256).

The INT8 GEMM needs 17 rows and a layer below that takes the float weight, so a token split must not push a layer
under 17 rows that is above it on one card."""

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402
from core.inference.diffusion_native_quant import _INT_MM_MIN_ROWS  # noqa: E402

AXES = (4, 4, 4, 4)
SMALL = dict(
    attention_head_dim = 16, num_attention_heads = 4, joint_attention_dim = 16, axes_dims_rope = AXES
)


def _ids(n):
    ids = torch.zeros(n, 4)
    ids[:, 1] = torch.arange(n)
    return ids


def _joint(
    cls,
    img,
    txt,
    ref = 0,
    **config,
):
    model = getattr(diffusers, cls)(
        in_channels = 8, num_layers = 1, num_single_layers = 1, mlp_ratio = 2.0, **SMALL, **config
    )
    extra = {}
    if ref:
        extra = {
            "image_cond_hidden_states": torch.randn(1, ref, 8),
            "image_cond_ids": _ids(ref) + 10.0,
        }

    def step(net, i):
        return net(
            hidden_states = torch.randn(1, img, 8),
            encoder_hidden_states = torch.randn(1, txt, 16),
            timestep = torch.full((1,), 0.9 - 0.1 * i),
            img_ids = _ids(img),
            txt_ids = _ids(txt),
            return_dict = False,
            **(extra if i > 1 else {}),
        )

    return model, step


def _flux2():  # 16 px per token; the prompt is padded to 512
    return _joint(
        "Flux2Transformer2DModel", 256, 512, timestep_guidance_channels = 16, guidance_embeds = False
    )


def _flux3():  # 16 px per token; the prompt is padded to a multiple of 80
    return _joint("Flux3Transformer2DModel", 256, 80, cond_in_channels = 8, timestep_channels = 16)


def _flux3_edit():  # an odd reference run
    return _joint("Flux3Transformer2DModel", 256, 80, 255, cond_in_channels = 8, timestep_channels = 16)


def _wan(px):
    def make():
        model = diffusers.WanTransformer3DModel(
            patch_size = (1, 2, 2),
            num_attention_heads = 4,
            attention_head_dim = 12,
            in_channels = 4,
            out_channels = 4,
            text_dim = 16,
            freq_dim = 16,
            ffn_dim = 32,
            num_layers = 1,
            cross_attn_norm = True,
            qk_norm = "rms_norm_across_heads",
            rope_max_seq_len = 64,
        )
        side = 256 // px * 2

        def step(net, i):
            return net(
                hidden_states = torch.randn(1, 4, 1, side, side),
                timestep = torch.full((1,), 900.0 - 100.0 * i),
                encoder_hidden_states = torch.randn(1, 512, 16),
                return_dict = False,
            )

        return model, step

    return make


def _zimage():  # 16 px per token; prompt and image are each padded to a multiple of 32
    model = diffusers.ZImageTransformer2DModel(
        all_patch_size = (2,),
        all_f_patch_size = (1,),
        in_channels = 4,
        dim = 64,
        n_layers = 1,
        n_refiner_layers = 1,
        n_heads = 4,
        n_kv_heads = 4,
        cap_feat_dim = 16,
        axes_dims = [4, 6, 6],
        axes_lens = [128, 32, 32],
    )

    def step(net, i):
        t = torch.full((1,), 0.9 - 0.1 * i)
        return net([torch.randn(4, 1, 32, 32)], t, [torch.randn(5, 16)], return_dict = False)

    return model, step


# class -> (request, fewest rows a card gets in a layer that has 17 or more on one card)
CASES = {
    "flux2_klein": ("Flux2Transformer2DModel", _flux2, 128),
    "flux3_klein": ("Flux3Transformer2DModel", _flux3, 40),
    "flux3_klein_edit": ("Flux3Transformer2DModel", _flux3_edit, 40),
    "wan_16px": ("WanTransformer3DModel", _wan(16), 128),
    "wan_32px": ("WanTransformer3DModel", _wan(32), 32),
    # the one below the floor: ``NativeWeightOnlyLinear._short_half`` fills it up
    "z_image": ("ZImageTransformer2DModel", _zimage, 16),
}


@pytest.mark.parametrize("case", CASES)
def test_fewest_rows_per_card_of_each_token_split(monkeypatch, case):
    cls, make, fewest = CASES[case]
    if getattr(diffusers, cls, None) is None:
        pytest.skip(f"this diffusers has no {cls}")
    monkeypatch.setenv(sp.SP_ENV, "force")
    torch.manual_seed(0)
    model, step = make()
    model.eval()
    whole, halves, names = {}, {}, {}
    stock = torch.nn.Linear.forward

    def rows_seen(self, x):
        seen = whole if getattr(sp._TLS, "ctx", None) is None else halves
        seen.setdefault(names[id(self)], []).append(x.numel() // x.shape[-1])
        return stock(self, x)

    def named(net):
        names.update({id(m): n for n, m in net.named_modules() if isinstance(m, torch.nn.Linear)})
        return net

    named(model)
    monkeypatch.setattr(torch.nn.Linear, "forward", rows_seen)

    with torch.no_grad():
        for i in range(4):
            step(model, i)  # one card
    router = mg.CfgParallelRouter(
        model,
        primary = "cpu",
        secondary = "cpu",
        replica_factory = lambda: named(mg.build_replica(model, torch.device("cpu"))),
    )
    model.forward = router
    with torch.no_grad():
        for i in range(4):
            step(model, i)
    assert router.stats["sequence_splits"] >= 2, router.stats.get("sequence_split_skip")
    assert sp.STATS["failures"] == 0
    rows = {
        name: (min(whole[name]), min(halves[name]))
        for name in halves
        if min(whole[name]) >= _INT_MM_MIN_ROWS
    }
    low = min(rows, key = lambda name: rows[name][1])
    assert rows[low][1] == fewest, rows
    under = {name.split(".")[0] for name, (_one, half) in rows.items() if half < _INT_MM_MIN_ROWS}
    assert under == ({"context_refiner"} if case == "z_image" else set())
