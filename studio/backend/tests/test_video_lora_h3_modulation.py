# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A MiniMax-H3 LoRA on the modulation layers runs beside the hosted int8 denoiser, whose modulation is a curve."""

from __future__ import annotations

import copy
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")
from safetensors.torch import save_file  # noqa: E402

from core.inference import video_lora  # noqa: E402
from core.inference import video_minimax_h3_adaln as adaln  # noqa: E402

H3 = "minimax-h3"
FAM = types.SimpleNamespace(name = H3, label = "MiniMax-H3", modular_workflow = "fl2va")
GRID = 1025
LAYOUTS = {
    # (block layer, output layer, factor suffix)
    "diffusers": ("transformer_blocks.0.adaln_proj.linear", "norm_out.linear", ".lora_{}.default"),
    "comfyui": (
        "diffusion_model.blocks.0.adaln_proj.linear",
        "diffusion_model.final_layer.adaln_proj.linear",
        ".lora_{}",
    ),
    "kohya": (
        "lora_unet_blocks_0_adaln_proj_linear",
        "lora_unet_final_layer_adaln_proj_linear",
        ".lora_{}",
    ),
}


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(video_lora.SIDE_BRANCH_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_H3_INT8_MODULATION_LORA", raising = False)


def _dense():
    from diffusers import MiniMaxH3Transformer3DModel

    from _minimax_h3_video_tiny import TINY_TRANSFORMER

    torch.manual_seed(3)
    return MiniMaxH3Transformer3DModel(**TINY_TRANSFORMER).float().eval()


def _silu_temb(dense, t):
    return torch.nn.functional.silu(dense.time_embedder(dense.time_proj(t)))


def _curve_twin(dense):
    """The dense model in the hosted file's form, with the basis its time embedder gives."""
    with torch.no_grad():
        s = _silu_temb(dense, torch.linspace(0, 1, GRID)).double()
        mean = s.mean(0)
        v = torch.linalg.svd(s - mean, full_matrices = False).Vh[:8]
        table = ((s - mean) @ v.T).float()
        curve = copy.deepcopy(dense)
        adaln.apply_h3_adaln_curve(
            curve, {"adaln_form": "curve", "curve_dim": 8, "curve_grid": GRID}
        )
        curve.time_embedder.table.copy_(table)
        pairs = [
            (new.adaln_proj.linear, old.adaln_proj.linear)
            for new, old in zip(curve.transformer_blocks, dense.transformer_blocks)
        ]
        for new, old in [*pairs, (curve.norm_out.linear, dense.norm_out.linear)]:
            w, b = old.weight.double(), old.bias.double()
            new.weight.copy_((w @ v.T).float())
            new.bias.copy_((b + w @ mean).float())
    return curve, torch.cat([v, mean[None]]).float()


def _lora(
    path,
    dense,
    layout,
    rank = 4,
    alpha = 8.0,
    extra = (),
):
    torch.manual_seed(5)
    block, out, suffix = LAYOUTS[layout]
    st = {}
    for name, layer in (
        (block, dense.transformer_blocks[0].adaln_proj.linear),
        (out, dense.norm_out.linear),
    ):
        st[name + suffix.format("A") + ".weight"] = torch.randn(rank, layer.in_features) * 0.3
        st[name + suffix.format("B") + ".weight"] = torch.randn(layer.out_features, rank) * 0.3
        st[name + ".alpha"] = torch.tensor(alpha)
    for name in extra:
        st[name] = torch.zeros(4, 4)
    save_file(st, str(path))
    return str(path)


def _render(model, t = (0.93, 0.31)):
    torch.manual_seed(9)
    video, audio, text = 6, 3, 4
    n = video + audio + text
    rows = torch.arange(n)
    with torch.no_grad():
        got = model(
            hidden_states = torch.randn(1, video, 96),
            audio_hidden_states = torch.randn(1, audio, 32),
            encoder_hidden_states = torch.randn(1, text, 48),
            timestep = torch.tensor(t),
            position_ids = torch.stack([rows, rows % 3, rows % 2], 1).float(),
            token_tags = torch.tensor([0] * text + [1] * video + [2] * audio),
            timestep_indices = rows % len(t),
            text_indices = rows[:text],
            video_indices = rows[text : text + video],
            audio_indices = rows[text + video :],
            return_dict = False,
        )
    return torch.cat([x.flatten() for x in got])


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_curve_denoiser_with_the_lora_is_the_released_one_with_it(
    tmp_path, monkeypatch, layout
):
    dense = _dense()
    curve, basis = _curve_twin(dense)
    monkeypatch.setattr(adaln, "H3_TIME_EMBED_DIM", dense.config.time_embed_dim)
    monkeypatch.setattr(adaln, "h3_time_basis", lambda _table, _component: basis)
    path = _lora(tmp_path / "x.safetensors", dense, layout)
    plain = _render(dense)
    assert torch.allclose(_render(curve), plain, atol = 2e-3)
    for model in (dense, curve):
        assert video_lora.attach_side_branch_(model, [(path, 0.7)], family = H3) == 2
    want = _render(dense)
    moved = (want - plain).norm()
    assert moved > 0.05 * plain.norm()
    assert (_render(curve) - want).norm() < 0.02 * moved
    # A new strength in place, there and back, and off.
    for weight in (0.2, 0.7):
        for model in (dense, curve):
            video_lora.rescale_side_branch_(model, [(path, weight)], family = H3)
        want = _render(dense)
        assert (_render(curve) - want).norm() < 0.02 * (want - plain).norm()
    video_lora.skip_side_branch_(curve, off = True)
    assert torch.allclose(_render(curve), plain, atol = 2e-3)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("quant", [None, "auto", "int8"])
def test_the_load_and_the_plan_keep_the_hosted_int8_denoiser(tmp_path, monkeypatch, layout, quant):
    path = _lora(tmp_path / "x.safetensors", _dense(), layout)
    resolved = (("x", path, 1.0, None),)
    assert video_lora.side_branch_transformer_quant(FAM, quant, resolved) == quant
    monkeypatch.setattr(video_lora, "resolve", lambda *_a, **_k: resolved)
    plan = video_lora.planned_side_branch_quant(
        FAM, quant, [("x", 1.0)], hf_token = None, local_files_only = True
    )
    assert plan == quant
    monkeypatch.setenv("UNSLOTH_H3_INT8_MODULATION_LORA", "0")
    if quant == "int8":
        with pytest.raises(ValueError, match = "pruned modulation"):
            video_lora.side_branch_transformer_quant(FAM, quant, resolved)
    else:
        assert video_lora.side_branch_transformer_quant(FAM, quant, resolved) == "none"


def test_kohya_whole_weight_differences_still_need_the_released_denoiser(tmp_path):
    extra = ("lora_unet_blocks_0_adaln_proj_linear.diff_b",)
    path = _lora(tmp_path / "x.safetensors", _dense(), "kohya", extra = extra)
    assert video_lora.side_branch_transformer_quant(FAM, None, (("x", path, 1.0, None),)) == "none"


@pytest.mark.parametrize(
    "extra",
    [
        "time_embedder.linear_1.lora_A.weight",
        "transformer_blocks.0.adaln_proj.linear.diff_b",
        "diffusion_model.blocks.0.adaln_proj.linear.bias.diff",
        "norm_out.linear.diff",
    ],
)
def test_what_the_curve_cannot_take_still_needs_the_released_denoiser(tmp_path, extra):
    path = _lora(tmp_path / "x.safetensors", _dense(), "diffusers", extra = (extra,))
    assert video_lora.side_branch_transformer_quant(FAM, None, (("x", path, 1.0, None),)) == "none"


def test_a_lora_already_in_curve_form_is_refused(tmp_path, monkeypatch):
    dense = _dense()
    curve, _basis = _curve_twin(dense)
    path = _lora(tmp_path / "x.safetensors", curve, "comfyui")
    with pytest.raises(ValueError, match = r"norm_out|adaln_proj"):
        video_lora.attach_side_branch_(curve, [(path, 1.0)], family = H3)
    assert type(curve.norm_out.linear) is torch.nn.Linear


def _embedder(seed, width):
    """Smooth in time, like the released ones."""
    g = torch.Generator().manual_seed(seed)
    return {
        "linear_1.weight": torch.randn(width, 256, generator = g).double() * 0.02,
        "linear_1.bias": torch.randn(width, generator = g).double() * 0.1,
        "linear_2.weight": torch.randn(width, width, generator = g).double() * 0.05,
        "linear_2.bias": torch.randn(width, generator = g).double() * 0.1,
    }


def _silu_embedding(embedder):
    from diffusers.models.embeddings import Timesteps

    silu = torch.nn.functional.silu
    freqs = Timesteps(256, flip_sin_to_cos = True, downscale_freq_shift = 0)(
        torch.linspace(0, 1, GRID)
    ).double()
    hidden = silu(freqs @ embedder["linear_1.weight"].T + embedder["linear_1.bias"])
    return silu(hidden @ embedder["linear_2.weight"].T + embedder["linear_2.bias"])


def test_the_time_basis_is_computed_once_per_denoiser_and_kept(tmp_path, monkeypatch):
    width = 48
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(adaln, "H3_TIME_EMBED_DIM", width)
    released = {"transformer": _embedder(1, width), "transformer_ref": _embedder(2, width)}
    read = []

    def _read(component):
        read.append(component)
        return released[component]

    monkeypatch.setattr(adaln, "_released_time_embedder", _read)
    for component, embedder in released.items():
        want = _silu_embedding(embedder)
        mean = want.mean(0)
        v = torch.linalg.svd(want - mean, full_matrices = False).Vh[:8]
        table = ((want - mean) @ v.T).float()
        basis = adaln.h3_time_basis(table, component)
        assert basis.shape == (9, width)
        got = torch.cat([table, torch.ones(GRID, 1)], 1).double() @ basis.double()
        assert (got - want).norm() < 1e-3 * want.norm()
        assert torch.equal(adaln.h3_time_basis(table, component), basis)
    assert read == ["transformer", "transformer_ref"]

    # A damaged file is computed again, an unknown table is refused, and so is a load without the Hub.
    for kept in tmp_path.rglob("transformer_ref-*.npy"):
        kept.write_bytes(b"x")
    assert torch.equal(adaln.h3_time_basis(table, "transformer_ref"), basis)
    assert read == ["transformer", "transformer_ref", "transformer_ref"]
    unknown = torch.randn(GRID, 8, generator = torch.Generator().manual_seed(7))
    with pytest.raises(ValueError, match = "Update Unsloth"):
        adaln.h3_time_basis(unknown, "transformer")

    def _offline(_component):
        raise ConnectionError("no network")

    monkeypatch.setattr(adaln, "_released_time_embedder", _offline)
    with pytest.raises(ValueError, match = "Connect to the internet"):
        adaln.h3_time_basis(unknown, "transformer")
    assert torch.equal(adaln.h3_time_basis(table, "transformer_ref"), basis)


@pytest.mark.parametrize("cached", [True, False])
def test_the_time_embedder_comes_from_the_cached_file_or_by_range(tmp_path, monkeypatch, cached):
    import huggingface_hub

    from core.inference.diffusion_prequant import scoped_local_files_only
    from hub.utils import gguf_header_delta
    from utils import hf_cache_settings

    want = {name: t.to(torch.bfloat16) for name, t in _embedder(3, 16).items()}
    path = tmp_path / "shard.safetensors"
    st = {f"time_embedder.{name}": t for name, t in want.items()}
    save_file({"other": torch.zeros(5), **st}, str(path))
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: "chosen folder")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda *_a, cache_dir = None: str(path) if cached and cache_dir == "chosen folder" else None,
    )
    asked = []

    def _fetcher(repo_id, filename, token, **_k):
        asked.append((repo_id, filename, token))
        raw = path.read_bytes()
        return lambda start, end: raw[start : end + 1]

    monkeypatch.setattr(gguf_header_delta, "hub_range_fetcher", _fetcher)
    got = adaln._released_time_embedder("transformer_ref")
    assert all(torch.equal(got[name], t.double()) for name, t in want.items())
    name = "transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors"
    assert asked == ([] if cached else [("unsloth/MiniMax-H3", name, False)])
    if not cached:
        with pytest.raises(ConnectionError):
            scoped_local_files_only(lambda **_k: adaln._released_time_embedder("transformer"))(
                local_files_only = True
            )
        assert len(asked) == 1
