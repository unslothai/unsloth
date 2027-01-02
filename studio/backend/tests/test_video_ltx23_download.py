# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.3 in 16 bits downloads only what its load opens, and FP8 is refused before the download where it cannot run."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_component_sizes as component_sizes
import core.inference.video as V
import core.inference.video_ltx2 as ltx2
from core.inference.diffusion_memory import DeviceMemory
from core.inference.video import VideoBackend

from .test_video_backend import _LTX_BASE_SIBLINGS, _plan_api, _PlanSibling

FILE = "ltx-2.3-22b-distilled.safetensors"
FULL = "Lightricks/LTX-2.3"
FP8_REPO = "unsloth/LTX-2.3-FP8"
EXTRAS = "unsloth/LTX-2.3-GGUF"
EXTRA_FILES = (
    "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
    "vae/ltx-2.3-22b-distilled_video_vae.safetensors",
    "vae/ltx-2.3-22b-distilled_audio_vae.safetensors",
)
DIT = "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight"
PARTS = (
    "text_embedding_projection.video_aggregate_embed.weight",
    "vae.decoder.conv_in.conv.weight",
    "audio_vae.decoder.conv_in.conv.weight",
    "vocoder.vocoder.conv_pre.weight",
)


class _Repos(dict):
    def __missing__(self, repo):
        return []


def _header(names):
    return {n: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for n in names}


@pytest.fixture(autouse = True)
def _no_hub_to_ask_for_the_encoder(monkeypatch):
    monkeypatch.setattr(V.hub_reachability, "stop_if_silent", lambda: None)


@pytest.fixture
def card(monkeypatch):
    torch = pytest.importorskip("torch")

    def install(gb):
        target = types.SimpleNamespace(
            device = "cuda",
            backend = "cuda",
            dtype = torch.bfloat16,
            torch_device = "cuda",
            supports_model_cpu_offload = True,
        )
        memory = DeviceMemory("cuda", "cuda", "discrete_vram", gb * 1024 - 700, gb * 1024)
        monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **_k: target)
        monkeypatch.setattr(V, "snapshot_device_memory", lambda _t: memory)
        monkeypatch.setattr(V, "dense_transformer_supported", lambda _t: True)
        monkeypatch.setattr(V, "refuse_card_without_torch_kernels", lambda *_a: None)
        monkeypatch.setattr(V, "_ltx23_prequant_scheme_supported", lambda *_a: True)
        monkeypatch.setattr(V, "_ensure_mp4_encoder_available", lambda: None)
        # No Hub question for the sizes: a refused connection would fail the plan that follows.
        monkeypatch.setattr(
            component_sizes, "video_components_gb", lambda fam, *_a, **_k: fam.bf16_components_gb
        )
        return target

    return install


def _plan(
    monkeypatch,
    repo,
    quant = None,
    names = (DIT, *PARTS),
    file = FILE,
    **more,
):
    _plan_api(
        monkeypatch,
        _Repos(
            {
                FP8_REPO: [
                    _PlanSibling(FILE, 46_149_345_038),
                    _PlanSibling("LTX-2.3-FP8.safetensors", 19_060_000_000),
                ],
                EXTRAS: [_PlanSibling(name, 1_000_000_000) for name in EXTRA_FILES],
                "Lightricks/LTX-2": _LTX_BASE_SIBLINGS,
            }
        ),
    )
    monkeypatch.setattr(component_sizes, "hub_disabled", lambda: False)
    monkeypatch.setattr(
        component_sizes, "_hub_header", lambda *_a: None if names is None else _header(names)
    )
    plan = VideoBackend().download_plan(
        repo,
        gguf_filename = file,
        model_kind = "single_file",
        transformer_quant = quant,
        allow_device_probe = True,
        **more,
    )
    assert not plan.get("plan_failed")
    return {f for entry in plan["entries"] for f in entry["files"]}


@pytest.mark.parametrize("gb", [8, 12, 16, 24, 32])
def test_fp8_that_cannot_stay_on_the_card_is_refused_before_the_download(monkeypatch, card, gb):
    card(gb)
    started = []
    monkeypatch.setattr(VideoBackend, "_run_load", lambda self, **kw: started.append(kw))
    with pytest.raises(RuntimeError, match = "has to stay on the card as a whole"):
        VideoBackend().begin_load(
            FULL, gguf_filename = FILE, model_kind = "single_file", transformer_quant = "fp8"
        )
    assert not started


def test_fp8_is_still_taken_by_a_card_that_holds_it(monkeypatch, card):
    card(48)
    _asks_for_fp8()
    assert "LTX-2.3-FP8.safetensors" in _plan(monkeypatch, FULL, "fp8")
    assert "LTX-2.3-FP8.safetensors" in _plan(monkeypatch, FP8_REPO)


@pytest.mark.parametrize("gb", [8, 24, 32])
def test_the_fp8_repo_on_auto_leaves_out_the_file_that_card_never_opens(monkeypatch, card, gb):
    card(gb)
    files = _plan(monkeypatch, FP8_REPO)
    assert FILE in files
    assert "LTX-2.3-FP8.safetensors" not in files


def _asks_for_fp8():
    V.assert_video_precision_available(
        V._detect_load_family(FULL, FILE, None),
        model_kind = "single_file",
        transformer_quant = "fp8",
        checkpoint_filename = FILE,
        checkpoint_repo = FULL,
    )


def test_a_card_that_other_programs_fill_is_left_to_the_load(monkeypatch, card):
    """The plan looks at the empty card: what fills it now may be gone when the files are here."""
    card(48)
    full = DeviceMemory("cuda", "cuda", "discrete_vram", 20 * 1024, 48 * 1024)
    monkeypatch.setattr(V, "snapshot_device_memory", lambda _t: full)
    _asks_for_fp8()
    assert "LTX-2.3-FP8.safetensors" in _plan(monkeypatch, FULL, "fp8")


def test_the_card_that_was_picked_decides(monkeypatch, card):
    target, size = card(24), {}

    def resolve(**kw):
        size["gb"] = 48 if kw.get("ordinal") == 1 else 24
        return target

    monkeypatch.setattr(V, "resolve_diffusion_device_target", resolve)
    monkeypatch.setattr(
        V,
        "snapshot_device_memory",
        lambda _t: DeviceMemory("cuda", "cuda", "discrete_vram", 1024, size["gb"] * 1024),
    )
    fam = V._detect_load_family(FULL, FILE, None)
    ask = lambda ordinal: V._ltx23_prequant_serves_on_card(  # noqa: E731
        fam, "single_file", FILE, "fp8", memory_mode = None, gpu_ordinal = ordinal, checkpoint_repo = FULL
    )
    assert ask(1) and not ask(0) and not ask(None)


@pytest.mark.parametrize("broken", ["no reading", "no sizes"])
def test_an_unknown_size_refuses_nothing(monkeypatch, card, broken):
    card(24)
    if broken == "no reading":
        unread = DeviceMemory("cuda", "cuda", "discrete_vram", None, None)
        monkeypatch.setattr(V, "snapshot_device_memory", lambda _t: unread)
    else:
        monkeypatch.setattr(component_sizes, "video_components_gb", lambda *_a, **_k: None)
    _asks_for_fp8()
    assert "LTX-2.3-FP8.safetensors" in _plan(monkeypatch, FULL, "fp8")


def test_an_allowed_fallback_loads_16_bits_and_leaves_the_fp8_file_out(monkeypatch, card):
    card(24)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", "1")
    _asks_for_fp8()
    files = _plan(monkeypatch, FULL, "fp8")
    assert FILE in files and "LTX-2.3-FP8.safetensors" not in files


@pytest.mark.parametrize("mode", ["balanced", "low_vram"])
def test_offload_modes_keep_their_own_refusal(monkeypatch, card, mode):
    card(48)
    assert "LTX-2.3-FP8.safetensors" not in _plan(monkeypatch, FP8_REPO, memory_mode = mode)


@pytest.mark.parametrize("held, wanted", [(PARTS, 0), ((), 3), (PARTS[1:], 1)])
def test_a_local_file_plans_the_parts_it_lacks(monkeypatch, card, tmp_path, held, wanted):
    """They were fetched by the load without a word in the plan."""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    card(24)
    row = "model.diffusion_model.transformer_blocks.0.scale_shift_table"
    folder = tmp_path / "ltx-2.3-tune"
    folder.mkdir()
    save_file({row: torch.zeros(9, 2), **{n: torch.zeros(1) for n in held}}, str(folder / FILE))
    assert (
        len(_plan(monkeypatch, str(folder), family_override = "ltx-2") & set(EXTRA_FILES)) == wanted
    )
    # An LTX-2 file below a folder that says 2.3 takes its parts from the LTX-2 repository.
    save_file({row: torch.zeros(6, 2)}, str(folder / FILE))
    assert not _plan(monkeypatch, str(folder), family_override = "ltx-2") & set(EXTRA_FILES)


def test_a_full_checkpoint_needs_no_extras(monkeypatch, card):
    card(24)
    assert not _plan(monkeypatch, FULL) & set(EXTRA_FILES)


@pytest.mark.parametrize("names", [(DIT,), None], ids = ["video model only", "header not readable"])
def test_other_checkpoints_keep_their_extras(monkeypatch, card, names):
    card(24)
    assert set(EXTRA_FILES) <= _plan(monkeypatch, FULL, names = names)


def test_a_pick_without_a_file_name_still_gets_a_plan(monkeypatch, card):
    card(24)
    assert set(EXTRA_FILES) <= _plan(monkeypatch, FULL, file = None)


def test_only_the_missing_parts_are_fetched():
    needs = lambda *names: ltx2.ltx23_extras_files(FILE, names)  # noqa: E731
    text, video, audio = EXTRA_FILES
    assert needs(DIT, *PARTS) == ()
    assert needs(DIT) == EXTRA_FILES
    assert needs(DIT, *PARTS[1:]) == (text,)
    assert needs(DIT, PARTS[0], *PARTS[2:]) == (video,)
    # the load takes both audio parts from the extras when one is missing
    assert needs(DIT, *PARTS[:3]) == (audio,)
    # the connectors inside a video model file do not bring the projection
    assert text in needs(
        DIT, "model.diffusion_model.video_embeddings_connector.learnable_registers"
    )


@pytest.mark.parametrize("fp8", [False, True], ids = ["16 bits", "hosted fp8"])
@pytest.mark.parametrize("held", [PARTS, (), PARTS[1:], PARTS[:1], PARTS[:3]])
def test_the_plan_names_exactly_the_files_the_load_opens(monkeypatch, tmp_path, held, fp8):
    """The real assembly on a file with these parts; only building the modules from their weights is left out."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from core.inference.ltx2_import_compat import ensure_ltx2_pipelines_importable

    assert ensure_ltx2_pipelines_importable()
    from diffusers.pipelines.ltx2 import vocoder

    path = tmp_path / FILE
    save_file({n: torch.zeros(1) for n in (DIT, *held)}, str(path))
    part = tmp_path / "part.safetensors"
    save_file({n: torch.zeros(1) for n in PARTS}, str(part))
    opened = []

    def fetch(repo, name, *_a, **kw):
        assert repo == EXTRAS and kw["local_files_only"] is True
        opened.append(name)
        return str(part)

    class Module:
        def __init__(self, **_kw):
            pass

        @classmethod
        def from_config(cls, *_a, **_k):
            return cls()

        from_pretrained = from_config

        @classmethod
        def load_config(cls, *_a, **_k):
            names = ("scheduler", "tokenizer", "text_encoder")
            return dict.fromkeys(names, ("diffusers", "_Ltx23Part"))

        def load_state_dict(self, *_a, **_k):
            pass

        def to(self, *_a):
            return self

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    monkeypatch.setattr(ltx2, "_build_from_config", lambda *_a, **_k: Module())
    monkeypatch.setattr(ltx2, "load_ltx23_transformer", lambda *_a, **_k: Module())
    monkeypatch.setattr(vocoder, "LTX2VocoderWithBWE", Module)
    monkeypatch.setattr(diffusers, "LTX2Pipeline", Module, raising = False)
    monkeypatch.setattr(diffusers, "_Ltx23Part", Module, raising = False)
    ltx2.load_ltx23_pipeline(
        path,
        base_repo = "Lightricks/LTX-2",
        torch_dtype = torch.bfloat16,
        is_gguf = False,
        local_files_only = True,
        transformer_override = Module() if fp8 else None,
    )
    assert ltx2.ltx23_extras_files(path) == tuple(opened)
    assert ltx2.ltx23_extras_files(FILE, (DIT, *held)) == tuple(opened)


def test_a_full_checkpoint_on_the_disk_counts_as_complete(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from core.inference import diffusion_families, media_auto_switch as mas, media_locality

    monkeypatch.setattr(ltx2, "is_ltx23_checkpoint", lambda _path: True)
    monkeypatch.setattr(diffusion_families, "cache_holds_files", lambda _repo, _files: False)
    pick = mas.MediaModelPick(FULL, str(tmp_path), FILE, "single_file")
    save_file({n: torch.zeros(1) for n in (DIT, *PARTS)}, str(tmp_path / FILE))
    assert media_locality.hidden_ltx23_extras(mas.VIDEO, pick) is False
    save_file({DIT: torch.zeros(1)}, str(tmp_path / FILE))
    assert media_locality.hidden_ltx23_extras(mas.VIDEO, pick) is True
