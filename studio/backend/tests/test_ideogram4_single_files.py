# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4 from .safetensors or GGUF files: its second (unconditional) model, tiny real loads and pictures."""

import json
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.diffusion as d
import test_ideogram46_single_files as shared
from core.inference import diffusion_families as fams
from core.inference import diffusion_hub_evidence as evidence
from core.inference import diffusion_ideogram4 as ide

GB = 1000**3
# Names and sizes of published repositories.
PACKED = {
    f"diffusion_models/ideogram4_{part}{kind}.safetensors": int(size * GB)
    for part in ("", "unconditional_")
    for kind, size in (("fp8_scaled", 9.28), ("int8_convrot", 9.58), ("nvfp4_mixed", 5.49))
}
GGUFS = {
    "ideogram4-Q4_K.gguf": 5.8,
    "ideogram4-Q6_K.gguf": 8.04,
    "ideogram4-Q8_0.gguf": 10.14,
    "ideogram4_unconditional-Q2_K.gguf": 3.61,
    "ideogram4_unconditional-Q8_0.gguf": 10.14,
    "ideogram4_unconditional-iQ4_NL.gguf": 5.8,
    "ideogram4_unconditional_bf16.safetensors": 18.56,
}


@pytest.mark.parametrize(
    "picked, files, second",
    [
        *(
            (name, PACKED, name.replace("ideogram4_", "ideogram4_unconditional_"))
            for name in PACKED
            if "unconditional" not in name
        ),
        ("ideogram4-Q8_0.gguf", GGUFS, "ideogram4_unconditional-Q8_0.gguf"),
        ("ideogram4-Q4_K.gguf", GGUFS, "ideogram4_unconditional-iQ4_NL.gguf"),
        ("ideogram4-Q6_K.gguf", GGUFS, "ideogram4_unconditional-Q8_0.gguf"),
        (
            "Ideogram4_Transformer_fp8.safetensors",
            {
                "Ideogram4_Unconditional_Transformer_fp8.safetensors": 9,
                "Ideogram4_6_bf16.safetensors": 9,
            },
            "Ideogram4_Unconditional_Transformer_fp8.safetensors",
        ),
        ("ideogram4-Q4_0.gguf", {"ideogram4_uncond-Q4_0.gguf": 5}, "ideogram4_uncond-Q4_0.gguf"),
        (
            "diffusion/cond/ideogram4-Q5_0.gguf",
            {"diffusion/uncond/ideogram4_unconditional_Q5_0.gguf": 6},
            "diffusion/uncond/ideogram4_unconditional_Q5_0.gguf",
        ),
        ("Ideogram4-fast_bf16.safetensors", {"Ideogram4-fast_int8.safetensors": 9}, None),
        ("ideogram4_bf16.safetensors", {"ideogram4_unconditional_fp8.safetensors": 9}, None),
    ],
)
def test_the_second_file_is_the_one_of_the_same_kind(picked, files, second):
    assert ide.unconditional_file_for(picked, {picked: 5.8, **files}) == second


def test_the_defaults_are_those_of_4_whatever_the_file_is_called(tmp_path):
    fam = fams.detect_family("", override = "ideogram-4")
    for name in ("model.safetensors", "ideogram4-Q4_0.gguf", "ideogram_4.6_mine.safetensors"):
        found = d._generation_defaults_for(str(tmp_path), name, fam.base_repo, family = fam)
        assert (found["steps"], found["guidance"]) == (20, 7.0)


def test_a_second_file_is_not_offered_and_says_which_one_to_pick(monkeypatch, tmp_path):
    from hub.services.models import catalog_classification as cc
    from hub.utils.comfy_models import _offer_loose_checkpoint

    path = shared._header_file(tmp_path / "ideogram4_unconditional_fp8_scaled.safetensors", "4")
    assert not _offer_loose_checkpoint(path)
    gguf = shared._header_file(tmp_path / "ideogram4_uncond-Q4_0.gguf", "4")
    assert cc._ideogram_gguf_task(gguf) == cc._UNSUPPORTED_DIFFUSION_TASK
    info = shared.dc.classify_tensors(shared._header_shapes("4"))
    monkeypatch.setattr(evidence, "_HEADER_VERDICTS", {})
    monkeypatch.setattr(evidence, "_read_hub_header", lambda *a, **k: info)
    assert not evidence.hub_checkpoint_loads_as_sdxl("someone/Ideogram-4", path.name, None)
    from core.inference.llama_cpp import LlamaCppBackend

    assert not LlamaCppBackend._ambiguous_image_arch_is_pickable(str(gguf), "someone/Ideogram-4")
    for name in (path.name, gguf.name):
        fam = d.DiffusionBackend().validate_load_request(str(tmp_path), gguf_filename = name)
        said = d._single_file_refusal(fam, str(tmp_path), name, None)
        assert name in said and "Pick the file without 'unconditional' in its name" in said


@pytest.mark.parametrize(
    "repo, picked, second, total",
    [
        ("someone/packed", "diffusion_models/ideogram4_fp8_scaled.safetensors", 9.28, 27.5),
        ("someone/ggufs", "ideogram4-Q4_K.gguf", 5.8, 20.6),
        ("someone/alone", "ideogram4-Q4_K.gguf", None, 24.1),
    ],
)
@pytest.mark.parametrize("version", ["4", "4.6", None])
def test_the_download_counts_both_models_and_names_the_second(
    monkeypatch, tmp_path, repo, picked, second, total, version
):
    read = lambda _repo, name, *a, **k: (  # noqa: E731
        f"ideogram-{version}" if ide.is_unconditional_file(name) and version else "ideogram-4"
    )
    if version is None:
        read = lambda *a, **k: (_ for _ in ()).throw(OSError("offline"))  # noqa: E731
    monkeypatch.setattr(evidence, "read_hub_checkpoint_family", read)
    monkeypatch.setattr(evidence, "read_hub_gguf_family", read)
    monkeypatch.setattr(evidence, "_HEADER_VERDICTS", {})
    monkeypatch.setattr(d, "hub_cache_dir", lambda: str(tmp_path))
    weights = "diffusion_pytorch_model.safetensors"
    repos = {
        "unsloth/ideogram-4-fp8": {
            "model_index.json": 500,
            "ideogram-4-text_encoder-FP8.safetensors": 9 * GB,
            "text_encoder/model.safetensors": int(8.78 * GB),
            "tokenizer/tokenizer.json": 11_000_000,
            "transformer/config.json": 400,
            f"transformer/{weights}": int(9.29 * GB),
            "unconditional_transformer/config.json": 400,
            f"unconditional_transformer/{weights}": int(9.29 * GB),
            f"vae/{weights}": 168_000_000,
        },
        "someone/packed": PACKED,
        "someone/ggufs": {name: int(size * GB) for name, size in GGUFS.items()},
        "someone/alone": {"ideogram4-Q4_K.gguf": int(5.8 * GB)},
    }
    repos["ideogram-ai/ideogram-4-fp8"] = repos["unsloth/ideogram-4-fp8"]

    class _Hub:
        def model_info(self, repo_id, **_k):
            files = [types.SimpleNamespace(rfilename = n, size = s) for n, s in repos[repo_id].items()]
            return types.SimpleNamespace(siblings = files, sha = "abc", gated = False, cardData = {})

    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Hub())
    monkeypatch.setattr(d, "_remember_companion_base", lambda *a: None)
    monkeypatch.setattr(d, "_assert_base_repo_accessible", lambda *a, **k: None)
    plan = d.DiffusionBackend().download_plan(
        repo, gguf_filename = picked, family_override = "ideogram-4", allow_device_probe = False
    )
    files = {name for entry in plan["entries"] for name in entry["files"]}
    name = ide.unconditional_file_for(picked, repos[repo])
    assert (name in files) is (second is not None)
    assert (f"unconditional_transformer/{weights}" in files) is (second is None)
    assert "unconditional_transformer/config.json" in files
    assert (
        f"transformer/{weights}" not in files
        and "ideogram-4-text_encoder-FP8.safetensors" not in files
    )
    # The model card shows the picked file plus the rest of required_bytes.
    assert plan["checkpoint_bytes"] == repos[repo][picked]
    assert plan["required_bytes"] == plan["total_bytes"]
    assert plan["total_bytes"] / GB == pytest.approx(total, abs = 0.1)
    if version == "4.6" and name:
        assert f"{Path(name).name} is not a file of Ideogram 4" in plan["incompatible_reason"]
        # The load asks the same question after the file list and before the first download.
        backend, fetched = d.DiffusionBackend(), []
        monkeypatch.setattr(backend, "_prefetch_files", lambda *a, **k: fetched.append(a))
        monkeypatch.setattr(d, "assert_pick_is_not_speech", lambda *a, **k: None)
        monkeypatch.setattr(d.hub_reachability, "offline_mode", lambda: False)
        backend.begin_load(repo, gguf_filename = picked, family_override = "ideogram-4")
        for _ in range(400):
            progress = backend.load_progress()
            if progress["phase"] == "error":
                break
            time.sleep(0.05)
        assert "is not a file of Ideogram 4" in progress["error"] and not fetched
    else:
        assert plan["incompatible_reason"] is None
        assert (Path(name).name if name else "the one of") in plan["memory_notice"]


torch = pytest.importorskip("torch")


def _leftover_marks(state: dict) -> dict:
    """16-bit weights that still carry the marks of an fp8 file, as one published pair does."""
    out = dict(state)
    for key, value in state.items():
        if shared._in_block(key, value):
            out[key + "_scale"] = torch.ones(())
            out[key.removesuffix("weight") + "comfy_quant"] = shared._mark(format = "float8_e4m3fn")
    return out


@pytest.fixture(scope = "module")
def tiny(tmp_path_factory):
    """(base without DiT weights, one-file models, whole model); the two models have different weights."""
    import diffusers
    from safetensors.torch import save_file
    from test_diffusion_ideogram4_6 import (
        _TINY,
        _require_diffusers,
        _require_qwen3_vl,
        _tiny_pipeline,
        _vendored,
    )

    _require_diffusers()
    _require_qwen3_vl()
    tmod, pmod = _vendored()
    root = tmp_path_factory.mktemp("ideogram4")
    pipe = _tiny_pipeline(pmod, tmod)
    pipe.tokenizer.chat_template = "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'][0]['text'] }} <|im_end|> {% endfor %}"
    index = {
        "_class_name": "Ideogram4Pipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3VLModel"],
        "tokenizer": ["transformers", "AutoTokenizer"],
        "transformer": ["diffusers", "Ideogram4Transformer2DModel"],
        "unconditional_transformer": ["diffusers", "Ideogram4Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }
    for folder in ("whole", "base"):
        for part in ("text_encoder", "tokenizer", "vae", "scheduler"):
            getattr(pipe, part).save_pretrained(str(root / folder / part))
        (root / folder / "model_index.json").write_text(json.dumps(index))
    config = {k: v for k, v in _TINY.items() if k != "ref_in_channels"}
    for number, part in enumerate(("transformer", "unconditional_transformer")):
        torch.manual_seed(number)
        dit = diffusers.Ideogram4Transformer2DModel(**config)
        with torch.no_grad():
            for param in dit.parameters():
                if param.ndim == 2:
                    param.normal_(std = 0.05)
        dit.to(torch.bfloat16)
        dit.save_pretrained(str(root / "whole" / part))
        dit.save_config(str(root / "base" / part))
        state = {k: v for k, v in dit.state_dict().items() if not k.endswith("inv_freq")}
        word = "_unconditional" if number else ""
        for kind, parts, pack in (
            ("bf16", shared.FUSED, dict),
            ("split", shared.SPLIT, dict),
            ("marked", shared.FUSED, _leftover_marks),
            ("int8", shared.FUSED, shared._int8_convrot),
            ("fp8_scaled", shared.FUSED, shared._fp8_scaled),
        ):
            folder = root / "files" / kind
            folder.mkdir(parents = True, exist_ok = True)
            layout = shared._published_layout(state, parts)
            save_file(pack(layout), str(folder / f"ideogram4{word}_{kind}.safetensors"))
    return root


def _draw(folder, **load):
    import numpy as np

    backend = d.DiffusionBackend()
    backend.validate_load_request(str(folder), **load)
    backend.load_pipeline(str(folder), **load)
    try:
        pipe, status = backend._state.pipe, backend.status()
        for dit in (pipe.transformer, pipe.unconditional_transformer):
            # The checkpoint was trained with the bf16-rounded table.
            exact = type(dit).from_config(dit.config).rotary_emb.inv_freq
            assert torch.equal(
                dit.rotary_emb.inv_freq.cpu().float(), exact.to(torch.bfloat16).float()
            )
        out = backend.generate(
            prompt = "a red cube", width = 256, height = 256, steps = 3, guidance = 4.0, seed = 0
        )
        return np.asarray(out["images"][0]).astype(int), status["family"]
    finally:
        backend.unload()


@pytest.fixture(scope = "module")
def reference(tiny):
    return _draw(tiny / "whole", family_override = "ideogram-4")[0]


@pytest.mark.parametrize(
    "kind, most",
    [
        ("bf16", 0),
        ("split", 0),
        ("marked", 0),
        ("int8", 4),
        ("fp8_scaled", 8),
        ("Q8_0", 4),
        ("Q4_0", 16),
    ],
)
def test_two_files_draw_like_the_whole_model(tiny, reference, kind, most):
    import numpy as np

    folder, suffix = tiny / "files" / kind, ".safetensors"
    if kind.startswith("Q"):
        from safetensors.torch import load_file

        folder.mkdir(exist_ok = True)
        suffix = ".gguf"
        for word in ("", "_unconditional"):
            state = load_file(str(tiny / "files" / "bf16" / f"ideogram4{word}_bf16.safetensors"))
            shared._write_gguf(folder / f"ideogram4{word}_{kind}.gguf", state, kind)
    drawn, family = _draw(
        folder, gguf_filename = f"ideogram4_{kind}{suffix}", base_repo = str(tiny / "base")
    )
    off = np.abs(drawn - reference).mean()
    assert family == "ideogram-4" and np.abs(reference - 128).mean() > 1
    assert off == 0 if most == 0 else 0 < off < most


def test_without_a_second_file_the_one_of_the_repository_is_used(tiny, reference, tmp_path):
    import shutil

    import numpy as np

    name = "ideogram4_bf16.safetensors"
    shutil.copy(tiny / "files" / "bf16" / name, tmp_path / name)
    drawn, _family = _draw(tmp_path, gguf_filename = name, base_repo = str(tiny / "whole"))
    assert np.array_equal(drawn, reference)


def test_a_second_file_of_4_6_or_of_another_kind_is_refused(tiny, tmp_path):
    import shutil

    name, second = "ideogram4_x.safetensors", tmp_path / "ideogram4_unconditional_x.safetensors"
    shutil.copy(tiny / "files" / "bf16" / "ideogram4_bf16.safetensors", tmp_path / name)
    load = dict(gguf_filename = name, base_repo = str(tiny / "base"))
    shared._header_file(second, "4.6")
    with pytest.raises(Exception, match = "not a file of Ideogram 4"):
        d.DiffusionBackend().load_pipeline(str(tmp_path), **load)
    shutil.copy(tiny / "files" / "int8" / "ideogram4_unconditional_int8.safetensors", second)
    with pytest.raises(Exception, match = "stored in different ways"):
        d.DiffusionBackend().load_pipeline(str(tmp_path), **load)


@pytest.mark.parametrize("word", ["", "_unconditional"])
@pytest.mark.parametrize("kind", ["bf16", "int8", "fp8_scaled", "Q8_0"])
@pytest.mark.parametrize(
    "damage, message",
    [
        ("rows", "does not split into q, k and v|for 191 rows"),
        ("width", "shape|in_features 32"),
        ("missing", "layers of the model are not in it|missing"),
    ],
)
def test_either_file_with_wrong_layers_is_refused_in_words(
    tiny, tmp_path, word, kind, damage, message
):
    import shutil

    from safetensors.torch import load_file, save_file

    source = tiny / "files" / ("bf16" if kind == "Q8_0" else kind)
    suffix = ".gguf" if kind == "Q8_0" else ".safetensors"
    for part in ("", "_unconditional"):
        (path,) = source.glob(f"ideogram4{part}_[bif]*.safetensors")
        out = tmp_path / f"ideogram4{part}_x{suffix}"
        if part != word and kind != "Q8_0":
            shutil.copy(path, out)
            continue
        state, key = load_file(str(path)), "layers.0.attention.qkv.weight"
        if part == word and damage == "missing":
            state = {k: v for k, v in state.items() if not k.startswith("layers.0.attention.qkv.")}
        elif part == word:
            value = state[key]
            state[key] = (value[:-1] if damage == "rows" else value[:, :-32]).contiguous().clone()
        if kind == "Q8_0":
            shared._write_gguf(out, state, kind)
        else:
            save_file(state, str(out))
    backend = d.DiffusionBackend()
    with pytest.raises(ValueError, match = message):
        backend.load_pipeline(
            str(tmp_path), gguf_filename = f"ideogram4_x{suffix}", base_repo = str(tiny / "base")
        )
    assert not backend.status()["loaded"]


def test_the_memory_plan_counts_both_models(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    backend = d.DiffusionBackend()
    fam = fams.detect_family("", override = "ideogram-4")
    target = types.SimpleNamespace(device = "cpu", backend = "cpu", dtype = torch.bfloat16)
    seen = []
    monkeypatch.setattr(
        d, "plan_diffusion_memory", lambda **k: seen.append(k) or (_ for _ in ()).throw(KeyError)
    )
    base = tmp_path / "base"
    shared._header_file(
        base / "unconditional_transformer" / "diffusion_pytorch_model.safetensors", "4"
    )
    first = shared._header_file(tmp_path / "files" / "ideogram4_bf16.safetensors", "4")
    mib = first.stat().st_size >> 20

    def planned() -> tuple:
        with pytest.raises(KeyError):
            backend._plan_memory(
                target, str(first), str(base), fam, None, False, kind = "single_file"
            )
        return seen[-1]["model_dense_mib"], seen[-1]["companion_dense_mib"]

    model, companion = planned()
    assert model == pytest.approx(2 * mib, abs = 4) and not companion
    # Its encoder is stored as fp8 and widened at load: 16.3 GB, whatever the file's size.
    encoder = base / "text_encoder" / "model.safetensors"
    encoder.parent.mkdir()
    save_file(
        {"a.weight": torch.zeros(1024, 2048, dtype = torch.uint8), "a.weight_scale": torch.ones(1)},
        encoder,
    )
    _model, companion = planned()
    assert companion == pytest.approx(16.3e9 / 1024**2, abs = 4)
    encoder.unlink()
    shared._header_file(first.with_name("ideogram4_unconditional_bf16.safetensors"), "4")
    model, companion = planned()
    assert model == pytest.approx(2 * mib, abs = 4) and not companion
