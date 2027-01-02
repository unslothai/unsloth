# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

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
    fallback_uncond = tmp_path / "ideogram4_uncond-Q4_0_noheader.gguf"
    fallback_uncond.write_bytes(b"GGUF" + b"\x00" * 64)
    assert not _offer_loose_checkpoint(fallback_uncond)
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
    assert plan["checkpoint_bytes"] == repos[repo][picked]
    assert plan["required_bytes"] == plan["total_bytes"]
    assert plan["total_bytes"] / GB == pytest.approx(total, abs = 0.1)
    if version == "4.6" and name:
        assert f"{Path(name).name} is not a file of Ideogram 4" in plan["incompatible_reason"]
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
    out = dict(state)
    for key, value in state.items():
        if shared._in_block(key, value):
            out[key + "_scale"] = torch.ones(())
            out[key.removesuffix("weight") + "comfy_quant"] = shared._mark(format = "float8_e4m3fn")
    return out


@pytest.fixture(scope = "module")
def tiny(tmp_path_factory):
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


def test_unconditional_file_for_guards_self_and_prefers_same_folder(tmp_path):
    assert (
        ide.unconditional_file_for(
            "diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors", PACKED
        )
        is None
    )
    nested = {
        "a/ideogram4_unconditional_fp8.safetensors": 9,
        "b/ideogram4_fp8.safetensors": 9,
        "b/ideogram4_unconditional_fp8.safetensors": 9,
    }
    assert (
        ide.unconditional_file_for("b/ideogram4_fp8.safetensors", nested)
        == "b/ideogram4_unconditional_fp8.safetensors"
    )
    gguf_tie = {
        "a/ideogram4_unconditional-Q4_0.gguf": 5,
        "b/ideogram4-Q4_K.gguf": 5,
        "b/ideogram4_unconditional-iQ4_NL.gguf": 5,
    }
    assert (
        ide.unconditional_file_for("b/ideogram4-Q4_K.gguf", gguf_tie)
        == "b/ideogram4_unconditional-iQ4_NL.gguf"
    )
    cond = tmp_path / "diffusion" / "cond" / "ideogram4-Q5_0.gguf"
    uncond = tmp_path / "diffusion" / "uncond" / "ideogram4_unconditional_Q5_0.gguf"
    cond.parent.mkdir(parents = True)
    uncond.parent.mkdir(parents = True)
    cond.write_bytes(b"123456")
    uncond.write_bytes(b"123456")
    assert ide.unconditional_path_for(cond) is None
    assert (
        Path(ide.unconditional_path_for(cond, root_dir = tmp_path) or "").resolve()
        == uncond.resolve()
    )

    wrong_sibling = cond.parent / "ideogram4_unconditional-Q8_0.gguf"
    wrong_sibling.write_bytes(b"x" * 100)
    assert (
        Path(ide.unconditional_path_for(cond, root_dir = tmp_path) or "").resolve()
        == uncond.resolve()
    )
    uncond.unlink()
    closer_root = uncond.parent / "ideogram4_unconditional-iQ4_NL.gguf"
    closer_root.write_bytes(b"y" * 6)
    assert (
        Path(ide.unconditional_path_for(cond, root_dir = tmp_path) or "").resolve()
        == closer_root.resolve()
    )
    assert ide.unconditional_path_for(wrong_sibling, root_dir = tmp_path) is None


def test_gguf_listing_plan_and_dependency_key_for_ideogram4(monkeypatch, tmp_path):
    from hub.services.models import gguf_variants as gv
    from hub.utils import gguf as gguf_utils
    from hub.utils import gguf_plan

    siblings = [
        types.SimpleNamespace(rfilename = name, size = int(size * GB)) for name, size in GGUFS.items()
    ]
    monkeypatch.setattr(
        gguf_utils,
        "_hub_model_info",
        lambda *_a, **_k: types.SimpleNamespace(siblings = siblings),
    )
    variants, _has_vision, _ = gguf_utils.list_gguf_variants("stduhpf/ideogram-4-gguf")
    listed = {v.filename for v in variants}
    assert listed == {"ideogram4-Q4_K.gguf", "ideogram4-Q6_K.gguf", "ideogram4-Q8_0.gguf"}
    assert all(not ide.is_unconditional_file(name) for name in listed)

    plans = gguf_plan.build_gguf_variant_plans(siblings, repo_id = "stduhpf/ideogram-4-gguf")
    assert set(plans) == {"q4_k", "q6_k", "q8_0"}
    assert plans["q8_0"].main_filenames == frozenset({"ideogram4-Q8_0.gguf"})

    assert (
        gguf_utils.pick_best_gguf(["ideogram4_unconditional-Q8_0.gguf", "ideogram4-Q4_K.gguf"])
        == "ideogram4-Q4_K.gguf"
    )

    k4 = gv._variant_dependency_key("stduhpf/ideogram-4-gguf", "ideogram4-Q4_K.gguf")
    k8 = gv._variant_dependency_key("stduhpf/ideogram-4-gguf", "ideogram4-Q8_0.gguf")
    assert k4 and k8 and k4 != k8

    folder = tmp_path / "ideogram4-local"
    folder.mkdir()
    shared._header_file(folder / "ideogram4-Q4_K.gguf", "4")
    shared._header_file(folder / "ideogram4_unconditional-Q4_K.gguf", "4")
    local_variants, _ = gguf_utils.list_local_gguf_variants(str(folder))
    assert [v.filename for v in local_variants] == ["ideogram4-Q4_K.gguf"]

    other = tmp_path / "other-family"
    other.mkdir()
    (other / "flux1-dev-uncond-Q4_K.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
    other_variants, _ = gguf_utils.list_local_gguf_variants(str(other))
    assert [v.filename for v in other_variants] == ["flux1-dev-uncond-Q4_K.gguf"]


def test_predownload_refuses_bad_second_file_with_zero_extra_hub_requests(monkeypatch, tmp_path):
    from core.inference import diffusion_compat as compat
    from huggingface_hub.errors import SafetensorsParsingError

    base_shapes = shared._header_shapes("4")
    plain_tensors = {
        k: types.SimpleNamespace(dtype = "BF16", shape = list(v)) for k, v in base_shapes.items()
    }
    marked_tensors = {
        **plain_tensors,
        "layers.0.attention.qkv.weight_scale": types.SimpleNamespace(dtype = "F32", shape = [1]),
        "layers.0.attention.qkv.comfy_quant": types.SimpleNamespace(dtype = "U8", shape = [16]),
    }
    quant_tensors = {
        **marked_tensors,
        "layers.0.attention.qkv.weight": types.SimpleNamespace(
            dtype = "F8_E4M3", shape = list(base_shapes["layers.0.attention.qkv.weight"])
        ),
    }
    foreign_tensors = {
        **plain_tensors,
        "layers.0.attention.qkv.weight.absmax": types.SimpleNamespace(dtype = "F32", shape = [1]),
        "layers.0.attention.qkv.weight.quant_state.bitsandbytes__nf4": types.SimpleNamespace(
            dtype = "U8", shape = [16]
        ),
    }
    flux_tensors = {
        "double_blocks.0.img_attn.qkv.weight": types.SimpleNamespace(
            dtype = "BF16", shape = [9216, 3072]
        ),
        "img_in.weight": types.SimpleNamespace(dtype = "BF16", shape = [3072, 64]),
        "txt_in.weight": types.SimpleNamespace(dtype = "BF16", shape = [3072, 4096]),
    }
    first_name = "diffusion_models/ideogram4_fp8_scaled.safetensors"
    second_name = "diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors"
    fam = fams.detect_family("", override = "ideogram-4")

    def run_hub_case(first_spec, second_spec):
        calls = []

        class _Hub:
            def parse_safetensors_file_metadata(self, repo_id, filename, **_k):
                calls.append(filename)
                spec = first_spec if filename == first_name else second_spec
                if isinstance(spec, Exception):
                    raise spec
                return types.SimpleNamespace(tensors = spec, metadata = {})

        monkeypatch.setattr(evidence, "_HEADER_VERDICTS", {})
        monkeypatch.setattr(compat, "_SAFETENSORS_HEADER_CACHE", {})
        monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Hub())
        evidence.prefetch_for_pick("someone/packed", first_name, "ideogram-4", None)
        assert d._single_file_refusal(fam, "someone/packed", first_name, None) is None
        reason = d._second_file_refusal(fam, "someone/packed", first_name, second_name, None)
        return reason, calls

    reason, calls = run_hub_case(quant_tensors, plain_tensors)
    assert reason and "stored in different ways" in reason
    assert calls == [first_name, second_name]

    reason, calls = run_hub_case(quant_tensors, quant_tensors)
    assert reason is None and calls == [first_name, second_name]

    reason, calls = run_hub_case(marked_tensors, plain_tensors)
    assert reason is None and calls == [first_name, second_name]

    reason, calls = run_hub_case(marked_tensors, quant_tensors)
    assert reason and "stored in different ways" in reason
    assert calls == [first_name, second_name]

    reason, _ = run_hub_case(plain_tensors, foreign_tensors)
    assert reason is not None

    reason, _ = run_hub_case(plain_tensors, flux_tensors)
    assert reason and "not a file of Ideogram 4" in reason

    reason, _ = run_hub_case(plain_tensors, SafetensorsParsingError("bad header"))
    assert reason and "not a file of Ideogram 4" in reason

    reason, _ = run_hub_case(plain_tensors, OSError("network down"))
    assert reason is None

    from safetensors.torch import save_file

    plain_state = {k: torch.zeros(1, dtype = torch.bfloat16) for k in base_shapes}
    quant_state = {
        **plain_state,
        "layers.0.attention.qkv.weight": torch.zeros((4, 4), dtype = torch.float8_e4m3fn),
        "layers.0.attention.qkv.weight_scale": torch.ones(1),
        "layers.0.attention.qkv.comfy_quant": shared._mark(format = "float8_e4m3fn"),
    }
    save_file(plain_state, str(tmp_path / "ideogram4_x.safetensors"))
    save_file(quant_state, str(tmp_path / "ideogram4_unconditional_x.safetensors"))
    local_reason = d._second_file_refusal(fam, str(tmp_path), "ideogram4_x.safetensors", None, None)
    assert local_reason and "stored in different ways" in local_reason


def test_declared_gguf_bytes_and_ideogram46_uncond_invariance(monkeypatch, tmp_path):
    from hub.services.models import catalog_classification as cc

    fam4 = fams.detect_family("", override = "ideogram-4")
    paired = [
        ("ideogram4-Q4_K.gguf", int(5.8 * GB)),
        ("ideogram4_unconditional-iQ4_NL.gguf", int(5.8 * GB)),
        ("text_encoder/model.safetensors", int(8.78 * GB)),
        ("vae/diffusion_pytorch_model.safetensors", int(0.17 * GB)),
    ]
    res_paired, comp_paired = d.DiffusionBackend._declared_gguf_bytes(
        fam4, fam4.base_repo, "ideogram4-Q4_K.gguf", paired, 0
    )
    assert res_paired / GB == pytest.approx(11.6 * 1.05 + 16.5, abs = 0.2)
    assert comp_paired / GB == pytest.approx(16.5, abs = 0.2)

    solo = [
        ("ideogram4-Q4_K.gguf", int(5.8 * GB)),
        ("unconditional_transformer/diffusion_pytorch_model.safetensors", int(9.29 * GB)),
        ("text_encoder/model.safetensors", int(8.78 * GB)),
        ("vae/diffusion_pytorch_model.safetensors", int(0.17 * GB)),
    ]
    res_solo, _ = d.DiffusionBackend._declared_gguf_bytes(
        fam4, fam4.base_repo, "ideogram4-Q4_K.gguf", solo, 0
    )
    assert res_solo / GB == pytest.approx(5.8 * 1.05 + 9.29 + 16.5, abs = 0.2)

    g46 = shared._header_file(tmp_path / "ideogram4_6_uncond-Q4_0.gguf", "4.6")
    assert cc._ideogram_gguf_task(g46) == "text-to-image"
    info46 = shared.dc.classify_tensors(shared._header_shapes("4.6"))
    monkeypatch.setattr(evidence, "_HEADER_VERDICTS", {})
    monkeypatch.setattr(evidence, "_read_hub_header", lambda *a, **k: info46)
    assert evidence.hub_checkpoint_loads_as_sdxl(
        "someone/Ideogram-4.6", "ideogram4_6_uncond.safetensors", None
    )


def test_ideogram4_second_scan_forwards_plain_fp8(tmp_path):
    from core.inference import diffusion_comfy_quant as cq
    from safetensors.torch import save_file

    shapes = shared._header_shapes("4")
    state = {
        k: torch.zeros((4, 4) if k.endswith(".weight") else (4,), dtype = torch.float8_e4m3fn)
        for k in shapes
    }
    p1 = tmp_path / "ideogram4_fp8.safetensors"
    p2 = tmp_path / "ideogram4_unconditional_fp8.safetensors"
    save_file(state, str(p1))
    save_file(state, str(p2))
    first_scan = cq.refuse_comfy_quant(str(p1), plain_fp8 = True)
    assert first_scan is not None and first_scan.plain_fp8
    second_scan = d.DiffusionBackend._ideogram4_second_scan(str(p2), first_scan, "single_file")
    assert second_scan is not None and second_scan.plain_fp8


def test_second_file_pinned_in_load_and_memory_plan(tiny, reference, tmp_path, monkeypatch):
    import numpy as np
    import shutil

    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"
    dir_a.mkdir()
    dir_b.mkdir()
    first = dir_a / "ideogram4_bf16.safetensors"
    second = dir_b / "ideogram4_unconditional_bf16.safetensors"
    shutil.copy(tiny / "files" / "bf16" / first.name, first)
    shutil.copy(tiny / "files" / "bf16" / second.name, second)
    backend = d.DiffusionBackend()
    monkeypatch.setattr(
        backend,
        "_resolve_gguf_path",
        lambda _r, name, *_a, **_k: str(first if name == first.name else second),
    )
    backend.load_pipeline(
        "someone/split-cache",
        gguf_filename = first.name,
        base_repo = str(tiny / "base"),
        family_override = "ideogram-4",
        local_files_only = True,
        _second_file = second.name,
    )
    try:
        out = backend.generate(
            prompt = "a red cube", width = 256, height = 256, steps = 3, guidance = 4.0, seed = 0
        )
        assert np.array_equal(np.asarray(out["images"][0]).astype(int), reference)
    finally:
        backend.unload()


@pytest.mark.parametrize("marked_first", [True, False])
def test_marked_bf16_pairs_with_clean_bf16_and_refuses_quantized(
    tiny, reference, tmp_path, marked_first
):
    import numpy as np
    import shutil
    from core.inference import diffusion_comfy_quant as cq

    fam4 = fams.detect_family("", override = "ideogram-4")
    pair_dir = tmp_path / ("marked_first" if marked_first else "clean_first")
    pair_dir.mkdir()
    first = pair_dir / "ideogram4_pair.safetensors"
    second = pair_dir / "ideogram4_unconditional_pair.safetensors"
    src_first = (
        tiny
        / "files"
        / ("marked" if marked_first else "bf16")
        / ("ideogram4_marked.safetensors" if marked_first else "ideogram4_bf16.safetensors")
    )
    src_second = (
        tiny
        / "files"
        / ("bf16" if marked_first else "marked")
        / (
            "ideogram4_unconditional_bf16.safetensors"
            if marked_first
            else "ideogram4_unconditional_marked.safetensors"
        )
    )
    shutil.copy(src_first, first)
    shutil.copy(src_second, second)
    assert d._second_file_refusal(fam4, str(pair_dir), first.name, None, None) is None
    image, family = _draw(
        pair_dir,
        gguf_filename = first.name,
        base_repo = str(tiny / "base"),
        family_override = "ideogram-4",
    )
    assert family == "ideogram-4"
    assert np.array_equal(image, reference)

    mismatch_dir = tmp_path / ("marked_vs_fp8" if marked_first else "fp8_vs_marked")
    mismatch_dir.mkdir()
    m_first = mismatch_dir / "ideogram4_mix.safetensors"
    m_second = mismatch_dir / "ideogram4_unconditional_mix.safetensors"
    shutil.copy(
        tiny
        / "files"
        / ("marked" if marked_first else "fp8_scaled")
        / ("ideogram4_marked.safetensors" if marked_first else "ideogram4_fp8_scaled.safetensors"),
        m_first,
    )
    shutil.copy(
        tiny
        / "files"
        / ("fp8_scaled" if marked_first else "marked")
        / (
            "ideogram4_unconditional_fp8_scaled.safetensors"
            if marked_first
            else "ideogram4_unconditional_marked.safetensors"
        ),
        m_second,
    )
    refusal = d._second_file_refusal(fam4, str(mismatch_dir), m_first.name, None, None)
    assert refusal is not None and "different ways" in refusal
    first_scan = cq.refuse_comfy_quant(str(m_first), plain_fp8 = True)
    with pytest.raises(ValueError, match = "different ways"):
        d.DiffusionBackend._ideogram4_second_scan(
            str(m_second), first_scan, "single_file", plain_fp8 = True
        )


@pytest.mark.parametrize(
    "other",
    ["same", "different", "sibling", "separate", "wrong_revision", "wrong_family", "disabled"],
)
def test_delete_last_staged_gguf_removes_only_its_second_model(tiny, tmp_path, monkeypatch, other):
    import huggingface_hub
    from safetensors.torch import load_file

    from hub.services.models import companion_cleanup, deletion
    from hub.utils import download_manifest, state_dir

    monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "state")
    monkeypatch.setenv("UNSLOTH_IDEOGRAM4_DELETE_PAIR", "0" if other == "disabled" else "1")
    repo_id, commit = "someone/ideogram-4-gguf", "a" * 40
    root = tmp_path / "hub"
    snapshot = root / "models--someone--ideogram-4-gguf" / "snapshots" / commit
    snapshot.mkdir(parents = True)
    main = snapshot / "ideogram4-Q4_0.gguf"
    second = snapshot / (
        "ideogram4_unconditional-Q8_0.gguf"
        if other == "different"
        else "ideogram4_uncond-Q4_0.gguf"
    )
    for file, suffix in ((main, ""), (second, "_unconditional")):
        state = load_file(str(tiny / "files" / "bf16" / f"ideogram4{suffix}_bf16.safetensors"))
        shared._write_gguf(
            file, state, "Q8_0" if file == second and other == "different" else "Q4_0"
        )
    if other == "wrong_family":
        second.write_bytes(b"not a model")
    sibling = snapshot / "ideogram4-Q6_K.gguf"
    if other == "sibling":
        sibling.write_bytes(main.read_bytes())
    if other != "separate":
        assert download_manifest.write_manifest(
            "model",
            repo_id,
            "@diffusion" if other == "different" else "@hub-assets",
            [download_manifest.ExpectedFile(f.name, f.stat().st_size) for f in (main, second)],
            hub_cache = root,
            metadata_derived = True,
            commit_hash = "b" * 40 if other == "wrong_revision" else commit,
        )
    if other == "same":
        _, family = _draw(snapshot, gguf_filename = main.name, base_repo = str(tiny / "base"))
        assert family == "ideogram-4"

    repo = next(iter(huggingface_hub.scan_cache_dir(root).repos))
    paired = other in ("same", "different")
    scope = "@diffusion" if other == "different" else "@hub-assets"
    expected = main.stat().st_size + (second.stat().st_size if paired else 0)
    assert companion_cleanup._variant_bytes(repo, "Q4_0") == expected
    deletion._delete_gguf_variant_from_repos(repo_id, "Q4_0", [repo], None, root = root)
    assert not main.exists()
    assert second.exists() == (not paired)
    assert sibling.exists() == (other == "sibling")
    if other != "separate":
        assert (
            download_manifest.read_manifest("model", repo_id, scope, hub_cache = root) is None
        ) == paired


def test_ideogram4_pair_deletion_safety_and_manifest_cleanup(tmp_path, monkeypatch):
    import asyncio
    import hashlib
    import os

    import huggingface_hub
    from _sparse_file import extend_sparse
    from fastapi import HTTPException

    from hub.services.models import cache_inventory, companion_cleanup, deletion, downloads
    from hub.utils import (
        download_manifest,
        download_registry,
        hf_cache_state,
        inventory_scan,
        state_dir,
    )

    monkeypatch.setattr(state_dir, "cache_root", lambda: tmp_path / "state")
    monkeypatch.delenv("UNSLOTH_IDEOGRAM4_DELETE_PAIR", raising = False)

    def _can_symlink() -> bool:
        probe_target = tmp_path / ".symlink_target"
        probe_link = tmp_path / ".symlink_probe"
        probe_target.write_bytes(b"")
        try:
            os.symlink(probe_target, probe_link)
            return True
        except OSError:
            return False
        finally:
            probe_link.unlink(missing_ok = True)
            probe_target.unlink(missing_ok = True)

    symlinks_ok = _can_symlink()

    def _write_sparse_gguf(target: Path, pad: int = 0) -> int:
        target.parent.mkdir(parents = True, exist_ok = True)
        tmp_gguf = target.with_name(f".{target.name}.tmp.gguf")
        shared._header_file(tmp_gguf, "4")
        size = tmp_gguf.stat().st_size + pad
        if pad:
            with tmp_gguf.open("r+b") as fh:
                extend_sparse(fh, size)
        os.replace(tmp_gguf, target)
        return size

    def _seed_symlink_pair(
        hub_root: Path,
        repo_id: str = "someone/ideogram-4-gguf",
        commit: str = "a" * 40,
        main_rel: str = "ideogram4-Q4_0.gguf",
        second_rel: str = "ideogram4_uncond-Q4_0.gguf",
        scope: str = "@hub-assets",
        *,
        shared_second_with: str | None = None,
    ):
        repo_dir = hub_root / ("models--" + repo_id.replace("/", "--"))
        blobs_dir = repo_dir / "blobs"
        snapshot = repo_dir / "snapshots" / commit
        blobs_dir.mkdir(parents = True, exist_ok = True)
        snapshot.mkdir(parents = True, exist_ok = True)

        expected = []
        created = {}
        for rel, pad in ((main_rel, 0), (second_rel, 64)):
            sha = hashlib.sha256(f"{hub_root}:{repo_id}:{rel}".encode()).hexdigest()
            snap_file = snapshot / rel
            snap_file.parent.mkdir(parents = True, exist_ok = True)
            blob_link = blobs_dir / sha
            if symlinks_ok:
                if rel == second_rel and shared_second_with is not None:
                    shared_store = hub_root / "blobs" / sha[:2] / sha
                    size = _write_sparse_gguf(shared_store, pad = pad)
                    other_repo = hub_root / ("models--" + shared_second_with.replace("/", "--"))
                    other_blob = other_repo / "blobs" / sha
                    other_snap = other_repo / "snapshots" / commit / Path(second_rel).name
                    other_blob.parent.mkdir(parents = True, exist_ok = True)
                    other_snap.parent.mkdir(parents = True, exist_ok = True)
                    os.symlink(os.path.relpath(shared_store, blob_link.parent), blob_link)
                    os.symlink(os.path.relpath(shared_store, other_blob.parent), other_blob)
                    os.symlink(os.path.relpath(other_blob, other_snap.parent), other_snap)
                    refs_file = shared_store.with_name(f"{sha}.refs")
                    refs_file.write_text(
                        "\n".join(
                            [
                                blob_link.relative_to(hub_root).as_posix(),
                                other_blob.relative_to(hub_root).as_posix(),
                            ]
                        )
                        + "\n",
                        encoding = "utf-8",
                    )
                    created["shared_store"] = shared_store
                    created["other_snap"] = other_snap
                else:
                    size = _write_sparse_gguf(blob_link, pad = pad)
                os.symlink(os.path.relpath(blob_link, snap_file.parent), snap_file)
            else:
                size = _write_sparse_gguf(snap_file, pad = pad)
                blob_link = snap_file
            expected.append(download_manifest.ExpectedFile(rel, size, sha256 = sha))
            created[rel] = (snap_file, blob_link, size, sha)
        assert download_manifest.write_manifest(
            "model",
            repo_id,
            scope,
            expected,
            hub_cache = hub_root,
            metadata_derived = True,
            commit_hash = commit,
        )
        return repo_dir, snapshot, created

    def _scan_one(hub_root: Path, repo_id: str = "someone/ideogram-4-gguf"):
        return next(
            r for r in huggingface_hub.scan_cache_dir(hub_root).repos if r.repo_id == repo_id
        )

    hub1 = tmp_path / "hub1"
    _repo_dir1, snap1, files1 = _seed_symlink_pair(hub1)
    user_note = snap1 / "notes.txt"
    user_note.write_text("keep me", encoding = "utf-8")
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *_a, **_k: [hub1])
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda *_a, **_k: [hub1])
    cache_inventory.invalidate_hf_cache_scans()
    repo1 = _scan_one(hub1)
    assert companion_cleanup._remaining_main_gguf_variants(repo1, excluding = "Q4_0") == set()
    deletion._delete_gguf_variant_from_repos(
        "someone/ideogram-4-gguf", "Q4_0", [repo1], None, root = hub1
    )
    assert not files1["ideogram4-Q4_0.gguf"][0].exists()
    assert not files1["ideogram4_uncond-Q4_0.gguf"][0].exists()
    assert user_note.read_text(encoding = "utf-8") == "keep me"
    assert (
        download_manifest.read_manifest(
            "model", "someone/ideogram-4-gguf", "@hub-assets", hub_cache = hub1
        )
        is None
    )
    cache_inventory.invalidate_hf_cache_scans()
    assert cache_inventory._scan_cached_gguf() == []

    if symlinks_ok:
        hub2 = tmp_path / "hub2"
        _rd2, _sn2, files2 = _seed_symlink_pair(hub2, shared_second_with = "other/ideogram-4-gguf")
        repo2 = _scan_one(hub2)
        assert (
            companion_cleanup._variant_bytes(repo2, "Q4_0", freed = True)
            == files2["ideogram4-Q4_0.gguf"][2]
        )
        deletion._delete_gguf_variant_from_repos(
            "someone/ideogram-4-gguf", "Q4_0", [repo2], None, root = hub2
        )
        assert not files2["ideogram4-Q4_0.gguf"][0].exists()
        assert not files2["ideogram4_uncond-Q4_0.gguf"][0].exists()
        assert files2["shared_store"].exists()
        assert (
            files2["other_snap"].exists()
            and files2["other_snap"].stat().st_size == files2["ideogram4_uncond-Q4_0.gguf"][2]
        )

    hub3 = tmp_path / "hub3"
    snap3 = hub3 / "models--someone--ideogram-4-gguf" / "snapshots" / ("a" * 40)
    other3 = hub3 / "models--other--ideogram-4-gguf" / "snapshots" / ("a" * 40)
    snap3.mkdir(parents = True)
    other3.mkdir(parents = True)
    m3 = shared._header_file(snap3 / "ideogram4-Q4_0.gguf", "4")
    s3 = shared._header_file(snap3 / "ideogram4_uncond-Q4_0.gguf", "4")
    other_s3 = other3 / "ideogram4_uncond-Q4_0.gguf"
    os.link(s3, other_s3)
    download_manifest.write_manifest(
        "model",
        "someone/ideogram-4-gguf",
        "@hub-assets",
        [download_manifest.ExpectedFile(f.name, f.stat().st_size) for f in (m3, s3)],
        hub_cache = hub3,
        metadata_derived = True,
        commit_hash = "a" * 40,
    )
    repo3 = _scan_one(hub3)
    assert companion_cleanup._variant_bytes(repo3, "Q4_0", freed = True) == m3.stat().st_size
    deletion._delete_gguf_variant_from_repos(
        "someone/ideogram-4-gguf", "Q4_0", [repo3], None, root = hub3
    )
    assert not m3.exists() and not s3.exists()
    assert other_s3.exists() and other_s3.stat().st_nlink == 1

    for blocker in (
        "incomplete",
        "other_manifest",
        "repo_manifest",
        "cancel_marker",
        "same_cancel_marker",
        "corrupt_manifest",
    ):
        hub_b = tmp_path / f"hub_{blocker}"
        rd_b, _sn_b, files_b = _seed_symlink_pair(hub_b)
        if blocker == "incomplete":
            (rd_b / "blobs" / ("f" * 64 + ".incomplete")).write_bytes(b"part")
        elif blocker == "other_manifest":
            download_manifest.write_manifest(
                "model",
                "someone/ideogram-4-gguf",
                "@diffusion",
                [
                    download_manifest.ExpectedFile("ideogram4-Q6_K.gguf", 10),
                    download_manifest.ExpectedFile(
                        "ideogram4_uncond-Q4_0.gguf", files_b["ideogram4_uncond-Q4_0.gguf"][2]
                    ),
                ],
                hub_cache = hub_b,
                metadata_derived = True,
                commit_hash = "a" * 40,
            )
        elif blocker == "repo_manifest":
            download_manifest.write_manifest(
                "model",
                "someone/ideogram-4-gguf",
                None,
                [download_manifest.ExpectedFile("ideogram4-Q4_0.gguf", 10)],
                hub_cache = hub_b,
                metadata_derived = True,
                commit_hash = "a" * 40,
            )
        elif blocker in ("cancel_marker", "same_cancel_marker"):
            download_manifest.write_cancel_marker(
                "model",
                "someone/ideogram-4-gguf",
                "Q4_0" if blocker == "same_cancel_marker" else "Q6_K",
                "http",
                hub_cache = hub_b,
            )
        elif blocker == "corrupt_manifest":
            bad_path = state_dir.manifest_path(
                "model", "someone/ideogram-4-gguf", "Q6_K", hub_cache = hub_b, create = True
            )
            bad_path.write_text("{not-json", encoding = "utf-8")
        repo_b = _scan_one(hub_b)
        assert deletion._staged_ideogram_pair(repo_b, "Q4_0") == frozenset(), blocker

    if symlinks_ok:
        hub_ext = tmp_path / "hub_ext"
        _rd_ext, _sn_ext, files_ext = _seed_symlink_pair(hub_ext)
        outside = tmp_path / "outside.gguf"
        _write_sparse_gguf(outside, pad = 64)
        sec_snap = files_ext["ideogram4_uncond-Q4_0.gguf"][0]
        sec_snap.unlink()
        os.symlink(outside, sec_snap)
        assert deletion._staged_ideogram_pair(_scan_one(hub_ext), "Q4_0") == frozenset()
        assert outside.exists()

        hub_ext_blob = tmp_path / "hub_ext_blob"
        _rd_eb, _sn_eb, files_eb = _seed_symlink_pair(hub_ext_blob)
        _eb_snap, eb_blob, _eb_sz, eb_sha = files_eb["ideogram4_uncond-Q4_0.gguf"]
        outside_named = tmp_path / "outside_dir" / eb_sha
        _write_sparse_gguf(outside_named, pad = 64)
        eb_blob.unlink()
        os.symlink(outside_named, eb_blob)
        assert deletion._staged_ideogram_pair(_scan_one(hub_ext_blob), "Q4_0") == frozenset()
        assert outside_named.exists()

        hub_swap = tmp_path / "hub_swap"
        rd_swap, _sn_swap, files_swap = _seed_symlink_pair(hub_swap)
        sec_snap_s = files_swap["ideogram4_uncond-Q4_0.gguf"][0]
        other_blob_s = rd_swap / "blobs" / ("9" * 64)
        _write_sparse_gguf(other_blob_s, pad = 64)
        sec_snap_s.unlink()
        os.symlink(os.path.relpath(other_blob_s, sec_snap_s.parent), sec_snap_s)
        assert deletion._staged_ideogram_pair(_scan_one(hub_swap), "Q4_0") == frozenset()

    hub_act = tmp_path / "hub_act"
    _seed_symlink_pair(hub_act)
    repo_act = _scan_one(hub_act)
    reg = download_registry.DownloadRegistry()
    monkeypatch.setattr(downloads, "registry", reg)
    ok, _ = reg.claim(
        "someone/ideogram-4-gguf::q4_0",
        "http",
        repo_type = "model",
        repo_id = "someone/ideogram-4-gguf",
        variant = "Q4_0",
    )
    assert ok
    assert deletion._staged_ideogram_pair(repo_act, "Q4_0") == frozenset()
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(deletion.delete_cached_model_response("someone/ideogram-4-gguf", "Q4_0"))
    assert exc_info.value.status_code == 400
    reg.set_job("someone/ideogram-4-gguf::q4_0", "completed")
    owner = object()
    assert reg.claim_repository_owner("someone/ideogram-4-gguf", owner)[0]
    assert deletion._staged_ideogram_pair(repo_act, "Q4_0") == frozenset()
    reg.release_repository_owner("someone/ideogram-4-gguf", owner)
    assert deletion._staged_ideogram_pair(repo_act, "Q4_0") == frozenset(
        {"ideogram4-Q4_0.gguf", "ideogram4_uncond-Q4_0.gguf"}
    )

    hub_sub = tmp_path / "hub_sub"
    _rd_sub, snap_sub, files_sub = _seed_symlink_pair(
        hub_sub,
        main_rel = "diffusion/cond/ideogram4-Q5_0.gguf",
        second_rel = "diffusion/uncond/ideogram4_unconditional-Q8_0.gguf",
    )
    repo_sub = _scan_one(hub_sub)
    total_sub = (
        files_sub["diffusion/cond/ideogram4-Q5_0.gguf"][2]
        + files_sub["diffusion/uncond/ideogram4_unconditional-Q8_0.gguf"][2]
    )
    assert companion_cleanup._variant_bytes(repo_sub, "Q5_0") == total_sub
    assert companion_cleanup._remaining_main_gguf_variants(repo_sub, excluding = "Q5_0") == set()
    deletion._delete_gguf_variant_from_repos(
        "someone/ideogram-4-gguf", "Q5_0", [repo_sub], None, root = hub_sub
    )
    assert not snap_sub.exists()
    assert (
        download_manifest.read_manifest(
            "model", "someone/ideogram-4-gguf", "@hub-assets", hub_cache = hub_sub
        )
        is None
    )

    assert not deletion._may_have_ideogram_pair("unsloth/FLUX.1-dev-GGUF")
    assert not deletion._may_have_ideogram_pair("ideogram-ai/Ideogram-4.6-dev")
