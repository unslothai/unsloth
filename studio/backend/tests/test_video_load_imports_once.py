# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

_CHILD = """
import json, sys, types
import core.inference.video as v
from core.inference.diffusion import DiffusionBackend
from utils import torch_warmup

v.VideoBackend._run_load = lambda self, **kwargs: None
v.refuse_cpu_dense_video_pick = v.assert_video_precision_available = lambda *a, **k: None
picks = {
    "Lightricks/LTX-2.5-Diffusers": None,
    "unsloth/LTX-2.5-GGUF": "ltx-2.5-22b-distilled-Q4_K_M.gguf",
    "MiniMaxAI/MiniMax-H3": None,
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": None,
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": None,
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v": None,
}
before = set(sys.modules)  # Studio puts a stand-in for torchao there on Windows with an AMD card
for repo, name in picks.items():
    v.VideoBackend().begin_load(repo, gguf_filename = name, local_files_only = True)
# This picture model names its own pipeline class.
DiffusionBackend().validate_load_request("black-forest-labs/FLUX.2-klein-9B-KV", model_kind = "pipeline")
slow = [m for m in ("diffusers", "transformers", "torchao") if m in sys.modules and m not in before]
out = {"imported": slow, "claimed": torch_warmup._media_import_claimed, "refused": []}
old = types.SimpleNamespace(__version__ = "0.30.0", ModularPipeline = object)
for name in [m for m in sys.modules if m.split(".")[0] == "diffusers"]:
    del sys.modules[name]
sys.modules["diffusers"] = old
for repo in ("Lightricks/LTX-2.5-Diffusers", "MiniMaxAI/MiniMax-H3"):
    try:
        v.VideoBackend().validate_load_request(repo)
    except ValueError as exc:
        out["refused"].append(str(exc))
print("OUT" + json.dumps(out))
"""


def test_the_checks_before_a_video_load_leave_the_diffusers_import_to_the_load(tmp_path):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "home"),
    }
    done = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output = True,
        text = True,
        timeout = 240,
        env = env,
        cwd = Path(__file__).resolve().parents[1],
    )
    line = [x for x in done.stdout.splitlines() if x.startswith("OUT")]
    assert line, done.stderr[-2000:]
    out = json.loads(line[0][3:])
    # A claimed import window would stop the import beside the download.
    assert out["imported"] == [] and not out["claimed"]
    too_old, wrong_build = out["refused"]
    assert too_old.startswith(
        "'ltx-2.5' needs diffusers >= 0.37.0 (LTX2Pipeline); this environment has"
    )
    assert wrong_build == (
        "MiniMax-H3 needs the Diffusers revision bundled with this Unsloth version. "
        "Reinstall Unsloth dependencies and retry."
    )


def test_a_native_load_without_pytorch_asks_nothing_of_diffusers(monkeypatch):
    from core.inference import video as v

    loads = []
    monkeypatch.setattr(v.video_sd_cpp, "torch_absent", lambda: True)
    monkeypatch.setattr(v.video_sd_cpp, "run_load", lambda *a, **k: loads.append(k["fam"].name))
    monkeypatch.setattr(v, "_assert_diffusers_has", lambda fam: pytest.fail("asked diffusers"))
    monkeypatch.setattr(v, "refuse_cpu_dense_video_pick", lambda *a, **k: None)
    v.VideoBackend().load_pipeline(
        "unsloth/LTX-2.5-GGUF",
        gguf_filename = "ltx-2.5-22b-distilled-Q4_K_M.gguf",
        local_files_only = True,
    )
    assert loads == ["ltx-2.5"]


def test_a_missing_picture_variant_class_keeps_the_loaded_model(monkeypatch):
    from core.inference import diffusion as d

    # What a newer version without the class answers before diffusers is imported.
    monkeypatch.setattr(d, "family_selectable", lambda fam: True)
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(__version__ = "0.42.1"))
    monkeypatch.setattr(
        d.DiffusionBackend, "_unload_locked", lambda self: pytest.fail("unloaded the old model")
    )
    with pytest.raises(ValueError, match = "Flux2KleinKVPipeline"):
        d.DiffusionBackend().load_pipeline(
            "black-forest-labs/FLUX.2-klein-9B-KV", model_kind = "pipeline"
        )
