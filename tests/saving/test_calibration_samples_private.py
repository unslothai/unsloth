# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The calibration samples of an FP8 / FP4 export are the user's text: only that user may read the copy."""

import os
import stat
import tempfile

import pytest

import unsloth.save as S


@pytest.mark.skipif(os.name == "nt", reason = "POSIX modes")
def test_calibration_samples_stay_in_a_private_folder(monkeypatch, tmp_path):
    datasets = pytest.importorskip("datasets")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setattr(S, "_compressed_quantize_pythonpath", lambda: "shadow")
    monkeypatch.setattr(S, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, "5.0.0"))
    monkeypatch.setattr(S, "unsloth_generic_save", lambda **kwargs: None)
    monkeypatch.setattr(S, "_report_lora_quant_survival", lambda *args: None)
    monkeypatch.setattr(S, "_compressed_ignore_patterns", lambda model: [])
    monkeypatch.setattr(S, "_lora_factors_for_rounding", lambda *args: None)
    monkeypatch.setattr(S, "_offload_model_for_quantize_subprocess", lambda model: None)
    monkeypatch.setattr(S, "_restore_model_after_quantize_subprocess", lambda *args: None)
    seen = {}

    def quantize(cmd, *args):
        folder = cmd[cmd.index("--calibration-dataset") + 1]
        seen["rows"] = datasets.load_from_disk(folder)["text"][:]
        top = os.path.join(temp, os.path.relpath(folder, temp).split(os.sep)[0])
        seen["mode"] = stat.S_IMODE(os.stat(top).st_mode)
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "_run_compressed_quantize", quantize)
    umask = os.umask(0o022)
    try:
        with pytest.raises(KeyboardInterrupt):
            S._unsloth_save_compressed_tensors(
                object(),
                str(tmp_path / "out"),
                None,
                "NVFP4",
                True,
                "nvfp4",
                calibration_dataset = datasets.Dataset.from_dict({"text": ["private"]}),
            )
    finally:
        os.umask(umask)
    assert seen == {"rows": ["private"], "mode": 0o700}
    assert os.listdir(temp) == []
