# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest

import unsloth.save as S


@pytest.mark.parametrize(
    "uses_kernels, setting, version, wanted",
    [
        (False, None, "5.27.1", "0"),
        (False, None, "5.25.0", "0"),
        (None, None, "5.27.1", "0"),
        (True, None, "5.27.1", None),
        (False, "1", "5.27.1", "1"),
        (False, None, "5.24.1", None),
        (False, None, "4.57.6", None),
    ],
)
def test_the_quantizer_uses_hub_kernels_only_if_the_model_does(
    monkeypatch, tmp_path, uses_kernels, setting, version, wanted
):
    """Transformers 5.25 and newer load them by default, which needs a network and changes numerics."""
    monkeypatch.setattr(S, "_compressed_quantize_pythonpath", lambda: None)
    monkeypatch.setattr(S, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, version))
    monkeypatch.setattr(S, "install_llm_compressor", lambda **kwargs: None)
    monkeypatch.setattr(S, "_scheme_is_available", lambda scheme: True)
    monkeypatch.setattr(S, "unsloth_generic_save", lambda **kwargs: None)
    monkeypatch.setattr(S, "_report_lora_quant_survival", lambda *args: None)
    monkeypatch.setattr(S, "_compressed_ignore_patterns", lambda *_: [])
    monkeypatch.setattr(S, "_lora_factors_for_rounding", lambda *args: None)
    monkeypatch.setattr(S, "_offload_model_for_quantize_subprocess", lambda model: None)
    monkeypatch.setattr(S, "_restore_model_after_quantize_subprocess", lambda *args: None)
    if setting is None:
        monkeypatch.delenv("USE_HUB_KERNELS", raising = False)
    else:
        monkeypatch.setenv("USE_HUB_KERNELS", setting)
    seen = []

    def quantize(cmd, env, *args):
        seen.append(env.get("USE_HUB_KERNELS"))
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "_run_compressed_quantize", quantize)
    model = (
        types.SimpleNamespace()
        if uses_kernels is None
        else types.SimpleNamespace(use_kernels = uses_kernels)
    )
    with pytest.raises(KeyboardInterrupt):
        S._unsloth_save_compressed_tensors(
            model, str(tmp_path / "out"), None, "FP8_DYNAMIC", False, "fp8"
        )
    assert seen == [wanted]
