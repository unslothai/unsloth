# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk on an Apple M5: short drafter head and only sure drafts, for the launch that was timed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import LlamaCppBackend  # noqa: E402 (stubs on import)
from test_pin_opt_ins import _build, _fresh, _mac  # noqa: E402, F401

from core.inference import llama_cpp as lc  # noqa: E402

HEAD, EXTRA = "LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "LLAMA_MTP_DRAFT_HEAD_EXTRA"
SWITCH = "UNSLOTH_NEMOCHONK_MTP_DRAFT_HEAD"
FILE = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DRAFT = "/m/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
ON = ("0.8", {HEAD: "1", EXTRA: "512"})
AS_BEFORE = ("0.5", {})


@pytest.fixture
def launch(monkeypatch, tmp_path):
    for name in (SWITCH, HEAD, EXTRA, "UNSLOTH_METAL_MTP_P_MIN", "UNSLOTH_NEMOCHONK_AUTO_MTP"):
        monkeypatch.delenv(name, raising = False)

    def go(
        chip = "Apple M5 Max",
        file = FILE,
        draft = DRAFT,
        keys = (HEAD, EXTRA),
        arch = "nemochonk",
        mode = "auto",
        extra = None,
        n_max = None,
    ):
        _mac(monkeypatch, chip)
        binary = _build(tmp_path, {"libllama.0.dylib": keys})
        caps = {
            "found": True,
            "mtp_token": "draft-mtp",
            "supports_mtp": True,
            "ngram_mod_flavor": "new",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "supports_spec_draft_p_min": True,
        }
        monkeypatch.setattr(
            LlamaCppBackend,
            "probe_server_capabilities",
            classmethod(lambda cls, binary = None: caps),
        )
        monkeypatch.setattr(lc, "_llama_backend_is_metal", lambda binary = None: True)
        monkeypatch.setattr(lc, "_llama_lib_has_nemochonk_rollback", lambda _binary: True)
        backend = LlamaCppBackend()
        backend._architecture = arch
        backend._nextn_predict_layers = None  # the drafter is its own file
        flags = backend._build_speculative_flags(
            speculative_type = mode,
            spec_draft_n_max = n_max,
            extra_args = extra,
            model_identifier = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
            model_path = file,
            mtp_draft_path = draft,
            gpus = False,
            binary = binary,
        )
        cmd = [binary, "-m", file, *flags, *(extra or [])]
        env = {}
        lc._pin_opt_in_env(cmd, env, architecture = arch, backend = "metal", n_gpus = None)
        sure = lc._last_flag_value(cmd, frozenset({"--spec-draft-p-min"}))
        assert "--model-draft" in flags
        return sure, {k: v for k, v in env.items() if k in (HEAD, EXTRA)}

    return go


@pytest.mark.parametrize("chip", ["Apple M5", "Apple M5 Pro", "Apple M5 Max"])
def test_auto_takes_both_on_an_m5(launch, chip):
    assert launch(chip) == ON


@pytest.mark.parametrize(
    "kw",
    [
        {"chip": "Apple M4 Max"},
        {"chip": "Apple M3 Ultra"},
        {"chip": "Apple M50"},
        {"chip": None},
        {"file": FILE.replace("UD-IQ2_XXS", "UD-Q4_K_XL")},
        {"file": FILE.replace("Nano-95B-A7B", "Flash-422B-A24B")},
        {"draft": DRAFT.replace("Q8_0", "BF16")},
        {"keys": (HEAD,)},
        {"keys": ()},
        {"arch": "qwen35"},
    ],
    ids = str,
)
def test_every_other_launch_stays_as_it_was(launch, kw):
    assert launch(**kw) == AS_BEFORE


@pytest.mark.parametrize(
    "kw, sure",
    [
        ({"mode": "mtp"}, None),
        ({"n_max": 3}, None),
        ({"extra": ["--spec-draft-p-min", "0.6"]}, "0.6"),
        ({"extra": ["--spec-draft-n-max", "2"]}, None),
    ],
    ids = ["mtp by hand", "length in the settings", "own p-min", "own length"],
)
def test_what_the_user_sets_wins(launch, kw, sure):
    assert launch(**kw) == (sure, {})


@pytest.mark.parametrize(
    "name, value, want", [(SWITCH, "off", AS_BEFORE), ("UNSLOTH_METAL_MTP_P_MIN", "0", (None, {}))]
)
def test_the_switches_turn_it_off(launch, monkeypatch, name, value, want):
    monkeypatch.setenv(name, value)
    assert launch() == want
