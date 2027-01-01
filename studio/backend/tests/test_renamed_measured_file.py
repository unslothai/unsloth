# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import struct

import _launch_plan_harness as H
from _sparse_file import extend_sparse
from core.inference import llama_cpp as L


def _gguf(
    path,
    arch,
    size,
    basename = None,
):
    pairs = {"general.architecture": arch, **({"general.basename": basename} if basename else {})}
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(pairs)))
        for key, value in pairs.items():
            key, value = key.encode(), value.encode()
            f.write(struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value)
        extend_sparse(f, size)
    return str(path)


def test_a_measured_file_is_known_by_its_size_and_architecture(tmp_path):
    q4, iq3 = "qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-ud-iq3_xxs"
    for name, (arch, sizes) in L._MEASURED_FILES.items():
        for n, size in enumerate(sizes):
            path = _gguf(tmp_path / f"{n}-{name[:-3]}.gguf", arch, size + 90_000)
            assert L._model_file_name(path) == name
    size = L._MEASURED_FILES[q4][1][0]
    first = _gguf(tmp_path / "mine-00001-of-00002.gguf", "qwen4exp", size - 100_000_000)
    assert L._model_file_name(first) == "mine-00001-of-00002.gguf"
    _gguf(tmp_path / "mine-00002-of-00002.gguf", "qwen4exp", 100_000_000)
    assert L._model_file_name(first) == q4
    for name, arch, size in (
        ("other-arch.gguf", "qwen35moe", size),
        ("other-quant.gguf", "qwen4exp", 33102024992),
        ("Inkling-2-Mini-NVFP4.gguf", "inkling2_loop", 17627963488),
        ("Inkling-2-Mini-IQ4_NL.gguf", "inkling2_loop", 17627940768),
        ("Qwen4-35B-A3B-Uncensored-v6-Q4_K_M-GSQ.gguf", "qwen4exp", 36241797696),
    ):
        assert L._model_file_name(_gguf(tmp_path / name, arch, size)) == name.lower()
    for base, name in (
        ("Qwen3.5-35B-A3B", None),
        ("Qwen3.6-35B-A3B", "qwen3.6-35b-a3b-ud-q4_k_xl"),
    ):
        for file in ("Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf", "copy.gguf"):
            path = _gguf(tmp_path / file, "qwen35moe", 22853662880, base)
            assert L._model_file_name(path) == (name or file.lower())
    assert L._model_file_name("/gone/Qwen4-35B-A3B-UD-IQ3_XXS.gguf").startswith(iq3)
    assert L._model_file_name("/gone/Mine.gguf") == "mine.gguf"
    assert L._model_file_name(None) == ""


def test_a_renamed_file_is_launched_like_the_original(tmp_path):
    arms = {
        "plain": {"hide": ("mtp-gemma*",)},
        "mine": {"hide": ("mtp-gemma*",), "rename": "mine"},
        "quant": {"hide": ("mtp-gemma*",), "rename": "mine-UD-Q4_K_XL"},
    }
    radeon = dict(phys = 8, cpus = 16, rocm_answered = True, sms = 32)
    arms |= {f"rocm-{k}": {**v, **radeon} for k, v in arms.items()}
    cards = (
        "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|",
        "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v24|g4|r64|",
        "cuda-win|qwen4_35b_a3b_iq3xxs_v35|v08|g4|r32|",
        "vulkan-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|",
        "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|",
        "rocm-linux|qwen4_35b_a3b_q4kxl_v35|v08|g4|r64|rocm-",
        "rocm-linux|qwen4_35b_a3b_q4kxl_v35|v10|g4|r64|rocm-",
        "rocm-linux|qwen4_35b_a3b_q4kxl_v35|v16|g4|r64|rocm-",
    )
    cells = [card + arm for card in cards for arm in ("plain", "mine", "quant")]
    plans = H.plan_variants(tmp_path, [(cells, {})], {**H.PROFILES, **arms})[0]

    def launch(cid):
        row, _summary, argv = plans[cid]
        at = argv.index("-m") + 1
        env = {k: v for k, v in row["env_added"].items() if not k.endswith("_DIR")}
        files = [a.rsplit("/", 1)[1] if a.endswith(".gguf") else a for a in argv]
        return files[at], files[:at] + files[at + 1 :], env

    for card in cards:
        name, *plain = launch(card + "plain")
        for arm in ("mine", "quant"):
            own, *renamed = launch(card + arm)
            assert own.startswith("mine") and own != name
            assert renamed == plain, (card, arm)


def test_a_renamed_file_in_a_hub_folder_keeps_the_family_of_its_repo(tmp_path, monkeypatch):
    folder = tmp_path / "models--me--Qwen4-35B-A3B-GGUF" / "snapshots" / "x"
    folder.mkdir(parents = True)
    path = _gguf(folder / "mine.gguf", "qwen4exp", 5_000_000)
    asked = []
    backend = L.LlamaCppBackend()
    monkeypatch.setattr(L, "_auto_dflash_mode", lambda: "spill")
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary: asked.append(binary))
    assert backend._auto_dflash_spill_expected(path) is False
    assert asked == [None]
