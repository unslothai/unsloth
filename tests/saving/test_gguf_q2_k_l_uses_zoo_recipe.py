# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# save_pretrained_gguf(quantization_method = "q2_k_l") must run the exact llama-quantize
# command unsloth_zoo's quantize_gguf builds for the Q2_K_L preset, so the recipe has one
# source of truth. A fake llama-quantize records its argv and writes the output file.

from __future__ import annotations

import contextlib
import json
import os
import stat
import sys

import pytest

save_mod = pytest.importorskip("unsloth.save", reason = "needs torch + unsloth_zoo")
zoo_llama_cpp = pytest.importorskip("unsloth_zoo.llama_cpp")

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "fake llama-quantize is a POSIX script"
)

FAKE_QUANTIZER = """#!{python}
import json, sys
with open({log!r}, "a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
# Positional args end with: input output ftype n_threads
with open(sys.argv[-3], "wb") as handle:
    handle.write(b"GGUF fake")
"""


def _fake_quantizer(tmp_path):
    log = tmp_path / "argv.jsonl"
    path = tmp_path / "llama-quantize"
    path.write_text(FAKE_QUANTIZER.format(python = sys.executable, log = str(log)))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path), log


def _read_argv(log):
    lines = log.read_text().splitlines()
    assert len(lines) == 1, lines
    return json.loads(lines[0])


def _flags(argv):
    # Drop the positional tail (input, output) and the thread count, which differ per call.
    *flags, _input, _output, ftype, _threads = argv
    return flags, ftype


def _converter(**kwargs):
    name = f"{kwargs['model_name']}.{kwargs['quantization_type'].upper()}.gguf"
    with open(name, "wb") as handle:
        handle.write(b"GGUF intermediate")
    return [name], False


def _save_q2_k_l(
    tmp_path,
    monkeypatch,
    quantizer,
    imatrix = None,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UNSLOTH_PARALLEL_GGUF_QUANTS", "0")
    monkeypatch.setattr(save_mod, "check_llama_cpp", lambda: (quantizer, "convert.py"))
    monkeypatch.setattr(
        save_mod,
        "_download_convert_hf_to_gguf",
        lambda: ("convert.py", {"LlamaForCausalLM"}, set()),
    )
    monkeypatch.setattr(save_mod, "use_local_gguf", contextlib.nullcontext)
    monkeypatch.setattr(save_mod, "convert_to_gguf", _converter)
    monkeypatch.setattr(save_mod.torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    if hasattr(save_mod, "is_bfloat16_supported"):
        monkeypatch.setattr(save_mod, "is_bfloat16_supported", lambda *a, **k: True)
    model_directory = tmp_path / "model"
    model_directory.mkdir()
    gguf_directory = tmp_path / "model_gguf"
    gguf_directory.mkdir()
    kwargs = {}
    if imatrix is not None:
        kwargs["imatrix"] = imatrix
    save_mod.save_to_gguf(
        model_name = "MyModel",
        model_type = "llama",
        model_dtype = "bfloat16",
        model_directory = str(model_directory),
        quantization_method = ["q2_k_l"],
        gguf_directory = str(gguf_directory),
        **kwargs,
    )
    assert (gguf_directory / "MyModel.Q2_K_L.gguf").read_bytes() == b"GGUF fake"


def _zoo_q2_k_l(
    tmp_path,
    quantizer,
    imatrix = None,
):
    source = tmp_path / "zoo_in.gguf"
    source.write_bytes(b"GGUF intermediate")
    kwargs = {} if imatrix is None else {"imatrix": imatrix}
    zoo_llama_cpp.quantize_gguf(
        input_gguf = str(source),
        output_gguf = str(tmp_path / "zoo_out.gguf"),
        quant_type = "q2_k_l",
        quantizer_location = quantizer,
        print_output = False,
        **kwargs,
    )


@pytest.mark.parametrize("use_imatrix", [False, True], ids = ["plain", "imatrix"])
def test_save_q2_k_l_runs_the_zoo_recipe(tmp_path, monkeypatch, use_imatrix):
    imatrix = None
    if use_imatrix:
        imatrix = tmp_path / "imatrix.gguf"
        imatrix.write_bytes(b"GGUF imatrix")
        imatrix = str(imatrix)

    save_dir = tmp_path / "save"
    save_dir.mkdir()
    quantizer, save_log = _fake_quantizer(save_dir)
    _save_q2_k_l(save_dir, monkeypatch, quantizer, imatrix)

    zoo_dir = tmp_path / "zoo"
    zoo_dir.mkdir()
    zoo_quantizer, zoo_log = _fake_quantizer(zoo_dir)
    _zoo_q2_k_l(zoo_dir, zoo_quantizer, imatrix)

    save_flags, save_ftype = _flags(_read_argv(save_log))
    zoo_flags, zoo_ftype = _flags(_read_argv(zoo_log))
    assert save_ftype == zoo_ftype == "q2_k"
    assert save_flags == zoo_flags
    # Pin the preset itself, so a silent fallback to plain q2_k cannot match on both sides.
    assert "--token-embedding-type" in save_flags
    assert ("--imatrix" in save_flags) == use_imatrix
