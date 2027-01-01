# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A split GGUF whose first part holds no tensors, as in many Unsloth repos, loads like the same model in one file."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
ROOT = Path(__file__).resolve().parents[1]
VOCAB, WIDTH, HEADS, INNER = 320, 64, 4, 128


def _metadata(writer, arch):
    writer.add_uint32(f"{arch}.context_length", 128)
    writer.add_uint32(f"{arch}.embedding_length", WIDTH)
    writer.add_uint32(f"{arch}.feed_forward_length", INNER)
    writer.add_uint32(f"{arch}.attention.head_count", HEADS)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_uint32(f"{arch}.block_count", 2)
    writer.add_uint32(f"{arch}.vocab_size", VOCAB)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    if arch == "lfm2":
        writer.add_array("lfm2.attention.head_count_kv", [0, HEADS])
        writer.add_uint32("lfm2.shortconv.l_cache", 3)
    else:
        writer.add_uint32("llama.attention.head_count_kv", HEADS)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "llama-bpe")
    letters = [chr(0x100 + i) for i in range(VOCAB - 5)]
    merges = list(zip(letters[:4], letters[4:8]))
    tokens = letters + ["".join(pair) for pair in merges] + ["<|end|>"]
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.ggml.token_type", [1] * (VOCAB - 1) + [3])
    writer.add_array("tokenizer.ggml.merges", [" ".join(pair) for pair in merges])
    for name in ("bos", "eos", "padding"):
        writer.add_uint32(f"tokenizer.ggml.{name}_token_id", VOCAB - 1)


def _tensors(arch):
    square, rows = (WIDTH, WIDTH), {}
    rows["token_embd.weight"] = (VOCAB, WIDTH)
    for i in range(2):
        blk = f"blk.{i}."
        rows[blk + "attn_norm.weight"] = rows[blk + "ffn_norm.weight"] = (WIDTH,)
        rows[blk + "ffn_gate.weight"] = rows[blk + "ffn_up.weight"] = (INNER, WIDTH)
        rows[blk + "ffn_down.weight"] = (WIDTH, INNER)
        if arch == "lfm2" and i == 0:
            rows[blk + "shortconv.conv.weight"] = (WIDTH, 3)
            rows[blk + "shortconv.in_proj.weight"] = (3 * WIDTH, WIDTH)
            rows[blk + "shortconv.out_proj.weight"] = square
            continue
        for name in ("q", "k", "v", "output"):
            rows[f"{blk}attn_{name}.weight"] = square
        if arch == "lfm2":
            rows[blk + "attn_q_norm.weight"] = rows[blk + "attn_k_norm.weight"] = (WIDTH // HEADS,)
    if arch == "lfm2":
        rows["token_embd_norm.weight"] = (WIDTH,)
    else:
        rows["output_norm.weight"], rows["output.weight"] = (WIDTH,), (VOCAB, WIDTH)
    rng = np.random.default_rng(0)
    return {
        name: np.ones(shape, np.float32)
        if len(shape) == 1
        else rng.normal(0, 0.05, shape).astype(np.float32)
        for name, shape in rows.items()
    }


def _write(folder, arch, parts):
    folder.mkdir()
    tensors = list(_tensors(arch).items())
    # The head is the last tensor, so it is in the last part.
    held = [tensors] if parts == 1 else [[], tensors[:7], tensors[7:]]
    for index, part in enumerate(held):
        name = "m.gguf" if parts == 1 else f"m-{index + 1:05d}-of-{parts:05d}.gguf"
        writer = gguf.GGUFWriter(str(folder / name), arch)
        if index == 0:
            _metadata(writer, arch)
        if parts > 1:
            writer.add_uint16("split.no", index)
            writer.add_uint16("split.count", parts)
            writer.add_int32("split.tensors.count", len(tensors))
        for key, value in part:
            matrix = value.ndim == 2 and "shortconv.conv" not in key
            # transformers has no decoder of its own for MXFP4.
            mxfp4 = arch == "lfm2" and "ffn_down" in key
            kind = getattr(gguf.GGMLQuantizationType, "MXFP4" if mxfp4 else "Q8_0")
            if matrix:
                writer.add_tensor(key, gguf.quants.quantize(value, kind), raw_dtype = kind)
            else:
                writer.add_tensor(key, value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


_PROBE = r"""
import glob, json, os, sys
import unsloth, torch
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu"
ids = torch.arange(3, 30)[None]
out = {}
for folder in sys.argv[2:]:
    for packed in (False, True)[: int(sys.argv[1])]:
        try:
            model = FastLanguageModel.from_pretrained(
                folder, gguf_file = sorted(os.path.basename(f) for f in glob.glob(folder + "/*.gguf"))[0],
                max_seq_length = 64, dtype = torch.float32, load_in_4bit = False, gguf_packed = packed,
            )[0].eval()
            with torch.no_grad():
                result = model(input_ids = ids, labels = ids)
            head, table = model.get_output_embeddings().weight, model.get_input_embeddings().weight
            out[f"{os.path.basename(folder)} {packed}"] = [
                result.loss.item(), head is table, result.logits[0].tolist()
            ]
        except Exception as error:
            out[f"{os.path.basename(folder)} {packed}"] = [type(error).__name__, str(error)]
# A dense load too fetches the other parts with its own token, and not at all with local_files_only.
unsloth._cpu_init._cpu_gguf_packed_load(
    {"gguf_file": "m.gguf", "token": "hf_mine", "local_files_only": True}
)
out["hub"] = unsloth._cpu_init._gguf_packed_module()._HUB_OPTIONS.get()
print("PROBE " + json.dumps(out))
"""


def _cpu_backend_available():
    try:
        return importlib.util.find_spec("unsloth_zoo.cpu") is not None
    except Exception:
        return False


@pytest.mark.skipif(not _cpu_backend_available(), reason = "this unsloth_zoo has no CPU backend")
def test_a_split_gguf_loads_like_one_file(tmp_path):
    from unsloth.models.gguf_packed import gguf_packed_supported

    # The architectures take different readers of transformers: llama the old one, lfm2 the one of 5.18 and later.
    archs = ["llama"] + ["lfm2"] * (gguf_packed_supported() is None)
    folders = []
    for arch in archs:
        for parts in (1, 3):
            folders.append(tmp_path / f"{arch}-{parts}")
            _write(folders[-1], arch, parts)
    folders.append(tmp_path / "missing")
    _write(folders[-1], "llama", 3)
    (folders[-1] / "m-00002-of-00003.gguf").unlink()
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", HF_HUB_OFFLINE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    modes = str(len(archs))  # the same transformers can keep the blocks packed
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, modes, *map(str, folders)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    line = next((l for l in run.stdout.splitlines() if l.startswith("PROBE ")), None)
    assert line, run.stderr[-3000:]
    got = json.loads(line[len("PROBE ") :])
    assert got["hub"] == [True, "hf_mine"]
    for packed in (False, True)[: len(archs)]:
        for arch in archs:
            one, split = (got[f"{arch}-{parts} {packed}"] for parts in (1, 3))
            assert one[1] is (arch == "lfm2"), one  # only this lfm2 has no head of its own
            assert split == one, (arch, packed)
            dense = got[f"{arch}-1 False"][2]
            np.testing.assert_allclose(one[2], dense, atol = 1e-3, err_msg = f"{arch} {packed}")
        kind, message = got[f"missing {packed}"]
        # transformers >= 5.28 looks for the parts first and raises an OSError of its own.
        assert (
            kind in ("FileNotFoundError", "OSError") and "m-00002-of-00003.gguf" in message
        ), message
