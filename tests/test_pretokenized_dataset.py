# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets")
pytest.importorskip("pyarrow")

_ROOT = Path(__file__).resolve().parents[1]


class _ModuleByFile:
    # Loaded by file on first use: needs no torch or `import unsloth`; a missing module fails per test.
    _module = None

    def __getattr__(self, name):
        if _ModuleByFile._module is None:
            path = _ROOT / "unsloth" / "dataprep" / "pretokenized.py"
            spec = importlib.util.spec_from_file_location("_unsloth_pretokenized_under_test", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _ModuleByFile._module = module
        return getattr(_ModuleByFile._module, name)


pretok = _ModuleByFile()


def _write(
    tmp_path,
    docs,
    dtype = "uint32",
    name = "tokens.bin",
    offsets = None,
):
    tokens = np.array([t for doc in docs for t in doc], dtype = dtype)
    tokens_path = tmp_path / name
    tokens.tofile(tokens_path)
    if offsets is None:
        offsets = np.cumsum([0] + [len(doc) for doc in docs]).astype(np.int64)
    offsets_path = tmp_path / "document_offsets.npy"
    np.save(offsets_path, offsets)
    return tokens_path, offsets_path


def _load(
    tmp_path,
    tokens_path,
    offsets_path = None,
    **kwargs,
):
    kwargs.setdefault("cache_dir", tmp_path / "cache")
    return pretok.load_pretokenized_dataset(tokens_path, offsets_path, **kwargs)


DOCS = [[5, 6, 7], [], [8], [9, 10, 11, 12, 13], [], [14, 15], []]


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
@pytest.mark.parametrize("chunk_tokens", [1, 2, 3, 7, 1 << 20])
def test_documents_round_trip_across_chunk_boundaries(tmp_path, dtype, chunk_tokens):
    tokens_path, offsets_path = _write(tmp_path, DOCS, dtype)
    keep = _load(
        tmp_path, tokens_path, offsets_path, skip_empty_documents = False, chunk_tokens = chunk_tokens
    )
    assert keep["input_ids"][:] == DOCS
    skip = _load(tmp_path, tokens_path, offsets_path, chunk_tokens = chunk_tokens)
    assert skip["input_ids"][:] == [doc for doc in DOCS if doc]
    assert str(skip.features["input_ids"].feature.dtype) == "int32"


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
def test_dtype_is_inferred_from_file_size(tmp_path, dtype):
    tokens_path, offsets_path = _write(tmp_path, DOCS, dtype)
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][:] == [
        doc for doc in DOCS if doc
    ]


def test_full_uint16_range_and_large_uint32_ids(tmp_path):
    docs16 = [[0, 1, 65535], [65534]]
    tokens_path, offsets_path = _write(tmp_path, docs16, "uint16")
    assert _load(tmp_path, tokens_path, offsets_path, dtype = "uint16")["input_ids"][:] == docs16
    docs32 = [[2**31 - 1, 0], [262143]]
    tokens_path, offsets_path = _write(tmp_path, docs32, "uint32", name = "t32.bin")
    assert _load(tmp_path, tokens_path, offsets_path, dtype = np.uint32)["input_ids"][:] == docs32


def test_token_id_above_int32_is_refused(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2**31]], "uint32")
    with pytest.raises(ValueError, match = "below 2\\*\\*31"):
        _load(tmp_path, tokens_path, offsets_path)
    assert not list((tmp_path / "cache").rglob("*.arrow"))


def test_last_document_and_single_document(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[3], [4, 5, 6, 7]])
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][-1] == [4, 5, 6, 7]
    tokens_path, offsets_path = _write(tmp_path, [[9, 8, 7]], name = "one.bin")
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][:] == [[9, 8, 7]]


@pytest.mark.parametrize("docs", [[[], [], []], []])
def test_no_tokens_at_all(tmp_path, docs):
    tokens_path, offsets_path = _write(tmp_path, docs)
    assert os.path.getsize(tokens_path) == 0
    assert len(_load(tmp_path, tokens_path, offsets_path)) == 0
    assert len(_load(tmp_path, tokens_path, offsets_path, skip_empty_documents = False)) == len(docs)


def test_offsets_may_skip_a_leading_prefix(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[1, 1], [2, 3], [4]], offsets = np.array([2, 4, 5]))
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][:] == [[2, 3], [4]]


def test_default_offsets_path_is_next_to_tokens(tmp_path):
    tokens_path, _ = _write(tmp_path, [[1, 2], [3]])
    assert _load(tmp_path, tokens_path)["input_ids"][:] == [[1, 2], [3]]


@pytest.mark.parametrize(
    "offsets, match",
    [
        (np.array([0, 3, 2, 6]), "non-decreasing"),
        (np.array([0, 3, 5]), "last offset"),
        (np.array([0, 3, 7]), "last offset|infer"),
        (np.array([[0, 6]]), "1-D"),
        (np.array([], dtype = np.int64), "1-D"),
        (np.array([0.0, 6.0]), "integers"),
        (np.array([-1, 6]), "negative"),
    ],
)
def test_bad_offsets_are_refused(tmp_path, offsets, match):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2, 3], [4, 5, 6]], offsets = offsets)
    with pytest.raises(ValueError, match = match):
        _load(tmp_path, tokens_path, offsets_path, dtype = "uint32")


def test_size_mismatch_and_bad_dtype_are_refused(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2, 3, 4]], "uint16")
    with pytest.raises(ValueError, match = "last offset"):
        _load(tmp_path, tokens_path, offsets_path, dtype = "uint32")
    tokens_path, offsets_path = _write(tmp_path, [[1, 2, 3]], "uint16", name = "odd.bin")
    with pytest.raises(ValueError, match = "not a multiple"):
        _load(tmp_path, tokens_path, offsets_path, dtype = "uint32")
    with pytest.raises(ValueError, match = "uint16 or uint32"):
        _load(tmp_path, tokens_path, offsets_path, dtype = "int64")
    with pytest.raises(FileNotFoundError):
        _load(tmp_path, tmp_path / "missing.bin", offsets_path)


def test_cache_is_reused_and_invalidated_on_change(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2], [3]])
    first = _load(tmp_path, tokens_path, offsets_path)
    again = _load(tmp_path, tokens_path, offsets_path)
    assert first.cache_files == again.cache_files
    tokens_path, offsets_path = _write(tmp_path, [[7, 8, 9]])
    os.utime(tokens_path, ns = (1, 1))
    changed = _load(tmp_path, tokens_path, offsets_path)
    assert changed.cache_files != first.cache_files
    assert changed["input_ids"][:] == [[7, 8, 9]]


@pytest.mark.parametrize("replace_tokens", [True, False], ids = ["tokens", "offsets"])
def test_cache_invalidated_on_atomic_replacement(tmp_path, replace_tokens):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2], [3, 4]], "uint16")
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][:] == [[1, 2], [3, 4]]

    path = tokens_path if replace_tokens else offsets_path
    old = path.stat()
    replacement = path.with_suffix(".tmp.npy")
    if replace_tokens:
        np.array([5, 6, 7, 8], dtype = np.uint16).tofile(replacement)
        expected = [[5, 6], [7, 8]]
    else:
        np.save(replacement, np.array([0, 1, 4], dtype = np.int64))
        expected = [[1], [2, 3, 4]]
    os.utime(replacement, ns = (old.st_atime_ns, old.st_mtime_ns))
    os.replace(replacement, path)
    new = path.stat()
    assert new.st_size == old.st_size
    assert new.st_mtime_ns == old.st_mtime_ns
    assert new.st_ino != old.st_ino

    cold = _load(tmp_path, tokens_path, offsets_path, cache_dir = tmp_path / "cold")
    assert cold["input_ids"][:] == expected
    assert _load(tmp_path, tokens_path, offsets_path)["input_ids"][:] == expected


@pytest.mark.parametrize("stage", ["_load_offsets", "_write_arrow"])
def test_cache_rejects_source_changes_during_load(tmp_path, monkeypatch, stage):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2], [3, 4]], "uint16")
    cache = tmp_path / "cache"
    if stage == "_load_offsets":
        _load(tmp_path, tokens_path, offsets_path)
    existing = sorted(cache.rglob("*.arrow*"))
    original = getattr(pretok, stage)
    replacement = tmp_path / "replacement.bin"
    np.array([5, 6, 7, 8], dtype = np.uint16).tofile(replacement)

    def replace_during_load(*args, **kwargs):
        os.replace(replacement, tokens_path)
        return original(*args, **kwargs)

    monkeypatch.setattr(pretok._module, stage, replace_during_load)
    with pytest.raises(RuntimeError, match = "pretokenized files changed"):
        _load(tmp_path, tokens_path, offsets_path)
    assert sorted(cache.rglob("*.arrow*")) == existing


def test_concurrent_conversion_keeps_the_finished_file(tmp_path, monkeypatch):
    # Windows: replacing a file another process has mapped raises PermissionError.
    import shutil

    tokens_path, offsets_path = _write(tmp_path, [[1, 2], [3]])

    def racing_replace(src, dst):
        shutil.copyfile(src, dst)
        raise PermissionError(13, "Access is denied", dst)

    monkeypatch.setattr(pretok.os, "replace", racing_replace)
    dataset = _load(tmp_path, tokens_path, offsets_path)
    assert dataset["input_ids"][:] == [[1, 2], [3]]
    out_dir = Path(dataset.cache_files[0]["filename"]).parent
    assert sorted(p.name for p in out_dir.iterdir()) == ["input_ids.arrow"]

    monkeypatch.setattr(
        pretok.os, "replace", lambda src, dst: (_ for _ in ()).throw(PermissionError(13, "denied"))
    )
    with pytest.raises(PermissionError):
        _load(tmp_path, tokens_path, offsets_path, cache_dir = tmp_path / "other")
    assert not any((tmp_path / "other").rglob("*.arrow*"))


def test_dataset_is_disk_backed(tmp_path):
    tokens_path, offsets_path = _write(tmp_path, [[1, 2], [3]])
    dataset = _load(tmp_path, tokens_path, offsets_path)
    assert dataset.cache_files and Path(dataset.cache_files[0]["filename"]).is_file()
    assert str(tmp_path / "cache") in dataset.cache_files[0]["filename"]


@pytest.mark.parametrize("strategy", ["bfd", "wrapped"])
def test_trl_packing_matches_an_in_memory_input_ids_dataset(tmp_path, strategy):
    trl_data_utils = pytest.importorskip("trl.data_utils")
    pack_dataset = getattr(trl_data_utils, "pack_dataset", None)
    if pack_dataset is None:
        pytest.skip("this TRL has no pack_dataset")
    from datasets import Dataset

    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 60000, size = int(n)).tolist() for n in rng.integers(1, 40, size = 200)]
    tokens_path, offsets_path = _write(tmp_path, docs, "uint16")
    ours = pack_dataset(_load(tmp_path, tokens_path, offsets_path, chunk_tokens = 97), 64, strategy)
    reference = pack_dataset(Dataset.from_dict({"input_ids": docs}), 64, strategy)
    assert ours.to_list() == reference.to_list()


def test_exported_from_dataprep_without_torch():
    source = (_ROOT / "unsloth" / "dataprep" / "pretokenized.py").read_text(encoding = "utf-8")
    assert "import torch" not in source
    assert "from .pretokenized import *" in (
        _ROOT / "unsloth" / "dataprep" / "__init__.py"
    ).read_text(encoding = "utf-8")
    for name in ("_gpu_init.py", "_cpu_init.py", "__init__.py"):
        assert "load_pretokenized_dataset" in (_ROOT / "unsloth" / name).read_text(
            encoding = "utf-8"
        ), name


# End to end: SFT on a text dataset (tokenized by SFTTrainer) and on the token file: identical batches and losses.
_PARITY_PROBE = r"""
import json, sys
import numpy as np
import torch
import unsloth
from unsloth import FastLanguageModel, load_pretokenized_dataset
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

model_dir, work = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
rows = [{"text": " ".join(f"t{int(x)}" for x in rng.integers(3, 120, size = int(n)))}
        for n in rng.integers(2, 20, size = 48)]


def run(train_dataset, packing, name):
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(
        model_dir, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False, full_finetuning = True,
    )
    cfg = SFTConfig(
        output_dir = f"{work}/{name}", per_device_train_batch_size = 2, max_steps = 6,
        learning_rate = 1e-3, logging_steps = 1, report_to = "none", save_strategy = "no",
        seed = 0, max_length = 32, lr_scheduler_type = "constant", dataset_text_field = "text",
        packing = packing, dataset_num_proc = 1,
    )
    trainer = SFTTrainer(model = model, args = cfg, train_dataset = train_dataset, processing_class = tok)
    batches = []
    step = trainer.training_step
    def recording_step(model, inputs, *args, **kwargs):
        batches.append({k: inputs[k].tolist() for k in ("input_ids", "labels", "position_ids") if k in inputs})
        return step(model, inputs, *args, **kwargs)
    trainer.training_step = recording_step
    prepared = trainer.train_dataset
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return prepared, batches, losses


out = {"device_type": unsloth.DEVICE_TYPE}
prepared, text_batches, text_losses = run(Dataset.from_list(rows), False, "text_unpacked")
docs = [list(map(int, ids)) for ids in prepared["input_ids"]]
for dtype in ("uint32", "uint16"):
    np.array([t for d in docs for t in d], dtype = dtype).tofile(f"{work}/tokens_{dtype}.bin")
np.save(f"{work}/document_offsets.npy", np.cumsum([0] + [len(d) for d in docs]))
out["num_docs"] = len(docs)
results = {("text", False): (text_batches, text_losses)}
results[("text", True)] = run(Dataset.from_list(rows), True, "text_packed")[1:]
for dtype in ("uint32", "uint16"):
    ds = load_pretokenized_dataset(f"{work}/tokens_{dtype}.bin", f"{work}/document_offsets.npy",
                                   cache_dir = f"{work}/cache")
    for packing in (False, True):
        results[(dtype, packing)] = run(ds, packing, f"{dtype}_{packing}")[1:]
for (arm, packing), (batches, losses) in results.items():
    out[f"{arm}_{packing}"] = {"batches": batches, "losses": losses}
print("PROBE " + json.dumps(out))
"""


def _parity_env():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    return env


def test_sft_from_token_file_matches_text_dataset(tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip("torch")
    from tests.test_cpu_backend_tiled_mlp import _tiny_checkpoint, _zoo_has_cpu_tiling

    if not _zoo_has_cpu_tiling():
        pytest.skip("unsloth_zoo without the CPU backend")
    model_dir = _tiny_checkpoint(str(tmp_path / "ckpt"))
    proc = subprocess.run(
        [sys.executable, "-c", _PARITY_PROBE, model_dir, str(tmp_path)],
        capture_output = True,
        text = True,
        env = _parity_env(),
        timeout = 1500,
    )
    probe = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE "):
            probe = json.loads(line[6:])
    if probe is None:
        pytest.fail(proc.stdout[-3000:] + proc.stderr[-6000:])
    if probe["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({probe['device_type']})")
    assert probe["num_docs"] == 48
    for packing in (False, True):
        reference = probe[f"text_{packing}"]
        assert len(reference["batches"]) == 6 and len(reference["losses"]) == 6, reference["losses"]
        if packing:
            # Packed batches carry the per-document position_ids restart.
            assert any("position_ids" in b for b in reference["batches"])
        for dtype in ("uint32", "uint16"):
            arm = probe[f"{dtype}_{packing}"]
            assert arm["batches"] == reference["batches"], (dtype, packing)
            assert arm["losses"] == reference["losses"], (dtype, packing)
