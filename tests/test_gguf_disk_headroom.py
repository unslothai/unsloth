# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path

import pytest

GB = 1024**3

_MERGE_SHARD = re.compile(r"^(model|pytorch_model|consolidated)\.|-\d+-of-\d+\.")


def _is_merge_shard(name):
    return name.endswith((".safetensors", ".bin")) and bool(_MERGE_SHARD.search(name))


@pytest.fixture
def save_mod():
    import unsloth.save as save
    return save


def _sized_file(path, size):
    """A file of `size` bytes without data. On Windows `truncate` writes them all as zeros."""
    with open(path, "wb") as fh:
        if os.name != "nt":
            fh.truncate(size)
            return
        import ctypes
        import msvcrt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(fh.fileno()))
        done = ctypes.c_ulong()
        set_sparse = 0x900C4
        ok = kernel32.DeviceIoControl(
            handle, set_sparse, None, 0, None, 0, ctypes.byref(done), None
        )
        ok = ok and kernel32.SetFilePointerEx(handle, ctypes.c_longlong(size), None, 0)
        if not (ok and kernel32.SetEndOfFile(handle)):
            raise ctypes.WinError(ctypes.get_last_error())


def _layout(tmp_path, merge_gb, base_gb):
    merge = tmp_path / "model"
    gguf = tmp_path / "model_gguf"
    merge.mkdir()
    gguf.mkdir()
    # Sparse files: only sizes are read. Names follow save_pretrained's shard set.
    merge_shards = list(_split(merge_gb))
    for i, gb in enumerate(merge_shards):
        name = f"model-{i + 1:05d}-of-{len(merge_shards):05d}.safetensors"
        _sized_file(merge / name, int(gb * GB))
    (merge / "config.json").write_text("{}")
    (merge / "tokenizer.json").write_text("{}")
    bases = []
    for i, gb in enumerate(_split(base_gb)):
        path = gguf / f"model.BF16-0000{i + 1}-of-00002.gguf"
        _sized_file(path, int(gb * GB))
        bases.append(str(path))
    return str(merge), str(gguf), bases


def _split(total_gb, per = 30):
    while total_gb > per:
        yield per
        total_gb -= per
    yield total_gb


def _with_free(monkeypatch, save_mod, free_gb):
    import shutil

    usage = types.SimpleNamespace(total = 0, used = 0, free = int(free_gb * GB))
    monkeypatch.setattr(save_mod.shutil, "disk_usage", lambda *_a, **_k: usage)
    return usage


def _reclaim(
    save_mod,
    merge,
    gguf,
    bases,
    quant_methods = ("q4_k_m",),
    **kwargs,
):
    kwargs.setdefault("merge_is_disposable", True)
    kwargs.setdefault("preexisting_weights", frozenset())
    return save_mod._free_merge_if_disk_is_tight(
        merge, gguf, bases, quant_methods = list(quant_methods), **kwargs
    )


def test_a_tight_disk_frees_the_intermediate_merge(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)
    freed = _reclaim(save_mod, merge, gguf, bases)
    assert freed > 60 * GB
    assert not [f for f in os.listdir(merge) if f.endswith(".safetensors")]


def test_a_roomy_disk_keeps_everything(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 500)
    assert _reclaim(save_mod, merge, gguf, bases) == 0
    assert [f for f in os.listdir(merge) if f.endswith(".safetensors")]


def test_config_and_tokenizer_survive(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)
    _reclaim(save_mod, merge, gguf, bases)
    left = set(os.listdir(merge))
    assert {"config.json", "tokenizer.json"} <= left, left


def test_more_quants_need_more_room(tmp_path, monkeypatch, save_mod):
    """Off a 60GB BF16 base, Q4_K_M is about 21GB and Q4_K_M + Q5_K_M + Q8_0 about 81GB."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 50)
    assert _reclaim(save_mod, merge, gguf, bases) == 0
    assert _reclaim(save_mod, merge, gguf, bases, ["q4_k_m", "q5_k_m", "q8_0"]) > 0


def test_nothing_to_quantize_frees_nothing(tmp_path, monkeypatch, save_mod):
    """`first_conversion` alone runs no llama-quantize pass."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases, []) == 0


def test_a_missing_directory_is_not_an_error(tmp_path, monkeypatch, save_mod):
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, str(tmp_path / "gone"), str(tmp_path), []) == 0


def test_an_unreadable_disk_declines_rather_than_deleting(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)

    def boom(*_a, **_k):
        raise OSError("no such device")

    monkeypatch.setattr(save_mod.shutil, "disk_usage", boom)
    assert _reclaim(save_mod, merge, gguf, bases) == 0
    assert [f for f in os.listdir(merge) if f.endswith(".safetensors")]


def _save_to_gguf_source(save_mod):
    import inspect
    return inspect.getsource(save_mod.save_to_gguf)


def test_the_disk_message_is_not_gated_on_kaggle(save_mod):
    """The check reads source because reproducing needs a 30B export."""
    source = _save_to_gguf_source(save_mod)
    disk_branch = source.index("elif _gguf_failure_looks_like_disk")
    build_advice = source.index("make clean && make all -j")
    assert (
        disk_branch < build_advice
    ), "the disk explanation must be reached before the rebuild advice"
    assert "not a problem " in source and "with llama.cpp" in source


def test_the_helper_is_called_before_quantizing(save_mod):
    source = _save_to_gguf_source(save_mod)
    assert source.index("_free_merge_if_disk_is_tight(") < source.index("def _quantize_one")


def test_a_complete_stale_shard_set_is_not_inherited(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    stale = ["archive-00001-of-00002.safetensors", "archive-00002-of-00002.safetensors"]
    for name in stale:
        _sized_file(os.path.join(merge, name), GB)
    index = {"weight_map": {f"layer.{i}": name for i, name in enumerate(stale)}}
    with open(os.path.join(merge, "model.safetensors.index.json"), "w", encoding = "utf-8") as fh:
        json.dump(index, fh)
    preexisting = frozenset(stale + ["model.safetensors.index.json"])
    _with_free(monkeypatch, save_mod, 20)
    _reclaim(save_mod, merge, gguf, bases, preexisting_weights = preexisting)
    for name in stale:
        assert os.path.isfile(
            os.path.join(merge, name)
        ), f"{name} belonged to an earlier save and was deleted"


def test_a_consolidated_file_the_merge_did_not_write_is_kept(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _sized_file(os.path.join(merge, "consolidated.safetensors"), GB)
    _with_free(monkeypatch, save_mod, 20)
    _reclaim(
        save_mod,
        merge,
        gguf,
        bases,
        preexisting_weights = frozenset(["consolidated.safetensors"]),
    )
    assert os.path.isfile(
        os.path.join(merge, "consolidated.safetensors")
    ), "a consolidated checkpoint this export never wrote was deleted"


def test_unknown_provenance_reclaims_nothing(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)
    freed = _reclaim(save_mod, merge, gguf, bases, preexisting_weights = None)
    assert freed == 0
    assert [f for f in os.listdir(merge) if f.endswith(".safetensors")]


def test_a_small_output_with_modest_free_space_is_not_called_a_full_disk(save_mod):
    import types as _types

    free = _types.SimpleNamespace(total = 0, used = 0, free = int(1.5 * GB))
    original = save_mod.shutil.disk_usage
    save_mod.shutil.disk_usage = lambda *_a, **_k: free
    try:
        failure = RuntimeError("unknown model architecture")
        assert not save_mod._gguf_failure_looks_like_disk(failure, ".", needed_bytes = int(0.4 * GB))
        assert save_mod._gguf_failure_looks_like_disk(failure, ".", needed_bytes = 4 * GB)
        assert save_mod._gguf_failure_looks_like_disk(failure, ".")
    finally:
        save_mod.shutil.disk_usage = original


def test_an_explicit_enospc_is_a_full_disk_whatever_the_size(save_mod):
    failure = OSError(28, "No space left on device")
    assert save_mod._gguf_failure_looks_like_disk(failure, ".", needed_bytes = 1)


def test_a_file_on_a_container_disk_may_report_another_device(tmp_path, save_mod, monkeypatch):
    import types as _types

    output = tmp_path / "model.Q4_K_M.gguf"
    output.touch()
    real_stat = os.stat

    def overlay_stat(path, *args, **kwargs):
        found = real_stat(path, *args, **kwargs)
        on_file = str(path) == str(output)
        return _types.SimpleNamespace(st_size = 5 * GB, st_dev = found.st_dev + on_file)

    monkeypatch.setattr(
        save_mod, "os", _types.SimpleNamespace(stat = overlay_stat, path = os.path, getcwd = os.getcwd)
    )
    monkeypatch.setattr(
        save_mod.shutil, "disk_usage", lambda *_a: _types.SimpleNamespace(free = 7 * GB)
    )
    assert not save_mod._gguf_failure_looks_like_disk(
        RuntimeError("unknown model architecture"),
        str(tmp_path),
        needed_bytes = 10 * GB,
        partial_output = str(output),
    )


def test_the_bytes_already_written_are_not_charged_twice(tmp_path, save_mod):
    import types as _types

    output = tmp_path / "model.Q4_K_M.gguf"
    _sized_file(output, 5 * GB)

    original = save_mod.shutil.disk_usage
    try:
        failure = RuntimeError("unknown model architecture")

        save_mod.shutil.disk_usage = lambda *_a, **_k: _types.SimpleNamespace(
            total = 0, used = 0, free = 7 * GB
        )
        assert not save_mod._gguf_failure_looks_like_disk(
            failure,
            str(tmp_path),
            needed_bytes = 10 * GB,
            partial_output = str(output),
        )

        # 1GB left plus the 5GB written is 6GB, and the output wanted 10GB.
        save_mod.shutil.disk_usage = lambda *_a, **_k: _types.SimpleNamespace(
            total = 0, used = 0, free = 1 * GB
        )
        assert save_mod._gguf_failure_looks_like_disk(
            failure,
            str(tmp_path),
            needed_bytes = 10 * GB,
            partial_output = str(output),
        )

        assert save_mod._gguf_failure_looks_like_disk(
            failure,
            str(tmp_path),
            needed_bytes = 10 * GB,
            partial_output = str(tmp_path / "never-written.gguf"),
        )
    finally:
        save_mod.shutil.disk_usage = original


def test_a_reused_checkpoint_is_never_reclaimed(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)
    freed = save_mod._free_merge_if_disk_is_tight(
        merge,
        gguf,
        bases,
        quant_methods = ["q4_k_m"],
    )
    assert freed == 0
    assert [f for f in os.listdir(merge) if f.endswith(".safetensors")]


class _FakeTokenizer:
    chat_template = None

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok = True)


class _FakeModel:
    def __init__(self, name_or_path):
        self.config = types.SimpleNamespace(
            _name_or_path = name_or_path,
            architectures = ["LlamaForCausalLM"],
            model_type = "llama",
        )
        self.saved_to = []

    def save_pretrained(self, path, *args, **kwargs):
        self.saved_to.append(path)


def _run_export(monkeypatch, save_mod, tmp_path, model, **kwargs):
    seen = {}
    monkeypatch.setattr(save_mod, "_is_vlm", lambda _m: False)
    monkeypatch.setattr(save_mod, "_is_gpt_oss", lambda _m: False)
    monkeypatch.setattr(save_mod, "fix_tokenizer_bos_token", lambda _t: (False, None))
    monkeypatch.setattr(save_mod, "_resolve_imatrix_file", lambda *_a, **_k: None)
    monkeypatch.setattr(save_mod, "dtype_from_config", lambda _c: save_mod.torch.float16)
    monkeypatch.setattr(save_mod, "create_ollama_modelfile", lambda *_a, **_k: None)

    def _save_to_gguf(**kw):
        seen.update(kw)
        out = tmp_path / "export" / "model_gguf" / "model.Q8_0.gguf"
        out.parent.mkdir(parents = True, exist_ok = True)
        out.write_bytes(b"GGUF")
        return [str(out)], True, False

    monkeypatch.setattr(save_mod, "save_to_gguf", _save_to_gguf)
    save_mod.unsloth_save_pretrained_gguf(
        model,
        str(tmp_path / "export" / "model"),
        tokenizer = _FakeTokenizer(),
        quantization_method = "q8_0",
        **kwargs,
    )
    return seen


def test_the_non_peft_branch_marks_the_checkpoint_as_not_disposable(
    tmp_path, monkeypatch, save_mod
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    model = _FakeModel(str(checkpoint))
    seen = _run_export(monkeypatch, save_mod, tmp_path, model)
    staging = os.path.dirname(seen["model_directory"])
    assert os.path.dirname(staging) == str(tmp_path / "export" / "model_gguf")
    assert seen["merge_is_disposable"] is False


def test_a_merge_this_export_wrote_is_disposable(tmp_path, monkeypatch, save_mod):
    model = _FakeModel("some-org/some-model")
    seen = _run_export(monkeypatch, save_mod, tmp_path, model)
    assert seen["model_directory"] == str(tmp_path / "export" / "model")
    assert model.saved_to, "the fallback branch should have written the weights"
    assert seen["merge_is_disposable"] is True


def test_a_caller_can_keep_a_directory_it_owns(tmp_path, monkeypatch, save_mod):
    """The opt-out must not leak into the merge call, which does not accept it."""
    generic = {}

    def _generic_save(**kw):
        generic.update(kw)

    monkeypatch.setattr(save_mod, "unsloth_generic_save", _generic_save)
    # isinstance() against the stand-in takes the PEFT branch, which calls unsloth_generic_save.
    monkeypatch.setattr(save_mod, "PeftModelForCausalLM", _FakeModel)
    model = _FakeModel("some-org/some-model")
    seen = _run_export(
        monkeypatch,
        save_mod,
        tmp_path,
        model,
        merge_is_disposable = False,
    )
    assert seen["merge_is_disposable"] is False
    assert generic, "the PEFT branch should have merged through unsloth_generic_save"
    assert (
        "merge_is_disposable" not in generic
    ), "the 16-bit merge does not take this argument; forwarding it is a TypeError"


def test_the_sentence_transformer_export_keeps_its_module_directory(monkeypatch, tmp_path):
    """0_Transformer is written in step 1 and uploaded in step 7."""
    st = pytest.importorskip("unsloth.models.sentence_transformer")
    seen = {}

    class _FakeST:
        tokenizer = _FakeTokenizer()

        def save_pretrained(self, path):
            os.makedirs(os.path.join(path, "0_Transformer"), exist_ok = True)

        def __getitem__(self, _index):
            return types.SimpleNamespace(auto_model = object())

    monkeypatch.setattr(
        st,
        "unsloth_save_pretrained_gguf",
        lambda *a, **kw: (seen.update(kw), {"gguf_files": []})[1],
    )
    st._save_pretrained_gguf(_FakeST(), str(tmp_path / "st"))
    assert seen.get("merge_is_disposable") is False


def test_a_separate_output_filesystem_is_left_alone(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)
    real_stat = os.stat
    merge_real = os.path.realpath(merge)

    def stat_on_another_device(path, *args, **kwargs):
        """Only st_dev changes, so os.path.isdir still passes and the device check runs."""
        st = real_stat(path, *args, **kwargs)
        if os.path.realpath(path) != merge_real:
            return st
        fields = list(st[:10])
        fields[2] = st.st_dev + 1
        return os.stat_result(tuple(fields))

    monkeypatch.setattr(os, "stat", stat_on_another_device)
    assert _reclaim(save_mod, merge, gguf, bases) == 0
    assert [f for f in os.listdir(merge) if f.endswith(".safetensors")]


def test_an_unreadable_merge_directory_declines_rather_than_raising(
    tmp_path, monkeypatch, save_mod
):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 20)

    def boom(*_a, **_k):
        raise PermissionError("permission denied")

    monkeypatch.setattr(save_mod.os, "listdir", boom)
    assert _reclaim(save_mod, merge, gguf, bases) == 0


def test_f32_output_is_counted_as_twice_the_base(tmp_path, monkeypatch, save_mod):
    """An f32 output is four bytes a weight, twice the size of a bf16 base."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 100)
    assert _reclaim(save_mod, merge, gguf, bases, ["q8_0"], first_conversion = "bf16") == 0
    assert _reclaim(save_mod, merge, gguf, bases, ["f32"], first_conversion = "bf16") > 0


def test_f32_from_an_f32_base_is_not_doubled(save_mod):
    assert save_mod._gguf_output_size_ratio("f32", "bf16") == 2.0
    assert save_mod._gguf_output_size_ratio("f32", "f32") == 1.0


def test_a_roomy_output_disk_is_not_called_full_by_a_tight_cwd(monkeypatch, save_mod):
    tight = types.SimpleNamespace(total = 0, used = 0, free = 1 * GB)
    roomy = types.SimpleNamespace(total = 0, used = 0, free = 400 * GB)
    monkeypatch.setattr(
        save_mod.shutil,
        "disk_usage",
        lambda path: roomy if str(path) == "/output" else tight,
    )
    exc = RuntimeError("llama-quantize: unknown model architecture")
    assert save_mod._gguf_failure_looks_like_disk(exc, "/output") is False
    assert save_mod._gguf_failure_looks_like_disk(exc, None) is True


def test_unrelated_training_artifacts_are_never_deleted(tmp_path, monkeypatch, save_mod):
    """A merge can land in a training output_dir, so deleting by extension destroys training state."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    keep = {
        "training_args.bin": b"args",
        "optimizer.pt": b"opt",
        "rng_state.pth": b"rng",
        "scheduler.pt": b"sched",
        "adapter_model.safetensors": b"adapter",
    }
    for name, blob in keep.items():
        (Path(merge) / name).write_bytes(blob)
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    left = set(os.listdir(merge))
    for name in keep:
        assert name in left, f"{name} was deleted but the merge did not write it"
    assert not [f for f in left if _is_merge_shard(f)]


def test_the_shards_the_index_names_are_the_ones_reclaimed(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 30, base_gb = 60)
    odd = [Path(merge) / f"weights-part-0000{i}-of-00002.safetensors" for i in (1, 2)]
    for shard in odd:
        _sized_file(shard, int(10 * GB))
    (Path(merge) / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"w{i}": s.name for i, s in enumerate(odd)}})
    )
    _with_free(monkeypatch, save_mod, 1)
    freed = _reclaim(save_mod, merge, gguf, bases)
    assert freed > 20 * GB
    for shard in odd:
        assert not shard.exists(), "the index named this shard and it was left behind"


def test_a_stale_safetensors_index_does_not_widen_the_deletion(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    theirs = Path(merge) / "users_own-00001-of-00002.safetensors"
    theirs.write_bytes(b"an earlier save under a stem the convention protects")
    (Path(merge) / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                    "c": theirs.name,
                }
            }
        )
    )
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    assert theirs.exists(), "a stale index widened the deletion onto a foreign stem"
    assert not [f for f in os.listdir(merge) if f.startswith("model-")]


def test_an_index_missing_shards_it_names_is_not_trusted(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    theirs = Path(merge) / "leftover-00001-of-00003.safetensors"
    theirs.write_bytes(b"one shard of a set that is no longer whole")
    (Path(merge) / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": theirs.name,
                    "b": "leftover-00002-of-00003.safetensors",
                }
            }
        )
    )
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    assert theirs.exists(), "a partial shard set was read as the merge"


def test_a_shard_set_under_another_stem_is_not_the_merge(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    theirs = Path(merge) / "backup-00001-of-00002.safetensors"
    theirs.write_bytes(b"not ours")
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    assert theirs.exists(), "a foreign shard set was deleted with the merge"
    assert not [f for f in os.listdir(merge) if f.startswith("model-")]


def test_a_checkpoint_in_the_other_serialization_is_not_the_merge(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    theirs = Path(merge) / "pytorch_model.bin"
    theirs.write_bytes(b"an earlier save the export cannot put back")
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    assert theirs.exists(), "a checkpoint in the other serialization was deleted with the merge"
    assert not [f for f in os.listdir(merge) if f.startswith("model-")]


def test_a_stale_sharded_bin_checkpoint_is_left_alone(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    theirs = [Path(merge) / f"pytorch_model-0000{i}-of-00002.bin" for i in (1, 2)]
    for shard in theirs:
        shard.write_bytes(b"an earlier sharded save")
    (Path(merge) / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {f"w{i}": shard.name for i, shard in enumerate(theirs)}})
    )
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB
    for shard in theirs:
        assert shard.exists(), f"{shard.name} was deleted but the merge did not write it"
    assert not [f for f in os.listdir(merge) if f.startswith("model-")]


def test_a_malformed_index_falls_back_to_the_naming_convention(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    (Path(merge) / "model.safetensors.index.json").write_text("{not json")
    _with_free(monkeypatch, save_mod, 1)
    assert _reclaim(save_mod, merge, gguf, bases) > 60 * GB


def test_a_quantized_output_is_priced_below_the_base_it_reads(tmp_path, monkeypatch, save_mod):
    """A Q4_K_M off a 60GB BF16 base needs about 21GB, so 30GB free has room."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    _with_free(monkeypatch, save_mod, 30)
    assert _reclaim(save_mod, merge, gguf, bases) == 0
    assert [f for f in os.listdir(merge) if _is_merge_shard(f)]


def test_each_quant_is_priced_by_its_own_width(save_mod):
    ratio = lambda m: save_mod._gguf_output_size_ratio(m, "bf16")
    assert ratio("q2_k") < ratio("q4_k_m") < ratio("q6_k") < ratio("q8_0") < 1.0
    # Published llama.cpp 7B sizes: Q4_K_M is near 4.5 bits a weight, Q8_0 8.5.
    assert 4.5 / 16 < ratio("q4_k_m") < 8.0 / 16
    assert 8.5 / 16 < ratio("q8_0") < 1.0
    assert ratio("iq2_xxs") < ratio("iq4_xs") < ratio("q8_0")
    assert ratio("something_new") == 1.0


def test_a_q8_0_base_is_not_priced_as_sixteen_bit(save_mod):
    off_16 = save_mod._gguf_output_size_ratio("q4_k_m", "bf16")
    off_8 = save_mod._gguf_output_size_ratio("q4_k_m", "q8_0")
    assert off_8 > off_16, "a quant off an 8-bit base is a bigger share of it"
    assert off_8 > 4.5 / 8.5
    assert save_mod._gguf_output_size_ratio("f32", "q8_0") >= 32.0 / 8.5


def test_the_vlm_projector_is_not_charged_to_every_quant(tmp_path, monkeypatch, save_mod):
    """llama-quantize copies the -mmproj projector, so it is not charged to each quant."""
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 30)
    mmproj = Path(gguf) / "model.BF16-mmproj.gguf"
    _sized_file(mmproj, int(200 * GB))
    _with_free(monkeypatch, save_mod, 20)
    assert _reclaim(save_mod, merge, gguf, bases + [str(mmproj)]) == 0
    assert [f for f in os.listdir(merge) if _is_merge_shard(f)]


def test_the_diagnosis_is_not_priced_off_the_reclamation_bound(save_mod):
    upper = save_mod._gguf_output_size_ratio("q4_k_m", "bf16")
    lower = save_mod._gguf_output_size_ratio("q4_k_m", "bf16", upper_bound = False)
    # llama.cpp's 7B table puts Q4_K_M near 4.8 bits a weight; the bounds must straddle it.
    assert lower < 4.5 / 16 < upper

    base_bytes = 60 * GB
    failure = RuntimeError("unknown model architecture")
    free = types.SimpleNamespace(total = 0, used = 0, free = int(19 * GB))
    original = save_mod.shutil.disk_usage
    save_mod.shutil.disk_usage = lambda *_a, **_k: free
    try:
        assert not save_mod._gguf_failure_looks_like_disk(
            failure, ".", needed_bytes = int(base_bytes * lower)
        ), "19GB free for a ~17GB output is not a full disk"
        short = types.SimpleNamespace(total = 0, used = 0, free = int(8 * GB))
        save_mod.shutil.disk_usage = lambda *_a, **_k: short
        assert save_mod._gguf_failure_looks_like_disk(
            failure, ".", needed_bytes = int(base_bytes * lower)
        )
    finally:
        save_mod.shutil.disk_usage = original

    for dtype in ("f16", "bf16", "f32"):
        assert save_mod._gguf_output_size_ratio(dtype, "bf16") == (
            save_mod._gguf_output_size_ratio(dtype, "bf16", upper_bound = False)
        )
    assert save_mod._gguf_output_size_ratio("something_new", "bf16") == 1.0
    assert save_mod._gguf_output_size_ratio("something_new", "bf16", upper_bound = False) is None

    assert "upper_bound = False" in _save_to_gguf_source(save_mod)


def test_the_index_is_reclaimed_with_the_shards_it_named(tmp_path, monkeypatch, save_mod):
    merge, gguf, bases = _layout(tmp_path, merge_gb = 63, base_gb = 60)
    for name in os.listdir(merge):
        if _is_merge_shard(name):
            os.remove(os.path.join(merge, name))

    shards = ["archive-00001-of-00002.safetensors", "archive-00002-of-00002.safetensors"]

    def _write_merge():
        for name in shards:
            _sized_file(os.path.join(merge, name), int(30 * GB))
        index = {"weight_map": {f"layer.{i}": name for i, name in enumerate(shards)}}
        with open(os.path.join(merge, "model.safetensors.index.json"), "w", encoding = "utf-8") as fh:
            json.dump(index, fh)

    _write_merge()
    _with_free(monkeypatch, save_mod, 20)
    assert _reclaim(save_mod, merge, gguf, bases) > 0
    for name in shards:
        assert not os.path.exists(os.path.join(merge, name))
    assert not os.path.exists(
        os.path.join(merge, "model.safetensors.index.json")
    ), "the index named the shards that were just deleted and cannot outlive them"

    # Provenance snapshotted before the merge writes, as `unsloth_save_pretrained_gguf` does.
    preexisting = frozenset(os.listdir(merge))
    _write_merge()
    freed = _reclaim(save_mod, merge, gguf, bases, preexisting_weights = preexisting)
    assert freed > 0, "the second export reclaimed nothing"
    for name in shards:
        assert not os.path.exists(os.path.join(merge, name))
