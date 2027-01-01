# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Safety of the offline DeepSeek-V4.1 released-checkpoint conversion cache."""

import json
import multiprocessing
import os
import time

import pytest
import torch

safetensors_torch = pytest.importorskip("safetensors.torch")

from unsloth.models.deepseek_v41 import convert  # noqa: E402


def _tensors(fill = 1.0):
    return {
        "embed.weight": torch.full((8, 4), fill, dtype = torch.bfloat16),
        "layers.0.attn_norm.weight": torch.full((4,), fill, dtype = torch.bfloat16),
        "head.weight": torch.full((8, 4), fill, dtype = torch.bfloat16),
    }


def _make_release(
    root,
    fill = 1.0,
    sharded = False,
):
    os.makedirs(root, exist_ok = True)
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"model_type": "deepseek_v41", "hidden_size": 4}, f)
    tensors = _tensors(fill)
    if sharded:
        a = {k: v for k, v in tensors.items() if k.startswith("layers.")}
        b = {k: v for k, v in tensors.items() if not k.startswith("layers.")}
        safetensors_torch.save_file(a, os.path.join(root, "model-00001.safetensors"))
        safetensors_torch.save_file(b, os.path.join(root, "model-00002.safetensors"))
        weight_map = {k: "model-00001.safetensors" for k in a}
        weight_map.update({k: "model-00002.safetensors" for k in b})
        with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)
    else:
        safetensors_torch.save_file(tensors, os.path.join(root, "model.safetensors"))
    return str(root)


def _read_converted(dst):
    assert os.path.isfile(os.path.join(dst, ".unsloth_converted"))
    with open(os.path.join(dst, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    out = {}
    for key, shard in weight_map.items():
        path = os.path.join(dst, shard)
        assert os.path.isfile(path), f"published cache references missing shard {shard}"
        with safetensors_torch.safe_open(path, "pt") as f:
            out[key] = f.get_tensor(key)
    return out


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    root = tmp_path / "converted"
    monkeypatch.setenv("UNSLOTH_DSV41_CONVERTED_DIR", str(root))
    monkeypatch.delenv("UNSLOTH_DSV41_FP4_EXPERTS", raising = False)
    return root


def _concurrent_worker(src, barrier, queue):
    real_save = safetensors_torch.save_file

    def slow_save(*args, **kwargs):
        time.sleep(0.4)
        return real_save(*args, **kwargs)

    safetensors_torch.save_file = slow_save
    try:
        barrier.wait(timeout = 60)
        dst = convert.convert_released_checkpoint(src)
        tensors = _read_converted(dst)
        queue.put(("ok", dst, sorted(tensors)))
    except BaseException as e:  # report every failure to the parent
        queue.put(("err", repr(e), None))


def test_concurrent_first_loads_both_return_a_complete_cache(tmp_path, cache_root):
    src = _make_release(tmp_path / "release")
    ctx = multiprocessing.get_context("fork")
    barrier, queue = ctx.Barrier(2), ctx.Queue()
    procs = [ctx.Process(target = _concurrent_worker, args = (src, barrier, queue)) for _ in range(2)]
    for p in procs:
        p.start()
    results = [queue.get(timeout = 120) for _ in procs]
    for p in procs:
        p.join(timeout = 60)
    assert all(r[0] == "ok" for r in results), results
    assert results[0][1] == results[1][1]
    assert (
        results[0][2]
        == results[1][2]
        == sorted(
            ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight", "lm_head.weight"]
        )
    )
    leftovers = [n for n in os.listdir(cache_root) if ".partial" in n]
    assert leftovers == []


def test_preplanted_predictable_staging_symlink_is_not_followed(tmp_path, cache_root):
    src = _make_release(tmp_path / "release")
    dst = convert._target_dir(src)
    os.makedirs(os.path.dirname(dst), exist_ok = True)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("precious")
    os.symlink(str(victim), dst + ".partial")

    out = convert.convert_released_checkpoint(src)

    assert sorted(os.listdir(victim)) == ["keep.txt"]
    assert (victim / "keep.txt").read_text() == "precious"
    assert not os.path.islink(out)
    tensors = _read_converted(out)
    assert torch.equal(tensors["lm_head.weight"], _tensors()["head.weight"])


def test_failed_conversion_removes_only_its_own_staging(tmp_path, cache_root, monkeypatch):
    src = _make_release(tmp_path / "release")
    dst = convert._target_dir(src)
    os.makedirs(os.path.dirname(dst), exist_ok = True)
    foreign = dst + ".partial-someoneelse"
    os.makedirs(foreign)
    open(os.path.join(foreign, "x"), "w").close()

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(safetensors_torch, "save_file", boom)
    with pytest.raises(RuntimeError, match = "disk full"):
        convert.convert_released_checkpoint(src)

    names = sorted(n for n in os.listdir(cache_root) if not n.endswith(".lock"))
    assert names == [os.path.basename(foreign)]
    assert os.listdir(foreign) == ["x"]
    assert not os.path.exists(dst)


@pytest.mark.parametrize(
    "bad",
    [
        "../outside.safetensors",
        "ABSOLUTE",
        "sub/../../outside.safetensors",
        "..\\outside.safetensors",
        "C:outside.safetensors",
        "",
    ],
)
def test_index_shard_names_escaping_the_checkpoint_are_rejected(
    tmp_path, cache_root, monkeypatch, bad
):
    src = _make_release(tmp_path / "release", sharded = True)
    outside = tmp_path / "outside.safetensors"
    safetensors_torch.save_file(_tensors(7.0), str(outside))
    if bad == "ABSOLUTE":
        bad = str(outside)
    index_path = os.path.join(src, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    index["weight_map"]["embed.weight"] = bad
    with open(index_path, "w") as f:
        json.dump(index, f)

    import safetensors

    opened = []
    real_open = safetensors.safe_open

    def spy(path, *args, **kwargs):
        opened.append(os.path.realpath(str(path)))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", spy)
    with pytest.raises(ValueError, match = "unsafe shard"):
        convert.convert_released_checkpoint(src)
    assert os.path.realpath(str(outside)) not in opened


def test_safe_open_call_validates_the_shard_name_too(tmp_path, cache_root, monkeypatch):
    src = _make_release(tmp_path / "release", sharded = True)
    outside = tmp_path / "outside.safetensors"
    safetensors_torch.save_file(_tensors(7.0), str(outside))
    real_read = convert._read_index

    def unvalidated(path):
        weight_map = dict(real_read(path))
        weight_map["embed.weight"] = str(outside)
        return weight_map

    import safetensors

    opened = []
    real_open = safetensors.safe_open

    def spy(path, *args, **kwargs):
        opened.append(os.path.realpath(str(path)))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(convert, "_read_index", unvalidated)
    monkeypatch.setattr(safetensors, "safe_open", spy)
    with pytest.raises(ValueError, match = "unsafe shard"):
        convert.convert_released_checkpoint(src)
    assert os.path.realpath(str(outside)) not in opened


def test_symlinked_shards_inside_the_checkpoint_still_load(tmp_path, cache_root):
    # Hub snapshots expose shards as symlinks into ../../blobs: the check is lexical, so they keep working.
    blobs = tmp_path / "blobs"
    real = _make_release(blobs, sharded = True)
    snap = tmp_path / "snapshot"
    snap.mkdir()
    for name in os.listdir(real):
        os.symlink(os.path.join(real, name), snap / name)
    tensors = _read_converted(convert.convert_released_checkpoint(str(snap)))
    assert torch.equal(tensors["model.embed_tokens.weight"], _tensors()["embed.weight"])


def test_same_size_replacement_within_the_same_second_gets_a_new_cache(tmp_path, cache_root):
    src = _make_release(tmp_path / "release")
    weights = os.path.join(src, "model.safetensors")
    second = int(time.time()) - 100
    os.utime(weights, ns = (second * 10**9 + 100, second * 10**9 + 100))
    first = convert.convert_released_checkpoint(src)
    assert torch.equal(_read_converted(first)["lm_head.weight"], _tensors(1.0)["head.weight"])

    staged = os.path.join(str(tmp_path), "new.safetensors")
    safetensors_torch.save_file(_tensors(9.0), staged)
    assert os.path.getsize(staged) == os.path.getsize(weights)
    os.replace(staged, weights)
    os.utime(weights, ns = (second * 10**9 + 200, second * 10**9 + 200))

    second_dst = convert.convert_released_checkpoint(src)
    assert second_dst != first
    assert torch.equal(_read_converted(second_dst)["lm_head.weight"], _tensors(9.0)["head.weight"])


def test_cache_identity_keeps_the_expert_mode_suffix(tmp_path, cache_root, monkeypatch):
    src = _make_release(tmp_path / "release")
    packed = convert._target_dir(src)
    monkeypatch.setenv("UNSLOTH_DSV41_FP4_EXPERTS", "bf16")
    assert convert._target_dir(src) != packed


def test_subfolder_source_converts_from_the_nested_dir(tmp_path, cache_root):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_release(repo / "ckpt", fill = 3.0)
    dst = convert.convert_released_checkpoint(str(repo), subfolder = "ckpt")
    tensors = _read_converted(dst)
    assert torch.equal(tensors["model.embed_tokens.weight"], _tensors(3.0)["embed.weight"])


def test_subfolder_hub_source_prefixes_allow_patterns(tmp_path, cache_root, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _make_release(snapshot / "ckpt", fill = 5.0)
    calls = []

    def fake_snapshot_download(
        repo_id,
        allow_patterns = None,
        **kwargs,
    ):
        calls.append((repo_id, list(allow_patterns), kwargs))
        return str(snapshot)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    dst = convert.convert_released_checkpoint(
        "org/does-not-exist", subfolder = "ckpt", revision = "main", local_files_only = True
    )
    assert len(calls) == 1
    repo_id, patterns, kwargs = calls[0]
    assert repo_id == "org/does-not-exist"
    assert patterns and all(p.startswith("ckpt/") for p in patterns)
    assert kwargs == {"revision": "main", "local_files_only": True}
    tensors = _read_converted(dst)
    assert torch.equal(tensors["lm_head.weight"], _tensors(5.0)["head.weight"])


def test_full_finetuning_converts_the_fp4_experts_to_bf16(monkeypatch):
    # Packed uint8 experts cannot require grad: full finetuning used to crash in prepare_model_for_training.
    monkeypatch.delenv("UNSLOTH_DSV41_FP4_EXPERTS", raising = False)
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    assert convert.keep_fp4_experts_packed()
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "1")
    assert not convert.keep_fp4_experts_packed()
    monkeypatch.setenv("UNSLOTH_DSV41_FP4_EXPERTS", "bf16")
    assert not convert.keep_fp4_experts_packed()
    monkeypatch.setenv("UNSLOTH_DSV41_FP4_EXPERTS", "mxfp4")
    with pytest.raises(RuntimeError, match = "full finetuning"):
        convert.keep_fp4_experts_packed()
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    assert convert.keep_fp4_experts_packed()


def test_source_dir_uses_local_dirs_and_never_asks_the_hub_for_a_path(tmp_path, monkeypatch):
    """A missing local path must not become a Hub lookup."""
    import huggingface_hub

    asked = []

    def snapshot_download(repo_id, **kwargs):
        asked.append(repo_id)
        return str(tmp_path / "hub")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    src = tmp_path / "ds_tiny"
    _make_release(str(src))
    assert convert._source_dir(str(src)) == str(src)
    assert convert._source_dir(src) == str(src)
    monkeypatch.chdir(tmp_path)
    assert convert._source_dir("ds_tiny") == "ds_tiny"
    assert convert._source_dir("./ds_tiny") == "./ds_tiny"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert convert._source_dir("~/ds_tiny") == str(src)
    for missing in (str(tmp_path / "gone"), tmp_path / "gone", "./gone", "~/gone", "a/b/c", "a\\b"):
        with pytest.raises(FileNotFoundError, match = "does not exist"):
            convert._source_dir(missing)
        with pytest.raises(FileNotFoundError):
            convert.convert_released_checkpoint(missing)
    assert asked == []
    assert convert._source_dir("deepseek-ai/DeepSeek-V4.1-Flash-1017") == str(tmp_path / "hub")
    assert asked == ["deepseek-ai/DeepSeek-V4.1-Flash-1017"]
    # A repo-id shaped name that happens to be a local file still goes to the Hub, as before.
    (tmp_path / "ns").mkdir()
    (tmp_path / "ns" / "repo").write_text("")
    assert convert._source_dir("ns/repo") == str(tmp_path / "hub")
    assert asked[-1] == "ns/repo"


@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize(
    "one_scale_per",
    ["row", "tensor", "block", "exponent", "int8", "int8 zero", "int8 one zero"],
)
def test_experts_of_an_fp8_export_are_multiplied_by_their_scales(
    tmp_path, cache_root, prefix, one_scale_per
):
    src = tmp_path / "export"
    os.makedirs(src)
    quantization = {"quant_method": "compressed-tensors"}
    with open(src / "config.json", "w") as f:
        json.dump({"model_type": "deepseek_v41", "quantization_config": quantization}, f)
    generator, want, stored = torch.Generator().manual_seed(0), {}, {}
    for expert in range(2):
        for which, shape in (("w1", (6, 4)), ("w3", (6, 4)), ("w2", (4, 6))):
            weight = torch.randn(shape, generator = generator)
            zero = None
            if one_scale_per == "row" or one_scale_per.startswith("int8"):
                scale = weight.abs().amax(1, keepdim = True)
            elif one_scale_per == "tensor":
                scale = weight.abs().max()[None]
            else:
                scale = weight.reshape(shape[0] // 2, 2, shape[1] // 2, 2).abs().amax((1, 3))
            scale = (scale / 448).to(torch.bfloat16)
            if one_scale_per == "exponent":
                scale = scale.float().log2().ceil()
                saved, scale = (scale + 127).to(torch.uint8), scale.exp2()
            else:
                saved = scale
            full = scale.float()
            if full.dim() == 2 and full.shape[1] > 1:
                full = full.repeat_interleave(2, 0).repeat_interleave(2, 1)
            if one_scale_per.startswith("int8"):
                saved = full = saved.float() * 448 / 100
                rows = (1,) if one_scale_per == "int8 one zero" else (shape[0], 1)
                zero = torch.full(rows, 27 if "zero" in one_scale_per else 0)
                codes = ((weight / full).round() + zero).to(torch.int8)
            else:
                codes = (weight / full).to(torch.float8_e4m3fn)
            numbers = codes.float() - (0 if zero is None else zero)
            want[expert, which] = (numbers * full).to(torch.bfloat16)
            name = f"{prefix}layers.0.ffn.experts.{expert}.{which}.weight"
            stored.update({name: codes, name + "_scale": saved})
            if "zero" in one_scale_per:
                stored[name + "_zero_point"] = zero.to(torch.int8)
    # Transformers decodes the other layers, so they and the quantization config stay as they are.
    linear = {
        "weight": torch.arange(24, dtype = torch.int8).view(6, 4),
        "weight_scale": torch.rand(6, 1).to(torch.bfloat16),
        "weight_zero_point": torch.ones(6, 1, dtype = torch.int8),
    }
    stored.update({f"{prefix}layers.0.attn.wo_b.{kind}": x for kind, x in linear.items()})
    shards = {
        "a.safetensors": {k: v for k, v in stored.items() if k.endswith(".weight")},
        "b.safetensors": {k: v for k, v in stored.items() if not k.endswith(".weight")},
    }
    for shard, tensors in shards.items():
        safetensors_torch.save_file(tensors, str(src / shard))
    with open(src / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: shard for shard, x in shards.items() for k in x}}, f)

    made = convert.convert_released_checkpoint(str(src))
    tensors = _read_converted(made)

    experts = "model.layers.0.mlp.experts."
    for kind, x in linear.items():
        got = tensors.pop(f"model.layers.0.self_attn.o_b_proj.{kind}")
        assert got.dtype == x.dtype and torch.equal(got, x)
    with open(os.path.join(made, "config.json")) as f:
        assert json.load(f)["quantization_config"] == quantization
    assert set(tensors) == {experts + "gate_up_proj", experts + "down_proj"}
    for expert in range(2):
        gate_up = torch.cat([want[expert, "w1"], want[expert, "w3"]])
        assert torch.equal(tensors[experts + "gate_up_proj"][expert], gate_up)
        assert torch.equal(tensors[experts + "down_proj"][expert], want[expert, "w2"])

    marker = os.path.join(made, ".unsloth_converted")
    finished = os.stat(marker).st_mtime_ns
    assert convert.convert_released_checkpoint(str(src)) == made
    assert os.stat(marker).st_mtime_ns == finished
    open(marker, "w").close()
    assert convert.convert_released_checkpoint(str(src)) == made and os.path.getsize(marker) > 0
