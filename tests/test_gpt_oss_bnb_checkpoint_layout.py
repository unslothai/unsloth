# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The bnb expert layout comes from tensor names, not from having a quantization_config."""

import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from real_accelerator import has_real_cuda

import unsloth  # noqa: F401  (patches before transformers)
from unsloth.models import loader_utils

BNB_QC = {"quant_method": "bitsandbytes", "load_in_4bit": True}
MXFP4_QC = {"quant_method": "mxfp4"}
P = "model.layers.0.mlp"

SPLIT = [
    f"{P}.experts.gate_up_projs.0.weight",
    f"{P}.experts.down_projs.0.weight",
    f"{P}.router.linear.weight",
]
# Fused experts packed to 4-bit with their quant state, as zoo's fused loader reads back.
FUSED_QS = [
    f"{P}.experts.gate_up_proj",
    f"{P}.experts.gate_up_proj.absmax",
    f"{P}.experts.gate_up_proj.quant_map",
    f"{P}.experts.down_proj",
    f"{P}.experts.down_proj.absmax",
    f"{P}.router.weight",
]
# Dense fused experts beside 4-bit attention (the unsloth/gpt-oss-20b-bnb-4bit layout).
FUSED_DENSE = [f"{P}.experts.gate_up_proj", f"{P}.experts.down_proj", f"{P}.router.weight"]
# Packed bytes without quant state, as save_pretrained writes for Unsloth's fused 4-bit experts.
FUSED_PACKED = FUSED_DENSE


def _tensors(names, packed):
    return {
        n: torch.zeros(4, 1, dtype = torch.uint8)
        if packed and n.endswith(("experts.gate_up_proj", "experts.down_proj"))
        else torch.zeros(2, 2, dtype = torch.bfloat16)
        for n in names
    }


def _single(
    tmp_path,
    names,
    packed = False,
):
    d = tmp_path / "ckpt"
    d.mkdir()
    save_file(_tensors(names, packed), str(d / "model.safetensors"))
    return str(d)


def _sharded(
    tmp_path,
    names,
    packed = False,
):
    d = tmp_path / "ckpt"
    d.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file(_tensors(names, packed), str(d / shard))
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in names}})
    )
    return str(d)


def _fused(config, path):
    return loader_utils.gpt_oss_checkpoint_has_fused_experts(config, path)


@pytest.mark.parametrize("write", [_single, _sharded])
def test_bnb_split_prequantized_is_not_fused(tmp_path, write):
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert _fused(cfg, write(tmp_path, SPLIT)) is False


@pytest.mark.parametrize("write", [_single, _sharded])
def test_bnb_fused_with_quant_state_is_fused(tmp_path, write):
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert _fused(cfg, write(tmp_path, FUSED_QS)) is True


@pytest.mark.parametrize("write", [_single, _sharded])
def test_bnb_dense_fused_experts_are_fused(tmp_path, write):
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert _fused(cfg, write(tmp_path, FUSED_DENSE)) is True


@pytest.mark.parametrize("write", [_single, _sharded])
def test_bnb_packed_fused_without_quant_state_refuses(tmp_path, write):
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    with pytest.raises(RuntimeError, match = "quantization state"):
        _fused(cfg, write(tmp_path, FUSED_PACKED, packed = True))


def test_mxfp4_and_unreadable_keep_the_config_rule(tmp_path):
    assert (
        _fused(SimpleNamespace(quantization_config = MXFP4_QC), _single(tmp_path, FUSED_DENSE))
        is False
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _fused(SimpleNamespace(quantization_config = BNB_QC), str(empty)) is None
    assert _fused(SimpleNamespace(quantization_config = BNB_QC), None) is False
    assert (
        loader_utils._gpt_oss_bnb_checkpoint_expert_layout({f"{P}.self_attn.q_proj.weight": "U8"})
        is None
    )
    assert _fused(SimpleNamespace(), str(empty)) is True
    assert _fused(None, str(empty)) is None


def test_sync_keeps_4bit_token_off_for_saved_fused_bnb(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gpt_oss,_load_in_4bit_")
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB4BIT_PATCHED", "0")
    loader_utils.sync_unsloth_model_name_bnb_flags(
        True,
        False,
        config = SimpleNamespace(quantization_config = BNB_QC),
        model_name = _single(tmp_path, FUSED_QS),
    )
    assert os.environ["UNSLOTH_MODEL_NAME"] == "gpt_oss,"


def test_hub_names_without_downloading_weights(monkeypatch):
    import huggingface_hub

    calls = []

    def no_weights(repo_id, filename, *args, **kwargs):
        calls.append((filename, kwargs.get("local_files_only")))
        if filename.endswith(".safetensors") and not kwargs.get("local_files_only"):
            raise AssertionError("downloaded weights")
        raise FileNotFoundError(filename)  # no index, weights not cached: header range read

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_weights)
    seen = []
    tensors = {n: SimpleNamespace(dtype = "BF16") for n in FUSED_DENSE}
    monkeypatch.setattr(
        huggingface_hub,
        "get_safetensors_metadata",
        lambda repo_id, **kw: seen.append(repo_id)
        or SimpleNamespace(
            weight_map = {n: "m" for n in FUSED_DENSE},
            files_metadata = {"m": SimpleNamespace(tensors = tensors)},
        ),
    )
    dtypes = loader_utils._checkpoint_tensor_dtypes("someone/gpt-oss-bnb")
    assert seen == ["someone/gpt-oss-bnb"] and dtypes == {n: "BF16" for n in FUSED_DENSE}
    assert calls == []
    assert (
        loader_utils._checkpoint_tensor_dtypes("someone/gpt-oss-bnb", local_files_only = True) is None
    )
    assert ("model.safetensors", True) in calls and seen == ["someone/gpt-oss-bnb"]


def _expert_weight(experts, name):
    import bitsandbytes.functional as bnbF

    w = getattr(experts, name)
    if getattr(w, "quant_state", None) is not None:
        return bnbF.dequantize_4bit(w.data, w.quant_state).float().cpu()
    return w.detach().float().cpu()


def _dense_expert_checkpoint(tensors_saved, original):
    """Dense originals must drop the quant state, else it is applied to dense bytes."""
    experts = ("experts.gate_up_proj", "experts.down_proj")
    replaced = [name for name in tensors_saved if name.endswith(experts)]
    tensors = {
        name: value
        for name, value in tensors_saved.items()
        if not any(name.startswith(f"{r}.") for r in replaced)
    }
    for name in replaced:
        tensors[name] = original[name]
    return tensors


def test_dense_expert_checkpoint_drops_replaced_quant_state():
    w = torch.zeros(1)
    q = f"{P}.experts.gate_up_proj"
    saved = {
        q: w,
        f"{q}.absmax": w,
        f"{q}.quant_map": w,
        f"{q}.nested_absmax": w,
        f"{q}.quant_state.bitsandbytes__nf4": w,
        f"{P}.experts.gate_up_proj_bias": w,
        "model.layers.0.self_attn.q_proj.weight": w,
        "model.layers.0.self_attn.q_proj.weight.absmax": w,
    }
    dense = torch.ones(2, 2)
    tensors = _dense_expert_checkpoint(saved, {q: dense})
    assert tensors[q] is dense
    assert set(tensors) == {
        q,
        f"{P}.experts.gate_up_proj_bias",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight.absmax",
    }


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU for bitsandbytes")
def test_reload_of_saved_fused_4bit_checkpoints(tmp_path):
    pytest.importorskip("bitsandbytes")
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = "trl-internal-testing/tiny-GptOssForCausalLM"
    ckpt = str(tmp_path / "bf16")
    ref = AutoModelForCausalLM.from_pretrained(src, dtype = torch.bfloat16)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if "experts" in name or "router" in name:
                param.normal_(0.0, 0.05)
    ref.save_pretrained(ckpt)
    AutoTokenizer.from_pretrained(src).save_pretrained(ckpt)
    del ref
    original = load_file(os.path.join(ckpt, "model.safetensors"))

    from unsloth import FastLanguageModel

    load = dict(max_seq_length = 64, load_in_4bit = True, dtype = torch.bfloat16)
    model, tokenizer = FastLanguageModel.from_pretrained(ckpt, **load)
    saved = str(tmp_path / "saved_4bit")
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    before = [
        {name: _expert_weight(layer.mlp.experts, name) for name in ("gate_up_proj", "down_proj")}
        for layer in model.model.layers
    ]
    del model
    torch.cuda.empty_cache()

    tensors_saved = load_file(os.path.join(saved, "model.safetensors"))

    dense = str(tmp_path / "dense_experts_4bit")
    os.makedirs(dense)
    for f in os.listdir(saved):
        if f != "model.safetensors":
            shutil.copy(os.path.join(saved, f), dense)
    tensors = _dense_expert_checkpoint(tensors_saved, original)
    save_file(tensors, os.path.join(dense, "model.safetensors"), metadata = {"format": "pt"})

    model, _ = FastLanguageModel.from_pretrained(dense, **load)
    for layer_idx, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        prefix = f"model.layers.{layer_idx}.mlp"
        assert not hasattr(mlp.experts, "gate_up_projs"), type(mlp.experts)
        router_w = mlp.router.linear.weight if hasattr(mlp.router, "linear") else mlp.router.weight
        torch.testing.assert_close(
            router_w.detach().float().cpu(), original[f"{prefix}.router.weight"].float()
        )
        for name in ("gate_up_proj", "down_proj"):
            got = _expert_weight(mlp.experts, name)
            want = original[f"{prefix}.experts.{name}"].float()
            if got.shape != want.shape:
                got = got.transpose(-1, -2)
            assert float((got - want).abs().max()) < 0.25 * float(want.abs().max()), (
                layer_idx,
                name,
            )
    del model
    torch.cuda.empty_cache()

    packed = tensors_saved["model.layers.0.mlp.experts.gate_up_proj"].dtype == torch.uint8
    if packed and "model.layers.0.mlp.experts.gate_up_proj.absmax" not in tensors_saved:
        with pytest.raises(RuntimeError, match = "quantization state"):
            FastLanguageModel.from_pretrained(saved, **load)
    else:
        model, _ = FastLanguageModel.from_pretrained(saved, **load)
        assert not hasattr(model.model.layers[0].mlp.experts, "gate_up_projs")
        for layer_idx, layer in enumerate(model.model.layers):
            for name, want in before[layer_idx].items():
                got = _expert_weight(layer.mlp.experts, name)
                assert torch.equal(got, want), (layer_idx, name)
        del model


def _variant(filename, variant):
    # transformers' _add_variant: model.safetensors -> model.fp16.safetensors.
    if not variant:
        return filename
    parts = filename.split(".")
    return ".".join(parts[:-1] + [variant, parts[-1]])


def _bin_sharded(
    tmp_path,
    names,
    variant = None,
):
    d = tmp_path / "ckpt"
    d.mkdir()
    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(_tensors(names, False), str(d / shard))
    index = _variant("pytorch_model.bin.index.json", variant)
    (d / index).write_text(json.dumps({"metadata": {}, "weight_map": {n: shard for n in names}}))
    return str(d)


@pytest.mark.parametrize("names, expected", [(FUSED_QS, True), (SPLIT, False)])
def test_bin_index_names_are_read(tmp_path, names, expected):
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert _fused(cfg, _bin_sharded(tmp_path, names)) is expected


@pytest.mark.parametrize("names, expected", [(FUSED_QS, True), (SPLIT, False)])
def test_lone_bin_names_are_read_without_an_index(tmp_path, names, expected):
    d = tmp_path / "ckpt"
    d.mkdir()
    torch.save(_tensors(names, False), str(d / "pytorch_model.bin"))
    assert _fused(SimpleNamespace(quantization_config = BNB_QC), str(d)) is expected


def test_lone_unreadable_bin_fails_closed(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    # Legacy (non zip) serialization cannot be memory mapped, so the names are unreadable.
    torch.save(
        _tensors(FUSED_QS, False),
        str(d / "pytorch_model.bin"),
        _use_new_zipfile_serialization = False,
    )
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    with pytest.raises(
        loader_utils.GptOssUnknownExpertLayoutError, match = "safe_serialization"
    ) as e:
        _fused(cfg, str(d))
    # The lone .bin outranks pytorch_model.bin.index.json, so the hint must not suggest adding one.
    assert "index" not in str(e.value)
    assert "Downloading" not in str(e.value)
    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(_tensors(FUSED_QS, False), str(d / shard))
    (d / "pytorch_model.bin.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in FUSED_QS}})
    )
    with pytest.raises(loader_utils.GptOssUnknownExpertLayoutError, match = "pytorch_model.bin"):
        _fused(cfg, str(d))
    os.remove(d / "pytorch_model.bin.index.json")
    os.remove(d / shard)
    # Unsloth's split pre-quantized repos are named *-unsloth-bnb-4bit.
    named = tmp_path / "gpt-oss-20b-unsloth-bnb-4bit"
    shutil.copytree(d, named)
    assert _fused(cfg, str(named)) is False


@pytest.mark.parametrize("write", [_single, _sharded, _bin_sharded])
def test_variant_files_are_read(tmp_path, write):
    path = write(tmp_path, FUSED_QS)
    for f in os.listdir(path):
        if f.startswith(("model.safetensors", "pytorch_model.bin.index")):
            os.rename(os.path.join(path, f), os.path.join(path, _variant(f, "fp16")))
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, path, variant = "fp16") is True


def test_sync_passes_variant(tmp_path, monkeypatch):
    path = _single(tmp_path, FUSED_QS)
    os.rename(os.path.join(path, "model.safetensors"), os.path.join(path, "model.fp16.safetensors"))
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gpt_oss,_load_in_4bit_")
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB4BIT_PATCHED", "0")
    loader_utils.sync_unsloth_model_name_bnb_flags(
        True,
        False,
        config = SimpleNamespace(quantization_config = BNB_QC),
        model_name = path,
        variant = "fp16",
    )
    assert os.environ["UNSLOTH_MODEL_NAME"] == "gpt_oss,"


def _hub(
    monkeypatch,
    files,
    exists = (),
):
    import huggingface_hub

    calls = []

    def download(repo_id, filename, *args, **kwargs):
        calls.append(filename)
        if filename in files:
            p = os.path.join(os.environ["TMPDIR"], "w17_hub_" + filename)
            with open(p, "w", encoding = "utf-8") as f:
                json.dump({"weight_map": files[filename]}, f)
            return p
        if not filename.endswith(".json") and not kwargs.get("local_files_only"):
            raise AssertionError(f"downloaded weights {filename}")
        raise FileNotFoundError(filename)

    def no_metadata(*a, **k):
        raise FileNotFoundError("no safetensors")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", no_metadata)
    monkeypatch.setattr(huggingface_hub, "file_exists", lambda repo, f, **k: f in exists)
    monkeypatch.setattr(loader_utils, "_hub_safetensors_header_dtypes", no_metadata, raising = False)
    monkeypatch.setattr(loader_utils, "_hub_live_commit", lambda *a, **k: None, raising = False)
    return calls


def test_hub_bin_index_and_variant_index(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    _hub(monkeypatch, {"pytorch_model.bin.index.json": {n: "x.bin" for n in FUSED_QS}})
    assert _fused(cfg, "someone/gpt-oss-bin") is True
    _hub(monkeypatch, {"model.safetensors.index.fp16.json": {n: "x" for n in FUSED_QS}})
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, "someone/gpt-oss-v", variant = "fp16")
        is True
    )


def test_hub_lone_bin_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    _hub(monkeypatch, {}, exists = ("pytorch_model.bin",))
    with pytest.raises(loader_utils.GptOssUnknownExpertLayoutError):
        _fused(cfg, "someone/gpt-oss-bin")
    assert _fused(cfg, "unsloth/gpt-oss-20b-unsloth-bnb-4bit") is False
    _hub(monkeypatch, {})  # nothing readable and no bin: unknown
    assert _fused(cfg, "someone/gpt-oss-none") is None


def _fused_bnb_tiny(tmp_path):
    from transformers import AutoConfig

    d = tmp_path / "fused_bnb"
    d.mkdir()
    config = AutoConfig.from_pretrained("trl-internal-testing/tiny-GptOssForCausalLM")
    config.quantization_config = dict(BNB_QC, bnb_4bit_compute_dtype = "float16")
    config.save_pretrained(str(d))
    save_file(_tensors(FUSED_QS, False), str(d / "model.safetensors"))
    return str(d)


@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_fused_bnb_checkpoint_refused_in_float16_without_load_in_4bit(tmp_path, load_in_4bit):
    from unsloth import FastLanguageModel
    with pytest.raises(NotImplementedError, match = "overflow"):
        FastLanguageModel.from_pretrained(
            _fused_bnb_tiny(tmp_path),
            max_seq_length = 64,
            load_in_4bit = load_in_4bit,
            dtype = torch.float16,
        )


def test_bin_index_packed_without_quant_state_refuses(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(_tensors(FUSED_PACKED, True), str(d / shard))
    (d / "pytorch_model.bin.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in FUSED_PACKED}})
    )
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    with pytest.raises(RuntimeError, match = "quantization state"):
        _fused(cfg, str(d))
    torch.save(_tensors(FUSED_DENSE, False), str(d / shard))
    assert _fused(cfg, str(d)) is True


def test_hub_bin_index_with_unknown_fused_dtype_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    _hub(monkeypatch, {"pytorch_model.bin.index.json": {n: "x.bin" for n in FUSED_PACKED}})
    with pytest.raises(loader_utils.GptOssUnknownExpertLayoutError, match = "dtype"):
        _fused(cfg, "someone/gpt-oss-bin")


def _both_formats(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    save_file(_tensors(SPLIT, False), str(d / "model.safetensors"))
    torch.save(_tensors(FUSED_QS, False), str(d / "pytorch_model.bin"))
    return str(d)


def test_use_safetensors_selects_the_probed_file(tmp_path):
    path = _both_formats(tmp_path)
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, path) is False
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, path, use_safetensors = True) is False
    )
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, path, use_safetensors = False) is True
    )


def test_sync_passes_use_safetensors(tmp_path, monkeypatch):
    path = _both_formats(tmp_path)
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gpt_oss,_load_in_4bit_")
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB4BIT_PATCHED", "0")
    loader_utils.sync_unsloth_model_name_bnb_flags(
        True,
        False,
        config = SimpleNamespace(quantization_config = BNB_QC),
        model_name = path,
        use_safetensors = False,
    )
    assert os.environ["UNSLOTH_MODEL_NAME"] == "gpt_oss,"


def test_loader_forwards_use_safetensors_to_the_probe(tmp_path, monkeypatch):
    from unsloth import FastLanguageModel
    from unsloth.models import loader

    seen = []

    def probe(
        config,
        model_name = None,
        **kwargs,
    ):
        seen.append(kwargs.get("use_safetensors"))
        return True

    monkeypatch.setattr(loader, "gpt_oss_checkpoint_has_fused_experts", probe)
    with pytest.raises(NotImplementedError, match = "overflow"):
        FastLanguageModel.from_pretrained(
            _fused_bnb_tiny(tmp_path),
            max_seq_length = 64,
            load_in_4bit = True,
            dtype = torch.float16,
            use_safetensors = False,
        )
    assert seen and all(v is False for v in seen)


def _single_beside_stale_index(tmp_path, single, stale, index, keep_shard):
    # Non-sharded save over a sharded one: old index kept, transformers loads model.safetensors.
    d = tmp_path / "ckpt"
    d.mkdir()
    save_file(_tensors(single, False), str(d / "model.safetensors"))
    if index == "model.safetensors.index.json":
        shard = "model-00001-of-00002.safetensors"
        if keep_shard:
            save_file(_tensors(stale, False), str(d / shard))
    else:
        shard = "pytorch_model-00001-of-00002.bin"
        if keep_shard:
            torch.save(_tensors(stale, False), str(d / shard))
    (d / index).write_text(json.dumps({"metadata": {}, "weight_map": {n: shard for n in stale}}))
    return str(d)


def _transformers_resolved_checkpoint_files(path):
    # The private signature differs between 4.57.x and 5.x, so bind by name.
    import inspect

    from transformers.modeling_utils import _get_resolved_checkpoint_files

    known = dict(
        pretrained_model_name_or_path = path,
        subfolder = "",
        variant = None,
        gguf_file = None,
        from_tf = False,
        from_flax = False,
        use_safetensors = None,
        cache_dir = None,
        force_download = False,
        proxies = None,
        local_files_only = False,
        token = None,
        user_agent = None,
        revision = "main",
        commit_hash = None,
        is_remote_code = False,
        transformers_explicit_filename = None,
        download_kwargs = None,
        tqdm_class = None,
    )
    kwargs = {}
    for name, param in inspect.signature(_get_resolved_checkpoint_files).parameters.items():
        if name in known:
            kwargs[name] = known[name]
        elif param.default is inspect.Parameter.empty:
            pytest.skip(
                reason = f"transformers resolver cross-check only: new required parameter {name!r}"
            )
    files, _ = _get_resolved_checkpoint_files(**kwargs)
    return files


@pytest.mark.parametrize("index", ["model.safetensors.index.json", "pytorch_model.bin.index.json"])
@pytest.mark.parametrize("keep_shard", [True, False])
@pytest.mark.parametrize(
    "single, stale, expected",
    [(SPLIT, FUSED_DENSE, False), (FUSED_DENSE, SPLIT, True)],
    ids = ["split_single", "fused_single"],
)
def test_single_safetensors_wins_over_a_stale_index(
    tmp_path, index, keep_shard, single, stale, expected
):
    path = _single_beside_stale_index(tmp_path, single, stale, index, keep_shard)
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, path) is expected
    files = _transformers_resolved_checkpoint_files(path)
    assert [os.path.basename(f) for f in files] == ["model.safetensors"]


def test_lone_bin_wins_over_a_bin_index(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    torch.save(_tensors(SPLIT, False), str(d / "pytorch_model.bin"))
    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(_tensors(FUSED_DENSE, False), str(d / shard))
    (d / "pytorch_model.bin.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in FUSED_DENSE}})
    )
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, str(d)) is False


def test_offline_cached_single_safetensors_wins_over_cached_index(monkeypatch, tmp_path):
    import huggingface_hub

    single = tmp_path / "model.safetensors"
    save_file(_tensors(SPLIT, False), str(single))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {n: "gone.safetensors" for n in FUSED_DENSE}}))
    cached = {"model.safetensors": str(single), "model.safetensors.index.json": str(index)}

    def download(repo_id, filename, *args, **kwargs):
        if filename in cached:
            return cached[filename]
        raise FileNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(
            cfg, "someone/gpt-oss-bnb", local_files_only = True
        )
        is False
    )


def test_online_probe_ignores_a_stale_cached_single_file(monkeypatch, tmp_path):
    """Online, a stale cached model.safetensors must not decide the layout of a moved branch."""
    import huggingface_hub

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(k, raising = False)
    stale = str(tmp_path / "stale_model.safetensors")
    save_file(_tensors(SPLIT, packed = True), stale)
    old, new = "a" * 40, "b" * 40
    index = str(tmp_path / "index.json")
    with open(index, "w", encoding = "utf-8") as f:
        json.dump({"weight_map": {n: "model-00001-of-00001.safetensors" for n in FUSED_QS}}, f)

    def download(
        repo_id,
        filename,
        *args,
        revision = None,
        local_files_only = False,
        **kwargs,
    ):
        if filename == "model.safetensors" and local_files_only and revision in (None, "main", old):
            return stale
        if filename == "model.safetensors.index.json" and revision == new:
            return index
        raise FileNotFoundError(filename)

    def header(
        repo_id,
        filename,
        revision = None,
        token = None,
    ):
        if filename.endswith("model-00001-of-00001.safetensors") and revision == new:
            return {n: "U8" for n in FUSED_QS}
        raise FileNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(loader_utils, "_hub_safetensors_header_dtypes", header)
    monkeypatch.setattr(loader_utils, "_hub_live_commit", lambda repo, revision, token: new)
    cfg = SimpleNamespace(quantization_config = BNB_QC)
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(cfg, "someone/gpt-oss", subfolder = "sub")
        is True
    )
    assert (
        loader_utils.gpt_oss_checkpoint_has_fused_experts(
            cfg, "someone/gpt-oss", subfolder = "sub", local_files_only = True
        )
        is False
    )


STORED_IN_4BIT = "is stored in 4-bit, so it loads in 4-bit"


def _asked_4bit(
    path,
    quantization_config,
    monkeypatch,
    load_in_4bit = False,
    bitsandbytes = True,
    **asked,
):
    """If the 4-bit expert classes are chosen. Any later stop installs them for all following tests."""
    from transformers import AutoConfig

    from unsloth import FastLanguageModel
    from unsloth.models import loader

    class Loading(Exception):
        pass

    def stop(*args, **kwargs):
        raise Loading(os.environ["UNSLOTH_MODEL_NAME"])

    config = AutoConfig.from_pretrained("trl-internal-testing/tiny-GptOssForCausalLM")
    if quantization_config is not None:
        config.quantization_config = dict(quantization_config)
        if quantization_config.get("load_in_4bit"):
            config.quantization_config["bnb_4bit_compute_dtype"] = "bfloat16"
    config.save_pretrained(path)
    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", bitsandbytes)
    monkeypatch.setattr(loader, "is_bfloat16_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(loader, "resolve_fp8_lora", lambda recipe, **kwargs: recipe)
    monkeypatch.setattr(loader, "patch_loss_functions", stop)
    with pytest.raises(Loading) as loading:
        FastLanguageModel.from_pretrained(
            path, max_seq_length = 64, load_in_4bit = load_in_4bit, **asked
        )
    name = loading.value.args[0]
    assert "gpt_oss" in name
    return "_load_in_4bit_" in name


ROUTER_ONLY = [f"{P}.router.weight"]


@pytest.mark.parametrize(
    "names, asked, loads_in_4bit",
    [
        (SPLIT, {}, True),
        (SPLIT, {"dtype": torch.float32}, True),
        (SPLIT, {"load_in_8bit": True}, False),
        (SPLIT, {"load_in_16bit": True}, False),
        (SPLIT, {"full_finetuning": True}, False),
        (SPLIT, {"load_in_fp8": True}, False),
        (SPLIT, {"float8_training": "fp8_lora"}, False),
        (FUSED_QS, {"dtype": torch.bfloat16}, False),
        (ROUTER_ONLY, {}, False),
    ],
)
def test_one_4bit_linear_per_expert_loads_in_4bit_without_the_flag(
    tmp_path, monkeypatch, capsys, names, asked, loads_in_4bit
):
    """Only Unsloth's 4-bit expert classes can read these tensors."""
    path = _single(tmp_path, names)
    assert _asked_4bit(path, BNB_QC, monkeypatch, **asked) is loads_in_4bit
    assert (STORED_IN_4BIT in capsys.readouterr().out) is loads_in_4bit


def test_unreadable_names_do_not_load_in_4bit(tmp_path, monkeypatch, capsys):
    """A fused file whose names could not be read would get random split experts."""
    monkeypatch.setattr(loader_utils, "_checkpoint_tensor_dtypes", lambda *args, **kwargs: None)
    assert _asked_4bit(_single(tmp_path, FUSED_QS), BNB_QC, monkeypatch) is False
    assert STORED_IN_4BIT not in capsys.readouterr().out


@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_unusable_bitsandbytes_stays_off(tmp_path, monkeypatch, capsys, load_in_4bit):
    path = _single(tmp_path, SPLIT)
    asked = dict(load_in_4bit = load_in_4bit, bitsandbytes = False)
    assert _asked_4bit(path, BNB_QC, monkeypatch, **asked) is False
    assert STORED_IN_4BIT not in capsys.readouterr().out


@pytest.mark.parametrize(
    "quantization_config",
    [None, MXFP4_QC, {"quant_method": "bitsandbytes", "load_in_8bit": True}],
)
def test_other_gpt_oss_files_do_not_load_in_4bit(
    tmp_path, monkeypatch, capsys, quantization_config
):
    path = _single(tmp_path, SPLIT)
    assert _asked_4bit(path, quantization_config, monkeypatch) is False
    assert STORED_IN_4BIT not in capsys.readouterr().out
