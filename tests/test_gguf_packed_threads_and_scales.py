# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import threading

import numpy as np
import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _q8_linear(rows = 64, cols = 256):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(0).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    raw[:, 0:2] = np.array([0.01], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.float32)


def test_torch_checkpoint_in_another_thread_does_not_keep_this_threads_decode(monkeypatch):
    import torch.utils.checkpoint as torch_checkpoint

    assert gp._mirror_torch_checkpoint()
    monkeypatch.setattr(gp, "_RECOMPUTE_REUSE", True)
    module = _q8_linear()
    ops = gp.gguf_ops()
    calls = {"dequantize": 0, "linear": 0}
    real = {name: getattr(ops, name) for name in calls}

    def counted(name):
        def call(*args, **kwargs):
            calls[name] += 1
            return real[name](*args, **kwargs)

        return call

    for name in calls:
        monkeypatch.setattr(ops, name, counted(name))
    inside, release, errors = threading.Event(), threading.Event(), []

    def hold(t):
        inside.set()
        release.wait(30)
        return t.sin()

    def other_thread():
        try:
            x = torch.randn(4, requires_grad = True)
            torch_checkpoint.checkpoint(hold, x, use_reentrant = False).sum().backward()
        except Exception as error:  # pragma: no cover
            errors.append(error)

    thread = threading.Thread(target = other_thread)
    thread.start()
    try:
        assert inside.wait(30)
        assert gp._IN_TORCH_CHECKPOINT[0] is True
        x = torch.randn(3, 256, requires_grad = True)
        y = module(x)
    finally:
        release.set()
        thread.join(30)
    assert not errors
    assert calls == {"dequantize": 0, "linear": 1}, calls
    y.sum().backward()
    assert gp._TORCH_CHECKPOINT_DEPTH[0] == 0 and gp._IN_TORCH_CHECKPOINT[0] is False


def _require_packed_load():
    reason = gp.gguf_packed_supported()
    if reason is not None:
        pytest.skip(reason = f"gguf_packed_load refuses this transformers: {reason}")


def _quantizer_state():
    import transformers.integrations.gguf.gguf_config_mapping as config_module
    import transformers.quantizers.quantizer_gguf as quantizer_module
    return quantizer_module.GgufHfQuantizer.read_header, dict(config_module.GGUF_CONFIG_ARCHS)


def test_overlapping_packed_loads_keep_the_patches_until_the_last_ends():
    _require_packed_load()
    original = _quantizer_state()
    first, second = gp.gguf_packed_load(), gp.gguf_packed_load()
    first.__enter__()
    patched = _quantizer_state()
    assert patched[0] is not original[0] and len(patched[1]) > len(original[1])
    second.__enter__()
    first.__exit__(None, None, None)
    assert _quantizer_state() == patched
    second.__exit__(None, None, None)
    assert _quantizer_state() == original
    assert gp._SCAN_GGUF_SPLITS.get() == 0
    with gp.gguf_packed_load():
        inner = _quantizer_state()
        with gp.gguf_packed_load():
            pass
        assert _quantizer_state() == inner and inner[0] is not original[0]
    assert _quantizer_state() == original
    first, second = gp._extra_gguf_config_archs(), gp._extra_gguf_config_archs()
    first.__enter__()
    with_extra = _quantizer_state()[1]
    second.__enter__()
    first.__exit__(None, None, None)
    assert _quantizer_state()[1] == with_extra
    second.__exit__(None, None, None)
    assert _quantizer_state() == original


def test_split_reads_outlive_an_overlapping_packed_load():
    _require_packed_load()
    import transformers.integrations.gguf as package
    from transformers.quantizers.quantizer_gguf import GgufHfQuantizer

    def reads_every_part():
        return (
            hasattr(package.read_gguf_metadata, "_unsloth_every_part"),
            GgufHfQuantizer.get_state_dict.__name__ == "get_state_dict"
            and GgufHfQuantizer.get_state_dict.__module__ == gp.__name__,
        )

    # Each packed scope opens before the dense load, and closes while that one runs.
    for scope in (gp._extra_gguf_config_archs, gp.gguf_packed_load):
        with gp._gguf_metadata_memo():
            pass
        packed = scope()
        packed.__enter__()
        with gp._gguf_metadata_memo(), gp.reading_whole_gguf():
            packed.__exit__(None, None, None)
            assert reads_every_part() == (True, True), scope


def test_overlapping_packed_load_failure_restores():
    _require_packed_load()
    original = _quantizer_state()
    with pytest.raises(RuntimeError, match = "boom"):
        with gp.gguf_packed_load():
            raise RuntimeError("boom")
    assert _quantizer_state() == original


def _header(*tensors):
    reader = pytest.importorskip(
        "transformers.integrations.gguf.reader",
        reason = "the fast GGUF header reader needs transformers 5",
    )
    GgufHeader, TensorInfo = reader.GgufHeader, reader.TensorInfo

    infos, offset = [], 0
    for name, shape in tensors:
        nbytes = 4 * int(np.prod(shape))
        infos.append(TensorInfo(name, tuple(shape), 0, offset, nbytes))
        offset += nbytes
    return GgufHeader("model.gguf", "qwen35", tuple(infos), 0)


@pytest.mark.parametrize(
    "fused, first, second, extra",
    [
        ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", ()),
        ("attn_qkv_gate", "attn_qkv", "attn_gate", (("blk.0.ssm_out.weight", (16, 6)),)),
    ],
)
def test_fused_tensor_scale_goes_with_both_halves(fused, first, second, extra):
    header = _header(
        (f"blk.0.{fused}.weight", (10, 16)),
        (f"blk.0.{fused}.scale", (1,)),
        *extra,
    )
    scale = next(i for i in header.tensors if i.name.endswith(".scale"))
    split = gp._split_fused_gguf_tensors(header)
    scales = gp._weight_scale_tensors(split)
    assert set(scales) == {f"blk.0.{first}.weight", f"blk.0.{second}.weight"}, scales
    for info in scales.values():
        assert (info.offset, info.nbytes, info.shape) == (scale.offset, scale.nbytes, scale.shape)
        # read_header finds each split scale's shard via the fused tensor's scale
        assert gp._fused_source_name(info.name) == f"blk.0.{fused}.scale"
    assert gp._fused_source_name(f"blk.0.{first}.weight") == f"blk.0.{fused}.weight"


def test_fused_tensor_scale_of_unknown_layout_is_refused():
    # A per-row scale isn't a layout the loader folds: refuse it rather than silently drop it.
    header = _header(
        ("blk.0.ssm_beta_alpha.weight", (10, 16)), ("blk.0.ssm_beta_alpha.scale", (10,))
    )
    with pytest.raises(NotImplementedError, match = "weight scale"):
        gp._weight_scale_tensors(gp._split_fused_gguf_tensors(header))
