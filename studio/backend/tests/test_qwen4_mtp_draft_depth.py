# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 drafts MTP depth 2 on GPU and CPU alike (CPU was 3) when nothing names one. It is identified by its
sampling-defaults family (id / repo / path) or a GGUF general.name starting with Qwen4, never by the qwen4exp
architecture alone, which Qwen3.8-Flash-Next shares; that model and other families keep 2 on GPU / 3 on CPU.
A user depth still wins. The launch argv, the load pricing and the memory estimate use the same default."""

from __future__ import annotations

import base64
import hashlib
import os
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402
import test_llama_cpp_placement as _placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402
    _hybrid_reserve_backend,
    _recorded_mtp_reserve_and_callbacks,
)
from test_memory_estimate import ri  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

# Fixtures resolve by module name.
_discrete_linux_host = _placement._discrete_linux_host
_moe_cache_host = _placement._moe_cache_host
_pinned_host_ram = _placement._pinned_host_ram

QWEN4_N = lc._QWEN4_MTP_DRAFT_N_MAX

# Same id shapes as test_qwen4_sampling_defaults.py.
QWEN4_IDS = [
    "org/qwen4-test",
    "org/qwen4-test-gguf",
    "org/qwen4_moe-test",
    "org/qwen4-test-gguf:variant",
    "/home/u/.cache/huggingface/hub/models--org--qwen4-test-gguf/snapshots/deadbeef",
    "/data/models/qwen4-test-gguf/qwen4-test.gguf",
    "org/Qwen4-test-GGUF",
    "/models/Qwen4-test-Q4.gguf",
    "Qwen4-test-Q4.gguf",
]
FLASH_NEXT_IDS = [
    "org/qwen3.8-flash-next-test-gguf",
    "ORG/Qwen3.8-Flash-Next-Test-GGUF",
    "/data/models/qwen3.8-flash-next-test-gguf/qwen3.8-flash-next-test.gguf",
    "Qwen3.8-Flash-Next-test-Q4.gguf",
]


def test_qwen4_depth_is_two():
    assert QWEN4_N == 2


@pytest.mark.parametrize("has_gpu", [True, False])
@pytest.mark.parametrize("model_id", QWEN4_IDS)
def test_qwen4_ids_get_the_fixed_depth_on_every_platform(model_id, has_gpu):
    assert lc._mtp_default_draft_n_max(has_gpu, (model_id,)) == QWEN4_N


@pytest.mark.parametrize("has_gpu", [True, False])
@pytest.mark.parametrize("header", ["Qwen4 Test", "qwen4-test"])
def test_a_qwen4_gguf_name_gets_the_fixed_depth(header, has_gpu):
    assert lc._mtp_default_draft_n_max(has_gpu, ("/models/model.gguf",), (header,)) == QWEN4_N


@pytest.mark.parametrize("model_id", FLASH_NEXT_IDS)
def test_flash_next_ids_keep_the_platform_default(model_id):
    assert lc._mtp_default_draft_n_max(True, (model_id,)) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,)) == 3
    # Another family's name vetoes a stray qwen4 path component or header.
    assert lc._mtp_default_draft_n_max(True, (model_id, "/data/qwen4-runs/x.gguf")) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,), ("Qwen4 Test",)) == 3


def test_a_flash_next_gguf_name_keeps_the_platform_default():
    names = ("/data/qwen4-runs/model.gguf",)
    assert lc._mtp_default_draft_n_max(True, names, ("Qwen3.8 Flash Next Test",)) == 2
    assert lc._mtp_default_draft_n_max(False, (), ("Qwen3.8-Flash-Next-Test",)) == 3


@pytest.mark.parametrize("model_id", ["org/qwen3.5-35b-a3b-gguf", "org/some-model", None])
def test_other_models_keep_the_platform_default(model_id):
    assert lc._mtp_default_draft_n_max(True, (model_id,)) == 2
    assert lc._mtp_default_draft_n_max(False, (model_id,)) == 3


def test_inkling2_dspark_default_is_unchanged():
    assert lc._dspark_default_draft_n_max("inkling2") == 2
    assert lc._dspark_default_draft_n_max("qwen4exp") == 3


def _mtp_flags(
    monkeypatch,
    model_id,
    *,
    gpus,
    spec_draft_n_max = None,
    extra_args = None,
):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1  # an embedded MTP head
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = extra_args,
        model_identifier = model_id,
        model_path = None,
        gpus = gpus,
        binary = "/fake/llama-server",
    )
    return backend, flags


def _depth(flags):
    return int(flags[flags.index("--spec-draft-n-max") + 1])


@pytest.mark.parametrize("gpus", [True, False])
def test_launch_flags_draft_the_qwen4_depth_on_gpu_and_cpu(monkeypatch, gpus):
    _backend, flags = _mtp_flags(monkeypatch, "org/qwen4-test-gguf", gpus = gpus)
    assert "draft-mtp" in flags
    assert _depth(flags) == QWEN4_N


@pytest.mark.parametrize("gpus,expected", [(True, 2), (False, 3)])
def test_launch_flags_keep_flash_next_on_the_platform_default(monkeypatch, gpus, expected):
    # Same qwen4exp architecture, different model: today's depth.
    _backend, flags = _mtp_flags(monkeypatch, "org/qwen3.8-flash-next-test-gguf", gpus = gpus)
    assert _depth(flags) == expected


def test_launch_flags_honor_the_request_field_for_qwen4(monkeypatch):
    backend, flags = _mtp_flags(monkeypatch, "org/qwen4-test-gguf", gpus = True, spec_draft_n_max = 3)
    assert _depth(flags) == 3
    assert backend.spec_draft_n_max == 3


def _qwen4_reserve_backend(tmp_path, header_names):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf, _sidecar = _hybrid_reserve_backend(tmp_path)
    read = backend._read_gguf_metadata

    def read_metadata(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._gguf_general_names = header_names

    backend._read_gguf_metadata = read_metadata
    return backend, gguf


def _launched_and_priced(
    tmp_path,
    model_id,
    header_names = (),
    n_ctx = 8192,
    amd_apu = False,
    **load_kwargs,
):
    """The launched --spec-draft-n-max (last wins) and the MTP reserve the fit was asked to hold back."""
    backend, gguf = _qwen4_reserve_backend(tmp_path, header_names)
    # The placement harness pins a non-APU host on the instance.
    backend._amd_apu_wants_unified_memory = lambda *_a, **_kw: amd_apu
    launched = {}
    import test_llama_cpp_placement as placement

    real_launch = placement._launch

    def spy_launch(*args, **kwargs):
        result = real_launch(*args, **kwargs)
        launched.update(result)
        return result

    placement._launch = spy_launch
    try:
        charged, _fns = _recorded_mtp_reserve_and_callbacks(
            backend,
            gguf,
            model_identifier = model_id,
            n_ctx = n_ctx,
            n_parallel = 4,
            speculative_type = "mtp",
            **load_kwargs,
        )
    finally:
        placement._launch = real_launch
    assert backend._mamba_recurrent_state_bytes(n_parallel = 4) > 0
    cmd = launched["cmd"]
    depth = int(cmd[len(cmd) - 1 - cmd[::-1].index("--spec-draft-n-max") + 1])
    return depth, set(charged)


Q4 = "org/qwen4-test-gguf"
FLASH = "org/qwen3.8-flash-next-test-gguf"


def _priced_at(
    tmp_path,
    model_id,
    n,
    n_ctx = 8192,
    amd_apu = False,
):
    depth, charged = _launched_and_priced(
        tmp_path / f"pin{n}_{n_ctx}",
        model_id,
        n_ctx = n_ctx,
        amd_apu = amd_apu,
        spec_draft_n_max = n,
    )
    assert depth == n
    return charged


def test_qwen4_launch_and_pricing_share_the_default_depth(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    depth, charged = _launched_and_priced(tmp_path / "default", Q4)
    assert depth == QWEN4_N
    assert charged == _priced_at(tmp_path, Q4, QWEN4_N)
    # The rollback state is priced per drafted token, so a deeper default would cost more.
    assert charged != _priced_at(tmp_path, Q4, 3)


def test_a_qwen4_gguf_name_alone_sets_the_launch_depth(tmp_path):
    depth, _charged = _launched_and_priced(
        tmp_path / "header", "test", header_names = ("Qwen4 Test",)
    )
    assert depth == QWEN4_N


def test_flash_next_launch_and_pricing_keep_the_gpu_default(tmp_path):
    depth, charged = _launched_and_priced(
        tmp_path / "default", FLASH, header_names = ("Qwen3.8 Flash Next Test",)
    )
    assert depth == 2
    assert charged == _priced_at(tmp_path, FLASH, 2)


def test_qwen4_request_field_wins_over_the_default(tmp_path):
    depth, _charged = _launched_and_priced(tmp_path / "field", Q4, spec_draft_n_max = 3)
    assert depth == 3


def test_qwen4_extras_depth_wins_over_the_default(tmp_path):
    depth, charged = _launched_and_priced(
        tmp_path / "extras", Q4, extra_args = ["--spec-draft-n-max", "3"]
    )
    assert depth == 3
    assert charged == _priced_at(tmp_path, Q4, 3)


@pytest.mark.parametrize("gpu_count", [1, 0])
def test_memory_estimate_uses_the_qwen4_default(monkeypatch, gpu_count):
    monkeypatch.setattr(
        ri.LlamaCppBackend, "_effective_gpu_count", classmethod(lambda cls: gpu_count)
    )
    config = SimpleNamespace(gguf_dspark_file = None)
    drafter = "/tmp/mtp-model.gguf"

    def est(
        model_id,
        requested = None,
        extras = (),
        header_names = (),
    ):
        return ri._estimate_draft_n_max(
            config,
            drafter,
            requested = requested,
            extras = list(extras),
            model_names = (model_id, "/tmp/model.gguf"),
            header_names = header_names,
        )

    platform = 2 if gpu_count else 3
    assert est(Q4) == QWEN4_N
    assert est("test", header_names = ("Qwen4 Test",)) == QWEN4_N
    assert est(FLASH) == platform
    assert est(FLASH, header_names = ("Qwen3.8 Flash Next Test",)) == platform
    assert est("org/qwen3.5-35b-a3b-gguf") == platform
    assert est(Q4, requested = 3) == 3
    assert est(Q4, extras = ["--spec-draft-n-max", "3"]) == 3


# Split across GPUs: one drafted token.


def test_split_depth_is_one():
    assert lc._QWEN4_SPLIT_MTP_DRAFT_N_MAX == 1


def _split_flags(
    monkeypatch,
    model_id,
    *,
    split,
    spec_draft_n_max = None,
):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = None,
        model_identifier = model_id,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        split_across_gpus = split,
    )
    return backend, flags


@pytest.mark.parametrize("split,expected", [(True, 1), (False, QWEN4_N)])
def test_qwen4_drafts_one_token_when_split_across_gpus(monkeypatch, split, expected):
    _backend, flags = _split_flags(monkeypatch, Q4, split = split)
    assert _depth(flags) == expected


@pytest.mark.parametrize("model_id", [FLASH, "org/qwen3.5-35b-a3b-gguf", "org/some-model"])
def test_other_models_keep_their_depth_when_split(monkeypatch, model_id):
    _backend, flags = _split_flags(monkeypatch, model_id, split = True)
    assert _depth(flags) == 2


def test_a_user_depth_wins_over_the_split_depth(monkeypatch):
    backend, flags = _split_flags(monkeypatch, Q4, split = True, spec_draft_n_max = 3)
    assert _depth(flags) == 3
    assert backend.spec_draft_n_max == 3


def _two_gpu_launch_depth(
    tmp_path,
    model_id,
    gpus,
    *,
    vulkan = False,
    **load_kwargs,
):
    backend, gguf = _qwen4_reserve_backend(tmp_path, ())
    if vulkan:
        backend._is_vulkan_backend = lambda _binary = None: True
    backend._select_gpus = lambda *args, **kwargs: (list(gpus), False)
    backend._select_gpus_split_aware = lambda *args, **kwargs: (list(gpus), False)
    import test_llama_cpp_placement as placement

    cmd = placement._launch(
        backend,
        gguf,
        model_identifier = model_id,
        n_ctx = 8192,
        n_parallel = 4,
        speculative_type = "mtp",
        **load_kwargs,
    )["cmd"]
    return int(cmd[len(cmd) - 1 - cmd[::-1].index("--spec-draft-n-max") + 1])


@pytest.mark.parametrize(
    "model_id,gpus,expected",
    [(Q4, (0, 1), 1), (Q4, (0,), QWEN4_N), (FLASH, (0, 1), 2)],
    ids = ["qwen4_two_gpus", "qwen4_one_gpu", "flash_next_two_gpus"],
)
def test_the_launch_drafts_one_token_only_for_a_split_qwen4(tmp_path, model_id, gpus, expected):
    assert _two_gpu_launch_depth(tmp_path, model_id, gpus) == expected


def test_a_user_depth_wins_on_a_split_launch(tmp_path):
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1), spec_draft_n_max = 3) == 3


def test_a_rocm_split_launch_drafts_one_token(tmp_path, monkeypatch):
    monkeypatch.setattr(lc.LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1)) == 1


def test_a_vulkan_split_launch_keeps_the_default_depth(tmp_path):
    assert _two_gpu_launch_depth(tmp_path, Q4, (0, 1), vulkan = True) == QWEN4_N


# blk.40.indexer.k_norm.weight (F32[128]) of unsloth/Qwen4-35B-A3B-GGUF at 252c8a4e (new) and 85a51187 (old).
_NEW_HEAD_NORM = zlib.decompress(
    base64.b64decode(
        "eNo1kEsuhEEUhe/AAizh3wELkL61BIkN1A4YGtZMo73aq1t0/II02qMJTYKogQSDTnoHysS4R8a+ym2DyrmPU+eee0XCs8ir"
        "iqQpkbGKSJ03Qe7IX1Q+5lVCj3xXJS2AByrxkLil4hfJ9+j3qXXBN/AEfAI7KkXmnsO5Akt7bpUcPXcGHqsMVsAvepf8ox9+"
        "ee/UhrxZ4hnwpyJpiZlN8m9yZrhH8NO4xTYYqd2DR2i18ZZ93dosuVYp9+Ex22Xunc13m3CppVzfgHcB0ivq/Md7AAM93zLv"
        "gRu4B+J1YjwUDdP38IR+d5naDpyO3SfC91sq09QjGGqmPcnOJRoOdKcj/zfEbdMp4c5V0cg3J474d+zu4afqSKtnOw64i+PG"
        "EV+pZn7yjIi3wH09/fE12+/fX0BnyF6xqX8iEaIx"
    )
)
_OLD_HEAD_NORM = zlib.decompress(
    base64.b64decode(
        "eNolkL1KQ0EQhQ/4Ivc9DNn7CLexsLuPYCnYLDYKGo1/iRp/Vgka/1FUooIu2GgjqW3cNzAPYOE3bDGcmTNnZs+slBoqn53k"
        "J6XZpvTalJ+yuiHB+zmnOHQqu05/8+C6U30IB44W6W+j/SLuiXf4gOYJ/sIpbYFHcJf0bIY8rNB/oKavY3YtgN/oBsQB+S/x"
        "Rg76Cu00OOE0RBd3yH+cij009sYH8enUx5d/QXvHPuudgPj1t8zcENfU+Ey8XeApoounOU9t5ojAPR6fpd2xQc+8bIKr8PsgE"
        "ezWR2bp64zooKcu0Inbxi20vKtzeO4NPZA3Anzq5NsDszWYeK9tf4HXgp7HZznI/1Wzr1qi5hbPvPAVd/N+46PdYH/I/rCM7"
        "ir7qtjn4WvzTy/2nWZa+e4SbkQu/nBs9RrRc//kTqB9"
    )
)
NEW_N = 3
_NORM = "blk.40.indexer.k_norm.weight"


def _gguf_str(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(
    path,
    tensors,
    *,
    alignment = None,
):
    """A GGUF v3 with a tokenizer array to skip and the given (name, ggml_type, dims, data) tensors."""
    kv = [_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("qwen4exp")]
    tokens = [f"tok{i}" for i in range(300)]
    kv.append(
        _gguf_str("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, len(tokens))
        + b"".join(map(_gguf_str, tokens))
    )
    if alignment is not None:
        kv.append(_gguf_str("general.alignment") + struct.pack("<II", 4, alignment))
    align = alignment or 32
    infos, blobs, offset = [], [], 0
    for name, ggml_type, dims, data in tensors:
        infos.append(
            _gguf_str(name)
            + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
            + struct.pack("<IQ", ggml_type, offset)
        )
        pad = -len(data) % align
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * (-len(head) % align)
    path.write_bytes(head + b"".join(blobs))
    return str(path)


def _head_gguf(
    path,
    norm = _NEW_HEAD_NORM,
    *,
    ggml_type = 0,
    dims = (128,),
    **kw,
):
    filler = ("blk.40.attn_q_norm.weight", 0, (256,), bytes(range(256)) * 4)
    return _write_gguf(path, [filler, (_NORM, ggml_type, dims, norm)], **kw)


_REAL_DRAFT_GPU_BACKEND = lc.LlamaCppBackend._mtp_draft_gpu_backend


def _draft_on(monkeypatch, family):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, binary = None: family
    )


def _vulkan_row(
    name,
    *,
    igpu = True,
    known = True,
):
    return {
        "index": 0,
        "free_mib": 1,
        "total_mib": 1,
        "is_igpu": igpu,
        "name": name,
        "type_known": known,
    }


STRIX_VK = _vulkan_row("Radeon 8060S Graphics (RADV GFX1151)")


def _vulkan_rows(monkeypatch, *rows):
    rows = [dict(r, index = i) for i, r in enumerate(rows)]
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda binary = None: rows)
    )


def _amd_apu(monkeypatch, present):
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "_amd_apu_wants_unified_memory",
        staticmethod(lambda gpu_indices = None: present),
    )


@pytest.fixture(autouse = True)
def _fresh_head_cache(monkeypatch):
    monkeypatch.delenv(lc._QWEN4_MTP_NEW_HEAD_ENV, raising = False)
    monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, str(NEW_N))
    # A discrete CUDA card unless a test names another GPU family, and no AMD APU or Apple Silicon whatever the host has.
    _draft_on(monkeypatch, "cuda")
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    _amd_apu(monkeypatch, False)
    _vulkan_rows(monkeypatch)
    cached = lc._qwen4_mtp_head_sha256
    cached.cache_clear()
    yield
    cached.cache_clear()


def test_the_fingerprints_are_the_published_heads():
    assert hashlib.sha256(_NEW_HEAD_NORM).hexdigest() == lc._QWEN4_NEW_MTP_HEAD_SHA256
    assert hashlib.sha256(_OLD_HEAD_NORM).hexdigest().startswith("c5c5166e08c3984b")


@pytest.mark.parametrize("alignment", [None, 64])
def test_the_new_head_is_detected(tmp_path, alignment):
    assert lc._qwen4_mtp_head_updated(_head_gguf(tmp_path / "m.gguf", alignment = alignment))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(norm = _OLD_HEAD_NORM),
        dict(norm = bytes(512)),
        dict(norm = _NEW_HEAD_NORM[:256], ggml_type = 1),  # F16
        dict(dims = (64, 2)),
    ],
    ids = ["old_head", "other_bytes", "f16", "other_shape"],
)
def test_anything_but_the_new_head_is_not_detected(tmp_path, kwargs):
    assert not lc._qwen4_mtp_head_updated(_head_gguf(tmp_path / "m.gguf", **kwargs))


def test_a_file_without_the_head_or_not_a_gguf_is_not_detected(tmp_path):
    no_head = _write_gguf(
        tmp_path / "a.gguf", [("blk.0.attn_q_norm.weight", 0, (128,), _NEW_HEAD_NORM)]
    )
    assert not lc._qwen4_mtp_head_updated(no_head)
    junk = tmp_path / "b.gguf"
    junk.write_bytes(b"not a gguf at all" * 64)
    assert not lc._qwen4_mtp_head_updated(str(junk))
    truncated = tmp_path / "c.gguf"
    truncated.write_bytes(Path(_head_gguf(tmp_path / "d.gguf")).read_bytes()[:-600])
    assert not lc._qwen4_mtp_head_updated(str(truncated))
    assert not lc._qwen4_mtp_head_updated(str(tmp_path / "missing.gguf"))
    assert not lc._qwen4_mtp_head_updated(None)


def test_the_head_is_found_in_a_later_shard(tmp_path):
    # BF16 keeps blk.40 in shard 2: every shard is read.
    first = _write_gguf(
        tmp_path / "Qwen4-BF16-00001-of-00002.gguf",
        [("blk.0.attn_q_norm.weight", 0, (128,), bytes(512))],
    )
    _head_gguf(tmp_path / "Qwen4-BF16-00002-of-00002.gguf")
    assert lc._qwen4_mtp_head_updated(first)


def test_the_kill_switch_overrides_the_file(tmp_path, monkeypatch):
    new, old = _head_gguf(tmp_path / "n.gguf"), _head_gguf(tmp_path / "o.gguf", _OLD_HEAD_NORM)
    monkeypatch.setenv(lc._QWEN4_MTP_NEW_HEAD_ENV, "off")
    assert not lc._qwen4_mtp_head_updated(new)
    monkeypatch.setenv(lc._QWEN4_MTP_NEW_HEAD_ENV, "on")
    assert lc._qwen4_mtp_head_updated(old)


def test_the_detection_follows_a_rewritten_file(tmp_path):
    path = _head_gguf(tmp_path / "m.gguf", _OLD_HEAD_NORM)
    assert not lc._qwen4_mtp_head_updated(path)
    st = os.stat(path)
    _head_gguf(tmp_path / "m.gguf")
    os.utime(path, ns = (st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert lc._qwen4_mtp_head_updated(path)


def test_the_new_head_drafts_three_on_gpu_unless_opted_out(monkeypatch):
    assert lc._QWEN4_NEW_HEAD_MTP_DRAFT_N_MAX == 3
    assert lc._QWEN4_NEW_HEAD_SHORT_CTX_MAX == 8192
    assert lc._QWEN4_NEW_HEAD_SHORT_CTX_DRAFT_N_MAX == 3
    for raw in (None, "", "0", "-1", "three", "2.5"):
        if raw is None:
            monkeypatch.delenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, raising = False)
        else:
            monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, raw)
        assert lc._qwen4_new_head_draft_n_max() == 3, raw
        assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = True) == 3, raw
        assert lc._mtp_default_draft_n_max(False, (Q4,), new_head = True) == 2, raw
        for ctx, n in ((1, 3), (4096, 3), (8192, 3), (8193, 3), (16384, 3), (262144, 3), (0, 3)):
            got = lc._mtp_default_draft_n_max(True, (Q4,), new_head = True, planned_ctx = ctx)
            assert got == n, (raw, ctx)
        assert lc._mtp_default_draft_n_max(False, (Q4,), new_head = True, planned_ctx = 4096) == 2
        assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = False, planned_ctx = 4096) == 2
    monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, " 3 ")
    assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = True) == 3
    monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, "2")
    assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = True, planned_ctx = 4096) == 2
    monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, "3")
    assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = False) == 2
    assert lc._mtp_default_draft_n_max(False, (Q4,), new_head = True) == 2
    assert lc._mtp_default_draft_n_max(True, (FLASH,), new_head = True) == 2


def test_the_default_depth_with_the_opted_in_new_head():
    assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = True) == NEW_N
    assert lc._mtp_default_draft_n_max(True, (Q4,), new_head = False) == QWEN4_N
    assert lc._mtp_default_draft_n_max(False, (Q4,), new_head = True) == QWEN4_N
    # Not Qwen4: the head is never asked about.
    assert lc._mtp_default_draft_n_max(True, (FLASH,), new_head = True) == 2
    assert lc._mtp_default_draft_n_max(False, (FLASH,), new_head = True) == 3


def test_the_backend_reads_the_file_that_drafts(tmp_path):
    new, old = _head_gguf(tmp_path / "n.gguf"), _head_gguf(tmp_path / "o.gguf", _OLD_HEAD_NORM)
    backend = SimpleNamespace(
        _gguf_general_names = (),
        _nextn_predict_layers = 1,
        _mtp_draft_gpu_backend = lambda binary = None: "cuda",
    )
    ask = lambda *a: lc.LlamaCppBackend._qwen4_new_mtp_head(backend, *a)
    assert ask((Q4,), new) and not ask((Q4,), old)
    # Flash-Next with the same bytes keeps its depth.
    assert not ask((FLASH,), new)
    # A separate drafter decides when the model has no embedded head.
    backend._nextn_predict_layers = 0
    assert ask((Q4,), old, new) and not ask((Q4,), new, old)


def test_the_extras_drafter_is_the_one_fingerprinted(tmp_path, monkeypatch):
    new, old = _head_gguf(tmp_path / "n.gguf"), _head_gguf(tmp_path / "o.gguf", _OLD_HEAD_NORM)
    for var in (
        "LLAMA_ARG_SPEC_DRAFT_MODEL",
        "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
        "LLAMA_ARG_MODEL_DRAFT",
        "LLAMA_ARG_HFD_REPO",
    ):
        monkeypatch.delenv(var, raising = False)
    backend = SimpleNamespace(
        _gguf_general_names = (),
        _nextn_predict_layers = 0,
        _mtp_draft_gpu_backend = lambda binary = None: "cuda",
    )
    ask = lambda *a, **k: lc.LlamaCppBackend._qwen4_new_mtp_head(backend, *a, **k)
    # An old sidecar in extras beats Studio's updated one, and the reverse.
    assert not ask((Q4,), new, new, extra_args = ["--model-draft", old])
    assert ask((Q4,), old, old, extra_args = ["--model-draft", new])
    # Extras also beat an embedded head.
    backend._nextn_predict_layers = 1
    assert not ask((Q4,), new, extra_args = ["-md", old])
    # A repo id cannot be fingerprinted.
    assert not ask((Q4,), new, extra_args = ["--hf-repo-draft", "org/drafter"])
    # An env draft counts only when extras own --spec-type (the launch scrubs it otherwise).
    backend._nextn_predict_layers = 0
    monkeypatch.setenv("LLAMA_ARG_MODEL_DRAFT", old)
    assert ask((Q4,), new)
    assert not ask((Q4,), new, extra_args = ["--spec-type", "draft-mtp"])
    # Extras owning --spec-type skip Studio's sidecar, so the kept env draft decides.
    assert not ask((Q4,), new, new, extra_args = ["--spec-type", "draft-mtp"])
    monkeypatch.setenv("LLAMA_ARG_MODEL_DRAFT", new)
    assert ask((Q4,), old, old, extra_args = ["--spec-type", "draft-mtp"])


def _head_digests(monkeypatch, digest):
    """Every GGUF the launch reads reports ``digest`` for the head's norm."""
    seen = []

    def fake(path, _size, _mtime_ns):
        seen.append(path)
        return digest

    monkeypatch.setattr(lc, "_qwen4_mtp_head_sha256", fake)
    return seen


_OLD_SHA = hashlib.sha256(_OLD_HEAD_NORM).hexdigest()


@pytest.mark.parametrize("gpus,expected", [(True, NEW_N), (False, QWEN4_N)])
def test_launch_flags_draft_deeper_with_the_new_head(tmp_path, monkeypatch, gpus, expected):
    gguf = _head_gguf(tmp_path / "Qwen4-test.gguf")
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = Q4,
        model_path = gguf,
        gpus = gpus,
        binary = "/fake/llama-server",
    )
    assert _depth(flags) == expected
    assert backend.spec_draft_n_max is None


@pytest.mark.parametrize(
    "digest,env,expected",
    [
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, None, NEW_N),
        (_OLD_SHA, None, QWEN4_N),
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, "off", QWEN4_N),
        (_OLD_SHA, "on", NEW_N),
    ],
    ids = ["new", "old", "new_kill_switch_off", "old_forced_on"],
)
def test_resident_qwen4_launch_and_pricing_follow_the_head(
    tmp_path, monkeypatch, digest, env, expected
):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    if env:
        monkeypatch.setenv(lc._QWEN4_MTP_NEW_HEAD_ENV, env)
    seen = _head_digests(monkeypatch, digest)
    depth, charged = _launched_and_priced(tmp_path / "default", Q4)
    assert depth == expected
    assert charged == _priced_at(tmp_path, Q4, expected)
    assert env or seen


@pytest.mark.parametrize(
    "digest,n_ctx,expected",
    [
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, 8192, 3),
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, 4096, 3),
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, 8448, 3),
        (lc._QWEN4_NEW_MTP_HEAD_SHA256, 32768, 3),
        (_OLD_SHA, 8192, 2),
        (_OLD_SHA, 32768, 2),
    ],
    ids = ["new_8k", "new_4k", "new_8k_plus", "new_32k", "old_8k", "old_32k"],
)
def test_resident_qwen4_default_depth_follows_head_and_planned_context(
    tmp_path, monkeypatch, capsys, digest, n_ctx, expected
):
    monkeypatch.delenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    seen = _head_digests(monkeypatch, digest)
    capsys.readouterr()
    depth, charged = _launched_and_priced(tmp_path / "default", Q4, n_ctx = n_ctx)
    assert depth == expected
    assert charged == _priced_at(tmp_path, Q4, expected, n_ctx = n_ctx)
    assert charged != _priced_at(tmp_path, Q4, 5 - expected, n_ctx = n_ctx)
    assert seen
    out = capsys.readouterr().out
    announced = f"Qwen4 MTP head is the 12-07 update: drafting {expected} tokens" in out
    assert announced == (digest == lc._QWEN4_NEW_MTP_HEAD_SHA256), out
    if announced:
        assert lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV in out and lc._QWEN4_MTP_NEW_HEAD_ENV in out


def test_the_depth_env_overrides_a_short_planned_context(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    monkeypatch.setenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, "2")
    assert _launched_and_priced(tmp_path / "pin2", Q4, n_ctx = 4096)[0] == 2


@pytest.mark.parametrize("gpu_count", [1, 0])
def test_memory_estimate_prices_the_new_head_default(monkeypatch, gpu_count):
    monkeypatch.delenv(lc._QWEN4_NEW_HEAD_DRAFT_N_MAX_ENV, raising = False)
    monkeypatch.setattr(
        ri.LlamaCppBackend, "_effective_gpu_count", classmethod(lambda cls: gpu_count)
    )
    config = SimpleNamespace(gguf_dspark_file = None)
    est = lambda **kw: ri._estimate_draft_n_max(
        config, "/tmp/m.gguf", requested = None, extras = [], model_names = (Q4,), **kw
    )
    assert est(new_head = True) == (3 if gpu_count else 2)
    assert est(new_head = True, planned_ctx = 32768) == (3 if gpu_count else 2)
    assert est(new_head = True, planned_ctx = 8192) == (3 if gpu_count else 2)
    assert est(new_head = False, planned_ctx = 8192) == 2


def test_flash_next_ignores_the_new_head(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    depth, _charged = _launched_and_priced(
        tmp_path / "default", FLASH, header_names = ("Qwen3.8 Flash Next Test",)
    )
    assert depth == 2


def test_a_user_depth_wins_over_the_new_head(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    assert _launched_and_priced(tmp_path / "f", Q4, spec_draft_n_max = 2)[0] == 2
    assert _launched_and_priced(tmp_path / "e", Q4, extra_args = ["--spec-draft-n-max", "2"])[0] == 2


def test_a_split_qwen4_drafts_one_token_with_the_new_head(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    assert _two_gpu_launch_depth(tmp_path / "two", Q4, (0, 1)) == 1
    assert _two_gpu_launch_depth(tmp_path / "one", Q4, (0,)) == NEW_N


def _spilled_qwen4_launch(
    tmp_path,
    model_identifier = Q4,
    **load_kwargs,
):
    """A hybrid qwen4exp whose routed experts spill to the expert cache: Auto keeps the embedded head."""
    import test_spilled_moe_auto_context as spilled
    import test_llama_cpp_placement as placement

    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = True
    )
    read = backend._read_gguf_metadata

    def read_hybrid(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._nextn_predict_layers = 1
        backend._full_attention_interval = 4
        backend._ssm_inner_size = 6144
        backend._ssm_state_size = 128
        backend._ssm_group_count = 16
        backend._ssm_conv_kernel = 4

    backend._read_gguf_metadata = read_hybrid
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 25 * 1024
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        dict(spilled._TABLE_TENSORS),
        int(20 * 1024**3),
    )
    caps = dict(lc.LlamaCppBackend.probe_server_capabilities.__func__(lc.LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps["mtp_token"] = "draft-mtp"
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(
        backend,
        gguf,
        model_identifier = model_identifier,
        n_ctx = 0,
        **{"speculative_type": "auto", **load_kwargs},
    )["cmd"]
    return backend, cmd


@pytest.mark.parametrize("family", ["cuda", "rocm", "vulkan"])
@pytest.mark.parametrize("digest", [lc._QWEN4_NEW_MTP_HEAD_SHA256, _OLD_SHA], ids = ["new", "old"])
def test_auto_on_a_spilled_qwen4_drafts_the_spilled_depth_with_either_head(
    tmp_path, _moe_cache_host, monkeypatch, digest, family
):
    from test_spilled_moe_auto_context import _flag

    _draft_on(monkeypatch, family)
    _head_digests(monkeypatch, digest)
    priced = _priced_depths(monkeypatch)
    backend, cmd = _spilled_qwen4_launch(tmp_path)
    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert lc._SPILLED_QWEN4_MTP_DRAFT_N_MAX == 2
    assert _flag(cmd, "--spec-draft-n-max") == str(lc._SPILLED_QWEN4_MTP_DRAFT_N_MAX), cmd
    assert backend._spec_draft_n_max is None
    # The spilled plan the fit settled on was priced at the same depth.
    assert priced and priced[-1] == lc._SPILLED_QWEN4_MTP_DRAFT_N_MAX, priced


def test_a_named_depth_wins_on_a_spilled_qwen4_with_the_new_head(
    tmp_path, _moe_cache_host, monkeypatch
):
    from test_spilled_moe_auto_context import _flag

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    _b, cmd = _spilled_qwen4_launch(tmp_path, spec_draft_n_max = 1)
    assert _flag(cmd, "--spec-draft-n-max") == "1", cmd


def test_a_spilled_flash_next_keeps_mtp_off_with_the_new_head_bytes(tmp_path, monkeypatch):
    from test_spilled_moe_auto_context import _flag, _spilled_hybrid_launch

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    _flash, cmd = _spilled_hybrid_launch(tmp_path, "unsloth/Qwen3.8-Flash-Next-GGUF")
    assert _flag(cmd, "--spec-type") == "none", cmd


@pytest.mark.parametrize("gpu_count,expected", [(1, NEW_N), (0, QWEN4_N)])
def test_memory_estimate_prices_the_new_head_depth(monkeypatch, gpu_count, expected):
    monkeypatch.setattr(
        ri.LlamaCppBackend, "_effective_gpu_count", classmethod(lambda cls: gpu_count)
    )
    config = SimpleNamespace(gguf_dspark_file = None)
    est = lambda model_id, **kw: ri._estimate_draft_n_max(
        config, "/tmp/m.gguf", requested = None, extras = [], model_names = (model_id,), **kw
    )
    assert est(Q4, new_head = True) == expected
    assert est(Q4) == QWEN4_N
    assert est(FLASH, new_head = True) == (2 if gpu_count else 3)


def test_memory_estimate_prices_the_new_head_depth_on_metal(monkeypatch):
    """Apple Silicon counts no GPU, yet the estimate prices the depth a Metal launch drafts at."""
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(ri.LlamaCppBackend, "_effective_gpu_count", classmethod(lambda cls: 0))
    config = SimpleNamespace(gguf_dspark_file = None)
    est = lambda model_id, **kw: ri._estimate_draft_n_max(
        config, "/tmp/m.gguf", requested = None, extras = [], model_names = (model_id,), **kw
    )
    assert est(Q4, new_head = True) == NEW_N
    assert est(Q4) == QWEN4_N
    # Only the Qwen4 new head reads Metal as a GPU: other models keep the no-GPU depth.
    assert est(FLASH, new_head = True) == 3
    assert est("org/llama-test-gguf", new_head = True) == 3


# The deeper depth is per GPU family: discrete CUDA, ROCm and Metal (plus AMD APUs, tested below).


def test_the_gpu_families_that_draft_deeper():
    assert lc._QWEN4_NEW_HEAD_DEEPER_BACKENDS == {"cuda", "rocm", "metal"}


@pytest.mark.parametrize(
    "signal,expected",
    [
        (None, "cuda"),
        ("metal", "metal"),
        ("vulkan", "vulkan"),
        ("sycl", "sycl"),
        ("integrated_cuda", "unified"),
        ("amd_apu", "unified"),
        ("hip_lib", "rocm"),
        ("rocm_torch", "rocm"),
    ],
)
def test_the_draft_gpu_family(monkeypatch, signal, expected):
    B = lc.LlamaCppBackend
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: signal == "metal")
    monkeypatch.setattr(B, "_is_vulkan_backend", staticmethod(lambda b = None: signal == "vulkan"))
    monkeypatch.setattr(B, "_is_sycl_only_backend", staticmethod(lambda b = None: signal == "sycl"))
    monkeypatch.setattr(
        B,
        "_integrated_cuda_unified_memory",
        staticmethod(lambda g = None: signal == "integrated_cuda"),
    )
    monkeypatch.setattr(
        B, "_amd_apu_wants_unified_memory", staticmethod(lambda g = None: signal == "amd_apu")
    )
    monkeypatch.setattr(
        B,
        "_installed_ggml_backends",
        staticmethod(
            lambda b = None: frozenset({"cpu", "hip" if signal in ("hip_lib", "amd_apu") else "cuda"})
        ),
    )
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: signal == "rocm_torch"))
    assert (
        _REAL_DRAFT_GPU_BACKEND(
            SimpleNamespace(
                **{
                    name: getattr(B, name)
                    for name in (
                        "_is_vulkan_backend",
                        "_is_sycl_only_backend",
                        "_integrated_cuda_unified_memory",
                        "_amd_apu_wants_unified_memory",
                        "_installed_ggml_backends",
                        "_host_torch_is_rocm",
                    )
                }
            ),
            "/fake/llama-server",
        )
        == expected
    )


@pytest.mark.parametrize(
    "family,expected",
    [
        ("cuda", NEW_N),
        ("rocm", NEW_N),
        ("metal", NEW_N),
        ("unified", QWEN4_N),
        ("vulkan", QWEN4_N),
    ],
)
def test_discrete_cuda_rocm_and_metal_draft_deeper_with_the_new_head(
    tmp_path, monkeypatch, family, expected
):
    _draft_on(monkeypatch, family)
    gguf = _head_gguf(tmp_path / "Qwen4-test.gguf")
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = Q4,
        model_path = gguf,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert _depth(flags) == expected


def _new_head_depth(tmp_path, monkeypatch):
    gguf = _head_gguf(tmp_path / "Qwen4-test.gguf")
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = Q4,
        model_path = gguf,
        gpus = True,
        binary = "/fake/llama-server",
    )
    return _depth(flags)


@pytest.mark.parametrize(
    "family,amd_apu,expected",
    [
        ("unified", True, NEW_N),
        ("unified", False, QWEN4_N),
        ("metal", True, NEW_N),
        ("vulkan", True, QWEN4_N),
    ],
)
def test_an_amd_apu_on_rocm_drafts_deeper_with_the_new_head(
    tmp_path, monkeypatch, family, amd_apu, expected
):
    _draft_on(monkeypatch, family)
    _amd_apu(monkeypatch, amd_apu)
    assert _new_head_depth(tmp_path, monkeypatch) == expected


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([STRIX_VK], NEW_N),
        ([_vulkan_row("AMD Radeon(TM) 8060S Graphics")], NEW_N),
        ([STRIX_VK, _vulkan_row("AMD Radeon RX 9070 XT", igpu = False)], QWEN4_N),
        ([_vulkan_row("NVIDIA GeForce RTX 5090", igpu = False)], QWEN4_N),
        ([_vulkan_row("Intel(R) Arc(TM) 140V GPU")], QWEN4_N),
        ([_vulkan_row("Radeon 8060S Graphics", known = False)], QWEN4_N),
        ([_vulkan_row("")], QWEN4_N),
        ([], QWEN4_N),
    ],
)
def test_vulkan_drafts_deeper_only_when_every_device_is_an_amd_igpu(
    tmp_path, monkeypatch, rows, expected
):
    _draft_on(monkeypatch, "vulkan")
    _vulkan_rows(monkeypatch, *rows)
    assert _new_head_depth(tmp_path, monkeypatch) == expected


@pytest.mark.parametrize("family", ["unified", "vulkan"])
def test_an_amd_apu_launches_and_prices_the_new_head_depth(tmp_path, monkeypatch, family):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    _draft_on(monkeypatch, family)
    if family == "vulkan":
        _vulkan_rows(monkeypatch, STRIX_VK)
    apu = family == "unified"
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    depth, charged = _launched_and_priced(tmp_path / "default", Q4, amd_apu = apu)
    assert depth == NEW_N
    assert charged == _priced_at(tmp_path, Q4, NEW_N, amd_apu = apu)


@pytest.mark.parametrize("family", ["unified"])
def test_a_unified_soc_launches_and_prices_two_with_the_new_head(tmp_path, monkeypatch, family):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    _draft_on(monkeypatch, family)
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    depth, charged = _launched_and_priced(tmp_path / "default", Q4)
    assert depth == QWEN4_N
    assert charged == _priced_at(tmp_path, Q4, QWEN4_N)


# A spill never drafts deeper than main's default, even with the new head and an explicit MTP: depth 3 lost
# to 2 under every spill measured.


def _priced_depths(monkeypatch):
    priced = []
    real = lc.LlamaCppBackend._estimate_mtp_overhead_bytes

    def spy(self, ctx, *args, **kwargs):
        priced.append(kwargs.get("spec_draft_n_max"))
        return real(self, ctx, *args, **kwargs)

    monkeypatch.setattr(lc.LlamaCppBackend, "_estimate_mtp_overhead_bytes", spy)
    return priced


@pytest.mark.parametrize("spec_type", ["mtp", "mtp+ngram"])
def test_an_explicit_mtp_on_a_cached_spill_keeps_two_with_the_new_head(
    tmp_path, _moe_cache_host, monkeypatch, spec_type
):
    from test_spilled_moe_auto_context import _flag

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    priced = _priced_depths(monkeypatch)
    backend, cmd = _spilled_qwen4_launch(tmp_path, speculative_type = spec_type)
    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert "draft-mtp" in (_flag(cmd, "--spec-type") or ""), cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(QWEN4_N), cmd
    assert backend._spec_draft_n_max is None
    # The spilled plan the fit settled on was priced at the same depth.
    assert priced and priced[-1] == QWEN4_N, priced


def test_an_explicit_mtp_on_a_layer_spill_keeps_two_with_the_new_head(tmp_path, monkeypatch):
    from test_spilled_moe_auto_context import _flag, _spilled_hybrid_launch

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    _b, cmd = _spilled_hybrid_launch(tmp_path / "s", "unsloth/Qwen4-GGUF", speculative_type = "mtp")
    assert _flag(cmd, "--spec-draft-n-max") == str(QWEN4_N), cmd
    # The same explicit pick on a resident load drafts the new head's depth.
    _b, resident = _spilled_hybrid_launch(
        tmp_path / "r", "unsloth/Qwen4-GGUF", spilled = False, speculative_type = "mtp"
    )
    assert _flag(resident, "--spec-draft-n-max") == str(NEW_N), resident
    # A named depth still wins under the spill.
    _b, named = _spilled_hybrid_launch(
        tmp_path / "n", "unsloth/Qwen4-GGUF", speculative_type = "mtp", spec_draft_n_max = 3
    )
    assert _flag(named, "--spec-draft-n-max") == "3", named


def test_moe_layers_on_cpu_keep_two_with_the_new_head(tmp_path, monkeypatch):
    from test_spilled_moe_auto_context import _flag

    import test_llama_cpp_placement as placement

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    backend, gguf = placement._hybrid_mtp_backend(tmp_path, partial_offload = False)
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._n_experts = 256

    backend._read_gguf_metadata = read_qwen4exp
    cmd = placement._launch_auto_spec(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-GGUF",
        speculative_type = "mtp",
        gpu_memory_mode = "manual",
        gpu_layers = 99,
        n_cpu_moe = 20,
    )["cmd"]
    assert "--n-cpu-moe" in cmd, cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(QWEN4_N), cmd


@pytest.mark.parametrize(
    "argv,env,expected",
    [
        ([], {}, False),
        (["--cpu-moe"], {}, True),
        (["-ncmoe", "4"], {}, True),
        (["--n-cpu-moe", "0"], {}, False),
        ([], {"LLAMA_ARG_N_CPU_MOE": "8"}, True),
        ([], {"LLAMA_ARG_CPU_MOE": "1"}, True),
        (["--n-cpu-moe", "0"], {"LLAMA_ARG_N_CPU_MOE": "8"}, False),
    ],
)
def test_experts_on_cpu_count_as_a_spill(argv, env, expected):
    assert lc._args_put_experts_on_cpu(argv, env) is expected


def test_a_manual_cpu_load_keeps_two_with_the_new_head(tmp_path, monkeypatch):
    from test_spilled_moe_auto_context import _flag

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    backend, gguf = _placement._hybrid_mtp_backend(tmp_path, partial_offload = False)
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._n_experts = 256

    backend._read_gguf_metadata = read_qwen4exp
    cmd = _placement._launch_auto_spec(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-GGUF",
        speculative_type = "mtp",
        gpu_memory_mode = "manual",
        gpu_layers = 0,
    )["cmd"]
    assert _flag(cmd, "--gpu-layers") == "0", cmd
    assert _flag(cmd, "--spec-draft-n-max") == str(QWEN4_N), cmd


@pytest.mark.parametrize(
    "argv,env,expected",
    [
        ([], {}, False),
        (["-ngl", "0"], {}, True),
        (["--n-gpu-layers", "20"], {}, False),
        ([], {"LLAMA_ARG_N_GPU_LAYERS": "0"}, True),
        (["-ngl", "99"], {"LLAMA_ARG_N_GPU_LAYERS": "0"}, False),
        (["--device", "none"], {}, True),
    ],
)
def test_a_target_kept_on_cpu(argv, env, expected):
    assert lc._args_keep_target_on_cpu(argv, env) is expected


def test_a_cpu_drafter_keeps_two_with_the_new_head(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    depth, charged = _launched_and_priced(tmp_path / "d", Q4, extra_args = ["-ngld", "0"])
    assert depth == QWEN4_N
    assert charged == _priced_at(tmp_path, Q4, QWEN4_N) != _priced_at(tmp_path, Q4, NEW_N)


def test_manual_mode_prices_the_depth_it_launches_over_an_inherited_ngl(
    tmp_path, monkeypatch, capsys
):
    from test_spilled_moe_auto_context import _flag

    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
    backend, gguf = _placement._hybrid_mtp_backend(tmp_path, partial_offload = False)
    read = backend._read_gguf_metadata

    def read_qwen4exp(path):
        read(path)
        backend._architecture = "qwen4exp"
        backend._n_experts = 256

    backend._read_gguf_metadata = read_qwen4exp
    cmd = _placement._launch_auto_spec(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-GGUF",
        speculative_type = "mtp",
        gpu_memory_mode = "manual",
        gpu_layers = 999,
    )["cmd"]
    assert _flag(cmd, "--spec-draft-n-max") == str(NEW_N), cmd
    assert f"n_max {NEW_N})" in capsys.readouterr().out


def test_gpu_ids_price_the_depth_they_launch_over_a_stale_device(tmp_path, monkeypatch):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    depth, charged = _launched_and_priced(tmp_path / "g", Q4, gpu_ids = [0])
    assert depth == NEW_N
    assert charged == _priced_at(tmp_path, Q4, NEW_N) != _priced_at(tmp_path, Q4, QWEN4_N)


@pytest.mark.parametrize("extras", [["--n-cpu-moe", "4"], ["--cpu-moe"]])
def test_experts_on_cpu_price_the_depth_they_launch(tmp_path, monkeypatch, extras):
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    depth, charged = _launched_and_priced(tmp_path / "e", Q4, extra_args = extras)
    assert depth == QWEN4_N
    assert charged == _priced_at(tmp_path, Q4, QWEN4_N) != _priced_at(tmp_path, Q4, NEW_N)


@pytest.mark.parametrize(
    "extras,mode,layers,moe,expected",
    [
        ([], None, None, None, True),
        ([], "manual", 999, None, True),
        ([], "manual", 20, None, False),
        ([], "manual", 0, None, False),
        ([], "manual", 999, 4, False),
        (["--n-cpu-moe", "4"], None, None, None, False),
        (["-ngl", "20"], None, None, None, False),
        (["-ngld", "0"], None, None, None, False),
        (["--gpu-layers", "20"], "manual", 999, None, False),
    ],
)
def test_the_placement_that_drafts_deeper(monkeypatch, extras, mode, layers, moe, expected):
    monkeypatch.delenv("LLAMA_ARG_N_GPU_LAYERS", raising = False)
    monkeypatch.setattr(lc.LlamaCppBackend, "n_layers", property(lambda self: 40))
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    assert backend._qwen4_draft_placement_resident(extras, {}, mode, layers, moe) is expected


def test_the_estimate_env_drops_what_manual_and_a_pin_own(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    assert "LLAMA_ARG_N_GPU_LAYERS" in ri._estimate_placement_env(None, False)
    assert "LLAMA_ARG_N_GPU_LAYERS" not in ri._estimate_placement_env("manual", False)
    assert "LLAMA_ARG_DEVICE" not in ri._estimate_placement_env(None, True)


def test_spilled_moe_drafts_deeper_than_a_spilled_dense_hybrid():
    assert lc._SPILLED_MOE_MTP_DRAFT_N_MAX_DEFAULT == 2
    # Depth 3 lost up to 20% on prose on a spilled 16 GB card (v0.1.933 report); 2 is the spilled Qwen4 default.
    assert lc._SPILLED_QWEN4_MTP_DRAFT_N_MAX_DEFAULT == 2
    assert lc._SPILLED_DENSE_MTP_DRAFT_N_MAX == 1


def test_a_spilled_qwen4_drafts_three_and_other_moe_two(monkeypatch):
    monkeypatch.setattr(lc, "_SPILLED_QWEN4_MTP_DRAFT_N_MAX", 3)
    monkeypatch.setattr(lc, "_SPILLED_MOE_MTP_DRAFT_N_MAX", 2)
    assert lc._spilled_moe_mtp_draft_n_max(("unsloth/Qwen4-35B-A3B-GGUF", None)) == 3
    assert lc._spilled_moe_mtp_draft_n_max(("unsloth/Qwen3.6-35B-A3B-GGUF", None)) == 2
    assert lc._spilled_moe_mtp_draft_n_max(("unsloth/gemma-4-26B-A4B-it-GGUF",)) == 2


@pytest.mark.parametrize(
    "raw, expected",
    [(None, 2), ("", 2), ("3", 3), (" 1 ", 1), ("0", 2), ("17", 2), ("two", 2)],
)
def test_spilled_moe_draft_depth_env_override(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(lc._SPILLED_MOE_MTP_DRAFT_N_MAX_ENV, raising = False)
    else:
        monkeypatch.setenv(lc._SPILLED_MOE_MTP_DRAFT_N_MAX_ENV, raw)
    assert lc._spilled_moe_mtp_draft_n_max_from_env() == expected
    qwen4 = expected if raw is not None and raw.strip() in ("3", "1") else 3
    assert lc._spilled_moe_mtp_draft_n_max_from_env(3) == qwen4
    # The override the spilled Qwen4 default reads, e.g. UNSLOTH_SPILLED_MOE_MTP_DRAFT_N_MAX=3 for thinking-heavy use.
    assert (
        lc._spilled_moe_mtp_draft_n_max_from_env(lc._SPILLED_QWEN4_MTP_DRAFT_N_MAX_DEFAULT)
        == expected
    )


def _metal_mtp_load(tmp_path, monkeypatch, model_id):
    """A full load_model on Apple Silicon (no GPU enumerated) with Studio's MTP sidecar:
    the launched --spec-draft-n-max and every depth the fit priced."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    drafter = _head_gguf(tmp_path / "mtp-Qwen4-test-Q8_0.gguf")
    real_init = h.GgufLoadIntent.__init__

    def init(self, *args, **kwargs):
        kwargs["model_identifier"] = model_id
        kwargs.setdefault("mtp_draft_path", drafter)
        kwargs.setdefault("speculative_type", "mtp")
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(h.GgufLoadIntent, "__init__", init)
    monkeypatch.setattr(
        h.LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {**h.CAPS, "mtp_token": "draft-mtp", "supports_mtp": True}
        ),
    )
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(lc, "_mtp_drafter_loads_standalone", lambda _path: True)
    _head_digests(monkeypatch, lc._QWEN4_NEW_MTP_HEAD_SHA256)
    priced = _priced_depths(monkeypatch)
    cmd = h.metal_guard._launch(
        tmp_path,
        monkeypatch,
        n_ctx = 0,
        backend = h.LlamaCppBackend(),
        real_fit = True,
        budget_bytes = 24 * 1024**3,
        wired_bytes = 24 * 1024**3,
        weights_bytes = 4 * 1024**3,
    )["cmd"]
    assert "draft-mtp" in cmd[cmd.index("--spec-type") + 1], cmd
    return int(cmd[len(cmd) - 1 - cmd[::-1].index("--spec-draft-n-max") + 1]), priced


def test_a_real_metal_load_launches_and_prices_the_new_head_depth(tmp_path, monkeypatch):
    """Apple Silicon enumerates no GPU, so the depth must not hinge on gpus being non-empty."""
    depth, priced = _metal_mtp_load(tmp_path, monkeypatch, Q4)
    assert depth == NEW_N
    assert priced and set(priced) == {NEW_N}, priced


def test_a_real_metal_load_keeps_two_without_the_new_head(tmp_path, monkeypatch):
    monkeypatch.setenv(lc._QWEN4_MTP_NEW_HEAD_ENV, "off")
    depth, priced = _metal_mtp_load(tmp_path, monkeypatch, Q4)
    assert depth == QWEN4_N
    assert priced and set(priced) == {QWEN4_N}, priced
