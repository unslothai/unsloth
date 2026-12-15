# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A direct f32/f16/bf16/q8_0 export takes one pass; k-quants and imatrix keep the two-pass route."""

from __future__ import annotations

import contextlib
import os
import threading
import time

import pytest

import unsloth.save as save_mod


@pytest.mark.parametrize(
    "methods, model_dtype, expected",
    [
        (["q8_0"], "f16", "q8_0"),
        (["q8_0", "q8_0"], "bf16", "q8_0"),
        (["f32"], "f16", "f32"),
        (["bf16"], "bf16", "bf16"),
        (["q4_k_m"], "f16", "f16"),  # k-quants need a 16-bit base
        (["q4_k_m", "q8_0"], "bf16", "bf16"),
        (["q8_0", "f16"], "f16", "f16"),
    ],
)
def test_choose_first_conversion(methods, model_dtype, expected):
    assert save_mod._choose_first_conversion(methods, model_dtype) == expected


def test_choose_first_conversion_imatrix_forces_two_pass():
    # Only llama-quantize can apply an imatrix, so q8_0-only must keep the 16-bit base.
    assert save_mod._choose_first_conversion(["q8_0"], "f16", has_imatrix = True) == "f16"


class _Harness:
    """Monkeypatched convert/quantize recording calls and creating real files."""

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        quantize_delays = None,
        quantize_error = None,
    ):
        self.tmp_path = tmp_path
        self.convert_calls = []
        self.quantize_calls = []
        self.active = 0
        self.max_concurrency = 0
        self._lock = threading.Lock()
        self._delays = quantize_delays or {}
        self._error = quantize_error

        monkeypatch.setattr(save_mod, "check_llama_cpp", lambda: ("llama-quantize", "convert.py"))
        monkeypatch.setattr(
            save_mod,
            "_download_convert_hf_to_gguf",
            lambda: (str(tmp_path / "convert.py"), {"LlamaForCausalLM"}, set()),
        )
        monkeypatch.setattr(save_mod, "use_local_gguf", contextlib.nullcontext)
        monkeypatch.setattr(save_mod, "convert_to_gguf", self._convert)
        monkeypatch.setattr(save_mod, "quantize_gguf", self._quantize)

    def _convert(self, **kwargs):
        self.convert_calls.append(kwargs)
        suffix = kwargs["quantization_type"]
        if suffix == "None":
            suffix = kwargs["model_dtype"]
        out = self.tmp_path / f"{kwargs['model_name']}.{suffix.upper()}.gguf"
        out.write_bytes(b"GGUF")
        return [str(out)], False

    def _quantize(
        self,
        input_gguf,
        output_gguf,
        quant_type,
        imatrix = None,
        n_threads = None,
        **kw,
    ):
        with self._lock:
            self.active += 1
            self.max_concurrency = max(self.max_concurrency, self.active)
        try:
            if self._error is not None:
                raise self._error
            time.sleep(self._delays.get(quant_type, 0.02))
            self.quantize_calls.append({"quant_type": quant_type, "n_threads": n_threads})
            with open(output_gguf, "wb") as f:
                f.write(b"GGUF")
            return output_gguf
        finally:
            with self._lock:
                self.active -= 1


def _run(tmp_path, methods, **kwargs):
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(exist_ok = True)
    return save_mod.save_to_gguf(
        model_name = "testmodel",
        model_type = "llama",
        model_dtype = "float16",
        model_directory = str(model_dir),
        quantization_method = methods,
        **kwargs,
    )


def test_q8_0_only_is_single_pass(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    locations, want_full_precision, _ = _run(tmp_path, ["q8_0"])

    assert len(h.convert_calls) == 1
    assert h.convert_calls[0]["quantization_type"] == "q8_0"
    assert h.convert_calls[0]["max_shard_size"] == "50GB"
    assert h.quantize_calls == [], "single-pass export must not launch llama-quantize"
    assert want_full_precision is True, "the converted file IS the requested output"
    assert len(locations) == 1 and locations[0].endswith("testmodel.Q8_0.gguf")
    assert os.path.exists(locations[0])


def test_fast_quantized_alias_is_single_pass(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    _run(tmp_path, "fast_quantized")
    assert h.convert_calls[0]["quantization_type"] == "q8_0"
    assert h.quantize_calls == []


def test_explicit_gguf_directory_does_not_reuse_model_sibling(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    model_sibling = tmp_path / "model_dir_gguf"
    model_sibling.mkdir()
    notes = model_sibling / "notes.txt"
    notes.write_text("keep", encoding = "utf-8")
    output_dir = tmp_path / "owned_output"

    locations, _, _ = _run(tmp_path, ["q8_0"], gguf_directory = output_dir)

    assert [os.path.dirname(path) for path in locations] == [str(output_dir)]
    assert notes.read_text(encoding = "utf-8") == "keep"
    assert list(model_sibling.glob("*.gguf")) == []


def test_k_quant_keeps_two_pass(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    locations, want_full_precision, _ = _run(tmp_path, ["q4_k_m"])

    assert h.convert_calls[0]["quantization_type"] == "f16"
    assert h.convert_calls[0]["max_shard_size"] == "50GB"
    assert [c["quant_type"] for c in h.quantize_calls] == ["q4_k_m"]
    assert want_full_precision is False
    assert len(locations) == 1 and locations[0].endswith("testmodel.Q4_K_M.gguf")


def test_mixed_methods_share_16bit_base(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    _run(tmp_path, ["q4_k_m", "q8_0"])
    assert h.convert_calls[0]["quantization_type"] == "f16"
    assert sorted(c["quant_type"] for c in h.quantize_calls) == ["q4_k_m", "q8_0"]


def test_parallel_quants_preserve_request_order(monkeypatch, tmp_path):
    # First method is the slowest: completion order != request order.
    h = _Harness(
        monkeypatch, tmp_path, quantize_delays = {"q4_k_m": 0.3, "q5_k_m": 0.05, "q6_k": 0.01}
    )
    locations, _, _ = _run(tmp_path, ["q4_k_m", "q5_k_m", "q6_k"])

    assert h.max_concurrency == 2, "quantize passes should overlap, bounded at 2"
    quant_names = [os.path.basename(l) for l in locations if "F16" not in l]
    assert quant_names == [
        "testmodel.Q6_K.gguf",
        "testmodel.Q5_K_M.gguf",
        "testmodel.Q4_K_M.gguf",
    ]
    assert all(
        c["n_threads"] is not None for c in h.quantize_calls
    ), "parallel workers must split the thread budget explicitly"


def test_parallel_quants_env_kill_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_PARALLEL_GGUF_QUANTS", "0")
    h = _Harness(monkeypatch, tmp_path, quantize_delays = {"q4_k_m": 0.05, "q5_k_m": 0.05})
    _run(tmp_path, ["q4_k_m", "q5_k_m"])
    assert h.max_concurrency == 1


def _container(monkeypatch, tmp_path, limit, used):
    """A cgroup v2 container with `limit` bytes, `used` of them taken, on a host psutil reports as 512 GiB free."""
    import types

    import psutil

    xet = pytest.importorskip("unsloth_zoo.hf_xet_tuning")
    pytest.importorskip("unsloth_zoo.memory_budget")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(str(limit))
    (cgroup / "memory.current").write_text(str(used))
    gib = 1024**3
    monkeypatch.delenv("UNSLOTH_HOST_BUDGET_CGROUP", raising = False)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = 1024 * gib, available = 512 * gib),
    )
    monkeypatch.setattr(xet, "_cgroup_v2_dirs", lambda: [cgroup])
    monkeypatch.setattr(xet, "_cgroup_v1_dirs", lambda controller: [])
    monkeypatch.setattr(save_mod, "IS_KAGGLE_ENVIRONMENT", False)
    monkeypatch.setattr(save_mod, "IS_COLAB_ENVIRONMENT", False)


def test_parallel_quants_respect_a_container_memory_limit(monkeypatch, tmp_path):
    # The 4-byte base needs 10 bytes for two llama-quantize passes; the container has 6 left on a host with 512 GiB.
    _container(monkeypatch, tmp_path, limit = 1 << 20, used = (1 << 20) - 6)
    h = _Harness(monkeypatch, tmp_path, quantize_delays = {"q4_k_m": 0.05, "q5_k_m": 0.05})
    _run(tmp_path, ["q4_k_m", "q5_k_m"])
    assert h.max_concurrency == 1, "two quantize passes would not fit in the container"


def test_parallel_quants_still_overlap_in_a_roomy_container(monkeypatch, tmp_path):
    _container(monkeypatch, tmp_path, limit = 1 << 30, used = 0)
    h = _Harness(monkeypatch, tmp_path, quantize_delays = {"q4_k_m": 0.2, "q5_k_m": 0.2})
    _run(tmp_path, ["q4_k_m", "q5_k_m"])
    assert h.max_concurrency == 2


def test_duplicate_methods_quantize_once(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path)
    _run(tmp_path, ["q4_k_m", "q4_k_m"])
    assert h.convert_calls[0]["max_shard_size"] == "50GB"
    assert [c["quant_type"] for c in h.quantize_calls] == ["q4_k_m"]


def test_quantize_failure_raises_actionable_error(monkeypatch, tmp_path):
    h = _Harness(monkeypatch, tmp_path, quantize_error = OSError("disk full"))
    with pytest.raises(RuntimeError, match = "Quantization failed"):
        _run(tmp_path, ["q4_k_m", "q5_k_m"])


def _tight_disk(monkeypatch, free_gb = 1):
    import types
    usage = types.SimpleNamespace(total = 0, used = 0, free = free_gb * 1024**3)
    monkeypatch.setattr(save_mod.shutil, "disk_usage", lambda *_a, **_k: usage)


def _merge_weights(tmp_path):
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(exist_ok = True)
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"\0" * 4096)
    return weights


def test_a_disposable_merge_is_reclaimed_when_the_disk_is_tight(monkeypatch, tmp_path):
    """End to end: the flag has to survive the trip from save_to_gguf down to the
    reclamation, not just exist at both ends."""
    _Harness(monkeypatch, tmp_path)
    weights = _merge_weights(tmp_path)
    _tight_disk(monkeypatch)
    _run(
        tmp_path,
        ["q4_k_m"],
        merge_is_disposable = True,
        preexisting_weights = frozenset(),
    )
    assert not weights.exists()


def test_the_ownership_record_survives_the_same_trip(monkeypatch, tmp_path):
    """Files in `preexisting_weights` are the caller's; a tight-disk save_to_gguf must not reclaim them."""
    _Harness(monkeypatch, tmp_path)
    weights = _merge_weights(tmp_path)
    _tight_disk(monkeypatch)
    _run(
        tmp_path,
        ["q4_k_m"],
        merge_is_disposable = True,
        preexisting_weights = frozenset([weights.name]),
    )
    assert weights.exists(), "a file the caller owned was reclaimed"


def test_an_export_that_cannot_say_what_it_owns_reclaims_nothing(monkeypatch, tmp_path):
    """No ownership record is not an empty one, all the way up."""
    _Harness(monkeypatch, tmp_path)
    weights = _merge_weights(tmp_path)
    _tight_disk(monkeypatch)
    _run(tmp_path, ["q4_k_m"], merge_is_disposable = True)
    assert weights.exists()


def test_a_merge_the_caller_owns_survives_the_same_export(monkeypatch, tmp_path):
    """Same tight disk, default flag: nothing is deleted, which is what every
    existing caller of save_to_gguf gets."""
    _Harness(monkeypatch, tmp_path)
    weights = _merge_weights(tmp_path)
    _tight_disk(monkeypatch)
    _run(tmp_path, ["q4_k_m"])
    assert weights.exists()
