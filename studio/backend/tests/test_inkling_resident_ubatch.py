"""Inkling 2 with every expert on the GPU launches with -ub 1024 when the larger compute buffer fits."""

from __future__ import annotations

import sys
from pathlib import Path

import re

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_llama_cpp_placement import (  # noqa: E402
    _CACHE_CAPS_ON,
    _GIB,
    _batch_values,
    _discrete_linux_host,  # noqa: F401 - fixture
    _launch,
    _moe_backend,
    _moe_cache_host,  # noqa: F401 - fixture
    _ubatch_values,
)
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
import core.inference.llama_cpp as llama_cpp_module  # noqa: E402

_MIB = 1024 * 1024
# Compute buffer at the default micro-batch and the extra cost per micro-batch step.
_CB_DEFAULT = 512 * _MIB
_QWEN4_ID = "unsloth/Qwen4-35B-A3B-GGUF"


def _inkling_launch(
    tmp_path,
    *,
    arch = "inkling2",
    size_gib = 8,
    memory = ((0, 40_000, 48_000),),
    raise_cost_mib = 256,
    record = None,
    **load_kwargs,
):
    """One MoE launch whose compute buffer grows by ``raise_cost_mib`` per micro-batch doubling."""
    backend, gguf = _moe_backend(tmp_path, size_gib = size_gib, memory = list(memory))
    backend._architecture = arch
    backend._can_estimate_kv = lambda: True
    kv_per_cell = load_kwargs.pop("kv_per_cell", None)
    if load_kwargs.pop("qsa_layers", False):
        # Qwen4-35B-A3B's indexer: every fourth layer runs QSA over pools of 4 cells.
        backend._indexer_key_length = 128
        backend._compress_ratios = [0, 0, 0, 4] * 10
        backend._nextn_predict_layers = 0
        backend._embedding_length = 2048
    if kv_per_cell:
        backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * kv_per_cell
        backend._context_length = load_kwargs.pop("context_length", 1048576)
    else:
        backend._estimate_kv_cache_bytes = lambda *a, **k: _GIB // 4
    backend._available_system_memory_mib = lambda: 256 * 1024
    backend._gguf_tensor_scan = lambda _path: (arch, {}, int(max(1, size_gib - 1) * _GIB))

    def estimate(
        *,
        n_ubatch = None,
        n_parallel = 1,
        per_device_tensor = False,
        **_kw,
    ):
        ub = int(n_ubatch or 512)
        if record is not None:
            record.append((ub, int(n_parallel)))
        steps = 0
        while ub > 512:
            ub //= 2
            steps += 1
        return _CB_DEFAULT + steps * raise_cost_mib * _MIB

    backend._estimate_compute_buffer_bytes = estimate
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(_CACHE_CAPS_ON, supports_kv_unified = True)
    backend.probe_server_capabilities = lambda _binary = None: caps
    load_kwargs.setdefault("n_ctx", 8192)
    cmd = _launch(backend, gguf, **load_kwargs)["cmd"]
    return backend, cmd


@pytest.fixture
def _inkling_host(monkeypatch, _moe_cache_host):
    monkeypatch.delenv("UNSLOTH_INKLING_UBATCH", raising = False)
    monkeypatch.delenv("UNSLOTH_QWEN4_UBATCH", raising = False)


@pytest.fixture
def _inkling_log(monkeypatch):
    """The Inkling raise lines Studio logs (its logger is structlog, not stdlib)."""
    lines: list[str] = []
    real = llama_cpp_module.logger.info

    def info(msg, *args, **kwargs):
        text = str(msg) % args if args else str(msg)
        if text.startswith(("Inkling 2 on GPU", "Qwen4 on GPU")):
            lines.append(text)
        return real(msg, *args, **kwargs)

    monkeypatch.setattr(llama_cpp_module.logger, "info", info)
    return lines


@pytest.mark.parametrize("arch", ["inkling2", "inkling2_loop"])
def test_an_all_gpu_inkling_launches_with_micro_batch_1024(
    tmp_path, _inkling_host, _inkling_log, arch
):
    backend, cmd = _inkling_launch(tmp_path, arch = arch)

    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == ["1024"], cmd
    # llama.cpp's default batch (2048) already holds the micro-batch.
    assert all(int(b) >= 1024 for b in _batch_values(cmd)), cmd
    assert backend._n_ubatch == 1024
    assert backend.requested_n_ubatch is None
    # A CPU replay hands back the pair the user had.
    assert backend._moe_spill_batch_restore == (None, None)
    assert _inkling_log == [
        "Inkling 2 on GPU: raising --ubatch-size 512 -> 1024 for faster prompt processing "
        "(+256 MiB compute buffer)."
    ], _inkling_log


def test_a_spilled_inkling_keeps_the_2048_spill_raise(tmp_path, _inkling_host, _inkling_log):
    _backend, cmd = _inkling_launch(
        tmp_path, size_gib = 20, memory = [(0, 8_000, 16_000)], raise_cost_mib = 16
    )

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert _inkling_log == []


@pytest.mark.parametrize(
    "extra_args, ubatch",
    [(["-ub", "512"], ["512"]), (["-ub", "768"], ["768"]), (["-b", "4096"], [])],
    ids = ["ub512", "ub768", "b4096"],
)
def test_a_user_batch_pair_is_left_alone(tmp_path, _inkling_host, extra_args, ubatch):
    backend, cmd = _inkling_launch(tmp_path, extra_args = extra_args)

    assert _ubatch_values(cmd) == ubatch, cmd
    assert backend._moe_spill_batch_restore is None


def test_a_first_class_micro_batch_is_left_alone(tmp_path, _inkling_host):
    backend, cmd = _inkling_launch(tmp_path, n_ubatch = 512)

    assert _ubatch_values(cmd) == ["512"], cmd
    assert backend._moe_spill_batch_restore is None


@pytest.mark.parametrize("switch", ["off", "0", "never"])
def test_the_kill_switch_keeps_the_default_micro_batch(
    tmp_path, _inkling_host, monkeypatch, switch
):
    monkeypatch.setenv("UNSLOTH_INKLING_UBATCH", switch)
    backend, cmd = _inkling_launch(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._n_ubatch == backend._DEFAULT_N_UBATCH


@pytest.mark.parametrize("arch", ["qwen3moe", "gemma4", "inkling"])
def test_other_moe_archs_keep_the_default_micro_batch(tmp_path, _inkling_host, arch):
    backend, cmd = _inkling_launch(tmp_path, arch = arch)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None


# 16 GB card, 12,000 MiB free, 8 GiB weights: default fits 97%; +4 GiB at -ub 1024 does not.
_TIGHT = dict(size_gib = 8, memory = [(0, 12_000, 16_000)], raise_cost_mib = 4096)


def test_a_raise_that_no_longer_fits_is_restored(tmp_path, _inkling_host, _inkling_log):
    backend, cmd = _inkling_launch(tmp_path, **_TIGHT)

    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == [] and _batch_values(cmd) == [], cmd
    assert backend._n_ubatch == backend._DEFAULT_N_UBATCH
    assert backend._moe_spill_batch_restore is None
    assert len(_inkling_log) == 1 and _inkling_log[0].startswith(
        "Inkling 2 on GPU: keeping --ubatch-size 512; 1024 (+4096 MiB compute buffer)"
    ), _inkling_log


def test_the_same_card_with_room_takes_the_raise(tmp_path, _inkling_host):
    _backend, cmd = _inkling_launch(tmp_path, **{**_TIGHT, "memory": [(0, 15_500, 16_000)]})

    assert _ubatch_values(cmd) == ["1024"], cmd


def test_the_switch_on_skips_the_headroom_gate(tmp_path, _inkling_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_INKLING_UBATCH", "on")
    _backend, cmd = _inkling_launch(tmp_path, **_TIGHT)

    assert _ubatch_values(cmd) == ["1024"], cmd


def test_the_raise_is_priced_at_the_served_slots(tmp_path, _inkling_host):
    seen: list = []
    backend, cmd = _inkling_launch(tmp_path, n_parallel = 4, record = seen)

    assert cmd[cmd.index("--parallel") + 1] == "4", cmd
    assert _ubatch_values(cmd) == ["1024"], cmd
    assert backend._n_ubatch == 1024
    assert (1024, 4) in seen, seen


def test_the_helper_only_raises():
    from core.inference.llama_cpp import _resident_moe_batch_ubatch as resident_raise

    on = dict(architecture = "inkling2", experts_resident = True, user_named_batch = False)
    assert resident_raise(None, None, **on) == (None, 1024)
    assert resident_raise(None, 1120, **on) == (None, 1120)
    assert resident_raise(None, 2048, **on) == (None, 2048)
    # An unnamed batch below the target grows with it (llama.cpp caps ubatch at batch).
    assert resident_raise(512, None, **on) == (1024, 1024)
    assert resident_raise(None, None, **{**on, "architecture": "inkling2_loop"}) == (None, 1024)
    for off in (
        {"architecture": "qwen3moe"},
        {"architecture": None},
        {"experts_resident": False},
        {"user_named_batch": True},
    ):
        assert resident_raise(None, None, **{**on, **off}) == (None, None)


def test_the_switch_reads_like_the_moe_switches():
    switch = llama_cpp_module._moe_switch
    name = llama_cpp_module._INKLING_UBATCH_ENV

    assert name == "UNSLOTH_INKLING_UBATCH"
    assert switch(name, {}) == "auto"
    assert switch(name, {name: "OFF"}) == "off"
    assert switch(name, {name: "on"}) == "on"
    assert switch(name, {name: "bogus"}) == "auto"


def test_a_context_below_the_target_keeps_the_default(tmp_path, _inkling_host, _inkling_log):
    backend, cmd = _inkling_launch(tmp_path, n_ctx = 512)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert _inkling_log == []


def test_an_all_gpu_qwen4_launches_with_micro_batch_2048(tmp_path, _inkling_host, _inkling_log):
    """--fit off means llama.cpp's own MoE micro-batch growth never runs, so the launch sets it."""
    backend, cmd = _inkling_launch(tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID)

    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert all(int(b) >= 2048 for b in _batch_values(cmd)), cmd
    assert backend._n_ubatch == 2048
    assert backend._moe_spill_batch_restore == (None, None)
    assert _inkling_log == [
        "Qwen4 on GPU: raising --ubatch-size 512 -> 2048 for faster prompt processing "
        "(+512 MiB compute buffer)."
    ], _inkling_log


def test_a_qwen4_raise_that_does_not_fit_keeps_512(tmp_path, _inkling_host, _inkling_log):
    backend, cmd = _inkling_launch(tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID, **_TIGHT)

    assert _ubatch_values(cmd) == [] and _batch_values(cmd) == [], cmd
    assert backend._n_ubatch == backend._DEFAULT_N_UBATCH
    assert len(_inkling_log) == 1 and _inkling_log[0].startswith(
        "Qwen4 on GPU: keeping --ubatch-size 512; 2048"
    ), _inkling_log


@pytest.mark.parametrize("extra_args", [["-ub", "512"], ["--ubatch-size", "1024"], ["-b", "512"]])
def test_a_user_batch_pair_beats_the_qwen4_raise(tmp_path, _inkling_host, extra_args):
    backend, cmd = _inkling_launch(
        tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID, extra_args = extra_args
    )

    assert "2048" not in _ubatch_values(cmd), cmd
    assert backend._moe_spill_batch_restore is None


def test_the_qwen4_switch_is_its_own(tmp_path, _inkling_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QWEN4_UBATCH", "off")
    _backend, cmd = _inkling_launch(tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID)
    assert _ubatch_values(cmd) == [], cmd

    monkeypatch.setenv("UNSLOTH_INKLING_UBATCH", "off")
    monkeypatch.delenv("UNSLOTH_QWEN4_UBATCH")
    (tmp_path / "b").mkdir()
    _backend, cmd = _inkling_launch(tmp_path / "b", arch = "qwen4exp", model_identifier = _QWEN4_ID)
    assert _ubatch_values(cmd) == ["2048"], cmd


def test_the_helper_raises_qwen4_to_2048():
    from core.inference.llama_cpp import _resident_moe_batch_ubatch as resident_raise

    on = dict(architecture = "qwen4exp", experts_resident = True, user_named_batch = False)
    assert resident_raise(None, None, **on) == (None, 2048)
    assert resident_raise(1024, None, **on) == (2048, 2048)
    assert resident_raise(None, 4096, **on) == (None, 4096)


def test_flash_next_shares_the_arch_but_not_the_qwen4_raise(tmp_path, _inkling_host, _inkling_log):
    _backend, cmd = _inkling_launch(
        tmp_path, arch = "qwen4exp", model_identifier = "unsloth/Qwen3.8-Flash-Next-GGUF"
    )
    assert _ubatch_values(cmd) == [], cmd
    assert _inkling_log == []


@pytest.mark.parametrize("extra_args", [["-ngl", "20"], ["--gpu-layers", "20"]])
def test_a_pass_through_layer_count_is_not_resident(tmp_path, _inkling_host, extra_args):
    backend, cmd = _inkling_launch(
        tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID, extra_args = extra_args
    )
    assert "2048" not in _ubatch_values(cmd), cmd
    assert backend._moe_spill_batch_restore is None


def test_an_inherited_layer_count_is_not_resident(tmp_path, _inkling_host, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "20")
    _backend, cmd = _inkling_launch(tmp_path, arch = "inkling2")
    assert _ubatch_values(cmd) == [], cmd


@pytest.mark.parametrize(
    "extra_args",
    [["-ngl", "99"], ["-ngl", "all"], ["-ngl", "-1"], ["--gpu-layers", "auto"], ["-ngl", "40"]],
    ids = ["99", "all", "minus1", "auto", "exact"],
)
def test_a_full_layer_count_keeps_the_inkling_raise(tmp_path, _inkling_host, extra_args):
    _backend, cmd = _inkling_launch(tmp_path, arch = "inkling2", extra_args = extra_args)
    assert _ubatch_values(cmd) == ["1024"], cmd


@pytest.mark.parametrize("value, ubatch", [("all", ["1024"]), ("99", ["1024"]), ("39", [])])
def test_an_inherited_full_layer_count_keeps_the_raise(
    tmp_path, _inkling_host, monkeypatch, value, ubatch
):
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", value)
    _backend, cmd = _inkling_launch(tmp_path, arch = "inkling2")
    assert _ubatch_values(cmd) == ubatch, cmd


def test_the_layer_count_gate():
    gate = llama_cpp_module._layer_count_keeps_every_layer_on_gpu

    assert gate([], {}, 40)
    assert gate(["-ngl", "40"], {}, 40) and gate(["-ngl", "all"], {}, None)
    assert not gate(["-ngl", "39"], {}, 40) and not gate(["-ngl", "99"], {}, None)
    assert not gate(["-ngl", "0"], {}, 40) and not gate(["-ngl", "x"], {}, 40)
    assert gate([], {"LLAMA_ARG_N_GPU_LAYERS": "auto"}, 40)
    assert not gate([], {"LLAMA_ARG_N_GPU_LAYERS": "12"}, 40)
    # llama.cpp reads env first, so argv wins.
    assert gate(["-ngl", "99"], {"LLAMA_ARG_N_GPU_LAYERS": "12"}, 40)
    assert not gate(["-ngl", "12"], {"LLAMA_ARG_N_GPU_LAYERS": "all"}, 40)


# 22 GiB of Qwen4 on two cards; -ub 2048 adds 2 GiB to each card's compute buffer.
_TWO_CARDS = dict(
    arch = "qwen4exp",
    model_identifier = _QWEN4_ID,
    size_gib = 22,
    raise_cost_mib = 1024,
)


def test_a_split_raise_prices_the_compute_buffer_on_every_card(tmp_path, _inkling_host):
    """Priced once, the pooled sum fits on 20,000 + 8,000 MiB free; priced per card, it does not."""
    _backend, cmd = _inkling_launch(
        tmp_path, memory = [(0, 20_000, 24_000), (1, 8_000, 16_000)], **_TWO_CARDS
    )
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == [], cmd


def test_a_split_raise_that_overflows_the_smaller_cards_share_keeps_512(tmp_path, _inkling_host):
    """llama.cpp splits by free memory: card 1 takes a third of 22 GiB plus its 2.5 GiB buffer."""
    _backend, cmd = _inkling_launch(
        tmp_path, memory = [(0, 20_000, 24_000), (1, 10_000, 16_000)], **_TWO_CARDS
    )
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == [], cmd


def test_a_split_raise_with_room_on_both_cards_is_kept(tmp_path, _inkling_host):
    _backend, cmd = _inkling_launch(
        tmp_path, memory = [(0, 16_000, 16_000), (1, 16_000, 16_000)], **_TWO_CARDS
    )
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == ["2048"], cmd


@pytest.mark.parametrize(
    "extra_args, ubatch",
    [
        ([], ["2048"]),
        (["-ts", "1,1"], []),
        (["--device", "CUDA1,CUDA0"], []),
        (["-sm", "row"], []),
        (["-ot", "exps=CUDA1"], []),
        (["-mg", "1"], []),
    ],
    ids = ["free_split", "tensor_split", "device", "split_mode", "gpu_override", "main_gpu"],
)
def test_a_user_placement_on_two_cards_keeps_512(tmp_path, _inkling_host, extra_args, ubatch):
    """Studio prices the free-memory split only; a user placement it cannot price keeps 512."""
    _backend, cmd = _inkling_launch(
        tmp_path,
        memory = [(0, 18_000, 24_000), (1, 18_000, 24_000)],
        extra_args = extra_args,
        **_TWO_CARDS,
    )
    assert _ubatch_values(cmd) == ubatch, cmd


@pytest.mark.parametrize(
    "name, value",
    [("LLAMA_ARG_TENSOR_SPLIT", "7,3"), ("LLAMA_ARG_DEVICE", "CUDA1,CUDA0")],
)
def test_an_inherited_placement_keeps_512(tmp_path, _inkling_host, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    _backend, cmd = _inkling_launch(
        tmp_path, memory = [(0, 18_000, 24_000), (1, 18_000, 24_000)], **_TWO_CARDS
    )
    assert _ubatch_values(cmd) == [], cmd


def test_a_single_card_gpu_override_keeps_the_raise(tmp_path, _inkling_host):
    _backend, cmd = _inkling_launch(
        tmp_path,
        arch = "qwen4exp",
        model_identifier = _QWEN4_ID,
        memory = [(0, 40_000, 48_000)],
        extra_args = ["-ot", "exps=CUDA0"],
    )
    assert _ubatch_values(cmd) == ["2048"], cmd


def test_context_scratch_is_priced_whole_on_every_card(tmp_path, _inkling_host, monkeypatch):
    """Each card holds a full copy of the context scratch, whatever its share of the layers."""
    monkeypatch.setattr(
        LlamaCppBackend,
        "_compute_buffer_ctx_bytes",
        lambda self, n_ctx, n_ubatch = None, *_a, **_k: int(n_ctx) * int(n_ubatch or 512) * 4,
    )
    _backend, cmd = _inkling_launch(
        tmp_path,
        arch = "qwen4exp",
        model_identifier = _QWEN4_ID,
        size_gib = 29,
        raise_cost_mib = 1024,
        n_ctx = 196_608,
        memory = [(0, 32_000, 48_000), (1, 14_000, 24_000)],
    )
    assert _ubatch_values(cmd) == [], cmd


def _proven_cards(monkeypatch, ids):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_cuda_ids_running_at_least",
        classmethod(lambda cls, binary, floor: frozenset(ids)),
    )


@pytest.fixture
def _cuda_rows(monkeypatch):
    """A CUDA build with ggml-org/llama.cpp#33007 on sm_75+ cards 0 and 1, listed by physical index."""
    monkeypatch.setattr(llama_cpp_module, "_llama_lib_has_qsa_kv_rows", lambda *a, **k: True)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda binary = None: frozenset({"cuda"})),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda binary = None: False)
    )
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    _proven_cards(monkeypatch, {0, 1})


def _auto_qwen4(
    tmp_path,
    free_mib = 40_000,
    raise_cost_mib = 2048,
    **kwargs,
):
    return _inkling_launch(
        tmp_path,
        arch = "qwen4exp",
        model_identifier = _QWEN4_ID,
        memory = ((0, free_mib, 48_000),),
        raise_cost_mib = raise_cost_mib,
        n_ctx = 0,
        kv_per_cell = 48 * 1024,
        **{"qsa_layers": True, **kwargs},
    )


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def test_an_auto_qwen4_context_gives_up_a_little_for_the_raise(
    tmp_path, _inkling_host, _inkling_log, _cuda_rows, monkeypatch
):
    monkeypatch.setenv("UNSLOTH_QWEN4_UBATCH", "off")
    (tmp_path / "off").mkdir()
    _backend, kept = _auto_qwen4(tmp_path / "off")
    monkeypatch.delenv("UNSLOTH_QWEN4_UBATCH")
    (tmp_path / "auto").mkdir()
    backend, cmd = _auto_qwen4(tmp_path / "auto")

    assert _ubatch_values(kept) == [], kept
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert backend._n_ubatch == 2048
    assert lc_floor() <= _ctx(cmd) < _ctx(kept), (_ctx(cmd), _ctx(kept))
    # Searched above the 75% bound, not pinned to it.
    assert _ctx(cmd) > -(-int(0.75 * _ctx(kept)) // 256) * 256 + 256, (_ctx(cmd), _ctx(kept))
    assert any("so --ubatch-size 2048 fits" in line for line in _inkling_log), _inkling_log
    raised = [line for line in _inkling_log if "raising --ubatch-size" in line]
    assert len(raised) == 1, _inkling_log
    # Priced at the shrunk context: the 4096 MiB compute step plus the QSA scorer's context-linear growth.
    cost = int(re.search(r"\(\+(\d+) MiB compute buffer\)", raised[0]).group(1))
    assert cost > 4096, raised


def test_an_auto_context_keeps_three_quarters_of_itself(
    tmp_path, _inkling_host, _inkling_log, _cuda_rows
):
    # The raise would need far more than a quarter of the Auto context: keep the context and 512.
    _backend, cmd = _auto_qwen4(tmp_path, raise_cost_mib = 8192)
    assert _ubatch_values(cmd) == [], cmd
    assert not any("so --ubatch-size 2048 fits" in line for line in _inkling_log), _inkling_log


_KEPT = {
    "explicit_context": dict(n_ctx = 600_000),
    "pass_through_c_0": dict(extra_args = ["-c", "0"]),
    "pass_through_fitc": dict(extra_args = ["-fitc", "65536"]),
    "env_ctx_size": dict(env = {"LLAMA_ARG_CTX_SIZE": "0"}),
    # Native context fits at 512, so only the raise would shrink it.
    "refuse_partial_fit": dict(refuse_partial_gpu_fit = True, context_length = 610_000),
    # A 40 GiB model splits across both cards; without the one-card gate Auto shrinks.
    "two_cards": dict(
        memory = ((0, 40_000, 48_000), (1, 40_000, 48_000)), size_gib = 40, raise_cost_mib = 1024
    ),
    # GPU 0, which the plan uses, is not proven.
    "ineligible_card": dict(proven = {1}),
}


@pytest.mark.parametrize("case", list(_KEPT))
def test_these_auto_contexts_are_kept(
    tmp_path, _inkling_host, _inkling_log, _cuda_rows, monkeypatch, case
):
    kw = dict(_KEPT[case])
    for name, value in kw.pop("env", {}).items():
        monkeypatch.setenv(name, value)
    if "proven" in kw:
        _proven_cards(monkeypatch, kw.pop("proven"))
    launch = dict(
        arch = "qwen4exp",
        model_identifier = _QWEN4_ID,
        memory = ((0, 40_000, 48_000),),
        raise_cost_mib = 2048,
        n_ctx = 0,
        kv_per_cell = 48 * 1024,
        qsa_layers = True,
    )
    launch.update(kw)
    _backend, cmd = _inkling_launch(tmp_path, **launch)
    assert "2048" not in _ubatch_values(cmd), cmd
    assert not any("so --ubatch-size" in line for line in _inkling_log), _inkling_log
    if case == "explicit_context":
        assert _ctx(cmd) == 600_000, cmd


@pytest.mark.parametrize(
    "kwargs",
    [dict(tensor_parallel = True), dict(extra_args = ["--n-cpu-moe", "1"])],
    ids = ["tensor_parallel", "n_cpu_moe"],
)
def test_two_card_plans_price_without_the_row_lists(
    tmp_path, _inkling_host, _cuda_rows, monkeypatch, kwargs
):
    def planned(sub, proven):
        _proven_cards(monkeypatch, proven)
        (tmp_path / sub).mkdir()
        _backend, cmd = _inkling_launch(
            tmp_path / sub,
            arch = "qwen4exp",
            model_identifier = _QWEN4_ID,
            memory = ((0, 40_000, 48_000), (1, 40_000, 48_000)),
            raise_cost_mib = 1024,
            n_ctx = 0,
            kv_per_cell = 48 * 1024,
            size_gib = 40,
            qsa_layers = True,
            **kwargs,
        )
        return _ctx(cmd)

    assert planned("rows", {0, 1}) == planned("dense", set())


def lc_floor():
    return llama_cpp_module._RESIDENT_MOE_UBATCH_CTX_FLOOR
