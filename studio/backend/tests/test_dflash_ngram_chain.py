# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

CHAIN_ENV = "UNSLOTH_DFLASH_NGRAM_CHAIN"


def _gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _dflash_gguf(path: Path, block_size = 16) -> str:
    kvs = [_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("dflash")]
    kvs.append(_gguf_str("dflash.block_size") + struct.pack("<II", 4, block_size))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return str(path)


def _flags(
    monkeypatch,
    tmp_path,
    *,
    moe = False,
    backend_kind = "cuda",
    spilled = False,
    split = False,
    flavor = "new",
    extra_args = None,
    spec_draft_n_max = None,
    speculative_type = "auto",
    arch = "muse-glimmer",
):
    backend = _flags_backend(monkeypatch)
    caps = dict(backend.probe_server_capabilities("/fake/llama-server"))
    caps["supports_spec_draft_adaptive"] = True
    caps["ngram_mod_flavor"] = flavor
    monkeypatch.setattr(
        lc.LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls, binary = None: caps)
    )
    backend._architecture = arch
    backend._model_identifier = "org/muse-glimmer-1.5-30b-gguf"
    backend._n_experts = 128 if moe else 0
    backend._n_layers = 52
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: False)
    assert (backend.n_moe_layers > 0) == moe
    drafter = _dflash_gguf(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    flags = backend._build_speculative_flags(
        speculative_type = speculative_type,
        spec_draft_n_max = spec_draft_n_max,
        extra_args = extra_args,
        model_identifier = "org/muse-glimmer-1.5-30b-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dflash_draft_path = drafter,
        spilled = spilled,
        split_across_gpus = split,
    )
    return backend, flags


def _depth(flags):
    return int(flags[flags.index("--spec-draft-n-max") + 1])


def _spec_type(flags):
    return flags[flags.index("--spec-type") + 1]


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (CHAIN_ENV, lc._DFLASH_DRAFT_N_MAX_ENV, lc._DFLASH_MUSE_DEEP_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)


def _assert_no_chain(flags):
    assert _spec_type(flags) == "draft-dflash"
    assert not any(f.startswith("--spec-ngram-mod") for f in flags)


@pytest.mark.parametrize("moe", [False, True])
def test_kill_switch_keeps_dflash_alone(monkeypatch, tmp_path, moe):
    monkeypatch.setenv(CHAIN_ENV, "0")
    _backend, flags = _flags(monkeypatch, tmp_path, moe = moe)
    _assert_no_chain(flags)
    assert "--spec-draft-adaptive" not in flags


@pytest.mark.parametrize("backend_kind", ["cuda", "rocm", "metal"])
def test_muse_auto_chains_by_default(monkeypatch, tmp_path, backend_kind):
    backend, flags = _flags(monkeypatch, tmp_path, backend_kind = backend_kind)
    assert _spec_type(flags) == "ngram-mod,draft-dflash"
    assert _depth(flags) == 7
    assert flags[flags.index("--spec-ngram-mod-n-max") + 1] == "64"
    assert backend._speculative_type == "draft-dflash"


def test_switch_name():
    assert lc._DFLASH_NGRAM_CHAIN_ENV == CHAIN_ENV


@pytest.mark.parametrize("backend_kind", ["vulkan", "unified", "sycl"])
def test_default_stays_off_on_unmeasured_backends(monkeypatch, tmp_path, backend_kind):
    _backend, flags = _flags(monkeypatch, tmp_path, backend_kind = backend_kind)
    _assert_no_chain(flags)


def test_user_chosen_dflash_keeps_dflash_alone(monkeypatch, tmp_path):
    _backend, flags = _flags(monkeypatch, tmp_path, speculative_type = "dflash")
    _assert_no_chain(flags)


def test_default_is_muse_only(monkeypatch, tmp_path):
    _backend, flags = _flags(monkeypatch, tmp_path, arch = "qwen3")
    _assert_no_chain(flags)


def test_user_spec_type_owns_the_spec_flags(monkeypatch, tmp_path):
    _backend, flags = _flags(monkeypatch, tmp_path, extra_args = ["--spec-type", "draft-dflash"])
    assert "ngram-mod,draft-dflash" not in flags
    assert not any(f.startswith("--spec-ngram-mod") for f in flags)


def test_opt_in_chains_a_user_chosen_dflash(monkeypatch, tmp_path):
    monkeypatch.setenv(CHAIN_ENV, "0")
    _b0, off = _flags(monkeypatch, tmp_path, speculative_type = "dflash")
    monkeypatch.setenv(CHAIN_ENV, "1")
    backend, flags = _flags(monkeypatch, tmp_path, speculative_type = "dflash")
    assert _spec_type(flags) == "ngram-mod,draft-dflash"
    assert _depth(flags) == _depth(off)
    i = flags.index("--spec-ngram-mod-n-max")
    assert flags[i + 1] == "64"
    assert flags[flags.index("--spec-ngram-mod-n-min") + 1] == "48"
    assert flags[flags.index("--spec-ngram-mod-n-match") + 1] == "24"
    assert flags.index("--model-draft") < flags.index("--spec-type")
    assert backend._speculative_type == "draft-dflash"


@pytest.mark.parametrize(
    "moe, spilled, split, flavor, extra_args",
    [
        (True, False, False, "new", None),
        (False, True, False, "new", None),
        (False, False, True, "new", None),
        (False, False, False, "legacy", None),
        (False, False, False, None, None),
        (False, False, False, "new", ["--spec-type", "draft-dflash"]),
    ],
)
@pytest.mark.parametrize("env", [None, "1"])
def test_no_chain_outside_its_scope(
    monkeypatch, tmp_path, env, moe, spilled, split, flavor, extra_args
):
    if env is not None:
        monkeypatch.setenv(CHAIN_ENV, env)
    _backend, flags = _flags(
        monkeypatch,
        tmp_path,
        moe = moe,
        spilled = spilled,
        split = split,
        flavor = flavor,
        extra_args = extra_args,
    )
    # extras naming a --spec-type own the spec flags: Studio then emits none of its own
    assert "--spec-type" not in flags or _spec_type(flags) == "draft-dflash"
    assert "ngram-mod,draft-dflash" not in flags
    assert not any(f.startswith("--spec-ngram-mod") for f in flags)


@pytest.mark.parametrize(
    "raw, default, dense, spilled, split, expected",
    [
        ("1", False, True, False, False, True),
        ("on", False, True, False, False, True),
        ("", False, True, False, False, False),
        ("", True, True, False, False, True),
        ("0", True, True, False, False, False),
        ("off", True, True, False, False, False),
        ("", True, False, False, False, False),
        ("", True, True, True, False, False),
        ("", True, True, False, True, False),
        ("1", False, False, False, False, False),
        ("1", False, True, True, False, False),
        ("1", False, True, False, True, False),
    ],
)
def test_chain_predicate(raw, default, dense, spilled, split, expected):
    env = {CHAIN_ENV: raw}
    got = lc._dflash_ngram_chain_wanted(
        dense = dense, spilled = spilled, split = split, default = default, env = env
    )
    assert got is expected


@pytest.mark.parametrize(
    "auto, arch, backend, gpus, expected",
    [
        (True, "muse-glimmer", "cuda", True, True),
        (False, "muse-glimmer", "cuda", True, False),
        (True, "qwen3", "cuda", True, False),
        (True, "muse-glimmer", "rocm", True, True),
        (True, "muse-glimmer", "vulkan", True, False),
        # Metal enumerates no GPU.
        (True, "muse-glimmer", "metal", False, True),
        (False, "muse-glimmer", "metal", False, False),
        (True, "qwen3", "metal", False, False),
        (True, "muse-glimmer", "unified", True, False),
        (True, "muse-glimmer", "cuda", False, False),
    ],
)
def test_chain_default(auto, arch, backend, gpus, expected):
    assert (
        lc._dflash_ngram_chain_default(auto = auto, arch = arch, backend = backend, gpus = gpus) is expected
    )


@pytest.mark.parametrize(
    "env, backend_kind", [(None, "cuda"), ("0", "cuda"), (None, "rocm"), ("1", "cuda")]
)
def test_a_launch_the_planner_cannot_check_keeps_dflash_alone(
    monkeypatch, tmp_path, env, backend_kind
):
    """Auto on a host with no KV estimate: the planner cannot check the chain's context cost, so the chain stands down."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.setenv(lc._AUTO_DFLASH_ENV, "1")
    if env is not None:
        monkeypatch.setenv(CHAIN_ENV, env)
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    caps = dict(backend.probe_server_capabilities())
    caps.update(supports_ngram_mod = True, ngram_mod_flavor = "new")
    backend.probe_server_capabilities = lambda _binary = None: dict(caps)
    backend._architecture = "muse-glimmer"
    backend._n_experts = 0
    assert backend.n_moe_layers == 0
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    monkeypatch.setattr(backend, "_amd_apu_wants_unified_memory", lambda gpu_indices = None: False)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, spec_draft_n_max = None, **kw: 1024
    priced = []
    real = backend._spec_verify_output_bytes

    def _record(*a, **kw):
        priced.append(int(kw.get("spec_draft_n_max") or 0))
        return real(*a, **kw)

    backend._spec_verify_output_bytes = _record
    cmd = h.placement._launch(
        backend,
        gguf,
        speculative_type = "auto",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        model_identifier = "org/muse-glimmer-1.5-30b-gguf",
    )["cmd"]
    types = [cmd[i + 1] for i, f in enumerate(cmd) if f == "--spec-type"]
    assert not backend._can_estimate_kv()
    assert backend._dflash_ngram_chain_plan is False
    assert types == ["draft-dflash"]
    assert "--spec-ngram-mod-n-max" not in cmd
    assert max(priced or [0]) == 0


def _metal_launch(
    monkeypatch,
    tmp_path,
    *,
    n_ctx = 0,
    budget_gib = 36,
    wired_gib = None,
    depth_bytes = 0,
    **intent,
):
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: True)
    drafter = _dflash_gguf(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
    caps = {**h.CAPS, "supports_ngram_mod": True, "ngram_mod_flavor": "new"}
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: dict(caps)),
    )
    from utils.models import gguf_metadata  # noqa: PLC0415

    monkeypatch.setattr(gguf_metadata, "read_gguf_architecture", lambda _path: "muse-glimmer")
    real_init = lc.GgufLoadIntent.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("dflash_draft_path", drafter)
        kwargs.setdefault("speculative_type", "auto")
        kwargs.update(intent)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(lc.GgufLoadIntent, "__init__", init)
    backend = lc.LlamaCppBackend()
    backend._architecture = "muse-glimmer"
    backend._n_experts = 0
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "metal")
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, spec_draft_n_max = None, **kw: (
        1024 + int(spec_draft_n_max or 0) * depth_bytes
    )
    cmd = h.metal_guard._launch(
        tmp_path,
        monkeypatch,
        n_ctx = n_ctx,
        backend = backend,
        real_fit = True,
        budget_bytes = int(budget_gib * 1024**3),
        wired_bytes = int((wired_gib or budget_gib) * 1024**3),
        weights_bytes = 4 * 1024**3,
        kv_per_token = 128 * 1024,
    )["cmd"]
    return backend, cmd


@pytest.mark.parametrize("n_ctx", [0, 65536])
def test_muse_auto_launches_the_chain_on_metal(monkeypatch, tmp_path, n_ctx):
    """No GPU is enumerated on a Mac: the chain's context cost is checked against the unified memory budget."""
    backend, cmd = _metal_launch(monkeypatch, tmp_path, n_ctx = n_ctx)
    assert backend._dflash_ngram_chain_plan is True
    assert _spec_type(cmd) == "ngram-mod,draft-dflash"
    assert _depth(cmd) == 7
    assert cmd[cmd.index("--spec-ngram-mod-n-max") + 1] == "64"


@pytest.mark.parametrize("n_ctx", [0, 65536])
@pytest.mark.parametrize(
    "budget_gib, wired_gib, kept",
    [(24, None, True), (17.5, None, False), (24, 17.5, False)],
)
def test_auto_drops_a_metal_drafter_that_cuts_the_context(
    monkeypatch, tmp_path, budget_gib, wired_gib, kept, n_ctx
):
    """17.5 GiB hold the full Auto context only without the drafter."""
    backend, cmd = _metal_launch(
        monkeypatch, tmp_path, n_ctx = n_ctx, budget_gib = budget_gib, wired_gib = wired_gib
    )
    assert cmd[cmd.index("-c") + 1] == "65536"
    assert ("--model-draft" in cmd) is kept
    assert (backend.spec_fallback_reason == "drafter_no_vram") is not kept


def test_a_chosen_dflash_stays_on_metal_at_the_depth_asked(monkeypatch, tmp_path):
    _backend, cmd = _metal_launch(
        monkeypatch,
        tmp_path,
        budget_gib = 14,
        speculative_type = "dflash",
        spec_draft_n_max = 3,
    )
    assert _spec_type(cmd) == "draft-dflash"
    assert _depth(cmd) == 3


@pytest.mark.parametrize(
    "budget_gib, wired_gib, n_ctx, asked, depth",
    [
        (32, None, 0, None, 3),
        (48, None, 0, None, 7),
        (32, None, 65536, None, 3),
        (32, None, 0, 7, 7),
        (48, None, 0, 3, 3),
        (48, 32, 0, None, 3),
        (48, 32, 65536, None, 3),
    ],
)
def test_a_chosen_dflash_goes_deep_on_metal_only_when_the_context_fits(
    monkeypatch, tmp_path, budget_gib, wired_gib, n_ctx, asked, depth
):
    """Draft tokens left empty: 7, or 3 where 7 would shorten the context. A typed number always stays."""
    _backend, cmd = _metal_launch(
        monkeypatch,
        tmp_path,
        n_ctx = n_ctx,
        budget_gib = budget_gib,
        wired_gib = wired_gib,
        depth_bytes = 2 * 1024**3,
        speculative_type = "dflash",
        spec_draft_n_max = asked,
    )
    assert _spec_type(cmd) == "draft-dflash"
    assert _depth(cmd) == depth
    if asked is None:
        assert cmd[cmd.index("-c") + 1] == "65536"


def test_the_metal_chain_can_be_turned_off(monkeypatch, tmp_path):
    monkeypatch.setenv(CHAIN_ENV, "0")
    backend, cmd = _metal_launch(monkeypatch, tmp_path)
    assert backend._dflash_ngram_chain_plan is False
    assert _spec_type(cmd) == "draft-dflash"
    assert _depth(cmd) == 7


@pytest.mark.parametrize(
    "budget_gib, wired_gib, explicit, expected",
    [
        (20, None, False, 65536),
        (10, None, False, 49152),
        (20, 10, False, 49152),
        (10, None, True, 0),
        (4, None, False, 0),
    ],
)
def test_metal_context_beside(monkeypatch, budget_gib, wired_gib, explicit, expected):
    gib = 1024**3
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "_apple_metal_memory_budget_bytes",
        staticmethod(lambda: budget_gib * gib),
    )
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "_apple_metal_wired_headroom_bytes",
        staticmethod(lambda: None if wired_gib is None else wired_gib * gib),
    )
    got = lc.LlamaCppBackend._metal_ctx_beside(
        65536, 4 * gib, lambda ctx: ctx * 128 * 1024, explicit = explicit
    )
    assert got == expected


_MIB = 1024 * 1024


@pytest.mark.parametrize(
    "ctx, cost_mib",
    [
        (8_192, 271.57),
        (180_224, 271.57),
        (195_072, 271.57),
        (199_936, 271.57),
        (200_192, 71.17),
        (232_192, 71.17),
        (232_448, 271.57),
        (568_320, 271.57),
        (568_576, 0),
        (587_776, 0),
    ],
)
def test_muse_chain_cost_follows_the_measured_steps(ctx, cost_mib):
    flat = 217 * _MIB
    price = lc._dflash_ngram_chain_rows_bytes(flat, ctx, measured = True)
    assert cost_mib * _MIB <= price <= cost_mib * 1.1 * _MIB
    # Another slot count, micro-batch, KV type or backend never gets a discount.
    assert lc._dflash_ngram_chain_rows_bytes(flat, ctx, measured = False) >= flat


def test_muse_chain_cost_above_the_measured_range_is_unchanged():
    assert lc._dflash_ngram_chain_rows_bytes(1000, 1_048_576, measured = True) == 1000
