# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import errno
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_metal_moe_ubatch as mac  # noqa: E402

import routes.models as models_routes
from core.inference import llama_cpp as L
from core.inference import mtp_head_build as H

F32 = 0
BLOCKS = 32
VOCAB = 64


def _write(
    path,
    arch,
    tensors,
    nextn = 0,
):
    path.parent.mkdir(parents = True, exist_ok = True)
    s = lambda v: struct.pack("<Q", len(v)) + v.encode()
    u32 = lambda k, v: s(f"{arch}.{k}") + struct.pack("<II", 4, v)
    kv = [s("general.architecture") + struct.pack("<I", 8) + s(arch)]
    kv += [
        u32("block_count", BLOCKS + nextn),
        u32("context_length", 262144),
        u32("embedding_length", 4096),
        u32("attention.head_count", 16),
        u32("attention.head_count_kv", 4),
        u32("attention.key_length", 256),
        u32("attention.value_length", 256),
        u32("full_attention_interval", 4),
    ]
    if nextn:
        kv.append(u32("nextn_predict_layers", nextn))
    infos, off = b"", 0
    for name, dims in tensors:
        n = 4
        for d in dims:
            n *= d
        infos += s(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, F32, off)
        off += -(-n // 32) * 32
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv)) + b"".join(kv) + infos
    path.write_bytes(head + bytes(-len(head) % 32) + bytes(off))
    return path


def _repo(
    tmp_path,
    arch = "qwen35",
    head_output = True,
    embedded = 0,
):
    snap = tmp_path / "hub" / "models--unsloth--Qwen3.5-9B-GGUF" / "snapshots" / ("a" * 40)
    embd = ("token_embd.weight", (16, VOCAB))
    out = [("output.weight", (16, VOCAB // 2))] if head_output else []
    main = _write(snap / "Qwen3.5-9B-UD-Q4_K_XL.gguf", arch, [embd], nextn = embedded)
    head = _write(
        snap / "MTP" / "mtp-Qwen3.5-9B-Q4_K.gguf",
        arch,
        [*out, embd, (f"blk.{BLOCKS}.nextn.eh_proj.weight", (32, 16))],
        nextn = 1,
    )
    return main, head


@pytest.mark.parametrize("arch", ["qwen35", "qwen35moe"])
def test_the_head_is_priced_as_one_block(tmp_path, arch):
    main, head = _repo(tmp_path, arch)
    b = L.LlamaCppBackend()
    b._read_gguf_metadata(str(main))
    n_ctx = 65536
    one_layer = n_ctx * 2 * 4 * 256 * 2
    assert b._mtp_draft_kv_bytes(n_ctx, drafter_path = str(head)) == one_layer


def test_the_embedding_of_the_head_stays_on_the_host(tmp_path):
    embd = 16 * VOCAB * 4
    _, head = _repo(tmp_path)
    assert L.LlamaCppBackend()._mtp_draft_card_bytes(str(head)) == head.stat().st_size - embd
    _, tied = _repo(tmp_path / "tied", head_output = False)
    assert L.LlamaCppBackend()._mtp_draft_card_bytes(str(tied)) == tied.stat().st_size


@pytest.mark.parametrize(
    "gib, ctx, kv, slots, projector, metal, fits",
    [
        (24, 0, None, 4, True, False, True),
        (16, 0, None, 4, True, False, False),
        (12, 0, None, 4, True, False, False),
        (12, 32768, None, 4, True, False, True),
        (12, 131072, None, 4, True, False, False),
        (12, 131072, "q8_0", 4, False, False, True),
        (9, 32768, None, 4, False, False, True),
        (9, 32768, None, 4, True, False, False),
        (0, 32768, None, 4, True, False, False),
        (0, 32768, None, 4, True, True, True),
    ],
)
def test_the_head_joins_only_where_nothing_gives_way(
    tmp_path, monkeypatch, gib, ctx, kv, slots, projector, metal, fits
):
    main, head = _repo(tmp_path)
    b = L.LlamaCppBackend()
    b._read_gguf_metadata(str(main))
    sizes = {str(main): 5689 << 20, "mmproj": 875 << 20}
    monkeypatch.setattr(b, "_get_gguf_size_bytes", sizes.get)
    monkeypatch.setattr(b, "_mtp_draft_card_bytes", lambda _p: 473 << 20)
    per_token = {"f16": 32768, "q8_0": 17408}
    monkeypatch.setattr(b, "_estimate_kv_cache_bytes", lambda n, t, **_k: per_token[t] * n)
    monkeypatch.setattr(L, "_metal_capable_host", lambda: metal)
    monkeypatch.setattr(b, "_apple_metal_memory_budget_bytes", lambda: 24 << 30)
    got = b._built_mtp_head_fits(
        str(main),
        "mmproj" if projector else None,
        str(head),
        ctx,
        kv,
        slots,
        512,
        gib * 0.97 * 1024,
    )
    assert got is fits


def test_only_a_head_from_the_cache_counts_as_built(world):
    path = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    assert H.is_built_mtp_head(path)
    assert not H.is_built_mtp_head(str(world.plain)) and not H.is_built_mtp_head(None)


def test_the_expected_cost_is_the_real_one():
    n_embd, n_vocab = 4096, 248320
    q6 = n_embd * n_vocab * 25 // 32
    weights, per_token = H.expected_cost(REPO, n_embd, n_vocab, q6)
    src = H._SOURCES[REPO.lower()]
    assert weights == src.block_size + H._DRAFT_VOCAB * n_embd * 25 // 32 and per_token == 4096
    assert H.expected_cost(REPO, n_embd, n_vocab, n_embd * n_vocab * 2) is None
    assert H.expected_cost("unsloth/Qwen3.8-27B-GGUF", n_embd, n_vocab, q6) is None


def test_the_load_and_the_estimate_find_the_built_head(world, monkeypatch):
    monkeypatch.setitem(H.build_mtp_head.__kwdefaults__, "fetch", world.fetch)
    b = L.LlamaCppBackend()
    monkeypatch.setattr(b, "_download_companion_gguf", lambda **_k: None)
    monkeypatch.setattr(L, "hf_env_offline", lambda: False)
    load = lambda pays, repo = REPO: b._download_mtp(
        hf_repo = repo, near_path = str(world.plain), allow_nested = False, head_pays = pays
    )
    assert load(lambda: False) is None and world.fetch.calls == 0
    assert load(pytest.fail, "unsloth/Qwen3.8-27B-GGUF") is None
    monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, "0")
    assert load(lambda: True) is None and world.fetch.calls == 0
    assert models_routes._resolve_mtp_drafter(str(world.plain)) == (None, 0)
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV)
    path = load(lambda: True)
    assert H.is_built_mtp_head(path)
    assert models_routes._resolve_mtp_drafter(str(world.plain)) == (path, os.path.getsize(path))
    monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, "0")
    assert models_routes._resolve_mtp_drafter(str(world.plain)) == (None, 0)


@pytest.mark.parametrize(
    "gib, ctx, family, marker, switch, pays",
    [
        (24, 0, "cuda", True, "1", True),
        (24, 0, "cuda", True, None, False),
        (24, 0, "cuda", False, None, False),
        (24, 0, "cuda", False, "1", True),
        (16, 0, "cuda", True, None, False),
        (12, 0, "cuda", True, None, False),
        (12, 32768, "cuda", True, "1", True),
        (12, 262144, "cuda", True, None, False),
        (0, 0, "cuda", True, None, False),
        (0, 32768, "cuda", True, "1", False),
        (24, 0, "rocm", True, None, False),
        (24, 0, "rocm", True, "1", True),
        (24, 0, "metal", True, None, False),
        (24, 0, "metal", True, "1", True),
        (8, 0, "metal", True, "1", False),
    ],
)
def test_the_head_is_only_fetched_where_the_plan_can_keep_it(
    tmp_path, monkeypatch, gib, ctx, family, marker, switch, pays
):
    lib = tmp_path / "bin"
    lib.mkdir()
    binary = lib / "llama-server"
    binary.write_bytes(b"x")
    (lib / "libllama.so").write_bytes(
        b"\0LLAMA_MTP_KV_ONLY_Q35\0" if marker else b"\0LLAMA_MTP_KV_ONLY\0"
    )
    main, _ = _repo(tmp_path)
    b = L.LlamaCppBackend()
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    if switch:
        monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, switch)
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b: family)
    monkeypatch.setattr(L, "_metal_capable_host", lambda: family == "metal")
    monkeypatch.setattr(
        L.LlamaCppBackend, "_apple_metal_memory_budget_bytes", lambda *_a, **_k: gib << 30
    )
    gpus = [(0, gib * 1000, gib * 1019)] if gib else []
    monkeypatch.setattr(b, "_get_gpu_memory", lambda *_a, **_k: gpus)
    monkeypatch.setattr(L, "expected_mtp_head_cost", lambda *_a: (473 << 20, 4096))
    monkeypatch.setattr(
        L.LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _p: 5700 << 20)
    )
    monkeypatch.setattr(
        L.LlamaCppBackend, "_estimate_kv_cache_bytes", lambda _s, ctx, *_a, **_k: 32768 * ctx
    )
    asked = lambda: b._qwen35_head_can_pay(REPO, str(main), None, ctx, None, 4, str(binary))
    assert asked() is pays
    if family == "cuda" and pays:
        gpus[0] = (0, 3000, gib * 1019)
        assert asked() is False
        monkeypatch.setattr(b, "gpu_footprint_gb", lambda: {0: gib - 3.0})
        assert asked() is True


@pytest.mark.parametrize("family", ["cuda", "rocm", "vulkan", "sycl", "unified", "metal"])
@pytest.mark.parametrize("mode", ["auto", "mtp", "mtp+ngram"])
@pytest.mark.parametrize("switch", [None, "0", "1"])
def test_no_choice_of_the_user_fetches_the_head_off_a_mac(world, monkeypatch, family, mode, switch):
    import test_llama_cpp_remote_non_chat_gguf_preflight as remote

    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    if switch:
        monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, switch)
    monkeypatch.setitem(H.build_mtp_head.__kwdefaults__, "fetch", world.fetch)
    monkeypatch.setattr(L, "hf_env_offline", lambda: False)
    monkeypatch.setattr(L, "_metal_capable_host", lambda: family == "metal")
    b = L.LlamaCppBackend()
    remote._repo_load(monkeypatch, b, [])
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b = None: family)
    monkeypatch.setattr(b, "_shared_mtp_head_wanted", lambda *_a, **_k: True)
    monkeypatch.setattr(L.LlamaCppBackend, "_built_mtp_head_fits", lambda *_a, **_k: True)
    monkeypatch.setattr(b, "_get_gpu_memory", lambda *_a, **_k: [(0, 24000, 24564)])
    monkeypatch.setitem(L._SHARED_MTP_HEAD_METAL_MIB, 8, 1)
    monkeypatch.setattr(b, "_apple_metal_memory_budget_bytes", lambda **_k: 24 << 30)
    monkeypatch.setattr(b, "_download_gguf", lambda **_k: str(world.plain))
    for name in ("_download_mmproj", "_download_dspark", "_download_dflash"):
        monkeypatch.setattr(b, name, lambda **_k: None)

    def answered(**_k):
        b._companion_absence_unproven = False

    monkeypatch.setattr(b, "_download_companion_gguf", answered)
    monkeypatch.setattr(remote.diffusion_compat, "_read_gguf_header", lambda *_a, **_k: None)
    fetched = []

    def launch(*_a, **_k):
        raise RuntimeError("stop here")

    real = b._download_mtp

    def download(**kw):
        got = real(**kw)
        fetched.append(got)
        monkeypatch.setattr(b, "_read_gguf_metadata", launch)
        return got

    monkeypatch.setattr(b, "_download_mtp", download)
    with pytest.raises(RuntimeError, match = "stop here"):
        b.load_model(
            L.GgufLoadIntent(
                hf_repo = REPO,
                hf_variant = "Q4_K_XL",
                model_identifier = REPO,
                speculative_type = mode,
                n_parallel = 4,
            )
        )
    wants = switch != "0" and (family == "metal" or switch == "1")
    assert len(fetched) == 1 and bool(fetched[0]) is wants
    assert world.fetch.calls == (2 if wants else 0)
    if wants and family == "metal":
        assert H.is_shared_mtp_head(fetched[0]), "picked by hand or not, a Mac gets the shared head"


def test_a_repo_that_does_not_answer_costs_no_request_and_no_day(world, monkeypatch):
    monkeypatch.setitem(H.build_mtp_head.__kwdefaults__, "fetch", world.fetch)
    monkeypatch.setattr(L, "hf_env_offline", lambda: False)
    b = L.LlamaCppBackend()
    answers = [False, True, False]

    def listing(**_k):
        b._companion_absence_unproven = not answers.pop(0)

    monkeypatch.setattr(b, "_download_companion_gguf", listing)
    load = lambda: b._download_mtp(
        hf_repo = REPO, near_path = str(world.plain), allow_nested = False, head_pays = lambda: True
    )
    assert load() is None and world.fetch.calls == 0 and world.files() == []
    path = load()  # the network is back
    assert H.is_built_mtp_head(path) and world.fetch.calls == 2
    assert load() == path and world.fetch.calls == 2


@pytest.mark.parametrize("fault", ["ConnectError", "ConnectTimeout"])
def test_a_host_that_cannot_be_reached_is_asked_once(world, monkeypatch, fault):
    import httpx

    asked = []

    def stream(*_a, **_k):
        asked.append(1)
        raise getattr(httpx, fault)("no route")

    monkeypatch.setattr(httpx, "stream", stream)
    assert H.build_mtp_head(REPO, str(world.plain)) is None
    assert len(asked) == 1


@pytest.mark.parametrize(
    "gib, ctx, slots, reads, switch, wanted, pays",
    [
        (12, 0, 4, True, None, True, True),
        (12, 0, 4, "LLAMA_SPEC_LONG_ROWS", None, False, False),
        (12, 0, 4, "LLAMA_MTP_KV_WINDOW", None, False, False),
        (12, 0, 4, True, "0", False, False),
        (12, 0, 2, True, None, False, False),
        (10, 0, 4, True, None, True, True),
        (8, 0, 4, True, None, True, False),
        (6, 0, 4, True, None, True, False),
        (10, 262144, 4, True, None, True, False),
        (0, 0, 4, True, None, True, False),
    ],
)
def test_a_shared_head_needs_only_a_card_that_holds_the_model(
    tmp_path, monkeypatch, gib, ctx, slots, reads, switch, wanted, pays
):
    lib = tmp_path / "bin"
    lib.mkdir()
    binary = lib / "llama-server"
    binary.write_bytes(b"x")
    for name, switches in (
        ("libllama.so", ("LLAMA_MTP_KV_ONLY_Q35", "LLAMA_MTP_KV_WINDOW")),
        ("libllama-common.so.0", ("LLAMA_SPEC_EXTEND", "LLAMA_SPEC_LONG_ROWS")),
    ):
        names = [
            n for n in switches if n[-8:] not in ("V_WINDOW", "ONG_ROWS") or reads in (True, n)
        ]
        (lib / name).write_bytes(b"\0" + b"".join(n.encode() + b"\0" for n in names))
    main, _ = _repo(tmp_path)
    b = L.LlamaCppBackend()
    for name in (L._QWEN35_MTP_HEAD_ENV, L._SHARED_MTP_HEAD_ENV):
        monkeypatch.delenv(name, raising = False)
    if switch:
        monkeypatch.setenv(L._SHARED_MTP_HEAD_ENV, switch)
    pay = lambda: b._qwen35_head_can_pay(REPO, str(main), None, ctx, None, slots, str(binary))
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b: "cuda")
    monkeypatch.setattr(L, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(L, "_QWEN35_MTP_HEAD_BACKENDS", frozenset({"cuda"}))
    monkeypatch.setattr(
        b, "_get_gpu_memory", lambda *_a, **_k: [(0, gib * 1000, gib * 1019)] if gib else []
    )
    monkeypatch.setattr(L, "expected_mtp_head_cost", lambda *_a: (473 << 20, 4096))
    monkeypatch.setattr(
        L.LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _p: 5700 << 20)
    )
    monkeypatch.setattr(
        L.LlamaCppBackend, "_estimate_kv_cache_bytes", lambda _s, ctx, *_a, **_k: 17408 * ctx
    )
    assert L.LlamaCppBackend._shared_mtp_head_wanted(str(binary), slots) is wanted
    assert pay() is False
    monkeypatch.setattr(L, "_SHARED_MTP_HEAD_AUTO_WIDTHS", frozenset({4096}))
    assert pay() is pays


SMALL = {L._SPEC_LONG_ROWS_ENV: "64"}
LARGE = {L._SPEC_LONG_ROWS_ENV: "128", L._SPEC_EXTEND_ENV: "16"}


@pytest.mark.parametrize(
    "width, total_mib, copying",
    [
        *((2560, t, None) for t in (None, 6144, 8192)),
        *((2560, t, LARGE) for t in (10240, 12288, 24576)),
        *((4096, t, None) for t in (None, 6144, 8192)),
        (4096, 10240, SMALL),
        *((4096, t, LARGE) for t in (12288, 16380, 24576)),
    ],
)
def test_the_head_copies_with_what_the_card_has_room_for(monkeypatch, width, total_mib, copying):
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    auto = width in L._SHARED_MTP_HEAD_AUTO_WIDTHS
    assert auto is (width == 2560)
    assert L._shared_mtp_head_copying(width, total_mib) == (copying if auto else None)
    monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, "1")
    assert L._shared_mtp_head_copying(width, total_mib) == copying
    if copying:
        env = L._shared_mtp_head_env(copying)
        switches = (L._SPEC_LONG_ROWS_ENV, L._SPEC_EXTEND_ENV)
        assert {k: env[k] for k in switches if k in env} == copying
        assert env[L._MTP_KV_WINDOW_ENV] == "8192"


mac_models = mac.models


def _without_drafter(cmd):
    rest, spec, args = [], {}, iter(cmd)
    for a in args:
        if a.startswith("--spec-") or a == "--model-draft":
            spec[a] = None if a == "--spec-default" else next(args)
        elif a in ("--port", "--api-key-file"):
            next(args)
        else:
            rest.append(a)
    return rest, spec


@pytest.mark.parametrize(
    "ram_gb, load, switch, joins",
    [
        (16, {}, None, True),
        (24, {}, None, True),
        (128, {}, None, True),
        (24, {"n_ctx": 131072}, None, True),
        (16, {"n_ctx": 90112}, None, False),
        (24, {}, "0", False),
        (24, {"n_parallel": 1, "n_parallel_from_default": False}, None, False),
        (24, {"speculative_type": "off"}, None, False),
    ],
)
def test_on_a_mac_the_head_changes_only_the_drafter(
    mac_models, tmp_path, monkeypatch, ram_gb, load, switch, joins
):
    monkeypatch.setitem(mac.WORKING_SET, 16, 10922)
    monkeypatch.setattr(H, "_heads_dir", lambda: tmp_path / "heads")
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    if switch:
        monkeypatch.setenv(L._QWEN35_MTP_HEAD_ENV, switch)
    launched = []
    for with_head in (False, True):
        backend, path = mac._backend(
            mac_models,
            mac._matrix._subdir(tmp_path, f"head{with_head}"),
            monkeypatch,
            ram_gb,
            model = "Qwen3.5-9B-UD-Q4_K_XL",
        )
        monkeypatch.setattr(L, "_metal_capable_host", lambda: True)
        monkeypatch.setattr(L, "_llama_backend_is_metal", lambda _b: True)
        caps = {
            **backend.probe_server_capabilities(None),
            "supports_ngram_mod": True,
            "ngram_mod_flavor": "new",
            "supports_spec_draft_p_min": True,
            "supports_spec_draft_sampling": True,
        }
        backend.probe_server_capabilities = lambda _binary = None, caps = caps: caps
        head = H._head_path(str(path), True)
        _write(head, "qwen35", [("output_norm.weight", (16,))], nextn = 1)
        kw = {
            "n_ctx": 0,
            "n_parallel": 4,
            "n_parallel_from_default": True,
            "speculative_type": "auto",
            **load,
        }
        if with_head and L._qwen35_mtp_head_on():
            kw["mtp_draft_path"] = str(head)
        launch = mac._matrix._launch(backend, path, **kw)
        launched.append((*_without_drafter(launch["cmd"]), launch["env"]))
    (today, ngram, _), (argv, spec, env) = launched
    assert argv == today
    if not joins:
        assert spec == ngram and L._MTP_KV_WINDOW_ENV not in env
        return
    assert "--spec-default" in ngram and spec["--model-draft"].endswith("-shared.gguf")
    assert spec["--spec-type"] == "ngram-mod,draft-mtp"
    knobs = [spec[f"--spec-ngram-mod-{n}"] for n in ("n-match", "n-min", "n-max")]
    assert knobs == ["64", "48", "64"]
    assert spec["--spec-draft-p-min"] == "0.5"
    assert L._shared_mtp_head_env(LARGE).items() <= env.items()


@pytest.mark.parametrize("gib, pays", [(4, False), (6, False), (9, True), (12, True)])
def test_on_a_mac_the_head_is_only_fetched_where_it_can_join(tmp_path, monkeypatch, gib, pays):
    main, _ = _repo(tmp_path)
    b = L.LlamaCppBackend()
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b: "metal")
    monkeypatch.setattr(
        L.LlamaCppBackend, "_shared_mtp_head_wanted", staticmethod(lambda *_a, **_k: True)
    )
    monkeypatch.setattr(L, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(
        L.LlamaCppBackend,
        "_apple_metal_memory_budget_bytes",
        lambda *_a, ignore_available = False: gib << 30 if ignore_available else 1 << 30,
    )
    monkeypatch.setattr(
        L.LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _p: 5700 << 20)
    )
    monkeypatch.setattr(
        L.LlamaCppBackend, "_estimate_kv_cache_bytes", lambda _s, ctx, *_a, **_k: 17408 * ctx
    )
    asked = lambda **kw: b._qwen35_head_can_pay(REPO, str(main), None, 0, None, 4, "x", **kw)
    assert asked() is pays
    assert asked(mtp_asked = True, shares = True) is pays, "picked by hand: the same check"
    assert asked(mtp_asked = True), "a head with its own matrices stays unchecked"


PICKED = {"n_ctx": 0, "speculative_type": "mtp"}
MANUAL = {"gpu_memory_mode": "manual", "gpu_layers": 32}
NO_ROOM = "mtp_head_no_room"


@pytest.mark.parametrize(
    "ram_gb, load, switch, joins, reason",
    [
        (16, {}, None, True, None),
        (24, {}, None, True, None),
        (24, {"n_parallel": 1, "n_parallel_from_default": False}, None, True, None),
        (24, {"speculative_type": "mtp+ngram"}, None, True, None),
        (16, {"n_ctx": 65536}, None, True, None),
        (16, {"n_ctx": 90112}, None, False, NO_ROOM),
        (16, {"n_ctx": 90112, "speculative_type": "mtp+ngram"}, None, False, NO_ROOM),
        (8, {}, None, False, NO_ROOM),
        (16, {}, "0", False, "mtp_not_in_model"),
        (24, MANUAL, None, False, "mtp_not_in_model"),
        (24, {"extra_args": ["-ngl", "20"]}, None, False, "mtp_not_in_model"),
    ],
)
def test_on_a_mac_mtp_picked_by_hand_gets_autos_head_and_check(
    mac_models, tmp_path, monkeypatch, ram_gb, load, switch, joins, reason
):
    monkeypatch.setitem(mac.WORKING_SET, 16, 10922)
    monkeypatch.setitem(mac.WORKING_SET, 8, 5461)
    monkeypatch.setattr(H, "_heads_dir", lambda: tmp_path / "heads")
    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    monkeypatch.delenv(L._MAC_PICKED_MTP_HEAD_ENV, raising = False)
    if switch:
        monkeypatch.setenv(L._MAC_PICKED_MTP_HEAD_ENV, switch)
    monkeypatch.setattr(L, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(L, "_llama_backend_is_metal", lambda _b: True)
    launched = []
    for with_head in (False, True):
        backend, path = mac._backend(
            mac_models,
            mac._matrix._subdir(tmp_path, f"picked{with_head}"),
            monkeypatch,
            ram_gb,
            model = "Qwen3.5-9B-UD-Q4_K_XL",
        )
        caps = {
            **backend.probe_server_capabilities(None),
            "supports_ngram_mod": True,
            "ngram_mod_flavor": "new",
        }
        monkeypatch.setattr(backend, "probe_server_capabilities", lambda _binary = None, c = caps: c)
        monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda _b = None: "metal")
        monkeypatch.setattr(
            L.LlamaCppBackend, "_shared_mtp_head_wanted", staticmethod(lambda *_a, **_k: True)
        )
        head = H._head_path(str(path), True)
        _write(head, "qwen35", [("output_norm.weight", (16,))], nextn = 1)
        kw = {"n_parallel": 4, "n_parallel_from_default": True, **PICKED, **load}
        if with_head:
            kw["mtp_draft_path"] = str(head)
        launch = mac._matrix._launch(backend, path, **kw)
        launched.append((*_without_drafter(launch["cmd"]), launch["env"], backend))
    (plain, _, _, _), (argv, spec, env, backend) = launched
    assert argv == plain, "the head joins the plan and costs no context"
    assert backend.spec_fallback_reason == reason
    if not joins:
        assert "--model-draft" not in spec and L._MTP_KV_WINDOW_ENV not in env
        return
    assert spec["--model-draft"].endswith("-shared.gguf")
    assert spec["--spec-type"].endswith("draft-mtp")
    assert L._shared_mtp_head_env(LARGE).items() <= env.items()


@pytest.mark.parametrize("room, own", [(True, None), (False, None), (False, "own.gguf")])
def test_a_picked_head_that_cannot_be_built_falls_back_to_the_older_one(
    world, monkeypatch, room, own
):
    import test_llama_cpp_remote_non_chat_gguf_preflight as remote

    monkeypatch.delenv(L._QWEN35_MTP_HEAD_ENV, raising = False)
    monkeypatch.setattr(L, "_metal_capable_host", lambda: True)
    b = L.LlamaCppBackend()
    remote._repo_load(monkeypatch, b, [])
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda _b = None: "metal")
    monkeypatch.setattr(b, "_shared_mtp_head_wanted", lambda *_a, **_k: True)
    monkeypatch.setattr(b, "_download_gguf", lambda **_k: str(world.plain))
    for name in ("_download_mmproj", "_download_dspark", "_download_dflash"):
        monkeypatch.setattr(b, name, lambda **_k: None)
    monkeypatch.setattr(b, "_qwen35_head_can_pay", lambda *_a, **_k: room)
    monkeypatch.setattr(remote.diffusion_compat, "_read_gguf_header", lambda *_a, **_k: None)
    asked = []
    monkeypatch.setattr(L, "built_mtp_head", lambda path: asked.append(path))

    def offline(**kw):
        assert kw["shared_head"] is (own is None), "an own draft model keeps the launch it had"
        kw["head_pays"]()
        monkeypatch.setattr(b, "_read_gguf_metadata", stop)

    def stop(*_a, **_k):
        raise RuntimeError("stop here")

    monkeypatch.setattr(b, "_download_mtp", offline)
    with pytest.raises(RuntimeError, match = "stop here"):
        b.load_model(
            L.GgufLoadIntent(
                hf_repo = REPO,
                hf_variant = "Q4_K_XL",
                model_identifier = REPO,
                speculative_type = "mtp",
                n_parallel = 1,
                extra_args = ["--model-draft", own] if own else None,
            )
        )
    assert asked == ([str(world.plain)] if room else [])
    assert b._mtp_head_no_room is (own is None and not room)


@pytest.mark.parametrize("width", [2560, 4096])
def test_on_a_mac_the_head_needs_room_that_the_plan_left(width):
    need = L._SHARED_MTP_HEAD_METAL_MIB[width]
    assert L._metal_mtp_head_copying(width, need) == LARGE
    assert L._metal_mtp_head_copying(width, need - 1) is None
    assert L._metal_mtp_head_copying(width, None) is None
    assert L._metal_mtp_head_copying(5120, 1 << 20) is None


def _model(
    path,
    with_head,
    fill,
    vocab = 40,
    n_embd = 8,
):
    s = lambda v: struct.pack("<Q", len(v.encode())) + v.encode()
    arr = lambda t, items: struct.pack("<IIQ", 9, t, len(items)) + b"".join(items)
    base = [chr(ord("a") + i) for i in range(20)]
    merged = [base[i] + base[i + 1] for i in range(0, 19)]
    words = base + merged + ["<end>"]
    kv = [
        s("general.architecture") + struct.pack("<I", 8) + s("qwen35"),
        s("qwen35.block_count") + struct.pack("<II", 4, 2 if with_head else 1),
        s("qwen35.embedding_length") + struct.pack("<II", 4, n_embd),
        s("tokenizer.ggml.tokens") + arr(8, [s(w) for w in words]),
        s("tokenizer.ggml.token_type")
        + arr(5, [struct.pack("<i", 3 if w == "<end>" else 1) for w in words]),
        s("tokenizer.ggml.merges") + arr(8, [s(f"{w[0]} {w[1]}") for w in merged]),
    ]
    if with_head:
        kv.append(s("qwen35.nextn_predict_layers") + struct.pack("<II", 4, 1))
    names = [
        ("token_embd.weight", (n_embd, vocab)),
        ("output.weight", (n_embd, vocab)),
        ("output_norm.weight", (n_embd,)),
    ]
    names += [("blk.0.attn_norm.weight", (n_embd,))]
    if with_head:
        names += [
            ("blk.1.attn_norm.weight", (n_embd,)),
            ("blk.1.nextn.eh_proj.weight", (2 * n_embd, n_embd)),
        ]
    infos, data = b"", b""
    for i, (name, dims) in enumerate(names):
        n = int(np.prod(dims))
        infos += s(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, F32, len(data))
        data += (np.arange(n, dtype = "<f4") + 1000 * (fill + i)).astype("<f4").tobytes()
        data += bytes(-len(data) % 32)
    head = struct.pack("<IIQQ", 0x46554747, 3, len(names), len(kv)) + b"".join(kv) + infos
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(head + bytes(-len(head) % 32) + data)
    return path


def _tensor(path, name):
    with open(path, "rb") as f:
        h = H._Header(f)
        dims, _type, off = h.tensors[name]
        f.seek(h.data + off)
        return np.frombuffer(f.read(4 * int(np.prod(dims))), dtype = "<f4").reshape(dims[::-1])


REPO = "unsloth/Qwen3.5-9B-GGUF"


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr("utils.paths.storage_roots.cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(H, "_DRAFT_VOCAB", 30)
    monkeypatch.setattr(H, "_MAX_ROW_BYTES", 4)
    monkeypatch.setattr(H, "_failed_here", {})
    hub = tmp_path / "hub" / "models--unsloth--Qwen3.5-9B-GGUF" / "snapshots" / "rev"
    plain = _model(hub / "Qwen3.5 9B \u00fc-UD-Q4_K_XL.gguf", False, fill = 1)
    full = _model(tmp_path / "full.gguf", True, fill = 50)
    raw = full.read_bytes()
    with open(full, "rb") as f:
        h = H._Header(f)
    block = h.data + h.tensors["blk.1.attn_norm.weight"][2]
    src = H._Source(
        "unsloth/x",
        "full.gguf",
        "rev",
        hashlib.sha256(raw[: h.data]).hexdigest(),
        h.data,
        block,
        len(raw) - block,
        hashlib.sha256(raw[block:]).hexdigest(),
    )
    monkeypatch.setitem(H._SOURCES, REPO.lower(), src)

    def fetch(_src, start, size, _sha, _cancel, _deadline):
        fetch.calls += 1
        return raw[start : start + size]

    fetch.calls = 0
    cache = tmp_path / "cache" / "mtp-heads"
    files = lambda: sorted(p.suffix for p in cache.iterdir()) if cache.is_dir() else []
    return SimpleNamespace(
        plain = plain, full = full, raw = raw, src = src, fetch = fetch, files = files, cache = cache
    )


def test_the_head_is_built_from_the_plain_file_and_one_block(world):
    path = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    with open(path, "rb") as f:
        head = H._Header(f)
        _dims, _type, off = head.tensors["d2t"]
        f.seek(head.data + off)
        ids = np.frombuffer(f.read(30 * 8), dtype = "<i8")
    assert set(head.tensors) == {
        "output.weight",
        "d2t",
        "output_norm.weight",
        "token_embd.weight",
        "blk.1.attn_norm.weight",
        "blk.1.nextn.eh_proj.weight",
    }
    assert head.kv["qwen35.nextn_predict_layers"] == 1 and head.kv["qwen35.block_count"] == 2
    for name in ("blk.1.attn_norm.weight", "blk.1.nextn.eh_proj.weight"):
        assert (_tensor(path, name) == _tensor(world.full, name)).all()
    for name in ("token_embd.weight", "output_norm.weight"):
        assert (_tensor(path, name) == _tensor(world.plain, name)).all()
    assert len(set(ids)) == 30 and 39 in ids
    assert (_tensor(path, "output.weight") == _tensor(world.plain, "output.weight")[ids]).all()

    assert H.build_mtp_head(REPO, str(world.plain), offline = True, fetch = pytest.fail) == path
    assert H.built_mtp_head(str(world.plain)) == path
    assert world.fetch.calls == 2 and world.files() == [".gguf", ".json"]


def test_a_shared_head_brings_no_matrix_of_its_own(world, monkeypatch):
    own = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    monkeypatch.setattr(H, "_MAX_ROW_BYTES", 0)
    path = H.build_mtp_head(REPO, str(world.plain), shared = True, fetch = world.fetch)
    with open(path, "rb") as f:
        assert set(H._Header(f).tensors) == {
            "output_norm.weight",
            "blk.1.attn_norm.weight",
            "blk.1.nextn.eh_proj.weight",
        }
    assert (_tensor(path, "output_norm.weight") == _tensor(world.plain, "output_norm.weight")).all()
    name = "blk.1.nextn.eh_proj.weight"
    assert (_tensor(path, name) == _tensor(world.full, name)).all()
    # the two kinds do not answer for each other: a llama.cpp without the switch cannot load the shared one
    assert path != own and H.built_mtp_head(str(world.plain)) == own
    assert H.built_mtp_head(str(world.plain), True) == path
    assert H.is_shared_mtp_head(path) and H.is_built_mtp_head(path)
    assert not H.is_shared_mtp_head(own) and not H.is_shared_mtp_head(None)
    shutil.rmtree(world.plain.parents[2])
    H.prune_mtp_heads()
    assert world.files() == []


@pytest.mark.parametrize("repo", ["unsloth/Qwen3.8-27B-GGUF", "someone/Qwen3.5-9B-GGUF", None])
def test_only_the_two_known_repositories_build_a_head(tmp_path, repo):
    assert H.build_mtp_head(repo, str(tmp_path / "x.gguf"), fetch = pytest.fail) is None


def test_offline_without_a_built_head_asks_nobody(world):
    assert H.build_mtp_head(REPO, str(world.plain), offline = True, fetch = pytest.fail) is None
    assert world.files() == []


def test_a_failed_download_is_not_repeated_at_every_start(world, monkeypatch):
    def broken(*_a):
        broken.calls += 1
        raise OSError("no network")

    broken.calls = 0
    for _ in range(2):
        assert H.build_mtp_head(REPO, str(world.plain), fetch = broken) is None
    monkeypatch.setattr(H, "_failed_here", {})
    assert H.build_mtp_head(REPO, str(world.plain), fetch = broken) is None
    assert broken.calls == 1 and world.files() == [".failed"]
    (note,) = world.cache.iterdir()
    os.utime(note, (1, 1))
    assert H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)


@pytest.mark.parametrize(
    "fault", ["full disk before", "full disk while writing", "no folder", "16-bit"]
)
def test_a_machine_that_cannot_hold_the_head_loads_without_it(world, monkeypatch, fault):
    fetch = pytest.fail
    if fault == "full disk before":
        usage = SimpleNamespace(free = 1 << 30)
        monkeypatch.setattr(H.shutil, "disk_usage", lambda _p: usage)
    elif fault == "no folder":
        world.cache.parent.write_text("a file where the cache folder should be")
    elif fault == "16-bit":
        fetch = world.fetch
        monkeypatch.setattr(H, "_MAX_ROW_BYTES", 1.1)
    else:
        fetch = world.fetch

        def full(*_a):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(H, "_write_head", full)
    assert H.build_mtp_head(REPO, str(world.plain), fetch = fetch) is None
    assert set(world.files()) <= {".failed"}
    assert H.build_mtp_head(REPO, str(world.plain), fetch = pytest.fail) is None


def test_a_replaced_model_file_gets_its_own_head(world):
    first = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    _model(world.plain, False, fill = 7)
    os.utime(world.plain, ns = (1, 1))
    assert H.built_mtp_head(str(world.plain)) is None
    second = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    assert second != first
    assert (_tensor(second, "token_embd.weight") == _tensor(world.plain, "token_embd.weight")).all()


def test_a_cut_head_is_built_again(world):
    path = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    whole = Path(path).read_bytes()
    Path(path).write_bytes(whole[:-32])
    assert H.built_mtp_head(str(world.plain)) is None
    assert H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch) == path
    assert Path(path).read_bytes() == whole


def test_two_starts_at_once_leave_one_whole_head(world, monkeypatch):
    class NoLock:
        def acquire(self, timeout = 0):
            return True

        def release(self):
            pass

    monkeypatch.setattr(H, "_BUILD_LOCK", NoLock())
    both = threading.Barrier(2)

    def fetch(*a):
        if a[1] == 0:
            both.wait(10)
        return world.fetch(*a)

    got = []
    threads = [
        threading.Thread(
            target = lambda: got.append(H.build_mtp_head(REPO, str(world.plain), fetch = fetch))
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(got) == 2 and got[0] == got[1] == H.built_mtp_head(str(world.plain))
    assert world.files() == [".gguf", ".json"]


def test_a_head_that_runs_already_is_used(world, monkeypatch):
    path = H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    replace = os.replace

    def busy(a, b):
        if str(b) == path:
            raise PermissionError("in use")
        replace(a, b)

    monkeypatch.setattr(H.os, "replace", busy)
    monkeypatch.setattr(
        H,
        "built_mtp_head",
        lambda _t, _s, seen = []: seen.append(1) or (path if len(seen) > 1 else None),
    )
    assert H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch) == path
    assert world.files() == [".gguf", ".json"]


def test_the_head_goes_with_its_model_file(world):
    assert H.build_mtp_head(REPO, str(world.plain), fetch = world.fetch)
    H.prune_mtp_heads()
    assert world.files() == [".gguf", ".json"]
    hub = world.plain.parents[3]
    hub.rename(hub.with_name("unplugged"))
    H.prune_mtp_heads()
    assert world.files() == [".gguf", ".json"]
    hub.with_name("unplugged").rename(hub)
    shutil.rmtree(world.plain.parents[2])
    H.prune_mtp_heads()
    assert world.files() == []


def test_a_cancelled_load_stops_the_build_and_may_try_again(world):
    cancel = threading.Event()

    def fetch(*_a):
        raise InterruptedError("load cancelled")

    assert H.build_mtp_head(REPO, str(world.plain), cancel = cancel, fetch = fetch) is None
    assert world.files() == []
    cancel.set()
    H._BUILD_LOCK.acquire()
    try:
        assert H.build_mtp_head(REPO, str(world.plain), cancel = cancel, fetch = pytest.fail) is None
    finally:
        H._BUILD_LOCK.release()


@pytest.mark.parametrize(
    "fault", [None, "cut once", "no ranges", "other bytes", "gone", "cancelled", "slow"]
)
def test_only_the_pinned_bytes_are_taken(world, monkeypatch, fault):
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            asked.append(self.headers["Range"])
            assert "Authorization" not in self.headers
            first, last = map(int, self.headers["Range"][6:].split("-"))
            data = world.raw[first : last + 1]
            if fault == "other bytes":
                data = data[:-1] + bytes([data[-1] ^ 1])
            self.send_response({"gone": 404, "no ranges": 200}.get(fault, 206))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(
                data[: len(data) // 2] if fault == "cut once" and len(asked) == 1 else data
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    url = f"http://127.0.0.1:{server.server_port}/x"
    monkeypatch.setattr("huggingface_hub.hf_hub_url", lambda *_a, **_k: url)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising = False)
    cancel = threading.Event()
    if fault == "cancelled":
        cancel.set()
    if fault == "slow":
        monkeypatch.setattr(H, "_DEADLINE_S", -1.0)
    try:
        path = H.build_mtp_head(REPO, str(world.plain), cancel = cancel)
    finally:
        server.shutdown()
    assert bool(path) == (fault in (None, "cut once"))
    if path:
        name = "blk.1.nextn.eh_proj.weight"
        assert (_tensor(path, name) == _tensor(world.full, name)).all()
        assert len(asked) == (2 if fault is None else 3)
    else:
        assert ".gguf" not in world.files() and ".part" not in world.files()


def test_the_chat_module_loads_without_numpy():
    """The sandbox jobs install only a few packages, and every backend test loads this module."""
    code = "import sys; sys.modules['numpy'] = None; import core.inference.llama_cpp"
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd = Path(__file__).resolve().parents[1],
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0, run.stderr[-2000:]
