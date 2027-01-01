# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The whole load with Studio's own steps. Only the PC (RAM, page file, card) and the engine's process are played."""

import json, os, sys, types, warnings

import pytest

from core.inference import diffusion_device, diffusion_memory, diffusion_small_host, llama_cpp
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_multigpu
from core.inference.diffusion_families import detect_family
from utils import host_memory

SIZES = {
    "flux.2-klein": (
        "unsloth/FLUX.2-klein-4B-GGUF",
        "flux-2-klein-4b-Q4_K_M.gguf",
        (2_484, 7_678, 320),
    ),
    "z-image": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", (3_672, 7_678, 319)),
}
CARD = {8: (7_288, 8_188), 12: (11_388, 12_288), 16: (15_476, 16_376)}
REAL = sys.platform == "win32"


class Server:
    last, held = None, [0]

    def __init__(self, binary):
        self.binary, self.up = binary, False

    def is_alive(self):
        return self.up

    def start(
        self,
        _files,
        offload = (),
        **_k,
    ):
        self.up, Server.last = True, tuple(offload)
        Server.held[0] = 9_000

    def stop(self):
        self.up = False
        Server.held[0] = 0


def play(
    m,
    ram,
    pagefile,
    others,
    card,
    torch_sees_it,
    own = 1_909,
    real_pc = False,
):
    Server.held[0] = 0
    # The test suite turns this off for every test.
    m.delenv(diffusion_memory.WINDOWS_COMMIT_BLOCKS_ENV, raising = False)
    if not real_pc:
        m.setattr(sys, "platform", "win32")
        key = types.SimpleNamespace(__enter__ = None)

        class Key:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def query(_key, name):
            if name == "PagingFiles":
                return ([f"C:\\pagefile.sys {pagefile} {pagefile}"] if pagefile else []), 7
            if name == "ExistingPageFiles":
                return ["\\??\\C:\\pagefile.sys"] if pagefile else [], 7
            raise FileNotFoundError(name)

        m.setitem(
            sys.modules,
            "winreg",
            types.SimpleNamespace(
                HKEY_LOCAL_MACHINE = 0, OpenKey = lambda *_a: Key(), QueryValueEx = query
            ),
        )
        m.setattr(llama_cpp, "_windows_pagefile_disk", lambda *_a: (pagefile, 500_000, 200_000))
        m.setattr(llama_cpp, "_windows_total_ram_mib", lambda: ram)
        room = lambda: (ram + pagefile - others - own - Server.held[0], ram + pagefile)
        m.setattr(host_memory, "windows_commit_mib", room)
        m.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: room()[0])
        m.setattr(
            diffusion_small_host,
            "host_ram_mib",
            lambda *_a: (ram, max(0, ram - others - 700 - Server.held[0])),
        )
    m.setattr(diffusion_device, "smi_free_total_mib", lambda *_a: CARD[card])
    target = types.SimpleNamespace(
        device = "cuda" if torch_sees_it else "cpu", backend = "cuda" if torch_sees_it else "cpu"
    )
    m.setattr(bk, "resolve_diffusion_device_target", lambda **_k: target)


def load_twice(m, tmp_path, family, **how):
    repo, gguf, sizes = SIZES[family]
    binary = tmp_path / "sd-server.exe"
    binary.write_bytes(b"x")
    binary = str(binary)
    files = dict(zip(("diffusion_model", "llm", "vae"), sizes))
    names = {k: str(tmp_path / k) for k in files}
    m.setattr(sd_cpp_multigpu, "file_mib", lambda p: files.get(os.path.basename(p or ""), 0))
    # What the published CUDA build answers; the engine's process itself is not here.
    m.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda _b: True)
    m.setattr(args_mod, "sd_cpp_supports_flag", lambda *_a: True)
    m.setattr(args_mod, "sd_cpp_mmap_keeps_cpu_repack", lambda _b: True)
    m.setattr(bk, "find_sd_server_binary", lambda: binary)
    for name, answer in (
        ("_usable_or_discard_managed", True),
        ("_superseded_legacy_server", False),
        ("_needs_reinstall", False),
        ("_server_binary_runnable", True),
        ("_server_previews", False),
        ("_installed_accelerator_of", "cuda"),
        ("sd_cpp_listed_device", ("cuda", "NVIDIA GeForce RTX 4070")),
        ("sd_cpp_binary_runs_family", True),
        ("usable_or_recorded_failure", True),
    ):
        m.setattr(bk, name, lambda *_a, answer = answer, **_k: answer)
    m.setattr(bk, "_base_sample_sigmas", lambda _r, base, *_a, **_k: (None, base))
    m.setattr(bk, "SdCppServer", Server)
    backend = bk.SdCppDiffusionBackend()
    for name, answer in (
        ("_asset_specs", []),
        ("_set_expected_bytes", None),
        ("_fetch_assets", names),
    ):
        m.setattr(backend, name, lambda *_a, answer = answer, **_k: answer)
    fam, out = detect_family(family), []
    for n in (1, 2):
        backend._load_token = n
        backend._run_load(
            repo_id = repo,
            gguf_filename = gguf,
            base = fam.base_repo,
            fam = fam,
            hf_token = None,
            _load_token = n,
            **how,
        )
        out.append(Server.last)
    return out


@pytest.mark.skipif(REAL, reason = "played PC")
@pytest.mark.parametrize("torch_sees_it", [True, False])
def test_table(monkeypatch, tmp_path, torch_sees_it):
    rows = {}
    for family in SIZES:
        for ram in (15_900, 23_900, 31_900):
            for pagefile in (0, 2_048, 4_096, 8_192, 16_384):
                for others in (3_500, 5_000):
                    for card in CARD:
                        with monkeypatch.context() as m:
                            play(m, ram, pagefile, others, card, torch_sees_it)
                            a, b = load_twice(m, tmp_path, family)
                        rows[f"{family}|{ram}|{pagefile}|{others}|{card}"] = [a, b]
    with open(
        os.environ.get("T10_OUT", str(tmp_path / "t")) + f"_{int(torch_sees_it)}.json", "w"
    ) as f:
        json.dump(rows, f)
    assert all(a == b for a, b in rows.values())


@pytest.mark.skipif(not REAL, reason = "a real Windows")
@pytest.mark.parametrize("torch_sees_it", [True, False])
def test_on_a_real_windows(monkeypatch, tmp_path, torch_sees_it):
    import ctypes

    monkeypatch.delenv(diffusion_memory.WINDOWS_COMMIT_BLOCKS_ENV, raising = False)
    state, commit = llama_cpp._windows_pagefile_state(), host_memory.windows_commit_mib()
    room = diffusion_memory._windows_commit_room_for_blocks_mib()
    said = [
        f"PAGE FILE {state} COMMIT {commit} ROOM {room} RAM {diffusion_small_host.host_ram_mib()}"
    ]
    alloc = ctypes.windll.kernel32.VirtualAlloc
    alloc.restype, alloc.argtypes = (
        ctypes.c_void_p,
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong],
    )
    free = ctypes.windll.kernel32.VirtualFree
    free.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    take = max(0, min((room or 0) - 11_000, commit[0] - 1_500))
    held = alloc(None, take << 20, 0x3000, 0x04) if take else None
    try:
        after = diffusion_memory._windows_commit_room_for_blocks_mib()
        with monkeypatch.context() as m:
            play(m, 0, 0, 0, 12, torch_sees_it, real_pc = True)
            new = load_twice(m, tmp_path, "flux.2-klein")
            m.setenv("UNSLOTH_DIFFUSION_WINDOWS_COMMIT_BLOCKS", "0")
            old = load_twice(m, tmp_path, "flux.2-klein")
        said.append(f"HELD {take if held else 'no'} ROOM THEN {after} WITH {new} WITHOUT {old}")
    finally:
        if held:
            free(held, 0, 0x8000)
        warnings.warn(" || ".join(said))
    assert room, said
    if after < 17_000:
        assert "--mmap" in new[0] and new[0] == new[1] and "--mmap" not in old[0], said
