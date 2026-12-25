# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which stored kernel checks a Studio update throws away."""

import ast
import json
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_attention as attention
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_probe_cache as pc
from core.inference import diffusion_rdna_int8_tile_race as tiles
from core.inference import diffusion_rocm_compile as block

RADEON = {
    "rdna_w8a8_parity": rdna._parity_store,
    "rocm_block_compile": block._namespace,
    "rocm_sdpa_children": attention._sdpa_child_store,
    "rdna_int8_tiles": tiles._store,
}


@pytest.fixture
def studio(monkeypatch, tmp_path):
    version = types.SimpleNamespace(quant = "1", torch = "2.11.0")
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / pc._FILE_NAME)
    monkeypatch.setattr(
        pc,
        "fingerprint",
        lambda card: {"torch": version.torch, "card": card, "probe_source": version.quant},
    )

    def restart(**changed):
        """A new process, after an update that ``changed`` something."""
        vars(version).update(changed)
        for store in (rdna._PARITY_STORE, block._STORE, attention._SDPA_CHILD_STORE):
            store.clear()
        monkeypatch.setattr(tiles, "_STORE", [None])

    monkeypatch.setattr(rdna, "_PARITY_STORE", [])
    monkeypatch.setattr(block, "_STORE", [])
    monkeypatch.setattr(attention, "_SDPA_CHILD_STORE", [])
    restart()
    return restart


@pytest.mark.parametrize("name", RADEON)
def test_a_radeon_check_survives_an_update_of_the_quant_tables(studio, name):
    store = RADEON[name]
    assert store().name == name and store().put("cuda:0", "slot", {"ok": True})
    studio()
    assert store().get("cuda:0", "slot") == {"ok": True}
    studio(quant = "2")
    assert store().get("cuda:0", "slot") == {"ok": True}
    studio(torch = "2.12.0")  # another PyTorch is another answer
    assert store().get("cuda:0", "slot") is None


@pytest.mark.parametrize("name", RADEON)
def test_an_edit_of_the_checks_own_code_repeats_it(studio, monkeypatch, name):
    store = RADEON[name]
    store().put("cuda:0", "slot", True)
    studio()
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: "edited")
    assert store().get("cuda:0", "slot") is None


def test_the_kernel_check_reads_its_stored_answer_after_the_update(studio):
    card = types.SimpleNamespace(index = 0)
    rdna._store_parity(card, "parity:gfx1151", None)
    studio(quant = "2")
    assert rdna._stored_parity(card, "parity:gfx1151") == (None, None)


def test_the_other_stores_still_follow_the_quant_tables(studio):
    pc.Namespace("int8_gemm_cfg", ()).put("cuda:0", "slot", 1)
    assert pc.Namespace("int8_gemm_cfg", ()).get("cuda:0", "slot") == 1
    studio(quant = "2")
    assert pc.Namespace("int8_gemm_cfg", ()).get("cuda:0", "slot") is None


def test_the_radeon_checks_reach_none_of_the_files_they_no_longer_follow():
    """A check that starts to use one of them must follow it again, or an update could keep a wrong answer."""
    here = Path(pc.__file__).parent
    left_out = {name.removesuffix(".py") for name in pc._PROBE_SOURCES}
    # diffusion_attention.py holds much more than the check, which runs rocm_sdpa_probe.py in a child process.
    files = {*rdna._PARITY_SOURCES, *tiles._SOURCES, *block._SOURCES, "rocm_sdpa_probe.py"}
    for name in sorted(files):
        for node in ast.walk(ast.parse((here / name).read_text(encoding = "utf-8"))):
            if isinstance(node, ast.ImportFrom):
                used = {
                    (node.module or "").rsplit(".", 1)[-1],
                    *(alias.name for alias in node.names),
                }
            elif isinstance(node, ast.Import):
                used = {alias.name.rsplit(".", 1)[-1] for alias in node.names}
            else:
                continue
            assert not used & left_out, (name, used & left_out)


def test_the_keys_of_every_other_store_are_unchanged(studio):
    ns = pc.Namespace("int8_gemm_cfg", ("diffusion_probe_cache.py",))
    ns.put("cuda:0", "slot", 1)
    (key,) = json.loads(ns._path().read_text(encoding = "utf-8"))
    was = dict(pc.fingerprint("cuda:0"), namespace = ns.name, source = ns._source_digest())
    assert key == pc._key(was)
