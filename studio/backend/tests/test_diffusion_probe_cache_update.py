# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which stored kernel checks a Studio update throws away."""

import ast
import json
import shutil
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_attention as attention
from core.inference import diffusion_int8_attention as int8
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_probe_cache as pc
from core.inference import diffusion_rdna_int8_tile_race as tiles
from core.inference import diffusion_rocm_compile as block
from core.inference import video_minimax_h3_attn as h3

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


INT8, CUDA, TRITON, DISPATCH, STRIDED, TIMING = int8.PERSIST_SOURCES
H3, GUARDS = "video_minimax_h3_attn.py", "diffusion_attention.py"


@pytest.fixture
def update(studio, monkeypatch, tmp_path):
    """The INT8 attention answers of a first start, then an update that edits one line of Studio."""
    here, new = Path(pc.__file__).parent, tmp_path / "studio"
    new.mkdir()
    for name in (*int8.PERSIST_SOURCES, H3, GUARDS):
        shutil.copy(here / name, new / name)
    monkeypatch.setattr(pc, "__file__", str(new / "diffusion_probe_cache.py"))

    def start(
        file = None,
        old = "",
        text = "",
        **changed,
    ):
        if file is not None:
            source = (new / file).read_text(encoding = "utf-8")
            assert old in source, f"{file} no longer holds {old!r}"
            (new / file).write_text(source.replace(old, text, 1), encoding = "utf-8")
        pc._definitions.cache_clear()
        monkeypatch.setattr(int8, "_PERSISTED", [None])
        h3._VIDEO_RACE_STORE.forget()
        studio(**changed)

    def answers():
        return int8.persisted().get("cuda:0", "check"), h3._VIDEO_RACE_STORE.get(0, "race")

    start()
    assert int8.persisted().put("cuda:0", "check", 1) and h3._VIDEO_RACE_STORE.put(0, "race", 2)
    start()
    assert answers() == (1, 2)
    yield types.SimpleNamespace(start = start, answers = answers, folder = new)
    pc._definitions.cache_clear()
    h3._VIDEO_RACE_STORE.forget()


@pytest.mark.parametrize(
    "file, old, text",
    [
        (INT8, "RACE_MARGIN = 0.98\n", "# a comment\n\nRACE_MARGIN = 0.98  # another\n"),
        (INT8, "Precedence: per-load on/off", "Order: per-load on/off"),
        (INT8, "def resolved_entry(", "def brand_new():\n    return 1\n\n\ndef resolved_entry("),
        (TRITON, "    @triton.jit\n", "    # a comment beside a kernel\n    @triton.jit\n"),
        (DISPATCH, "LTX2_MIN_TOKENS = 8192", "LTX2_MIN_TOKENS = 8000"),
        (
            DISPATCH,
            "    remove(pipe)\n    setting =",
            "    remove(pipe)\n    pipe = pipe\n    setting =",
        ),
        (STRIDED, "def _cards(", "def cards_of("),
        (TIMING, "import math\n", "import math\nimport sys\n"),
        (H3, "H3_INT8_EXACT_START_STEPS = 2", "H3_INT8_EXACT_START_STEPS = 3"),
        (GUARDS, 'SDPA_FLASH = "flash"', 'SDPA_FLASH = "flash"\nSDPA_NEW = "new"'),
    ],
)
def test_the_int8_attention_answers_survive_an_update_of_other_code(update, file, old, text):
    update.start(file, old, text)
    assert update.answers() == (1, 2)


def test_the_int8_attention_answers_survive_an_update_of_the_quant_tables(update):
    update.start(quant = "2")
    assert update.answers() == (1, 2)


@pytest.mark.parametrize(
    "file, old, text",
    [
        (TRITON, "- 12582912.0", "- 12582911.0"),
        (CUDA, 'KERNEL_SOURCE = r"""', 'KERNEL_SOURCE = r"""\n#define NEW 1\n'),
        (INT8, '"stages": 1, "pv": "f16_t"', '"stages": 2, "pv": "f16_t"'),
        (INT8, "RACE_TOKENS = (4096, 1024)", "RACE_TOKENS = (4096, 2048)"),
        (INT8, "RACE_MARGIN = 0.98", "RACE_MARGIN = 0.97"),
        (INT8, "MIN_COSINE = 0.999", "MIN_COSINE = 0.9999"),
        (TIMING, "BURST_S = 0.08", "BURST_S = 0.09"),
        (STRIDED, "def strided_cudnn_attention(q: Any, k", "def strided_cudnn_attention(q: int, k"),
        (DISPATCH, "return out if out is not None else original(", "return original("),
    ],
)
def test_the_int8_attention_is_checked_again_when_its_own_code_changes(update, file, old, text):
    update.start(file, old, text)
    assert update.answers() == (None, None)


@pytest.mark.parametrize(
    "file, old, text",
    [
        (H3, "_GFX1151_VIDEO_ROWS = 15431", "_GFX1151_VIDEO_ROWS = 15000"),
        (H3, "return 0.85 * (", "return 0.9 * ("),
        (H3, "_video_dispatch(q, k, v, native)", "_video_dispatch(q, k, v, None)"),
        (
            GUARDS,
            "def _rocm_flash_reroute_reason(query: Any",
            "def _rocm_flash_reroute_reason(query: int",
        ),
    ],
)
def test_the_video_race_follows_its_own_code_too(update, file, old, text):
    update.start(file, old, text)
    assert update.answers() == (1, None)


def test_another_pytorch_asks_again(update):
    update.start(torch = "2.12.0")
    assert update.answers() == (None, None)


@pytest.mark.parametrize("text", ["def (", "def other_name("])
def test_a_file_that_cannot_be_followed_counts_as_a_whole(update, text):
    update.start(DISPATCH, "def _race_wins(", text)
    assert update.answers() == (None, None)
    assert int8.persisted().put("cuda:0", "check", 3)
    update.start()
    assert update.answers()[0] == 3
    update.start(DISPATCH, "LTX2_MIN_TOKENS = 8192", "LTX2_MIN_TOKENS = 8000")
    assert update.answers()[0] is None


def test_nothing_is_stored_when_the_code_cannot_be_read(update):
    (update.folder / DISPATCH).unlink()
    update.start()
    assert not int8.persisted().put("cuda:0", "check", 3)
    assert not h3._VIDEO_RACE_STORE.put(0, "race", 3)
    assert update.answers() == (None, None)


def test_an_answer_of_an_older_studio_is_not_read(studio):
    """Its key held the digest of the whole files and of the quant tables."""
    old = pc.Namespace("int8_attention", int8.PERSIST_SOURCES, extra = int8._library_versions)
    assert old.put("cuda:0", "check", {"ok": False})
    int8._PERSISTED[0] = None
    assert int8.persisted()._path() == old._path()
    assert int8.persisted().get("cuda:0", "check") is None
    assert int8.persisted().put("cuda:0", "check", {"ok": True})
    old.forget()
    assert old.get("cuda:0", "check") == {"ok": False}  # going back to that version still finds it


def test_the_followed_code_uses_none_of_the_quant_tables():
    left_out = {name.removesuffix(".py") for name in pc._PROBE_SOURCES}
    for store in (int8.persisted(), h3._VIDEO_RACE_STORE._namespace()):
        reached = pc.reached_code(store.sources, store.roots)
        assert ("diffusion_int8_attention.py", "_check") in reached
        for file in store.sources:
            tree = ast.parse((Path(pc.__file__).parent / file).read_text(encoding = "utf-8"))
            for node in tree.body:
                names = {getattr(node, "name", None)}
                if isinstance(node, ast.ImportFrom):
                    names = {alias.asname or alias.name for alias in node.names}
                if not any((file, name) in reached for name in names):
                    continue
                for x in ast.walk(node):
                    if isinstance(x, ast.ImportFrom):
                        used = {(x.module or "").rsplit(".", 1)[-1], *(a.name for a in x.names)}
                        assert not used & left_out, (file, names, used & left_out)
