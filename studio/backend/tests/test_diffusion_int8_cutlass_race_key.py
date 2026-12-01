# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CUTLASS race cache key follows what decides a race verdict, not the whole GEMM source file.

The key hashed both module files byte for byte, so every Studio update touching diffusion_int8_gemm.py (install
routes, SwiGLU fusion, logging) re-raced every int8 shape on the next load: about 20 s per model on an L4. Now an
edit outside the race code keeps the cached verdicts and an edit to the Triton kernel, its launch, the race or its
timing re-races. Runs anywhere: the sources are temp copies, the library a temp file, the card faked."""

from __future__ import annotations

import os
import shutil
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_gemm as g8
from core.inference import diffusion_triton_prefetch as prefetch

torch = pytest.importorskip("torch")


def _new_process():
    g8._sources_digest.cache_clear()


@pytest.fixture
def src(tmp_path, monkeypatch):
    """Editable copies of the three keyed modules, standing in for the installed files."""
    lib = tmp_path / "libunsloth_i8gemm.so"
    lib.write_bytes(b"\x7fELF" + os.urandom(1 << 16))
    paths = {}
    for name, module in (("gemm", g8), ("cut", cut), ("prefetch", prefetch)):
        path = tmp_path / f"{name}.py"
        shutil.copyfile(module.__file__, path)
        monkeypatch.setattr(module, "__file__", str(path))
        paths[name] = path
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    monkeypatch.setattr(cut, "library_path", lambda: str(lib))
    for env in (
        cut.CUTLASS_ENV,
        cut.SUSTAINED_ENV,
        cut.FILL_TIE_ENV,
        g8.INT8_GEMM_TILES_ENV,
        g8.INT8_GEMM_UNLISTED_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(g8, "_DEVICE_CFG", {})
    monkeypatch.setattr(g8, "_DEVICE_TILES", {})
    _new_process()
    yield paths
    _new_process()


def _edit(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))
    _new_process()


def _verdict_after(edit) -> bool:
    """A verdict cached under today's key, then the edit and a new process: is it read back?"""
    table = {
        g8._cut_cache_key(0): {"(3072, 3072, 'torch.float32', 'torch.bfloat16', True)": {"512": 2}}
    }
    edit()
    key = g8._cut_cache_key(0)
    assert key
    return key in table


# Studio edits that move no race result: the next load reads its verdicts back.
_UNRELATED = {
    "a new route in the GEMM module": (
        "gemm",
        "def is_installed(module: Any) -> bool:",
        "def _a_new_helper() -> int:\n    return 1\n\n\ndef is_installed(module: Any) -> bool:",
    ),
    "an install-path edit": (
        "gemm",
        "def call_count() -> int:\n",
        "def call_count() -> int:\n    _ = 0\n",
    ),
    "a comment in the Triton launch": (
        "gemm",
        "            ACT = int(act),\n",
        "            ACT = int(act),  # tanh GELU epilogue\n",
    ),
    "a docstring of the race": (
        "cut",
        '"""Best probed tile vs ``today`` (None = cuBLAS ``_int_mm``); tile None keeps today\'s path."""',
        '"""Best probed tile vs today\'s path."""',
    ),
    "a reformatted race constant": ("cut", "_MARGIN = 0.02", "_MARGIN = (0.02)"),
    "a native runtime edit": (
        "cut",
        "def native_gemm(",
        "def _unused() -> None:\n    pass\n\n\ndef native_gemm(",
    ),
}

# Edits that change what wins: the next load races again.
_RACE_CHANGING = {
    "the Triton kernel body": (
        "gemm",
        "return x.to(tl.bfloat16).to(tl.float32)",
        "return x.to(tl.float16).to(tl.float32)",
    ),
    "the Triton launch options": (
        "gemm",
        "            ACT = int(act),\n            num_warps = warps,",
        "            ACT = int(act),\n            num_warps = 4,",
    ),
    "today's path pick": ("gemm", "if cfg is not None and _aligned(a, w):", "if cfg is not None:"),
    "the race margin": ("cut", "_MARGIN = 0.02", "_MARGIN = 0.03"),
    "the fill tie band": ("cut", "_FILL_TIE = 0.03", "_FILL_TIE = 0.05"),
    "the fill tie-break": (
        "cut",
        "return max(near, key = lambda t: (last_tile_fill(m, rows[t]), -timing[t])), fastest",
        "return fastest, fastest",
    ),
    "the race points": ("cut", "_RACE_M = (512, 4096)", "_RACE_M = (256, 4096)"),
    "the sustained timing window": ("cut", "_SUSTAIN_S = 0.25", "_SUSTAIN_S = 0.5"),
    "the prebuilt kernels' launch": (
        "cut",
        "stream = torch.cuda.current_stream(a.device).cuda_stream",
        "stream = 0",
    ),
    # the probe decides which tiles the race times: one that admits more tiles must race them
    "the probe's dtype pairs": (
        "cut",
        "(x, w) for x in (torch.bfloat16, torch.float32) for w in (torch.bfloat16, torch.float32)",
        "(x, w) for x in (torch.bfloat16,) for w in (torch.bfloat16,)",
    ),
    "the probe shapes": ("cut", "    (1, 64, 64, False),\n", ""),
    "the probe's tie check": (
        "cut",
        "            # near-midpoint products: the double rounding must match\n",
        "            continue\n",
    ),
    "the probe's tie operands": ("gemm", "    k2 = 128\n", "    k2 = 256\n"),
    "the probed tile set": (
        "cut",
        "ok = tuple(t for t in range(len(tiles(fam))) if _probe_tile(index, fam, t, pairs))",
        "ok = tuple(t for t in range(1, len(tiles(fam))) if _probe_tile(index, fam, t, pairs))",
    ),
    # the live race writes its winners into the cached entry a later load reads back
    "the live race's force pick": (
        "gemm",
        '        r["live"] = True\n',
        '        r["live"] = True\n        r["tile"] = None\n',
    ),
    "the live race's row range": (
        "gemm",
        "    if not (cut._LARGE_M <= m < cut._HUGE_M):\n",
        "    if not (cut._LARGE_M <= m <= cut._HUGE_M):\n",
    ),
    "the live race switch": (
        "cut",
        "    return row_race_enabled() and raw not in",
        "    return raw not in",
    ),
    "the prefetch fix version": (
        "prefetch",
        '"unsloth-sm8x-8bit-prefetch-skip-1"',
        '"unsloth-sm8x-8bit-prefetch-skip-2"',
    ),
}


@pytest.mark.parametrize("case", sorted(_UNRELATED))
def test_an_unrelated_edit_keeps_the_cached_verdict(src, case):
    name, old, new = _UNRELATED[case]
    assert _verdict_after(lambda: _edit(src[name], old, new))


@pytest.mark.parametrize("case", sorted(_RACE_CHANGING))
def test_a_race_changing_edit_invalidates_it(src, case):
    name, old, new = _RACE_CHANGING[case]
    assert not _verdict_after(lambda: _edit(src[name], old, new))


def test_a_new_library_build_invalidates_it(src):
    assert not _verdict_after(lambda: (open(cut.library_path(), "ab").write(b"\0"), _new_process()))


def test_todays_tile_on_this_card_is_part_of_the_key(src, monkeypatch):
    """An arch table, shape rule or unlisted-card race that moves this card's Triton tile re-races; stock stays."""
    stock = g8._cut_cache_key(0)
    g8._DEVICE_CFG[0] = (256, 128, 128, 8, 8, 3)
    monkeypatch.setattr(g8, "_prefetch_fix_key", lambda: True)
    tiled = g8._cut_cache_key(0)
    g8._DEVICE_CFG[0] = (128, 128, 64, 8, 4, 4)
    other = g8._cut_cache_key(0)
    monkeypatch.setattr(g8, "_prefetch_fix_key", lambda: False)
    unfixed = g8._cut_cache_key(0)
    assert len({stock, tiled, other, unfixed}) == 4
    g8._DEVICE_CFG[1] = (64, 64, 64, 4, 4, 2)  # another card's tile: not this card's key
    assert g8._cut_cache_key(0) == unfixed


def test_force_mode_does_not_reuse_auto_verdicts(src, monkeypatch):
    auto = g8._cut_cache_key(0)
    monkeypatch.setenv(cut.CUTLASS_ENV, "force")
    assert g8._cut_cache_key(0) != auto


def test_fill_ties_off_does_not_reuse_tie_broken_verdicts(src, monkeypatch):
    on = g8._cut_cache_key(0)
    monkeypatch.setenv(cut.FILL_TIE_ENV, "0")
    assert g8._cut_cache_key(0) != on


def test_every_keyed_name_is_still_defined():
    """A renamed race function would drop out of the key silently: it must be renamed here too."""
    for module in (g8, cut, prefetch):
        names = g8._RACE_SOURCES[module.__name__.rsplit(".", 1)[-1]]
        missing = [n for n in names if not hasattr(module, n)]
        assert not missing, (module.__name__, missing)
        assert "<missing>" not in g8._code(module.__file__, names)


def test_the_real_sources_key_is_stable_across_processes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    monkeypatch.setattr(cut, "library_path", lambda: None)
    _new_process()
    first = g8._cut_cache_key(0)
    _new_process()
    assert first and g8._cut_cache_key(0) == first


def _race_call_closure():
    """Per keyed module: functions that keyed code reaches (same-module names and ``cut.x`` / ``prefetch.x``
    attributes across the keyed modules, transitively) that are neither keyed nor deliberately unkeyed."""
    import ast

    mods = {m.__name__.rsplit(".", 1)[-1]: m for m in (g8, cut, prefetch)}
    trees, fns = {}, {}
    for name, module in mods.items():
        trees[name] = ast.parse(open(module.__file__, "rb").read())
        fns[name] = {
            n.name: n
            for n in trees[name].body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
    keyed = {m: set(names) for m, names in g8._RACE_SOURCES.items()}
    unkeyed = {m: set(names) for m, names in g8._RACE_UNKEYED.items()}
    todo = [(m, n) for m, names in keyed.items() for n in names if n in fns[m]]
    seen, missing = set(), {}
    while todo:
        mod, name = todo.pop()
        if (mod, name) in seen:
            continue
        seen.add((mod, name))
        node = fns[mod][name]
        aliases = {}
        for x in ast.walk(trees[mod]):
            if isinstance(x, ast.ImportFrom) and x.level == 1:
                for a in x.names:
                    if a.name in mods:
                        aliases[a.asname or a.name] = a.name
        for x in ast.walk(node):
            hit = None
            if isinstance(x, ast.Name) and x.id in fns[mod] and x.id != name:
                hit = (mod, x.id)
            elif (
                isinstance(x, ast.Attribute)
                and isinstance(x.value, ast.Name)
                and x.value.id in aliases
                and x.attr in fns[aliases[x.value.id]]
            ):
                hit = (aliases[x.value.id], x.attr)
            if hit is None or hit[1] in unkeyed.get(hit[0], ()):
                continue
            if hit[1] not in keyed.get(hit[0], ()):
                missing.setdefault(hit, set()).add(f"{mod}.{name}")
            todo.append(hit)
    return missing


def test_every_function_keyed_code_calls_is_keyed():
    """An edit to a helper the race calls (the activation-scale dtype, the weight payload, ...) must re-race; a helper
    left out on purpose goes in _RACE_UNKEYED."""
    missing = _race_call_closure()
    assert not missing, {f"{m}.{n}": sorted(v) for (m, n), v in sorted(missing.items())}


def test_unkeyed_names_still_exist():
    for module in (g8, cut, prefetch):
        names = g8._RACE_UNKEYED[module.__name__.rsplit(".", 1)[-1]]
        assert not [n for n in names if not hasattr(module, n)], module.__name__


class _FakeNvml:
    def __init__(self, uuid: str, mw: int):
        self.uuid, self.mw, self.inits, self.shutdowns = uuid, mw, 0, 0

    def nvmlInit_v2(self):
        self.inits += 1
        return 0

    def nvmlShutdown(self):
        self.shutdowns += 1
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid, handle):
        return 0 if uuid == self.uuid.encode() else 13

    def nvmlDeviceGetPowerManagementLimit(self, handle, mw):
        mw._obj.value = self.mw
        return 0


def test_a_power_limit_or_driver_change_invalidates_it(src, monkeypatch):
    import types

    from core.inference import diffusion_probe_cache as probe_cache

    props = types.SimpleNamespace(uuid = "5d3a0c1e-0000-1111-2222-333344445555")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    nvml = _FakeNvml("GPU-5d3a0c1e-0000-1111-2222-333344445555", 300000)
    monkeypatch.setattr(g8, "_nvml_library", lambda: nvml, raising = False)
    driver = {"build": "nvrm570.86"}
    monkeypatch.setattr(probe_cache, "_driver_identity", lambda hip: driver["build"])

    def key_in_a_new_process():
        _new_process()
        getattr(g8, "_POWER_LIMIT_W", {}).clear()
        return g8._cut_cache_key(0)

    first = key_in_a_new_process()
    assert first and key_in_a_new_process() == first
    assert "power_w=300|" in first
    assert nvml.inits == nvml.shutdowns
    nvml.mw = 250000
    capped = key_in_a_new_process()
    assert capped and capped != first
    nvml.mw = 300000
    assert key_in_a_new_process() == first
    driver["build"] = "nvrm580.65"
    updated = key_in_a_new_process()
    assert updated and updated != first


def test_no_nvml_still_keys(src, monkeypatch):
    monkeypatch.setattr(g8, "_nvml_library", lambda: None, raising = False)
    getattr(g8, "_POWER_LIMIT_W", {}).clear()
    key = g8._cut_cache_key(0)
    assert key and "power_w=|" in key


def test_a_power_limit_change_in_this_process_reaches_the_next_load(src, monkeypatch):
    import types

    from core.inference import diffusion_probe_cache as probe_cache

    props = types.SimpleNamespace(uuid = "5d3a0c1e-0000-1111-2222-333344445555")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    nvml = _FakeNvml("GPU-5d3a0c1e-0000-1111-2222-333344445555", 72000)
    monkeypatch.setattr(g8, "_nvml_library", lambda: nvml, raising = False)
    monkeypatch.setattr(probe_cache, "_driver_identity", lambda hip: "nvrm570.86")
    getattr(g8, "_POWER_LIMIT_W", {}).clear()
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    first = g8._cut_cache_key(0)
    assert first and "power_w=72|" in first
    inits = nvml.inits
    nvml.mw = 90000
    assert g8._cut_cache_key(0) == first and nvml.inits == inits  # within the TTL: no NVML call
    clock[0] += 60.0  # the next load
    recapped = g8._cut_cache_key(0)
    assert "power_w=90|" in recapped and recapped != first


def test_eviction_keeps_a_verdicts_inheritance_record(tmp_path, monkeypatch):
    path = tmp_path / "cut.json"
    monkeypatch.setattr(g8, "_cut_cache_path", lambda: path)
    ckey, skey = "card|race key", "(28672, 5376)"
    table = {g8._inherit_cache_key(ckey): {skey: {"576": 512}}, ckey: {skey: {"512": 2, "576": 2}}}
    table.update({f"other{i}": {} for i in range(g8._CUT_CACHE_MAX - 1)})
    table[ckey] = table.pop(ckey)  # newest, its record one entry older: at the cut
    g8._cut_cache_write(table)
    back = g8._cut_cache_read()
    assert ckey in back and g8._inherited_sources(back, ckey) == {skey: {"576": 512}}
    monkeypatch.setenv(cut.DECIDED_ROWS_ENV, "0")
    hit = {int(b): t for b, t in back[ckey][skey].items()}
    assert g8._sift_inherited(hit, g8._inherited_sources(back, ckey)[skey])[0] == {512: 2}
