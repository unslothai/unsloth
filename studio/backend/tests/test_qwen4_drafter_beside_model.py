# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The 4-bit DFlash drafter goes into the memory Auto keeps free."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("qwen4_drafter_beside_model")
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")

SMALL, LARGE = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "dflash-Qwen4-35B-A3B-Q8_0.gguf"


def _card(total, free, **more):
    return {
        "total_mib": total,
        "free_mib": free,
        "ram_mib": 64793,
        "avail_mib": 62120,
        "cpus": 12,
        "phys": 6,
        **more,
    }


RTX_4000, RTX_4090 = ("NVIDIA RTX 4000 Ada Generation", "8.9"), ("NVIDIA GeForce RTX 4090", "8.9")
PROFILES = {
    # UD-IQ3_XXS on cards that hold it whole.
    "d20": _card(20475, 18225, cuda_card = RTX_4000),
    "d24": _card(24564, 18225, cuda_card = RTX_4090),
    "d20_large": _card(20475, 18225, cuda_card = RTX_4000, hide = ("dflash-*Q4_K_M*",)),
    "d24_large": _card(24564, 18225, cuda_card = RTX_4090, hide = ("dflash-*Q4_K_M*",)),
    "d24_oom": _card(24564, 19249, cuda_card = RTX_4090, oom_headroom_mib = 1024.0),
    "d24_batch": _card(24564, 18225, cuda_card = RTX_4090, extra_args = ["--batch-size", "16384"]),
    "d24_win": _card(24564, 19800, cuda_card = RTX_4090),
    "d24_win_large": _card(24564, 19800, cuda_card = RTX_4090, hide = ("dflash-*Q4_K_M*",)),
}
MODEL = "qwen4_35b_a3b_iq3xxs"
CELLS = {
    "20": f"cuda-linux|{MODEL}|v20|g4|r64|d20",
    "24": f"cuda-linux|{MODEL}|v24|g4|r64|d24",
    "20_large": f"cuda-linux|{MODEL}|v20|g4|r64|d20_large",
    "24_large": f"cuda-linux|{MODEL}|v24|g4|r64|d24_large",
    "24_oom": f"cuda-linux|{MODEL}|v24|g4|r64|d24_oom",
    "24_batch": f"cuda-linux|{MODEL}|v24|g4|r64|d24_batch",
    "24_win": f"cuda-win|{MODEL}|v24|g4|r64|d24_win",
    "24_win_large": f"cuda-win|{MODEL}|v24|g4|r64|d24_win_large",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("drafter_beside")
    cells = list(CELLS.values())
    new, old, auto = H.plan_variants(
        root,
        [
            (cells, {"UNSLOTH_DFLASH_BESIDE_MODEL": "1"}),
            (cells, {"UNSLOTH_DFLASH_BESIDE_MODEL": "0"}),
            (cells, {}),
        ],
        PROFILES,
    )
    # today: True = the plan without the drafter, None = the switch not set.
    return lambda name, today = False: {True: old, False: new, None: auto}[today][CELLS[name]][2]


def _shape(argv):
    return int(H.flag(argv, "-c")), int(H.flag(argv, "--parallel") or 1)


@linux_only
@pytest.mark.parametrize("card", ["20", "24"])
def test_a_whole_model_gets_its_drafter_at_the_same_context(plans, card):
    argv, today = plans(card), plans(card, True)
    assert H.flag(today, "--spec-type") == "ngram-mod"
    assert H.flag(argv, "--spec-type") == "draft-dflash"
    assert Path(H.flag(argv, "--model-draft")).name == SMALL
    assert H.flag(argv, "--batch-size") == "512"
    assert _shape(argv) == _shape(today)
    assert H.flag(argv, "-ngl") == H.flag(today, "-ngl") == "-1"


@linux_only
def test_an_untimed_card_or_file_keeps_its_plan(plans):
    names = lambda argv: [Path(arg).name for arg in argv]  # noqa: E731
    for name in CELLS:
        assert names(plans(name, None)) == names(plans(name, True)), name


@pytest.mark.parametrize(
    "quant, total, sm, wanted",
    [
        ("UD-IQ2_M", 16311, 120, True),
        ("UD-IQ2_M", 16376, 89, False),
        ("UD-IQ2_M", 16311, None, False),
        ("UD-IQ2_M", 24564, 120, False),
        ("UD-IQ2_M", None, 120, False),
        ("UD-IQ3_XXS", 16311, 120, False),
        ("UD-Q4_K_M", 24564, 89, True),
        ("UD-Q4_K_M", 24576, 86, True),
        ("UD-Q4_K_M", 20475, 89, False),
        ("UD-Q4_K_S", 24564, 89, True),
        ("UD-Q4_K_S", 24576, 86, False),
        ("UD-Q4_K_XL", 32607, 120, False),
    ],
)
def test_the_drafter_goes_only_where_it_was_timed(monkeypatch, quant, total, sm, wanted):
    import core.inference.llama_cpp as lc
    args = (f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf", total, lambda: sm)
    for platform, wsl in (("linux", False), ("linux", True), ("win32", False)):
        monkeypatch.setattr(lc.sys, "platform", platform)
        monkeypatch.setattr(lc, "_is_wsl", lambda wsl = wsl: wsl)
        timed = wanted and platform == "linux" and not wsl
        for switch, want in (("", timed), ("on", True), ("off", False)):
            monkeypatch.setenv("UNSLOTH_DFLASH_BESIDE_MODEL", switch)
            assert lc._dflash_beside_wanted(*args) is want, (platform, wsl, switch)


@linux_only
def test_the_larger_file_goes_only_where_enough_stays_free(plans):
    # 614 MiB stay free on 20 GB and 737 MiB on 24 GB; the 8-bit file takes 182 MiB more than the 4-bit one.
    assert H.flag(plans("20_large"), "--spec-type") == "ngram-mod"
    assert Path(H.flag(plans("24_large"), "--model-draft")).name == LARGE
    assert _shape(plans("20_large")) == _shape(plans("20_large", True))


@linux_only
def test_a_reload_after_out_of_memory_adds_no_drafter(plans):
    # 1,024 MiB more free than "24" and as much held back: the same plan, without the drafter.
    assert plans("24_oom") == plans("24_oom", True)
    assert _shape(plans("24_oom")) == _shape(plans("24"))


@linux_only
def test_a_typed_batch_too_large_for_the_free_memory_keeps_the_drafter_off(plans):
    argv = plans("24_batch")
    assert H.flag(argv, "--batch-size") == "16384"
    assert H.flag(argv, "--spec-type") == "ngram-mod"


@linux_only
def test_windows_keeps_more_memory_free(plans):
    assert H.flag(plans("24_win"), "--spec-type") == "draft-dflash"
    assert H.flag(plans("24_win_large"), "--spec-type") == "ngram-mod"


REPO = "unsloth/Qwen4-35B-A3B-GGUF"
WEIGHT = "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"


@pytest.fixture
def backend(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_dflash": True}),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_remote_root_gguf_sizes", staticmethod(lambda r, t = None: {})
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    return LlamaCppBackend()


@pytest.fixture
def snapshot(tmp_path):
    from test_dflash_mtp_folder_sidecar import _snapshot
    return _snapshot(tmp_path, {WEIGHT: "qwen4exp", f"MTP/{LARGE}": "dflash"})


@pytest.mark.parametrize("small, name", [(False, LARGE), (True, SMALL)])
def test_the_download_takes_the_small_file_only_when_asked(backend, small, name):
    picked = []
    backend._download_companion_gguf = lambda *, pick, **_: picked.append(
        pick([WEIGHT, f"MTP/{LARGE}", f"MTP/{SMALL}"])
    )
    backend._download_dflash(hf_repo = REPO, near_path = f"/x/{WEIGHT}", binary = "/x", small = small)
    assert picked == [f"MTP/{name}"]


def test_a_larger_file_on_disk_stays_the_answer_without_the_small_one(backend, snapshot):
    near, asked = str(snapshot / WEIGHT), []
    backend._download_companion_gguf = lambda **kw: asked.append(kw["reuse_snapshot_sibling"])
    get = lambda **kw: backend._download_dflash(hf_repo = REPO, near_path = near, binary = "/x", **kw)
    assert get() == str(snapshot / "MTP" / LARGE) and asked == []
    assert get(small = True) == str(snapshot / "MTP" / LARGE) and asked == [False]
    assert not backend._dflash_retry_needed and not backend._dflash_sidecar_absent


def test_offline_keeps_the_file_on_disk(backend, snapshot, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    backend._download_companion_gguf = lambda **_: pytest.fail("offline must not fetch")
    got = backend._download_dflash(
        hf_repo = REPO, near_path = str(snapshot / WEIGHT), binary = "/x", small = True
    )
    assert got == str(snapshot / "MTP" / LARGE)


def test_a_folder_with_both_files_gives_the_small_one(tmp_path):
    from core.inference.llama_cpp import _small_dflash_beside
    from test_dflash_mtp_folder_sidecar import _write_gguf

    large = _write_gguf(tmp_path / LARGE, "dflash")
    assert _small_dflash_beside(str(large)) is None
    _write_gguf(tmp_path / "dflash-Other-Q4_K_M.gguf", "dflash")
    assert _small_dflash_beside(str(large)) is None
    small = _write_gguf(tmp_path / SMALL, "dflash")
    assert _small_dflash_beside(str(large)) == str(small)
    assert _small_dflash_beside(str(small)) is None


def test_a_small_file_linked_from_elsewhere_is_not_taken(tmp_path):
    from core.inference.llama_cpp import _small_dflash_beside
    from test_dflash_mtp_folder_sidecar import _write_gguf

    granted, blobs, hub = (tmp_path / name for name in ("granted", "blobs", "hub"))
    large = _write_gguf(granted / LARGE, "dflash")
    outside = _write_gguf(blobs / "small", "dflash")
    _write_gguf(blobs / "large", "dflash")
    hub.mkdir()
    try:
        (granted / SMALL).symlink_to(outside)
        (hub / SMALL).symlink_to(outside)
        (hub / LARGE).symlink_to(blobs / "large")
    except OSError:
        pytest.skip("no symlinks here")
    assert _small_dflash_beside(str(large)) is None
    assert _small_dflash_beside(str(hub / LARGE)) == str(hub / SMALL)


@pytest.mark.parametrize("swapped, reused", [(True, True), (False, False)])
def test_a_repeat_load_keeps_the_server_with_the_small_file(tmp_path, swapped, reused):
    """The request still names the 8-bit file, so the swap must be recorded."""
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

    model, large, small = (tmp_path / name for name in ("m.gguf", LARGE, SMALL))
    for path in (model, large, small):
        path.write_bytes(b"")
    backend = LlamaCppBackend()
    for name, value in {
        "_process": object(),
        "_healthy": True,
        "_model_identifier": "owner/repo",
        "_requested_n_ctx": 8192,
        "_reasoning_budget": -1,
        "_reasoning_budget_message": "",
        "_speculative_type": "draft-dflash",
        "_spec_drafter_kind": "dflash",
        "_requested_spec_mode": "auto",
        "_is_vision": False,
        "_gguf_path": str(model),
        "_mtp_draft_path": str(small),
        "_dflash_small_for": (str(small), str(large)) if swapped else None,
    }.items():
        setattr(backend, name, value)
    intent = GgufLoadIntent(
        gguf_path = str(model),
        model_identifier = "owner/repo",
        hf_variant = None,
        n_ctx = 8192,
        cache_type_kv = None,
        speculative_type = "auto",
        chat_template_override = None,
        extra_args = None,
        is_vision = False,
        dflash_draft_path = str(large),
    )
    assert bool(backend.adopt_load_intent_if_matched(intent)) is reused
