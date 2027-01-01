# SPDX-License-Identifier: AGPL-3.0-only
"""What a drafter's own context is charged on one card that holds the model whole."""

import sys
from pathlib import Path

import pytest
from core.inference import llama_cpp as lc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _launch_plan_harness as H  # noqa: E402

MIB = 1024 * 1024
FLAT = lc.LlamaCppBackend._MTP_DRAFT_COMPUTE_BYTES
# (architecture, hidden size, layers the drafter reads, draft micro-batch, context, backend, MiB in llama-server's log)
MEASURED = [
    ("inkling2_loop", 2304, 4, 64, 225536, "cuda", 99 + 72),
    ("inkling2_loop", 2304, 4, 64, 429568, "cuda", 99 + 72),
    ("nemochonk", 3072, 1, 512, 157440, "rocm", 488 + 24),
    ("nemochonk", 3072, 1, 512, 171776, "rocm", 530 + 24),
    ("nemochonk", 3072, 1, 256, 284416, "cuda", 430 + 24),
]


def _backend(monkeypatch, arch, embd, layers, priced):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture, b._embedding_length = arch, embd
    drafter = type("D", (), {"_architecture": "nemochonk" if arch == "nemochonk" else "dflash"})()
    monkeypatch.setattr(b, "_draft_backend_for", lambda _path: drafter, raising = False)
    monkeypatch.setattr(b, "_mtp_draft_compute_bytes", lambda *_a, **_k: priced, raising = False)
    monkeypatch.setattr(b, "_spec_verify_rows_bytes", lambda *_a: 0, raising = False)
    monkeypatch.setattr(lc, "_dflash_target_layers", lambda _path: layers)
    return b


def _spare(b, ctx, ub, backend):
    return b._draft_graph_spare_bytes(
        ctx,
        backend = backend,
        drafter_path = "d.gguf",
        n_ubatch = ub,
        n_batch = 2048,
        n_parallel = 4,
        spec_draft_n_max = 2,
    )


@pytest.mark.parametrize("arch,embd,layers,ub,ctx,backend,used", MEASURED)
def test_the_price_keeps_64_mib_above_the_measured_use(
    monkeypatch, arch, embd, layers, ub, ctx, backend, used
):
    priced = 2000 * MIB
    b = _backend(monkeypatch, arch, embd, layers, priced)
    left = FLAT + priced - _spare(b, ctx, ub, backend)
    assert used + 64 <= left / MIB <= used + 192


def test_the_flat_part_stays_with_the_callers(monkeypatch):
    b = _backend(monkeypatch, "inkling2_loop", 2304, 0, 40 * MIB)
    assert _spare(b, 65536, 64, "cuda") == 0  # layers unknown
    monkeypatch.setattr(lc, "_dflash_target_layers", lambda _path: 4)
    assert _spare(b, 65536, 64, "cuda") <= 40 * MIB


@pytest.mark.parametrize(
    "arch,backend,ub",
    [
        ("inkling2_loop", "rocm", 64),
        ("inkling2_loop", "cuda", 512),
        ("gemma4", "cuda", 4),
        ("nemochonk", "unified", 512),
        ("nemochonk", "vulkan", 512),
    ],
)
def test_no_change_where_it_was_not_measured(monkeypatch, arch, backend, ub):
    b = _backend(monkeypatch, arch, 2304, 4, 500 * MIB)
    assert _spare(b, 200000, ub, backend) == 0


# Too little is free there, no start with a full context was tested, or no log of a full card shows the need: a W6800 (475 MiB free), an RTX Spark,
# Inkling on Vulkan, a card that holds only a part of the model.
UNCHANGED = {
    "w6800": (
        "rocm-linux|inkling2_mini_q4kxl_dspark|v32",
        {"rocm_torch": "gfx1030", "total_mib": 32752, "free_mib": 32600},
    ),
    "r9700_ink": (
        "rocm-linux|inkling2_mini_q4kxl_dspark|v32",
        {"rocm_torch": "gfx1201", "total_mib": 32624, "free_mib": 32554},
    ),
    "vk_ink": ("vulkan-linux|inkling2_mini_q4kxl_dspark|v32", {"free_mib": 32554}),
    "spark_ink": ("cuda-win|inkling2_mini_q4kxl_dspark|v110", {}),
    "spark_nemo": ("cuda-win|nemochonk_95b_a7b_q4kxl|v96", {}),
    # The longer context was never filled there.
    "ink_rtx40": ("cuda-linux|inkling2_mini_q4kxl_dspark|v24|g4", {}),
    "ink_rtx50": ("cuda-linux|inkling2_mini_q4kxl_dspark|v32|g5", {}),
    "ink_win": ("cuda-win|inkling2_mini_q4kxl_dspark|v24|g3", {}),
    "nemo_win": ("cuda-win|nemochonk_95b_a7b_q4kxl|v32|g5", {}),
    "small": ("cuda-linux|inkling2_mini_q4kxl_dspark|v16", {}),
    # Each card is planned alone there, and the longer context of one would win over the other.
    "two_cards": ("cuda-linux|muse_glimmer_q4kxl|v24|g4", H.PROFILES["rtx4090+rtx3090"]),
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_other_cards_keep_their_launch(tmp_path):
    ids = {
        n: f"{cell if cell.count('|') > 2 else cell + '|g4'}|r64|{n}"
        for n, (cell, _) in UNCHANGED.items()
    }
    ids["larger"] = "cuda-linux|inkling2_mini_q4kxl_dspark|v24|g3|r64|larger"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(list(ids.values()), env, release) for env in ({}, {lc._DRAFT_GRAPH_SWITCH: "0"})],
        profiles = {
            **{n: {"width": 16, **p} for n, (_, p) in UNCHANGED.items()},
            "larger": {"width": 16, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6")},
            "ink_win": {"width": 16, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6")},
        },
    )
    for name, cid in ids.items():
        same = [Path(x).name for x in new[cid][2]] == [Path(x).name for x in old[cid][2]]
        assert same == (name != "larger"), name


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_freed_memory_never_costs_context(tmp_path):
    """f16 reaches its target only with the measured reserve, and 8 bit has far more context without it."""
    rtx3090 = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24576}
    a6000 = {"cuda_card": ("NVIDIA RTX A6000", "8.6"), "total_mib": 49140}
    text = {"extra_args": ["--no-mmproj"]}
    profiles = {
        "q8_3090": {**rtx3090, **text, "free_mib": 23900},
        "f16_3090": {**rtx3090, **text, "free_mib": 24150},
        "q8_a6000": {**a6000, "free_mib": 25500},
        "typed": {**rtx3090, **text, "free_mib": 23900, "ctx": 200000},
    }
    ids = {
        n: f"cuda-linux|inkling2_mini_q4kxl_dspark|v{48 if 'a6000' in n else 24}|g4|r64|{n}"
        for n in profiles
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(list(ids.values()), env, release) for env in ({}, {lc._DRAFT_GRAPH_SWITCH: "0"})],
        profiles = {n: {"width": 16, **p} for n, p in profiles.items()},
    )

    def plan(rows, name):
        argv = rows[ids[name]][0]["argv"]
        kv = argv[argv.index("--cache-type-k") + 1] if "--cache-type-k" in argv else "f16"
        return int(argv[argv.index("-c") + 1]), kv

    for name in profiles:
        (ctx, kv), (before, kv_before) = plan(new, name), plan(old, name)
        assert kv == kv_before == ("f16" if name == "f16_3090" else "q8_0"), name
        assert ctx == before if name == "typed" else ctx > before, name
    typed = [[Path(x).name for x in rows[ids["typed"]][2]] for rows in (new, old)]
    assert typed[0] == typed[1]
