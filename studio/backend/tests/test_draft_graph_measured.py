# SPDX-License-Identifier: AGPL-3.0-only

import sys
import threading
from pathlib import Path

import pytest
from core.inference import llama_cpp as lc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _launch_plan_harness as H  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

MIB = 1024 * 1024
FLAT = lc.LlamaCppBackend._MTP_DRAFT_COMPUTE_BYTES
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
    assert _spare(b, 65536, 64, "cuda") == 0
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
    "ink_rtx40": ("cuda-linux|inkling2_mini_q4kxl_dspark|v24|g4", {}),
    "ink_rtx50": ("cuda-linux|inkling2_mini_q4kxl_dspark|v32|g5", {}),
    "ink_win": ("cuda-win|inkling2_mini_q4kxl_dspark|v24|g3", {}),
    "nemo_win": ("cuda-win|nemochonk_95b_a7b_q4kxl|v32|g5", {}),
    "small": ("cuda-linux|inkling2_mini_q4kxl_dspark|v16", {}),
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


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_gets_a_longer_context_on_the_measured_cards_only(tmp_path):
    H.materialize(str(tmp_path / "models"))
    # The headers of UD-Q4_K_XL with the size of UD-IQ2_XXS.
    first = next((tmp_path / "models").rglob("NemoChonk*-00001-of-00002.gguf"))
    second = first.with_name(first.name.replace("00001-of", "00002-of"))
    with open(first, "r+b") as f:
        extend_sparse(f, 25_520 * MIB - second.stat().st_size)
    nemo = "{}-linux|nemochonk_95b_a7b_q4kxl|v32|g5|r64|{}"
    cards = {
        "rtx5090": ("cuda", {"total_mib": 32607, "free_mib": 32000}),
        "rtx5090_q8": ("cuda", {"total_mib": 32607, "free_mib": 32000, "kv": "q8_0"}),
        "r9700": ("rocm", {"rocm_torch": "gfx1201", "total_mib": 32624, "free_mib": 32400}),
        "w6800": ("rocm", {"rocm_torch": "gfx1030", "total_mib": 32752, "free_mib": 32400}),
    }
    ids = {n: nemo.format(backend, n) for n, (backend, _) in cards.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(list(ids.values()), env, release) for env in ({}, {lc._DRAFT_GRAPH_SWITCH: "0"})],
        profiles = {n: {"width": 16, **p} for n, (_, p) in cards.items()},
    )
    for name, cid in ids.items():
        after, before = new[cid][0]["argv"], old[cid][0]["argv"]
        ctx, ctx_before = (int(H.flag(a, "-c")) for a in (after, before))
        assert ctx == ctx_before if name == "w6800" else ctx > 1.05 * ctx_before, name
        for same in ("-np", "--spec-type", "--mmproj", "--fit"):
            assert H.flag(after, same) == H.flag(before, same), (name, same)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_restarts_after_a_crash_are_planned_as_before(tmp_path):
    rtx3090 = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24576}
    a6000 = {"cuda_card": ("NVIDIA RTX A6000", "8.6"), "total_mib": 49140}
    rtx5080 = {"cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"), "total_mib": 16303}
    ink, gemma = "inkling2_mini_q4kxl_dspark|v24|g4", "gemma4_26b_a4b_q4kxl|v16|g5"
    cards = {
        "full": (ink, rtx3090, 23900),
        "text": (ink, {**rtx3090, "extra_args": ["--no-mmproj"]}, 23000),
        # With the longer context of the crashed launch as the cap: two chats, and 8-bit K/V.
        "chats": (ink, a6000, 27300),
        "bits": (ink, a6000, 26400),
        "gemma": (gemma, rtx5080, 15600),
        # Auto's own micro-batch, typed: compared with Auto's launch, whose settings never crashed.
        "typed": (ink, {**a6000, "extra_args": ["-ub", "512"]}, 27300),
    }
    ids = {n: f"cuda-linux|{cell}|r64|{n}" for n, (cell, _, _) in cards.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(list(ids.values()), env, release) for env in ({}, {lc._DRAFT_GRAPH_SWITCH: "0"})],
        profiles = {
            n: {"width": 16, **p, "free_mib": free, "gpu_oom_restarts": 2}
            for n, (_, p, free) in cards.items()
        },
    )
    flags = ("-c", "-np", "--parallel", "--cache-type-k", "--spec-type", "--fit", "--fit-target")
    for name, cid in ids.items():
        now, before = (rows[cid][0] for rows in (new, old))
        assert now["error"] is None and len(now["restarts"]) == 2, name
        for (argv, env), (argv_before, env_before) in zip(now["restarts"], before["restarts"]):
            plans = [{f: H.flag(a, f) for f in flags} for a in (argv, argv_before)]
            assert plans[0] == plans[1], name
            assert env.keys() == env_before.keys(), name


@pytest.mark.parametrize(
    "look_back,cap,cancelled",
    [
        (lc._FormerLaunch(150000), 150000, False),
        (lc._FormerLaunch(190000), 180000, False),
        (RuntimeError("no plan"), 180000, False),
        (lc._FormerLaunch(150000), 180000, True),
    ],
)
def test_the_cap_of_a_restart(look_back, cap, cancelled):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._serial_load_lock, b._cancel_event = threading.RLock(), threading.Event()
    b._metal_oom_key = lambda _intent: "key"
    b._gpu_oom_strikes, b._gpu_oom_recovery = ("key", 1), ("key", {}, 1024.0)
    b._gpu_oom_crashed_ctx, b._gpu_oom_crashed_gain = 180000, True
    loads = []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        loads.append((self._gpu_oom_headroom_mib(intent), self._gpu_oom_recovery))
        assert self._draft_gain_off
        if len(loads) == 1:
            if cancelled:
                self._cancel_event.set()
            raise look_back
        return True

    assert lc._plan_restart_as_before(load)(b, object()) is not cancelled
    assert loads == [(0.0, None), (1024.0, ("key", {}, 1024.0))][: 1 if cancelled else 2]
    assert b._gpu_oom_crashed_ctx == cap and b._gpu_oom_strikes == ("key", 1)
    assert not b._plans_former_launch and not b._draft_gain_off


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_longer_context_never_turns_muse_to_8_bit(tmp_path):
    # Little RAM and no Q4_K_M projector: the drafter costs context here, and 8-bit K/V with it.
    desktop = {
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
        "width": 16,
        "ram_mib": 15484,
        "avail_mib": 5000,
        "hide": ["mmproj-*Q4_K_M*"],
    }
    profiles = {f"muse_{free}": {**desktop, "free_mib": free} for free in (22600, 22700, 22900)}
    ids = {n: f"cuda-linux|muse_glimmer_q4kxl|v24|g4|r16|{n}" for n in profiles}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(list(ids.values()), env, release) for env in ({}, {lc._DRAFT_GRAPH_SWITCH: "0"})],
        profiles = profiles,
    )
    for free in (22600, 22700):
        assert new[ids[f"muse_{free}"]][1] == old[ids[f"muse_{free}"]][1]
        assert H.flag(new[ids[f"muse_{free}"]][2], "--cache-type-k") is None
    now, before = (run[ids["muse_22900"]][2] for run in (new, old))
    for argv in (now, before):
        assert "--model-draft" in argv and H.flag(argv, "--cache-type-k") == "q8_0"
    assert int(H.flag(now, "-c")) > int(H.flag(before, "-c"))
