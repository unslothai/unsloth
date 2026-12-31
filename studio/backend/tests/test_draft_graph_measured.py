# SPDX-License-Identifier: AGPL-3.0-only
"""What a drafter's own context is charged on one card that holds the model whole."""

import pytest
from core.inference import llama_cpp as lc

MIB = 1024 * 1024
FLAT = lc.LlamaCppBackend._MTP_DRAFT_COMPUTE_BYTES
# (architecture, hidden size, layers the drafter reads, draft micro-batch, context, backend, MiB in llama-server's log)
MEASURED = [
    ("inkling2_loop", 2304, 4, 64, 225536, "cuda", 99 + 72),
    ("inkling2_loop", 2304, 4, 64, 429568, "cuda", 99 + 72),
    ("nemochonk", 3072, 1, 512, 157440, "rocm", 488 + 24),
    ("nemochonk", 3072, 1, 512, 171776, "vulkan", 530 + 24),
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
    ],
)
def test_no_change_where_it_was_not_measured(monkeypatch, arch, backend, ub):
    b = _backend(monkeypatch, arch, 2304, 4, 500 * MIB)
    assert _spare(b, 200000, ub, backend) == 0
