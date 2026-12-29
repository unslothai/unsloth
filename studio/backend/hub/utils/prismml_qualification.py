# SPDX-License-Identifier: AGPL-3.0-only
"""Exact observed Bonsai2 packed model and companion identities.

Used only for download planning and informational browser requirements.
A matching Hub blob does not confer runtime, host, or model-launch authority.
"""

REPO = "prism-ml/Ternary-Bonsai-2-2B-gguf"
PACKED = "Ternary-Bonsai-2-2B-PQ2_0.gguf"
PACKED_SIZE = 517312992
PACKED_SHA256 = "d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928"
STOCK = "Ternary-Bonsai-2-2B-Q2_0.gguf"
STOCK_SIZE = 546689504
PROJECTOR = "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf"
PROJECTOR_SIZE = 364664352
PROJECTOR_SHA256 = "ac9934e8d7966d0d62442c202ec8fdad99a045dea79366c1a4a246a46f5c0533"


def verified_packed_projector(repo_id, main_expected, projector_expected):
    """Prefer the measured projector only for the exact two published blobs."""
    if not repo_id or repo_id.casefold() != REPO.casefold() or len(main_expected) != 1:
        return None
    model = main_expected[0]
    if (model.path, model.size, model.sha256) != (PACKED, PACKED_SIZE, PACKED_SHA256):
        return None
    matches = [
        row
        for row in projector_expected
        if (row.path, row.size, row.sha256) == (PROJECTOR, PROJECTOR_SIZE, PROJECTOR_SHA256)
    ]
    return matches[0] if len(matches) == 1 else None
