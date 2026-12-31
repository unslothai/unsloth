# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
# Pinned as source text: the frontend runner cannot import JSX.
RUNTIME_TSX = REPO / "studio/frontend/src/features/chat/runtime-provider.tsx"
GENERATE_TITLE_TS = REPO / "studio/frontend/src/features/chat/utils/generate-title.ts"
CHAT_ADAPTER_TS = REPO / "studio/frontend/src/features/chat/api/chat-adapter.ts"


def _source_until(src: str, anchor: str, end_anchor: str) -> str:
    start = src.find(anchor)
    assert start != -1, f"anchor {anchor!r} not found"
    end = src.find(end_anchor, start)
    assert end != -1, f"end anchor {end_anchor!r} not found"
    return src[start:end]


def test_title_model_payload_includes_optional_assistant_reply():
    runtime = RUNTIME_TSX.read_text(encoding = "utf-8")
    assert 'import { generateTitleWithModel } from "./utils/generate-title";' in runtime
    block = _source_until(
        GENERATE_TITLE_TS.read_text(encoding = "utf-8"),
        "async function generateTitleWithModel",
        "\n}\n",
    )

    assert "assistantText?: string;" in block
    assert 'const assistant = clip(payload.assistantText ?? "", 384);' in block
    assert "const parts: string[] = [`User: ${user}`];" in block
    assert "if (assistant)" in block
    assert "parts.push(`Assistant: ${assistant}`);" in block
    assert 'parts.join("\\n")' in block


def test_reply_stamps_the_checkpoint_its_request_captured():
    source = " ".join(CHAT_ADAPTER_TS.read_text(encoding = "utf-8").split())

    assert source.count("modelId: params.checkpoint,") == 4
    assert "modelId: useChatRuntimeStore.getState().params" not in source
    assert "const externalRouting = resolveExternalRouting(params.checkpoint);" in source
    assert (
        "...(await buildExternalRoutingFields( { provider: externalProvider, "
        "modelId: externalModelId, apiKey: externalApiKey, }, "
        "{ forceRefreshPublicKey }, ))" in source
    )
    assert (
        'const externalProvider = externalRouting.kind === "external" '
        "? externalRouting.provider : null;" in source
    )
    assert (
        'const externalApiKey = externalRouting.kind === "external" '
        '? externalRouting.apiKey : "";' in source
    )
    assert (
        'const externalModelId = externalRouting.kind === "external" '
        '? externalRouting.modelId : "";' in source
    )
