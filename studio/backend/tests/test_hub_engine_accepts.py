# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Hub engine facet verdicts (#23159): engines answer from repo metadata only."""

import pytest

from core.inference.engine_specs import SERVER_ENGINES, server_engine


def test_strata_accepts_only_its_catalog_repo():
    strata = SERVER_ENGINES["strata"]
    assert strata.accepts_hub_repo("unsloth/Qwen4-35B-A3B-GGUF", is_gguf = True) is True
    assert strata.accepts_hub_repo("someone/Qwen3-GGUF", is_gguf = True) is False
    # Non-GGUF rows are not Strata's call.
    assert strata.accepts_hub_repo("someone/Qwen3", is_gguf = False) is None


@pytest.mark.parametrize(
    "method,expected",
    [
        ("gptq", False),
        ("awq", False),
        ("bitsandbytes", False),
        ("fp8", False),
        ("compressed-tensors", False),
        ("exl3", None),
        (None, None),
        ("", None),
    ],
)
def test_tabbyapi_refuses_other_quant_methods(method, expected):
    tabby = SERVER_ENGINES["tabbyapi"]
    assert tabby.accepts_hub_repo("org/model", quant_method = method) is expected


def test_default_engine_has_no_opinion():
    from core.inference.engine_maya import Maya

    assert Maya().accepts_hub_repo("org/model", is_gguf = True) is None
    assert server_engine("strata") is SERVER_ENGINES["strata"]
    assert server_engine("vllm") is None


def test_hub_accepts_route_reports_explicit_no_opinions():
    from routes.engines import HubAcceptsRequest, hub_accepts

    payload = HubAcceptsRequest(
        repos = [
            {"id": "unsloth/Qwen4-35B-A3B-GGUF", "is_gguf": True},
            {"id": "someone/other-gguf", "is_gguf": True},
            {"id": "org/plain"},
            {"id": "org/bnb", "quant_method": "bitsandbytes"},
        ]
    )
    verdicts = __import__("asyncio").run(hub_accepts(payload))
    # Explicit nulls mark looked-up no-opinion rows, distinct from absent
    # (not yet looked up): the client settles pagination on presence.
    assert verdicts["strata"] == {
        "unsloth/Qwen4-35B-A3B-GGUF": True,
        "someone/other-gguf": False,
        "org/plain": None,
        "org/bnb": None,
    }
    assert verdicts["tabbyapi"] == {
        "unsloth/Qwen4-35B-A3B-GGUF": None,
        "someone/other-gguf": None,
        "org/plain": None,
        "org/bnb": False,
    }
    assert "vllm" not in verdicts and "sglang" not in verdicts
