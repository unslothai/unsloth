# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.inference.providers import hosted_only_tools
from core.inference.tools import ALL_TOOLS


def test_studio_really_has_no_local_code_execution():
    assert "code_execution" not in {tool["function"]["name"] for tool in ALL_TOOLS}


@pytest.mark.parametrize("provider_type", ["openai", "anthropic", "gemini"])
def test_hosted_code_execution_rides_along_with_a_studio_tool(provider_type):
    assert hosted_only_tools(provider_type, ["search_knowledge_base", "code_execution"]) == [
        "code_execution"
    ]


def test_the_local_code_tools_still_win_when_a_request_names_both():
    assert hosted_only_tools("openai", ["python", "code_execution"]) == []
    assert hosted_only_tools("openai", ["terminal", "code_execution"]) == []


def test_web_search_is_still_never_forwarded():
    assert hosted_only_tools("openai", ["web_search", "search_knowledge_base"]) == []
    assert hosted_only_tools("anthropic", ["web_search", "python"]) == []


def test_a_provider_without_a_sandbox_is_not_offered_one():
    assert "code_execution" not in hosted_only_tools(
        "openrouter", ["search_knowledge_base", "code_execution"]
    )
    assert hosted_only_tools("llama_cpp", ["code_execution"]) == []
