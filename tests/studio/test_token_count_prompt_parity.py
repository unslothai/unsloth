# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Recount must price the Canvas prompt and reasoning kwargs the completion sends, or it reads low."""

from __future__ import annotations

import math
import textwrap

import pytest

from _node_harness import (
    WORKDIR,
    read,
    require_node,
    run_harness,
    slice_between,
    source_path,
)

ADAPTER = source_path("studio/frontend/src/features/chat/api/chat-adapter.ts")
CAPABILITIES = source_path("studio/frontend/src/features/chat/provider-capabilities.ts")
MODEL_SIZE = source_path("studio/frontend/src/lib/model-size.ts")
COMPACTION = source_path("studio/frontend/src/features/chat/utils/auto-compaction.ts")
MODEL_CONFIG = source_path(
    "studio/frontend/src/features/model-picker/model-config/per-model-config.ts"
)
EXTERNAL_PROVIDERS = source_path("studio/frontend/src/features/chat/external-providers.ts")

TEMP = WORKDIR / "temp" / "token_count_prompt_parity"

SOURCES = (ADAPTER, CAPABILITIES, MODEL_SIZE, COMPACTION, MODEL_CONFIG, EXTERNAL_PROVIDERS)


def _prune_helpers() -> str:
    """isAbandonedAssistantTurn + pruneOutboundHistory, which the outbound builder calls."""
    return slice_between(
        read(ADAPTER),
        "function assistantTurnCarriesPayload(",
        "function extractImageBase64(",
    )


def _outbound_builder() -> str:
    return slice_between(
        read(ADAPTER),
        "export async function buildLocalTokenCountHistory(",
        "export function buildLocalTokenCountReasoning(",
    )


def _extras_builder() -> str:
    """Joined on blank lines, else a slice starting on the previous brace is not seen as a declaration."""
    parts = [
        read(COMPACTION),
        slice_between(
            read(MODEL_CONFIG),
            "export function isServedByLlamaCpp(",
            "export function resumesThought(",
        ),
        read(MODEL_SIZE).split("\n", 2)[2],
        slice_between(
            read(ADAPTER),
            "const AUTOINJECT_AUTO_MAX_SIZE_B =",
            "\n\ntype ThreadRecordReader",
        ),
        slice_between(
            read(ADAPTER),
            "function resolveAutoInject(",
            "\ninterface ServerUsage {",
        ),
        slice_between(
            read(ADAPTER),
            "export async function buildLocalTokenCountExtras(",
            "\n\nasync function resolveUseAdapter(",
        ),
    ]
    return "\n\n".join(part.strip("\n") for part in parts) + "\n"


def _reasoning_builder() -> str:
    """buildLocalTokenCountReasoning plus the clamp it shares with the request build."""
    clamp = slice_between(
        read(CAPABILITIES),
        "export function clampReasoningEffortToLevels(",
        "\nexport const EXTERNAL_MAX_OUTPUT_TOKENS =",
    )
    builder = slice_between(
        read(ADAPTER),
        "export function buildLocalTokenCountReasoning(",
        "export async function buildLocalTokenCountExtras(",
    )
    return clamp + "\n" + builder


HARNESS = """
// @ts-nocheck
// Fixtures the sliced builder reads through. Everything below the PRELUDE marker is
// copied verbatim out of studio/frontend/src/features/chat/api/chat-adapter.ts.
const state: any = {
  models: [],
  params: { systemPrompt: "", systemVariables: "" },
  artifactsEnabled: false,
  supportsTools: false,
  supportsReasoning: false,
  reasoningStyle: "enable_thinking",
  reasoningEnabled: true,
  reasoningEffort: "high",
  reasoningEffortLevels: ["low", "medium", "high"],
  supportsPreserveThinking: false,
  preserveThinking: false,
  // The browser panel's agent store (#13372): off by default, as in agent-store.ts. The count
  // and the request both call browserAgentToolsForTurn(), so parity holds either way.
  browserAgent: { enabled: false, historyAccess: "ask" },
  // The characters store (#24104), empty as in characters/store.ts: no scene casts an assistant,
  // so assistantMcpServerIds() answers undefined and the count carries no MCP server scope.
  characters: { characters: {}, scenes: {} },
};

const useChatRuntimeStore: any = { getState: () => state };
// Only a chat forked from a Compare has a Max Tokens of its own.
const withChatMaxTokens = (chat: any) => chat;
const useBrowserAgentStore: any = { getState: () => state.browserAgent };
const useCharactersStore: any = { getState: () => state.characters };
// The composer's Skills switch (#13687), unset as on a fresh install: skillsForTools() then
// offers the skill snapshot, the same list the request reads.
const useSkillsSwitchStore: any = { getState: () => ({ on: null }) };
// Follow-up questions on, as by default, and no Skip in these chats: askUserTool() then offers
// ask_user to the count exactly as to the request.
const useChatPreferencesStore: any = { getState: () => ({ followUpQuestions: true }) };
const ASK_USER_TOOL_NAME = "ask_user";
function askUserSkipped(_lastUserText: any, _skipMessage: any): boolean {
  return false;
}
function translate(key: string): string {
  return key;
}
// The composer's Create image switch (#23782), off as on a fresh install. The count and the
// request both read useCreateImageStore for localMediaToolsForTurn, so parity holds either way.
const useCreateImageStore: any = { getState: () => ({ enabled: false }) };
// No global system prompt, as on a fresh install; the count and the request both read it.
const useGlobalSystemPromptStore: any = {
  getState: () => ({ systemPrompt: "", systemVariables: "" }),
};

// Browser use off: the count must match a turn that offers no browser tools.
// An ordinary chat: no character run, as for every chat these cases build.
async function prepareCharacterRun(_args: any): Promise<any> {
  return null;
}
async function prepareCharacterCountRun(_raw: any, _threadId: any, _messages: any): Promise<any> {
  return null;
}
function isKnownCharacterChat(_threadId: any): boolean {
  return false;
}
function browserAgentToolsForTurn(): string[] {
  return [];
}

// Computer use off too; the count and the request both call computerUseToolsForTurn().
function computerUseToolsForTurn(): string[] {
  return [];
}

export function seed(patch: any): void {
  Object.assign(state, patch);
}

function isAnthropicRefusalMessage(_message: any): boolean {
  return false;
}

function sanitizeAssistantReplayText(text: string): string {
  return text;
}

function readIncompleteInfo(_metadata: any): any {
  return null;
}

function collectImageParts(_message: any): any[] {
  return [];
}

function toOpenAIMessages(message: any): any[] {
  return [{ role: message.role, content: message.text }];
}

function resolveSystemPromptVariables(prompt: string, _variables: string): string {
  return prompt;
}

async function resolveProjectInstructions(_threadId: any): Promise<string> {
  return "";
}

// The extras builder resolves a project from the thread; no project is configured here, so
// the RAG scope depends on the Docs pill and the thread id alone.
async function resolveProjectId(_threadId: any): Promise<string | null> {
  return null;
}

async function projectHasSources(_projectId: any): Promise<boolean> {
  return false;
}

// A stand-in for the server-side tokenizer: proportional to the rendered prompt, so a
// dropped instruction shows up as a smaller total rather than a missing symbol.
export function estimateTokens(messages: any[]): number {
  return messages.reduce(
    (total: number, m: any) => total + Math.ceil(String(m.content ?? "").length / 4) + 4,
    0,
  );
}

// ---- PRELUDE ENDS: verbatim studio source follows ----
"""


def _estimate(contents: list[str]) -> int:
    return sum(math.ceil(len(content) / 4) + 4 for content in contents)


def _harness_source() -> str:
    return (
        HARNESS + _prune_helpers() + _outbound_builder() + _reasoning_builder() + _extras_builder()
    )


def _run(script: str) -> dict:
    require_node(SOURCES)
    return run_harness(TEMP, _harness_source(), script, sources = SOURCES)


def _count_script(seed_patch: str) -> str:
    return textwrap.dedent(
        f"""
        // @ts-nocheck
        import {{
          buildLocalTokenCountHistory,
          estimateTokens,
          seed,
        }} from "./harness.ts";
        seed({seed_patch});
        const {{ messages: outbound }} = await buildLocalTokenCountHistory(
          [{{ role: "user", text: "draw me a bar chart" }}],
          "thread-a",
        );
        console.log(JSON.stringify({{
          system: outbound[0]?.role === "system" ? outbound[0].content : null,
          inputTokens: estimateTokens(outbound),
        }}));
        """
    )


@pytest.mark.parametrize("auto_compact", [True, False])
@pytest.mark.parametrize("supports_tools", [True, False])
def test_count_carries_the_completion_compaction_policy(auto_compact, supports_tools):
    out = _run(
        f"""
        import {{ buildLocalTokenCountExtras, seed }} from "./harness.ts";
        seed({{
          loadedIsGguf: true,
          autoCompactEnabled: {str(auto_compact).lower()},
          supportsTools: {str(supports_tools).lower()},
          params: {{ checkpoint: "local-model", maxTokens: 512 }},
        }});
        console.log(JSON.stringify(await buildLocalTokenCountExtras("thread-a")));
        """
    )
    assert out["context_overflow"] == ("truncate_oldest" if auto_compact else "error")
    assert out["max_tokens"] == 512
    assert out["thread_id"] == "thread-a"


USER_TURN = "draw me a bar chart"
SYSTEM_PROMPT = "You are a helpful assistant."
WITH_PROMPT = (
    '{ supportsTools: true, params: { systemPrompt: "'
    + SYSTEM_PROMPT
    + '", systemVariables: "" } }'
)


@pytest.mark.parametrize(
    ("seed_patch", "prompt"),
    [
        pytest.param(WITH_PROMPT, SYSTEM_PROMPT, id = "own_prompt"),
        # A chat saved with Canvas on restores without it: nothing is appended.
        pytest.param("{ artifactsEnabled: true, supportsTools: true }", "", id = "legacy_canvas_on"),
    ],
)
def test_the_recount_prices_only_the_prompt_the_completion_sends(seed_patch, prompt):
    """#7450's bar answers "does this chat still fit": it prices the user's own system prompt
    and nothing else now that Canvas is gone."""
    out = _run(_count_script(seed_patch))
    assert out.get("system") == (prompt or None)
    assert out.get("inputTokens") == _estimate(([prompt] if prompt else []) + [USER_TURN])


def test_no_canvas_instruction_is_left_in_the_request_path():
    src = read(ADAPTER)
    for name in ("CANVAS_TOOL_INSTRUCTION", "CANVAS_FALLBACK_INSTRUCTION", "render_html"):
        assert name not in src, f"{name} is still sent or priced"


@pytest.mark.parametrize(
    ("seed_patch", "expected"),
    [
        pytest.param("{ supportsReasoning: false }", {}, id = "no_reasoning_support"),
        pytest.param(
            '{ supportsReasoning: true, reasoningStyle: "enable_thinking", reasoningEnabled: false }',
            {"enable_thinking": False},
            id = "thinking_turned_off",
        ),
        pytest.param(
            '{ supportsReasoning: true, reasoningStyle: "reasoning_effort", reasoningEnabled: true,'
            ' reasoningEffort: "low" }',
            {"reasoning_effort": "low"},
            id = "effort_level",
        ),
        pytest.param(
            '{ supportsReasoning: true, reasoningStyle: "enable_thinking_effort",'
            ' reasoningEnabled: true, reasoningEffort: "high", reasoningEffortLevels: ["max"] }',
            {"enable_thinking": True, "reasoning_effort": "max"},
            id = "effort_clamped_to_the_template_levels",
        ),
        pytest.param(
            "{ supportsPreserveThinking: true, preserveThinking: true, autoCompactEnabled: true }",
            {"preserve_thinking": True},
            id = "preserve_thinking",
        ),
        # Nobody touched the switch and nothing trims the prompt: the server decides what fits.
        pytest.param(
            "{ supportsPreserveThinking: true, preserveThinking: true, autoCompactEnabled: false }",
            {},
            id = "preserve_thinking_left_to_the_server",
        ),
        pytest.param(
            "{ supportsPreserveThinking: true, preserveThinking: false, autoCompactEnabled: false }",
            {"preserve_thinking": False},
            id = "preserve_thinking_turned_off",
        ),
    ],
)
def test_the_recount_sends_the_reasoning_mode_the_completion_would(seed_patch, expected):
    """llama-server layers a request's chat_template_kwargs over the load-time
    --chat-template-kwargs, so a count omitting them prices the mode the model was LOADED in."""
    out = _run(
        textwrap.dedent(
            f"""
            // @ts-nocheck
            import {{ buildLocalTokenCountReasoning, seed }} from "./harness.ts";
            seed({seed_patch});
            console.log(JSON.stringify({{ reasoning: buildLocalTokenCountReasoning() }}));
            """
        )
    )
    assert out.get("reasoning") == expected


def test_the_request_path_clamps_the_effort_the_same_way():
    """Both payloads have to clamp against the loaded template's levels, or the count
    sends a level the backend drops and prices the template default instead."""
    import re

    src = " ".join(read(ADAPTER).split())
    # Any extra argument (#22271 added the model's own effort default) is fine as long as
    # both sites pass the same store fields; one site drifting is what this guards.
    calls = re.findall(
        r"clampReasoningEffortToLevels\( (reasoningEffort, reasoningEffortLevels,[^()]*)\)", src
    )
    assert len(calls) == 2, (
        "expected the request build and the token recount to clamp the local effort against "
        f"the loaded levels, found {len(calls)} such calls: {calls}"
    )
    assert (
        calls[0] == calls[1]
    ), f"the request build and the token recount must clamp from the same store fields: {calls}"


def test_the_request_and_the_recount_share_the_preserve_thinking_rule():
    """A site with a rule of its own would send a mode the count did not price."""
    src = read(ADAPTER)
    request = slice_between(src, "cancel_id: cancelId,", "confirm_tool_calls")
    assert "...localPreserveThinkingField(runtime)," in request
    assert "...localPreserveThinkingField(state)," in _reasoning_builder()


RAG_ON = (
    "{ supportsTools: true, toolsEnabled: false, codeToolsEnabled: false, "
    "artifactsEnabled: false, mcpEnabledForChat: false, ragEnabled: true, "
    'ragSource: { type: "thread" }, ragMode: "hybrid", ragTopK: 5, '
    "autoHealToolCalls: true }"
)


@pytest.mark.parametrize(
    ("thread_id", "expected_thread_id"),
    [("undefined", None), ('"thread-a"', "thread-a")],
    ids = ["unpersisted_new_chat", "persisted_thread"],
)
def test_the_rag_scope_a_count_sends_is_never_empty(thread_id, expected_thread_id):
    """The backend keeps search_knowledge_base and its grounding nudge only while rag_scope
    is truthy, and ``{}`` is falsy in Python. A New Chat has no thread and no project, so an
    id-only scope would drop from the count a tool schema and a nudge the send still pays."""
    out = _run(
        textwrap.dedent(
            f"""
            // @ts-nocheck
            import {{ buildLocalTokenCountExtras, seed }} from "./harness.ts";
            seed({RAG_ON});
            const extras = await buildLocalTokenCountExtras({thread_id});
            console.log(JSON.stringify({{
              scope: extras.rag_scope,
              keys: Object.keys(extras.rag_scope ?? {{}}),
              enabledTools: extras.enabled_tools,
            }}));
            """
        )
    )
    assert "search_knowledge_base" in (
        out.get("enabledTools") or []
    ), "the Docs pill must still ask for the tool"
    assert out.get(
        "keys"
    ), "an empty rag_scope is falsy server-side and drops the tool and the nudge"
    assert (out.get("scope") or {}).get("thread_id") == expected_thread_id


def test_the_count_sends_every_setting_that_changes_the_rendered_prompt():
    """The backend prices the tool loop the settings describe: its gate, its call budget,
    and whether it retrieves. Omitting one priced the server's defaults."""
    settings = RAG_ON.rstrip(" }") + ', permissionMode: "ask", maxToolCallsPerMessage: 0 }'
    out = _run(
        textwrap.dedent(
            f"""
            // @ts-nocheck
            import {{ buildLocalTokenCountExtras, seed }} from "./harness.ts";
            seed({settings});
            const on = await buildLocalTokenCountExtras("thread-a");
            seed({{ residentCheckpoint: "org/Model-70B" }});
            const large = await buildLocalTokenCountExtras("thread-a");
            seed({{ ragAutoInject: "off", residentCheckpoint: "org/Model-4B" }});
            const injectOff = await buildLocalTokenCountExtras("thread-a");
            seed({{ supportsTools: false }});
            const off = await buildLocalTokenCountExtras("thread-a");
            console.log(JSON.stringify({{ on, large, injectOff, off }}));
            """
        )
    )
    on, off = out["on"], out["off"]
    assert on.get("permission_mode") == "ask", "the gate that holds the loop's retrieval"
    assert on.get("max_tool_calls_per_message") == 0, "Off suppresses the loop entirely"
    assert (on.get("rag_scope") or {}).get("autoinject") is True
    assert (out["large"].get("rag_scope") or {}).get("autoinject") is False
    off_scope = out["injectOff"].get("rag_scope") or {}
    assert (off_scope.get("autoinject"), off_scope.get("whole_doc")) == (False, False)
    # An omitted flag would let `unsloth studio run --enable-tools` decide the count.
    assert off.get("enable_tools") is False
    assert "max_tool_calls_per_message" not in off


# The archive tool is gated on the thread id alone, so it must be priced with RAG off.
TOOLS_ON_RAG_OFF = (
    "{ supportsTools: true, toolsEnabled: true, codeToolsEnabled: false, "
    "artifactsEnabled: false, mcpEnabledForChat: false, ragEnabled: false, "
    'ragSource: { type: "thread" }, ragMode: "hybrid", ragTopK: 5, '
    "autoHealToolCalls: true }"
)


@pytest.mark.parametrize(
    ("thread_id", "expected"),
    [("undefined", None), ('"thread-a"', "thread-a")],
    ids = ["unpersisted_new_chat", "persisted_thread"],
)
def test_the_count_sends_the_thread_id_at_top_level_even_with_rag_off(thread_id, expected):
    """Thread id is read from top level, not the RAG scope, or archived threads are under-counted."""
    out = _run(
        textwrap.dedent(
            f"""
            // @ts-nocheck
            import {{ buildLocalTokenCountExtras, seed }} from "./harness.ts";
            seed({TOOLS_ON_RAG_OFF});
            const extras = await buildLocalTokenCountExtras({thread_id});
            console.log(JSON.stringify({{
              threadId: extras.thread_id ?? null,
              ragScope: extras.rag_scope ?? null,
            }}));
            """
        )
    )
    assert out.get("ragScope") is None, "RAG is off, so there is no scope to hide the id in"
    assert (
        out.get("threadId") == expected
    ), "the archive tool and its nudge are gated on the top-level thread id"


def test_the_count_sends_the_mcp_servers_an_assistant_chat_is_limited_to():
    """An assistant that picks its MCP servers narrows the chat's tools (#24104); a count that
    left the scope out would price every enabled server's tool schemas."""
    assistant = (
        "{ characters: { characters: { ada: { assistant: { mcpTools: true, "
        'mcpServers: ["srv-a"] } } }, scenes: { "thread-a": { cast: [{ characterId: "ada" }] } } } }'
    )
    out = _run(
        textwrap.dedent(
            f"""
            // @ts-nocheck
            import {{ buildLocalTokenCountExtras, seed }} from "./harness.ts";
            seed({TOOLS_ON_RAG_OFF});
            seed({{ mcpEnabledForChat: true }});
            const plain = await buildLocalTokenCountExtras("thread-a");
            seed({assistant});
            const scoped = await buildLocalTokenCountExtras("thread-a");
            const other = await buildLocalTokenCountExtras("thread-b");
            console.log(JSON.stringify({{ plain, scoped, other }}));
            """
        )
    )
    assert "mcp_server_ids" not in out["plain"], "an ordinary chat is not narrowed"
    assert out["scoped"].get("mcp_enabled") is True
    assert out["scoped"].get("mcp_server_ids") == ["srv-a"]
    assert "mcp_server_ids" not in out["other"], "the scope belongs to the assistant's thread only"
