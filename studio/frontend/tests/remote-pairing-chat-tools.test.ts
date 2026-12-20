// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Remote mode is plain model chat: the common outgoing-payload boundary must leave no
// execution-capable field armed, whichever builder branch produced the body.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import ts from "@typescript/typescript6";

const ADAPTER_URL = new URL(
  "../src/features/chat/api/chat-adapter.ts",
  import.meta.url,
);
const ADAPTER = readFileSync(ADAPTER_URL, "utf8");

const EXECUTION_FIELDS = [
  "mcp_enabled",
  "mcp_server_ids",
  "mcp_image",
  "image_generator",
  "create_image_server",
  "rag_scope",
  "deep_research_armed",
  "permission_mode",
  "sandbox_level",
  "bypass_permissions",
  "confirm_tool_calls",
  "tool_call_timeout",
  "auto_heal_tool_calls",
  "nudge_tool_calls",
  "deduplicate_tool_calls",
  "run_tools_locally",
  "background_tool_calls",
  "session_id",
  "sandbox_attachments",
  "openai_code_exec_container_id",
  "anthropic_code_exec_container_id",
  "studio_tool_history",
] as const;

type Payload = Record<string, unknown>;
type Target =
  | { kind: "local"; port: number }
  | { kind: "remote"; profileId: string; baseUrl: string };

const REMOTE: Target = {
  kind: "remote",
  profileId: "office",
  baseUrl: "https://studio.example.com",
};
const LOCAL: Target = { kind: "local", port: 8888 };

/** The guard and its field list, loaded from the shipped module without its import graph. */
function loadRemotePolicy(): (payload: Payload, target: Target) => Payload {
  const start = ADAPTER.indexOf("const REMOTE_CHAT_EXECUTION_FIELDS");
  assert.ok(start >= 0, "the remote execution field list is no longer in chat-adapter.ts");
  const end = ADAPTER.indexOf("\nconst skillsForTools", start);
  assert.ok(end > start, "applyRemoteChatToolPolicy is no longer in chat-adapter.ts");
  const source = ADAPTER.slice(start, end);
  const { outputText } = ts.transpileModule(source, {
    fileName: "chat-tool-policy.ts",
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
    },
  });
  const loaded: Record<string, unknown> = {};
  new Function("exports", outputText)(loaded);
  const policy = loaded.applyRemoteChatToolPolicy;
  assert.equal(typeof policy, "function");
  return policy as (payload: Payload, target: Target) => Payload;
}

const applyRemoteChatToolPolicy = loadRemotePolicy();

function externalStudioToolsPayload(): Payload {
  return {
    model: "claude-sonnet-4-5",
    messages: [{ role: "user", content: "hello" }],
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0.6,
    top_p: 0.95,
    max_tokens: 4096,
    provider_id: "anthropic-main",
    provider_type: "anthropic",
    external_model: "claude-sonnet-4-5",
    enable_tools: true,
    enabled_tools: [
      "search_knowledge_base",
      "web_search",
      "read_skill",
      "python",
      "terminal",
      "edit_file",
      "view_image",
      "web_fetch",
      "image_generation",
      "code_execution",
      "browser_navigate",
      "computer_use",
    ],
    mcp_enabled: true,
    mcp_server_ids: ["unsloth-tools", "files"],
    image_generator: "unsloth/FLUX.1-dev",
    create_image_server: "unsloth-tools",
    permission_mode: "full",
    sandbox_level: "low",
    bypass_permissions: true,
    confirm_tool_calls: false,
    max_tool_calls_per_message: 40,
    tool_call_timeout: 600,
    auto_heal_tool_calls: true,
    nudge_tool_calls: true,
    deduplicate_tool_calls: true,
    run_tools_locally: true,
    session_id: "sandbox-session",
    sandbox_attachments: ["/tmp/source.txt"],
    rag_scope: {
      kb_id: "kb-1",
      default_top_k: 8,
      mode: "hybrid",
    },
    deep_research_armed: true,
    studio_tool_history: true,
    openai_code_exec_container_id: "container-openai",
    anthropic_code_exec_container_id: "container-anthropic",
    enable_prompt_caching: true,
    mcp_image: {
      mime_type: "image/png",
      data: "iVBORw0KGgo=",
      prompt: "describe this screenshot",
    },
    title: "Remote chat title",
    translation: { target_language: "es", source_language: "en" },
  };
}

function externalHostedToolsPayload(): Payload {
  return {
    model: "gpt-5.2",
    messages: [{ role: "user", content: "hello" }],
    stream: true,
    provider_id: "openai-main",
    provider_type: "openai",
    external_model: "gpt-5.2",
    enable_tools: true,
    enabled_tools: ["web_search", "web_fetch", "code_execution", "image_generation"],
    openai_code_exec_container_id: "container-openai",
    anthropic_code_exec_container_id: "container-anthropic",
    thread_id: "thread-1",
    enable_prompt_caching: true,
  };
}

function externalPlainPayload(): Payload {
  return {
    model: "llama-3.3-70b",
    messages: [{ role: "user", content: "hello" }],
    stream: true,
    provider_id: "custom-main",
    provider_type: "custom",
    external_model: "llama-3.3-70b",
    enable_tools: false,
    max_tokens: 1024,
  };
}

function localToolsPayload(): Payload {
  return {
    model: "unsloth/Qwen3-8B",
    messages: [{ role: "user", content: "hello" }],
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0.7,
    top_p: 0.9,
    max_tokens: 2048,
    top_k: 40,
    min_p: 0.05,
    repetition_penalty: 1.05,
    presence_penalty: 0,
    cancel_id: "cancel-1",
    thread_id: "thread-1",
    user_message_id: "message-1",
    permission_mode: "ask",
    sandbox_level: "high",
    confirm_tool_calls: true,
    bypass_permissions: false,
    enable_tools: true,
    enabled_tools: [
      "search_knowledge_base",
      "web_search",
      "read_skill",
      "python",
      "terminal",
      "edit_file",
      "view_image",
      "browser_navigate",
      "computer_use",
    ],
    mcp_enabled: true,
    mcp_server_ids: ["unsloth-tools"],
    image_generator: "unsloth/FLUX.1-dev",
    create_image_server: "unsloth-tools",
    rag_scope: {
      thread_id: "thread-1",
      default_top_k: 8,
      mode: "hybrid",
    },
    auto_heal_tool_calls: true,
    nudge_tool_calls: true,
    deduplicate_tool_calls: true,
    max_tool_calls_per_message: 16,
    background_tool_calls: true,
    tool_call_timeout: 300,
    deep_research_armed: true,
    session_id: "sandbox-session",
    sandbox_attachments: ["/tmp/source.txt"],
  };
}

function localDisabledPayload(): Payload {
  return {
    model: "unsloth/Qwen3-8B",
    messages: [{ role: "user", content: "hello" }],
    stream: true,
    enable_tools: false,
    permission_mode: "auto",
    sandbox_level: "high",
    bypass_permissions: false,
    image_base64: "aGVsbG8=",
    audio_base64: null,
    video_base64: null,
    cancel_id: "cancel-2",
  };
}

function tokenCountPayload(): Payload {
  return {
    model: "unsloth/Qwen3-8B",
    messages: [{ role: "user", content: "hello" }],
    max_tokens: 2048,
    enable_tools: true,
    auto_heal_tool_calls: true,
    permission_mode: "ask",
    sandbox_level: "high",
    max_tool_calls_per_message: 16,
    bypass_permissions: false,
    enabled_tools: ["python", "terminal", "edit_file", "view_image"],
    mcp_enabled: true,
    session_id: "sandbox-session",
    deep_research_armed: true,
    rag_scope: { kb_id: "kb-1", default_top_k: 8, mode: "hybrid" },
  };
}

const BRANCHES: Array<[string, Payload]> = [
  ["external provider with Studio tools", externalStudioToolsPayload()],
  ["external provider hosted tools", externalHostedToolsPayload()],
  ["external provider plain chat", externalPlainPayload()],
  ["local model with tools", localToolsPayload()],
  ["local model with tools disabled", localDisabledPayload()],
  ["token-count extras", tokenCountPayload()],
];

test("remote payloads arm no execution capability in any chat-adapter branch", () => {
  for (const [name, payload] of BRANCHES) {
    const guarded = applyRemoteChatToolPolicy(payload, REMOTE);
    assert.equal(guarded.enable_tools, false, `${name}: enable_tools`);
    // The allowlist is pinned empty, never omitted: on the hub an omitted
    // `enabled_tools` selects the full catalog, and a hub launched with
    // `--enable-tools` lets that CLI policy outrank `enable_tools: false`.
    assert.deepEqual(
      guarded.enabled_tools,
      [],
      `${name}: enabled_tools was not pinned to an empty list`,
    );
    // The hub's own kill switches, pinned not deleted: without them the hub
    // re-adds search_conversation for an archived thread "regardless of
    // allowlist" and offers the chat-memory tools for a thread with memory.
    assert.equal(guarded.tool_choice, "none", `${name}: tool_choice`);
    assert.equal(
      guarded.max_tool_calls_per_message,
      0,
      `${name}: max_tool_calls_per_message was not pinned to 0`,
    );
    for (const field of EXECUTION_FIELDS) {
      assert.equal(
        Object.hasOwn(guarded, field),
        false,
        `${name}: ${field} survived the remote guard`,
      );
    }
    const serialized = JSON.stringify(guarded);
    for (const tool of [
      "python",
      "terminal",
      "edit_file",
      "view_image",
      "web_search",
      "web_fetch",
      "code_execution",
      "image_generation",
      "browser_",
      "computer_",
      "search_knowledge_base",
      "read_skill",
    ]) {
      assert.equal(
        serialized.includes(tool),
        false,
        `${name}: ${tool} still appears in the payload`,
      );
    }
  }
});

test("remote payloads keep the ordinary model, messages, and stream fields", () => {
  for (const [name, payload] of BRANCHES) {
    const guarded = applyRemoteChatToolPolicy(payload, REMOTE);
    assert.deepEqual(guarded.messages, payload.messages, `${name}: messages`);
    assert.equal(guarded.model, payload.model, `${name}: model`);
    assert.equal(guarded.stream, payload.stream, `${name}: stream`);
    for (const field of [
      "temperature",
      "top_p",
      "top_k",
      "min_p",
      "max_tokens",
      "stream_options",
      "cancel_id",
      "thread_id",
      "user_message_id",
      "image_base64",
      "audio_base64",
      "video_base64",
      "provider_id",
      "provider_type",
      "external_model",
      "enable_prompt_caching",
      "title",
      "translation",
    ]) {
      if (Object.hasOwn(payload, field)) {
        assert.deepEqual(
          guarded[field],
          payload[field],
          `${name}: ${field} was dropped`,
        );
      }
    }
  }
});

test("an armed mcp_image payload is stripped while benign metadata survives", () => {
  const payload = externalStudioToolsPayload();
  assert.ok(Object.hasOwn(payload, "mcp_image"), "fixture lost its mcp_image shape");
  const guarded = applyRemoteChatToolPolicy(payload, REMOTE);
  assert.equal(Object.hasOwn(guarded, "mcp_image"), false, "mcp_image survived");
  assert.equal(guarded.title, payload.title, "chat title was dropped");
  assert.deepEqual(guarded.translation, payload.translation, "translation was dropped");
});

test("local mode payloads are returned untouched", () => {
  for (const [name, payload] of BRANCHES) {
    const guarded = applyRemoteChatToolPolicy(payload, LOCAL);
    assert.equal(guarded, payload, `${name}: local payload was rebuilt`);
    assert.deepEqual(guarded, payload, `${name}: local payload changed`);
  }
});

test("a missing target is treated as local and never strips tools", () => {
  const payload = localToolsPayload();
  const guarded = applyRemoteChatToolPolicy(payload, null as unknown as Target);
  assert.equal(guarded, payload);
});

test("the common payload boundary applies the remote guard to every built body", () => {
  assert.match(
    ADAPTER,
    /requestPayload = applyRemoteChatToolPolicy\(\s*await buildRequestPayload\(/,
  );
  // The external and local builder branches both return before that single boundary.
  assert.equal(
    ADAPTER.split("const buildRequestPayload = async")[1]?.split("let retriedWithRefreshedKey")[0]
      ?.match(/return \{\n\s*model:/g)?.length,
    2,
  );
});

test("a target switch during deferred payload construction re-guards both sends", () => {
  // Both send sites re-apply the guard to the current target immediately before sending.
  const durableAt = ADAPTER.indexOf("createChatGenerationRunUntilAbort(");
  const legacyAt = ADAPTER.indexOf("streamChatCompletions(\n", ADAPTER.indexOf("const sourceStream ="));
  assert.ok(durableAt > 0, "durable send site is gone");
  assert.ok(legacyAt > 0, "legacy send site is gone");

  const durableWindow = ADAPTER.slice(
    Math.max(0, durableAt - 700),
    durableAt,
  );
  assert.match(
    durableWindow,
    /applyRemoteChatToolPolicy\(\s*requestPayload,\s*getApiTarget\(\),?\s*\)/,
    "the durable send does not re-guard the payload for the current target",
  );

  const legacyWindow = ADAPTER.slice(Math.max(0, legacyAt - 500), legacyAt);
  assert.match(
    legacyWindow,
    /applyRemoteChatToolPolicy\(\s*requestPayload,\s*getApiTarget\(\),?\s*\)/,
    "the legacy stream does not re-guard the payload for the current target",
  );

  // A payload armed while local, then re-guarded after the switch, loses every tool field.
  const armedWhileLocal = localToolsPayload();
  const reGuarded = applyRemoteChatToolPolicy(armedWhileLocal, REMOTE);
  assert.equal(reGuarded.enable_tools, false);
  assert.deepEqual(reGuarded.enabled_tools, []);
  for (const field of EXECUTION_FIELDS) {
    assert.equal(Object.hasOwn(reGuarded, field), false, `${field} survived`);
  }
});

test("auxiliary chat payload call sites pass through the same guard", () => {
  for (const path of [
    "src/features/chat/utils/refresh-context-usage.ts",
    "src/features/chat/api/context-breakdown.ts",
  ]) {
    const source = readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
    assert.match(
      source,
      /applyRemoteChatToolPolicy\(/,
      `${path} does not apply the remote payload guard`,
    );
    assert.match(source, /getApiTarget\(\)/, `${path} does not read the target`);
  }
});

test("the speech-model branch guards its own completions body", () => {
  // The audio branch builds a body outside buildRequestPayload and sends it
  // to the same completions route; unguarded, it carries no tool fields at
  // all and a tools-on hub would apply its own policy to the request.
  const audioAt = ADAPTER.indexOf("const result = await generateAudio(");
  assert.ok(audioAt > 0, "the speech-model generateAudio call is gone");
  const audioWindow = ADAPTER.slice(audioAt, audioAt + 400);
  assert.match(
    audioWindow,
    /applyRemoteChatToolPolicy\(/,
    "the speech-model body bypasses the remote payload guard",
  );
});
