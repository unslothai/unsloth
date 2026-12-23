// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Where the Tools pill runs code.
//
// Before Unsloth's tool loop reached the general external providers, only
// openai_codex carried studio_tools, so `codeToolsEnabled` on an OpenAI,
// Anthropic or Gemini connection fell through to the hosted branch and sent
// `code_execution` -- the model's code ran in the PROVIDER's sandbox. Now that
// those providers take the Unsloth branch, the same stored pill would send
// ["python", "terminal"] and run the model's code on the USER's machine. The
// toggle is persisted (unsloth_chat_code_tools_enabled), so nobody re-consents:
// the trust boundary moves during an update, with nothing in the composer or
// the stream saying so.
//
// The rule this file pins: a connection that has its own sandbox keeps it.
// Unsloth's local python/terminal are for connections that have none.

import assert from "node:assert/strict";
import test from "node:test";

import {
  codeToolCanRun,
  selectCodeToolNames,
  selectedToolsRunInStudio,
} from "../src/features/chat/api/code-tool-placement.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  providerHostsCodeExecution,
  providerSupportsBuiltinCodeExecution,
} = await import("../src/features/chat/provider-capabilities.ts");

const SOURCE = readSrc("features/chat/api/chat-adapter.ts");
const COMPOSER_SOURCE = readSrc("features/chat/shared-composer.tsx");
const CHAT_PAGE_SOURCE = readSrc("features/chat/chat-page.tsx");

test("a provider with its own sandbox keeps running the code there", () => {
  assert.deepEqual(
    selectCodeToolNames({
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: true,
      providerHostsCodeExecution: true,
    }),
    { local: [], hosted: ["code_execution"] },
  );
});

test("a provider with a sandbox its MODEL cannot use runs nothing, not local code", () => {
  assert.deepEqual(
    selectCodeToolNames({
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: false,
      providerHostsCodeExecution: true,
    }),
    { local: [], hosted: [] },
  );
});

test("unsupported models on managed custom Responses never fall back to local code", () => {
  const baseUrl = "https://api.openai.com/v1";
  const hosted = providerSupportsBuiltinCodeExecution("custom", "gpt-4.1", baseUrl, "responses");
  const providerHosted = providerHostsCodeExecution("custom", baseUrl, "responses");
  assert.equal(codeToolCanRun({ hostedCodeExecutionForThisTurn: hosted,
    providerHostsCodeExecution: providerHosted, supportsStudioTools: true }), false);
  assert.deepEqual(selectCodeToolNames({ codeToolsEnabled: true,
    hostedCodeExecutionForThisTurn: hosted, providerHostsCodeExecution: providerHosted }),
  { local: [], hosted: [] });
  assert.match(COMPOSER_SOURCE, /providerHostsCodeExecution\(\s*selectedExternalProvider\?\.providerType,\s*selectedExternalProvider\?\.baseUrl,\s*selectedExternalProvider\?\.apiType,/);
  assert.match(CHAT_PAGE_SOURCE, /providerHostsCodeExecution\(\s*provider\?\.providerType,\s*provider\?\.baseUrl,\s*provider\?\.apiType,/);
});

test("a provider with no sandbox uses Unsloth's own tools", () => {
  assert.deepEqual(
    selectCodeToolNames({
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: false,
      providerHostsCodeExecution: false,
    }),
    { local: ["python", "terminal", "edit_file", "view_image"], hosted: [] },
  );
});

test("edit_file is local-only, never a stand-in for a hosted sandbox", () => {
  // edit_file must not creep into the hosted branch just because the Tools pill turns it on.
  for (const hosted of [true, false]) {
    const names = selectCodeToolNames({
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: hosted,
      providerHostsCodeExecution: true,
    });
    assert.ok(!names.local.includes("edit_file"));
    assert.ok(!names.hosted.includes("edit_file"));
  }
});

test("the per-tool picker narrows local tools to the allowlist (#23368)", () => {
  const base = {
    codeToolsEnabled: true,
    hostedCodeExecutionForThisTurn: false,
    providerHostsCodeExecution: false,
  };
  assert.deepEqual(
    selectCodeToolNames({ ...base, allowedLocalTools: ["python"] }),
    { local: ["python"], hosted: [] },
  );
  assert.deepEqual(
    selectCodeToolNames({ ...base, allowedLocalTools: [] }),
    { local: [], hosted: [] },
  );
  // Null/omitted means no opinion: the full pre-picker set.
  assert.deepEqual(selectCodeToolNames({ ...base, allowedLocalTools: null }).local, [
    "python",
    "terminal",
    "edit_file",
    "view_image",
  ]);
  // Unknown names in the allowlist never invent tools.
  assert.deepEqual(
    selectCodeToolNames({ ...base, allowedLocalTools: ["python", "rm_rf"] }).local,
    ["python"],
  );
});

test("the picker never leaks into hosted branches or an off pill (#23368)", () => {
  for (const allowedLocalTools of [["python"], []] as const) {
    assert.deepEqual(
      selectCodeToolNames({
        codeToolsEnabled: true,
        hostedCodeExecutionForThisTurn: true,
        providerHostsCodeExecution: true,
        allowedLocalTools,
      }),
      { local: [], hosted: ["code_execution"] },
    );
    assert.deepEqual(
      selectCodeToolNames({
        codeToolsEnabled: true,
        hostedCodeExecutionForThisTurn: false,
        providerHostsCodeExecution: true,
        allowedLocalTools,
      }),
      { local: [], hosted: [] },
    );
    assert.deepEqual(
      selectCodeToolNames({
        codeToolsEnabled: false,
        hostedCodeExecutionForThisTurn: false,
        providerHostsCodeExecution: false,
        allowedLocalTools,
      }),
      { local: [], hosted: [] },
    );
  }
});

test("the pill being off asks for nothing on either side", () => {
  for (const providerHostsCodeExecution of [true, false]) {
    assert.deepEqual(
      selectCodeToolNames({
        codeToolsEnabled: false,
        hostedCodeExecutionForThisTurn: providerHostsCodeExecution,
        providerHostsCodeExecution,
      }),
      { local: [], hosted: [] },
    );
  }
});

function studioToolsBranch(): string {
  const start = SOURCE.indexOf("...(ragEnabled || projectRagEnabled\n");
  assert.ok(start > 0, "the Unsloth-tools enabled_tools list moved");
  const end = SOURCE.indexOf("mcp_enabled:", start);
  assert.ok(end > start, "the Unsloth-tools branch moved");
  return SOURCE.slice(start, end);
}

test("the Unsloth branch never hardcodes local code tools", () => {
  const branch = studioToolsBranch();

  assert.doesNotMatch(
    branch,
    /codeToolsEnabled \? \["python", "terminal"\]/,
    "the Tools pill must not send local execution regardless of provider",
  );
  assert.match(branch, /\.\.\.studioLocalCodeTools/);
  assert.match(branch, /\.\.\.hostedCodeToolsForThisTurn/);
});

test("the branch is only taken when a tool Unsloth itself can run is on", () => {
  // Hosted requests must not send permission_mode; routes/inference.py 400s on it.
  const gate = SOURCE.slice(
    SOURCE.indexOf("...(supportsStudioToolsForThisTurn &&"),
    SOURCE.indexOf("enable_tools: true", SOURCE.indexOf("...(supportsStudioToolsForThisTurn &&")),
  );

  assert.ok(gate.length > 0, "the Unsloth-tools gate moved");
  assert.doesNotMatch(
    gate,
    /^\s*codeToolsEnabled \|\|$/m,
    "a bare codeToolsEnabled sends the Unsloth body for a hosted-only turn",
  );
  assert.match(gate, /studioLocalCodeTools\.length > 0/);
});

test("response details record Code from the placement, local or hosted", () => {
  const start = SOURCE.indexOf("const buildResponseDetails = (");
  const tools = SOURCE.slice(start, SOURCE.indexOf("images:", start));
  assert.match(tools, /code:\s*hostedCodeToolsForThisTurn\.length > 0 \|\|/);
  assert.match(
    tools,
    /\(supportsStudioToolsForThisTurn &&\s*studioLocalCodeTools\.length > 0\)/,
  );
});

// ── Whether the pill is offered at all ─────────────────────────────

// The Unsloth-tools flag offered it even where nothing runs, sending enable_tools: false.

test("a model with its provider's sandbox can run code", () => {
  assert.equal(
    codeToolCanRun({
      hostedCodeExecutionForThisTurn: true,
      providerHostsCodeExecution: true,
      supportsStudioTools: true,
    }),
    true,
  );
});

test("a model that cannot use its provider's sandbox offers nothing", () => {
  assert.equal(
    codeToolCanRun({
      hostedCodeExecutionForThisTurn: false,
      providerHostsCodeExecution: true,
      supportsStudioTools: true,
    }),
    false,
  );
});

test("a connection with no sandbox of its own runs Unsloth's tools", () => {
  assert.equal(
    codeToolCanRun({
      hostedCodeExecutionForThisTurn: false,
      providerHostsCodeExecution: false,
      supportsStudioTools: true,
    }),
    true,
  );
});

test("and not when the loop cannot run them either", () => {
  assert.equal(
    codeToolCanRun({
      hostedCodeExecutionForThisTurn: false,
      providerHostsCodeExecution: false,
      supportsStudioTools: false,
    }),
    false,
  );
});

test("the pill is offered exactly when the placement sends something", () => {
  for (const hostedCodeExecutionForThisTurn of [true, false]) {
    for (const providerHostsCodeExecution of [true, false]) {
      const names = selectCodeToolNames({
        codeToolsEnabled: true,
        hostedCodeExecutionForThisTurn,
        providerHostsCodeExecution,
      });
      const sendsSomething = names.hosted.length > 0 || names.local.length > 0;
      assert.equal(
        codeToolCanRun({
          hostedCodeExecutionForThisTurn,
          providerHostsCodeExecution,
          supportsStudioTools: true,
        }),
        sendsSomething,
        `hosted=${hostedCodeExecutionForThisTurn} sandbox=${providerHostsCodeExecution}`,
      );
    }
  }
});

test("the tool-calls-paused notice counts only tools Unsloth runs, not the provider's hosted ones", () => {
  const off = {
    toolsEnabled: false,
    codeToolsEnabled: false,
    mcpEnabledForChat: false,
    enabledMcpServers: 0,
    deepResearchEnabled: false,
    external: true,
    supportsStudioTools: true,
    hostedCodeExecutionForThisTurn: false,
    providerHostsCodeExecution: false,
  };
  assert.equal(selectedToolsRunInStudio({ ...off, external: false, codeToolsEnabled: true }), true);
  assert.equal(
    selectedToolsRunInStudio({
      ...off,
      codeToolsEnabled: true,
      hostedCodeExecutionForThisTurn: true,
      providerHostsCodeExecution: true,
    }),
    false,
  );
  assert.equal(selectedToolsRunInStudio({ ...off, codeToolsEnabled: true }), true);
  assert.equal(selectedToolsRunInStudio({ ...off, toolsEnabled: true }), true);
  assert.equal(
    selectedToolsRunInStudio({ ...off, toolsEnabled: true, supportsStudioTools: false }),
    false,
  );
  assert.equal(selectedToolsRunInStudio(off), false);
  assert.equal(selectedToolsRunInStudio({ ...off, mcpEnabledForChat: true }), false);
  const mcpOnly = { ...off, mcpEnabledForChat: true, enabledMcpServers: 1 };
  assert.equal(selectedToolsRunInStudio(mcpOnly), true);
  assert.equal(selectedToolsRunInStudio({ ...mcpOnly, external: false, supportsStudioTools: false }), true);
  assert.equal(selectedToolsRunInStudio({ ...mcpOnly, supportsStudioTools: false }), false);
});

test("both the single and the compare composer show the tool-calls-paused notice", () => {
  assert.match(readSrc("components/assistant-ui/thread.tsx"), /<ToolCallsPausedNotice \/>/);
  assert.match(
    COMPOSER_SOURCE,
    /<ToolCallsPausedNotice\s+checkpoints=\{\[model1\?\.id, model2\?\.id\]/,
  );
  assert.match(
    readSrc("features/chat/tool-calls-paused-notice.tsx"),
    /checkpoints\.some\(\(checkpoint\) =>\s+selectedToolsRunInStudio\(\{ \.\.\.s, enabledMcpServers, params: \{ \.\.\.s\.params, checkpoint \} \}\)/,
  );
  assert.match(readSrc("features/chat/tool-calls-paused-notice.tsx"), /useEnabledMcpServersStore\(\(s\) => s\.count\)/);
  assert.match(
    readSrc("features/chat/mcp-composer-button.tsx"),
    /if \(serversLoaded\) \{\s*useEnabledMcpServersStore\.setState\(\{\s*count: enabledCount,/,
  );
});
