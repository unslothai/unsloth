// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";
import "sonner";

import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

registerBundlerResolver();
installLocalStorageFake();
Object.assign((globalThis.window as { location: object }).location, {
  href: "http://localhost/",
});

const providers = await import("../src/features/chat/external-providers.ts");
const { buildShortRequest, buildTitleRefreshRequest, buildTitleRequest, isClaudeAgentCheckpoint } = await import(
  "../src/features/chat/utils/chat-title.ts"
);
const claudeAgent = await import("../src/features/chat/claude-agent.ts");
const vite = await createSsrServer();
after(() => vite.close());

function connection(id: string, providerType: string) {
  return {
    id,
    providerType,
    name: id,
    baseUrl: "",
    models: ["opus"],
    hasApiKey: true,
    createdAt: 1,
    updatedAt: 1,
  };
}

test("Claude Agent takes images in chat and from MCP tools, as the backend does", () => {
  providers.setProviderModelCapabilities("claude_agent", undefined);
  assert.equal(
    providers.providerModelSupportsVision("claude_agent", "opus"),
    true,
  );
  assert.equal(
    providers.providerModelTakesMcpImages("claude_agent", "opus"),
    true,
  );
  providers.setProviderModelCapabilities("claude_agent", {
    haiku: { vision: false },
  });
  assert.equal(
    providers.providerModelSupportsVision("claude_agent", "haiku"),
    false,
  );
  assert.equal(
    providers.providerModelTakesMcpImages("claude_agent", "haiku"),
    false,
  );
  providers.setProviderModelCapabilities("claude_agent", undefined);
});

test("speech, transcription and image pickers leave Claude Agent out", () => {
  assert.equal(
    providers.servesMediaRequests({ providerType: "claude_agent" }),
    false,
  );
  assert.equal(providers.servesMediaRequests({ providerType: "openai" }), true);
  assert.equal(
    providers.servesMediaRequests({ providerType: "typesafe" }),
    false,
  );
  const voice = readSrc("features/settings/tabs/voice-tab.tsx");
  assert.match(
    voice,
    /connections\.filter\(\(connection\) => servesMediaRequests\(connection\)\)/,
  );
  for (const file of [
    "features/audio/audio-page.tsx",
    "features/audio/hooks/use-speak-connection.ts",
  ]) {
    assert.match(
      readSrc(file),
      /\.filter\(\(c\) => servesMediaRequests\(c\)\)/,
      file,
    );
  }
});

test("a Claude Agent chat is titled locally, never by another Claude Code run", async () => {
  providers.saveExternalProviders([
    connection("claude", "claude_agent"),
    connection("anthropic", "anthropic"),
  ] as never);
  const claude = providers.buildExternalModelId("claude", "opus");
  const anthropic = providers.buildExternalModelId("anthropic", "opus");
  assert.equal(await buildTitleRequest(claude, "User: hi"), null);
  assert.equal(await buildTitleRefreshRequest(claude, "User: hi"), null);
  assert.notEqual(await buildTitleRequest(anthropic, "User: hi"), null);
  // The refresh skips the request on this, and names the chat locally instead of failing.
  assert.deepEqual([claude, anthropic, "local/model"].map(isClaudeAgentCheckpoint), [true, false, false]);
  assert.equal((await buildShortRequest(claude, "hola", ""))?.model, claude);
});

test("an explicit rewrite can use Claude Agent even when automatic titles cannot", async (t) => {
  providers.saveExternalProviders([connection("claude", "claude_agent")] as never);
  const model = providers.buildExternalModelId("claude", "opus");
  const { useChatRuntimeStore: store } = await vite.ssrLoadModule(
    "/src/features/chat/stores/chat-runtime-store.ts",
  );
  const { enhancePrompt } = await vite.ssrLoadModule("/src/features/chat/prompt-enhance.ts");
  const { params } = store.getState();
  t.after(() => store.setState({ params }));
  store.setState({ params: { ...params, checkpoint: model } });
  t.mock.method(globalThis, "fetch", async (_url: unknown, init: RequestInit) => {
    const request = JSON.parse(String(init.body));
    assert.equal(request.model, model);
    assert.match(request.messages[1].content, /<draft>\s*Send it\s*<\/draft>/);
    const chunk = { choices: [{ delta: { content: "Please send it." }, finish_reason: "stop" }] };
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
  });
  const text = await enhancePrompt("Send it", "Be polite", new AbortController().signal, () => {});
  assert.equal(text, "Please send it.");
});

const STATUS_MODELS = [
  { id: "opus", display_name: "Opus 5.5", alias: true },
  { id: "fable", display_name: "Fable 5.1", alias: true },
  { id: "sonnet", display_name: "Sonnet 5.5", alias: true },
  { id: "haiku", display_name: "Haiku 5.5", alias: true },
  { id: "claude-haiku-4-5-20251001", display_name: "Haiku 4.5", alias: false },
  { id: "claude-opus-4-8", display_name: "Opus 4.8", alias: false },
];

test("models are named by display name, aliases first, with aliases picked by default", () => {
  const options = claudeAgent.claudeAgentModelOptions([
    ...STATUS_MODELS,
    "sonnet",
    { id: "claude-sonnet-5" },
    "custom",
  ]);
  const groups = claudeAgent.claudeAgentModelGroups(options);
  assert.deepEqual(
    groups.main.map((option: { name: string }) => option.name),
    ["Opus 5.5", "Fable 5.1", "Sonnet 5.5", "Haiku 5.5", "Custom"],
  );
  assert.deepEqual(
    groups.more.map((option: { name: string }) => option.name),
    ["Haiku 4.5", "Opus 4.8", "Sonnet 5"],
  );
  const listed = claudeAgent.claudeAgentModelOptions(STATUS_MODELS);
  assert.deepEqual(claudeAgent.claudeAgentDefaultModels(listed), [
    "opus",
    "fable",
    "sonnet",
    "haiku",
  ]);
  assert.deepEqual(
    claudeAgent.claudeAgentInitialSelection(listed, ["haiku", "claude-x-1"]),
    { selected: ["haiku"], extra: ["claude-x-1"] },
  );
  assert.deepEqual(
    claudeAgent.claudeAgentModelsToSave(
      listed,
      ["claude-opus-4-8", "opus", "gone"],
      "claude-x-1, opus\n",
    ),
    ["opus", "claude-opus-4-8", "claude-x-1"],
  );
});

test("unknown Claude Agent ids fall back to a title-cased name", () => {
  assert.equal(claudeAgent.claudeAgentFallbackName("opus"), "Opus");
  assert.equal(claudeAgent.claudeAgentFallbackName("claude-opus-4-8"), "Opus 4.8");
  assert.equal(
    claudeAgent.claudeAgentFallbackName("claude-haiku-4-5-20251001"),
    "Haiku 4.5",
  );
});

test("connection labels change for Claude Agent only, and remember the CLI's names", () => {
  claudeAgent.rememberClaudeAgentModels(STATUS_MODELS);
  assert.equal(claudeAgent.connectionModelLabel("claude_agent", "opus"), "Opus 5.5");
  assert.equal(claudeAgent.connectionModelLabel("claude_agent", "claude-sonnet-9"), "Sonnet 9");
  assert.equal(claudeAgent.connectionModelLabel("anthropic", "opus"), "opus");
  assert.equal(claudeAgent.connectionModelLabel(undefined, "haiku"), "haiku");
  const stored = JSON.parse(
    globalThis.localStorage.getItem("unsloth_claude_agent_model_names") ?? "{}",
  );
  assert.equal(stored.fable, "Fable 5.1");
  claudeAgent.rememberClaudeAgentModels([]);
  assert.equal(claudeAgent.connectionModelLabel("claude_agent", "fable"), "Fable 5.1");
});

test("the setup view walks off, checklist, repair and ready", () => {
  const step = (overrides: Record<string, unknown>) =>
    claudeAgent.claudeAgentSetupStep({
      off: false,
      forcedOff: false,
      checking: false,
      status: null,
      error: "",
      ...overrides,
    });
  const status = (overrides: Record<string, unknown>) => ({
    ready: false,
    version: null,
    account: null,
    models: [],
    message: "x",
    ...overrides,
  });
  assert.equal(step({ off: true }), "off");
  assert.equal(step({ off: true, forcedOff: true }), "forced_off");
  assert.equal(
    step({ error: "Claude Agent is off. Turn it on in Settings > System > Developer mode." }),
    "off",
  );
  assert.equal(step({ checking: true }), "checking");
  assert.equal(step({ error: "Network down" }), "failed");
  assert.equal(step({ status: status({ problem: "cli_missing" }) }), "install_cli");
  assert.equal(step({ status: status({ problem: "signed_out" }) }), "sign_in");
  assert.equal(step({ status: status({ sdk_missing: true }) }), "sdk_missing");
  assert.equal(step({ status: status({ problem: "failed" }) }), "failed");
  assert.equal(step({ status: status({ ready: true }), checking: true }), "ready");

  assert.deepEqual(claudeAgent.claudeAgentChecklist("install_cli"), [
    { id: "install", state: "current" },
    { id: "sign_in", state: "next" },
    { id: "check", state: "next" },
  ]);
  assert.deepEqual(
    claudeAgent.claudeAgentChecklist("sign_in")?.map((item: { state: string }) => item.state),
    ["done", "current", "next"],
  );
  assert.equal(claudeAgent.claudeAgentChecklist("sdk_missing"), null);
  assert.equal(claudeAgent.claudeAgentChecklist("ready"), null);
  for (const value of ["install_cli", "sign_in", "sdk_missing", "failed"] as const) {
    assert.equal(claudeAgent.claudeAgentRechecksOnReturn(value), true);
  }
  for (const value of ["ready", "off", "forced_off", "checking"] as const) {
    assert.equal(claudeAgent.claudeAgentRechecksOnReturn(value), false);
  }
});

test("the checklist shows the official install command for the backend's OS", () => {
  assert.equal(
    claudeAgent.claudeAgentInstallCommand("unix"),
    "curl -fsSL https://claude.ai/install.sh | bash",
  );
  assert.equal(claudeAgent.claudeAgentInstallCommand(undefined), claudeAgent.claudeAgentInstallCommand("unix"));
  assert.equal(
    claudeAgent.claudeAgentInstallCommand("windows"),
    // lint-allow: AV005 asserts the displayed install command
    "irm https://claude.ai/install.ps1 | iex",
  );
  assert.equal(claudeAgent.CLAUDE_CODE_NPM_INSTALL, "npm install -g @anthropic-ai/claude-code");
  assert.equal(claudeAgent.claudeAgentNpmInstall("unix"), claudeAgent.CLAUDE_CODE_NPM_INSTALL);
  assert.equal(claudeAgent.claudeAgentNpmInstall("windows"), null);
  assert.equal(
    claudeAgent.claudeAgentSdkCommand(
      'Install the Claude Agent SDK in the Unsloth environment: uv pip install --python "C:/py" "claude-agent-sdk>=0.2.178"',
    ),
    'uv pip install --python "C:/py" "claude-agent-sdk>=0.2.178"',
  );
  assert.equal(
    claudeAgent.claudeAgentStatusLine({
      ready: true,
      version: "2.1.318",
      account: "API key",
      models: [],
      message: null,
    }),
    "API key · Claude Code 2.1.318",
  );
  assert.equal(
    claudeAgent.isClaudeAgentOffMessage("Set ANTHROPIC_API_KEY before starting Studio."),
    false,
  );
});

test("Add connection offers Claude Agent with its own setup view and Connect button", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.match(dialog, /item\.providerType === CLAUDE_AGENT_PROVIDER_TYPE \? \(\s*<ClaudeExperimentalBadge \/>/);
  assert.match(dialog, /\{isClaudeAgent \? \(\s*<ClaudeAgentSetup/);
  assert.match(dialog, /off=\{claudeAgentOff\}/);
  assert.match(dialog, /available_but_off === true/);
  assert.match(dialog, /\{isClaudeAgent \? null : \(<>/);
  assert.match(dialog, /connectionModelLabel\(providerType, model, claudeAgentNames\)/);
  const setup = readSrc("features/chat/claude-agent-status.tsx");
  assert.match(setup, /updateDeveloperModeSettings\(\{ claudeAgent: true \}\)/);
  assert.match(setup, /disabled=\{step === "forced_off" \|\| turningOn\}/);
  assert.match(setup, /window\.addEventListener\("focus", onReturn\)/);
  assert.match(setup, /document\.addEventListener\("visibilitychange", onReturn\)/);
  assert.doesNotMatch(setup, /upstream provider/);
});

test("pickers and the header show Claude Agent display names", () => {
  assert.match(
    readSrc("features/chat/chat-page.tsx"),
    /let displayName = connectionModelLabel\(\s*provider\.providerType,\s*model,\s*claudeAgentNames,\s*\)/,
  );
  assert.match(
    readSrc("features/scheduled-tasks/task-model-picker.tsx"),
    /name: connectionModelLabel\(provider\.providerType, model, claudeAgentNames\)/,
  );
  assert.match(
    readSrc("features/chat/lib/external-model-label.ts"),
    /connectionModelLabel\(provider\?\.providerType, parsed\.modelId\)/,
  );
});

test("a Claude Agent reply says Starting Claude until its first chunk", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /runtime\.setLiveStarting\(liveThreadKey\(serverCancel\), true\)/);
  assert.match(adapter, /runtime\.setLiveStarting\(liveThreadKey\(serverCancel\), false\)/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /data-slot="starting-claude"/);
  assert.match(thread, /t\("generationStats\.startingClaude"\)/);
});

test("Developer mode reads the Claude Agent switch and its env override", async () => {
  const { developerModeFromApi } = await vite.ssrLoadModule(
    "/src/features/settings/api/developer-mode.ts",
  );
  const base = {
    video_cpu: false,
    video_cpu_setting: false,
    default_video_cpu: false,
    video_cpu_env_override: null,
    video_cpu_applicable: true,
    host_ram_bytes: null,
    min_ram_bytes: 1,
  };
  const on = developerModeFromApi({
    ...base,
    claude_agent: true,
    claude_agent_env_override: true,
  });
  assert.equal(on.claudeAgent, true);
  assert.equal(on.claudeAgentEnvOverride, true);
  const unset = developerModeFromApi(base);
  assert.equal(unset.claudeAgent, false);
  assert.equal(unset.claudeAgentEnvOverride, null);
});

test("saved Claude Agent connections leave the pickers while the registry drops it", async () => {
  const { connectionTypeListed, usableRegistryTypes } = await vite.ssrLoadModule(
    "/src/features/chat/sync-external-providers.ts",
  );
  const offered = usableRegistryTypes([
    { provider_type: "openai" },
    { provider_type: "claude_agent", available_but_off: true },
  ]);
  assert.equal(connectionTypeListed("claude_agent", offered), false);
  assert.equal(
    connectionTypeListed("claude_agent", new Set(["openai"])),
    false,
  );
  assert.equal(
    connectionTypeListed("claude_agent", new Set(["claude_agent"])),
    true,
  );
  assert.equal(connectionTypeListed("openai", new Set()), true);
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(
    sync,
    /configRows\.filter\(\(config\) =>\s*connectionTypeListed\(config\.provider_type, registryTypes\),?\s*\)/,
  );
});

test("the Claude Agent switch lives in Developer mode and resyncs connections", () => {
  const section = readSrc(
    "features/settings/components/developer-mode-section.tsx",
  );
  assert.match(section, /data-testid="developer-mode-claude-agent"/);
  assert.match(
    section,
    /disabled=\{!settings \|\| saving \|\| claudeAgentForced !== null\}/,
  );
  assert.match(
    section,
    /if \(patch\.claudeAgent !== undefined\) void bootstrapPersistedCredentials\(\);/,
  );
});

test("the Max Tokens slider is hidden for Claude Agent, which ignores it", () => {
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(
    sheet,
    /externalProviderType !== "claude_agent" \? \(\s*<ParamSlider\s*label=\{t\("runSettings\.sampling\.maxTokens"\)\}/,
  );
});

test("a switched-off Claude Agent connection can still be edited", () => {
  const src = readSrc("features/chat/chat-providers-dialog.tsx");
  const save = src.slice(src.indexOf("async function saveClaudeAgent"));
  const body = save.slice(0, save.indexOf("async function deleteProvider"));
  assert.match(body, /store\.disabledProviders\.find\(/);
  assert.match(body, /setDisabledProviders\(/);
});
