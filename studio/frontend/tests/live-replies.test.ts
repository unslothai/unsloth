// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  LIVE_BLOCKS_EXCEPTION,
  type LiveMark,
  type LiveRepliesState,
  liveMarkOf,
  liveRepliesForRun,
  liveRepliesNote,
  liveRequestFieldsFor,
} from "../src/features/chat/live/live-replies.ts";
import { buildExternalModelId, parseExternalModelId } from "../src/features/chat/external-providers.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

registerStoreStubResolver();
installLocalStorageFake();

const { sanitizeChatSettings, isEmptyChatSettings } = await import(
  "../src/features/chat/utils/chat-settings-storage.ts"
);
const { snapshotQueuedChatRunSettings } = await import(
  "../src/features/chat/utils/queued-chat-run-settings.ts"
);
const { CONTINUATION_RUN_CONFIG_KEY, readContinuationRequest } = await import(
  "../src/features/chat/utils/continuation.ts"
);
const { studioBackupToConversations } = await import(
  "../src/features/chat/utils/studio-backup-import.ts"
);

const RUN = { on: true, characterRun: null, deepResearchArmed: false, hasAudio: false };

test("character chats, armed Deep Research and an audio clip leave a run without live replies", () => {
  for (const [pages, mark] of [[false, "drawings"], [true, "pages"]] as const) {
    assert.equal(liveRepliesForRun(RUN, pages), mark);
    assert.equal(liveRepliesForRun({ ...RUN, on: false }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, deepResearchArmed: true }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, hasAudio: true }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, characterRun: { assistant: false } }, pages), null);
    assert.equal(liveRepliesForRun({ ...RUN, characterRun: { assistant: true } }, pages), mark);
  }
});

test("on Continue the old reply decides, whatever the switch says now", () => {
  for (const run of [RUN, { ...RUN, on: false }, { ...RUN, deepResearchArmed: true }]) {
    for (const pages of [false, true]) {
      assert.equal(liveRepliesForRun({ ...run, continued: {} }, pages), null);
      // Its pages may come from a backup, and would start by themselves otherwise.
      assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "drawings" } }, pages), "drawings");
    }
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, true), "pages");
    assert.equal(liveRepliesForRun({ ...run, continued: { liveReplies: "pages" } }, false), "drawings");
  }
});

test("pages are asked for only together with live replies, and with what they may load", () => {
  for (const network of [false, true]) {
    assert.deepEqual(liveRequestFieldsFor(null, network), {});
    assert.deepEqual(liveRequestFieldsFor("drawings", network), { live_replies: true });
  }
  assert.deepEqual(liveRequestFieldsFor("pages", false), { live_replies: true, live_pages: "offline" });
  assert.deepEqual(liveRequestFieldsFor("pages", true), { live_replies: true, live_pages: "network" });
});

test("the mark is read at the top level and inside custom, and nothing else counts", () => {
  assert.equal(liveMarkOf({ liveReplies: "pages" }), "pages");
  assert.equal(liveMarkOf({ custom: { liveReplies: "drawings" } }), "drawings");
  for (const metadata of [undefined, null, {}, { liveReplies: true }, { custom: { liveReplies: "on" } }]) {
    assert.equal(liveMarkOf(metadata), null);
  }
});

test("Continue hands the old reply's mark to the run", () => {
  const read = (request: Record<string, unknown>) =>
    readContinuationRequest({ custom: { [CONTINUATION_RUN_CONFIG_KEY]: { partial: "So", ...request } } });
  assert.equal(read({ liveReplies: "pages" })?.liveReplies, "pages");
  assert.equal("liveReplies" in (read({}) ?? {}), false);
  assert.equal("liveReplies" in (read({ liveReplies: "everything" }) ?? {}), false);
  assert.match(
    readSrc("components/assistant-ui/thread.tsx"),
    /const liveReplies = liveMarkOf\(metadata\);\s*if \(liveReplies\) request\.liveReplies = liveReplies;/,
  );
});

test("the switch survives the round trip through stored settings, and nothing but a boolean does", () => {
  for (const liveRepliesEnabled of [true, false]) {
    assert.deepEqual(sanitizeChatSettings({ liveRepliesEnabled }), { liveRepliesEnabled });
    assert.equal(isEmptyChatSettings({ liveRepliesEnabled }), false);
  }
  assert.deepEqual(sanitizeChatSettings({ liveRepliesEnabled: "on" }), {});
});

test("live replies start off, and switching them marks the shown token count as out of date", async () => {
  const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = () => useChatRuntimeStore.getState();
  const epoch = state().queuedSettingsEpoch;
  assert.equal(state().liveRepliesEnabled, false);
  state().setLiveRepliesEnabled(true);
  assert.equal(state().liveRepliesEnabled, true);
  assert.equal(state().queuedSettingsEpoch, epoch + 1);
});

test("a queued message keeps the switch as it was when it was sent", () => {
  const state = {
    params: {},
    liveRepliesEnabled: true,
  } as unknown as Parameters<typeof snapshotQueuedChatRunSettings>[0];
  assert.equal(snapshotQueuedChatRunSettings(state).liveRepliesEnabled, true);
});

test("a restored backup can't vouch for its pages, and gives no reply a mark it never had", () => {
  const reply = (id: string, metadata: Record<string, unknown>) => ({
    id,
    threadId: "t",
    role: "assistant",
    content: "hi",
    createdAt: 1,
    metadata,
  });
  const [chat] = studioBackupToConversations(
    {
      version: 1,
      threads: [{ id: "t", title: "Chat" }],
      messages: [
        reply("a", { liveReplies: "pages" }),
        reply("b", { custom: { liveReplies: "pages" } }),
        reply("c", { liveReplies: "drawings" }),
        reply("d", { custom: {} }),
      ],
    },
    "Untitled",
  );
  const marks = chat.messages.map((message) => liveMarkOf(message.metadata));
  assert.deepEqual(marks, ["drawings", "drawings", "drawings", null] satisfies (LiveMark | null)[]);
});

test("the request, the token count and all three saves of a reply carry one decision", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.equal(adapter.match(/\.\.\.liveRequestFields,/g)?.length, 2, "the external and the local body");
  assert.equal(adapter.match(/\.\.\.liveMarkCustom,/g)?.length, 3, "running, final and error metadata");
  assert.equal(adapter.match(/liveRepliesForRun\(\{/g)?.length, 2, "the run and the count");
  assert.match(adapter, /liveRequestFieldsFor\(liveMark, runtime\.allowArtifactNetworkAccess\)/);
  assert.match(adapter, /\.\.\.liveRequestFieldsFor\(live, runtimeState\.allowArtifactNetworkAccess\)/);
  // A send turns Deep Research off in a chat that has already done one.
  assert.match(
    adapter,
    /deepResearchArmed:\s*runtimeState\.deepResearchEnabled &&\s*runtimeState\.supportsTools &&\s*!\(threadId && useResearchRunStore\.getState\(\)\.claimedThreadIds\[threadId\]\),/,
  );
});

/** The part of the adapter that tells a cloud model which tools it lacks, run on its own. */
function toolGuard(tools: { web: boolean; code: boolean; image: boolean }, liveMark: LiveMark | null): string | null {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const start = adapter.indexOf("let disabledToolGuard: string | null = null;");
  const source = adapter.slice(start, adapter.indexOf("type OutboundMessage =", start));
  const { outputText } = ts.transpileModule(`function run() { ${source} return disabledToolGuard; }`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  const names = {
    LIVE_BLOCKS_EXCEPTION,
    liveMark,
    externalProvider: { providerType: "anthropic" },
    providerShipsWebFetch: true,
    webSearchEnabledForThisTurn: tools.web,
    webFetchEnabledForThisTurn: false,
    codeExecEnabledForThisTurn: tools.code,
    imageGenerationEnabledForThisTurn: tools.image,
  };
  return new Function(...Object.keys(names), `${outputText} return run();`)(...Object.values(names));
}

test("a model that is told it can't run code is told that live blocks are no code", () => {
  const exceptions = {
    drawings: " This does not apply to ```svg live blocks. Studio draws them itself, so use them when they help.",
    pages:
      " This does not apply to ```svg live and ```html live blocks. Studio shows them itself, so use them when they help.",
  };
  const withoutCode = [
    { web: false, code: false, image: false },
    { web: false, code: false, image: true },
    { web: true, code: false, image: false },
  ];
  for (const tools of withoutCode) {
    const plain = toolGuard(tools, null);
    assert.match(plain ?? "", /You do not have .*code execution/);
    for (const mark of ["drawings", "pages"] as const) {
      assert.equal(toolGuard(tools, mark), `${plain}${exceptions[mark]}`);
    }
  }
  const onlyCode = { web: false, code: true, image: false };
  assert.equal(toolGuard(onlyCode, "pages"), toolGuard(onlyCode, null));
  assert.equal(toolGuard({ web: true, code: true, image: true }, "pages"), null);
});

test("the note says what is missing: a system prompt, or a model that takes one", () => {
  assert.equal(liveRepliesNote("needs_prompt", false), "needsPrompt");
  assert.equal(liveRepliesNote("needs_prompt", true), null);
  assert.equal(liveRepliesNote("unsupported", false), "unsupported");
  assert.equal(liveRepliesNote("unsupported", true), "unsupported");
  for (const state of ["ready", null] as const) assert.equal(liveRepliesNote(state, false), null);
});

test("the server is asked again only while a prompt is missing, and counts what the chat sends anyway", async () => {
  type Chat = Record<
    "supportsTools" | "toolsEnabled" | "codeToolsEnabled" | "mcpEnabledForChat" | "ragEnabled" | "autoCompactEnabled" | "incognito",
    boolean
  >;
  let server: { ok: boolean; state?: string } = { ok: true, state: "needs_prompt" };
  let instructions = "";
  const asked: string[] = [];
  const chats: unknown[] = [];
  const { readLiveRepliesState, addsToolText } = loadWithStubs<{
    readLiveRepliesState: (
      model: string,
      version: number,
      threadId: string | null,
      toolText?: boolean,
    ) => Promise<string | null>;
    addsToolText: (state: Chat) => boolean;
  }>(new URL("../src/features/chat/live/live-replies-state.ts", import.meta.url), {
    react: {},
    "@/features/auth": {
      authFetch: async (url: string) => {
        asked.push(url);
        return { ok: server.ok, json: async () => ({ state: server.state }) };
      },
    },
    "../external-providers": { parseExternalModelId },
    "../stores/chat-runtime-store": { codeToolsOn: (state: Chat) => state.codeToolsEnabled },
    "../stores/global-system-prompt-store": {},
    "../api/chat-adapter": {
      projectInstructionsFor: async (threadId: unknown) => {
        chats.push(threadId);
        return instructions;
      },
    },
  });
  const model = buildExternalModelId("c1", "qwen3:32b");
  assert.equal(await readLiveRepliesState(model, 1, null), "needs_prompt");
  assert.match(asked[0] ?? "", /\/live-replies-state\?model=qwen3%3A32b&provider_id=c1$/);
  instructions = "Project rules";
  assert.equal(await readLiveRepliesState(model, 1, "chat-1"), "ready");
  assert.deepEqual(chats, [undefined, "chat-1"]);
  instructions = "";
  server = { ok: true, state: "ready" };
  assert.equal(await readLiveRepliesState(model, 1, null), "ready");
  assert.equal(asked.length, 3);
  assert.equal(await readLiveRepliesState(model, 1, null), "ready");
  assert.equal(asked.length, 3, "kept");

  server = { ok: true, state: "unsupported" };
  instructions = "Project rules";
  assert.equal(await readLiveRepliesState(model, 2, null), "unsupported");
  server = { ok: false };
  assert.equal(await readLiveRepliesState(model, 3, null), null);

  // The text about Studio's tools displaces the model's own prompt, so the answer can be another one.
  server = { ok: true, state: "ready" };
  assert.equal(await readLiveRepliesState(model, 2, null, true), "ready");
  assert.match(asked.at(-1) ?? "", /&provider_id=c1&tools=true$/);
  const chat: Chat = {
    supportsTools: true,
    toolsEnabled: false,
    codeToolsEnabled: false,
    mcpEnabledForChat: false,
    ragEnabled: false,
    autoCompactEnabled: true,
    incognito: false,
  };
  assert.equal(addsToolText(chat), false);
  for (const tool of ["toolsEnabled", "codeToolsEnabled", "mcpEnabledForChat", "ragEnabled"] as const) {
    assert.equal(addsToolText({ ...chat, [tool]: true }), true, tool);
    for (const not of [{ supportsTools: false }, { autoCompactEnabled: false }, { incognito: true }]) {
      assert.equal(addsToolText({ ...chat, [tool]: true, ...not }), false);
    }
  }
});

/** The + menu item and the pill, for one chat. `asked` says for which model the pill asks the server. */
function composerToggle(chat: {
  enabled: boolean;
  scene?: { soloAssistant: object | null };
  systemPrompt?: string;
  modelLoading?: boolean;
  state?: LiveRepliesState;
  searching?: boolean;
}) {
  const seen = { switched: [] as boolean[], recounts: 0, asked: [] as string[] };
  const runtime = {
    liveRepliesEnabled: chat.enabled,
    setLiveRepliesEnabled: (on: boolean) => seen.switched.push(on),
    modelLoading: chat.modelLoading ?? false,
    params: { checkpoint: "local/model", systemPrompt: chat.systemPrompt ?? "" },
    activeLoadId: null,
    activeThreadId: "chat-1",
  };
  const parts = loadWithStubs<{
    LiveRepliesMenuItem: () => StubElement;
    LiveRepliesPill: (props: { glyph: (icon: unknown) => unknown; compare?: boolean }) => StubElement;
  }>(new URL("../src/features/chat/live/composer-toggle.tsx", import.meta.url), {
    "react/jsx-runtime": stubJsxRuntime(),
    "@/components/assistant-ui/plus-menu-parts": {
      PLUS_ITEM_DESCRIPTIONS: { liveReplies: "what it does" },
      plusOffText: () => "turn off",
      usePlusToggle: () => (on: boolean) => chat.searching || !on,
    },
    "@/components/ui/dropdown-menu": {},
    "@/features/characters/chat/character-chat-context": { useCharacterChat: () => chat.scene ?? null },
    "@/i18n": { useT: () => (key: string) => key },
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
    "../external-providers": { parseExternalModelId },
    "../stores/chat-runtime-store": {
      useChatRuntimeStore: Object.assign((pick: (state: typeof runtime) => unknown) => pick(runtime), {
        getState: () => runtime,
      }),
    },
    "../stores/external-providers-store": {
      useExternalProvidersStore: (pick: (state: { providers: [] }) => unknown) => pick({ providers: [] }),
    },
    "../utils/refresh-context-usage": {
      refreshContextUsage: async () => {
        seen.recounts += 1;
      },
    },
    "./live-replies": { liveRepliesNote },
    "./live-replies-state": {
      useLiveRepliesState: (model: string, _version: unknown, _threadId: unknown, ask: boolean) => {
        if (!ask) return null;
        seen.asked.push(model);
        return chat.state ?? "ready";
      },
    },
  });
  return {
    seen,
    item: parts.LiveRepliesMenuItem().props,
    pill: (compare = false) => parts.LiveRepliesPill({ glyph: (icon) => icon, compare }).props,
  };
}

test("the + menu item switches live replies, a search pick only on, and the pill switches them off", () => {
  for (const [enabled, searching, next] of [
    [false, false, true],
    [true, false, false],
    [true, true, true],
  ]) {
    const { item, seen } = composerToggle({ enabled, searching });
    (item.onSelect as () => void)();
    assert.deepEqual(seen.switched, [next]);
    assert.equal(seen.recounts, 1, "the guide is a part of the counted prompt");
  }
  const { pill, seen } = composerToggle({ enabled: true });
  (pill().onClick as () => void)();
  assert.deepEqual([seen.switched, seen.recounts], [[false], 1]);
});

test("a chat with characters can't use the switch, and a chat with an assistant can", () => {
  const roleplay = composerToggle({ enabled: true, scene: { soloAssistant: null } });
  assert.deepEqual([roleplay.item.disabled, roleplay.pill().disabled, roleplay.pill()["data-active"]], [true, true, "false"]);
  const assistant = composerToggle({ enabled: true, scene: { soloAssistant: {} } });
  assert.deepEqual([assistant.item.disabled, assistant.pill().disabled, assistant.pill()["data-active"]], [false, false, "true"]);
});

test("the pill turns grey and says why when the model can't use live replies here", () => {
  const look = (chat: Partial<Parameters<typeof composerToggle>[0]>, compare?: boolean) => {
    const { pill, seen } = composerToggle({ enabled: true, ...chat });
    const { title, "data-active": active } = pill(compare);
    return [title, active, seen.asked.length];
  };
  assert.deepEqual(look({ state: "ready" }), [undefined, "true", 1]);
  assert.deepEqual(look({ state: "needs_prompt" }), ["liveReplies.needsPrompt", "false", 1]);
  assert.deepEqual(look({ state: "unsupported" }), ["liveReplies.unsupported", "false", 1]);
  // With a prompt there is nothing to ask. A model that is still loading can't answer yet.
  assert.deepEqual(look({ state: "needs_prompt", systemPrompt: "Be terse." }), [undefined, "true", 0]);
  assert.deepEqual(look({ state: "needs_prompt", scene: { soloAssistant: {} } }), [undefined, "true", 0]);
  assert.deepEqual(look({ state: "needs_prompt", modelLoading: true }), [undefined, "true", 0]);
  // Compare has a model in each pane.
  assert.deepEqual(look({ state: "needs_prompt" }, true), [undefined, "true", 0]);
});

test("both composers offer the switch in the + menu and show its pill", () => {
  for (const [file, pill] of [
    ["components/assistant-ui/thread.tsx", "<LiveRepliesPill glyph="],
    ["features/chat/shared-composer.tsx", "<LiveRepliesPill compare={true} glyph="],
  ]) {
    const source = readSrc(file);
    assert.ok(source.includes("liveReplies: <LiveRepliesMenuItem />,"), file);
    assert.ok(source.includes(pill), file);
  }
});
