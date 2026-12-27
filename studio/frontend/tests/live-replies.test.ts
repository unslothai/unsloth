// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as liveReplies from "../src/features/chat/live/live-replies.ts";
import {
  type LiveMark,
  type LiveRepliesState,
  liveMarkOf,
  liveRepliesForRun,
  liveRequestFieldsFor,
} from "../src/features/chat/live/live-replies.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";
import { loadWithStubs, type StubElement, stubJsxRuntime } from "./helpers/module-stubs.ts";

registerStoreStubResolver();
installLocalStorageFake();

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
  assert.match(
    adapter,
    /deepResearchArmed:\s*runtimeState\.deepResearchEnabled &&\s*runtimeState\.supportsTools &&\s*!\(threadId && useResearchRunStore\.getState\(\)\.claimedThreadIds\[threadId\]\),/,
  );
});

function menuRow({ enabled = false, prompt = "", state = null as LiveRepliesState | null } = {}) {
  let asked = false;
  const store = { liveRepliesEnabled: enabled, params: { checkpoint: "m", systemPrompt: prompt }, externalContextWindows: {} };
  const { LiveRepliesMenuItem } = loadWithStubs<{ LiveRepliesMenuItem: (props: object) => StubElement }>(
    new URL("../src/features/chat/live/composer-toggle.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      "@/components/assistant-ui/plus-menu-parts": {
        PLUS_ITEM_DESCRIPTIONS: { liveReplies: "What it does" },
        plusOffText: () => "Turn it off",
        usePlusToggle: () => (on: boolean) => !on,
      },
      "@/components/ui/dropdown-menu": {},
      "@/features/characters/chat/character-chat-context": { useCharacterChat: () => null },
      "@/i18n": { useT: () => (key: string) => key },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "../external-providers": { parseExternalModelId: () => null },
      "../stores/chat-runtime-store": { useChatRuntimeStore: (read: (s: typeof store) => unknown) => read(store) },
      "../stores/external-providers-store": {
        useExternalProvidersStore: (read: (s: object) => unknown) => read({ providers: [] }),
      },
      "../utils/refresh-context-usage": {},
      "./live-replies": liveReplies,
      "./live-replies-state": {
        useLiveRepliesState: (...args: unknown[]) => {
          asked = args[3] === true;
          return asked ? state : null;
        },
      },
    },
  );
  const { props } = LiveRepliesMenuItem({});
  const [, text] = props.children as StubElement[];
  return { asked, disabled: props.disabled, lit: props.className !== undefined, says: text.props.description };
}

test("a model that can't show live replies closes the menu row, whether they are on or off", () => {
  for (const enabled of [false, true]) {
    for (const [state, prompt, says] of [
      ["needs_prompt", "", "Needs a system prompt"],
      ["unsupported", "", "Needs a model that takes a system prompt"],
      ["needs_context", "", "Needs a larger context length"],
      ["needs_context", "Be brief.", "Needs a larger context length"],
    ] as const) {
      assert.deepEqual(menuRow({ enabled, prompt, state }), { asked: true, disabled: true, lit: false, says });
    }
    for (const [state, prompt] of [[null, ""], ["ready", ""], ["needs_prompt", "Be brief."]] as const) {
      const says = enabled ? "Turn it off" : "What it does";
      assert.deepEqual(menuRow({ enabled, prompt, state }), { asked: true, disabled: false, lit: enabled, says });
    }
  }
});

test("the chat stops following only for code that opens in a finished reply", () => {
  let detached = 0;
  const codeView = (running: boolean) =>
    loadWithStubs<{ useCodeView: () => { setShowCode: (code: boolean) => void } }>(
      new URL("../src/features/chat/live/live-actions.tsx", import.meta.url),
      {
        "react/jsx-runtime": {},
        react: {
          useRef: () => ({ current: null }),
          useState: (value: unknown) => [value, () => undefined],
          useCallback: () => () => undefined,
        },
        "@/components/assistant-ui/use-intent-aware-autoscroll": {
          useDetachThreadFromBottom: () => () => {
            detached += 1;
          },
        },
        "@/components/ui/dropdown-menu": {},
        "@/i18n": {},
        "@/lib/copy-icon": {},
        "@/lib/copy-to-clipboard": {},
        "@/lib/expand-icons": {},
        "@/lib/native-files": {},
        "@/lib/toast": {},
        "@hugeicons/core-free-icons": {},
        "@hugeicons/react": {},
        "./live-expand": {},
        "./live-reply": { useLiveReply: () => ({ running }) },
      },
    ).useCodeView();
  codeView(true).setShowCode(true);
  codeView(true).setShowCode(false);
  codeView(false).setShowCode(false);
  assert.equal(detached, 0);
  codeView(false).setShowCode(true);
  assert.equal(detached, 1);
});
