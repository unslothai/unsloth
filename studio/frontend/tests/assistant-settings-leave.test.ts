// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { createMemoryHistory } from "@tanstack/react-router";

import { cleanAssistant } from "../src/features/characters/draft.ts";
import { createNavigationNonce } from "../src/lib/navigation-nonce.ts";
import { jsxRuntime, open, type Props, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const SAVED = { id: "t", name: "Teacher", model: null, assistant: { emoji: "", starters: [], webSearch: true } };
let page: ReturnType<typeof openPage>;

function openPage() {
  const router: Props = { guard: null, status: "idle", said: [] };
  const saves: { patch: Props; finish: () => void; fail: () => void }[] = [];
  const store = zustandCreate((set) => ({
    characters: {} as Record<string, Props>,
    upsert: (character: Props) =>
      set((state: Props) => ({ characters: { ...state.characters, [character.id]: character } })),
  }));
  const names = new Proxy({}, { get: (_target, name) => name });
  const known: Props = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useT: () => (key: string) => key },
    "@/components/app-readiness": { useAppShellReadySignal: () => undefined },
    "@/lib/toast": { toast: { success: () => undefined, error: () => undefined } },
    "@tanstack/react-router": {
      Link: "Link",
      useBlocker: (guard: Props) => {
        router.guard = guard;
        return {
          status: router.status,
          reset: () => router.said.push("stay"),
          proceed: () => router.said.push("leave"),
        };
      },
    },
    "../api": {
      getCharacter: async () => SAVED,
      isNotFound: () => false,
      updateCharacter: (_id: string, patch: Props) =>
        new Promise((resolve, reject) => {
          saves.push({ patch, finish: () => resolve({ ...SAVED, ...patch }), fail: () => reject(new Error("offline")) });
        }),
    },
    "../components/editor/assistant-defaults-editor": {
      AssistantToolSettings: "Tools",
      AssistantContextSettings: "Context",
      AssistantSamplingSettings: "Sampling",
      AssistantSettingsLayout: { Provider: "Provider" },
      ThinkingPicker: "Thinking",
      ASSISTANT_ROW_ICON: "",
    },
    "../draft": { cleanAssistant },
    "../speaker-model": { preferredModelOf: () => undefined, speakerModelOf: () => null },
    "../store": { useCharactersStore: store },
  };
  const stubs = new Proxy(known, { has: () => true, get: (_target, path: string) => known[path] ?? names });
  const { AssistantSettingsPage } = loadWithStubs<Props>(
    new URL("../src/features/characters/pages/assistant-settings-page.tsx", import.meta.url),
    stubs,
  );
  const view = open(AssistantSettingsPage, () => ({ characterId: "t" }));
  const tools = () => view.find("Tools")[0].props;
  return {
    ...view, router, saves, store,
    shown: () => tools().assistant,
    change: async (patch: Props) => {
      tools().onChange({ ...tools().assistant, ...patch });
      await view.settle();
    },
    elsewhere: async (characters: Record<string, Props>) => {
      store.setState({ characters });
      await view.settle();
    },
    asks: () => ({
      leaving: Boolean(router.guard?.shouldBlockFn()),
      reloading: Boolean(router.guard?.enableBeforeUnload()),
    }),
  };
}

const YES = { leaving: true, reloading: true };
const NO = { leaving: false, reloading: false };

beforeEach(async () => {
  page = openPage();
  await page.settle();
  assert.equal(page.shown().webSearch, true);
});

test("leaving with a changed setting asks, until the change is saved, cancelled or put back", async () => {
  assert.deepEqual(page.asks(), NO);
  await page.change({ webSearch: false });
  assert.deepEqual(page.asks(), YES);
  await page.change({ webSearch: true });
  assert.deepEqual(page.asks(), NO);
  await page.change({ replyLanguage: "French" });
  assert.deepEqual(page.asks(), YES);
  await page.click("common.cancel");
  assert.deepEqual(page.asks(), NO);
  await page.change({ replyLanguage: "French" });
  await page.click("common.save");
  page.saves[0].finish();
  await page.settle();
  assert.deepEqual(page.asks(), NO);
});

test("the question is the Edit page's, and its answers stay or leave", async () => {
  const question = () => page.find("ConfirmDestructiveDialog")[0]?.props;
  assert.equal(question()?.open, false);
  page.router.status = "blocked";
  await page.settle();
  assert.equal(question().open, true);
  assert.equal(question().title, "characters.editor.unsavedTitle");
  question().onOpenChange(false);
  question().onConfirm();
  assert.deepEqual(page.router.said, ["stay", "leave"]);
});

test("leaving while the save runs does not ask, unless something was changed after it", async () => {
  await page.change({ webSearch: false });
  await page.click("common.save");
  assert.deepEqual(page.asks(), { leaving: false, reloading: true });
  await page.change({ replyLanguage: "French" });
  assert.deepEqual(page.asks(), YES);

  page.saves[0].finish();
  await page.settle();
  assert.equal(page.saves[0].patch.assistant.replyLanguage, undefined);
  assert.equal(page.shown().replyLanguage, "French", "a change made while saving is not dropped by it");
  assert.deepEqual(page.asks(), YES);
});

test("while the save runs, only values it did not send are asked about", async () => {
  await page.change({ webSearch: false });
  await page.click("common.save");
  await page.change({ webSearch: true });
  assert.deepEqual(page.asks(), YES, "the value from before the save is a newer edit");
  await page.change({ webSearch: false });
  assert.deepEqual(page.asks(), { leaving: false, reloading: true }, "changed back to what is being saved");
  await page.change({ webSearch: true });
  page.saves[0].finish();
  await page.settle();
  assert.equal(page.shown().webSearch, true);
  assert.deepEqual(page.asks(), YES);
});

test("New chat with a default assistant creates its chat only once the page may be left", async () => {
  const globals = globalThis as Props;
  const before = { document: globals.document, window: globals.window };
  globals.document = {};
  globals.window = {
    localStorage: { getItem: () => JSON.stringify({ state: { defaultAssistantId: "t" } }) },
    addEventListener: () => undefined,
  };
  try {
    const history = createMemoryHistory({ initialEntries: ["/characters/t/settings?tab=1"] });
    let answer!: (blocked: boolean) => void;
    const unblock = history.block({ blockerFn: () => new Promise((resolve) => (answer = resolve)) });
    let created = 0;
    const opened: string[] = [];
    const { newChatAsDefaultAssistant } = loadWithStubs<Props>(new URL("../src/lib/default-assistant.ts", import.meta.url), {
      "@/i18n": { translate: (key: string) => key },
      "@/lib/toast": { toast: { error: () => undefined } },
      "@/lib/navigation-nonce": { createNavigationNonce },
      "@/features/characters/actions": { startCharacterChat: async () => `chat-${++created}` },
    });
    const newChat = () => newChatAsDefaultAssistant(history, (id: string) => opened.push(id), () => opened.push("plain"));
    const settle = () => new Promise((resolve) => setTimeout(resolve, 5));

    assert.equal(newChat(), true);
    await settle();
    assert.equal(created, 0);
    answer(true);
    await settle();
    assert.equal(created, 0, "Keep editing leaves no chat behind");

    newChat();
    await settle();
    answer(false);
    await settle();
    assert.deepEqual([created, opened], [1, ["chat-1"]]);
    assert.equal(history.location.href, "/characters/t/settings?tab=1");
    assert.equal(history.length, 1);

    unblock();
    newChat();
    await settle();
    assert.deepEqual(opened, ["chat-1", "chat-2"]);
  } finally {
    Object.assign(globals, before);
  }
});

test("a save that failed leaves something to ask about", async () => {
  await page.change({ webSearch: false });
  await page.click("common.save");
  page.saves[0].fail();
  await page.settle();
  assert.equal(page.shown().webSearch, false);
  assert.deepEqual(page.asks(), YES);
});

for (const [what, before] of Object.entries({
  "nobody changed": async () => {},
  "was cancelled": async () => {
    await page.change({ webSearch: false });
    await page.click("common.cancel");
  },
  "was saved": async () => {
    await page.change({ webSearch: false });
    await page.click("common.save");
    page.saves[0].finish();
    await page.settle();
  },
})) {
  test(`a page that ${what} does not ask about a change made elsewhere`, async () => {
    await before();
    await page.elsewhere({ t: { ...SAVED, assistant: { ...SAVED.assistant, replyLanguage: "French" } } });
    assert.deepEqual(page.asks(), NO);
  });
}

test("an assistant deleted elsewhere does not lock the page, which has no question to show", async () => {
  await page.change({ webSearch: false });
  await page.elsewhere({});
  assert.deepEqual(page.asks(), NO);
});
