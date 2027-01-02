// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { mockElapsedTime } from "./helpers/mock-timer-drain.ts";

register("./helpers/tauri-webview-resolver.mjs", import.meta.url);
register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { store, fireWindowEvent } = installLocalStorageFake();
const attrs = new Map<string, string>();
Object.assign(globalThis.document, {
  documentElement: {
    style: {},
    getAttribute: (name: string) => attrs.get(name) ?? null,
    setAttribute: (name: string, value: string) => attrs.set(name, value),
    removeAttribute: (name: string) => attrs.delete(name),
  },
});

const empty = {
  saved: false,
  updatedAt: null,
  interfaceScale: null,
  browser: null,
  chat: null,
  plusMenu: null,
  material: null,
  timeFormat: null,
  spellcheck: null,
  translate: null,
  globalSystemPrompt: null,
  characters: null,
};
let account: Record<string, unknown> = empty;
const puts: Record<string, unknown>[] = [];
globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
  if (init?.method === "PUT") puts.push(JSON.parse(String(init.body)));
  return new Response(JSON.stringify(account), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}) as typeof fetch;

const { startClientPreferencesSync } = await import(
  "../src/features/settings/hooks/use-device-settings-sync.ts"
);
const { useBrowserPrefsStore } = await import("../src/features/browser/prefs-store.ts");
const { useChatPreferencesStore } = await import(
  "../src/features/chat/stores/chat-preferences-store.ts"
);
const { PLUS_MENU_LAYOUT, PLUS_MENU_ORDER, usePlusMenuPrefsStore } = await import(
  "../src/features/chat/stores/plus-menu-prefs-store.ts"
);
const { GLOBAL_SYSTEM_PROMPT_KEY, useGlobalSystemPromptStore } = await import(
  "../src/features/chat/stores/global-system-prompt-store.ts"
);
const { useCharacterPreferences } = await import(
  "../src/features/characters/preferences-store.ts"
);
const { useMaterialStore } = await import(
  "../src/features/chat-background/material.ts"
);
const { getTimeFormat, setTimeFormat, TIME_FORMAT_STORAGE_KEY, watchTimeFormat } =
  await import("../src/lib/time-format.ts");
const { getSpellCheck, setSpellCheck, SPELLCHECK_STORAGE_KEY, watchSpellCheck } =
  await import("../src/lib/spellcheck.ts");
const { useInterfaceScaleStore } = await import(
  "../src/features/settings/stores/interface-scale-store.ts"
);
const { BROWSER_ACCOUNT_KEY } = await import("../src/lib/account-transition.ts");
const { forcePending, markPending, readPending, writePending } = await import(
  "../src/features/settings/lib/client-prefs-pending.ts"
);

const elapse = mockElapsedTime();
const settle = () => elapse(1600);

function freshBrowser() {
  store.clear();
  puts.length = 0;
  useBrowserPrefsStore.setState(useBrowserPrefsStore.getInitialState());
  useChatPreferencesStore.setState(useChatPreferencesStore.getInitialState());
  usePlusMenuPrefsStore.setState(usePlusMenuPrefsStore.getInitialState());
  useMaterialStore.setState(useMaterialStore.getInitialState());
  useGlobalSystemPromptStore.setState(useGlobalSystemPromptStore.getInitialState());
  useCharacterPreferences.setState(useCharacterPreferences.getInitialState());
  setTimeFormat("system");
  store.clear();
}

test("a fresh browser takes the account's preferences and sends no defaults back", async () => {
  freshBrowser();
  account = {
    ...empty,
    saved: true,
    chat: { sendShortcut: "mod-enter", showReplyTimes: true, toolVisibility: "expanded" },
    plusMenu: {
      pins: { mcp: true },
      order: [...PLUS_MENU_ORDER].reverse(),
      pinnedPromptIds: ["p1"],
    },
    timeFormat: "24h",
    spellcheck: false,
  };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  const chat = useChatPreferencesStore.getState();
  assert.equal(chat.sendShortcut, "mod-enter");
  assert.equal(chat.showReplyTimes, true);
  assert.equal(chat.toolVisibility, "expanded");
  assert.equal(chat.confirmDeleteChats, true);
  const menu = usePlusMenuPrefsStore.getState();
  assert.equal(menu.pins.mcp, true);
  assert.equal(menu.pins.deepResearch, true);
  assert.deepEqual(menu.order, [...PLUS_MENU_ORDER].reverse());
  assert.deepEqual(menu.pinnedPromptIds, ["p1"]);
  assert.equal(getTimeFormat(), "24h");
  assert.equal(getSpellCheck(), false);
  assert.deepEqual(puts, []);
});

test("an edit sends only its own section, without this browser's local-only fields", async () => {
  freshBrowser();
  account = { ...empty, saved: true, timeFormat: "24h" };
  const stop = startClientPreferencesSync();
  await settle();
  useChatPreferencesStore.getState().setShowReplyTimes(true);
  useChatPreferencesStore.getState().setNotifyWhenReplyFinishes(true);
  await settle();
  stop();
  assert.equal(puts.length, 1);
  assert.deepEqual(Object.keys(puts[0]), ["chat"]);
  const chat = puts[0].chat as Record<string, unknown>;
  assert.equal(chat.showReplyTimes, true);
  assert.equal("notifyWhenReplyFinishes" in chat, false);
  assert.equal("filesPanelCollapsed" in chat, false);
});

test("the browser split stays on this device while other browser preferences sync", async () => {
  freshBrowser();
  useBrowserPrefsStore.setState({ chatSide: "right", dockWidth: 42 });
  account = { ...empty, saved: true, browser: { searchEngine: "brave", chatSide: "left", dockWidth: 60 } };
  const stop = startClientPreferencesSync();
  await settle();
  const { chatSide, dockWidth, searchEngine, setDockWidth, setSearchEngine } = useBrowserPrefsStore.getState();
  assert.deepEqual({ chatSide, dockWidth, searchEngine }, { chatSide: "right", dockWidth: 42, searchEngine: "brave" });
  setDockWidth(48);
  await settle();
  assert.equal(puts.length, 0);
  setSearchEngine("bing");
  await settle();
  stop();
  assert.equal(puts.length, 1);
  const browser = puts[0].browser as Record<string, unknown>;
  assert.equal(browser.searchEngine, "bing");
  assert.equal("chatSide" in browser, false);
  assert.equal("dockWidth" in browser, false);
});

test("window material follows the account, keeping this window's native and route state", async () => {
  freshBrowser();
  useMaterialStore.setState({ nativeFailed: true, here: false });
  account = {
    ...empty,
    saved: true,
    material: { material: "frosted", style: "frosted", strength: { light: 70, dark: 5 }, lens: "bogus" },
  };
  const stop = startClientPreferencesSync();
  await settle();
  const applied = useMaterialStore.getState();
  assert.equal(applied.material, "frosted");
  assert.deepEqual(applied.strength, { light: 70, dark: 5 });
  assert.equal(applied.lens, "off");
  assert.equal(applied.nativeFailed, true);
  assert.equal(applied.here, false);
  assert.equal(puts.length, 0);
  useMaterialStore.setState({ here: true });
  useMaterialStore.getState().setStrength(30, "dark");
  await settle();
  stop();
  assert.equal(puts.length, 1);
  assert.deepEqual(Object.keys(puts[0]), ["material"]);
  assert.deepEqual(puts[0].material, { strength: { light: 70, dark: 30 } });
});

test("turning Glass on before the account loads keeps material and style together", async () => {
  freshBrowser();
  account = { ...empty, saved: true, material: { material: "frosted", style: "frosted" } };
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => (release = resolve));
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT") await gate;
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  useMaterialStore.getState().setEnabled(true);
  release();
  await settle();
  stop();
  globalThis.fetch = realFetch;
  const { material, style } = useMaterialStore.getState();
  assert.deepEqual({ material, style }, { material: "liquid-3d", style: "liquid-3d" });
  assert.deepEqual(puts, [{ material: { material: "liquid-3d", style: "liquid-3d" } }]);
});

test("turning Glass on sends its style with it, so another device's newer style cannot split them", async () => {
  freshBrowser();
  account = { ...empty, saved: true, material: { material: "solid", style: "liquid-3d" } };
  const stop = startClientPreferencesSync();
  await settle();
  useMaterialStore.getState().setEnabled(true);
  await settle();
  useMaterialStore.getState().setEnabled(false);
  await settle();
  stop();
  assert.deepEqual(puts, [
    { material: { material: "liquid-3d", style: "liquid-3d" } },
    { material: { material: "solid" } },
  ]);
});

test("an account menu saved on the old default layout moves to the new one and syncs it back", async () => {
  freshBrowser();
  const v1Order = ["deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters"];
  const v1Pins = { deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true,
    memory: false, projects: false, enhancePrompt: false, savedPrompts: false, compareChat: false, exportChat: false, characters: false };
  account = { ...empty, saved: true, plusMenu: { pins: v1Pins, order: v1Order } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  const state = usePlusMenuPrefsStore.getState();
  assert.ok(Object.values(state.pins).every(Boolean));
  assert.deepEqual(state.order, [...PLUS_MENU_ORDER]);
  const sent = puts.find((put) => (put.plusMenu as { layout?: number } | undefined)?.layout === PLUS_MENU_LAYOUT);
  assert.ok(sent, "the upgraded layout is sent to the account");
});

test("plus menu items hidden here stay hidden after a reload, here and in a new browser", async () => {
  for (const record of [null, { order: [...PLUS_MENU_ORDER].reverse() }]) {
    for (const newBrowser of [false, true]) {
      freshBrowser();
      account = { ...empty, saved: true, plusMenu: record };
      let stop = startClientPreferencesSync();
      await settle();
      usePlusMenuPrefsStore.getState().togglePin("mcp");
      usePlusMenuPrefsStore.getState().setPin("exportChat", false);
      await settle();
      stop();
      for (const put of puts) {
        account = { ...account, plusMenu: { ...(account.plusMenu as object), ...(put.plusMenu as object) } };
      }
      if (newBrowser) freshBrowser();
      stop = startClientPreferencesSync();
      await settle();
      stop();
      const { pins } = usePlusMenuPrefsStore.getState();
      assert.equal(pins.mcp, false, `record ${JSON.stringify(record)}, new browser ${newBrowser}`);
      assert.equal(pins.exportChat, false);
      assert.equal(pins.memory, true);
    }
  }
});

test("an account menu from before the layout stamp with hidden items still moves to the new layout", async () => {
  freshBrowser();
  const defaults = usePlusMenuPrefsStore.getInitialState();
  account = { ...empty, saved: true, plusMenu: { pins: { ...defaults.pins, computerUse: false } } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.ok(Object.values(usePlusMenuPrefsStore.getState().pins).every(Boolean));
  assert.ok(puts.some((put) => (put.plusMenu as { layout?: number } | undefined)?.layout === PLUS_MENU_LAYOUT));
});

test("resetting the plus menu sends default pins and order even if one already matched here", async () => {
  freshBrowser();
  account = {
    ...empty,
    saved: true,
    plusMenu: { order: [...PLUS_MENU_ORDER].reverse(), pinnedPromptIds: ["p1"] },
  };
  const stop = startClientPreferencesSync();
  await settle();
  usePlusMenuPrefsStore.getState().resetMenu();
  await settle();
  usePlusMenuPrefsStore.getState().togglePin("computerUse");
  await settle();
  stop();
  const defaults = usePlusMenuPrefsStore.getInitialState();
  assert.deepEqual(puts[0], {
    plusMenu: { pins: defaults.pins, order: [...PLUS_MENU_ORDER], headingLabels: {}, showDescriptions: true, widthPercent: 100, layout: PLUS_MENU_LAYOUT },
  });
  assert.deepEqual(puts[1], { plusMenu: { pins: { ...defaults.pins, computerUse: false }, layout: PLUS_MENU_LAYOUT } });
  assert.deepEqual(usePlusMenuPrefsStore.getState().pinnedPromptIds, ["p1"]);
});

test("a window still loading keeps fields another window just reset, even ones it already matched", async () => {
  freshBrowser();
  const reversed = [...PLUS_MENU_ORDER].reverse();
  usePlusMenuPrefsStore.setState({ order: reversed });
  const defaults = usePlusMenuPrefsStore.getInitialState();
  account = { ...empty, saved: true, layout: undefined, plusMenu: { pins: { ...defaults.pins, computerUse: false }, order: reversed, layout: PLUS_MENU_LAYOUT } };
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => (release = resolve));
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT") await gate;
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  markPending(["plusMenu"], ["pins", "order"]);
  usePlusMenuPrefsStore.setState({ order: [...PLUS_MENU_ORDER] });
  release();
  await settle();
  stop();
  globalThis.fetch = realFetch;
  assert.equal(usePlusMenuPrefsStore.getState().pins.computerUse, true);
  assert.deepEqual(puts, [{ plusMenu: { order: [...PLUS_MENU_ORDER], layout: PLUS_MENU_LAYOUT } }]);
});

test("sending some of a section's fields leaves another window's unsent fields marked", async () => {
  freshBrowser();
  usePlusMenuPrefsStore.setState({ order: [...PLUS_MENU_ORDER].reverse() });
  account = { ...empty, saved: true, plusMenu: { order: [...PLUS_MENU_ORDER].reverse() } };
  const stop = startClientPreferencesSync();
  await settle();
  markPending(["plusMenu"], ["pins", "order"]);
  usePlusMenuPrefsStore.setState({ order: [...PLUS_MENU_ORDER] });
  await settle();
  stop();
  assert.deepEqual(puts, [{ plusMenu: { order: [...PLUS_MENU_ORDER], layout: PLUS_MENU_LAYOUT } }]);
  assert.deepEqual(readPending().plusMenu, ["pins"]);
});

test("resetting a plus menu that already matched here still sends default pins and order", async () => {
  freshBrowser();
  account = { ...empty, saved: true };
  const stop = startClientPreferencesSync();
  await settle();
  usePlusMenuPrefsStore.getState().resetMenu();
  await settle();
  stop();
  const defaults = usePlusMenuPrefsStore.getInitialState();
  assert.deepEqual(puts, [
    { plusMenu: { pins: defaults.pins, order: [...PLUS_MENU_ORDER], headingLabels: {}, showDescriptions: true, widthPercent: 100, layout: PLUS_MENU_LAYOUT } },
  ]);
});

test("applying a theme sends every Glass field it sets, even ones that already matched here", async () => {
  freshBrowser();
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const pending = await import("../src/features/settings/lib/client-prefs-pending.ts");
  const snapshot = loadWithStubs<
    typeof import("../src/features/settings/appearance-theme/snapshot.ts")
  >(new URL("../src/features/settings/appearance-theme/snapshot.ts", import.meta.url), {
    "@/features/chat-background": { useMaterialStore },
    "@/lib/base64-bytes": {},
    "@/lib/image-fit": {},
    "@/lib/native-files": {},
    "../../holiday/holiday-store.ts": { pickHolidayTheme: () => undefined },
    "../lib/color-themes.ts": { isHolidayThemeId: () => false },
    "../lib/client-prefs-pending.ts": pending,
    "../stores/appearance-custom-store.ts": {
      useAppearanceCustomStore: { getState: () => ({ replaceAll: () => undefined }) },
    },
    "../stores/theme-store.ts": { setPalette: () => undefined },
    "./theme-file.ts": {},
  });
  account = { ...empty, saved: true, material: { material: "solid", style: "liquid-3d" } };
  const stop = startClientPreferencesSync();
  await settle();
  const { material, style, lens, menus, scope } = useMaterialStore.getState();
  const glass = { material, style, strength: { light: 20, dark: 80 }, lens, menus, scope };
  snapshot.applyAppearanceSnapshot({
    palette: "default",
    customization: {},
    glass,
  } as unknown as Parameters<typeof snapshot.applyAppearanceSnapshot>[0]);
  await settle();
  stop();
  assert.deepEqual(puts, [{ material: glass }]);
});

test("resetting the scale and composer position sends both, even if they already matched here", async () => {
  freshBrowser();
  useInterfaceScaleStore.getState().reset();
  store.clear();
  const { newChatComposerPosition } = useChatPreferencesStore.getState();
  account = {
    ...empty,
    saved: true,
    interfaceScale: 100,
    chat: { newChatComposerPosition },
  };
  const stop = startClientPreferencesSync();
  await settle();
  puts.length = 0;
  // Another device changes both here; this window never hears of it.
  forcePending("scale", ["scale"], useInterfaceScaleStore.getState().reset);
  forcePending("chat", ["newChatComposerPosition"], () =>
    useChatPreferencesStore
      .getState()
      .setNewChatComposerPosition(newChatComposerPosition),
  );
  await settle();
  stop();
  assert.deepEqual(puts, [
    { interfaceScale: 100, chat: { newChatComposerPosition } },
  ]);
});

test("choices made here before the account had any are uploaded once", async () => {
  freshBrowser();
  setTimeFormat("12h");
  account = empty;
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.deepEqual(puts, [{ timeFormat: "12h" }]);
});

test("an edit not yet sent wins over the account's copy and is sent after load", async () => {
  freshBrowser();
  useChatPreferencesStore.getState().setShowReplyTimes(true);
  markPending(["chat"], true);
  account = { ...empty, saved: true, chat: { showReplyTimes: false }, timeFormat: "24h" };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.equal(useChatPreferencesStore.getState().showReplyTimes, true);
  assert.equal(getTimeFormat(), "24h");
  assert.equal(puts.length, 1);
  assert.deepEqual(Object.keys(puts[0]), ["chat"]);
  assert.equal((puts[0].chat as Record<string, unknown>).showReplyTimes, true);
  assert.equal(readPending().chat, false);
});

test("the global system prompt is saved to the account and follows it to another browser", async () => {
  freshBrowser();
  account = { ...empty, saved: true };
  let stop = startClientPreferencesSync();
  await settle();
  useGlobalSystemPromptStore.getState().setGlobalSystemPrompt({
    systemPrompt: "Answer in British English.",
    systemVariables: "",
  });
  await settle();
  stop();
  assert.deepEqual(puts, [
    { globalSystemPrompt: { systemPrompt: "Answer in British English." } },
  ]);

  const saved = puts[0]?.globalSystemPrompt;
  freshBrowser();
  account = { ...empty, saved: true, globalSystemPrompt: saved };
  stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.equal(
    useGlobalSystemPromptStore.getState().systemPrompt,
    "Answer in British English.",
  );
  assert.deepEqual(puts, []);
});

test("only the example dialogue choice of the character settings follows the account", async () => {
  freshBrowser();
  account = { ...empty, saved: true };
  let stop = startClientPreferencesSync();
  await settle();
  useCharacterPreferences.getState().set({ exampleDialogue: "never", cardShape: "square" });
  await settle();
  stop();
  assert.deepEqual(puts, [{ characters: { exampleDialogue: "never" } }]);

  freshBrowser();
  account = { ...empty, saved: true, characters: { exampleDialogue: "never" } };
  stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.equal(useCharacterPreferences.getState().exampleDialogue, "never");
  assert.equal(useCharacterPreferences.getState().cardShape, "portrait");
  assert.deepEqual(puts, []);
});

test("a global system prompt saved before syncing is uploaded once", async () => {
  freshBrowser();
  useGlobalSystemPromptStore.getState().setGlobalSystemPrompt({
    systemPrompt: "Use metric units.",
    systemVariables: "",
  });
  account = empty;
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.deepEqual(puts, [
    { globalSystemPrompt: {}, baseGlobalSystemPrompt: { systemPrompt: "Use metric units.", systemVariables: "" } },
  ]);
});

test("an edit sends only the fields it changed, so an open device keeps another's newer choices", async () => {
  freshBrowser();
  account = { ...empty, saved: true, chat: { showReplyTimes: false, sendShortcut: "enter" } };
  const stop = startClientPreferencesSync();
  await settle();
  useChatPreferencesStore.getState().setSendShortcut("mod-enter");
  await settle();
  stop();
  assert.deepEqual(puts, [{ chat: { sendShortcut: "mod-enter" } }]);
});

test("a field edit not yet sent survives a reload as that field alone", async () => {
  freshBrowser();
  useChatPreferencesStore.getState().setSendShortcut("mod-enter");
  markPending(["chat"], ["sendShortcut"]);
  account = { ...empty, saved: true, chat: { showReplyTimes: true, sendShortcut: "enter" } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  const chat = useChatPreferencesStore.getState();
  assert.equal(chat.sendShortcut, "mod-enter");
  assert.equal(chat.showReplyTimes, true);
  assert.deepEqual(puts, [{ chat: { sendShortcut: "mod-enter" } }]);
  assert.equal(readPending().chat, false);
});

for (const migration of [false, true]) {
  test(`pending prompt intent survives reload (migration=${migration})`, async () => {
    freshBrowser();
    useGlobalSystemPromptStore.setState({ systemPrompt: "Local" });
    if (migration) {
      account = empty;
      const stop = startClientPreferencesSync();
      await elapse(100);
      stop();
    } else {
      markPending(["globalSystemPrompt"], ["systemPrompt"]);
    }
    account = { ...empty, globalSystemPrompt: { systemPrompt: "Remote" } };
    const stop = startClientPreferencesSync();
    await settle();
    stop();
    assert.deepEqual(puts[0].globalSystemPrompt, migration ? {} : { systemPrompt: "Local" });
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, migration ? "Remote" : "Local");
  });
}

test("resetting preferences clears both prompt fields on the account after reload", async () => {
  freshBrowser();
  markPending(["globalSystemPrompt"], true);
  account = { ...empty, globalSystemPrompt: { systemPrompt: "Old", systemVariables: "{}" } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.deepEqual(puts, [{ globalSystemPrompt: { systemPrompt: "", systemVariables: "" } }]);
  assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "");
});

test("resetting preferences still sends every chat field at its default", async () => {
  freshBrowser();
  markPending(["chat"], true);
  account = { ...empty, saved: true, chat: { showReplyTimes: true, sendShortcut: "mod-enter" } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.equal(puts.length, 1);
  const chat = puts[0].chat as Record<string, unknown>;
  const defaults = useChatPreferencesStore.getInitialState();
  assert.equal(chat.showReplyTimes, defaults.showReplyTimes);
  assert.equal(chat.sendShortcut, defaults.sendShortcut);
  assert.equal(chat.confirmDeleteChats, defaults.confirmDeleteChats);
});

test("pending edits sync after a temporary initial load failure", async () => {
  freshBrowser();
  setTimeFormat("12h");
  markPending(["timeFormat"], true);
  account = { ...empty, saved: true, timeFormat: "24h" };
  const realFetch = globalThis.fetch;
  let loads = 0;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT" && ++loads === 1) throw new TypeError("network unavailable");
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  try {
    await elapse(3000);
    assert.ok(loads >= 2);
    assert.deepEqual(puts, [{ timeFormat: "12h" }]);
    assert.equal(readPending().timeFormat, false);
  } finally {
    stop();
    globalThis.fetch = realFetch;
  }
});

test("an edit is held while the initial load fails", async () => {
  freshBrowser();
  account = { ...empty, saved: true, chat: { sendShortcut: "mod-enter" } };
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT") throw new TypeError("network unavailable");
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  try {
    await elapse(50);
    useChatPreferencesStore.getState().setShowReplyTimes(true);
    await settle();
    assert.deepEqual(puts, []);
    assert.deepEqual(readPending().chat, ["showReplyTimes"]);
  } finally {
    stop();
    globalThis.fetch = realFetch;
  }
});

test("after a failed load recovers, the account's settings apply and the edit is sent", async () => {
  freshBrowser();
  account = { ...empty, saved: true, chat: { sendShortcut: "mod-enter" } };
  const realFetch = globalThis.fetch;
  let loads = 0;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method !== "PUT" && ++loads === 1) throw new TypeError("network unavailable");
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  try {
    await elapse(50);
    useChatPreferencesStore.getState().setShowReplyTimes(true);
    await elapse(3000);
    assert.ok(loads >= 2);
    assert.equal(useChatPreferencesStore.getState().sendShortcut, "mod-enter");
    assert.equal(useChatPreferencesStore.getState().showReplyTimes, true);
    assert.deepEqual(puts, [{ chat: { showReplyTimes: true } }]);
    assert.equal(readPending().chat, false);
  } finally {
    stop();
    globalThis.fetch = realFetch;
  }
});

test("a scheduled load retry stops when the account changes", async () => {
  freshBrowser();
  store.set(BROWSER_ACCOUNT_KEY, "account:u1:alice");
  const realFetch = globalThis.fetch;
  let loads = 0;
  globalThis.fetch = (async () => {
    loads++;
    throw new TypeError("network unavailable");
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  try {
    await elapse(50);
    store.set(BROWSER_ACCOUNT_KEY, "account:u2:bob");
    await elapse(1300);
    assert.equal(loads, 1);
  } finally {
    stop();
    globalThis.fetch = realFetch;
  }
});

test("another tab switching accounts does not mark its cleanup as edits", async () => {
  freshBrowser();
  setTimeFormat("24h");
  setSpellCheck(false);
  account = { ...empty, saved: true, timeFormat: "24h", spellcheck: false };
  watchTimeFormat(window);
  watchSpellCheck(window);
  const stop = startClientPreferencesSync();
  await settle();
  store.delete(TIME_FORMAT_STORAGE_KEY);
  store.delete(SPELLCHECK_STORAGE_KEY);
  store.set(BROWSER_ACCOUNT_KEY, "account:u2:alice");
  fireWindowEvent("storage", { key: TIME_FORMAT_STORAGE_KEY, newValue: null });
  fireWindowEvent("storage", { key: SPELLCHECK_STORAGE_KEY, newValue: null });
  await settle();
  stop();
  assert.equal(readPending().timeFormat, false);
  assert.equal(readPending().spellcheck, false);
  assert.deepEqual(puts, []);
});

test("a same-account marker upgrade keeps syncing edits", async () => {
  freshBrowser();
  store.set(BROWSER_ACCOUNT_KEY, "alice");
  account = { ...empty, saved: true, timeFormat: "12h" };
  const stop = startClientPreferencesSync();
  await settle();
  store.set(BROWSER_ACCOUNT_KEY, "account:a1:alice");
  setTimeFormat("24h");
  await settle();
  stop();
  assert.deepEqual(puts, [{ timeFormat: "24h" }]);
});

test("a field the account record lacks keeps this browser's value", async () => {
  freshBrowser();
  useChatPreferencesStore.setState({ generationStatsUpdates: "realtime" });
  account = { ...empty, saved: true, chat: { sendShortcut: "mod-enter" } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  const chat = useChatPreferencesStore.getState();
  assert.equal(chat.sendShortcut, "mod-enter");
  assert.equal(chat.generationStatsUpdates, "realtime");
});

test("a choice the account record lacks is sent once, so other devices get it", async () => {
  freshBrowser();
  useChatPreferencesStore.setState({ generationStatsUpdates: "realtime" });
  account = { ...empty, saved: true, chat: { sendShortcut: "mod-enter" } };
  const stop = startClientPreferencesSync();
  await settle();
  useChatPreferencesStore.getState().setShowReplyTimes(true);
  await settle();
  stop();
  assert.deepEqual(puts, [
    { chat: { generationStatsUpdates: "realtime" } },
    { chat: { showReplyTimes: true } },
  ]);
});

test("a Glass style the account record lacks is sent with its material", async () => {
  freshBrowser();
  useMaterialStore.setState({ style: "frosted" });
  account = { ...empty, saved: true, material: { menus: false } };
  const stop = startClientPreferencesSync();
  await settle();
  stop();
  assert.deepEqual(puts, [{ material: { style: "frosted", material: "solid" } }]);
});

test("a load that lands after this tab switched accounts applies nothing", async () => {
  freshBrowser();
  store.set(BROWSER_ACCOUNT_KEY, "account:u1:alice");
  account = { ...empty, saved: true, chat: { sendShortcut: "mod-enter" }, timeFormat: "24h" };
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => (release = resolve));
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    await gate;
    return realFetch(input, init);
  }) as typeof fetch;
  const stop = startClientPreferencesSync();
  store.set(BROWSER_ACCOUNT_KEY, "account:u2:bob");
  release();
  await settle();
  stop();
  globalThis.fetch = realFetch;
  assert.equal(useChatPreferencesStore.getState().sendShortcut, "enter");
  assert.equal(getTimeFormat(), "system");
  assert.deepEqual(puts, []);
});

test("an edit still queued when this tab switches accounts is not sent as the next one", async () => {
  freshBrowser();
  store.set(BROWSER_ACCOUNT_KEY, "account:u1:alice");
  account = { ...empty, saved: true, timeFormat: "12h" };
  const stop = startClientPreferencesSync();
  await settle();
  setTimeFormat("24h");
  store.set(BROWSER_ACCOUNT_KEY, "account:u2:bob");
  await settle();
  stop();
  assert.deepEqual(puts, []);
});

test("the server accepts every window material, lens and scope this build can save", async () => {
  const { readFileSync } = await import("node:fs");
  const { MATERIALS, LENS_MODES, SCOPES } = await import(
    "../src/features/chat-background/model.ts"
  );
  const routes = readFileSync(
    new URL("../../backend/routes/settings.py", import.meta.url),
    "utf8",
  );
  const literal = (pattern: RegExp) =>
    [...(pattern.exec(routes)?.[1] ?? "").matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  const glass = literal(/_GlassMaterial = Literal\[([^\]]+)\]/);
  assert.deepEqual(["solid", ...glass].sort(), [...MATERIALS].sort());
  assert.deepEqual(literal(/lens: Optional\[Literal\[([^\]]+)\]\]/).sort(), [...LENS_MODES].sort());
  assert.deepEqual(literal(/scope: Optional\[Literal\[([^\]]+)\]\]/).sort(), [...SCOPES].sort());
});

test("a restored backup resets missing synced preferences and drops stale pending edits", async () => {
  for (const prompt of [null, { systemPrompt: "Before" }]) {
    freshBrowser();
    account = { ...empty, restoreId: "restored", globalSystemPrompt: prompt, chat: { showReplyTimes: true } };
    useGlobalSystemPromptStore.getState().setGlobalSystemPrompt({
      systemPrompt: "After",
      systemVariables: "stale",
    });
    useChatPreferencesStore.setState({ filesPanelCollapsed: true, followUpBehavior: "steer" });
    markPending(["globalSystemPrompt", "chat"], true);
    const stop = startClientPreferencesSync();
    await settle();
    const chat = useChatPreferencesStore.getState();
    assert.equal(chat.filesPanelCollapsed, true);
    assert.equal(chat.followUpBehavior, "queue");
    assert.equal(chat.showReplyTimes, true);
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, prompt?.systemPrompt ?? "");
    assert.equal(useGlobalSystemPromptStore.getState().systemVariables, "");
    assert.deepEqual(puts, []);
    stop();
    useChatPreferencesStore.setState({ showReplyTimes: false });
    markPending(["chat"], ["showReplyTimes"]);
    const again = startClientPreferencesSync();
    await settle();
    again();
    assert.deepEqual(puts, [{ chat: { showReplyTimes: false } }]);
  }
});

test("a reset before the first restore read finishes only applies to that backup", async () => {
  for (const resetRestoreId of ["earlier", "backup"]) {
    freshBrowser();
    account = { ...empty, restoreId: "backup", globalSystemPrompt: { systemPrompt: "Restored" } };
    writePending({ ...readPending(), globalSystemPrompt: true, resetAt: 1, resetRestoreId });
    const stop = startClientPreferencesSync();
    await settle();
    stop();
    const reset = resetRestoreId === "backup";
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, reset ? "" : "Restored");
    assert.deepEqual(puts, reset ? [{ globalSystemPrompt: { systemPrompt: "", systemVariables: "" } }] : []);
  }
});

test("a reset in another window during the first restore read survives its reload", async () => {
  freshBrowser();
  useGlobalSystemPromptStore.setState({ systemPrompt: "Local" });
  writePending({ ...readPending(), globalSystemPrompt: true, resetAt: 1 });
  account = { ...empty, restoreId: "backup", globalSystemPrompt: { systemPrompt: "Restored" } };
  const stop = startClientPreferencesSync();
  store.delete(GLOBAL_SYSTEM_PROMPT_KEY);
  writePending({ ...readPending(), globalSystemPrompt: true, resetAt: 2 });
  fireWindowEvent("storage", { key: GLOBAL_SYSTEM_PROMPT_KEY, newValue: null });
  await settle();
  stop();
  assert.equal(readPending().globalSystemPrompt, true);
  const reload = startClientPreferencesSync();
  await settle();
  reload();
  assert.deepEqual(puts, [{ globalSystemPrompt: { systemPrompt: "", systemVariables: "" } }]);
});

test("an edit made while restored preferences load survives the restore", async () => {
  freshBrowser();
  account = { ...empty, restoreId: "restored" };
  const stop = startClientPreferencesSync();
  useChatPreferencesStore.getState().setSendShortcut("mod-enter");
  await settle();
  stop();
  assert.deepEqual(puts, [{ chat: { sendShortcut: "mod-enter" } }]);
});

test("focusing Studio refreshes just the prompt without writing it back", async () => {
  freshBrowser();
  account = { ...empty, globalSystemPrompt: { systemPrompt: "Before" } };
  const stop = startClientPreferencesSync();
  await settle();
  account = {
    ...empty,
    globalSystemPrompt: { systemPrompt: "Elsewhere", systemVariables: "{}" },
    chat: { showReplyTimes: true },
  };
  fireWindowEvent("focus", {});
  await settle();
  assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "Elsewhere");
  assert.equal(useGlobalSystemPromptStore.getState().systemVariables, "{}");
  assert.equal(useChatPreferencesStore.getState().showReplyTimes, false);
  assert.deepEqual(puts, []);
  useChatPreferencesStore.getState().setShowReplyTimes(true);
  await settle();
  stop();
  assert.deepEqual(puts, [{ chat: { showReplyTimes: true } }]);
});

const original = { systemPrompt: "Before", systemVariables: "" };
const updated = { ...original, systemPrompt: "After" };

test("a refresh started during initialization wins even when it finishes last", async () => {
  freshBrowser();
  const { refreshGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  const realFetch = globalThis.fetch;
  const reads: ((response: Response) => void)[] = [];
  globalThis.fetch = () => new Promise((resolve) => reads.push(resolve));
  const stop = startClientPreferencesSync();
  try {
    const refreshing = refreshGlobalPrompt();
    reads[0](Response.json({ ...empty, globalSystemPrompt: original }));
    await settle();
    reads[1](Response.json({ ...empty, globalSystemPrompt: updated }));
    await refreshing;
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "After");
  } finally {
    globalThis.fetch = realFetch;
    stop();
  }
});

for (const conflict of [false, true]) {
  test(`migration keeps another device's prompt and fills missing variables (conflict=${conflict})`, async () => {
    freshBrowser();
    const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
    const local = { ...original, systemVariables: "{}" };
    useGlobalSystemPromptStore.setState(local);
    const realFetch = globalThis.fetch;
    let server: Partial<typeof original> | null = null;
    globalThis.fetch = async (_url, init) => {
      if (init?.method === "PUT") {
        const { globalSystemPrompt: patch, baseGlobalSystemPrompt: base } = JSON.parse(String(init.body));
        if (patch.systemPrompt === "Draft") return new Response(null, { status: 409 });
        server = { ...base, ...server, ...patch };
      }
      return Response.json({ ...empty, globalSystemPrompt: server });
    };
    const stop = startClientPreferencesSync();
    try {
      await elapse(100);
      server = { systemPrompt: "Elsewhere" };
      if (conflict) {
        const changed = await saveGlobalPrompt({ ...local, systemPrompt: "Draft" }, local);
        assert.equal(changed?.systemPrompt, "Elsewhere");
      }
      await settle();
      assert.deepEqual(server, { systemPrompt: "Elsewhere", systemVariables: "{}" });
      assert.equal(readPending().globalSystemPrompt, false);
    } finally {
      globalThis.fetch = realFetch;
      stop();
    }
  });
}

test("a late migration cannot acknowledge another window's pending reset", async () => {
  freshBrowser();
  useGlobalSystemPromptStore.setState(original);
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const reply = new Promise<void>((resolve) => (release = resolve));
  let migrating = false;
  globalThis.fetch = async (_url, init) => {
    if (init?.method !== "PUT") return Response.json(empty);
    migrating = true;
    await reply;
    return Response.json({ ...empty, globalSystemPrompt: original });
  };
  const stop = startClientPreferencesSync();
  try {
    await settle();
    assert.equal(migrating, true);
    store.delete(GLOBAL_SYSTEM_PROMPT_KEY);
    markPending(["globalSystemPrompt"], true);
    fireWindowEvent("storage", { key: GLOBAL_SYSTEM_PROMPT_KEY, newValue: null });
    await elapse(1);
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "");
    release();
    await settle();
    assert.equal(readPending().globalSystemPrompt, true);
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "");
  } finally {
    release();
    globalThis.fetch = realFetch;
    stop();
  }
});

test("a save in another window during a migration does not block later refreshes", async () => {
  freshBrowser();
  const { refreshGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  useGlobalSystemPromptStore.setState(original);
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const reply = new Promise<void>((resolve) => (release = resolve));
  let server: typeof original | null = null;
  globalThis.fetch = async (_url, init) => {
    if (init?.method === "PUT") {
      await reply;
      return Response.json({ ...empty, globalSystemPrompt: original });
    }
    return Response.json({ ...empty, globalSystemPrompt: server });
  };
  const stop = startClientPreferencesSync();
  try {
    await settle();
    store.set(GLOBAL_SYSTEM_PROMPT_KEY, JSON.stringify({ state: updated, version: 0 }));
    fireWindowEvent("storage", { key: GLOBAL_SYSTEM_PROMPT_KEY });
    await elapse(1);
    release();
    await settle();
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "After");
    assert.equal(readPending().globalSystemPrompt, false);
    server = { ...original, systemPrompt: "Later" };
    await refreshGlobalPrompt();
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "Later");
  } finally {
    release();
    globalThis.fetch = realFetch;
    stop();
  }
});

for (const other of ["reset", "reload"] as const) {
  test(`a prompt save respects another window's ${other} before the reply`, async () => {
    freshBrowser();
    const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
    useGlobalSystemPromptStore.setState(original);
    if (other === "reload") markPending(["globalSystemPrompt"], ["systemPrompt"], true);
    const realFetch = globalThis.fetch;
    globalThis.fetch = async (_url, init) => {
      if (init?.method === "PUT") {
        if (other === "reset") {
          // Its storage event has not arrived yet.
          store.delete(GLOBAL_SYSTEM_PROMPT_KEY);
          writePending({ ...readPending(), globalSystemPrompt: true, resetAt: 2 });
        } else {
          fireWindowEvent("storage", { key: GLOBAL_SYSTEM_PROMPT_KEY });
          await elapse(1);
        }
      }
      return Response.json({ ...empty, globalSystemPrompt: updated });
    };
    try {
      assert.equal(await saveGlobalPrompt({ systemPrompt: "After" }, original), null);
      assert.equal(store.has(GLOBAL_SYSTEM_PROMPT_KEY), other === "reload");
      assert.equal(readPending().globalSystemPrompt, other === "reset");
    } finally {
      globalThis.fetch = realFetch;
    }
  });
}

test("a queued prompt save does not acknowledge another window's newer reset", async () => {
  freshBrowser();
  const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  useGlobalSystemPromptStore.setState(original);
  account = { ...empty, globalSystemPrompt: updated };
  const saving = saveGlobalPrompt({ systemPrompt: "After" }, original);
  store.delete(GLOBAL_SYSTEM_PROMPT_KEY);
  writePending({ ...readPending(), globalSystemPrompt: true, resetAt: 2 });
  await saving;
  assert.deepEqual(puts, [{ globalSystemPrompt: { systemPrompt: "After" }, baseGlobalSystemPrompt: original }]);
  assert.equal(readPending().globalSystemPrompt, true);
  assert.equal(store.has(GLOBAL_SYSTEM_PROMPT_KEY), false);
});

test("a migration discovered mid-save cannot mask the confirmed prompt", async () => {
  freshBrowser();
  const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  const local = { ...original, systemVariables: "{}" };
  const saved = { ...local, systemPrompt: "Saved" };
  useGlobalSystemPromptStore.setState(local);
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const gate = new Promise<void>((resolve) => (release = resolve));
  let first = true;
  globalThis.fetch = async (_url, init) => {
    if (first) {
      first = false;
      return Response.json({ ...empty, globalSystemPrompt: { systemPrompt: "Before" } });
    }
    if (init?.method === "PUT") await gate;
    return Response.json({ ...empty, globalSystemPrompt: saved });
  };
  const stop = startClientPreferencesSync();
  try {
    const saving = saveGlobalPrompt({ systemPrompt: "Saved" }, local);
    await elapse(100);
    assert.equal(readPending().promptMigration, true);
    release();
    await saving;
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "Saved");
  } finally {
    release();
    globalThis.fetch = realFetch;
    stop();
  }
});

test("a debounced migration cannot overwrite a direct save awaiting its reply", async () => {
  freshBrowser();
  const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  useGlobalSystemPromptStore.setState(original);
  const realFetch = globalThis.fetch;
  let release!: () => void;
  const reply = new Promise<void>((resolve) => (release = resolve));
  let server = "";
  globalThis.fetch = async (_url, init) => {
    if (init?.method !== "PUT") return Response.json(empty);
    const body = JSON.parse(String(init.body));
    server = body.globalSystemPrompt.systemPrompt;
    const result = Response.json({ ...empty, globalSystemPrompt: body.globalSystemPrompt });
    if (body.baseGlobalSystemPrompt) await reply;
    return result;
  };
  const stop = startClientPreferencesSync();
  try {
    await elapse(100);
    assert.ok(readPending().globalSystemPrompt);
    const saving = saveGlobalPrompt(updated, original);
    await settle();
    release();
    await saving;
    await settle();
    assert.equal(server, "After");
  } finally {
    release();
    globalThis.fetch = realFetch;
    stop();
  }
});

test("an explicit revert to the draft base still checks for a conflicting edit", async () => {
  freshBrowser();
  const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  useGlobalSystemPromptStore.setState(updated);
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    if (init?.method === "PUT") {
      const patch = JSON.parse(String(init.body)).globalSystemPrompt;
      if (patch.systemPrompt === original.systemPrompt) return new Response(null, { status: 409 });
    }
    return Response.json({ ...empty, globalSystemPrompt: updated });
  };
  try {
    assert.deepEqual(await saveGlobalPrompt({ systemPrompt: original.systemPrompt }, original), updated);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("a partial prompt save finishes a pending reset instead of restoring old variables", async () => {
  freshBrowser();
  const { saveGlobalPrompt } = await import("../src/features/settings/hooks/use-device-settings-sync.ts");
  const blank = { systemPrompt: "", systemVariables: "" };
  markPending(["globalSystemPrompt"], true);
  const realFetch = globalThis.fetch;
  let server = { ...blank, systemVariables: '{"old":1}' };
  globalThis.fetch = async (_url, init) => {
    if (init?.method === "PUT") server = { ...server, ...JSON.parse(String(init.body)).globalSystemPrompt };
    return Response.json({ ...empty, globalSystemPrompt: server });
  };
  try {
    await saveGlobalPrompt({ systemPrompt: updated.systemPrompt }, blank);
    assert.deepEqual(server, updated);
    assert.equal(useGlobalSystemPromptStore.getState().systemVariables, "");
    assert.equal(readPending().globalSystemPrompt, false);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("a direct save retires a failed migration before the next refresh or background write", async () => {
  freshBrowser();
  const { saveGlobalPrompt, refreshGlobalPrompt } = await import(
    "../src/features/settings/hooks/use-device-settings-sync.ts"
  );
  useGlobalSystemPromptStore.setState(original);
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) =>
    init?.method === "PUT" ? Response.error() : Response.json(empty);
  const stop = startClientPreferencesSync();
  try {
    await settle();
    assert.ok(readPending().globalSystemPrompt);
    globalThis.fetch = realFetch;
    account = { ...empty, globalSystemPrompt: updated };
    await saveGlobalPrompt(updated, original);
    account = { ...empty, globalSystemPrompt: original };
    await refreshGlobalPrompt();
    assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "Before");
    useChatPreferencesStore.getState().setSendShortcut("mod-enter");
    await settle();
    assert.deepEqual(puts.slice(1), [{ chat: { sendShortcut: "mod-enter" } }]);
  } finally {
    globalThis.fetch = realFetch;
    stop();
  }
});

for (const update of ["save", "storage", "refresh", "migration", "partial", "late save", "revert"] as const) {
  test(`a delayed prompt response cannot undo ${update}`, async () => {
    freshBrowser();
    account = { ...empty, globalSystemPrompt: updated };
    const local = update === "migration";
    if (update === "partial") {
      account = { ...empty, globalSystemPrompt: { systemPrompt: "After" } };
      useGlobalSystemPromptStore.setState({ systemVariables: "{}" });
    }
    if (local) {
      account = empty;
      useGlobalSystemPromptStore.setState(updated);
    }
    const { saveGlobalPrompt, refreshGlobalPrompt } = await import(
      "../src/features/settings/hooks/use-device-settings-sync.ts"
    );
    const realFetch = globalThis.fetch;
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    globalThis.fetch = async () => {
      globalThis.fetch = realFetch;
      await gate;
      return Response.json({ ...empty, globalSystemPrompt: local ? null : original });
    };
    const late = update === "late save" || update === "revert";
    if (update === "revert") useGlobalSystemPromptStore.setState(updated);
    const saving = late ? saveGlobalPrompt(original, { ...original, systemPrompt: "" }) : null;
    const stop = late ? () => {} : startClientPreferencesSync();
    try {
      if (update === "save") await saveGlobalPrompt(updated, original);
      else if (update === "storage" || update === "late save") {
        store.set(GLOBAL_SYSTEM_PROMPT_KEY, JSON.stringify({ state: updated, version: 0 }));
        fireWindowEvent("storage", { key: GLOBAL_SYSTEM_PROMPT_KEY });
      } else {
        if (late) await elapse(1);
        await refreshGlobalPrompt();
      }
      release();
      await saving;
      await settle();
      assert.equal(useGlobalSystemPromptStore.getState().systemPrompt, "After");
      if (local) assert.deepEqual(puts, [{ globalSystemPrompt: {}, baseGlobalSystemPrompt: updated }]);
      if (update === "partial") assert.deepEqual(puts, [{ globalSystemPrompt: {}, baseGlobalSystemPrompt: { systemVariables: "{}" } }]);
    } finally {
      globalThis.fetch = realFetch;
      stop();
    }
  });
}

test("a restored account without a Translate selection uses the default instead of seeding a stale pick", async () => {
  freshBrowser();
  const { loadTranslateModel } = await import("../src/features/translate/history-api.ts");
  const { DEFAULT_TRANSLATE_MODEL } = await import("../src/features/translate/models.ts");
  account = empty;
  assert.equal(await loadTranslateModel(), null);
  account = { ...empty, restoreId: "restored" };
  assert.deepEqual(await loadTranslateModel(), { modelId: DEFAULT_TRANSLATE_MODEL });
});
