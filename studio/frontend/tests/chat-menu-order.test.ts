// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { store, fireWindowEvent } = installLocalStorageFake();
const {
  PLUS_MENU_ORDER,
  PLUS_MENU_PINS_STORAGE_KEY,
  keepSavedSlot,
  normalizePlusMenuOrder,
  plusMenuAtDefaults,
  splitPlusMenuItems,
  usePlusMenuPrefsStore,
} = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");

test("deep research and browser use are menu items, shown by default", () => {
  assert.ok(PLUS_MENU_ORDER.includes("deepResearch"));
  assert.ok(PLUS_MENU_ORDER.includes("browserUse"));
  const { pins } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(pins.deepResearch, true);
  assert.equal(pins.browserUse, true);
});

test("memory starts under More, after computer use, and joins an older saved menu after skills", () => {
  const { pins, order } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(pins.memory, false);
  const { overflow } = splitPlusMenuItems(order, pins);
  assert.equal(overflow[overflow.indexOf("computerUse") + 1], "memory");
  const saved = PLUS_MENU_ORDER.filter((id) => id !== "memory").reverse();
  const restored = normalizePlusMenuOrder(saved);
  assert.equal(restored[restored.indexOf("skills") + 1], "memory");
});

test("a saved order drops unknown ids and slots new ones after their default neighbour", () => {
  // Saved before this release: no deep research or browser use, one retired id.
  const saved = ["skills", "chatWithFiles", "retired", "mcp", "skills"];
  const order = normalizePlusMenuOrder(saved);
  assert.equal(order.length, PLUS_MENU_ORDER.length);
  assert.equal(new Set(order).size, order.length);
  assert.ok(!order.includes("retired" as never));
  // The user's own items keep their relative order.
  const mine = order.filter((id) => ["skills", "chatWithFiles", "mcp"].includes(id));
  assert.deepEqual(mine, ["skills", "chatWithFiles", "mcp"]);
  // Browser use follows chat with files, as it does by default.
  assert.equal(order[order.indexOf("chatWithFiles") + 1], "browserUse");
  assert.deepEqual(normalizePlusMenuOrder(undefined), PLUS_MENU_ORDER);
});

test("the menu shows pinned items in the saved order and the rest under More in that order", () => {
  const pins = Object.fromEntries(PLUS_MENU_ORDER.map((id) => [id, false])) as Record<
    (typeof PLUS_MENU_ORDER)[number],
    boolean
  >;
  pins.skills = true;
  pins.deepResearch = true;
  const order = normalizePlusMenuOrder(["skills", "mcp", "deepResearch"]);
  const { pinned, overflow } = splitPlusMenuItems(order, pins);
  assert.deepEqual(pinned, ["skills", "deepResearch"]);
  // More keeps the saved order too: mcp was placed before chat with files.
  assert.ok(overflow.indexOf("mcp") < overflow.indexOf("chatWithFiles"));
  assert.equal(pinned.length + overflow.length, PLUS_MENU_ORDER.length);
});

test("an install that saved pins before ordering existed gets the default order and new pins", async () => {
  store.set(
    PLUS_MENU_PINS_STORAGE_KEY,
    JSON.stringify({ state: { pins: { chatWithFiles: false, skills: true } }, version: 1 }),
  );
  await usePlusMenuPrefsStore.persist.rehydrate();
  const state = usePlusMenuPrefsStore.getState();
  assert.deepEqual(state.order, PLUS_MENU_ORDER);
  assert.equal(state.pins.chatWithFiles, false);
  assert.equal(state.pins.browserUse, true);
  state.setOrder(["projects", ...PLUS_MENU_ORDER]);
  assert.equal(usePlusMenuPrefsStore.getState().order[0], "projects");
  usePlusMenuPrefsStore.getState().resetMenu();
  assert.deepEqual(usePlusMenuPrefsStore.getState().order, PLUS_MENU_ORDER);
});

test("both + menus render from the saved order, with no hard-coded browser use slot", () => {
  for (const path of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(path);
    assert.match(src, /splitPlusMenuItems\(plusOrder, plusPins\)/, path);
    assert.match(src, /browserUse: <BrowserAgentMenuItem \/>/, path);
    assert.ok(!src.includes('pinnedPlusItems.includes("chatWithFiles")'), path);
  }
});

test("dragging a chat menu row stays inside the list and saves the order once, on drop", () => {
  const src = readSrc("features/settings/components/chat-menu-order-list.tsx");
  // A hard stop at the list: the row no longer slides over the fixed rows or the heading.
  assert.match(src, /dragConstraints=\{bounds\}\s*dragElastic=\{0\}/);
  // Swaps go to a local draft; the persisted store (read by both + menus) only takes the drop.
  assert.match(src, /onReorder=\{\(ids: PlusMenuItemId\[\]\) => setDraft\(ids\)\}/);
  assert.match(src, /onDragEnd=\{onDrop\}/);
  assert.match(src, /if \(draftRef\.current\) \{\s*setOrder\(withFixed\(draftRef\.current\)\);/);
  // layoutScroll on the settings pane would double-count its scroll against the constraints.
  assert.ok(!readSrc("features/settings/settings-dialog.tsx").includes("layoutScroll"));
});

test("a pinned Deep research sits right under Tools, not with the other pinned items", () => {
  const src = readSrc("components/assistant-ui/thread.tsx");
  const tools = src.indexOf("          Tools\n");
  const research = src.indexOf("{deepResearchWithTools ? plusMenuNodes.deepResearch : null}");
  const separator = src.indexOf("<DropdownMenuSeparator />", tools);
  assert.ok(tools > 0 && research > tools && research < separator, "Deep research is not between Tools and the separator");
  assert.match(src, /pinnedPlusItems\s*\.filter\(\(id\) => id !== "deepResearch"\)/);
});

test("Settings shows Deep research under Tools with a switch and no drag handle", () => {
  const src = readSrc("features/settings/components/chat-menu-order-list.tsx");
  const tools = src.indexOf('label={t("settings.chat.menu.tools")}');
  const row = src.indexOf("<ToggleRow id={FIXED_TOGGLE}");
  assert.ok(tools > 0 && row > tools && row < src.indexOf("border-t", row), "Deep research is not under Tools");
  const toggle = src.slice(src.indexOf("function ToggleRow"), src.indexOf("function MovableRow"));
  assert.ok(toggle.includes("<Switch") && !toggle.includes("DragDropVerticalIcon"));
  // It never joins the draggable list, and a drop or arrow key keeps it in the saved order.
  assert.match(src, /\.filter\(\(id\) => id !== FIXED_TOGGLE\)/);
  assert.match(src, /setOrder\(withFixed\(next\)\)/);
});

test("moving another row keeps Deep research where it was in More, not at the top", () => {
  const saved = ["chatWithFiles", "browserUse", "deepResearch", "mcp", "skills"] as const;
  // Skills dragged to the top; the list it comes from never shows Deep research.
  const moved = keepSavedSlot(["skills", "chatWithFiles", "browserUse", "mcp"], [...saved], "deepResearch");
  assert.deepEqual(moved, ["skills", "chatWithFiles", "deepResearch", "browserUse", "mcp"]);
  // A saved slot past the end of the list lands at its end; an order without it puts it first.
  assert.deepEqual(keepSavedSlot(["mcp"], ["mcp", "skills", "deepResearch"], "deepResearch"), ["mcp", "deepResearch"]);
  assert.deepEqual(keepSavedSlot(["mcp"], ["mcp"], "deepResearch"), ["deepResearch", "mcp"]);
});

test("a menu change in another tab applies here, so this tab never sends a stale copy", () => {
  store.set(
    PLUS_MENU_PINS_STORAGE_KEY,
    JSON.stringify({ state: { pins: { mcp: true }, pinnedPromptIds: ["p9"] }, version: 1 }),
  );
  fireWindowEvent("storage", { key: PLUS_MENU_PINS_STORAGE_KEY });
  const menu = usePlusMenuPrefsStore.getState();
  assert.equal(menu.pins.mcp, true);
  assert.deepEqual(menu.pinnedPromptIds, ["p9"]);
});

test("Reset to default greys out only while the menu is at its defaults", () => {
  const initial = usePlusMenuPrefsStore.getInitialState();
  assert.equal(plusMenuAtDefaults(initial.pins, initial.order), true);
  assert.equal(plusMenuAtDefaults({ ...initial.pins, mcp: !initial.pins.mcp }, initial.order), false);
  assert.equal(plusMenuAtDefaults(initial.pins, [...initial.order].reverse()), false);
});

test("Enhance prompt is a Chat menu item under More, after Memory, with an empty-draft hint", () => {
  const { pins, order } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(pins.enhancePrompt, false);
  assert.equal(order[order.indexOf("memory") + 1], "enhancePrompt");
  const saved = PLUS_MENU_ORDER.filter((id) => id !== "enhancePrompt");
  const restored = normalizePlusMenuOrder(saved);
  assert.equal(restored[restored.indexOf("memory") + 1], "enhancePrompt");
  assert.match(readSrc("features/settings/tabs/chat-tab.tsx"), /id: "enhancePrompt",/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /enhancePrompt: enhancePromptNode,/);
  assert.doesNotMatch(thread, /id === "savedPrompts" \? enhancePromptNode/);
  assert.match(thread, /!composerHasText\s*\?\s*"Rewrites your message/);
});

test("Composer settings in the + menu opens Settings at the Chat menu section", () => {
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    assert.match(readSrc(file), /openDialog\("chat", \{\s*scrollTarget: "chat-menu",/);
  }
  assert.match(readSrc("features/settings/tabs/chat-tab.tsx"), /scrollTarget !== "chat-menu"/);
});

test("a + menu still on the v1 defaults moves to the new layout; a customized one stays", async () => {
  const { migrateV1Defaults, PLUS_MENU_ORDER } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  const v1Order = ["deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters"];
  const v1Pins = { deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true };
  const moved = migrateV1Defaults({ pins: v1Pins, order: v1Order });
  assert.equal(moved.pins.computerUse, false);
  assert.equal(moved.pins.mcp, true);
  assert.deepEqual(moved.order, PLUS_MENU_ORDER);
  assert.equal(PLUS_MENU_ORDER.at(-1), "exportChat");
  const custom = migrateV1Defaults({ pins: { ...v1Pins, memory: true }, order: ["mcp", ...v1Order.filter((id) => id !== "mcp")] });
  assert.equal(custom.pins.computerUse, true);
  assert.equal(custom.order[0], "mcp");
});

test("a v1 menu with only its order or only its pins changed keeps its whole layout", async () => {
  const { migrateV1Defaults } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  const v1Order = ["deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters"];
  const v1Pins = { deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true };
  const reordered = ["skills", ...v1Order.filter((id) => id !== "skills")];
  const onlyOrder = migrateV1Defaults({ pins: v1Pins, order: reordered });
  assert.equal(onlyOrder.pins.computerUse, true);
  assert.deepEqual(onlyOrder.order, reordered);
  const onlyPins = migrateV1Defaults({ pins: { ...v1Pins, memory: true }, order: v1Order });
  assert.equal(onlyPins.pins.mcp, false);
  assert.deepEqual(onlyPins.order, v1Order);
});
