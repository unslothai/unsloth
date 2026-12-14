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
  normalizePlusMenuOrder,
  reorderPlusSection,
  plusMenuAtDefaults,
  plusMenuGroups,
  plusHeadingLabel,
  usePlusMenuPrefsStore,
} = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");

type Order = import("../src/features/chat/stores/plus-menu-prefs-store.ts").PlusMenuEntry[];
// The items under one heading (null: the rows before the first heading).
const section = (order: Order, heading: string | null, opts?: { projectsLast?: boolean }) =>
  plusMenuGroups(order, opts).find((group) => group.heading === heading)?.items ?? [];

test("deep research and browser use are menu items, shown by default", () => {
  assert.ok(PLUS_MENU_ORDER.includes("deepResearch"));
  assert.ok(PLUS_MENU_ORDER.includes("browserUse"));
  const { pins } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(pins.deepResearch, true);
  assert.equal(pins.browserUse, true);
});

test("the default Tools order: create image, files, skills, browser, MCP, research, computer", () => {
  const { order } = usePlusMenuPrefsStore.getInitialState();
  assert.deepEqual(section(order, "heading:tools"), [
    "webSearch", "tools", "createImage", "chatWithFiles", "skills", "browserUse", "mcp", "deepResearch", "computerUse",
  ]);
  assert.deepEqual(section(order, "heading:add"), ["addFiles", "library", "projects"]);
  // An older save without memory gains it after its default neighbour.
  const saved = PLUS_MENU_ORDER.filter((id) => id !== "memory").reverse();
  const restored = normalizePlusMenuOrder(saved);
  assert.equal(restored[restored.indexOf("savedPrompts") + 1], "memory");
});

test("a saved order drops unknown ids and slots new ones after their default neighbour", () => {
  // Saved before this release: no deep research or browser use, one retired id.
  const saved = ["skills", "chatWithFiles", "retired", "mcp", "skills"];
  const order = normalizePlusMenuOrder(saved);
  // Rearranged before headings joined the order: still one list under the fixed rows, no headings.
  assert.equal(order.length, PLUS_MENU_ORDER.length - 3);
  assert.ok(!order.some((id) => id.startsWith("heading:")));
  assert.deepEqual(order.slice(0, 2), ["addFiles", "library"]);
  // The old default order, untouched, is today's default layout.
  const oldDefault = ["chatWithFiles", "skills", "browserUse", "mcp", "deepResearch", "computerUse", "memory", "projects", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "characters"];
  assert.deepEqual(normalizePlusMenuOrder(oldDefault), PLUS_MENU_ORDER);
  assert.deepEqual(normalizePlusMenuOrder(oldDefault.filter((id) => id !== "memory")), PLUS_MENU_ORDER);
  assert.equal(new Set(order).size, order.length);
  assert.ok(!order.includes("retired" as never));
  // The user's own items keep their relative order.
  const mine = order.filter((id) => ["skills", "chatWithFiles", "mcp"].includes(id));
  assert.deepEqual(mine, ["skills", "chatWithFiles", "mcp"]);
  // A missing item follows its default neighbour: Browser use after Skills.
  const fresh = normalizePlusMenuOrder(PLUS_MENU_ORDER.filter((id) => id !== "browserUse"));
  assert.equal(fresh[fresh.indexOf("skills") + 1], "browserUse");
  assert.deepEqual(normalizePlusMenuOrder(undefined), PLUS_MENU_ORDER);
});

test("the panel lists every item in the saved order, cut at its headings", () => {
  const order = normalizePlusMenuOrder(["skills", "mcp", "deepResearch"]);
  const mine = section(order, "heading:tools").filter((id) => ["skills", "mcp", "deepResearch"].includes(id));
  assert.deepEqual(mine, ["skills", "mcp", "deepResearch"]);
  const groups = plusMenuGroups(order);
  assert.equal(groups.reduce((n, group) => n + group.items.length, 0) + 3, PLUS_MENU_ORDER.length);
});

test("any row moves into any section, and a heading can be renamed, removed or added", () => {
  const state = usePlusMenuPrefsStore.getState();
  state.resetMenu();
  // Add photos & files dragged under Chat.
  const order: Order = usePlusMenuPrefsStore.getState().order.filter((id) => id !== "addFiles");
  order.splice(order.indexOf("heading:chat") + 1, 0, "addFiles");
  state.setOrder(order);
  assert.equal(section(usePlusMenuPrefsStore.getState().order, "heading:chat")[0], "addFiles");
  state.renameHeading("heading:tools", "  Agents  ");
  assert.equal(plusHeadingLabel("heading:tools", usePlusMenuPrefsStore.getState().headingLabels), "Agents");
  // Back to its own name (or cleared) is the default again, not a custom label.
  state.renameHeading("heading:tools", "");
  assert.deepEqual(usePlusMenuPrefsStore.getState().headingLabels, {});
  state.removeHeading("heading:add");
  const removed = usePlusMenuPrefsStore.getState().order;
  assert.ok(!removed.includes("heading:add"));
  // A removed heading stays removed through a reload; its rows lead the panel without a heading.
  assert.deepEqual(normalizePlusMenuOrder(removed), removed);
  assert.equal(plusMenuGroups(removed)[0].heading, null);
  assert.deepEqual(plusMenuGroups(removed)[0].items.slice(0, 2), ["library", "projects"]);
  state.addHeading();
  const added = usePlusMenuPrefsStore.getState();
  // A new section starts at the top, beside the button that adds it.
  const id = added.order[0] as `heading:${string}`;
  assert.equal(plusHeadingLabel(id, added.headingLabels), "New section");
  assert.equal(plusMenuAtDefaults(added.pins, added.order, added), false);
  added.resetMenu();
  const reset = usePlusMenuPrefsStore.getState();
  assert.deepEqual(reset.order, PLUS_MENU_ORDER);
  assert.equal(plusMenuAtDefaults(reset.pins, reset.order, reset), true);
});

test("an install that saved pins before ordering existed gets the default order and new pins", async () => {
  store.set(
    PLUS_MENU_PINS_STORAGE_KEY,
    JSON.stringify({ state: { pins: { chatWithFiles: false, skills: true } }, version: 1 }),
  );
  await usePlusMenuPrefsStore.persist.rehydrate();
  const state = usePlusMenuPrefsStore.getState();
  assert.deepEqual(state.order, PLUS_MENU_ORDER);
  // Its off switch meant "under More"; switches now hide an item, so it shows again.
  assert.equal(state.pins.chatWithFiles, true);
  assert.equal(state.pins.browserUse, true);
  state.setOrder(["projects", ...PLUS_MENU_ORDER]);
  assert.equal(usePlusMenuPrefsStore.getState().order[0], "projects");
  usePlusMenuPrefsStore.getState().resetMenu();
  assert.deepEqual(usePlusMenuPrefsStore.getState().order, PLUS_MENU_ORDER);
});

test("both + menus render from the saved order, with no hard-coded browser use slot", () => {
  for (const path of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(path);
    assert.match(src, /plusMenuGroups\(plusOrder[,)]/, path);
    assert.match(src, /browserUse: <BrowserAgentMenuItem \/>/, path);
    assert.ok(!src.includes('pinnedPlusItems.includes("chatWithFiles")'), path);
  }
});

test("dragging a chat menu row stays inside the list and saves the order once, on drop", () => {
  const src = readSrc("features/settings/components/chat-menu-order-list.tsx");
  // A hard stop at the list: the row no longer slides over the fixed rows or the heading.
  assert.match(src, /dragConstraints=\{bounds\}\s*dragElastic=\{0\}/);
  // Swaps go to a local draft; the persisted store (read by both + menus) only takes the drop.
  assert.match(src, /values=\{shown\}\s*onReorder=\{setDraft\}/);
  assert.match(src, /onDragEnd=\{onDrop\}/);
  assert.match(src, /if \(draftRef\.current\) \{\s*setOrder\(draftRef\.current\);/);
  // layoutScroll on the settings pane would double-count its scroll against the constraints.
  assert.ok(!readSrc("features/settings/settings-dialog.tsx").includes("layoutScroll"));
});

test("Deep research has no fixed slot in the panel; it follows the saved order", () => {
  const src = readSrc("components/assistant-ui/thread.tsx");
  assert.ok(!src.includes("deepResearchWithTools"));
});

test("Settings lists every row and heading in one draggable list; every item keeps its switch", () => {
  const src = readSrc("features/settings/components/chat-menu-order-list.tsx");
  assert.match(src, /isPlusMenuHeading\(entry\)[\s\S]{0,120}<HeadingRow/);
  const row = src.slice(src.indexOf("function ItemRow"), src.indexOf("function HeadingRow"));
  assert.match(row, /<Switch[^>]*checked=\{shown\}[^>]*onCheckedChange=\{\(\) => togglePin\(id\)\}/);
  const heading = src.slice(src.indexOf("function HeadingRow"), src.indexOf("export function ChatMenuOrderList"));
  assert.match(heading, /renameHeading\(id, draft\)/);
  assert.match(heading, /onClick=\{\(\) => removeHeading\(id\)\}/);
  assert.match(src, /onClick=\{addHeading\}/);
});

test("a switched-off item is gone from both panels, search included", () => {
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    assert.match(readSrc(file), /plusPins\[key as PlusMenuItemId\] !== false &&/, file);
  }
});

test("both panels draw each heading from the saved layout, under its own name, and skip empty ones", () => {
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /\.filter\(\(group\) => group\.rows\.length > 0\);/, file);
    assert.match(src, /\{query \|\| !group\.heading \? null : \(\s*<PlusMenuSection>\{plusHeadingLabel\(group\.heading, /, file);
    assert.match(src, /const flatMenu = !groups\[0\]\?\.heading;/, file);
    assert.ok(!src.includes("<PlusMenuSection>Add</PlusMenuSection>"), file);
  }
});

test("moving a row within its section leaves every other item where it was", () => {
  const order = ["chatWithFiles", "enhancePrompt", "skills", "savedPrompts", "mcp"] as const;
  // Tools reordered (MCP to the top); the Chat items keep their slots between them.
  assert.deepEqual(reorderPlusSection([...order], ["mcp", "chatWithFiles", "skills"]), [
    "mcp",
    "enhancePrompt",
    "chatWithFiles",
    "savedPrompts",
    "skills",
  ]);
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

test("Enhance prompt leads the Chat section, with an empty-draft hint", () => {
  const { order } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(section(order, "heading:chat")[0], "enhancePrompt");
  const saved = PLUS_MENU_ORDER.filter((id) => id !== "enhancePrompt");
  const restored = normalizePlusMenuOrder(saved);
  assert.equal(restored[restored.indexOf("heading:chat") + 1], "enhancePrompt");
  assert.match(readSrc("features/settings/tabs/chat-tab.tsx"), /id: "enhancePrompt",/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /enhancePrompt: enhancePromptNode,/);
  assert.doesNotMatch(thread, /id === "savedPrompts" \? enhancePromptNode/);
  assert.match(thread, /!composerHasDraft\s*\?\s*t\("chatComposer\.enhanceNeedsText"\)/);
});

test("Composer settings in the + menu opens Settings at the Chat menu section", () => {
  // Both composers share the panel footer that carries it.
  assert.match(
    readSrc("components/assistant-ui/plus-menu-parts.tsx"),
    /openDialog\("chat", \{\s*scrollTarget: "chat-menu",/,
  );
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    assert.match(readSrc(file), /<PlusMenuFooter \/>/);
  }
  assert.match(readSrc("features/settings/tabs/chat-tab.tsx"), /scrollTarget !== "chat-menu"/);
});

test("both + menus are the composer-wide panel with Add and Tools sections", () => {
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /usePlusMenuPlacement\(plusRef, /);
    // A flip would put the panel over the composer, so it never collides once placed.
    assert.match(src, /avoidCollisions=\{!placement\}/);
    assert.match(src, /\{ width: \(placement\.width \* plusWidth\) \/ 100, "--plus-radius": placement\.radius \}/);
  }
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /closest<HTMLElement>\(COMPOSER_SURFACE\)/);
});

test("typing in the + panel searches it, and a pick takes the query back out of the draft", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  // The caret stays in the composer: Radix may not focus the panel, and the query is what was typed there.
  assert.match(parts, /onOpenAutoFocus: \(event: Event\) => \{\s*event\.preventDefault\(\);/);
  assert.match(parts, /const query = open \? text\.slice\(base\.current\?\.length \?\? 0\)\.trim\(\) : "";/);
  // Keys in the composer drive the panel before the composer's own handlers see them.
  assert.match(parts, /window\.addEventListener\("keydown", onKey, true\)/);
  assert.match(parts, /event\.key === "Escape"[\s\S]{0,140}onCloseRef\.current\(\)/);
  // The draft comes back in the capture phase, before the picked item's own onSelect runs.
  assert.match(parts, /document\.addEventListener\(ITEM_SELECT, onPick, true\)/);
  assert.match(parts, /flushSync\(\(\) => setTextRef\.current\(before\)\)/);
  // Descriptions stay out of matching; labels and keywords only.
  assert.match(parts, /const hay = \[label, SEARCH_LABELS\[key\], SEARCH_KEYWORDS\[key\]\]/);
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /onKeyDown=\{search\.onKeyDown\}/);
    assert.match(src, /\{\.\.\.search\.contentProps\}/);
    assert.match(src, /onOpenChange=\{setPlusMenuOpen\} modal=\{false\}/);
    assert.match(src, /ref=\{search\.contentRef\}/);
    assert.match(src, /else search\.reset\(\);|\} else \{\s*search\.reset\(\);/);
    // No More submenu: every item is listed, in the Tools or Chat section.
    assert.match(src, /const groups = plusMenuGroups\(plusOrder, \{ projectsLast: [^}]+\}\)/);
    assert.ok(!src.includes("plusMoreDescription"));
    assert.match(src, /<PlusMenuQueryContext\.Provider value=\{query\}>/);
  }
});

test("the hint line ends the list rather than pinning to the bottom", () => {
  // The hint line scrolls with the list: no sticky footer.
  const css = readSrc("index.css");
  const footer = css.slice(css.indexOf(".plus-menu-footer {"), css.indexOf("}", css.indexOf(".plus-menu-footer {")));
  assert.ok(!footer.includes("sticky"), "the hint should only show at the end of the list");
});

test("on rows say how to turn them off instead of showing a tick", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /return `Turn \$\{\/\^\[A-Z\]\{2,\}\/\.test\(label\) \? label : label\.toLowerCase\(\)\} off`;/);
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    const menu = src.slice(src.indexOf("const plusMenuNodes"), src.indexOf("<PlusMenuFooter />"));
    assert.ok(!/Tick02Icon|MenuTickIcon/.test(menu), `${file}: a + menu row still draws a tick`);
    assert.match(menu, /plusOffText\("Web search"\)/);
  }
  const css = readSrc("index.css");
  // Headings stick while their rows scroll; only the bottom fades, and only with more below.
  assert.match(css, /\.plus-menu-section \{\s*position: sticky;/);
  assert.match(css, /\.composer-plus-menu\[data-more-below\] \.plus-menu-dock::before \{/);
  assert.match(css, /\.plus-menu-section\[data-stuck\]::after \{/);
  // A small Customize button stays in the panel's bottom-right corner.
  assert.match(css, /\.composer-plus-menu \.plus-menu-dock \{\s*position: sticky;\s*bottom: 0;/);
  assert.match(readSrc("components/assistant-ui/plus-menu-parts.tsx"), /className="plus-customize-btn"/);
  // Submenus open at the chevron, and the panel takes the composer's corner.
  assert.match(readSrc("components/assistant-ui/plus-menu-parts.tsx"), /radius: getComputedStyle\(surface\)\.borderTopLeftRadius,/);
  assert.match(css, /border-radius: calc\(var\(--plus-radius, /);
});

test("a + menu still on the v1 defaults moves to the new layout; changing its order or pins keeps it", async () => {
  const { migrateV1Defaults, PLUS_MENU_ORDER } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  const v1Order = ["deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters"];
  const v1Pins = { deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true };
  const moved = migrateV1Defaults({ pins: v1Pins, order: v1Order });
  assert.equal(moved.pins.mcp, true);
  assert.deepEqual(moved.order, PLUS_MENU_ORDER);
  const reordered = ["skills", ...v1Order.filter((id) => id !== "skills")];
  assert.deepEqual(migrateV1Defaults({ pins: v1Pins, order: reordered }).order, reordered);
  assert.equal(migrateV1Defaults({ pins: { ...v1Pins, memory: true }, order: v1Order }).pins.mcp, false);
});

test("a + menu still on the v2 default order moves to the panel's; a reordered one stays", async () => {
  const { migrateV2Order, migrateLayoutDefaults, PLUS_MENU_LAYOUT } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  const v2Order = ["deepResearch", "chatWithFiles", "browserUse", "mcp", "computerUse", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "projects", "characters", "exportChat"];
  assert.deepEqual(migrateV2Order({ order: v2Order }).order, PLUS_MENU_ORDER);
  const reordered = ["skills", ...v2Order.filter((id) => id !== "skills")];
  assert.deepEqual(migrateV2Order({ order: reordered }).order, reordered);
  // A v1 menu goes straight through both steps to today's order.
  const v1Order = ["deepResearch", "chatWithFiles", "browserUse", "computerUse", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "projects", "characters"];
  const v1Pins = { deepResearch: true, chatWithFiles: true, browserUse: true, computerUse: true, mcp: false, skills: true };
  assert.deepEqual(migrateLayoutDefaults({ pins: v1Pins, order: v1Order }).order, PLUS_MENU_ORDER);
  assert.equal(PLUS_MENU_LAYOUT, 4);
});

test("v3 switches (top level or More) all turn on, since a switch now hides its item", async () => {
  const { migrateV3Pins } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  const saved = { pins: { mcp: true, memory: false, characters: false } };
  assert.ok(Object.values(migrateV3Pins(saved).pins).every(Boolean));
  const allOn = { pins: { mcp: true, memory: true } };
  assert.equal(migrateV3Pins(allOn), allOn);
});

test("Projects leads Add only in a new chat, and drops to the very bottom anywhere else", () => {
  const order: Order = ["heading:add", "projects", "heading:tools", "chatWithFiles", "heading:chat", "enhancePrompt", "characters"];
  assert.deepEqual(section(order, "heading:add"), ["projects"]);
  assert.deepEqual(section(order, "heading:add", { projectsLast: true }), []);
  assert.equal(section(order, "heading:chat", { projectsLast: true }).at(-1), "projects");
  assert.deepEqual(section(["heading:chat", "characters"], "heading:chat", { projectsLast: true }), ["characters"]);
  assert.match(readSrc("components/assistant-ui/thread.tsx"), /const isNewChat = threadIsEmpty && !inProject;/);
});

test("panel rows open their dialog only once the panel has gone, so the dialog keeps focus", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /export function afterPlusPanelCloses\(open: \(\) => void\): void/);
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /onCloseAutoFocus=\{\(event\) => \{\s*event\.preventDefault\(\);\s*runAfterPlusPanelCloses\(\);/, file);
    assert.match(src, /onSelect=\{\(\) => afterPlusPanelCloses\(\(\) => setNewProjectOpen\(true\)\)\}/, file);
    assert.match(src, /useMcpMenu\(\{ watch: false, openDialog: afterPlusPanelCloses \}\)/, file);
  }
});

test("the + panel's width stays between 40% and 100% of the composer, and descriptions can be hidden", async () => {
  const { clampPlusMenuWidth, PLUS_MENU_WIDTH } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  assert.equal(PLUS_MENU_WIDTH.min, 40);
  assert.equal(clampPlusMenuWidth(20), 40);
  assert.equal(clampPlusMenuWidth(140), 100);
  assert.equal(clampPlusMenuWidth("wide"), 100);
  usePlusMenuPrefsStore.getState().setWidthPercent(10);
  assert.equal(usePlusMenuPrefsStore.getState().widthPercent, 40);
  usePlusMenuPrefsStore.getState().setShowDescriptions(false);
  const state = usePlusMenuPrefsStore.getState();
  assert.equal(plusMenuAtDefaults(state.pins, state.order, state), false);
  state.resetMenu();
  const reset = usePlusMenuPrefsStore.getState();
  assert.deepEqual([reset.widthPercent, reset.showDescriptions], [100, true]);
  for (const file of ["components/assistant-ui/thread.tsx", "features/chat/shared-composer.tsx"]) {
    const src = readSrc(file);
    assert.match(src, /width: \(placement\.width \* plusWidth\) \/ 100/, file);
    assert.match(src, /data-plus-plain=\{plusDescriptions \? undefined : ""\}/, file);
  }
});

test("the + panel opens above the composer when only a sliver is left below, or over it with no room either side", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /if \(side === "bottom" && below < PANEL_MIN_BELOW && s\.top > below\) \{\s*side = "top";/);
  assert.match(parts, /const overlay = room < PANEL_MIN_OUTSIDE && a\.top > room;/);
  assert.match(readSrc("components/assistant-ui/thread.tsx"), /side=\{placement\?\.side \?\? side\}/);
});

test("from the panel's rows a submenu clears the words it sits over, else overlaps only the panel's outer edge", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /const PLUS_SUB_CHEVRON_GAP = 56;/);
  // Only rows level with the submenu count.
  assert.match(parts, /return box\.height > 0 && box\.bottom > top && box\.top < bottom;/);
  // Short of the row's rounded end and the scrollbar, clear of labels and descriptions.
  assert.match(parts, /const inside = rowRight - PLUS_SUB_ROW_END \* scale;/);
  assert.match(parts, /let wanted = spot\(reach\("\.plus-item-text"\)\);\s*if \(wanted > inside\) \{/);
  assert.match(parts, /wanted = panel\.getBoundingClientRect\(\)\.right - PLUS_SUB_EDGE_OVERLAP \* scale;/);
  // Never past the composer's right edge, never closer to the chevron than the tight gap.
  assert.match(parts, /next = Math\.max\(tight, Math\.min\(wanted, limit - width\) - rowRight\);/);
});

test("Memory sits in Chat, with Character and Assistant Chat above Compare chat; the first headed default moves there", () => {
  assert.deepEqual(section(PLUS_MENU_ORDER, "heading:chat"), [
    "enhancePrompt", "savedPrompts", "memory", "characters", "assistants", "compareChat", "exportChat",
  ]);
  const headedV1: Order = [
    "heading:add", "addFiles", "library", "projects",
    "heading:tools", "webSearch", "tools", "createImage", "chatWithFiles", "skills", "browserUse", "mcp", "deepResearch", "computerUse", "memory",
    "heading:chat", "enhancePrompt", "savedPrompts", "compareChat", "exportChat", "characters", "assistants",
  ];
  assert.deepEqual(normalizePlusMenuOrder(headedV1), PLUS_MENU_ORDER);
  // Saved before Assistants existed, still on that default: the same.
  assert.deepEqual(normalizePlusMenuOrder(headedV1.filter((id) => id !== "assistants")), PLUS_MENU_ORDER);
  // Rearranged: kept as arranged.
  const moved = [...headedV1.slice(1, 4), headedV1[0], ...headedV1.slice(4)];
  assert.deepEqual(normalizePlusMenuOrder(moved), moved);
});
