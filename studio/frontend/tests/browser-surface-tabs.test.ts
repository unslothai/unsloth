// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { readFileSync } from "node:fs";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatTabs, currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");
const { parseTabSession, serializeTabSession } = await import("../src/features/browser/tab-session.ts");

const readSrc = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

const shown = () =>
  chatTabs(useBrowserStore.getState()).map((tab) => {
    const entry = currentEntry(tab);
    if (entry.kind !== "surface") return entry.kind;
    return entry.surface === "research" ? `research:${entry.runId}` : entry.surface;
  });

test("a Studio view opens once per chat: opening it again shows its tab, and research gets one tab per run", () => {
  const store = useBrowserStore.getState();
  for (const tab of chatTabs(store)) store.closeTab(tab.id);
  store.openSurface({ surface: "files" });
  const files = useBrowserStore.getState().activeTabId;
  store.openUrl("https://a.example/", { newTab: true });
  store.openSurface({ surface: "files" });
  assert.equal(useBrowserStore.getState().activeTabId, files);
  assert.equal(useBrowserStore.getState().open, true);
  store.openSurface({ surface: "research", runId: "r1" });
  store.openSurface({ surface: "research", runId: "r2" });
  store.openSurface({ surface: "research", runId: "r1" });
  assert.deepEqual(shown(), ["files", "web", "research:r1", "research:r2"]);
  assert.equal(chatTabs(useBrowserStore.getState()).find((tab) => tab.id === useBrowserStore.getState().activeTabId)?.openKey, "surface:research:r1");
});

test("picking a view on a new tab turns that tab into it, or closes it when the view is already open", () => {
  const store = useBrowserStore.getState();
  for (const tab of chatTabs(store)) store.closeTab(tab.id);
  store.newTab();
  const blank = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "files" }, blank);
  assert.deepEqual(shown(), ["files"]);
  assert.equal(useBrowserStore.getState().activeTabId, blank);
  store.newTab();
  const second = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "files" }, second);
  assert.deepEqual(shown(), ["files"]);
  assert.equal(useBrowserStore.getState().activeTabId, blank);
  // A tab that moved on from its new tab page is not taken over.
  store.openUrl("https://b.example/", { newTab: true });
  const web = useBrowserStore.getState().activeTabId ?? "";
  store.openSurface({ surface: "research", runId: "r9" }, web);
  assert.deepEqual(shown(), ["files", "web", "research:r9"]);
});

test("a reload keeps Studio view tabs, a research tab with its run id; unknown views are dropped", () => {
  const base = { title: "", favicon: null, documentType: null, displayUrl: null, loading: false, reloadKey: 0, zoom: 1, nativeHistory: null, nativeError: null, customTitle: null, muted: false, pinnedId: null, chat: "single:a" };
  const tab = (id: string, entry: Record<string, unknown>, openKey: string) => ({ ...base, id, history: [entry], index: 0, openKey });
  const tabs = [
    tab("files", { kind: "surface", surface: "files" }, "surface:files"),
    tab("plan", { kind: "surface", surface: "plan" }, "surface:plan"),
    tab("side", { kind: "surface", surface: "side" }, "surface:side"),
    tab("research", { kind: "surface", surface: "research", runId: "r1" }, "surface:research:r1"),
    tab("bogus", { kind: "surface", surface: "terminal" }, "surface:terminal"),
    tab("no-run", { kind: "surface", surface: "research" }, "surface:research:undefined"),
  ];
  // biome-ignore lint/suspicious/noExplicitAny: saved data is untrusted by design
  const raw = serializeTabSession({ tabs: tabs as any, chat: "single:a", chats: {}, open: true, activeTabId: "files", fullView: false, floating: false });
  const restored = parseTabSession(raw);
  assert.deepEqual(
    restored.tabs.map((restoredTab) => [restoredTab.id, restoredTab.openKey]),
    [["files", "surface:files"], ["plan", "surface:plan"], ["side", "surface:side"], ["research", "surface:research:r1"]],
  );
});

test("Studio views hide the address bar and bookmarks, which are for pages", () => {
  const panel = readFileSync(new URL("../src/features/browser/browser-panel.tsx", import.meta.url), "utf8");
  assert.match(panel, /\(floating \|\| surfaceShown\) && "!hidden"/);
  // Not the new tab: the toolbar's default is to show there.
  assert.match(panel, /floatingFileControls \|\| floating \|\| activeEntry\?\.kind === "surface" \? null : \(\s*<BookmarksBar/);
  // With the toolbar hidden its Downloads button has nowhere to point, so a finished file is a toast.
  assert.match(panel, /<WebToolbar tab=\{activeTab\} visible=\{active && !floating && !surfaceShown\} \/>/);
});

test("the header's corner button opens the side panel and run settings sit where the browser button was", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const runSettings = page.indexOf('aria-label={t("chatPage.runSettingsButton")}');
  const research = page.indexOf('aria-label={t("chatPage.openResearchActivity")}');
  const panel = page.indexOf("{panelToggleInSettings ? null : panelToggle}");
  assert.ok(runSettings > 0 && runSettings < research && research < panel);
  // Open run settings at the window edge carry the side panel button, still rightmost.
  assert.match(page, /panelToggle=\{panelToggleInSettings \? panelToggle : null\}/);
  assert.match(page, /aria-pressed=\{settingsOpen\}\s*data-run-settings-toggle=""/);
  const toggle = readSrc("features/browser/browser-toggle.tsx");
  assert.match(toggle, /useBrowserStore\.getState\(\)\.openPanel\(\);/);
  assert.match(toggle, /onClick=\{\(\) => showPanel\(\)\}/);
  // The run settings panel's old pair: open with the aligned-right layout, close with the panel glyph.
  assert.match(toggle, /icon=\{panelOnLeft \? LayoutAlignLeftIcon : LayoutAlignRightIcon\}/);
  assert.match(readSrc("features/browser/browser-panel.tsx"), /icon=\{chatOnRight \? PanelLeftIcon : PanelRightIcon\}/);
});

test("the panel keeps a way to the run settings", () => {
  assert.match(
    readSrc("features/chat/workspace-surfaces.tsx"),
    /usePanelRunSettings\.setState\(\{\s*open: \(\) => \{[\s\S]*?setSettingsPanelOpen\(true\);/,
  );
  assert.match(readSrc("features/browser/surface-tab.tsx"), /id: "runSettings",[\s\S]*?label: t\("browser\.surfaces\.runSettings"\),[\s\S]*?run: openRunSettings,/);
  // Not in the button's hover menu: the run settings button sits right beside it.
  assert.doesNotMatch(readSrc("features/browser/browser-toggle.tsx"), /runSettings/);
});

test("an empty tab draws the address bar large and the toolbar's copy leaves focus to it", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  assert.match(panel, /const surfaceShown = activeEntry\?\.kind === "surface" \|\| activeEntry\?\.kind === "newtab";/);
  assert.match(panel, /if \(!input \|\| \(!hero && tab && currentEntry\(tab\)\.kind === "newtab"\)\) return;/);
  assert.match(readSrc("features/browser/new-tab-page.tsx"), /\{Search \? <Search tabId=\{tabId\} \/> : null\}/);
});

test("with the side panel open, run settings open as a popover from the header button", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /const settingsDockable = browserDocked && !browserFullView && chatActive;/);
  assert.match(page, /\{threadPane\}\s*<div\s*ref=\{setSettingsDockSlot\}\s*data-run-settings-dock=""/);
  // The header button stays put while the popover hangs from it.
  assert.match(page, /\{settingsOpen && !isCompactLayout && !settingsDockTaken \? null : \(/);
  const sheet = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(sheet, /return dockSlot \? createPortal\(aside, dockSlot\) : aside;/);
  assert.match(sheet, /\{open && !dockSlot \? \(\s*<PanelResizeHandle/);
  assert.match(sheet, /if \(!open \|\| isCompact \|\| !dockSlot\) return;[\s\S]*?document\.addEventListener\("pointerdown", outside, true\);/);
  assert.match(sheet, /if \(!open \|\| isCompact \|\| dockSlot \|\| !panel\) return;/);
});

test("the panel button's menu offers tabs and views, and right-clicking + offers them too", () => {
  const toggle = readSrc("features/browser/browser-toggle.tsx");
  assert.match(toggle, /<SurfaceMenuItems \/>\s*<DropdownMenuItem onSelect=\{showBrowser\}>/);
  assert.match(toggle, /const page = \[\.\.\.chatTabs\(state\)\]\.reverse\(\)\.find\(\(tab\) => currentEntry\(tab\)\.kind === "web"\);/);
  const panel = readSrc("features/browser/browser-panel.tsx");
  assert.match(panel, /<NewTabContextMenu>\s*<IconButton label=\{t\("browser\.newTab"\)\} onClick=\{newTab\}/);
  assert.match(panel, /<SurfaceContextItem id="side" \/>\s*<ContextMenuItem onSelect=\{\(\) => useBrowserStore\.getState\(\)\.newTab\(\)\}>/);
});

test("only the active blank tab's search takes a focus request", () => {
  assert.match(
    readSrc("features/browser/browser-panel.tsx"),
    /if \(hero && tab && useBrowserStore\.getState\(\)\.activeTabId !== tab\.id\) return;\s*handledFocusSequence = focusSequence;/,
  );
});

test("the panel's content fades in as its width opens, never after an empty column", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /panel\.resize\([\s\S]{0,200}?\);\s*\/\/[^\n]*\n\s*if \(showContextPanel\) setIsArtifactSurfaceVisible\(true\);/);
  assert.doesNotMatch(page, /ARTIFACT_SURFACE_POP_DELAY_MS/);
});

test("the panel button keeps its place as the panel or run settings open", () => {
  const inset = "var(--thread-scrollbar-gutter,10px)+2px*var(--ui-space-scale,1)";
  assert.ok(readSrc("features/chat/chat-page.tsx").includes("pr-[calc(2px*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset"));
  assert.ok(readSrc("features/browser/browser-panel.tsx").includes(`pr-[calc(${inset}+var(--studio-chat-header-right-inset`));
  assert.ok(readSrc("features/browser/browser-panel.tsx").includes("pt-[calc(2*var(--studio-chat-header-padding-top,11px)+var(--studio-chat-control-height,33px)-var(--studio-chat-header-height,48px))]"));
  assert.ok(readSrc("features/chat/chat-settings-sheet.tsx").includes(`pr-[calc(${inset})]`));
});

test("To-dos live in Activity, Research opens from its run, and empty views stay off the grid", () => {
  assert.match(readSrc("features/browser/surfaces.ts"), /export const SURFACE_ORDER: readonly SurfaceId\[\] = \["activity", "files", "edits", "side"\];/);
  const activity = readSrc("features/chat/components/activity.tsx");
  assert.match(activity, /\{plan \? <PlanSection items=\{plan\} running=\{planRunning\} \/> : null\}/);
  const surfaces = readSrc("features/chat/workspace-surfaces.tsx");
  assert.match(surfaces, /return tools \|\| plan \|\| research \? ACTIVITY : null;/);
  assert.match(surfaces, /useShortcut\("openSidePanelPlan", openView\(ACTIVITY\), viewShortcut\(plan\)\);/);
  assert.match(readSrc("features/browser/surface-tab.tsx"), /\{\(tile\) => \(tile\.open \? <Tile tile=\{tile\} \/> : null\)\}/);
  const summary = readSrc("features/chat/components/chat-summary.tsx");
  assert.match(summary, /<SourcesSection onJump=\{onJump\} onClose=\{onClose\} \/>\s*<ActivitySection onClose=\{onClose\} \/>/);
});
