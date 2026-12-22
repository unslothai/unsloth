// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The active tab as a find-bar target: a page is matched by the frame script or the native view's own
// find, an open file by find-file.ts.

import {
  EMPTY_FIND_RESULT,
  type FindTargetResult,
  notifyFindTargets,
  registerFindTarget,
} from "@/features/find-in-page";
import { contentRoot } from "./annotate-place";
import { type FileFind, findInFile } from "./find-file";
import { focusPage, focusPanel, hasNativeView, nativeFind, refreshCoveredPage } from "./native-view";
import { sendFrameCommand } from "./page-frame";
import { shownAs } from "./shown-as";
import { type BrowserTab, currentEntry, useBrowserStore } from "./store";

export const BROWSER_FIND_TARGET = "browser";

let query = "";
let searchedTabId: string | null = null;
let result: FindTargetResult = EMPTY_FIND_RESULT;

function activeTab(): BrowserTab | undefined {
  const { tabs, activeTabId } = useBrowserStore.getState();
  return tabs.find((tab) => tab.id === activeTabId);
}

const isPage = (tab: BrowserTab): boolean => currentEntry(tab).kind === "web" && !tab.documentType;

const modeOf = (tab: BrowserTab) => useBrowserStore.getState().fileViews[tab.id]?.mode;

/** What a search of the tab covers; a new one starts over. Null when there is nothing to search. */
function searched(tab: BrowserTab | undefined): string | null {
  if (!tab) return null;
  if (isPage(tab)) return `${tab.id} page`;
  const shown = shownAs(tab, modeOf(tab));
  const entry = currentEntry(tab);
  return shown.searchable ? `${tab.id} ${shown.view} ${entry.kind === "file" ? entry.fileId : tab.reloadKey}` : null;
}

let fileFind: FileFind | null = null;

function searchFile(tab: BrowserTab | undefined): void {
  fileFind?.stop();
  fileFind = null;
  if (!query || !tab || isPage(tab) || searched(tab) === null) return;
  const page = document.querySelector('[data-slot="browser-panel"] [data-browser-page]');
  if (!page) return;
  fileFind = findInFile(contentRoot(page), query, shownAs(tab, modeOf(tab)).kind === "code", setResult);
}

function setResult(next: FindTargetResult): void {
  if (next.count === result.count && next.active === result.active && next.capped === result.capped) return;
  result = next;
  notifyFindTargets();
}

function nativeStep(tabId: string, backwards: boolean): void {
  const asked = query;
  void nativeFind(tabId, asked, backwards).then((found) => {
    // The native view walks matches without counting them: null keeps the walk open.
    if (asked === query && searchedTabId === tabId) setResult({ count: found ? null : 0, active: found ? 0 : -1 });
    refreshCoveredPage(tabId);
  });
}

function run(): void {
  const tab = activeTab();
  const tabId = tab && isPage(tab) ? tab.id : null;
  if (searchedTabId && searchedTabId !== tabId) sendFrameCommand(searchedTabId, { command: "find", query: "" });
  searchedTabId = query ? tabId : null;
  searchFile(tab);
  if (fileFind) return;
  if (!tabId || !query) {
    if (tabId) sendFrameCommand(tabId, { command: "find", query: "" });
    setResult(EMPTY_FIND_RESULT);
    return;
  }
  if (hasNativeView(tabId)) nativeStep(tabId, false);
  else if (!sendFrameCommand(tabId, { command: "find", query })) setResult(EMPTY_FIND_RESULT);
}

export function receiveFindResult(tabId: string, count: number, active: number): void {
  if (tabId === searchedTabId && query) setResult({ count, active });
}

export function pageLoadedForFind(tabId: string): void {
  if (query && tabId === activeTab()?.id) run();
}

export function registerBrowserFind(panel: () => HTMLElement | null): () => void {
  // Text takes no focus, so a press on it leaves the keys with <body>: the last press says where the
  // reader is, and so does a file just opened.
  let here = false;
  const onPress = (event: PointerEvent) => {
    here = event.target instanceof Node && panel()?.contains(event.target) === true;
  };
  window.addEventListener("pointerdown", onPress, true);
  const contains = (node: Node) =>
    panel()?.contains(node) === true || (here && !(node instanceof Element && node.matches("input, textarea, [contenteditable]")));
  const unregister = registerFindTarget({
    id: BROWSER_FIND_TARGET,
    available: () => searched(activeTab()) !== null,
    contains,
    search: (next) => {
      query = next;
      run();
    },
    step: (delta) => {
      if (fileFind) {
        fileFind.step(delta);
        return;
      }
      if (!searchedTabId || !query) return;
      if (hasNativeView(searchedTabId)) nativeStep(searchedTabId, delta < 0);
      else sendFrameCommand(searchedTabId, { command: "findStep", delta });
    },
    result: () => result,
    // The app menu's chord while the native page has the keys.
    takeFocus: () => {
      const tab = activeTab();
      if (!tab || !isPage(tab) || !hasNativeView(tab.id) || document.hasFocus()) return false;
      void focusPanel(tab.id);
      return true;
    },
    returnFocus: () => {
      const tab = activeTab();
      if (tab) focusPage(tab.id);
    },
  });
  // Another tab, or a page turning into a document, moves or drops the search.
  let shown = searched(activeTab());
  const unsubscribe = useBrowserStore.subscribe((state, previous) => {
    if (state.openSequence !== previous.openSequence && state.open) here = true;
    const now = searched(activeTab());
    if (now === shown) return;
    shown = now;
    notifyFindTargets();
    // Once the new view is drawn.
    if (query) requestAnimationFrame(run);
  });
  return () => {
    window.removeEventListener("pointerdown", onPress, true);
    fileFind?.stop();
    fileFind = null;
    unsubscribe();
    unregister();
  };
}
