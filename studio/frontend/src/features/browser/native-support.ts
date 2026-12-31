// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { create } from "zustand";
import { isPrivateLanUrl } from "./address";
import { useBrowserAgentStore } from "./agent/agent-store";
import { siteAlwaysAllowed } from "./agent/permissions";
import { watchCaptureRules } from "./capture-sites-store";
import { useBrowserPrefsStore } from "./prefs-store";
import { currentEntry, setNativeWebHistory, useBrowserStore } from "./store";

/** Needs the desktop app's checking proxy, absent on macOS 13 and earlier. */
export const useNativeBrowser = create(() => ({ enabled: false }));

export async function callNative<T = void>(command: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(command, args);
}

const localOrigins = new Map<string, string>();

export async function grantLocalOrigin(tabId: string, url: string): Promise<void> {
  await callNative("browser_view_grant", { tabId, url });
  if (!useBrowserStore.getState().tabs.some((tab) => tab.id === tabId)) {
    await callNative("browser_view_close", { tabId, forgetLocal: true });
    return;
  }
  localOrigins.set(tabId, new URL(url).origin);
  watchLocalTabs();
}

export function localOriginGranted(tabId: string, url: string): boolean {
  try {
    return localOrigins.get(tabId) === new URL(url).origin;
  } catch {
    return false;
  }
}

let closeLocalView = (tabId: string): void => void callNative("browser_view_close", { tabId, forgetLocal: true }).catch(() => undefined);

export function setLocalViewCloser(close: (tabId: string) => void): void {
  closeLocalView = close;
}

const closedOrigins = new Map<string, string>();
const granting = new Map<string, Promise<void>>();

export function reopenClosedTab(): void {
  const { closed, chat, reopenTab } = useBrowserStore.getState();
  const origin = closedOrigins.get([...closed].reverse().find((item) => item.tab.chat === chat)?.tab.id ?? "");
  const tab = reopenTab();
  const entry = tab && currentEntry(tab);
  if (!tab || !origin || entry?.kind !== "web" || new URL(entry.url).origin !== origin) return;
  void grantBeforeOpening(tab.id, entry.url).catch(() => undefined);
}

/** Call as the tab is made: `localAccessReady` holds its page back until the grant lands. */
export function grantBeforeOpening(tabId: string, url: string): Promise<void> {
  const granted = grantLocalOrigin(tabId, url);
  const settled = granted.catch(() => undefined).then(() => void granting.delete(tabId));
  granting.set(tabId, settled);
  return granted;
}

export function localSiteAllowed(url: string): boolean {
  return isPrivateLanUrl(url) && siteAlwaysAllowed(url, useBrowserAgentStore.getState().permissions);
}

/** Its page must not open before its local address is allowed. Pages can't send a tab to the
 *  private network (`navigation_allowed`), so an address here was opened by the user or their agent. */
export async function localAccessReady(tabId: string, url: string): Promise<void> {
  await granting.get(tabId);
  if (!localOriginGranted(tabId, url) && localSiteAllowed(url)) await grantLocalOrigin(tabId, url);
}

let watching = false;

// Not at module scope, due to the chat import cycle.
function watchLocalTabs(): void {
  if (watching) return;
  watching = true;
  useBrowserStore.subscribe((state) => {
    for (const tabId of localOrigins.keys()) {
      const tab = state.tabs.find((tab) => tab.id === tabId);
      const entry = tab && currentEntry(tab);
      if (entry?.kind === "web" && localOriginGranted(tabId, entry.url)) continue;
      if (!tab) closedOrigins.set(tabId, localOrigins.get(tabId) ?? "");
      localOrigins.delete(tabId);
      if (!tab) void callNative("browser_view_close", { tabId, forgetLocal: true }).catch(() => undefined);
      else if (entry?.kind !== "web") closeLocalView(tabId);
    }
    for (const tabId of closedOrigins.keys()) {
      if (!state.closed.some((item) => item.tab.id === tabId)) closedOrigins.delete(tabId);
    }
  });
}

if (isTauri) {
  void callNative<boolean>("browser_view_supported")
    .then((supported) => {
      if (!supported) return;
      setNativeWebHistory(true);
      useNativeBrowser.setState({ enabled: true });
    })
    .catch(() => undefined);
  watchCaptureRules((rules) => callNative("browser_capture_rules_set", { rules }));
  const sendBlockAds = (enabled: boolean) => void callNative("browser_adblock_set", { enabled }).catch(() => undefined);
  sendBlockAds(useBrowserPrefsStore.getState().blockAds);
  useBrowserPrefsStore.subscribe((state, previous) => {
    if (state.blockAds !== previous.blockAds) sendBlockAds(state.blockAds);
  });
}

import { onNativeViewsClosed } from "@/lib/native-browser-clear";
onNativeViewsClosed(() => {
  localOrigins.clear();
  closedOrigins.clear();
});
export { clearNativeBrowsingData, nativeClearing, onNativeViewsClosed } from "@/lib/native-browser-clear";
