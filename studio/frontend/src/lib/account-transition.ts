// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RUNTIME_REPAIR_KEY } from "../hooks/runtime-repair-history.ts";
import { USER_STOPPED_KEY } from "../hooks/server-stop-intent.ts";
import { SYSTEM_LANGUAGES_STORAGE_KEY } from "../i18n/system-languages.ts";
import { BROWSER_ACCOUNT_KEY } from "./browser-account-key.ts";
import { clearNativeBrowsingData } from "./native-browser-clear.ts";

export { BROWSER_ACCOUNT_KEY } from "./browser-account-key.ts";
export const BROWSER_ACCOUNT_FENCE_KEY = "unsloth.browser-account.fence.v1";
export const ACCOUNT_FENCE_TIMEOUT_MS = 10_000;

let transitionPending = false;
export function accountTransitionPending(checkPage = false): boolean {
  if (transitionPending) return true;
  if (!checkPage || typeof window === "undefined" || !watchedBrowsers.has(window)) return false;
  // A queued benchmark lookup can resume before the storage events arrive.
  // Read the fence and marker together with the token, even on a retry.
  const initial = watchedBrowsers.get(window);
  if (initial === undefined) return true;
  let current: string | null;
  try {
    const storage = window.localStorage;
    if (storage.getItem(BROWSER_ACCOUNT_FENCE_KEY)) return true;
    current = storage.getItem(BROWSER_ACCOUNT_KEY);
  } catch {
    return true;
  }
  if (current === initial) return false;
  if (!continuesBrowserAccount(initial, current)) return true;
  // A legacy username can acquire its immutable ID without reloading.
  watchedBrowsers.set(window, current);
  return false;
}
export const OWNER_BROWSER_ACCOUNT = "unsloth";

export const APPEARANCE_KEY = "unsloth_appearance_customization";

const CHAT_PREFERENCES_KEY = "unsloth_chat_preferences";
// No credentials, drafts or chat content here.
const ACCOUNT_CHAT_PREFERENCES_PREFIX = "unsloth.account-chat-preferences.v1:";

function chatPreferencesKey(account: MarkedAccount): string {
  const identity = isOwnerAccount(account)
    ? ["id", "owner"]
    : account.accountId
      ? ["id", account.accountId]
      : ["username", account.username];
  return ACCOUNT_CHAT_PREFERENCES_PREFIX + JSON.stringify(identity);
}

function switchChatPreferences(
  storage: Storage,
  previous: MarkedAccount,
  next: MarkedAccount,
): void {
  try {
    const current = storage.getItem(CHAT_PREFERENCES_KEY);
    const saved = storage.getItem(chatPreferencesKey(next));
    if (current === null) {
      if (storage.getItem(chatPreferencesKey(previous)) !== null)
        storage.removeItem(chatPreferencesKey(previous));
    } else storage.setItem(chatPreferencesKey(previous), current);
    if (saved === null && current !== null) storage.removeItem(CHAT_PREFERENCES_KEY);
    else if (saved !== null) storage.setItem(CHAT_PREFERENCES_KEY, saved);
  } catch {
    storage.removeItem(CHAT_PREFERENCES_KEY);
  }
}

/** Never add credentials, content, model choices or profile data. */
export const ACCOUNT_CHROME_KEYS = new Set([
  "theme",
  "palette",
  APPEARANCE_KEY,
  "unsloth_locale",
  "sidebar_pinned",
  "sidebar_width",
  "chat_settings_width",
  "unsloth_sidebar_navigate_open",
  "unsloth_settings_active_tab",
  "unsloth_loaded_models_collapsed",
  "unsloth_loaded_models_dismissed",
  "unsloth-rag-preview-width",
  "unsloth_holiday",
  "unsloth_window_material",
  SYSTEM_LANGUAGES_STORAGE_KEY,
]);
export const ACCOUNT_CHROME_PREFIXES = [
  "unsloth_web_update_dismissed:",
] as const;
export const TEMPORARY_CHAT_PREFIX = "unsloth_temporary_chat:";
export const ACCOUNT_KEYED_PREFIXES = [
  TEMPORARY_CHAT_PREFIX,
  "unsloth_scheduled_tasks_seen:",
  "unsloth_scheduled_tasks_unseen:",
  "unsloth_model_picker_intro_dismissed:",
  "unsloth_plus_menu_intro_dismissed:",
  "unsloth_side_panel_intro_dismissed:",
  "unsloth_create_news_seen:",
  "unsloth_plus_menu_hint:",
] as const;
export const ACCOUNT_SESSION_CHROME_KEYS = new Set([USER_STOPPED_KEY]);
export const DRAFT_FILES_DATABASE = "unsloth-chat-draft-files";
export const SIDE_CHATS_DATABASE = "unsloth-side-chats";

export const ACCOUNT_DATABASES = [
  // Legacy store: its one-shot import would leak threads to the next account.
  "unsloth-chat",
  DRAFT_FILES_DATABASE,
  SIDE_CHATS_DATABASE,
] as const;

export type AccountTransitionBrowser = Pick<
  Window,
  "localStorage" | "sessionStorage" | "indexedDB" | "location"
>;

export type BrowserAccount = { username: string; accountId?: string | null };

const ACCOUNT_ID_MARKER_PREFIX = "account:";

/** Must match auth/storage.py: casefolded [a-z0-9_-]{3,32}. */
export function normalizeAccountUsername(username: string): string {
  return username.trim().toLowerCase();
}

export function browserAccountMarker(account: BrowserAccount | string): string {
  const identity: BrowserAccount =
    typeof account === "string" ? { username: account } : account;
  const username = normalizeAccountUsername(identity.username);
  if (!username) throw new Error("Missing account username.");
  return identity.accountId
    ? `${ACCOUNT_ID_MARKER_PREFIX}${identity.accountId}:${username}`
    : username;
}

export function browserAccountKey(
  storage: Pick<Storage, "getItem"> | null = typeof window === "undefined"
    ? null
    : window.localStorage,
): string {
  const account = parseAccountMarker(
    storage?.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT,
  );
  return isOwnerAccount(account) ? "owner" : (account.accountId ?? account.username);
}

export function accountDatabaseName(
  name: string,
  storage: Pick<Storage, "getItem"> | null = typeof window === "undefined"
    ? null
    : window.localStorage,
): string {
  const account = browserAccountKey(storage);
  return account === "owner" ? name : `${name}:${account}`;
}

type MarkedAccount = { accountId: string | null; username: string };
function isOwnerAccount(account: MarkedAccount): boolean {
  return (
    account.accountId === "owner" ||
    (!account.accountId && account.username === OWNER_BROWSER_ACCOUNT)
  );
}
function parseAccountMarker(marker: string): MarkedAccount {
  const legacy = {
    accountId: null,
    username: normalizeAccountUsername(marker),
  };
  if (!marker.startsWith(ACCOUNT_ID_MARKER_PREFIX)) return legacy;
  const qualified = marker.slice(ACCOUNT_ID_MARKER_PREFIX.length);
  const separator = qualified.indexOf(":");
  if (separator <= 0 || separator === qualified.length - 1) return legacy;
  return {
    accountId: qualified.slice(0, separator),
    username: normalizeAccountUsername(qualified.slice(separator + 1)),
  };
}

function isSameAccount(previous: MarkedAccount, next: MarkedAccount): boolean {
  if (previous.accountId && next.accountId)
    return previous.accountId === next.accountId;
  return previous.username === next.username;
}

/** A page may learn its immutable ID, but must never fall back to a reusable username. */
export function continuesBrowserAccount(initial: string | null, current: string | null): boolean {
  if (current === null) return initial === null;
  const previous = parseAccountMarker(initial ?? OWNER_BROWSER_ACCOUNT);
  const next = parseAccountMarker(current);
  return !(previous.accountId && !next.accountId) && isSameAccount(previous, next);
}

export function sameBrowserAccount(
  since: string | null,
  storage: Pick<Storage, "getItem"> = window.localStorage,
): boolean {
  return isSameAccount(
    parseAccountMarker(since ?? OWNER_BROWSER_ACCOUNT),
    parseAccountMarker(storage.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT),
  );
}

export function resetFullAccessForMultiUser(storage: Storage): void {
  if (storage.getItem("unsloth_chat_permission_mode") === "full") {
    storage.setItem("unsloth_chat_permission_mode", "auto");
  }
  storage.removeItem("unsloth_chat_full_access_saved");
}

const IMPORTED_FONT_SELECTIONS = [
  "uiFont",
  "headingFont",
  "chatFont",
  "codeFont",
] as const;

function purgeImportedFonts(storage: Storage): void {
  const raw = storage.getItem(APPEARANCE_KEY);
  if (!raw?.includes("importedFonts")) return;
  let parsed: {
    state?: { customization?: Record<string, unknown> };
    customization?: Record<string, unknown>;
  };
  try {
    parsed = JSON.parse(raw);
  } catch {
    storage.removeItem(APPEARANCE_KEY);
    return;
  }
  const customization = parsed?.state?.customization ?? parsed?.customization;
  const fonts = customization?.importedFonts;
  if (!customization || !Array.isArray(fonts) || fonts.length === 0) return;
  const names = new Set(
    fonts.map((font) => (font as { name?: unknown } | null)?.name),
  );
  customization.importedFonts = [];
  for (const field of IMPORTED_FONT_SELECTIONS) {
    if (names.has(customization[field])) customization[field] = null;
  }
  storage.setItem(APPEARANCE_KEY, JSON.stringify(parsed));
}

function clearAccountSessionStorage(browser: AccountTransitionBrowser): void {
  try {
    const storage = browser.sessionStorage;
    const keys = Array.from({ length: storage.length }, (_, index) =>
      storage.key(index),
    );
    for (const key of keys) {
      if (!key || ACCOUNT_SESSION_CHROME_KEYS.has(key)) continue;
      storage.removeItem(key);
    }
  } catch {
    // Unreadable sessionStorage never fails sign-in.
  }
}

function deleteAccountDatabase(
  indexedDB: IDBFactory,
  name: string,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.deleteDatabase(name);
    request.onsuccess = () => resolve();
    request.onerror = () =>
      reject(request.error ?? new Error("Could not clear account data."));
    request.onblocked = () =>
      reject(
        new Error(
          "Close other Unsloth tabs and retry signing in to clear the previous account's data.",
        ),
      );
  });
}

/** Run before publishing tokens; only a failed clear fails the switch; marker last. */
export async function transitionBrowserAccount(
  account: BrowserAccount | string,
  postAuthRoute: string,
  commitSession: () => void,
  browser: AccountTransitionBrowser = window,
  // Must close pages and keep them closed, so none writes old data back.
  clearSiteData: () => Promise<void> = clearNativeBrowsingData,
): Promise<boolean> {
  const marker = browserAccountMarker(account);
  const storage = browser.localStorage;
  const previous = parseAccountMarker(
    storage.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT,
  );
  const next = parseAccountMarker(marker);
  const changed = !isSameAccount(previous, next);
  if (changed) {
    // First: if it fails, this account's data must stay intact.
    await clearSiteData();
    await Promise.all(
      ACCOUNT_DATABASES.map((name) =>
        deleteAccountDatabase(browser.indexedDB, name),
      ),
    );
    // No await from here to the marker: another tab could store its drafts again.
    const keys = Array.from({ length: storage.length }, (_, index) =>
      storage.key(index),
    );
    for (const key of keys) {
      if (
        !key ||
        key === BROWSER_ACCOUNT_KEY ||
        key === CHAT_PREFERENCES_KEY ||
        key.startsWith(ACCOUNT_CHAT_PREFERENCES_PREFIX) ||
        ACCOUNT_CHROME_KEYS.has(key) ||
        key === RUNTIME_REPAIR_KEY ||
        ACCOUNT_CHROME_PREFIXES.some((prefix) => key.startsWith(prefix)) ||
        ACCOUNT_KEYED_PREFIXES.some((prefix) => key.startsWith(prefix))
      )
        continue;
      if (key.startsWith("unsloth") || key.startsWith("chat-draft"))
        storage.removeItem(key);
    }
    purgeImportedFonts(storage);
    clearAccountSessionStorage(browser);
  }
  // Fence before tokens so peers send nothing under new credentials.
  if (changed) storage.setItem(BROWSER_ACCOUNT_FENCE_KEY, marker);
  commitSession();
  if (storage.getItem(BROWSER_ACCOUNT_KEY) !== marker)
    storage.setItem(BROWSER_ACCOUNT_KEY, marker);
  if (changed) switchChatPreferences(storage, previous, next);
  if (changed) storage.removeItem(BROWSER_ACCOUNT_FENCE_KEY);
  if (changed) browser.location.replace(postAuthRoute);
  return changed;
}

const watchedBrowsers = new WeakMap<Window, string | null | undefined>();
export function installAccountTransitionListener(
  browser: Window = window,
): void {
  if (watchedBrowsers.has(browser)) return;
  try {
    watchedBrowsers.set(browser, browser.localStorage.getItem(BROWSER_ACCOUNT_KEY));
  } catch {
    // Storage may be unavailable. Keep the listener, but do not mix sessions.
    watchedBrowsers.set(browser, undefined);
  }
  let reloading = false;
  let fenceTimer: ReturnType<typeof setTimeout> | null = null;
  const reload = () => {
    if (reloading) return;
    reloading = true;
    if (fenceTimer !== null) clearTimeout(fenceTimer);
    clearAccountSessionStorage(browser);
    browser.location.reload();
  };
  browser.addEventListener("storage", (event) => {
    if (reloading || event.newValue === null) return;
    if (event.storageArea && event.storageArea !== browser.localStorage) return;
    if (event.key === BROWSER_ACCOUNT_FENCE_KEY) {
      const current = parseAccountMarker(
        browser.localStorage.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT,
      );
      if (isSameAccount(current, parseAccountMarker(event.newValue))) return;
      transitionPending = true;
      if (fenceTimer === null) fenceTimer = setTimeout(reload, ACCOUNT_FENCE_TIMEOUT_MS);
      return;
    }
    if (event.key !== BROWSER_ACCOUNT_KEY) return;
    const previous = parseAccountMarker(
      event.oldValue ?? OWNER_BROWSER_ACCOUNT,
    );
    if (isSameAccount(previous, parseAccountMarker(event.newValue))) {
      // Remember an upgrade even if this tab has not sent a request since sign-in.
      const initial = watchedBrowsers.get(browser);
      if (initial !== undefined && continuesBrowserAccount(initial, event.newValue))
        watchedBrowsers.set(browser, event.newValue);
      return;
    }
    reload();
  });
}
