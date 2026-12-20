// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: include the connection profile in browser account identity and cleanup.

// eslint-disable-next-line no-restricted-imports -- Leaf storage module; the auth barrel cycles here.
import {
  clearProfileSession,
  LOCAL_PROFILE_SESSION_KEYS,
  PROFILE_SESSION_STORAGE_PREFIX,
} from "../features/auth/profile-sessions.ts";
// eslint-disable-next-line no-restricted-imports -- Leaf storage module; the auth barrel cycles here.
import { CONNECTION_PROFILES_STORAGE_KEY } from "../features/auth/connection-profiles.ts";
import { RUNTIME_REPAIR_KEY } from "../hooks/runtime-repair-history.ts";
import { USER_STOPPED_KEY } from "../hooks/server-stop-intent.ts";
import { SYSTEM_LANGUAGES_STORAGE_KEY } from "../i18n/system-languages.ts";
import { BROWSER_ACCOUNT_KEY } from "./browser-account-key.ts";
import { clearNativeBrowsingData } from "./native-browser-clear.ts";

export { BROWSER_ACCOUNT_KEY } from "./browser-account-key.ts";
/** Written before a switch publishes new tokens, so peer tabs stop sending until the marker lands. */
export const BROWSER_ACCOUNT_FENCE_KEY = "unsloth.browser-account.fence.v1";
/** Last marker for each profile, so switching back restores its account-id-qualified key. */
export const PROFILE_ACCOUNT_MARKER_PREFIX = "unsloth.browser-account.profile.v1:";
export const ACCOUNT_FENCE_TIMEOUT_MS = 10_000;

let transitionPending = false;
export function accountTransitionPending(): boolean {
  return transitionPending;
}
export const OWNER_BROWSER_ACCOUNT = "unsloth";

export const APPEARANCE_KEY = "unsloth_appearance_customization";

const CHAT_PREFERENCES_KEY = "unsloth_chat_preferences";
// Only chat UI preferences survive here, never credentials, drafts or chat content.
const ACCOUNT_CHAT_PREFERENCES_PREFIX = "unsloth.account-chat-preferences.v1:";

function chatPreferencesKey(account: MarkedAccount): string {
  const identity = account.profileId !== null
    ? [
        "profile",
        account.profileId,
        account.accountId ? "id" : "username",
        account.accountId ?? account.username,
      ]
    : isOwnerAccount(account)
      ? ["id", "owner"]
      : account.accountId
        ? ["id", account.accountId]
        : ["username", account.username];
  return ACCOUNT_CHAT_PREFERENCES_PREFIX + JSON.stringify(identity);
}

/** Keep the active key compatible with the preference store, migrations and Reset preferences. */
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
    // Optional, so a full storage never fails a sign-in; defaults beat the previous account's.
    storage.removeItem(CHAT_PREFERENCES_KEY);
  }
}

/** Browser chrome only. Never add credentials, content, model choices or profile data. */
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
  // The OS's languages, not the account's: the spell check `--lang` survives a switch.
  SYSTEM_LANGUAGES_STORAGE_KEY,
]);
export const ACCOUNT_CHROME_PREFIXES = [
  "unsloth_web_update_dismissed:",
] as const;
/** Per-account bookkeeping records kept across sign-ins; never content, credentials or cross-account data. */
export const ACCOUNT_KEYED_PREFIXES = [
  "unsloth_scheduled_tasks_seen:",
  "unsloth_scheduled_tasks_unseen:",
  "unsloth_model_picker_intro_dismissed:",
  "unsloth_plus_menu_intro_dismissed:",
  "unsloth_plus_menu_hint:",
] as const;
/** Per-tab flags about the browser session, not the account. Never add content. */
export const ACCOUNT_SESSION_CHROME_KEYS = new Set([USER_STOPPED_KEY]);
/** Purged on an account change; durable stores are named per account (`accountDatabaseName`). */
export const ACCOUNT_DATABASES = [
  // Legacy store: its one-shot import would push these threads into the next account.
  "unsloth-chat",
] as const;

export type AccountTransitionBrowser = Pick<
  Window,
  "localStorage" | "sessionStorage" | "indexedDB" | "location"
>;

export type BrowserAccount = {
  username: string;
  accountId?: string | null;
  /** Undefined is the legacy local profile; remote hubs always supply their stable ID. */
  profileId?: string | null;
};

const ACCOUNT_ID_MARKER_PREFIX = "account:";
const PROFILE_ID_MARKER_PREFIX = "profile:";

/** Must match `auth/storage.py`: casefolded `[a-z0-9_-]{3,32}`. */
export function normalizeAccountUsername(username: string): string {
  return username.trim().toLowerCase();
}

export function browserAccountMarker(account: BrowserAccount | string): string {
  const identity: BrowserAccount =
    typeof account === "string" ? { username: account } : account;
  const username = normalizeAccountUsername(identity.username);
  if (!username) throw new Error("Missing account username.");
  const profileId = identity.profileId ?? null;
  if (profileId !== null && !profileId.trim()) {
    throw new Error("Missing connection profile ID.");
  }
  const accountMarker = identity.accountId
    ? `${ACCOUNT_ID_MARKER_PREFIX}${identity.accountId}:${username}`
    : username;
  return profileId === null
    ? accountMarker
    : `${PROFILE_ID_MARKER_PREFIX}${encodeURIComponent(profileId)}:${accountMarker}`;
}

/** The account as `owner` or a managed account's id, never a reusable username alone where the id is known. */
export function browserAccountKey(
  storage: Pick<Storage, "getItem"> | null = typeof window === "undefined"
    ? null
    : window.localStorage,
): string {
  const account = parseAccountMarker(
    storage?.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT,
  );
  if (account.profileId !== null) {
    return JSON.stringify([
      "profile",
      account.profileId,
      account.accountId ?? account.username,
    ]);
  }
  return isOwnerAccount(account) ? "owner" : (account.accountId ?? account.username);
}

/** The owner keeps the historical name; a managed account gets its own store. */
export function accountDatabaseName(
  name: string,
  storage: Pick<Storage, "getItem"> | null = typeof window === "undefined"
    ? null
    : window.localStorage,
): string {
  const account = browserAccountKey(storage);
  return account === "owner" ? name : `${name}:${account}`;
}

type MarkedAccount = {
  profileId: string | null;
  accountId: string | null;
  username: string;
};
function isOwnerAccount(account: MarkedAccount): boolean {
  return (
    account.profileId === null &&
    (account.accountId === "owner" ||
      (!account.accountId && account.username === OWNER_BROWSER_ACCOUNT))
  );
}
function parseAccountMarker(marker: string): MarkedAccount {
  let profileId: string | null = null;
  let accountMarker = marker;
  if (marker.startsWith(PROFILE_ID_MARKER_PREFIX)) {
    const qualified = marker.slice(PROFILE_ID_MARKER_PREFIX.length);
    const separator = qualified.indexOf(":");
    if (separator > 0 && separator < qualified.length - 1) {
      try {
        const parsedProfileId = decodeURIComponent(qualified.slice(0, separator));
        if (parsedProfileId.trim()) {
          profileId = parsedProfileId;
          accountMarker = qualified.slice(separator + 1);
        }
      } catch {
        // An unrecognized marker can only compare as another account.
      }
    }
  }
  const legacy = {
    profileId,
    accountId: null,
    username: normalizeAccountUsername(accountMarker),
  };
  if (!accountMarker.startsWith(ACCOUNT_ID_MARKER_PREFIX)) return legacy;
  const qualified = accountMarker.slice(ACCOUNT_ID_MARKER_PREFIX.length);
  const separator = qualified.indexOf(":");
  if (separator <= 0 || separator === qualified.length - 1) return legacy;
  return {
    profileId,
    accountId: qualified.slice(0, separator),
    username: normalizeAccountUsername(qualified.slice(separator + 1)),
  };
}

/** The username fallback cannot tell a recreated account apart; profiles never share identity. */
function isSameAccount(previous: MarkedAccount, next: MarkedAccount): boolean {
  if (previous.profileId !== next.profileId) return false;
  if (previous.accountId && next.accountId)
    return previous.accountId === next.accountId;
  return previous.username === next.username;
}

/** Whether `storage` still names the account `since` was taken from, across marker upgrades. */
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

/** An imported font is uploaded file bytes, not chrome. */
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
    // Unreadable session storage never fails a sign-in.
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

function profileMarkerKey(profileId: string | null): string {
  return PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify(profileId ?? "local");
}

/**
 * Retire the per-profile account bookkeeping for a removed connection
 * profile: its remembered browser-account marker and any chat-preference
 * snapshot keyed to it. The profile's session itself is cleared separately
 * via clearProfileSession. The current browser-account marker is left
 * alone: if the removed profile was selected, the local-fallback announce
 * that follows performs the full account switch (and reload) itself.
 * Never reloads or navigates, so removing a non-selected hub is silent.
 * Other profiles' markers and snapshots are untouched.
 */
export function clearProfileAccountState(
  profileId: string,
  storage: Pick<Storage, "getItem" | "removeItem" | "length" | "key"> | null =
    typeof window === "undefined" ? null : window.localStorage,
): void {
  if (!profileId.trim()) throw new Error("Missing connection profile ID.");
  if (!storage) return;
  storage.removeItem(profileMarkerKey(profileId));
  const keys = Array.from({ length: storage.length }, (_, index) =>
    storage.key(index),
  );
  for (const key of keys) {
    if (!key || !key.startsWith(ACCOUNT_CHAT_PREFERENCES_PREFIX)) continue;
    try {
      const identity: unknown = JSON.parse(
        key.slice(ACCOUNT_CHAT_PREFERENCES_PREFIX.length),
      );
      if (
        Array.isArray(identity) &&
        identity[0] === "profile" &&
        identity[1] === profileId
      ) {
        storage.removeItem(key);
      }
    } catch {
      // A malformed snapshot key is not this profile's; leave it alone.
    }
  }
}

/** Run before publishing tokens: only a failed clear fails the switch; the marker is published last. */
export async function transitionBrowserAccount(
  account: BrowserAccount | string,
  postAuthRoute: string,
  commitSession: () => void,
  browser: AccountTransitionBrowser = window,
  // Closes the open pages first and keeps them closed, so none writes old data back.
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
    // First, since it can fail: a failure then leaves this account's data intact.
    await clearScopedAccountData(storage, browser, clearSiteData, next);
  }
  // A remote sign-in replaces only that profile's old session, never another hub's saved session.
  if (changed && next.profileId !== null) {
    clearProfileSession(next.profileId, storage);
  }
  // Fence before tokens so peers send nothing under the new credentials.
  if (changed) storage.setItem(BROWSER_ACCOUNT_FENCE_KEY, marker);
  commitSession();
  if (storage.getItem(BROWSER_ACCOUNT_KEY) !== marker)
    storage.setItem(BROWSER_ACCOUNT_KEY, marker);
  storage.setItem(profileMarkerKey(next.profileId), marker);
  // After the marker: until then the active preferences stay the account it names, so a retry is safe.
  if (changed) switchChatPreferences(storage, previous, next);
  if (changed) storage.removeItem(BROWSER_ACCOUNT_FENCE_KEY);
  if (changed) browser.location.replace(postAuthRoute);
  return changed;
}

async function clearScopedAccountData(
  storage: Storage,
  browser: AccountTransitionBrowser,
  clearSiteData: () => Promise<void>,
  next: MarkedAccount,
  // A profile switch (unlike a sign-in) republishes nothing: the destination's own
  // saved session must survive the clear so switching back restores it.
  preserveDestinationSession: boolean = false,
): Promise<void> {
  await clearSiteData();
  const keys = Array.from({ length: storage.length }, (_, index) =>
    storage.key(index),
  );
  for (const key of keys) {
    if (
      !key ||
      key === BROWSER_ACCOUNT_KEY ||
      key === CHAT_PREFERENCES_KEY ||
      key.startsWith(ACCOUNT_CHAT_PREFERENCES_PREFIX) ||
      // Connection profiles are desktop settings, not account data: a sign-in or
      // profile switch must not delete the hubs the user saved.
      key === CONNECTION_PROFILES_STORAGE_KEY ||
      // Each profile's remembered marker lets a switch restore its real account key.
      key.startsWith(PROFILE_ACCOUNT_MARKER_PREFIX) ||
      // Other profiles keep their own sessions; the target's old session is cleared by the caller.
      key.startsWith(PROFILE_SESSION_STORAGE_PREFIX) ||
      // A remote sign-in must not retire the unrelated local profile's session, and
      // a profile switch back to this computer must not retire the very session it
      // is switching to: no sign-in follows to republish it.
      ((next.profileId !== null || preserveDestinationSession) &&
        LOCAL_PROFILE_SESSION_KEYS.some((sessionKey) => sessionKey === key)) ||
      ACCOUNT_CHROME_KEYS.has(key) ||
      // About this machine's install, not the account.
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
  await Promise.all(
    ACCOUNT_DATABASES.map((name) =>
      deleteAccountDatabase(browser.indexedDB, name),
    ),
  );
}

/**
 * Retire account-scoped browser state when the user picks another connection
 * profile. Unlike a sign-in, the destination profile's saved session survives:
 * switching back to a hub should restore the session it already holds.
 */
export async function switchBrowserAccountProfile(
  profileId: string | null,
  username: string,
  postAuthRoute: string,
  browser: AccountTransitionBrowser = window,
  clearSiteData: () => Promise<void> = clearNativeBrowsingData,
): Promise<boolean> {
  const storage = browser.localStorage;
  const fallbackMarker = browserAccountMarker({ profileId, username });
  const remembered = storage.getItem(profileMarkerKey(profileId));
  const marker = (() => {
    if (remembered === null) return fallbackMarker;
    const parsed = parseAccountMarker(remembered);
    return parsed.profileId === profileId ? remembered : fallbackMarker;
  })();
  const next = parseAccountMarker(marker);
  const previous = parseAccountMarker(
    storage.getItem(BROWSER_ACCOUNT_KEY) ?? OWNER_BROWSER_ACCOUNT,
  );
  if (isSameAccount(previous, next)) return false;
  // Stop this tab's requests immediately; the page reload below retires in-flight work.
  transitionPending = true;
  try {
    await clearScopedAccountData(storage, browser, clearSiteData, next, true);
  } catch (error) {
    transitionPending = false;
    throw error;
  }
  storage.setItem(BROWSER_ACCOUNT_FENCE_KEY, marker);
  storage.setItem(BROWSER_ACCOUNT_KEY, marker);
  storage.setItem(profileMarkerKey(profileId), marker);
  switchChatPreferences(storage, previous, next);
  storage.removeItem(BROWSER_ACCOUNT_FENCE_KEY);
  browser.location.replace(postAuthRoute);
  return true;
}

const watchedBrowsers = new WeakSet<Window>();
export function installAccountTransitionListener(
  browser: Window = window,
): void {
  if (watchedBrowsers.has(browser)) return;
  watchedBrowsers.add(browser);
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
      // Stop sending until the marker arrives; a switch that never finishes still reloads.
      transitionPending = true;
      if (fenceTimer === null) fenceTimer = setTimeout(reload, ACCOUNT_FENCE_TIMEOUT_MS);
      return;
    }
    if (event.key !== BROWSER_ACCOUNT_KEY) return;
    const previous = parseAccountMarker(
      event.oldValue ?? OWNER_BROWSER_ACCOUNT,
    );
    if (isSameAccount(previous, parseAccountMarker(event.newValue))) return;
    reload();
  });
}
