// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports
import { useBrowserPrefsStore } from "@/features/browser/prefs-store";
// eslint-disable-next-line no-restricted-imports
import { useMaterialStore } from "@/features/chat-background/material";
// eslint-disable-next-line no-restricted-imports
import { startChatBackgroundSync } from "@/features/chat-background/sync";
// eslint-disable-next-line no-restricted-imports
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
// eslint-disable-next-line no-restricted-imports
import { useGlobalSystemPromptStore } from "@/features/chat/stores/global-system-prompt-store";
// eslint-disable-next-line no-restricted-imports
import { usePlusMenuPrefsStore } from "@/features/chat/stores/plus-menu-prefs-store";
import {
  accountTransitionPending,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "@/lib/account-transition";
import { getSpellCheck, setSpellCheck, subscribeSpellCheck } from "@/lib/spellcheck";
import {
  getTimeFormat,
  setTimeFormat,
  subscribeTimeFormat,
  type TimeFormat,
} from "@/lib/time-format";
import { useEffect } from "react";
import {
  type ClientPreferencesChanges,
  loadClientPreferences,
  saveClientPreferences,
} from "../api/device-sync";
import {
  INTERFACE_SCALE_RANGE,
  useInterfaceScaleStore,
} from "../stores/interface-scale-store";
import {
  applyRemoteOverrides,
  useKeyboardShortcutsStore,
} from "../stores/keyboard-shortcuts-store";
import {
  addPending,
  clearSent,
  forcedFields,
  markPending,
  type Pending,
  type PendingFields,
  PENDING_SECTIONS,
  readPending,
} from "../lib/client-prefs-pending";

const PUSH_DEBOUNCE_MS = 800;

type Prefs = Record<string, unknown>;

function prefsOf(state: object, skip?: ReadonlySet<string>): Prefs {
  return Object.fromEntries(
    Object.entries(state).filter(
      ([key, value]) => typeof value !== "function" && !skip?.has(key),
    ),
  );
}

export function prefsFromRemote(remote: Prefs, defaults: Prefs): Prefs {
  return Object.fromEntries(
    Object.entries(remote).filter(([key, value]) => {
      const fallback = defaults[key];
      return (
        key in defaults &&
        value !== null &&
        Array.isArray(value) === Array.isArray(fallback) &&
        typeof value === typeof fallback
      );
    }),
  );
}

const LOCAL_BROWSER_PREFS = new Set(["chatSide", "dockWidth"]);
// The notification needs this browser's permission; the files panel is layout state.
const LOCAL_CHAT_PREFS = new Set(["notifyWhenReplyFinishes", "filesPanelCollapsed"]);
// Whether native vibrancy worked and whether this route is in scope belong to this window.
const LOCAL_MATERIAL = new Set(["nativeFailed", "here"]);

type Section = {
  field: keyof ClientPreferencesChanges;
  fallback: unknown;
  read: () => unknown;
  apply: (remote: unknown) => void;
  /** Runs once the account record is applied, as a normal change, so what it changes syncs back. */
  afterLoad?: (remote: unknown) => void;
  subscribe: (listener: () => void) => () => void;
};

type PersistedStore<S> = {
  getState: () => S;
  getInitialState: () => S;
  setState: (state: Partial<S>) => void;
  subscribe: (listener: () => void) => () => void;
  persist: {
    getOptions: () => { merge?: (persisted: unknown, current: S) => S };
  };
};

function storeSection<S extends object>(
  field: Section["field"],
  store: PersistedStore<S>,
  skip?: ReadonlySet<string>,
  afterLoad?: Section["afterLoad"],
): Section {
  const fallback = prefsOf(store.getInitialState(), skip);
  return {
    field,
    fallback,
    read: () => prefsOf(store.getState(), skip),
    apply: (remote) => {
      // merge() resets absent fields to defaults; a field the record lacks keeps this browser's value.
      const saved = {
        ...prefsOf(store.getState(), skip),
        ...prefsFromRemote(remote as Prefs, fallback),
      };
      const next =
        store.persist.getOptions().merge?.(saved, store.getState()) ?? saved;
      store.setState(prefsOf(next, skip) as Partial<S>);
    },
    afterLoad,
    subscribe: store.subscribe,
  };
}

function sections(): Record<keyof Pending, Section> {
  return {
    scale: {
      field: "interfaceScale",
      fallback: INTERFACE_SCALE_RANGE.default,
      read: () => useInterfaceScaleStore.getState().scale,
      apply: (remote) =>
        useInterfaceScaleStore.getState().setScale(remote as number),
      subscribe: useInterfaceScaleStore.subscribe,
    },
    browser: storeSection("browser", useBrowserPrefsStore, LOCAL_BROWSER_PREFS),
    chat: storeSection("chat", useChatPreferencesStore, LOCAL_CHAT_PREFS),
    plusMenu: storeSection("plusMenu", usePlusMenuPrefsStore, undefined, (remote) =>
      usePlusMenuPrefsStore.getState().upgradeSyncedLayout(remote),
    ),
    material: storeSection("material", useMaterialStore, LOCAL_MATERIAL),
    timeFormat: {
      field: "timeFormat",
      fallback: "system",
      read: getTimeFormat,
      apply: (remote) => setTimeFormat(remote as TimeFormat),
      subscribe: subscribeTimeFormat,
    },
    spellcheck: {
      field: "spellcheck",
      fallback: true,
      read: getSpellCheck,
      apply: (remote) => setSpellCheck(remote as boolean),
      subscribe: subscribeSpellCheck,
    },
    globalSystemPrompt: storeSection(
      "globalSystemPrompt",
      useGlobalSystemPromptStore,
    ),
    keyboardShortcuts: {
      field: "keyboardShortcuts",
      fallback: {},
      read: () => useKeyboardShortcutsStore.getState().overrides,
      apply: (remote) => applyRemoteOverrides(remote),
      subscribe: useKeyboardShortcutsStore.subscribe,
    },
  };
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

const isPrefs = (value: unknown): value is Prefs =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function changedFields(prev: unknown, next: unknown): PendingFields {
  if (!isPrefs(prev) || !isPrefs(next)) return true;
  return [...new Set([...Object.keys(prev), ...Object.keys(next)])].filter(
    (key) => !same(prev[key], next[key]),
  );
}

// With Glass on, style always equals material, so the two are sent and kept together.
function withStyle(fields: PendingFields, next: unknown): PendingFields {
  return fields !== true &&
    fields.includes("material") &&
    isPrefs(next) &&
    next.material !== "solid"
    ? addPending(fields, ["style"])
    : fields;
}

function pendingValue(value: unknown, fields: PendingFields): unknown {
  if (fields === true || !isPrefs(value)) return value;
  return Object.fromEntries(fields.filter((key) => key in value).map((key) => [key, value[key]]));
}

export function startClientPreferencesSync(): () => void {
  const all = sections();
  let loaded = false;
  let applying = false;
  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const touched = readPending();
  let edits = 0;
  let accountShortcuts: Prefs = {};
  const touch = (section: keyof Pending, fields: PendingFields = true) => {
    // A menu record without its layout stamp is read as pre-layout on the next load and reset.
    if (section === "plusMenu") fields = addPending(fields, ["layout"]);
    touched[section] = addPending(touched[section], fields);
    edits++;
    markPending([section], fields);
  };

  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  // Another tab's switch clears these keys and a queued request outlives this one's: neither is this account's.
  const switched = () => accountTransitionPending() || !sameBrowserAccount(account);

  let saving: Promise<void> = Promise.resolve();
  const pushAll = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      saving = saving
        .then(async () => {
          const sent = edits;
          const edited = PENDING_SECTIONS.filter(
            (section) => touched[section] !== false,
          );
          const masks = Object.fromEntries(
            edited.map((section) => [section, touched[section] as PendingFields]),
          );
          if (edited.length === 0 || switched()) return;
          const values = Object.fromEntries(
            edited.map((section) => {
              const current = all[section].read();
              const fields = masks[section];
              let value = pendingValue(current, fields);
              if (
                section === "keyboardShortcuts" &&
                isPrefs(current) &&
                isPrefs(value)
              ) {
                // A reset deletes the key locally and the account merge cannot delete,
                // so pending keys now absent are sent as null tombstones.
                const absent =
                  fields === true
                    ? Object.keys(accountShortcuts).filter(
                        (key) => accountShortcuts[key] != null && !(key in current),
                      )
                    : fields.filter((key) => !(key in current));
                if (absent.length > 0) {
                  value = {
                    ...value,
                    ...Object.fromEntries(absent.map((key) => [key, null])),
                  };
                }
              }
              return [all[section].field, value];
            }),
          );
          await saveClientPreferences(values);
          if (isPrefs(values.keyboardShortcuts)) {
            accountShortcuts = {
              ...accountShortcuts,
              ...values.keyboardShortcuts,
            };
          }
          if (edits === sent && !switched()) {
            for (const section of edited) touched[section] = false;
            clearSent(masks);
          }
        })
        .catch(() => undefined);
    }, PUSH_DEBOUNCE_MS);
  };

  const last = {} as Record<keyof Pending, unknown>;
  const stops = PENDING_SECTIONS.map((section) => {
    last[section] = all[section].read();
    return all[section].subscribe(() => {
      const next = all[section].read();
      // A reset or theme still sends its fields when this window already had those values.
      const forced = forcedFields(section);
      if (applying || (!forced && same(next, last[section]))) return;
      if (switched()) return;
      let fields = addPending(forced, changedFields(last[section], next));
      if (section === "material") fields = withStyle(fields, next);
      last[section] = next;
      if (fields !== true && fields.length === 0) return;
      touch(section, fields);
      if (loaded) pushAll();
    });
  });

  void loadClientPreferences()
    .then((remote) => {
      if (cancelled || switched()) return;
      loaded = true;
      applying = true;
      // Another window of this account may have marked fields since this one started.
      const shared = readPending();
      for (const section of PENDING_SECTIONS) {
        const value = remote[all[section].field];
        if (section === "keyboardShortcuts" && isPrefs(value)) {
          accountShortcuts = value;
        }
        const pending = shared[section]
          ? addPending(touched[section], shared[section])
          : touched[section];
        if (value != null && pending !== true) {
          all[section].apply(
            pending && isPrefs(value)
              ? Object.fromEntries(
                  Object.entries(value).filter(([key]) => !pending.includes(key)),
                )
              : value,
          );
        }
        last[section] = all[section].read();
      }
      applying = false;
      for (const section of PENDING_SECTIONS) {
        const value = remote[all[section].field];
        if (value != null && touched[section] !== true) all[section].afterLoad?.(value);
      }
      for (const section of PENDING_SECTIONS) {
        const value = remote[all[section].field];
        const local = last[section];
        const fallback = all[section].fallback;
        if (value == null) {
          if (!same(local, fallback)) touch(section);
        } else if (isPrefs(value) && isPrefs(local) && isPrefs(fallback)) {
          // A choice the record lacks is sent once; a later edit sends only its own field.
          const missing = Object.keys(local).filter(
            (key) => value[key] == null && !same(local[key], fallback[key]),
          );
          // The record never holds a Glass style without its material.
          if (
            section === "material" &&
            missing.includes("style") &&
            value.material == null &&
            !missing.includes("material")
          )
            missing.push("material");
          if (missing.length > 0) touch(section, withStyle(missing, local));
        }
      }
      if (PENDING_SECTIONS.some((section) => touched[section] !== false)) pushAll();
    })
    .catch(() => {
      loaded = true;
    });

  return () => {
    cancelled = true;
    clearTimeout(timer);
    for (const stop of stops) stop();
  };
}

export function useDeviceSettingsSync(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return;
    const stopBackground = startChatBackgroundSync();
    const stopPreferences = startClientPreferencesSync();
    return () => {
      stopPreferences();
      stopBackground();
    };
  }, [enabled]);
}
