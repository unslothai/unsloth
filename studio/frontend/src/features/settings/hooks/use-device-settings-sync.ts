// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports
import { useBrowserPrefsStore } from "@/features/browser/prefs-store";
// eslint-disable-next-line no-restricted-imports
import { useMaterialStore } from "@/features/chat-background/material";
// eslint-disable-next-line no-restricted-imports
import { startChatBackgroundSync } from "@/features/chat-background/sync";
// eslint-disable-next-line no-restricted-imports
import {
  CHARACTER_PREFERENCE_DEFAULTS,
  useCharacterPreferences,
} from "@/features/characters/preferences-store";
// eslint-disable-next-line no-restricted-imports
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
// eslint-disable-next-line no-restricted-imports
import {
  type GlobalSystemPrompt,
  isEditingGlobalPrompt,
  useGlobalSystemPromptStore,
} from "@/features/chat/stores/global-system-prompt-store";
// eslint-disable-next-line no-restricted-imports
import { usePlusMenuPrefsStore } from "@/features/chat/stores/plus-menu-prefs-store";
import {
  accountDatabaseName,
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
  type ClientPreferences,
  type ClientPreferencesChanges,
  loadClientPreferences,
  PromptConflict,
  saveClientPreferences,
} from "../api/device-sync";
import {
  INTERFACE_SCALE_RANGE,
  useInterfaceScaleStore,
} from "../stores/interface-scale-store";
import {
  addPending,
  clearSent,
  forcedFields,
  markPending,
  type Pending,
  type PendingFields,
  PENDING_SECTIONS,
  readPending,
  RESET_PREFS,
  writePending,
} from "../lib/client-prefs-pending";

const PUSH_DEBOUNCE_MS = 800;
const LOAD_RETRY_INITIAL_MS = 1000;
const LOAD_RETRY_MAX_MS = 30_000;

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
const LOCAL_CHAT_PREFS = new Set(["notifyWhenReplyFinishes", "filesPanelCollapsed"]);
const LOCAL_MATERIAL = new Set(["nativeFailed", "here"]);
// Only exampleDialogue syncs: scheduled runs read it on the server.
const LOCAL_CHARACTER_PREFS = new Set(
  Object.keys(CHARACTER_PREFERENCE_DEFAULTS).filter((key) => key !== "exampleDialogue"),
);

type Section = {
  field: keyof ClientPreferencesChanges;
  fallback: unknown;
  read: () => unknown;
  apply: (remote: unknown) => void;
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
      // merge() resets absent fields, so fill those from this browser's values.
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
    characters: storeSection("characters", useCharacterPreferences, LOCAL_CHARACTER_PREFS),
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

function savedPrompt(value: Prefs | null, fallback?: GlobalSystemPrompt): GlobalSystemPrompt {
  return {
    systemPrompt: typeof value?.systemPrompt === "string" ? value.systemPrompt : fallback?.systemPrompt ?? "",
    systemVariables: typeof value?.systemVariables === "string" ? value.systemVariables : fallback?.systemVariables ?? "",
  };
}

export function accountWatch() {
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  return () => accountTransitionPending() || !sameBrowserAccount(account);
}

let readSequence = 0;
const promptReads = new WeakMap<GlobalSystemPrompt, { order: number; remote: ClientPreferences }>();

function beginPromptRead() {
  const order = ++readSequence;
  const before = useGlobalSystemPromptStore.getState();
  return {
    current() {
      const now = useGlobalSystemPromptStore.getState();
      const applied = promptReads.get(now);
      return applied === undefined ? now === before : applied.order < order;
    },
    applied: (remote: ClientPreferences) =>
      promptReads.set(useGlobalSystemPromptStore.getState(), { order, remote }),
  };
}

export async function refreshGlobalPrompt(confirmSave = false): Promise<void> {
  const blocked = () => {
    const pending = readPending();
    return pending.globalSystemPrompt && !(confirmSave && pending.promptMigration);
  };
  const switched = accountWatch();
  if (blocked() || switched()) return;
  const read = beginPromptRead();
  const remote = await loadClientPreferences();
  if (switched() || !read.current() || blocked()) return;
  if (!remote.globalSystemPrompt && !remote.restoreId) return;
  const before = useGlobalSystemPromptStore.getState();
  const current = savedPrompt(remote.globalSystemPrompt, remote.restoreId ? undefined : before);
  if (before.systemPrompt !== current.systemPrompt || before.systemVariables !== current.systemVariables)
    useGlobalSystemPromptStore.setState(current);
  read.applied(remote);
}

let saving = Promise.resolve();

function promptSnapshot() {
  const before = useGlobalSystemPromptStore.getState();
  const read = promptReads.get(before);
  const { resetAt } = readPending();
  return {
    before,
    current: () => {
      // Another window's reset shows here before its storage event arrives.
      const reset = readPending().resetAt;
      return (reset === undefined || reset === resetAt) &&
        before === useGlobalSystemPromptStore.getState() && read === promptReads.get(before);
    },
  };
}

function migratePrompt(
  { systemPrompt, systemVariables }: GlobalSystemPrompt,
  fields: PendingFields,
  changes: ClientPreferencesChanges = {},
) {
  // An empty patch fills only fields still missing at commit time.
  const base = pendingValue({ systemPrompt, systemVariables }, fields) as Record<string, string>;
  return saveClientPreferences({ ...changes, globalSystemPrompt: {} }, base);
}

export async function saveGlobalPrompt(changes: Partial<GlobalSystemPrompt>, base: GlobalSystemPrompt) {
  const switched = accountWatch();
  const assertAccount = () => {
    if (switched()) throw new Error("Account changed");
  };
  assertAccount();
  const snapshot = promptSnapshot();
  const result = saving.then(() => writeGlobalPrompt(changes, base, assertAccount, snapshot));
  saving = result.then(() => undefined, () => undefined);
  return result;
}

async function writeGlobalPrompt(
  changes: Partial<GlobalSystemPrompt>,
  base: GlobalSystemPrompt,
  assertAccount: () => void,
  snapshot: ReturnType<typeof promptSnapshot>,
) {
  assertAccount();
  const { globalSystemPrompt: pending, promptMigration, resetAt } = readPending();
  if (pending && !promptMigration && snapshot.current()) {
    const fields = pendingValue(prefsOf(snapshot.before), pending) as Prefs;
    await saveClientPreferences({ globalSystemPrompt: fields });
    assertAccount();
    if (snapshot.current()) clearSent({ globalSystemPrompt: pending }, resetAt);
  }
  let saved;
  try {
    saved = await saveClientPreferences({ globalSystemPrompt: changes }, base);
  } catch (error) {
    if (!(error instanceof PromptConflict)) throw error;
  }
  assertAccount();
  let confirmed = saved;
  if (!saved && pending && promptMigration && snapshot.current()) {
    confirmed = await migratePrompt(snapshot.before, pending);
    assertAccount();
  }
  const migrating = promptMigration && readPending().promptMigration;
  if (confirmed && pending && migrating) clearSent({ globalSystemPrompt: pending }, resetAt);
  if (confirmed && migrating === promptMigration && snapshot.current()) {
    useGlobalSystemPromptStore.setState(savedPrompt(confirmed.globalSystemPrompt));
  } else {
    await refreshGlobalPrompt(true);
    assertAccount();
  }
  if (saved) return null;
  const { systemPrompt, systemVariables } = useGlobalSystemPromptStore.getState();
  return { systemPrompt, systemVariables };
}

export function startClientPreferencesSync(): () => void {
  const all = sections();
  let loaded = false;
  let applying = false;
  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let loadTimer: ReturnType<typeof setTimeout> | undefined;
  let loadRetryDelay = LOAD_RETRY_INITIAL_MS;
  const initialPending = readPending();
  const touched = { ...initialPending };
  let promptEdited = !!touched.globalSystemPrompt && !touched.promptMigration;
  const restoreKey = accountDatabaseName("unsloth_client_prefs_restore");
  const previousRestore = localStorage.getItem(restoreKey);
  const initialPrompt = beginPromptRead();
  const duringLoad: Partial<Pending> = {};
  let edits = 0;
  const touch = (section: keyof Pending, fields: PendingFields = true) => {
    // A menu record without its layout stamp is reset on the next load.
    if (section === "plusMenu") fields = addPending(fields, ["layout"]);
    touched[section] = addPending(touched[section], fields);
    if (!loaded) duringLoad[section] = addPending(duringLoad[section] ?? false, fields);
    edits++;
    markPending([section], fields, section === "globalSystemPrompt" && !promptEdited);
  };

  const switched = accountWatch();

  const pushAll = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      saving = saving
        .then(async () => {
          const sent = edits;
          const pending = readPending();
          if (!pending.globalSystemPrompt || !!pending.promptMigration === promptEdited)
            touched.globalSystemPrompt = false;
          const edited = PENDING_SECTIONS.filter(
            (section) => touched[section] !== false,
          );
          const masks = Object.fromEntries(
            edited.map((section) => [section, touched[section] as PendingFields]),
          );
          if (edited.length === 0 || switched()) return;
          const changes = Object.fromEntries(
            edited.map((section) => [
              all[section].field,
              pendingValue(all[section].read(), masks[section]),
            ]),
          );
          const migrate = !promptEdited && masks.globalSystemPrompt;
          const snapshot = masks.globalSystemPrompt ? promptSnapshot() : null;
          const saved = migrate && snapshot
            ? await migratePrompt(snapshot.before, migrate, changes)
            : await saveClientPreferences(changes);
          if (edits === sent && !switched()) {
            if (snapshot) {
              const current = snapshot.current();
              if ((!current && !migrate) || !!readPending().promptMigration !== !!migrate)
                delete masks.globalSystemPrompt;
              else if (current && migrate && saved.globalSystemPrompt)
                useGlobalSystemPromptStore.setState(savedPrompt(saved.globalSystemPrompt));
            }
            promptEdited = false;
            for (const section of edited) touched[section] = false;
            clearSent(masks, pending.resetAt);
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
      if (section === "globalSystemPrompt" && !isEditingGlobalPrompt()) {
        last[section] = next;
        return;
      }
      const forced = forcedFields(section);
      if (applying || (!forced && same(next, last[section]))) return;
      if (switched()) return;
      let fields = addPending(forced, changedFields(last[section], next));
      if (section === "material") fields = withStyle(fields, next);
      last[section] = next;
      if (fields !== true && fields.length === 0) return;
      if (section === "globalSystemPrompt") promptEdited = true;
      touch(section, fields);
      if (loaded) pushAll();
    });
  });

  const refresh = () => {
    if (loaded && !switched()) void refreshGlobalPrompt().catch(() => undefined);
  };
  window.addEventListener("focus", refresh);
  // Going on without a read would push edits over account values this window never applied.
  const load = (): Promise<ClientPreferences> =>
    loadClientPreferences().catch(
      () =>
        new Promise<ClientPreferences>((resolve) => {
          if (cancelled || switched()) return;
          loadTimer = setTimeout(() => {
            if (!switched()) resolve(load());
          }, loadRetryDelay);
          loadRetryDelay = Math.min(loadRetryDelay * 2, LOAD_RETRY_MAX_MS);
        }),
    );
  void load()
    .then((remote) => {
      if (cancelled || switched()) return;
      loaded = true;
      applying = true;
      const restored = remote.restoreId && previousRestore !== remote.restoreId;
      const shared = readPending();
      if (restored) {
        const first = localStorage.getItem(restoreKey) !== remote.restoreId;
        const reset = shared.resetAt !== undefined && shared.resetAt !== initialPending.resetAt;
        for (const section of PENDING_SECTIONS) {
          if (initialPending.resetRestoreId === remote.restoreId &&
              initialPending[section] === true && shared[section] === true && section in RESET_PREFS)
            continue;
          touched[section] = duringLoad[section] ?? false;
          if (!first || !initialPending[section] || (reset && shared[section] === true)) continue;
          if (section === "globalSystemPrompt" && shared.promptMigration !== initialPending.promptMigration)
            continue;
          const old = initialPending[section];
          const current = shared[section];
          if (current === true && old === true) shared[section] = touched[section];
          else if (Array.isArray(current) && Array.isArray(old)) {
            const added = current.filter((key) => !old.includes(key));
            shared[section] = added.length ? addPending(touched[section], added) : touched[section];
          }
        }
        if (first) writePending(shared);
      }
      const sectionsToLoad = initialPrompt.current()
        ? PENDING_SECTIONS
        : PENDING_SECTIONS.filter((section) => section !== "globalSystemPrompt");
      for (const section of sectionsToLoad) {
        const saved = remote[all[section].field];
        const fallback = all[section].fallback;
        const value = !restored
          ? saved
          : isPrefs(fallback) && isPrefs(saved)
            ? { ...fallback, ...prefsFromRemote(saved, fallback) }
            : saved ?? fallback;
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
          if (section === "globalSystemPrompt") initialPrompt.applied(remote);
        }
        last[section] = all[section].read();
      }
      applying = false;
      if (restored && remote.restoreId) localStorage.setItem(restoreKey, remote.restoreId);
      for (const section of sectionsToLoad) {
        const value = remote[all[section].field];
        if (value != null && touched[section] !== true) all[section].afterLoad?.(value);
      }
      for (const section of remote.restoreId ? [] : PENDING_SECTIONS) {
        const prompt = section === "globalSystemPrompt";
        const source = prompt && !initialPrompt.current()
          ? promptReads.get(useGlobalSystemPromptStore.getState())?.remote
          : remote;
        if (!source || source.restoreId) continue;
        const value = source[all[section].field];
        const local = prompt ? all[section].read() : last[section];
        const fallback = all[section].fallback;
        if (value == null) {
          if (!same(local, fallback)) touch(section);
        } else if (isPrefs(value) && isPrefs(local) && isPrefs(fallback)) {
          const missing = Object.keys(local).filter(
            (key) => value[key] == null && !same(local[key], fallback[key]),
          );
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
    window.removeEventListener("focus", refresh);
    clearTimeout(timer);
    clearTimeout(loadTimer);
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
