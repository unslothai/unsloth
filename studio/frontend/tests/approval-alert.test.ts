// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The approval chime and system notification are opt in. Once a tool call or browser agent
// question has waited out the settle window, the chime plays (in view or not) and the
// notification shows only while the window is in the background. chat-tab.tsx is .tsx, which
// node's type stripping cannot import, so its wiring is pinned from source.

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { mock } from "node:test";

import { readSrc } from "./helpers/kit.ts";

// "?bust=N" re-evaluates the module graph per case (api-base reads `isTauri` at evaluation).
register("./helpers/notification-resolver.mjs", import.meta.url);

const WAITING = new URL("../src/features/chat/utils/approval-waiting.ts", import.meta.url).href;
const ALERT = new URL("../src/features/chat/utils/approval-alert.ts", import.meta.url).href;
const CHIME = new URL("../src/features/chat/utils/approval-chime.ts", import.meta.url).href;
const TRANSITION = new URL("../src/lib/account-transition.ts", import.meta.url).href;
const NATIVE = new URL("../src/lib/native-notifications.ts", import.meta.url).href;
const KEY = "unsloth_chat_preferences";
const STORE = new URL("../src/features/chat/stores/chat-preferences-store.ts", import.meta.url).href;

type Env = {
  tauri?: boolean;
  notify?: boolean;
  chime?: boolean;
  hidden?: boolean;
  permission?: "absent" | "default" | "granted";
};

type Control = { sent: { title: string; body?: string }[]; granted: boolean; mode: string; requests: number };

type Audio = { notes: number; suspends: number; ends: (() => void)[] };

let generation = 0;

function memoryStorage(): Storage {
  const items = new Map<string, string>();
  return {
    get length() {
      return items.size;
    },
    clear: () => items.clear(),
    getItem: (key) => items.get(key) ?? null,
    key: (index) => [...items.keys()][index] ?? null,
    removeItem: (key) => void items.delete(key),
    setItem: (key, value) => void items.set(key, String(value)),
  };
}

function define(name: string, value: unknown) {
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
}

function audioContextStub(audio: Audio) {
  return class {
    state = "running";
    currentTime = 0;
    destination = {};
    createOscillator() {
      const node = {
        type: "",
        frequency: { value: 0 },
        onended: null as (() => void) | null,
        connect() {},
        start() {
          audio.notes += 1;
        },
        stop() {
          audio.ends.push(() => node.onended?.());
        },
      };
      return node;
    }
    createGain() {
      return {
        gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} },
        connect() {},
      };
    }
    async resume() {}
    async suspend() {
      audio.suspends += 1;
    }
  };
}

async function load(env: Env) {
  const { tauri = true, notify = false, chime = false, hidden = true, permission = "absent" } = env;
  const created: { title: string; options?: NotificationOptions }[] = [];
  const audio: Audio = { notes: 0, suspends: 0, ends: [] };
  const storage = memoryStorage();
  define("localStorage", storage);
  const listeners: ((event: object) => void)[] = [];
  const fire = (event: object) => listeners.forEach((listener) => listener(event));
  const windowStub: Record<string, unknown> = {
    location: { protocol: tauri ? "tauri:" : "http:", reload() {} },
    localStorage: storage,
    focus() {},
    addEventListener: (type: string, listener: (event: object) => void) => {
      if (type === "storage") listeners.push(listener);
    },
    AudioContext: audioContextStub(audio),
  };
  if (tauri) windowStub.__TAURI_INTERNALS__ = {};
  if (permission !== "absent") {
    const api = function (title: string, options?: NotificationOptions) {
      created.push({ title, options });
      return { close() {}, onclick: null };
    } as unknown as { permission: string };
    api.permission = permission;
    windowStub.Notification = api;
  }
  define("window", windowStub);
  // Mutable, so a case can bring the window back while the alert module loads.
  const page = { hidden };
  define("document", {
    get visibilityState() {
      return page.hidden ? "hidden" : "visible";
    },
    hasFocus: () => !page.hidden,
  });

  const control = ((globalThis as Record<string, unknown>).__TAURI_NOTIFICATION_STUB__ ??= {}) as Control;
  control.sent = [];
  control.granted = true;
  control.mode = "ok";
  control.requests = 0;

  generation += 1;
  const store = await import(`${STORE}?bust=${generation}`);
  store.useChatPreferencesStore.setState({
    notifyWhenApprovalNeeded: notify,
    chimeWhenApprovalNeeded: chime,
  });
  const waiting = await import(`${WAITING}?bust=${generation}`);
  const chimeModule = await import(`${CHIME}?bust=${generation}`);
  const transition = await import(`${TRANSITION}?bust=${generation}`);
  return { waiting, chimeModule, control, created, audio, page, store, storage, transition, fire };
}

mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });

// The alert module loads through a dynamic import and the native send through more; wait on what
// is expected rather than a turn count. A case expecting nothing still waits a short while.
async function until(done: () => boolean, expectNothing = false) {
  const deadline = performance.now() + (expectNothing ? 300 : 10_000);
  while (performance.now() < deadline && !(done() && !expectNothing)) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

function park(waiting: Awaited<ReturnType<typeof load>>["waiting"], ids: string[], source = "tools") {
  waiting.syncApprovalWaiting(
    Object.fromEntries(ids.map((id) => [id, { threadId: `chat-${id}` }])),
    Date.now(),
    source,
  );
}

test("both alerts are off by default, including installs that never saw them", async () => {
  // Before load(): this also covers a browser without storage.
  const { useChatPreferencesStore } = await import(`${STORE}?bust=defaults`);
  const initial = useChatPreferencesStore.getInitialState();
  assert.equal(initial.notifyWhenApprovalNeeded, false);
  assert.equal(initial.chimeWhenApprovalNeeded, false);
  const { storage, fire, store } = await load({});
  olderTabSaves(storage, { showReplyTimes: true });
  fire({ key: KEY });
  const upgraded = store.useChatPreferencesStore.getState();
  assert.deepEqual([upgraded.notifyWhenApprovalNeeded, upgraded.chimeWhenApprovalNeeded], [false, false]);
});

/** What a tab from before these settings leaves: everything it knows, and not them. */
function olderTabSaves(storage: Storage, change: object) {
  const saved = JSON.parse(storage.getItem(KEY)!);
  delete saved.state.notifyWhenApprovalNeeded;
  delete saved.state.chimeWhenApprovalNeeded;
  delete saved.state.chimeWhenReplyFinishes;
  storage.setItem(KEY, JSON.stringify({ ...saved, state: { ...saved.state, ...change } }));
}

test("a setting changed in an older tab keeps both alerts on, a reload included", async () => {
  const { store, storage, fire } = await load({ notify: true, chime: true });
  olderTabSaves(storage, { showReplyTimes: true });
  fire({ key: KEY });
  const on = ["notifyWhenApprovalNeeded", "chimeWhenApprovalNeeded", "showReplyTimes"];
  const state = store.useChatPreferencesStore.getState();
  assert.deepEqual(on.map((key) => state[key]), [true, true, true]);
  const stored = JSON.parse(storage.getItem(KEY)!).state;
  assert.deepEqual(on.map((key) => stored[key]), [true, true, true]);
  // A tab that knows the switch can still turn it off.
  storage.setItem(KEY, JSON.stringify({ state: { ...stored, chimeWhenApprovalNeeded: false }, version: 1 }));
  fire({ key: KEY });
  assert.equal(store.useChatPreferencesStore.getState().chimeWhenApprovalNeeded, false);
});

test("a tab that knows the approval alerts but not the reply chime keeps it on, a reload included", async () => {
  const { store, storage, fire } = await load({ chime: true });
  store.useChatPreferencesStore.setState({ chimeWhenReplyFinishes: true });
  const older = JSON.parse(storage.getItem(KEY)!).state;
  delete older.chimeWhenReplyFinishes;
  storage.setItem(KEY, JSON.stringify({ state: { ...older, chimeWhenApprovalNeeded: false }, version: 1 }));
  fire({ key: KEY });
  const stored = JSON.parse(storage.getItem(KEY)!).state;
  for (const state of [store.useChatPreferencesStore.getState(), stored]) {
    assert.equal(state.chimeWhenReplyFinishes, true);
    assert.equal(state.chimeWhenApprovalNeeded, false, "what the older tab does know still applies");
  }
});

test("an account switch in another tab never gets this account's alerts", async () => {
  const { transition, storage, fire } = await load({ notify: true, chime: true });
  transition.installAccountTransitionListener(window);
  fire({ key: transition.BROWSER_ACCOUNT_FENCE_KEY, newValue: "account:bob-id:bob" });
  olderTabSaves(storage, { showReplyTimes: true });
  const bobs = storage.getItem(KEY);
  fire({ key: KEY });
  assert.equal(storage.getItem(KEY), bobs);
});

test("Desktop: a call left waiting in the background sends one native notification", async () => {
  const { waiting, control, audio } = await load({ notify: true });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS - 1);
  await until(() => control.sent.length > 0, true);
  assert.equal(control.sent.length, 0, "nothing before the settle window passes");

  mock.timers.tick(1);
  await until(() => control.sent.length === 1);
  assert.deepEqual(control.sent, [
    { title: "Approval needed", body: "An action in Unsloth is waiting for your approval." },
  ]);
  assert.equal(audio.notes, 0, "the chime is its own switch");
  waiting.syncApprovalWaiting({});
});

test("a call answered inside the settle window, like Always allow, alerts nothing", async () => {
  const { waiting, control, audio } = await load({ notify: true, chime: true });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS - 1);
  waiting.syncApprovalWaiting({});
  mock.timers.tick(10_000);
  await until(() => control.sent.length > 0 || audio.notes > 0, true);
  assert.equal(control.sent.length, 0);
  assert.equal(audio.notes, 0);
});

test("a call answered while the alert module loads alerts nothing", async () => {
  const { waiting, control, audio } = await load({ notify: true, chime: true });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  // Answered before the dynamic import resolves, as on a slow first load.
  waiting.syncApprovalWaiting({});
  await until(() => control.sent.length > 0 || audio.notes > 0, true);
  assert.equal(control.sent.length, 0);
  assert.equal(audio.notes, 0);
});

test("coming back to the window while the alert module loads keeps the chime and drops the notification", async () => {
  const { waiting, control, audio, page } = await load({ notify: true, chime: true });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  page.hidden = false;
  await until(() => audio.notes === 2);
  assert.equal(audio.notes, 2, "the call still waits, so it chimes");
  await until(() => control.sent.length > 0, true);
  assert.equal(control.sent.length, 0);
  waiting.syncApprovalWaiting({});
});

test("calls settling together alert once; a call still waiting never alerts again", async () => {
  const { waiting, control, audio } = await load({ notify: true, chime: true });
  park(waiting, ["a", "b"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  await until(() => control.sent.length === 1 && audio.notes === 2);
  // Another store change while both still wait: nothing new settled.
  park(waiting, ["a", "b"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  await until(() => control.sent.length > 1, true);
  assert.equal(control.sent.length, 1);
  assert.equal(audio.notes, 2, "one two-note chime");
  waiting.syncApprovalWaiting({});
});

test("in view, the chime plays and no notification shows", async () => {
  const { waiting, control, audio } = await load({ notify: true, chime: true, hidden: false });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  await until(() => audio.notes === 2);
  assert.equal(audio.notes, 2, "one two-note chime");
  await until(() => control.sent.length > 0, true);
  assert.equal(control.sent.length, 0);
  waiting.syncApprovalWaiting({});
});

test("with both switches off, nothing plays or shows", async () => {
  const { waiting, control, audio } = await load({});
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  await until(() => control.sent.length > 0 || audio.notes > 0, true);
  assert.equal(control.sent.length, 0);
  assert.equal(audio.notes, 0);
  waiting.syncApprovalWaiting({});
});

test("the browser notifies only with permission already granted", async () => {
  for (const [permission, expected] of [["default", 0], ["granted", 1]] as const) {
    const { waiting, created } = await load({ tauri: false, notify: true, permission });
    park(waiting, ["a"]);
    mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
    await until(() => created.length > 0, expected === 0);
    assert.equal(created.length, expected, permission);
    if (expected) assert.equal(created[0].title, "Approval needed");
    waiting.syncApprovalWaiting({});
  }
});

test("a browser agent question alerts like a tool call, and each source's sync keeps the other's", async () => {
  const { waiting, control } = await load({ notify: true });
  park(waiting, ["1"], "browser");
  park(waiting, ["t"], "tools");
  // The tool card is answered: the browser question still waits.
  waiting.syncApprovalWaiting({}, Date.now(), "tools");
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  await until(() => control.sent.length === 1);
  assert.equal(control.sent.length, 1);
  assert.deepEqual([...waiting.useApprovalWaitingStore.getState().threadIds], ["chat-1"]);
  waiting.syncApprovalWaiting({}, Date.now(), "browser");
  assert.equal(waiting.useApprovalWaitingStore.getState().threadIds.size, 0);
});

function blockPlayback(audio: Audio, initialState = "suspended", onResume = () => {}) {
  let unblock!: () => void;
  const blocked = new Promise<void>((resolve) => {
    unblock = resolve;
  });
  Object.assign(window, {
    AudioContext: class extends audioContextStub(audio) {
      state = initialState;
      async suspend() {
        this.state = "suspended";
        await super.suspend();
      }
      async resume() {
        onResume();
        await blocked;
        this.state = "running";
      }
    },
  });
  return unblock;
}

test("a blocked approval never queues notes for the next user interaction", async () => {
  const { chimeModule, audio } = await load({});
  const unblock = blockPlayback(audio);
  const pending = chimeModule.playApprovalChime();
  assert.equal(audio.notes, 0);
  mock.timers.tick(5_000);
  unblock();
  await pending;
  assert.equal(audio.notes, 0);
  assert.equal(audio.suspends, 1);
});

test("a call answered while the audio wakes plays nothing, and one still waiting does", async () => {
  for (const [answered, notes] of [[true, 0], [false, 2]] as const) {
    const { waiting, audio } = await load({ chime: true });
    let waking = false;
    const unblock = blockPlayback(audio, "suspended", () => (waking = true));
    park(waiting, ["a"]);
    mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
    await until(() => waking);
    if (answered) waiting.syncApprovalWaiting({});
    unblock();
    await until(() => audio.notes > 0, answered);
    assert.equal(audio.notes, notes);
    waiting.syncApprovalWaiting({});
  }
});

test("separate approvals that are both still waiting each chime after audio wakes", async () => {
  const { chimeModule, audio } = await load({});
  const unblock = blockPlayback(audio);
  const first = chimeModule.playApprovalChime(() => true);
  mock.timers.tick(100);
  const second = chimeModule.playApprovalChime(() => true);
  unblock();
  await Promise.all([first, second]);
  assert.equal(audio.notes, 4);
  audio.ends[1]?.();
  assert.equal(audio.suspends, 0);
  audio.ends[3]?.();
  assert.equal(audio.suspends, 1);
});

test("turning sound back on while a preview wakes only plays the latest preview", async () => {
  const { chimeModule, audio } = await load({});
  const unblock = blockPlayback(audio);
  const first = chimeModule.playApprovalChime();
  mock.timers.tick(100);
  const latest = chimeModule.playApprovalChime();
  unblock();
  await Promise.all([first, latest]);
  assert.equal(audio.notes, 2);
  assert.equal(audio.suspends, 0);
  audio.ends[1]?.();
  assert.equal(audio.suspends, 1);
});

test("answering the newer approval during audio wake still chimes for the first", async () => {
  const { waiting, audio } = await load({ chime: true });
  let resumes = 0;
  const unblock = blockPlayback(audio, "suspended", () => resumes++);
  park(waiting, ["a"]);
  mock.timers.tick(100);
  park(waiting, ["a", "b"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS - 100);
  await until(() => resumes === 1);
  mock.timers.tick(100);
  await until(() => resumes === 2);
  assert.equal(resumes, 2);
  park(waiting, ["a"]);
  unblock();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(audio.notes, 2);
  assert.equal(audio.suspends, 0, "the first chime is still playing");
  audio.ends[1]?.();
  assert.equal(audio.suspends, 1);
  waiting.syncApprovalWaiting({});
});

test("enabling or re-enabling sound while a notification loads plays only the preview", async () => {
  for (const chime of [false, true]) {
    const { waiting, store, control, chimeModule, audio } = await load({ notify: true, chime });
    park(waiting, ["a"]);
    mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
    const { setChimeWhenApprovalNeeded } = store.useChatPreferencesStore.getState();
    if (chime) setChimeWhenApprovalNeeded(false);
    setChimeWhenApprovalNeeded(true);
    await chimeModule.playApprovalChime();
    await until(() => control.sent.length === 1);
    assert.equal(control.sent.length, 1);
    assert.equal(audio.notes, 2, "only the preview, not an alert for an earlier approval");
    waiting.syncApprovalWaiting({});
  }
});

test("enabling or re-enabling notifications while a chime loads skips earlier approvals", async () => {
  for (const notify of [false, true]) {
    const { waiting, store, control, audio } = await load({ chime: true, notify });
    park(waiting, ["a"]);
    mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
    const { setNotifyWhenApprovalNeeded } = store.useChatPreferencesStore.getState();
    if (notify) setNotifyWhenApprovalNeeded(false);
    setNotifyWhenApprovalNeeded(true);
    await until(() => audio.notes === 2);
    assert.equal(audio.notes, 2);
    await until(() => control.sent.length > 0, true);
    assert.equal(control.sent.length, 0);
    waiting.syncApprovalWaiting({});
  }
});

test("leaving the window while a foreground chime loads does not add a notification", async () => {
  const { waiting, audio, control, page } = await load({ chime: true, notify: true, hidden: false });
  park(waiting, ["a"]);
  mock.timers.tick(waiting.APPROVAL_SETTLE_MS);
  page.hidden = true;
  await until(() => audio.notes === 2);
  assert.equal(audio.notes, 2);
  await until(() => control.sent.length > 0, true);
  assert.equal(control.sent.length, 0);
  waiting.syncApprovalWaiting({});
});

test("switching an alert off while it is on its way stops it", async () => {
  const { store, control, audio } = await load({ notify: true, chime: true });
  const { alertApprovalNeeded } = await import(`${ALERT}?bust=${generation}`);
  const alert = () => alertApprovalNeeded(
    () => store.useChatPreferencesStore.getState().chimeWhenApprovalNeeded,
    () => store.useChatPreferencesStore.getState().notifyWhenApprovalNeeded,
  );
  const unblock = blockPlayback(audio);
  alert();
  store.useChatPreferencesStore.setState({ notifyWhenApprovalNeeded: false, chimeWhenApprovalNeeded: false });
  unblock();
  await until(() => audio.notes > 0 || control.sent.length > 0, true);
  assert.equal(audio.notes, 0);
  assert.equal(control.sent.length, 0);
  // Left on, the same alert goes through.
  store.useChatPreferencesStore.setState({ notifyWhenApprovalNeeded: true, chimeWhenApprovalNeeded: true });
  alert();
  await until(() => audio.notes === 2 && control.sent.length === 1);
  assert.equal(audio.notes, 2);
  assert.equal(control.sent.length, 1);
});

test("a native notification no longer wanted once it could be sent is not sent", async () => {
  const { control } = await load({});
  const { notifyNative } = await import(`${NATIVE}?bust=${generation}`);
  let wanted = true;
  const sending = notifyNative({ key: "k", title: "T", stillWanted: () => wanted });
  wanted = false;
  await sending;
  assert.equal(control.sent.length, 0);
  // Not counted as sent either.
  await notifyNative({ key: "k", title: "T", stillWanted: () => true });
  assert.equal(control.sent.length, 1);
});

test("only the fresh chime plays when a new approval unlocks audio", async () => {
  const { chimeModule, audio } = await load({});
  const unblock = blockPlayback(audio);
  const stale = chimeModule.playApprovalChime();
  mock.timers.tick(5_000);
  const fresh = chimeModule.playApprovalChime();
  unblock();
  await Promise.all([stale, fresh]);
  assert.equal(audio.notes, 2);
  assert.equal(audio.suspends, 0);
  audio.ends[1]?.();
  assert.equal(audio.suspends, 1);
});

test("a slow wake after the preview suspended audio still plays the next approval", async () => {
  const { chimeModule, audio } = await load({});
  const unblock = blockPlayback(audio, "running");
  await chimeModule.playApprovalChime();
  audio.ends[1]?.();
  assert.equal(audio.suspends, 1);
  const next = chimeModule.playApprovalChime();
  mock.timers.tick(1_200);
  unblock();
  await next;
  assert.equal(audio.notes, 4);
});

test("an interrupted context drops chimes that wait it out, even once audio was unlocked", async () => {
  const { chimeModule, audio } = await load({});
  let context!: { state: string };
  let resume!: () => void;
  Object.assign(window, {
    AudioContext: class extends audioContextStub(audio) {
      constructor() {
        super();
        context = this;
      }
      async suspend() {
        this.state = "suspended";
        await super.suspend();
      }
      async resume() {
        await new Promise<void>((resolve) => {
          resume = resolve;
        });
        this.state = "running";
      }
    },
  });
  await chimeModule.playApprovalChime();
  assert.equal(audio.notes, 2);
  // A phone call stops the audio clock: notes scheduled now would all sound when it ends.
  context.state = "interrupted";
  const pending = chimeModule.playApprovalChime();
  assert.equal(audio.notes, 2);
  mock.timers.tick(60_000);
  resume();
  await pending;
  assert.equal(audio.notes, 2);
  // A short interruption still chimes.
  context.state = "interrupted";
  const next = chimeModule.playApprovalChime();
  resume();
  await next;
  assert.equal(audio.notes, 4);
});

test("the audio context is suspended after the last overlapping chime, not the first", async () => {
  const { chimeModule, audio } = await load({});
  chimeModule.playApprovalChime();
  chimeModule.playApprovalChime();
  assert.equal(audio.notes, 4);
  const [, firstEnd, , secondEnd] = audio.ends;
  firstEnd();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(audio.suspends, 0, "the second chime is still playing");
  secondEnd();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(audio.suspends, 1);
});

test("the switches sit under the reply notification; the sound previews and the notification asks permission", () => {
  const tab = readSrc("features/settings/tabs/chat-tab.tsx");
  const reply = tab.indexOf('label={t("settings.chat.replyNotification")}');
  const notify = tab.indexOf('label={t("settings.chat.approvalNotification")}');
  const chime = tab.indexOf('label={t("settings.chat.approvalChime")}');
  assert.ok(reply > 0 && reply < notify && notify < chime);
  const notifyRow = tab.slice(notify, chime);
  assert.match(notifyRow, /checked=\{notifyWhenApprovalNeeded\}/);
  assert.match(notifyRow, /requestReplyFinishedPermission\(\)/);
  assert.match(notifyRow, /setNotifyWhenApprovalNeeded\(false\)/);
  const chimeRow = tab.slice(chime, tab.indexOf("</SettingsRow>", chime));
  assert.match(chimeRow, /checked=\{chimeWhenApprovalNeeded\}/);
  assert.match(chimeRow, /if \(checked\) playApprovalChime\(\)/);

  const search = readSrc("features/settings/settings-search.ts");
  assert.match(search, /"settings\.chat\.approvalNotification": "settings\.chat\.approvalKeywords"/);
  assert.match(search, /"settings\.chat\.approvalChime": "settings\.chat\.approvalKeywords"/);
});

test("the notification switch stays on this device; the sound follows the account", () => {
  const sync = readSrc("features/settings/hooks/use-device-settings-sync.ts");
  const local = sync.slice(sync.indexOf("const LOCAL_CHAT_PREFS"), sync.indexOf("]);", sync.indexOf("const LOCAL_CHAT_PREFS")));
  assert.match(local, /"notifyWhenApprovalNeeded"/);
  assert.doesNotMatch(local, /chimeWhenApprovalNeeded/);
});

test("the startup sidebar never pulls the alert module or its strings in statically", () => {
  const waiting = readSrc("features/chat/utils/approval-waiting.ts");
  assert.match(waiting, /import\("\.\/approval-alert\.ts"\)/);
  assert.doesNotMatch(waiting, /^import .*approval-alert/m);
  // The chat index carries the chime for the Settings preview; it must stay free of strings.
  assert.doesNotMatch(readSrc("features/chat/index.ts"), /approval-alert/);
  assert.doesNotMatch(readSrc("features/chat/utils/approval-chime.ts"), /^import /m);
});
