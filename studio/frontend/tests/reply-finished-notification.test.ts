// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// runtime-provider.tsx and chat-tab.tsx are .tsx, which node cannot import.

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { mock } from "node:test";

import { readSrc } from "./helpers/kit.ts";

// api-base reads `isTauri` at evaluation, so each case re-evaluates the module graph.
register("./helpers/notification-resolver.mjs", import.meta.url);

const MODULE = new URL(
  "../src/features/chat/utils/reply-finished-notification.ts",
  import.meta.url,
).href;
const STORE = new URL(
  "../src/features/chat/stores/chat-preferences-store.ts",
  import.meta.url,
).href;

type Env = {
  tauri: boolean;
  enabled: boolean;
  chime?: boolean;
  hidden?: boolean;
  focused?: boolean;
  permission?: "absent" | "default" | "granted" | "denied";
  answer?: "granted" | "denied";
  pluginGranted?: boolean;
  backend?: boolean;
};

type Control = {
  sent: { title: string; body?: string }[];
  granted: boolean;
  mode: string;
  requests: number;
  backend?: boolean;
};

/** Notes started, in order; `wake` holds the context's resume(). */
type Audio = {
  firstNotes: (() => void)[];
  starts: number[];
  suspends: number;
  notes: number[];
  wake: Promise<void>;
  waking: number;
};

function audioContextStub(audio: Audio) {
  return class {
    state = "suspended";
    currentTime = 0;
    destination = {};
    createOscillator() {
      const frequency = { value: 0 };
      const oscillator = {
        type: "",
        frequency,
        onended: null as (() => void) | null,
        connect() {},
        start: (at: number) => { audio.starts.push(at); audio.notes.push(frequency.value); },
        stop: (at: number) => {
          if (audio.notes.length % 2 === 1) {
            audio.firstNotes.push(() => {
              this.currentTime = Math.max(this.currentTime, at);
              oscillator.onended?.();
            });
          }
        },
      };
      return oscillator;
    }
    createGain() {
      return {
        gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} },
        connect() {},
      };
    }
    async resume() {
      audio.waking += 1;
      await audio.wake;
      this.state = "running";
    }
    async suspend() {
      audio.suspends++;
      this.state = "suspended";
    }
  };
}

let generation = 0;

function loadChimes() {
  return import(
    new URL(`../src/features/chat/utils/approval-chime.ts?bust=${generation}`, import.meta.url).href
  );
}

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
  Object.defineProperty(globalThis, name, {
    value,
    configurable: true,
    writable: true,
  });
}

async function load(env: Env) {
  const {
    tauri,
    enabled,
    chime = false,
    hidden = true,
    focused = !hidden,
    permission = "absent",
    answer = "granted",
    pluginGranted = false,
    backend,
  } = env;
  const created: { title: string; options?: NotificationOptions }[] = [];
  const storage = memoryStorage();
  define("localStorage", storage);
  const audio: Audio = { firstNotes: [], starts: [], suspends: 0, notes: [], wake: Promise.resolve(), waking: 0 };
  const windowStub: Record<string, unknown> = {
    location: { protocol: tauri ? "tauri:" : "http:" },
    localStorage: storage,
    focus() {},
    addEventListener() {},
    AudioContext: audioContextStub(audio),
  };
  if (tauri) {
    windowStub.__TAURI_INTERNALS__ = {};
  }
  if (permission !== "absent") {
    const api = function (title: string, options?: NotificationOptions) {
      created.push({ title, options });
      return { close() {}, onclick: null };
    } as unknown as {
      permission: string;
      requestPermission: () => Promise<string>;
    };
    api.permission = permission;
    api.requestPermission = async () => {
      api.permission = answer;
      return answer;
    };
    windowStub.Notification = api;
  }
  define("window", windowStub);
  define("document", {
    visibilityState: hidden ? "hidden" : "visible",
    hasFocus: () => focused,
  });

  const control = ((globalThis as Record<string, unknown>)
    .__TAURI_NOTIFICATION_STUB__ ??= {}) as Control;
  control.sent = [];
  control.granted = pluginGranted;
  control.mode = "ok";
  control.requests = 0;
  control.backend = backend;

  generation += 1;
  const store = await import(`${STORE}?bust=${generation}`);
  store.useChatPreferencesStore.setState({
    notifyWhenReplyFinishes: enabled,
    chimeWhenReplyFinishes: chime,
  });
  const mod = (await import(`${MODULE}?bust=${generation}`)) as {
    notifyReplyFinished: () => void;
    cancelReplyFinishedNotification: () => void;
    requestReplyFinishedPermission: () => Promise<boolean>;
    REPLY_SETTLE_MS: number;
  };
  return { mod, control, created, audio, store: store.useChatPreferencesStore };
}

mock.timers.enable({ apis: ["setTimeout"] });

// notifyNative's dynamic imports take variable turns; expecting none still waits a window.
async function settle(sent: () => number = () => 0, expected = 0) {
  mock.timers.tick(3_000);
  const deadline = Date.now() + (expected === 0 ? 1_000 : 10_000);
  while (sent() < Math.max(expected, 1) && Date.now() < deadline) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

test("off by default, including installs that never saw the setting", async () => {
  const { useChatPreferencesStore } = await import(
    `${STORE}?bust=default`
  );
  assert.equal(
    useChatPreferencesStore.getInitialState().notifyWhenReplyFinishes,
    false,
  );
  assert.match(
    readSrc("features/chat/stores/chat-preferences-store.ts"),
    /notifyWhenReplyFinishes: saved\?\.notifyWhenReplyFinishes === true/,
  );
});

test("a finished reply notifies nothing while the setting is off", async () => {
  for (const tauri of [true, false]) {
    const { mod, control, created } = await load({
      tauri,
      enabled: false,
      permission: "granted",
      pluginGranted: true,
    });
    mod.notifyReplyFinished();
    await settle(() => control.sent.length, 0);
    assert.equal(control.sent.length, 0);
    assert.equal(created.length, 0);
  }
});

test("Desktop sends one native notification per reply finished in the background", async () => {
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    pluginGranted: true,
  });
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 1);
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 2);
  assert.equal(control.sent.length, 2, "one per settled reply");
  assert.equal(control.sent[0].title, "Reply finished");
  assert.equal(control.requests, 0, "a finished reply never prompts");
});

test("nothing fires until the settle window passes", async () => {
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    pluginGranted: true,
  });
  assert.equal(mod.REPLY_SETTLE_MS, 3_000);
  mod.notifyReplyFinished();
  mock.timers.tick(2_999);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(control.sent.length, 0);
  await settle(() => control.sent.length, 1);
  assert.equal(control.sent.length, 1);
});

test("a run starting inside the window, like auto-continue after Max Tokens, cancels it", async () => {
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    pluginGranted: true,
  });
  mod.notifyReplyFinished();
  mock.timers.tick(1_000);
  mod.cancelReplyFinishedNotification();
  await settle(() => control.sent.length, 0);
  assert.equal(control.sent.length, 0, "the cut reply never notifies");
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 1);
  assert.equal(control.sent.length, 1, "the continuation that settles does");
});

test("replies finishing together send one notification", async () => {
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    pluginGranted: true,
  });
  mod.notifyReplyFinished();
  mock.timers.tick(500);
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 1);
  assert.equal(control.sent.length, 1);
});

test("Windows Desktop: the switch turns on and notifies although the plugin shim says denied", async () => {
  // tauri-apps/plugins-workspace#3512: the Windows shim says "denied" though the backend grants.
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    permission: "denied",
    backend: true,
  });
  assert.equal(await mod.requestReplyFinishedPermission(), true);
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 1);
  assert.equal(control.sent.length, 1);
});

test("a reply that finished in view never notifies, even if the user looks away before the timer", async () => {
  const env = await load({
    tauri: true,
    enabled: true,
    hidden: false,
    focused: true,
    pluginGranted: true,
  });
  env.mod.notifyReplyFinished();
  Object.defineProperty(globalThis, "document", {
    value: { visibilityState: "hidden", hasFocus: () => false },
    configurable: true,
    writable: true,
  });
  await settle(() => env.control.sent.length, 0);
  assert.equal(env.control.sent.length, 0);
});

test("an unfocused but visible window still counts as the background", async () => {
  const { mod, control } = await load({
    tauri: true,
    enabled: true,
    hidden: false,
    focused: false,
    pluginGranted: true,
  });
  mod.notifyReplyFinished();
  await settle(() => control.sent.length, 1);
  assert.equal(control.sent.length, 1);
});

test("nothing fires while the user is looking at the window", async () => {
  for (const tauri of [true, false]) {
    const { mod, control, created } = await load({
      tauri,
      enabled: true,
      hidden: false,
      focused: true,
      permission: "granted",
      pluginGranted: true,
    });
    mod.notifyReplyFinished();
    await settle(() => control.sent.length, 0);
    assert.equal(control.sent.length, 0);
    assert.equal(created.length, 0);
  }
});

test("the browser notifies only with permission already granted", async () => {
  const granted = await load({
    tauri: false,
    enabled: true,
    permission: "granted",
  });
  granted.mod.notifyReplyFinished();
  await settle(() => granted.created.length, 1);
  assert.equal(granted.created.length, 1);
  assert.equal(granted.created[0].title, "Reply finished");
  assert.equal(
    granted.created[0].options?.tag,
    undefined,
    "a tagged replacement would arrive silently while the earlier one is showing",
  );

  for (const permission of ["default", "denied", "absent"] as const) {
    const env = await load({ tauri: false, enabled: true, permission });
    env.mod.notifyReplyFinished();
    await settle(() => env.created.length, 0);
    assert.equal(env.created.length, 0, permission);
  }
});

test("the notification is written in the display language", async () => {
  const { ja } = (await import("../src/i18n/locales/ja.ts")) as {
    ja: { notifications?: { replyFinished: string; replyFinishedBody: string } };
  };
  for (const tauri of [true, false]) {
    const { mod, control, created } = await load({
      tauri,
      enabled: true,
      permission: "granted",
      pluginGranted: true,
    });
    const i18n = await import(
      `${new URL("../src/i18n/locale-store.ts", import.meta.url).href}?bust=${generation}`
    );
    Object.assign(document, { documentElement: {} });
    await i18n.setLocale("ja");
    mod.notifyReplyFinished();
    const sent = () => (tauri ? control.sent : created);
    await settle(() => sent().length, 1);
    const [notification] = sent() as { title: string; body?: string; options?: { body?: string } }[];
    assert.notEqual(notification.title, "Reply finished");
    assert.equal(notification.title, ja.notifications?.replyFinished);
    assert.equal(
      notification.body ?? notification.options?.body,
      ja.notifications?.replyFinishedBody,
    );
  }
});

test("turning the switch on asks for permission and reports the answer", async () => {
  const asked = await load({
    tauri: false,
    enabled: true,
    permission: "default",
    answer: "granted",
  });
  assert.equal(await asked.mod.requestReplyFinishedPermission(), true);

  const refused = await load({
    tauri: false,
    enabled: true,
    permission: "default",
    answer: "denied",
  });
  assert.equal(await refused.mod.requestReplyFinishedPermission(), false);

  for (const permission of ["denied", "absent"] as const) {
    const env = await load({ tauri: false, enabled: true, permission });
    assert.equal(await env.mod.requestReplyFinishedPermission(), false);
  }

  const desktop = await load({
    tauri: true,
    enabled: true,
    pluginGranted: true,
  });
  assert.equal(await desktop.mod.requestReplyFinishedPermission(), true);
});

const REPLY_CHIME = [1318.51, 880];
const ALERTS_OFF = { tauri: true, enabled: false, pluginGranted: true };

test("the chime is off by default and plays once a reply settles, in view or not", async () => {
  const { useChatPreferencesStore } = await import(`${STORE}?bust=default`);
  assert.equal(useChatPreferencesStore.getInitialState().chimeWhenReplyFinishes, false);
  for (const tauri of [true, false]) {
    for (const hidden of [true, false]) {
      const { mod, control, created, audio } = await load({
        ...ALERTS_OFF,
        tauri,
        hidden,
        chime: true,
        permission: "granted",
      });
      mod.notifyReplyFinished();
      mock.timers.tick(mod.REPLY_SETTLE_MS - 1);
      assert.equal(audio.waking, 0, "not before the reply settles");
      await settle(() => audio.notes.length, 2);
      assert.deepEqual(audio.notes, REPLY_CHIME);
      assert.equal(control.sent.length + created.length, 0, "the notification has its own switch");
    }
  }
});

test("with both on, a reply in view only chimes and one in the background does both", async () => {
  for (const hidden of [false, true]) {
    const { mod, control, audio } = await load({
      ...ALERTS_OFF,
      enabled: true,
      chime: true,
      hidden,
    });
    mod.notifyReplyFinished();
    await settle(() => audio.notes.length + control.sent.length, hidden ? 3 : 2);
    assert.equal(audio.notes.length, 2);
    assert.equal(control.sent.length, hidden ? 1 : 0);
  }
});

test("a run that starts inside the window, or while the audio wakes, drops the chime", async () => {
  const { mod, audio } = await load({ ...ALERTS_OFF, chime: true });
  mod.notifyReplyFinished();
  mock.timers.tick(1_000);
  mod.cancelReplyFinishedNotification();
  mock.timers.tick(mod.REPLY_SETTLE_MS);
  assert.equal(audio.waking, 0);

  let wake = () => {};
  audio.wake = new Promise((resolve) => {
    wake = resolve;
  });
  mod.notifyReplyFinished();
  mock.timers.tick(mod.REPLY_SETTLE_MS);
  assert.equal(audio.waking, 1);
  mod.cancelReplyFinishedNotification();
  wake();
  await settle();
  assert.deepEqual(audio.notes, []);

  mod.notifyReplyFinished();
  await settle(() => audio.notes.length, 2);
  assert.deepEqual(audio.notes, REPLY_CHIME, "the run that settles still chimes");
});

test("replies finishing together chime once, and turning the switch off in the window silences it", async () => {
  const { mod, audio, store } = await load({ ...ALERTS_OFF, chime: true });
  mod.notifyReplyFinished();
  mock.timers.tick(500);
  mod.notifyReplyFinished();
  await settle(() => audio.notes.length, 2);
  assert.equal(audio.notes.length, 2);
  mod.notifyReplyFinished();
  store.setState({ chimeWhenReplyFinishes: false });
  await settle();
  assert.equal(audio.notes.length, 2);
});

test("turning on sound during a pending notification only plays the preview", async () => {
  const { mod, audio, store } = await load({ ...ALERTS_OFF, enabled: true });
  mod.notifyReplyFinished();
  mock.timers.tick(1_000);
  const chime = await loadChimes();
  store.getState().setChimeWhenReplyFinishes(true);
  await chime.playReplyChime();
  assert.deepEqual(audio.notes, REPLY_CHIME);
  mock.timers.tick(mod.REPLY_SETTLE_MS);
  assert.deepEqual(audio.notes, REPLY_CHIME, "no chime for a reply that ended with sound off");
});

test("turning on notifications during a pending chime does not notify for an old reply", async () => {
  const { mod, audio, created, store } = await load({
    ...ALERTS_OFF,
    tauri: false,
    permission: "granted",
    chime: true,
  });
  mod.notifyReplyFinished();
  store.getState().setNotifyWhenReplyFinishes(true);
  await settle(() => audio.notes.length, 2);
  assert.deepEqual(audio.notes, REPLY_CHIME);
  assert.equal(created.length, 0);
  mod.notifyReplyFinished();
  await settle(() => created.length, 1);
  assert.equal(created.length, 1, "the next reply can notify");
});

for (const inFlight of [false, true]) {
  const phase = inFlight ? "during delivery" : "before settle";
  test(`cycling sound ${phase} plays just the preview and preserves notification`, async () => {
    const { mod, audio, store, created } = await load({
      tauri: false, enabled: true, permission: "granted", chime: true,
    });
    const chime = await loadChimes();
    let wake = () => {};
    audio.wake = new Promise((resolve) => { wake = resolve; });
    mod.notifyReplyFinished();
    if (inFlight) mock.timers.tick(mod.REPLY_SETTLE_MS);
    const { setChimeWhenReplyFinishes } = store.getState();
    setChimeWhenReplyFinishes(false);
    setChimeWhenReplyFinishes(true);
    const preview = chime.playReplyChime();
    wake();
    await preview;
    mock.timers.tick(mod.REPLY_SETTLE_MS);
    assert.equal(created.length, 1);
    assert.deepEqual(audio.notes, REPLY_CHIME);
    mod.notifyReplyFinished();
    await settle(() => audio.notes.length, 4);
    assert.deepEqual(audio.notes, [...REPLY_CHIME, ...REPLY_CHIME]);
  });

  test(`cycling notifications ${phase} leaves the pending sound intact`, async () => {
    const { mod, audio, store } = await load({
      tauri: false, enabled: true, permission: "granted", chime: true,
    });
    mod.notifyReplyFinished();
    if (inFlight) mock.timers.tick(mod.REPLY_SETTLE_MS);
    const { setNotifyWhenReplyFinishes } = store.getState();
    setNotifyWhenReplyFinishes(false);
    setNotifyWhenReplyFinishes(true);
    await settle(() => audio.notes.length, 2);
    assert.deepEqual(audio.notes, REPLY_CHIME);
  });
}

test("a notification still loading is dropped once its switch is off or a new run starts", async () => {
  for (const stop of ["switch", "run"]) {
    const { mod, control, store } = await load({ ...ALERTS_OFF, enabled: true });
    mod.notifyReplyFinished();
    mock.timers.tick(mod.REPLY_SETTLE_MS);
    if (stop === "switch") store.setState({ notifyWhenReplyFinishes: false });
    else mod.cancelReplyFinishedNotification();
    await settle();
    assert.equal(control.sent.length, 0, stop);
  }
});

test("the sound is a searchable switch under the reply notification that previews itself", async () => {
  const tab = readSrc("features/settings/tabs/chat-tab.tsx");
  const at = tab.indexOf('label={t("settings.chat.replyChime")}');
  assert.ok(at > tab.indexOf('label={t("settings.chat.replyNotification")}'));
  const row = tab.slice(at, tab.indexOf("</SettingsRow>", at));
  assert.match(row, /checked=\{chimeWhenReplyFinishes\}/);
  assert.match(row, /if \(checked\) playReplyChime\(\)/);
  const { SETTINGS_SEARCH_INDEX } = await import(
    new URL("../src/features/settings/settings-search.ts", import.meta.url).href
  );
  assert.ok(SETTINGS_SEARCH_INDEX.chat.includes("settings.chat.replyChime"));
  // It follows the account, unlike the notification, which needs this device's permission.
  const sync = readSrc("features/settings/hooks/use-device-settings-sync.ts");
  assert.doesNotMatch(sync, /chimeWhenReplyFinishes/);
});

test("the run adapter cancels on start and notifies once after the stream ends, never on a stop", () => {
  const source = readSrc("features/chat/runtime-provider.tsx");
  const start = source.indexOf("function createPersistedRunAdapter(");
  assert.notEqual(start, -1, "createPersistedRunAdapter is gone");
  const body = source.slice(start, source.indexOf("\nfunction ", start + 1));
  assert.match(
    body,
    /yield\* result;\n\s*\} else \{\n\s*yield await result;\n\s*\}\n\s*if \(!options\.abortSignal\?\.aborted\) \{\n\s*notifyReplyFinished\(\);/,
  );
  assert.equal(body.match(/notifyReplyFinished\(\)/g)?.length, 1);
  assert.match(body, /async \*run\(options\) \{\n\s*cancelReplyFinishedNotification\(\);/);
});

test("the setting is a searchable switch in Chat settings that reverts when refused", async () => {
  const tab = readSrc("features/settings/tabs/chat-tab.tsx");
  const at = tab.indexOf('label={t("settings.chat.replyNotification")}');
  assert.notEqual(at, -1);
  const row = tab.slice(at, tab.indexOf("</SettingsRow>", at));
  assert.match(row, /checked=\{notifyWhenReplyFinishes\}/);
  assert.match(row, /requestReplyFinishedPermission\(\)/);
  assert.match(row, /setNotifyWhenReplyFinishes\(false\)/);
  const { SETTINGS_SEARCH_INDEX } = await import(
    new URL("../src/features/settings/settings-search.ts", import.meta.url)
      .href
  );
  assert.ok(
    SETTINGS_SEARCH_INDEX.chat.includes("settings.chat.replyNotification"),
  );
});

test("re-enabling reply sound during audio wake keeps only the latest preview", async () => {
  const { audio, store } = await load(ALERTS_OFF);
  const chime = await loadChimes();
  let wake = () => {};
  audio.wake = new Promise((resolve) => { wake = resolve; });
  const { setChimeWhenReplyFinishes } = store.getState();
  setChimeWhenReplyFinishes(true);
  const first = chime.playReplyChime();
  setChimeWhenReplyFinishes(false);
  setChimeWhenReplyFinishes(true);
  const second = chime.playReplyChime();
  wake();
  await Promise.all([first, second]);
  assert.deepEqual(audio.notes, REPLY_CHIME);
});

// Let wake callbacks run, then advance the first notes to their audio end events.
async function finishPatterns(audio: Audio) {
  await new Promise((resolve) => setImmediate(resolve));
  for (const end of audio.firstNotes.splice(0)) end();
  await new Promise((resolve) => setImmediate(resolve));
}

for (const first of ["approval", "reply"]) {
  test(`both previews play during audio wake, ${first} first`, async () => {
    const { audio } = await load(ALERTS_OFF);
    const chime = await loadChimes();
    let wake = () => {};
    audio.wake = new Promise((resolve) => { wake = resolve; });
    const previews = first === "reply"
      ? [chime.playReplyChime(), chime.playApprovalChime()]
      : [chime.playApprovalChime(), chime.playReplyChime()];
    wake();
    await finishPatterns(audio);
    await Promise.all(previews);
    const up = [880, 1318.51];
    assert.deepEqual(audio.notes, first === "reply" ? [...REPLY_CHIME, ...up] : [...up, ...REPLY_CHIME]);
    assert.ok(audio.starts[2] > audio.starts[1]);
  });

  for (const cancel of ["neither", "reply", "approval", "both"]) {
    test(`mixed wake, ${first} first, cancel ${cancel}`, async () => {
      const { mod, audio, store } = await load({ ...ALERTS_OFF, chime: true });
      const { alertApprovalNeeded } = await import(
        new URL(`../src/features/chat/utils/approval-alert.ts?bust=${generation}`, import.meta.url).href
      );
      store.getState().setChimeWhenApprovalNeeded(true);
      let wake = () => {};
      audio.wake = new Promise((resolve) => { wake = resolve; });
      let waiting = true;
      const approval = () => alertApprovalNeeded(() => waiting, () => false);
      mod.notifyReplyFinished();
      mock.timers.tick(mod.REPLY_SETTLE_MS - 10);
      if (first === "approval") approval();
      mock.timers.tick(10);
      if (first === "reply") approval();
      assert.equal(audio.waking, 2);
      if (cancel === "reply" || cancel === "both") mod.cancelReplyFinishedNotification();
      if (cancel === "approval" || cancel === "both") waiting = false;
      wake();
      await finishPatterns(audio);
      const up = waiting ? [880, 1318.51] : [];
      const down = cancel === "reply" || cancel === "both" ? [] : REPLY_CHIME;
      // Only alerts that remain eligible may play after the shared wake.
      assert.deepEqual(audio.notes, first === "approval" ? [...up, ...down] : [...down, ...up]);
      assert.equal(audio.suspends, cancel === "both" ? 1 : 0);
      if (audio.notes.length === 4) {
        assert.ok(audio.starts[2] > audio.starts[1], "each pattern must be audible separately");
      }
    });
  }
}

test("starting a run cancels a reply waiting for the approval pattern to finish", async () => {
  const { mod, audio } = await load({ ...ALERTS_OFF, chime: true });
  const chime = await loadChimes();
  mod.notifyReplyFinished();
  mock.timers.tick(mod.REPLY_SETTLE_MS - 50);
  await chime.playApprovalChime();
  mock.timers.tick(50);
  mock.timers.tick(100);
  mod.cancelReplyFinishedNotification();
  await finishPatterns(audio);
  assert.deepEqual(audio.notes, [880, 1318.51]);
});

test("an approval answered while the reply pattern plays stays silent", async () => {
  const { audio } = await load(ALERTS_OFF);
  const chime = await loadChimes();
  await chime.playReplyChime();
  let waiting = true;
  const pending = chime.playApprovalChime(() => waiting);
  waiting = false;
  await finishPatterns(audio);
  await pending;
  assert.deepEqual(audio.notes, REPLY_CHIME);
});

test("repeating a preview during an opposite pattern only plays the latest preview", async () => {
  const { audio } = await load(ALERTS_OFF);
  const chime = await loadChimes();
  await chime.playApprovalChime();
  const first = chime.playReplyChime();
  mock.timers.tick(100);
  const next = chime.playReplyChime();
  await finishPatterns(audio);
  await Promise.all([first, next]);
  assert.deepEqual(audio.notes, [880, 1318.51, ...REPLY_CHIME]);
});

test("a third alert cannot make opposite patterns sound together", async () => {
  const { audio } = await load(ALERTS_OFF);
  const chime = await loadChimes();
  const pending = [
    chime.playApprovalChime(() => true),
    chime.playReplyChime(() => true),
    chime.playApprovalChime(() => true),
  ];
  await finishPatterns(audio);
  await Promise.all(pending);
  assert.equal(audio.notes.length, 6);
  for (let i = 0; i < 6; i += 2) {
    for (let j = 0; j < i; j += 2) {
      if (audio.notes[i] !== audio.notes[j]) {
        assert.ok(Math.abs(audio.starts[i] - audio.starts[j]) > 0.12);
      }
    }
  }
});
