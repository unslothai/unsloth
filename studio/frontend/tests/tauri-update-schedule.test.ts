// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

const STARTUP_DELAY_MS = 5_000;
const PERIODIC_INTERVAL_MS = 60 * 60 * 1_000;
const BUNDLE_POLL_MS = 500;
const BUNDLE_WAIT_MS = 10 * 60 * 1_000;

interface BundleState {
  version: string | null;
  downloaded: boolean;
  downloading: boolean;
}

type UpdateController = {
  checkForUpdate: () => Promise<void>;
  installUpdate: () => Promise<void>;
  retryUpdate: () => Promise<void>;
  skipAndRestart: () => Promise<void>;
};

type Listener = EventListenerOrEventListenerObject;

interface HookHarnessOptions {
  failCheckAt?: number;
  noUpdateAt?: number;
  tauri?: boolean;
  backendUpdate?: "completes" | "fails";
  updateConfirmed?: boolean | (() => boolean);
  engineUpdateInFlight?: () => boolean;
  bundleStates?: BundleState[];
  externalServerPort?: number | null;
  // What start_backend_update reports about the attached server before it settles.
  attachedOutcome?: "stopped" | "gone" | null;
  failListen?: string;
  shellInstallFails?: boolean;
}

function createEventTarget() {
  const listeners = new Map<string, Set<Listener>>();
  return {
    addEventListener(type: string, listener: Listener): void {
      const registered = listeners.get(type) ?? new Set<Listener>();
      registered.add(listener);
      listeners.set(type, registered);
    },
    removeEventListener(type: string, listener: Listener): void {
      listeners.get(type)?.delete(listener);
    },
    fire(type: string): void {
      const event = new Event(type);
      for (const listener of listeners.get(type) ?? []) {
        if (typeof listener === "function") listener(event);
        else listener.handleEvent(event);
      }
    },
    listenerCount(): number {
      let count = 0;
      for (const registered of listeners.values()) count += registered.size;
      return count;
    },
  };
}

function restoreProperty(
  target: object,
  key: PropertyKey,
  descriptor: PropertyDescriptor | undefined,
): void {
  if (descriptor) Object.defineProperty(target, key, descriptor);
  else Reflect.deleteProperty(target, key);
}

function installBrowserClock() {
  const windowTarget = createEventTarget();
  const documentTarget = createEventTarget();
  const timeouts = new Map<number, { callback: () => void; delay: number }>();
  const intervals = new Map<number, { callback: () => void; delay: number }>();
  const originalDescriptors = {
    window: Object.getOwnPropertyDescriptor(globalThis, "window"),
    document: Object.getOwnPropertyDescriptor(globalThis, "document"),
    setTimeout: Object.getOwnPropertyDescriptor(globalThis, "setTimeout"),
    clearTimeout: Object.getOwnPropertyDescriptor(globalThis, "clearTimeout"),
    setInterval: Object.getOwnPropertyDescriptor(globalThis, "setInterval"),
    clearInterval: Object.getOwnPropertyDescriptor(globalThis, "clearInterval"),
    dateNow: Object.getOwnPropertyDescriptor(Date, "now"),
  };
  let hidden = false;
  let now = 1_000;
  let nextTimerId = 1;

  const windowStub = {
    addEventListener: windowTarget.addEventListener,
    removeEventListener: windowTarget.removeEventListener,
  };
  const documentStub = {
    addEventListener: documentTarget.addEventListener,
    removeEventListener: documentTarget.removeEventListener,
  };
  Object.defineProperty(documentStub, "hidden", {
    configurable: true,
    get: () => hidden,
  });

  Object.defineProperties(globalThis, {
    window: { configurable: true, writable: true, value: windowStub },
    document: { configurable: true, writable: true, value: documentStub },
    setTimeout: {
      configurable: true,
      writable: true,
      value: ((callback: () => void, delay = 0) => {
        const id = nextTimerId++;
        timeouts.set(id, { callback, delay });
        return id;
      }) as unknown as typeof setTimeout,
    },
    clearTimeout: {
      configurable: true,
      writable: true,
      value: ((id: number) =>
        timeouts.delete(id)) as unknown as typeof clearTimeout,
    },
    setInterval: {
      configurable: true,
      writable: true,
      value: ((callback: () => void, delay = 0) => {
        const id = nextTimerId++;
        intervals.set(id, { callback, delay });
        return id;
      }) as unknown as typeof setInterval,
    },
    clearInterval: {
      configurable: true,
      writable: true,
      value: ((id: number) =>
        intervals.delete(id)) as unknown as typeof clearInterval,
    },
  });
  Object.defineProperty(Date, "now", {
    configurable: true,
    writable: true,
    value: () => now,
  });

  return {
    activeTimers: () => timeouts.size + intervals.size,
    advance: (elapsed: number) => {
      now += elapsed;
    },
    delays: () => [
      ...[...timeouts.values()].map(({ delay }) => delay),
      ...[...intervals.values()].map(({ delay }) => delay),
    ],
    fireDocument: (type: string) => documentTarget.fire(type),
    fireIntervals: (delay: number) => {
      for (const timer of intervals.values()) {
        if (timer.delay === delay) timer.callback();
      }
    },
    fireTimeouts: (delay: number) => {
      for (const [id, timer] of [...timeouts]) {
        if (timer.delay !== delay) continue;
        timeouts.delete(id);
        timer.callback();
      }
    },
    fireWindow: (type: string) => windowTarget.fire(type),
    listenerCount: () =>
      windowTarget.listenerCount() + documentTarget.listenerCount(),
    setHidden: (nextHidden: boolean) => {
      hidden = nextHidden;
    },
    restore(): void {
      restoreProperty(globalThis, "window", originalDescriptors.window);
      restoreProperty(globalThis, "document", originalDescriptors.document);
      restoreProperty(globalThis, "setTimeout", originalDescriptors.setTimeout);
      restoreProperty(
        globalThis,
        "clearTimeout",
        originalDescriptors.clearTimeout,
      );
      restoreProperty(
        globalThis,
        "setInterval",
        originalDescriptors.setInterval,
      );
      restoreProperty(
        globalThis,
        "clearInterval",
        originalDescriptors.clearInterval,
      );
      restoreProperty(Date, "now", originalDescriptors.dateNow);
    },
  };
}

function createHookReact() {
  const effects: Array<() => unknown> = [];
  const cleanups: Array<() => void> = [];
  const statusUpdates: string[] = [];
  const progressUpdates: number[] = [];
  let stateIndex = 0;
  return {
    react: {
      useState<T>(initial: T): [T, (next: unknown) => void] {
        const index = stateIndex++;
        return [
          initial,
          (next: unknown) => {
            if (index === 0 && typeof next === "string")
              statusUpdates.push(next);
            if (typeof next === "number") progressUpdates.push(next);
          },
        ];
      },
      useRef<T>(initial: T): { current: T } {
        return { current: initial };
      },
      useEffect(effect: () => unknown): void {
        effects.push(effect);
      },
    },
    mount(): void {
      for (const effect of effects) {
        const cleanup = effect();
        if (typeof cleanup === "function") cleanups.push(cleanup as () => void);
      }
    },
    unmount(): void {
      for (const cleanup of cleanups.splice(0)) cleanup();
    },
    progressUpdates,
    statusUpdates,
  };
}

function hookHarness(
  t: TestContext,
  {
    failCheckAt,
    noUpdateAt,
    tauri = true,
    backendUpdate = "fails",
    updateConfirmed = true,
    engineUpdateInFlight = () => false,
    bundleStates = [{ version: null, downloaded: false, downloading: false }],
    externalServerPort = null,
    attachedOutcome = null,
    failListen,
    shellInstallFails = false,
  }: HookHarnessOptions = {},
) {
  const browser = installBrowserClock();
  const host = createHookReact();
  t.after(() => {
    host.unmount();
    browser.restore();
  });
  let checks = 0;
  let polls = 0;
  let relaunches = 0;
  let backendUpdates = 0;
  const backendUpdateArgs: unknown[] = [];
  const attachment: string[] = [];
  let serverStarts = 0;
  const events = new Map<string, Set<(event: { payload: unknown }) => void>>();
  const emit = (name: string, payload?: unknown) => {
    for (const callback of events.get(name) ?? []) callback({ payload });
  };
  const download: {
    attached: string[];
    released: number;
    started: number;
    report: (percent: number) => void;
  } = {
    attached: [],
    released: 0,
    started: 0,
    report: () => {
      throw new Error("no download listener is attached");
    },
  };
  const hook = loadWithStubs<{
    useTauriUpdate: (
      externalServerPort?: number | null,
      attachedServer?: {
        pause: () => void;
        resume: (port: number) => void;
        release: () => void;
        recover: () => void;
      },
    ) => UpdateController;
  }>(new URL("../src/hooks/use-tauri-update.ts", import.meta.url), {
    react: host.react,
    "@/lib/api-base": { isTauri: tauri },
    "@/lib/desktop-update-activity": { engineUpdateInFlight },
    "@/lib/tauri-diagnostics": {
      copySupportDiagnostics: async () => ({ copied: true }),
    },
    "@/lib/tauri-updater": {
      checkDesktopUpdate: () => {
        checks += 1;
        if (checks === failCheckAt) throw new Error("update check failed");
        if (checks === noUpdateAt) return Promise.resolve(null);
        return Promise.resolve({
          version: "2.0.0",
          currentVersion: "1.0.0",
          rawJson: {},
        });
      },
      desktopUpdateBundleStatus: () => {
        const state = bundleStates[Math.min(polls, bundleStates.length - 1)];
        polls += 1;
        return Promise.resolve(state);
      },
      downloadDesktopUpdate: () => {
        download.started += 1;
        return Promise.resolve();
      },
      installDesktopUpdate: () =>
        shellInstallFails
          ? Promise.reject(new Error("bundle install failed"))
          : Promise.resolve(),
      listenDesktopUpdateDownload: (
        version: string,
        onProgress: (percent: number) => void,
      ) => {
        download.attached.push(version);
        download.report = onProgress;
        return Promise.resolve(() => {
          download.released += 1;
        });
      },
      sameUpdateVersion: (left: string | null | undefined, right: string) =>
        Boolean(left) && left === right,
    },
    "@/lib/toast": { toast: { error: () => undefined } },
    "@tauri-apps/api/core": {
      invoke: async (command: string, args?: unknown) => {
        if (command === "desktop_update_policy") {
          return {
            mode: "in_app",
            releasePageBaseUrl: "https://example.com/",
            releaseTagPrefix: "v",
          };
        }
        if (command === "desktop_update_cleanup_armed") return true;
        if (command === "confirm_backend_update")
          return typeof updateConfirmed === "function" ? updateConfirmed() : updateConfirmed;
        if (command === "start_server") {
          serverStarts += 1;
          return undefined;
        }
        if (command === "start_backend_update") {
          backendUpdates += 1;
          backendUpdateArgs.push(args);
          const stopAttachedPort = (args as { stopAttachedPort?: number | null })
            ?.stopAttachedPort;
          if (stopAttachedPort != null && attachedOutcome) {
            emit("update-attached-server", attachedOutcome);
          }
          if (backendUpdate === "fails")
            throw new Error("backend update failed");
          queueMicrotask(() => emit("update-complete"));
          return undefined;
        }
        if (command === "set_renderer_activity") return undefined;
        if (command === "mark_in_app_relaunch") return undefined;
        if (command === "resume_desktop_update_cleanup") return undefined;
        throw new Error(`unexpected invoke: ${command}`);
      },
    },
    "@tauri-apps/api/event": {
      listen: async (
        name: string,
        callback: (event: { payload: unknown }) => void,
      ) => {
        if (name === failListen) throw new Error(`listen ${name} failed`);
        const registered =
          events.get(name) ?? new Set<(event: { payload: unknown }) => void>();
        registered.add(callback);
        events.set(name, registered);
        return () => {
          registered.delete(callback);
        };
      },
    },
    "@tauri-apps/plugin-process": {
      relaunch: async () => {
        relaunches += 1;
      },
    },
  });
  const controller = hook.useTauriUpdate(externalServerPort, {
    pause: () => attachment.push("pause"),
    resume: (port) => attachment.push(`resume:${port}`),
    release: () => attachment.push("release"),
    recover: () => attachment.push("recover"),
  });
  host.mount();
  return {
    browser,
    checks: () => checks,
    controller,
    download,
    host,
    polls: () => polls,
    progressUpdates: host.progressUpdates,
    relaunches: () => relaunches,
    backendUpdates: () => backendUpdates,
    backendUpdateArgs,
    attachment,
    serverStarts: () => serverStarts,
    statusUpdates: host.statusUpdates,
  };
}

function settle(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

test("the desktop hook checks at startup and every hour", async (t) => {
  const hook = hookHarness(t);
  assert.deepEqual(hook.browser.delays(), [
    STARTUP_DELAY_MS,
    PERIODIC_INTERVAL_MS,
  ]);

  hook.browser.fireWindow("focus");
  await settle();
  assert.equal(hook.checks(), 0);

  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.checks(), 1);

  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  await settle();
  assert.equal(hook.checks(), 2);
});

test("a manual check suppresses only the startup check", async (t) => {
  const hook = hookHarness(t);
  await hook.controller.checkForUpdate();

  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.checks(), 1);

  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  await settle();
  assert.equal(hook.checks(), 2);
});

test("a periodic recheck keeps an offered update available", async (t) => {
  const hook = hookHarness(t);
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.statusUpdates.at(-1), "available");

  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  await settle();
  assert.equal(hook.checks(), 2);
  assert.equal(hook.statusUpdates.at(-1), "available");
});

test("a failed periodic recheck preserves an untouched offer", async (t) => {
  const hook = hookHarness(t, { failCheckAt: 2 });
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.statusUpdates.at(-1), "available");

  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  await settle();
  assert.equal(hook.checks(), 2);
  assert.equal(hook.statusUpdates.at(-1), "available");
});

test("a withdrawn offer goes back to idle", async (t) => {
  const hook = hookHarness(t, { noUpdateAt: 2 });
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.statusUpdates.at(-1), "available");

  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  await settle();
  assert.equal(hook.checks(), 2);
  assert.equal(hook.statusUpdates.at(-1), "idle");
});

test("scheduled checks leave a failed install in its error state", async (t) => {
  const hook = hookHarness(t);
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.statusUpdates.at(-1), "available");

  await hook.controller.installUpdate();
  await settle();
  assert.equal(hook.statusUpdates.at(-1), "error");

  hook.browser.advance(PERIODIC_INTERVAL_MS + 1);
  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  hook.browser.fireWindow("focus");
  await settle();
  assert.equal(hook.checks(), 1);
  assert.equal(hook.statusUpdates.at(-1), "error");
});

test("keeping training at the update prompt keeps the update on offer", async (t) => {
  const hook = hookHarness(t, { updateConfirmed: false });
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();

  await hook.controller.installUpdate();
  await settle();
  assert.equal(hook.backendUpdates(), 0);
  assert.deepEqual(hook.statusUpdates, ["checking", "available"]);
});

test("an attached server that stopped is released and the update proceeds", async (t) => {
  let confirmed = false;
  const hook = hookHarness(t, {
    externalServerPort: 8888,
    backendUpdate: "completes",
    attachedOutcome: "stopped",
    updateConfirmed: () => confirmed,
  });
  await hook.controller.checkForUpdate();

  // Declining the prompt leaves the attachment alone.
  await hook.controller.installUpdate();
  assert.deepEqual(hook.attachment, []);
  assert.equal(hook.backendUpdates(), 0);

  confirmed = true;
  await hook.controller.installUpdate();
  assert.deepEqual(hook.backendUpdateArgs, [{ stopAttachedPort: 8888 }]);
  assert.deepEqual(hook.attachment, ["pause", "release"]);
});

test("without the native word that the server stopped, a failed update stays attached", async (t) => {
  // The command fails over IPC (a refusal, a failed stop) and never reports the server gone.
  const hook = hookHarness(t, { externalServerPort: 8888 });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.equal(hook.statusUpdates.at(-1), "error");
  assert.deepEqual(hook.attachment, ["pause", "resume:8888"]);

  // Still attached: a retry names the same server, and skipping starts no second backend.
  await hook.controller.retryUpdate();
  assert.deepEqual(hook.backendUpdateArgs, [
    { stopAttachedPort: 8888 },
    { stopAttachedPort: 8888 },
  ]);
  await hook.controller.skipAndRestart();
  assert.equal(hook.serverStarts(), 0);
  assert.equal(hook.statusUpdates.at(-1), "idle");
});

test("a failed update after the attached server stopped forgets its port", async (t) => {
  // Stopped, then the update failed (a supervisor may have restarted the server meanwhile).
  const hook = hookHarness(t, { externalServerPort: 8888, attachedOutcome: "stopped" });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.deepEqual(hook.attachment, ["pause", "release"]);

  // Whatever holds 8888 now is not the server the user chose to stop.
  await hook.controller.retryUpdate();
  assert.deepEqual(hook.backendUpdateArgs, [
    { stopAttachedPort: 8888 },
    { stopAttachedPort: null },
  ]);
  // Skip reruns preflight, which reattaches to a restarted server, instead of starting a backend.
  await hook.controller.skipAndRestart();
  assert.equal(hook.serverStarts(), 0);
  assert.deepEqual(hook.attachment, ["pause", "release", "recover"]);
});

test("a failed app install after an attached update lets preflight restart the backend", async (t) => {
  const hook = hookHarness(t, {
    externalServerPort: 8888,
    backendUpdate: "completes",
    attachedOutcome: "stopped",
    shellInstallFails: true,
  });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.equal(hook.serverStarts(), 0);
  assert.deepEqual(hook.attachment, ["pause", "release", "recover"]);
  assert.equal(hook.statusUpdates.at(-1), "idle");
});

test("a failed app install after an owned update restarts the backend directly", async (t) => {
  const hook = hookHarness(t, { backendUpdate: "completes", shellInstallFails: true });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.equal(hook.serverStarts(), 1);
  assert.deepEqual(hook.attachment, []);
});

test("the command's own result ends the backend phase, whatever the events do", async (t) => {
  const hook = hookHarness(t, {
    externalServerPort: 8888,
    backendUpdate: "completes",
    attachedOutcome: "stopped",
    failListen: "update-complete",
  });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.deepEqual(hook.attachment, ["pause", "release"]);
  assert.equal(hook.relaunches(), 1);
});

for (const failListen of ["update-progress", "update-attached-server"]) {
  test(`a failed ${failListen} listener leaves no health poll paused`, async (t) => {
    const hook = hookHarness(t, { externalServerPort: 8888, failListen });
    await hook.controller.checkForUpdate();
    await hook.controller.installUpdate();
    assert.equal(hook.statusUpdates.at(-1), "error");
    assert.equal(hook.backendUpdates(), 0);
    // Every pause is settled, and never by leaving attached mode.
    const paused = hook.attachment.filter((step) => step === "pause").length;
    assert.equal(paused, hook.attachment.length - paused);
    assert.ok(!hook.attachment.includes("release"));
  });
}

test("updating an owned server asks to stop nothing else", async (t) => {
  const hook = hookHarness(t);
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.deepEqual(hook.attachment, []);
  assert.deepEqual(hook.backendUpdateArgs, [{ stopAttachedPort: null }]);
});

test("retries keep the engine snapshot and a fresh install takes a new one", async (t) => {
  let confirmed = true;
  let active = true;
  const snapshots: boolean[] = [];
  const hook = hookHarness(t, {
    updateConfirmed: () => confirmed,
    engineUpdateInFlight: () => {
      snapshots.push(active);
      return active;
    },
  });
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.equal(hook.statusUpdates.at(-1), "error");

  active = false;
  await hook.controller.retryUpdate();
  confirmed = false;
  await hook.controller.retryUpdate();
  assert.equal(hook.backendUpdates(), 2);
  assert.deepEqual(snapshots, [true]);

  await hook.controller.skipAndRestart();
  assert.equal(hook.statusUpdates.at(-1), "idle");
  confirmed = true;
  await hook.controller.checkForUpdate();
  await hook.controller.installUpdate();
  assert.equal(hook.backendUpdates(), 3);
  assert.deepEqual(snapshots, [true, false]);
});

test("a bundle download the update did not start reports its progress", async (t) => {
  const hook = hookHarness(t, {
    backendUpdate: "completes",
    bundleStates: [
      { version: "2.0.0", downloaded: false, downloading: true },
      { version: "2.0.0", downloaded: false, downloading: true },
      { version: "2.0.0", downloaded: true, downloading: false },
    ],
  });
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();

  const installing = hook.controller.installUpdate();
  await settle();
  assert.deepEqual(hook.download.attached, ["2.0.0"]);
  hook.download.report(40);

  hook.browser.fireTimeouts(BUNDLE_POLL_MS);
  await settle();
  assert.deepEqual(hook.download.attached, ["2.0.0"]);

  hook.browser.fireTimeouts(BUNDLE_POLL_MS);
  await settle();
  await installing;

  assert.equal(hook.polls(), 3);
  assert.equal(hook.download.started, 0);
  assert.equal(hook.download.released, 1);
  assert.ok(hook.progressUpdates.includes(40));
  assert.equal(hook.progressUpdates.at(-1), 100);
  assert.equal(hook.relaunches(), 1);
});

test("waiting out a bundle download the update did not start is bounded", async (t) => {
  const hook = hookHarness(t, {
    backendUpdate: "completes",
    bundleStates: [{ version: "2.0.0", downloaded: false, downloading: true }],
  });
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();

  const installing = hook.controller.installUpdate();
  await settle();
  assert.deepEqual(hook.download.attached, ["2.0.0"]);

  hook.browser.advance(BUNDLE_WAIT_MS);
  hook.browser.fireTimeouts(BUNDLE_POLL_MS);
  await settle();
  await installing;

  assert.equal(hook.download.started, 1);
  assert.equal(hook.download.released, 1);
});

test("restoring an overdue hidden window checks immediately", async (t) => {
  const hook = hookHarness(t);
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  await settle();
  assert.equal(hook.checks(), 1);

  hook.browser.setHidden(true);
  hook.browser.advance(PERIODIC_INTERVAL_MS + 1);
  hook.browser.fireDocument("visibilitychange");
  await settle();
  assert.equal(hook.checks(), 1);

  hook.browser.setHidden(false);
  hook.browser.fireDocument("visibilitychange");
  hook.browser.fireWindow("focus");
  await settle();
  assert.equal(hook.checks(), 2);
});

test("unmount removes update timers and wake listeners", async (t) => {
  const hook = hookHarness(t);
  assert.equal(hook.browser.activeTimers(), 2);
  assert.equal(hook.browser.listenerCount(), 2);

  hook.host.unmount();
  assert.equal(hook.browser.activeTimers(), 0);
  assert.equal(hook.browser.listenerCount(), 0);

  hook.browser.advance(PERIODIC_INTERVAL_MS + 1);
  hook.browser.fireTimeouts(STARTUP_DELAY_MS);
  hook.browser.fireIntervals(PERIODIC_INTERVAL_MS);
  hook.browser.fireDocument("visibilitychange");
  hook.browser.fireWindow("focus");
  await settle();
  assert.equal(hook.checks(), 0);
});

test("web sessions do not schedule desktop update checks", (t) => {
  const hook = hookHarness(t, { tauri: false });
  assert.equal(hook.browser.activeTimers(), 0);
  assert.equal(hook.browser.listenerCount(), 0);
});
