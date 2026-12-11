// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: selected-profile origin sync expectation narrowed for Task 5.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { after, type TestContext } from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Profile = { id: string; name: string; hubUrl: string; hubId?: string };
type ProfileState = { profiles: Profile[]; selectedProfileId: string | null };
type ApiTarget =
  | { kind: "local"; port: number }
  | { kind: "remote"; profileId: string; baseUrl: string };

type RemoteRecovery = {
  retry: () => void | Promise<void>;
  signIn: () => void | Promise<void>;
  useLocal: () => void | Promise<void>;
};

type BackendHook = {
  status: string;
  error: string | null;
  retry: () => void;
  remoteRecovery: RemoteRecovery | null;
};

type Effect = () => void | (() => void);
type EffectRecord = {
  dependencies: readonly unknown[];
  cleanup: (() => void) | null;
};

function reactRuntime() {
  const states: unknown[] = [];
  const effects = new Map<number, EffectRecord>();
  let cursor = 0;
  let dirty = false;
  const queued: Array<{ index: number; effect: Effect; dependencies: readonly unknown[] }> = [];

  function slot<T>(initial: T): [number, T] {
    const index = cursor++;
    if (!(index in states)) states[index] = initial;
    return [index, states[index] as T];
  }

  const react = {
    useState<T>(initial: T | (() => T)) {
      const initialValue =
        typeof initial === "function" ? (initial as () => T)() : initial;
      const [index, value] = slot(initialValue);
      const setValue = (next: T | ((current: T) => T)) => {
        const previous = states[index] as T;
        const value =
          typeof next === "function"
            ? (next as (current: T) => T)(previous)
            : next;
        if (Object.is(previous, value)) return;
        states[index] = value;
        dirty = true;
      };
      return [value, setValue] as const;
    },
    useRef<T>(initial: T) {
      return slot({ current: initial })[1];
    },
    useCallback<T>(callback: T): T {
      slot(null);
      return callback;
    },
    useSyncExternalStore<T>(
      _subscribe: (listener: () => void) => () => void,
      getSnapshot: () => T,
    ): T {
      slot(null);
      return getSnapshot();
    },
    useEffect(effect: Effect, dependencies: readonly unknown[] = []) {
      const index = cursor++;
      const previous = effects.get(index);
      const changed =
        !previous ||
        previous.dependencies.length !== dependencies.length ||
        dependencies.some(
          (dependency, position) =>
            !Object.is(dependency, previous.dependencies[position]),
        );
      if (changed) queued.push({ index, effect, dependencies });
    },
  };

  function flushEffects(): void {
    for (const { index, effect, dependencies } of queued.splice(0)) {
      effects.get(index)?.cleanup?.();
      const cleanup = effect();
      effects.set(index, {
        dependencies,
        cleanup: typeof cleanup === "function" ? cleanup : null,
      });
    }
  }

  async function settle<T>(body: () => T): Promise<T> {
    let result: T | undefined;
    let stable = 0;
    for (let pass = 0; pass < 40 && stable < 4; pass += 1) {
      cursor = 0;
      dirty = false;
      result = body();
      flushEffects();
      for (let microtask = 0; microtask < 8; microtask += 1) {
        await Promise.resolve();
      }
      stable = dirty ? 0 : stable + 1;
    }
    assert.ok(stable >= 4, "hook did not settle");
    return result as T;
  }

  function unmount(): void {
    for (const effect of effects.values()) effect.cleanup?.();
    effects.clear();
  }

  return { react, settle, unmount };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const previousWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
after(() => {
  if (previousWindow) Object.defineProperty(globalThis, "window", previousWindow);
  else Reflect.deleteProperty(globalThis, "window");
});

function installWindow(): {
  emit: (type: string, detail?: unknown) => void;
} {
  const listeners = new Map<string, Set<(event: Event) => void>>();
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      addEventListener: (type: string, listener: (event: Event) => void) => {
        const registered = listeners.get(type) ?? new Set<(event: Event) => void>();
        registered.add(listener);
        listeners.set(type, registered);
      },
      removeEventListener: (type: string, listener: (event: Event) => void) => {
        listeners.get(type)?.delete(listener);
      },
    },
  });
  return {
    emit: (type: string, detail?: unknown) => {
      for (const listener of listeners.get(type) ?? []) {
        listener({ type, detail } as unknown as Event);
      }
    },
  };
}

const LOCAL_LIFECYCLE_COMMANDS = [
  "desktop_preflight",
  "start_server",
  "start_managed_server",
  "start_install",
  "start_managed_repair",
  "stop_server",
];

function backendHarness(
  t: TestContext,
  options: {
    profileState: ProfileState;
    verify?: () => Promise<unknown>;
    synchronize?: () => Promise<{ reloadRequired: boolean }>;
    preflight?: () => unknown;
    relaunch?: () => Promise<void>;
  },
) {
  const runtime = reactRuntime();
  t.after(() => runtime.unmount());
  const { emit: emitWindowEvent } = installWindow();
  // Capture intervals instead of letting them run on real time: the remote hub
  // health poll is 60 s, so tests fire its callback directly.
  type CapturedInterval = {
    id: number;
    callback: () => void | Promise<void>;
    ms: number;
  };
  const intervals: CapturedInterval[] = [];
  let nextIntervalId = 0;
  const originalSetInterval = globalThis.setInterval;
  const originalClearInterval = globalThis.clearInterval;
  globalThis.setInterval = ((callback: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => {
    const id = ++nextIntervalId;
    intervals.push({
      id,
      callback: () => callback(...args),
      ms: ms ?? 0,
    });
    return id;
  }) as typeof setInterval;
  globalThis.clearInterval = ((id?: unknown) => {
    const index = intervals.findIndex((interval) => interval.id === id);
    if (index >= 0) intervals.splice(index, 1);
  }) as typeof clearInterval;
  t.after(() => {
    globalThis.setInterval = originalSetInterval;
    globalThis.clearInterval = originalClearInterval;
  });
  const hubVerifications: string[] = [];
  const clearedSessions: Array<string | null> = [];
  const defaultVerify = async () => ({
    service: "Unsloth UI Backend",
    studioRootId: "root",
  });
  const storedState: ProfileState = {
    profiles: options.profileState.profiles.map((profile) => ({ ...profile })),
    selectedProfileId: options.profileState.selectedProfileId,
  };
  const commands: string[] = [];
  const invocations: Array<{ command: string; args: unknown }> = [];
  const remoteTargets: Array<{ profileId: string; baseUrl: string }> = [];
  const localTargets: number[] = [];
  const selected: Array<string | null> = [];
  let relaunches = 0;
  let targetGeneration = 1;
  let target: ApiTarget = { kind: "local", port: 0 };
  const backendEvents = new Map<
    string,
    Set<(event: { payload: unknown }) => void>
  >();
  const hook = loadWithStubs<{ useTauriBackend: () => BackendHook }>(
    new URL("../src/hooks/use-tauri-backend.ts", import.meta.url),
    {
      react: runtime.react,
      "@/lib/api-base": {
        isTauri: true,
        setApiBase: (port: number) => {
          localTargets.push(port);
          target = { kind: "local", port };
          targetGeneration += 1;
        },
        getApiTarget: () => target,
        getApiTargetGeneration: () => targetGeneration,
      },
      "@/lib/api-target": {
        setRemoteApiBase: (profileId: string, baseUrl: string) => {
          remoteTargets.push({ profileId, baseUrl });
          target = { kind: "remote", profileId, baseUrl };
          targetGeneration += 1;
        },
      },
      "@/lib/toast": { toast: { error: () => undefined } },
      "@/hooks/use-hardware-info": { invalidateHardwareInfo: () => undefined },
      "@/hooks/backend-preflight-message": {
        MANAGED_ENVIRONMENT_BUSY: "busy",
        MANAGED_ENVIRONMENT_UPDATING: "updating",
        preflightStaleMessage: () => "stale",
        runtimeRepairFailureMessage: () => "repair failed",
        runtimeRepairRecurrenceMessage: () => "repair recurred",
        isLlamaRuntimeReason: () => false,
      },
      "@/hooks/runtime-repair-history": {
        recordRuntimeRepair: () => undefined,
        wasRuntimeRepairedRecently: () => false,
      },
      "@/lib/tauri-diagnostics": {
        copySupportDiagnostics: async () => ({ copied: true }),
      },
      "@/features/auth": {
        clearTauriAuthFailure: () => undefined,
        getTauriAuthFailure: () => null,
        CONNECTION_PROFILE_SELECTED_EVENT: "unsloth:connection-profile-selected",
        loadConnectionProfiles: () => storedState,
        saveConnectionProfiles: (profiles: Profile[]) => {
          storedState.profiles = profiles.map((profile) => ({ ...profile }));
        },
        readProfileSession: () => ({ accessToken: null }),
        clearProfileSession: (profileId: string | null) => {
          clearedSessions.push(profileId);
        },
        sessionAccount: () => null,
        selectConnectionProfile: (profileId: string | null) => {
          selected.push(profileId);
          storedState.selectedProfileId = profileId;
        },
        verifyStudioHub: (...args: unknown[]) => {
          hubVerifications.push(String(args[0]));
          return (options.verify ?? defaultVerify)();
        },
      },
      "@/lib/account-transition": {
        switchBrowserAccountProfile: async () => false,
      },
      "@/components/tauri/closing-signal": {
        APP_CLOSING_CANCELLED_EVENT: "closing-cancelled",
        APP_CLOSING_EVENT: "closing",
        clearAppClosing: () => undefined,
        isAppClosing: () => false,
        markAppClosing: () => undefined,
        subscribeAppClosing: () => () => undefined,
      },
      "@/components/tauri/startup-messages": {
        INITIAL_STARTUP_MESSAGE: { title: "initial" },
        SERVER_STARTUP_MESSAGE: { title: "server" },
        UPDATE_STARTUP_MESSAGE: { title: "update" },
        startupMessageFromLog: (current: unknown) => current,
      },
      "./server-stop-intent": {
        clearServerStopIntent: () => undefined,
        hasServerStopIntent: () => false,
        markServerStopIntent: () => undefined,
      },
      "./managed-server-port": {
        createPortWakeSignal: () => ({ wait: async () => null, notify: () => undefined }),
        waitForManagedServerPort: async () => ({ status: "aborted" }),
      },
      "@tauri-apps/api/core": {
        invoke: async (command: string, args?: unknown) => {
          commands.push(command);
          invocations.push({ command, args });
          if (command === "sync_remote_profiles") {
            return (
              options.synchronize?.() ?? Promise.resolve({ reloadRequired: false })
            );
          }
          if (command === "desktop_preflight") {
            return (
              options.preflight?.() ?? {
                disposition: "not_installed",
                reason: null,
                port: null,
                can_auto_repair: false,
                managed_bin: null,
              }
            );
          }
          return null;
        },
      },
      "@tauri-apps/api/event": {
        listen: async (
          name: string,
          callback: (event: { payload: unknown }) => void,
        ) => {
          const listeners =
            backendEvents.get(name) ??
            new Set<(event: { payload: unknown }) => void>();
          listeners.add(callback);
          backendEvents.set(name, listeners);
          return () => {
            listeners.delete(callback);
          };
        },
      },
      "@tauri-apps/plugin-process": {
        relaunch: async () => {
          relaunches += 1;
          await options.relaunch?.();
        },
      },
    },
  );

  return {
    commands,
    invocations,
    remoteTargets,
    localTargets,
    selected,
    intervals,
    hubVerifications,
    clearedSessions,
    storedProfiles: () => storedState.profiles,
    emitWindowEvent,
    unmount: () => runtime.unmount(),
    settle: () => runtime.settle(() => hook.useTauriBackend()),
    // React 18 StrictMode mounts, runs effect cleanups, then mounts again with state
    // and refs preserved: the hydration effect runs twice for one mount.
    remount: async () => {
      runtime.unmount();
      return runtime.settle(() => hook.useTauriBackend());
    },
    activateRemoteTarget: () => {
      target = {
        kind: "remote",
        profileId: "office",
        baseUrl: "https://studio.example.com/base",
      };
      targetGeneration += 1;
    },
    emit: (name: string, payload?: unknown) => {
      for (const listener of backendEvents.get(name) ?? []) {
        listener({ payload });
      }
    },
    get relaunches() {
      return relaunches;
    },
  };
}

const REMOTE_STATE: ProfileState = {
  profiles: [
    {
      id: "office",
      name: "Office",
      hubUrl: "https://studio.example.com/base",
    },
    {
      id: "tailnet",
      name: "Tailnet",
      hubUrl: "http://studio.tail1234.ts.net:8000",
    },
  ],
  selectedProfileId: "office",
};

test("profile hydration gates preflight until native CSP synchronization finishes", async (t) => {
  const synchronization = deferred<{ reloadRequired: boolean }>();
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: () => synchronization.promise,
  });
  await run.settle();
  assert.equal(run.commands.includes("desktop_preflight"), false);

  synchronization.resolve({ reloadRequired: false });
  const result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.commands.includes("desktop_preflight"), false);
});

test("profile synchronization sends every stored verified public hub URL", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  await run.settle();

  assert.deepEqual(
    run.invocations.filter(({ command }) => command === "sync_remote_profiles"),
    [
      {
        command: "sync_remote_profiles",
        args: {
          hubUrls: [
            "https://studio.example.com/base",
            "http://studio.tail1234.ts.net:8000",
          ],
        },
      },
    ],
  );
});

test("a hydrated local default keeps exactly one ordinary preflight", async (t) => {
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
  });
  const result = await run.settle();

  assert.equal(result.status, "not-installed");
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );
  assert.equal(run.relaunches, 0);
});

test("a healthy remote tray retry keeps the mounted session instead of reconnecting", async (t) => {
  let verifications = 0;
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      verifications += 1;
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
  });
  const first = await run.settle();
  assert.equal(first.status, "running");
  assert.equal(verifications, 1);

  run.emit("tray-toggle-server");
  const result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(verifications, 1, "the tray re-ran remote verification");
  assert.equal(run.remoteTargets.length, 1, "the tray reset the remote target");
  assert.equal(run.commands.includes("desktop_preflight"), false);
});

test("a local preflight finishing after remote activation publishes no local target or status", async (t) => {
  const preflight = deferred<unknown>();
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
    preflight: () => preflight.promise,
  });
  const pending = await run.settle();
  assert.equal(pending.status, "checking");
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );

  run.activateRemoteTarget();
  preflight.resolve({
    disposition: "attached_ready",
    reason: null,
    port: 8888,
    can_auto_repair: false,
    managed_bin: null,
  });
  const result = await run.settle();

  assert.notEqual(result.status, "running", "the stale preflight published running");
  assert.deepEqual(run.localTargets, [], "the stale preflight republished loopback");
  assert.equal(run.commands.includes("stop_server"), false);
});

test("a cold restored remote profile never invokes local backend lifecycle", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  const result = await run.settle();

  assert.equal(result.status, "running");
  assert.deepEqual(run.remoteTargets, [
    { profileId: "office", baseUrl: "https://studio.example.com/base" },
  ]);
  assert.deepEqual(
    run.commands.filter((command) => LOCAL_LIFECYCLE_COMMANDS.includes(command)),
    [],
  );
});

test("a failed hub exposes retry, remote sign-in, and explicit local recovery without silent fallback", async (t) => {
  let healthy = false;
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      if (!healthy) throw new Error("hub unavailable");
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /hub unavailable/);
  assert.ok(result.remoteRecovery);
  assert.equal(typeof result.remoteRecovery.retry, "function");
  assert.equal(typeof result.remoteRecovery.signIn, "function");
  assert.equal(typeof result.remoteRecovery.useLocal, "function");
  assert.equal(run.commands.includes("desktop_preflight"), false);

  healthy = true;
  await result.remoteRecovery.retry();
  result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.commands.includes("desktop_preflight"), false);
});

test("a successful remote connect starts a 60-second hub health poll for the active hub only", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  const result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(run.intervals.length, 1, "no health poll started after connect");
  assert.equal(run.intervals[0].ms, 60_000, "the health poll runs faster than 60 s");
  assert.deepEqual(run.hubVerifications, ["https://studio.example.com/base"]);
});

test("local mode starts no hub health poll", async (t) => {
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
  });
  const result = await run.settle();

  assert.equal(result.status, "not-installed");
  assert.deepEqual(run.intervals, []);
  assert.deepEqual(run.hubVerifications, []);
});

test("a failed hub connect starts no health poll", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      throw new Error("hub unavailable");
    },
  });
  const result = await run.settle();

  assert.equal(result.status, "error");
  assert.deepEqual(run.intervals, [], "a never-healthy hub must not be polled");
  assert.equal(run.hubVerifications.length, 1);
});

test("a hub answering with a different install identity is refused at connect", async (t) => {
  const run = backendHarness(t, {
    profileState: {
      profiles: [
        {
          id: "office",
          name: "Office",
          hubUrl: "https://studio.example.com/base",
          hubId: "original-install",
        },
      ],
      selectedProfileId: "office",
    },
    verify: async () => ({
      service: "Unsloth UI Backend",
      studioRootId: "reinstalled-install",
    }),
  });
  const result = await run.settle();

  // The saved session belongs to the paired install: a reinstalled hub or a
  // repointed tunnel surfaces as an error, never as a silent reconnect.
  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /not the install this profile was paired with/);
  assert.deepEqual(run.intervals, [], "an identity-mismatched hub must not be polled");
  assert.deepEqual(run.localTargets, [], "the refusal fell back to loopback");
  // The refusal also retires the paired install's stored session, so no
  // later request can present its tokens to the install that replaced it.
  assert.deepEqual(run.clearedSessions, ["office"]);
});

test("recovery sign-in cannot bypass an identity refusal", async (t) => {
  const run = backendHarness(t, {
    profileState: {
      profiles: [
        {
          id: "office",
          name: "Office",
          hubUrl: "https://studio.example.com/base",
          hubId: "original-install",
        },
      ],
      selectedProfileId: "office",
    },
    verify: async () => ({
      service: "Unsloth UI Backend",
      studioRootId: "reinstalled-install",
    }),
  });
  const refused = await run.settle();
  assert.equal(refused.status, "error");
  assert.ok(refused.remoteRecovery, "the error state offers recovery");

  await refused.remoteRecovery!.signIn();
  const after = await run.settle();

  // Sign-in re-verifies and refuses again instead of running against the
  // install the profile was not paired with.
  assert.equal(after.status, "error");
  assert.match(after.error ?? "", /not the install this profile was paired with/);
  assert.deepEqual(run.clearedSessions, ["office", "office"]);
});

test("an identity-less hub is fenced like an identity change, not a transport failure", async (t) => {
  const missingIdentity = () =>
    Object.assign(new Error("The Studio hub did not report an install identity."), {
      code: "hub-identity-missing",
    });
  const run = backendHarness(t, {
    profileState: {
      profiles: [
        {
          id: "office",
          name: "Office",
          hubUrl: "https://studio.example.com/base",
          hubId: "original-install",
        },
      ],
      selectedProfileId: "office",
    },
    verify: async () => {
      throw missingIdentity();
    },
  });

  // Connect: a healthy Studio backend with no identity retires the session.
  const refused = await run.settle();
  assert.equal(refused.status, "error");
  assert.deepEqual(run.clearedSessions, ["office"]);
  assert.ok(refused.remoteRecovery);

  // Recovery sign-in must not fall through to running with the stored
  // session just because the refusal was "missing" rather than "changed".
  await refused.remoteRecovery!.signIn();
  const after = await run.settle();
  assert.equal(after.status, "error");
  assert.deepEqual(run.clearedSessions, ["office", "office"]);
});

test("an unpinned profile pins the identity of the first hub it verifies", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  const result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(
    run.storedProfiles().find((profile) => profile.id === "office")?.hubId,
    "root",
  );
});

test("a health tick that reports a different identity stops the poll and surfaces the change", async (t) => {
  let identity = "root";
  const run = backendHarness(t, {
    profileState: {
      profiles: [
        {
          id: "office",
          name: "Office",
          hubUrl: "https://studio.example.com/base",
          hubId: "root",
        },
      ],
      selectedProfileId: "office",
    },
    verify: async () => ({
      service: "Unsloth UI Backend",
      studioRootId: identity,
    }),
  });
  let result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.intervals.length, 1);

  identity = "reinstalled-install";
  await run.intervals[0].callback();
  result = await run.settle();

  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /identity changed/);
  assert.equal(run.intervals.length, 0, "the poll must stop on an identity change");
  assert.deepEqual(run.localTargets, [], "the identity change fell back to loopback");
  assert.deepEqual(run.clearedSessions, ["office"], "the identity change kept the paired session");
});

test("hydration with no stored profiles clears the native hub mirror", async (t) => {
  const run = backendHarness(t, {
    profileState: { profiles: [], selectedProfileId: null },
  });
  await run.settle();

  // A failed removal sync is best-effort; with no profiles left there is
  // nothing legitimate to mirror, so hydration empties it explicitly.
  assert.ok(
    run.invocations.some(
      (entry) =>
        entry.command === "sync_remote_profiles" &&
        JSON.stringify(entry.args) === JSON.stringify({ hubUrls: [] }),
    ),
    "hydration never cleared the mirror for an empty profile store",
  );
});

test("a failing health tick surfaces the error without falling back or clearing the profile", async (t) => {
  let healthy = true;
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      if (!healthy) throw new Error("hub unavailable");
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.intervals.length, 1);

  healthy = false;
  await run.intervals[0].callback();
  result = await run.settle();

  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /stopped responding/);
  assert.match(result.error ?? "", /studio\.example\.com/);
  assert.ok(result.remoteRecovery, "the failure must offer remote recovery");
  assert.deepEqual(run.remoteTargets, [
    { profileId: "office", baseUrl: "https://studio.example.com/base" },
  ]);
  assert.deepEqual(run.localTargets, [], "the failed tick fell back to loopback");
  assert.deepEqual(run.selected, [], "the failed tick changed the selected profile");
  assert.equal(run.commands.includes("desktop_preflight"), false);
  assert.equal(run.intervals.length, 1, "the poll must keep running; the next tick is the retry");
});

test("a succeeding health tick after a failure restores running status", async (t) => {
  let healthy = true;
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      if (!healthy) throw new Error("hub unavailable");
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "running");

  healthy = false;
  await run.intervals[0].callback();
  result = await run.settle();
  assert.equal(result.status, "error");
  assert.ok(result.remoteRecovery);

  healthy = true;
  await run.intervals[0].callback();
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(result.error, null, "the recovered tick left the old error set");
  assert.equal(result.remoteRecovery, null);
  assert.deepEqual(run.hubVerifications, [
    "https://studio.example.com/base",
    "https://studio.example.com/base",
    "https://studio.example.com/base",
  ]);
});

test("a profile switch stops the old hub's poll and a stale tick does nothing", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  let result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.intervals.length, 1);
  const staleTick = run.intervals[0].callback;

  run.emitWindowEvent("unsloth:connection-profile-selected", { profileId: "tailnet" });
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.deepEqual(run.hubVerifications, [
    "https://studio.example.com/base",
    "http://studio.tail1234.ts.net:8000",
  ]);
  assert.deepEqual(run.remoteTargets.at(-1), {
    profileId: "tailnet",
    baseUrl: "http://studio.tail1234.ts.net:8000",
  });
  assert.equal(run.intervals.length, 1, "the old poll was not stopped on switch");

  await staleTick();
  await run.settle();
  assert.equal(
    run.hubVerifications.length,
    2,
    "a stale tick for the old hub still verified it",
  );

  await run.intervals[0].callback();
  result = await run.settle();
  assert.equal(result.status, "running");
  assert.deepEqual(run.hubVerifications.at(-1), "http://studio.tail1234.ts.net:8000");
});

test("unmount stops the health poll and a stale tick does nothing", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  const result = await run.settle();
  assert.equal(result.status, "running");
  assert.equal(run.intervals.length, 1);
  const staleTick = run.intervals[0].callback;

  run.unmount();

  assert.deepEqual(run.intervals, [], "unmount left the health poll running");
  await staleTick();
  assert.equal(
    run.hubVerifications.length,
    1,
    "a tick after unmount still verified the hub",
  );
});

test("local recovery selects local and performs exactly one ordinary preflight without stopping a server", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verify: async () => {
      throw new Error("offline");
    },
  });
  let result = await run.settle();
  assert.ok(result.remoteRecovery);

  await result.remoteRecovery.useLocal();
  result = await run.settle();
  assert.deepEqual(run.selected, [null]);
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );
  assert.equal(run.commands.includes("stop_server"), false);
  assert.equal(result.status, "not-installed");
});

test("an unknown public origin relaunches once before remote health, while a known origin does not", async (t) => {
  const first = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => ({ reloadRequired: true }),
  });
  await first.settle();
  assert.equal(first.relaunches, 1);
  assert.equal(first.commands.includes("desktop_preflight"), false);
  assert.equal(first.remoteTargets.length, 0);

  const second = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => ({ reloadRequired: false }),
  });
  const result = await second.settle();
  assert.equal(second.relaunches, 0);
  assert.equal(result.status, "running");
});

test("a StrictMode double hydration relaunches at most once for one mount", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => ({ reloadRequired: true }),
  });
  await run.settle();
  assert.equal(run.relaunches, 1);
  assert.equal(
    run.commands.filter((command) => command === "mark_in_app_relaunch").length,
    1,
  );

  const result = await run.remount();

  assert.equal(run.relaunches, 1, "the remounted hydration relaunched again");
  assert.equal(
    run.commands.filter((command) => command === "mark_in_app_relaunch").length,
    1,
    "the remounted hydration marked again",
  );
  assert.equal(run.commands.includes("desktop_preflight"), false);
  assert.equal(result.status, "checking");
});

test("a failed StrictMode hydration relaunch clears the marker instead of relaunching twice", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => ({ reloadRequired: true }),
    relaunch: async () => {
      throw new Error("relaunch failed");
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /relaunch failed/);
  assert.ok(result.remoteRecovery);
  assert.equal(run.relaunches, 1);
  assert.equal(
    run.commands.filter((command) => command === "clear_in_app_relaunch").length,
    1,
    "the failed relaunch left the marker set",
  );
  assert.equal(run.remoteTargets.length, 0, "recovery reconnected against a stale CSP");

  result = await run.remount();

  assert.equal(run.relaunches, 1, "the remounted hydration relaunched again");
  assert.equal(
    run.commands.filter((command) => command === "mark_in_app_relaunch").length,
    1,
    "the remounted hydration marked again",
  );
  assert.equal(
    run.commands.filter((command) => command === "clear_in_app_relaunch").length,
    1,
    "the remounted hydration cleared the marker again",
  );
  assert.equal(result.status, "error");
  assert.ok(result.remoteRecovery);
  assert.equal(run.remoteTargets.length, 0, "recovery reconnected against a stale CSP");
});

test("an explicit retry after a failed relaunch is a new attempt and clears the marker again on failure", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => ({ reloadRequired: true }),
    relaunch: async () => {
      throw new Error("relaunch failed");
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "error");
  assert.ok(result.remoteRecovery);

  await result.remoteRecovery.retry();
  result = await run.settle();

  assert.equal(result.status, "error");
  assert.match(result.error ?? "", /relaunch failed/);
  assert.ok(result.remoteRecovery);
  assert.equal(run.relaunches, 2, "an explicit retry may attempt the relaunch again");
  assert.equal(
    run.commands.filter((command) => command === "mark_in_app_relaunch").length,
    2,
  );
  assert.equal(
    run.commands.filter((command) => command === "clear_in_app_relaunch").length,
    2,
    "the retried relaunch left the marker set",
  );
  assert.equal(run.remoteTargets.length, 0, "recovery reconnected against a stale CSP");
});

test("remote startup reaches profile sign-in without a native desktop shell exchange", async () => {
  const commands: string[] = [];
  const routes: string[] = [];
  const auth = loadWithStubs<{
    tauriAutoAuth: (options?: { force?: boolean }) => Promise<boolean>;
    isTauriLoginRequired: () => boolean;
  }>(new URL("../src/features/auth/tauri-auto-auth.ts", import.meta.url), {
    "@/lib/api-base": {
      isTauri: true,
      getApiTarget: (): ApiTarget => ({
        kind: "remote",
        profileId: "office",
        baseUrl: "https://studio.example.com",
      }),
    },
    "./session": {
      clearAuthTokens: () => undefined,
      hasAuthToken: () => false,
      hasRefreshToken: () => false,
      mustChangePassword: () => false,
      setMustChangePassword: () => undefined,
      storeAuthTokens: () => undefined,
    },
    "./api": {
      refreshSession: async () => false,
      refreshSessionOutcome: async () => "rejected",
    },
    "./login-client": { setLoginMode: () => undefined },
    "@/lib/account-transition": {
      OWNER_BROWSER_ACCOUNT: { profileId: null, accountId: "owner" },
      transitionBrowserAccount: async () => undefined,
    },
    "@/app/router": {
      router: {
        navigate: async (options: { to: string }) => {
          routes.push(options.to);
        },
      },
    },
    "@tauri-apps/api/core": {
      invoke: async (command: string) => {
        commands.push(command);
        return { signed_out: true };
      },
    },
  });

  assert.equal(await auth.tauriAutoAuth({ force: true }), true);
  assert.deepEqual(routes, ["/login"]);
  assert.equal(commands.includes("desktop_auth"), false);
  assert.equal(auth.isTauriLoginRequired(), true);
});

test("remote hub health never enables local persistent native path leases", async (t) => {
  const runtime = reactRuntime();
  const timers: Array<() => void> = [];
  const originalSetTimeout = globalThis.setTimeout;
  const originalClearTimeout = globalThis.clearTimeout;
  globalThis.setTimeout = ((callback: () => void) => {
    timers.push(callback);
    return 1;
  }) as typeof setTimeout;
  globalThis.clearTimeout = (() => undefined) as typeof clearTimeout;
  t.after(() => {
    globalThis.setTimeout = originalSetTimeout;
    globalThis.clearTimeout = originalClearTimeout;
    runtime.unmount();
  });

  let fetched = 0;
  let nativeChecks = 0;
  const readiness = loadWithStubs<{
    useNativePathLeasesSupported: () => boolean;
  }>(new URL("../src/features/native-intents/use-native-readiness.ts", import.meta.url), {
    react: runtime.react,
    "@/lib/api-base": {
      apiUrl: (path: string) => `https://studio.example.com${path}`,
      isTauri: true,
      getApiTarget: (): ApiTarget => ({
        kind: "remote",
        profileId: "office",
        baseUrl: "https://studio.example.com",
      }),
    },
    "@tauri-apps/api/core": {
      invoke: async (command: string) => {
        if (command === "native_path_leases_usable") nativeChecks += 1;
        return true;
      },
    },
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    fetched += 1;
    return new Response(
      JSON.stringify({ native_path_leases_supported: true }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const supported = await runtime.settle(() =>
    readiness.useNativePathLeasesSupported(),
  );
  for (const callback of timers.splice(0)) callback();
  await runtime.settle(() => readiness.useNativePathLeasesSupported());

  assert.equal(supported, false);
  assert.equal(fetched, 0);
  assert.equal(nativeChecks, 0);
});

test("local health and native ownership together enable local path leases", async (t) => {
  const runtime = reactRuntime();
  const timers: Array<() => void> = [];
  const originalSetTimeout = globalThis.setTimeout;
  const originalClearTimeout = globalThis.clearTimeout;
  const originalFetch = globalThis.fetch;
  globalThis.setTimeout = ((callback: () => void) => {
    timers.push(callback);
    return 1;
  }) as typeof setTimeout;
  globalThis.clearTimeout = (() => undefined) as typeof clearTimeout;
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ native_path_leases_supported: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  t.after(() => {
    globalThis.setTimeout = originalSetTimeout;
    globalThis.clearTimeout = originalClearTimeout;
    globalThis.fetch = originalFetch;
    runtime.unmount();
  });

  let nativeChecks = 0;
  const readiness = loadWithStubs<{
    useNativePathLeasesSupported: () => boolean;
  }>(new URL("../src/features/native-intents/use-native-readiness.ts", import.meta.url), {
    react: runtime.react,
    "@/lib/api-base": {
      apiUrl: (path: string) => `http://127.0.0.1:8888${path}`,
      isTauri: true,
      getApiTarget: (): ApiTarget => ({ kind: "local", port: 8888 }),
    },
    "@tauri-apps/api/core": {
      invoke: async () => {
        nativeChecks += 1;
        return true;
      },
    },
  });

  await runtime.settle(() => readiness.useNativePathLeasesSupported());
  assert.equal(timers.length, 1);
  timers.shift()?.();
  const supported = await runtime.settle(() =>
    readiness.useNativePathLeasesSupported(),
  );
  assert.equal(supported, true);
  assert.equal(nativeChecks, 1);
});

test("native startup reads the public mirror before CSP construction and registers synchronized updates", () => {
  const main = readFileSync(
    new URL("../../src-tauri/src/main.rs", import.meta.url),
    "utf8",
  );
  assert.match(main, /mod remote_profiles;/);
  const load = main.indexOf("remote_profiles::load_hub_urls_into_environment");
  const csp = main.indexOf("extend_csp_with_hub_endpoints(&mut context)");
  const builder = main.indexOf("tauri::Builder::default()", csp);
  assert.ok(load > 0 && load < csp && csp < builder);
  assert.match(main, /remote_profiles::sync_remote_profiles/);
});

test("native reload decisions compare against the launch CSP rather than the mutable mirror", () => {
  const source = readFileSync(
    new URL("../../src-tauri/src/remote_profiles.rs", import.meta.url),
    "utf8",
  );
  const start = source.indexOf("fn synchronize(");
  const end = source.indexOf("#[tauri::command]", start);
  assert.ok(start > 0 && end > start);
  const synchronize = source.slice(start, end);
  assert.match(synchronize, /std::env::var\(HUB_URLS_ENV\)/);
});
