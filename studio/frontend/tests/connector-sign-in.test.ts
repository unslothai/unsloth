// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type { SignInResult } from "../src/features/connectors/use-connector-sign-in.ts";

type SignInModule = typeof import("../src/features/connectors/use-connector-sign-in.ts");

type Slot = { current?: unknown; fn?: unknown; deps?: unknown[]; cleanup?: (() => void) | void; value?: unknown };

function hookHarness() {
  const slots: Slot[] = [];
  const queued: Array<() => void> = [];
  let index = 0;
  const changed = (before?: unknown[], after?: unknown[]) =>
    !before || !after || before.length !== after.length || before.some((value, i) => !Object.is(value, after[i]));
  const react = {
    useRef: (current: unknown) => (slots[index++] ??= { current }),
    useState: (initial: unknown) => {
      const slot = (slots[index++] ??= { value: initial });
      return [slot.value, (next: unknown) => {
        slot.value = typeof next === "function" ? (next as (value: unknown) => unknown)(slot.value) : next;
      }];
    },
    useCallback: (fn: unknown, deps: unknown[]) => {
      const i = index++;
      if (!slots[i] || changed(slots[i].deps, deps)) slots[i] = { fn, deps };
      return slots[i].fn;
    },
    useEffect: (effect: () => (() => void) | void, deps: unknown[]) => {
      const i = index++;
      const previous = slots[i];
      if (previous && !changed(previous.deps, deps)) return;
      const slot: Slot = { deps, cleanup: previous?.cleanup };
      slots[i] = slot;
      queued.push(() => {
        slot.cleanup?.();
        slot.cleanup = effect();
      });
    },
  };
  return {
    react,
    render<T>(hook: () => T): T {
      index = 0;
      const result = hook();
      for (const run of queued.splice(0)) run();
      return result;
    },
    unmount() {
      for (const slot of slots) slot?.cleanup?.();
    },
  };
}

function browserWindow(context: test.TestContext) {
  const timers: Array<{ id: number; run: () => void }> = [];
  const opened: Array<{ url: string; popup: Record<string, unknown> }> = [];
  let nextId = 0;
  const win: Record<string, unknown> = {
    location: { href: "http://localhost/", origin: "http://localhost" },
    screenX: 0, screenY: 0, outerWidth: 1200, outerHeight: 900,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    setTimeout: (run: () => void) => {
      timers.push({ id: ++nextId, run });
      return nextId;
    },
    clearTimeout: (id: number) => {
      const at = timers.findIndex((timer) => timer.id === id);
      if (at !== -1) timers.splice(at, 1);
    },
    open: (url: string) => {
      const popup: Record<string, unknown> = {
        opener: win, closed: false, close: () => undefined,
        document: { title: "", body: {} }, location: { href: url },
      };
      opened.push({ url, popup });
      return popup;
    },
  };
  const originalWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const originalChannel = Object.getOwnPropertyDescriptor(globalThis, "BroadcastChannel");
  Object.defineProperty(globalThis, "window", { configurable: true, value: win });
  Object.defineProperty(globalThis, "BroadcastChannel", { configurable: true, value: undefined });
  context.after(() => {
    if (originalWindow) Object.defineProperty(globalThis, "window", originalWindow);
    else Reflect.deleteProperty(globalThis, "window");
    if (originalChannel) Object.defineProperty(globalThis, "BroadcastChannel", originalChannel);
  });
  return {
    opened,
    async tick() {
      const timer = timers.shift();
      assert.ok(timer, "a poll is scheduled");
      timer.run();
      for (let i = 0; i < 10; i += 1) await Promise.resolve();
    },
  };
}

const WAITING = { status: "waiting", flow_id: "flow", authorization_url: "https://provider.test/authorize" };

function loadSignIn(
  harness: ReturnType<typeof hookHarness>,
  options: {
    tauri: boolean;
    translate?: () => (key: string) => string;
    poll?: () => Promise<unknown>;
    start?: (target: string) => Promise<unknown>;
  },
) {
  const cancelled: string[] = [];
  const external: string[] = [];
  const { useConnectorSignIn } = loadWithStubs<SignInModule>(
    new URL("../src/features/connectors/use-connector-sign-in.ts", import.meta.url),
    {
      react: harness.react,
      "@/features/chat": {
        mcpErrorStatus: (error: unknown) => (error as { status?: number }).status,
      },
      "@/i18n": { useT: () => options.translate?.() ?? ((key: string) => key) },
      "@/lib/api-base": { isTauri: options.tauri, apiUrl: () => "/callback" },
      "@/lib/open-link": { openExternalLink: (url: string) => external.push(url) },
      "./connector-model": { isSafeAuthorizationUrl: () => true },
      "./api": {
        startConnectorSignIn: options.start ?? (async () => WAITING),
        getConnectorSignIn: options.poll ?? (() => new Promise(() => undefined)),
        cancelConnectorSignIn: async (id: string) => cancelled.push(id),
      },
    },
  );
  return { useConnectorSignIn, cancelled, external };
}

for (const stage of ["create", "start"]) {
  test(`cancelling during ${stage} cannot reopen a popup or lose the provisional id`, async (context) => {
    browserWindow(context);
    const harness = hookHarness();
    const results: SignInResult[] = [];
    const started: string[] = [];
    let release!: () => void;
    const pending = new Promise<void>((done) => { release = done; });
    const { useConnectorSignIn, cancelled, external } = loadSignIn(harness, {
      tauri: true,
      start: async (target) => {
        started.push(target);
        await pending;
        return WAITING;
      },
    });
    const signIn = harness.render(() => useConnectorSignIn((result) => results.push(result)));
    const task = signIn.start("new:custom", {
      create: async () => {
        if (stage === "create") await pending;
        return "provisional";
      },
    });
    await Promise.resolve();
    await signIn.cancel("new:custom");
    release();
    await task;
    assert.deepEqual(started, stage === "start" ? ["provisional"] : []);
    assert.deepEqual(cancelled, stage === "start" ? ["flow"] : []);
    assert.deepEqual(external, []);
    assert.deepEqual(results.map((result) => [result.serverId, result.cancelled]), [["provisional", true]]);
  });
}

test("the provider page in the sign-in popup cannot reach back into Studio through window.opener", async (context) => {
  const browser = browserWindow(context);
  const harness = hookHarness();
  const { useConnectorSignIn } = loadSignIn(harness, {
    tauri: false,
  });
  const useSignIn = () => useConnectorSignIn(() => undefined);
  await harness.render(useSignIn).start("s1");
  assert.equal(browser.opened.length, 1);
  assert.equal(browser.opened[0].url, "about:blank");
  assert.equal(browser.opened[0].popup.opener, null);
  assert.deepEqual(browser.opened[0].popup.location, { href: "https://provider.test/authorize" });

  harness.render(useSignIn).reopen("s1");
  assert.equal(browser.opened.length, 2);
  assert.equal(browser.opened[1].url, "about:blank", "reopen must not load the provider before severing the opener");
  assert.equal(browser.opened[1].popup.opener, null);
  assert.deepEqual(browser.opened[1].popup.location, { href: "https://provider.test/authorize" });
  harness.unmount();
});

test("changing the language mid sign-in keeps the flow; only unmount cancels it", async (context) => {
  browserWindow(context);
  const harness = hookHarness();
  let language = "en";
  const translators: Record<string, (key: string) => string> = {
    en: (key) => `en:${key}`,
    de: (key) => `de:${key}`,
  };
  const results: SignInResult[] = [];
  const { useConnectorSignIn, cancelled } = loadSignIn(harness, {
    tauri: true,
    translate: () => translators[language],
  });
  const useSignIn = () => useConnectorSignIn((result) => results.push(result));
  await harness.render(useSignIn).start("s1");
  language = "de";
  const after = harness.render(useSignIn);
  assert.deepEqual(cancelled, []);
  assert.equal(results.length, 0);
  assert.equal(after.states.s1?.status, "waiting");
  harness.unmount();
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
  assert.deepEqual(cancelled, ["flow"]);
  assert.deepEqual(results.map((result) => result.cancelled), [true]);
});

test("a provider without client registration is remembered so the form can ask for an OAuth app", async (context) => {
  browserWindow(context);
  const harness = hookHarness();
  const { useConnectorSignIn } = loadSignIn(harness, {
    tauri: true,
    start: async () => ({
      status: "failed", flow_id: "flow", server_id: "s1", tool_count: null, needs_client: true,
      error: "Create an OAuth app",
    }),
  });
  const useSignIn = () => useConnectorSignIn(() => undefined);
  await harness.render(useSignIn).start("s1");
  const state = harness.render(useSignIn).states.s1;
  assert.deepEqual([state.status, state.needsClient, state.error], ["failed", true, "Create an OAuth app"]);
  harness.unmount();
});

test("a transient poll failure is retried; a flow the backend no longer has fails", async (context) => {
  const browser = browserWindow(context);
  const harness = hookHarness();
  const responses: Array<() => Promise<unknown>> = [
    () => Promise.reject(new TypeError("Failed to fetch")),
    () => Promise.reject(Object.assign(new Error("Request failed (502)"), { status: 502 })),
    () => Promise.resolve({ status: "connected", flow_id: "flow", server_id: "s1", tool_count: 3, error: null }),
  ];
  const results: SignInResult[] = [];
  const { useConnectorSignIn, cancelled } = loadSignIn(harness, {
    tauri: true,
    poll: () => responses.shift()!(),
  });
  const useSignIn = () => useConnectorSignIn((result) => results.push(result));
  await harness.render(useSignIn).start("s1");
  await browser.tick();
  await browser.tick();
  assert.equal(results.length, 0);
  await browser.tick();
  assert.deepEqual(cancelled, []);
  assert.deepEqual(results.map((result) => [result.ok, result.toolCount]), [[true, 3]]);

  responses.push(() => Promise.reject(Object.assign(new Error("This sign-in is no longer running."), { status: 404 })));
  await harness.render(useSignIn).start("s2");
  await browser.tick();
  assert.deepEqual(cancelled, ["flow"]);
  assert.deepEqual(results.slice(1).map((result) => [result.ok, result.error]), [
    [false, "This sign-in is no longer running."],
  ]);
  harness.unmount();
});

test("custom OAuth opens outside the iframe sandbox for providers with COOP", async (context) => {
  const browser = browserWindow(context);
  const harness = hookHarness();
  const { useConnectorSignIn, cancelled } = loadSignIn(harness, { tauri: false });
  const useSignIn = () => useConnectorSignIn(() => undefined);
  await harness.render(useSignIn).start("local:codex", { connectorId: "custom", create: async () => "s1" });
  assert.equal(harness.render(useSignIn).states["local:codex"].openInTab, true);
  const first = browser.opened[0].popup;
  assert.equal(first.opener, null);
  assert.deepEqual(first.location, { href: WAITING.authorization_url });
  // COOP can sever the window handle before the callback arrives.
  first.closed = true;
  harness.render(useSignIn).reopen("local:codex");
  assert.equal(browser.opened[1].popup.opener, null);
  assert.deepEqual(browser.opened[1].popup.location, { href: WAITING.authorization_url });
  await harness.render(useSignIn).cancel("local:codex");
  assert.deepEqual(cancelled, ["flow"]);
  harness.unmount();
});

for (const authorization_url of ["https://mcp.notion.com/authorize", "https://example.org/login"]) {
  test(`Notion cancellation cleans up its sandbox for ${authorization_url}`, async (context) => {
    const connectorId = "notion";
    const browser = browserWindow(context);
    const harness = hookHarness();
    let removed = 0;
    let sandbox = "";
    const frame = {
      contentWindow: { open: window.open },
      setAttribute: (name: string, value: string) => {
        if (name === "sandbox") sandbox = value;
      },
      remove: () => { removed++; },
    };
    const doc = Object.getOwnPropertyDescriptor(globalThis, "document");
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: { createElement: () => frame, body: { appendChild: () => undefined } },
    });
    context.after(() => {
      if (doc) Object.defineProperty(globalThis, "document", doc);
      else Reflect.deleteProperty(globalThis, "document");
    });
    const { useConnectorSignIn, cancelled } = loadSignIn(harness, {
      tauri: false,
      start: async () => ({
        ...WAITING,
        authorization_url,
      }),
    });
    const useSignIn = () => useConnectorSignIn(() => undefined);
    await harness.render(useSignIn).start("s1", { connectorId });
    assert.match(sandbox, /allow-popups/);
    assert.doesNotMatch(sandbox, /allow-top-navigation|escape-sandbox/);
    const popup = browser.opened[0].popup;
    if (authorization_url.startsWith("https://example.org/")) assert.equal(popup.opener, null);
    let closed = false;
    popup.close = () => { closed = true; };
    await harness.render(useSignIn).cancel("s1");
    assert.equal(closed, true);
    assert.equal(removed, 1);
    assert.deepEqual(cancelled, ["flow"]);

    frame.contentWindow.open = () => null;
    await harness.render(useSignIn).start("s2", { connectorId });
    assert.equal(removed, 2);
    frame.contentWindow.open = window.open;
    harness.render(useSignIn).reopen("s2");
    await harness.render(useSignIn).cancel("s2");
    assert.equal(removed, 3);
    harness.unmount();
  });
}
