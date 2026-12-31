// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

register("./helpers/vite-env-loader.mjs", import.meta.url);
registerBundlerResolver();
const { store } = installLocalStorageFake();
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { platform: "MacIntel", userAgent: "Macintosh" },
});

const DEFERRED = {
  chat_only: true,
  hardware_detecting: true,
  hardware_detection_deferred: true,
  version: "2026.1.1",
};
const DETECTING = { chat_only: true, hardware_detecting: true, version: "2026.1.1" };
const GPU = { device_type: "linux", chat_only: false, chat_only_reason: null, version: "2026.1.1" };
let replies: Array<Record<string, unknown>> = [];
let urls: string[] = [];
globalThis.fetch = (async (url: string) => {
  urls.push(url);
  const body = replies.shift() ?? DEFERRED;
  const response = { ok: true, json: async () => ({ ...body }), clone: () => response };
  return response;
}) as unknown as typeof fetch;

const { fetchDeviceType, forgetMeasuredVerdict, hardwareCheckStarted, usePlatformStore } = await import("../src/config/env.ts");
const { isServedByMlx } = await import("../src/features/model-picker/model-config/per-model-config.ts");
const { routeLoadsTorch, routeNeedsHardware } = await import("../src/config/hardware-verdict.ts");

function reset() {
  store.set("unsloth_auth_token", "token");
  forgetMeasuredVerdict();
  usePlatformStore.setState({
    fetched: false,
    verdictStale: false,
    detectionDeferred: false,
    chatOnly: true,
    chatOnlyReason: null,
    mlxInference: null,
  });
  urls = [];
  replies = [];
}

test("idle health keeps capabilities unknown and preserves the first real detection wait", async () => {
  reset();
  await fetchDeviceType();
  let state = usePlatformStore.getState();
  assert.deepEqual(urls, ["/api/health"]);
  assert.equal(state.detectionDeferred, true);
  assert.equal(state.capabilitiesUnknown(), true);
  assert.equal(state.isTrainUnavailable() && !state.capabilitiesUnknown(), false);

  replies = [DETECTING, GPU];
  await fetchDeviceType({ detectHardware: true });
  state = usePlatformStore.getState();
  assert.deepEqual(urls, [
    "/api/health",
    "/api/health?detect_hardware=true",
    "/api/health?detect_hardware=true",
  ]);
  assert.equal(state.detectionDeferred, false);
  assert.equal(state.capabilitiesUnknown(), false);
  assert.equal(state.isTrainUnavailable(), false);
});

test("the server says before any check whether PyTorch is installed, and an older one says nothing", async () => {
  for (const [sent, kept] of [[{ light_install: false }, false], [{ light_install: true }, true], [{}, null]] as const) {
    reset();
    replies = [{ ...DEFERRED, ...sent }];
    await fetchDeviceType();
    assert.equal(usePlatformStore.getState().capabilitiesUnknown(), true);
    assert.equal(usePlatformStore.getState().lightInstall, kept);
  }
});

test("a hardware check counts as started only once this server took the request", async (t) => {
  reset();
  t.mock.method(globalThis, "fetch", async () => {
    throw new TypeError("Failed to fetch");
  });
  await fetchDeviceType({ detectHardware: true });
  t.mock.restoreAll();
  assert.equal(usePlatformStore.getState().detectionDeferred, false);
  assert.equal(usePlatformStore.getState().capabilitiesUnknown(), true);
  assert.equal(hardwareCheckStarted(), false);

  // The poll after a restart finds a server that waits to be asked, and polling ends there.
  await fetchDeviceType({ force: true });
  assert.equal(usePlatformStore.getState().detectionDeferred, true);
  assert.equal(hardwareCheckStarted(), false);

  replies = [DETECTING, GPU];
  await fetchDeviceType({ detectHardware: true });
  assert.equal(hardwareCheckStarted(), true);
  forgetMeasuredVerdict();
  assert.equal(hardwareCheckStarted(), false);
});

test("only a hardware page also asks for the PyTorch import", async () => {
  reset();
  await fetchDeviceType({ detectHardware: true, confirmTorch: true });
  await fetchDeviceType({ force: true, confirmTorch: true });
  assert.deepEqual(urls, ["/api/health?detect_hardware=true&confirm_torch=true", "/api/health"]);
  // Only Video renders inside the server, so only it asks for PyTorch to be loaded there.
  await fetchDeviceType({ detectHardware: true, confirmTorch: true, loadTorch: true });
  assert.equal(urls.at(-1), "/api/health?detect_hardware=true&confirm_torch=true&load_torch=true");
  assert.deepEqual(["/video", "/video/x", "/studio", "/export", "/chat"].map(routeLoadsTorch), [true, true, false, false, false]);
});

test("a verdict that PyTorch has not confirmed is read again until it has", async (t) => {
  reset();
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const settle = async () => {
    t.mock.timers.tick(1000);
    for (let i = 0; i < 20; i++) await Promise.resolve();
  };
  const refused = { ...GPU, chat_only: true, chat_only_reason: "detection_failed" };
  replies = [{ ...GPU, torch_unconfirmed: true }, { ...GPU, torch_unconfirmed: true }, refused];
  await fetchDeviceType({ detectHardware: true, confirmTorch: true });
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), false);
  await settle();
  await settle();
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), true);
  await settle();
  assert.equal(urls.length, 3);
});

const REFUSED = { ...GPU, chat_only: true, chat_only_reason: "detection_failed" };
const flush = async () => {
  for (let i = 0; i < 40; i++) await Promise.resolve();
};

test("a read answered after a newer one does not bring its older verdict back", async (t) => {
  reset();
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answered = globalThis.fetch;
  t.after(() => (globalThis.fetch = answered));
  let answerOld: (body: Record<string, unknown>) => void = () => undefined;
  globalThis.fetch = (async () => {
    globalThis.fetch = answered;
    const body = await new Promise<Record<string, unknown>>((resolve) => (answerOld = resolve));
    const response = { ok: true, json: async () => body, clone: () => response };
    return response;
  }) as unknown as typeof fetch;
  const old = fetchDeviceType({ force: true });
  await flush();
  replies = [{ ...GPU, torch_unconfirmed: true }, REFUSED];
  await fetchDeviceType({ detectHardware: true, confirmTorch: true });
  t.mock.timers.tick(1000);
  await flush();
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), true);
  answerOld({ ...GPU, torch_unconfirmed: true });
  await old;
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), true);
});

test("a confirming read overtaken by another read still asks PyTorch again", async (t) => {
  reset();
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answered = globalThis.fetch;
  t.after(() => (globalThis.fetch = answered));
  let answerFirst: (body: Record<string, unknown>) => void = () => undefined;
  globalThis.fetch = (async () => {
    globalThis.fetch = answered;
    const body = await new Promise<Record<string, unknown>>((resolve) => (answerFirst = resolve));
    const response = { ok: true, json: async () => body, clone: () => response };
    return response;
  }) as unknown as typeof fetch;
  const first = fetchDeviceType({ detectHardware: true, confirmTorch: true });
  await flush();
  replies = [{ ...GPU, torch_unconfirmed: true }, REFUSED];
  await fetchDeviceType({ force: true });
  answerFirst({ ...GPU, torch_unconfirmed: true });
  await first;
  t.mock.timers.tick(1000);
  await flush();
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), true);
});

for (const [name, fail] of [
  ["throws", async () => { throw new TypeError("Failed to fetch"); }],
  ["is not ok", async () => ({ ok: false, status: 503 })],
] as const) {
  test(`a confirming read that ${name} is sent again`, async (t) => {
    reset();
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const answered = globalThis.fetch;
    t.after(() => (globalThis.fetch = answered));
    replies = [{ ...GPU, torch_unconfirmed: true }, REFUSED];
    await fetchDeviceType({ detectHardware: true, confirmTorch: true });
    globalThis.fetch = fail as unknown as typeof fetch;
    t.mock.timers.tick(1000);
    await flush();
    globalThis.fetch = answered;
    t.mock.timers.tick(1000);
    await flush();
    const state = usePlatformStore.getState();
    assert.deepEqual([state.capabilitiesUnknown(), state.isTrainUnavailable()], [false, true]);
    t.mock.timers.tick(5000);
    await flush();
    assert.equal(urls.length, 2);
  });
}

test("explicit detection bypasses a cached platform and honours an unsupported result", async () => {
  reset();
  usePlatformStore.setState({ fetched: true, detectionDeferred: true, chatOnly: false });
  replies = [{ ...GPU, chat_only: true, chat_only_reason: "no_torch" }];
  await fetchDeviceType({ detectHardware: true });
  const state = usePlatformStore.getState();
  assert.deepEqual(urls, ["/api/health?detect_hardware=true"]);
  assert.equal(state.capabilitiesUnknown(), false);
  assert.equal(state.isTrainUnavailable(), true);
  assert.equal(state.chatOnlyReason, "no_torch");
});

test("mlx_inference rides with a settled verdict and resets on a backend that omits it", async () => {
  reset();
  const chatOnlyMac = { device_type: "mac", chat_only: true, chat_only_reason: "no_torch", version: "2026.1.1" };
  replies = [{ ...chatOnlyMac, mlx_inference: true }];
  await fetchDeviceType({ detectHardware: true });
  assert.equal(usePlatformStore.getState().mlxInference, true);
  // An older backend on the same port: no field, so the reason has to answer again.
  replies = [chatOnlyMac];
  await fetchDeviceType({ detectHardware: true });
  assert.equal(usePlatformStore.getState().mlxInference, null);
  replies = [{ ...chatOnlyMac, mlx_inference: false }];
  await fetchDeviceType({ detectHardware: true });
  assert.equal(usePlatformStore.getState().mlxInference, false);
});

test("an unauthenticated navigation never requests a hardware probe", async () => {
  reset();
  store.delete("unsloth_auth_token");
  await fetchDeviceType({ detectHardware: true });
  assert.deepEqual(urls, ["/api/health"]);
});

test("only hardware-gated destinations request detection, including direct child links", () => {
  for (const path of ["/studio", "/studio/run", "/video", "/video/model", "/export"]) {
    assert.equal(routeNeedsHardware(path), true, path);
  }
  for (const path of ["/", "/chat", "/login", "/hub", "/projects", "/studio-other"]) {
    assert.equal(routeNeedsHardware(path), false, path);
  }
  assert.match(
    readSrc("app/routes/__root.tsx"),
    /detectHardware: !preload && routeNeedsHardware\(location\.pathname\)/,
    "hover preloads must not trigger an otherwise idle ML import",
  );
});

test("an older idle response cannot defer detection after a first-use request was accepted", async () => {
  reset();
  await fetchDeviceType();
  const originalFetch = globalThis.fetch;
  const originalNow = Date.now;
  let releaseIdle: (() => void) | undefined;
  let clock = originalNow();
  // Finish the first-use bounded wait immediately with an actively detecting reply.
  Date.now = () => (clock += 6000);
  globalThis.fetch = (async (url: string) => {
    const demand = url.includes("detect_hardware=true");
    if (!demand) await new Promise<void>((resolve) => { releaseIdle = resolve; });
    const body = demand ? DETECTING : DEFERRED;
    const response = { ok: true, json: async () => ({ ...body }), clone: () => response };
    return response;
  }) as unknown as typeof fetch;
  try {
    const idle = fetchDeviceType({ force: true });
    await fetchDeviceType({ detectHardware: true });
    assert.equal(usePlatformStore.getState().detectionDeferred, false);
    releaseIdle?.();
    await idle;
    assert.equal(usePlatformStore.getState().detectionDeferred, false);
    assert.equal(usePlatformStore.getState().capabilitiesUnknown(), true);
  } finally {
    globalThis.fetch = originalFetch;
    Date.now = originalNow;
  }
});

test("the real route guard keeps hover preloads cold and starts detection on navigation", async () => {
  reset();
  const rootSource = readSrc("app/routes/__root.tsx");
  const match = /beforeLoad: async \(\{ location, preload \}\) => \{([\s\S]*?)\n  \},\n  component: RootLayout/.exec(rootSource);
  assert.ok(match, "root route guard moved");
  let noted = 0;
  const beforeLoad = new Function(
    "fetchDeviceType", "routeLoadsTorch", "routeNeedsHardware", "usePlatformStore",
    "isChatOnlyAllowed", "waitsOutUnknownVerdict", "redirect", "noteHardwarePageOpened",
    "return async ({ location, preload }) => {" + match[1] + "};",
  )(
    fetchDeviceType, routeLoadsTorch, routeNeedsHardware, usePlatformStore,
    () => true, () => true, () => { throw new Error("unexpected redirect"); }, () => noted++,
  ) as (options: { location: { pathname: string }; preload: boolean }) => Promise<void>;

  await beforeLoad({ location: { pathname: "/studio" }, preload: true });
  assert.deepEqual(urls, ["/api/health"]);
  assert.equal(noted, 0, "a hover is not a visit");
  replies = [GPU];
  await beforeLoad({ location: { pathname: "/studio" }, preload: false });
  assert.deepEqual(urls, ["/api/health", "/api/health?detect_hardware=true&confirm_torch=true"]);
  assert.equal(noted, 1);
  assert.equal(usePlatformStore.getState().capabilitiesUnknown(), true, "a cold page opens before the check answers");
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(usePlatformStore.getState().capabilitiesUnknown(), false);
  await beforeLoad({ location: { pathname: "/studio" }, preload: false });
  assert.equal(urls.length, 3, "a measured host still settles its verdict before the page");
});

test("auto-load keeps cached non-GGUF models while detection is deferred", () => {
  reset();
  const adapterSource = readSrc("features/chat/api/chat-adapter.ts");
  const servesMatch = /function platformServesMlx\(\s*platform[^)]*\): boolean \{([\s\S]*?)\n\}/.exec(adapterSource);
  assert.ok(servesMatch, "platformServesMlx moved");
  const platformServesMlx = new Function("isServedByMlx", "platform", servesMatch[1]).bind(null, isServedByMlx);
  const lift = (name: string, param: string) => {
    const match = new RegExp(`function ${name}\\(${param}[^)]*\\): boolean \\{([\\s\\S]*?)\\n\\}`).exec(adapterSource);
    assert.ok(match, `${name} moved`);
    return new Function(
      "usePlatformStore",
      "isGgufLocalRow",
      "platformServesMlx",
      ...(param ? [param] : []),
      match[1],
    ).bind(
      null,
      usePlatformStore,
      (row: { path: string }) => row.path.endsWith(".gguf"),
      platformServesMlx,
    );
  };
  const cachedModelRuns = lift("cachedModelRunsOnThisPlatform", "");
  const runsHere = lift("runsOnThisPlatform", "row");
  const safetensors = { id: "org/model", path: "/models/org/model" };
  const mlxRow = { id: "mlx-community/Qwen2.5-0.5B-Instruct-4bit", path: "/models/qwen-mlx" };

  usePlatformStore.setState({ fetched: true, detectionDeferred: true, chatOnly: true, deviceType: "linux" });
  assert.equal(cachedModelRuns(), true);
  assert.equal(runsHere(safetensors), true);

  usePlatformStore.setState({ detectionDeferred: false });
  assert.equal(cachedModelRuns(), false);
  assert.equal(runsHere(safetensors), false);
  assert.equal(runsHere({ id: "org/model-GGUF", path: "/models/m.gguf" }), true);

  usePlatformStore.setState({ deviceType: "mac", mlxInference: true });
  // MLX loads plain checkpoints too, so a served Chat only Mac lists them as a full Mac does.
  assert.equal(cachedModelRuns(), true);
  assert.equal(runsHere(mlxRow), true);
  assert.equal(runsHere(safetensors), true);
  usePlatformStore.setState({ mlxInference: false });
  assert.equal(cachedModelRuns(), false);
  assert.equal(runsHere(mlxRow), false);
  assert.equal(runsHere(safetensors), false);
  assert.equal(runsHere({ id: "org/model-GGUF", path: "/models/m.gguf" }), true);
  // An older backend sends no mlx_inference: the verdict's reason decides, for local and cached rows alike.
  usePlatformStore.setState({ mlxInference: null, chatOnlyReason: null });
  assert.equal(cachedModelRuns(), true);
  assert.equal(runsHere(safetensors), true);
  usePlatformStore.setState({ chatOnlyReason: "no_torch" });
  assert.equal(cachedModelRuns(), false);
  assert.equal(runsHere(safetensors), false);
});

test("auto-load waits for a check that typing started and that still runs", () => {
  const gate = /if \(\s*(usePlatformStore\.getState\(\)[^&]*?) &&[^{]*\{\s*await awaitMeasuredVerdict\(/.exec(
    readSrc("features/chat/api/chat-adapter.ts"),
  );
  assert.ok(gate, "the auto-load verdict gate moved");
  const waits = new Function("usePlatformStore", `return ${gate[1]};`).bind(null, usePlatformStore);
  usePlatformStore.setState({ fetched: false, verdictStale: false, detectionDeferred: true });
  assert.equal(waits(), true, "deferred");
  usePlatformStore.setState({ detectionDeferred: false });
  assert.equal(waits(), true, "still detecting");
  usePlatformStore.setState({ fetched: true });
  assert.equal(waits(), false, "measured");
});

test("a deferred reply names the server platform and is re-read until measured", async () => {
  reset();
  replies = [{ ...DEFERRED, device_type: "linux" }, GPU];
  await fetchDeviceType();
  let state = usePlatformStore.getState();
  assert.equal(state.deviceType, "linux");
  assert.equal(state.capabilitiesUnknown(), true);
  await fetchDeviceType();
  state = usePlatformStore.getState();
  assert.deepEqual(urls, ["/api/health", "/api/health"]);
  assert.equal(state.capabilitiesUnknown(), false);
});

test("a deferred verdict neither redirects nor blocks Train entry points on a guess", async () => {
  reset();
  const rootSource = readSrc("app/routes/__root.tsx");
  const match = /beforeLoad: async \(\{ location, preload \}\) => \{([\s\S]*?)\n  \},\n  component: RootLayout/.exec(rootSource);
  assert.ok(match, "root route guard moved");
  const beforeLoad = new Function(
    "fetchDeviceType", "routeLoadsTorch", "routeNeedsHardware", "usePlatformStore",
    "isChatOnlyAllowed", "waitsOutUnknownVerdict", "redirect",
    "return async ({ location, preload }) => {" + match[1] + "};",
  )(
    fetchDeviceType, routeLoadsTorch, routeNeedsHardware, usePlatformStore,
    () => false, () => false, () => { throw new Error("redirected"); },
  ) as (options: { location: { pathname: string }; preload: boolean }) => Promise<void>;

  await beforeLoad({ location: { pathname: "/settings" }, preload: false });
  replies = [{ ...GPU, chat_only: true, chat_only_reason: "no_gpu" }];
  await fetchDeviceType({ force: true });
  await assert.rejects(beforeLoad({ location: { pathname: "/settings" }, preload: false }), /redirected/);

  assert.match(
    readSrc("features/settings/tabs/import-export-tab.tsx"),
    /s\.isTrainUnavailable\(\) && !s\.capabilitiesUnknown\(\)/,
  );
});

test("a desktop backend reconnect asks for detection on an open hardware page", () => {
  const reconnect = /if \(verdictStaleRef\.current\) \{[\s\S]*?\}, \[status, desktopAuthReady\]\);/.exec(
    readSrc("app/provider.tsx"),
  );
  assert.ok(reconnect, "the reconnect refresh moved");
  assert.match(reconnect[0], /force: true,[\s\S]*detectHardware: routeNeedsHardware\(pathnameRef\.current\)/);
});
