// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { windowCpuWh, windowEnergy } from "../src/features/monitor/live-history.ts";
import { HISTORY_WINDOWS_MS, retainWindowMs, selectedWindowMs } from "../src/features/monitor/window-store.ts";

test("polling drops late results and never bridges failures or hidden time", async (t) => {
  let cleanup: () => void;
  let tick: () => void;
  let now = 1000, rollback = false, delay = 0;
  let fail = false, setupDelay = 0, age = 0;
  let customMinutes: number | null = null;
  let historyWindow: number | undefined;
  const intervals: Array<[number, number | undefined]> = [];
  let countersFail = false;
  const doc = Object.assign(new EventTarget(), { hidden: false });
  let requested = false;
  let reuse: symbol | undefined;
  const fixtures = {
    useState(init: () => symbol) { return [reuse ?? init()]; },
    useEffect(effect: () => () => void) { cleanup = effect(); },
    async fetchSystemInfo(opts: { powerHistory?: boolean }) {
      const stamp = now + 60000;
      now += setupDelay;
      if (rollback) now -= 3600000;
      requested = opts.powerHistory === true;
      if (fail) throw Error("offline");
      return { cpu: { sample_age_ms: age, sampled_at_ms: setupDelay ? stamp : undefined, temperature_c: 41, power_draw_w: 100 },
        gpu: {available:true,devices:[{index:0,power_draw_w:40}]},
        gpu_power_history:Array.from({length:10},(_,i)=>[now+60000-3600+400*i,200]) };
    },
    async authFetch(url: string) {
      if (url === "/api/system/history/settings") {
        return { ok: true, json: () => ({ enabled: true, oldest_at: 0 }) };
      }
      if (fail || countersFail) throw Error("offline");
      return { ok: true, json: () => ({ cpu: { temperature_c: 39 } }) };
    },
    retainWindowMs,
    selectedWindowMs,
    HISTORY_WINDOWS_MS,
    getWindow() { return { windowMs: historyWindow ?? (customMinutes ?? 5) * 60_000, customMinutes }; },
    async getApiMonitor(windowSeconds: number, since?: number) {
      intervals.push([windowSeconds, since]);
      const stamp = (now + 60000) / 1000;
      return fail ? null : {
        entries: [], server_time: stamp,
        activity: { sampled_at: stamp, since: since ?? null, window_seconds: windowSeconds,
          truncated: false, models: [] },
      };
    },
  };
  Object.assign(globalThis, {
    document: doc, fixtures,
    window: Object.assign(new EventTarget(), {
      setTimeout(fn: () => void, ms: number) { delay = ms; if (ms === 1000) tick = fn; return 1; },
      clearTimeout() {},
    }),
  });
  t.mock.method(Date, "now", () => now);
  t.mock.method(performance, "now", () => rollback ? 100000 : now);
  const stubs = new Set(["@/features/auth", "@/features/chat/api/chat-api",
    "@/hooks/use-system", "@/lib/format-fastapi-error", "./window-store", "react"]);
  const source = `
    export const { useState, useEffect, fetchSystemInfo, authFetch, getApiMonitor } = globalThis.fixtures;
    export const AUTH_SESSION_CLEARED_EVENT="cleared", AUTH_SESSION_STORED_EVENT="stored", AUTH_SESSION_MARK_KEY="account";
    export const useCallback = null;
    export const { retainWindowMs, selectedWindowMs, HISTORY_WINDOWS_MS } = globalThis.fixtures;
    export const useIsAccountOwner = () => true, readFastApiError = () => "";
    export const getAuthSessionEpoch = () => 0, getAuthSessionMark = () => null;
    export const useMonitorWindowStore = { getState: globalThis.fixtures.getWindow };
  `;
  const resolver = `
    export function resolve(id, context, next) {
      if (context.parentURL?.endsWith("/use-live-monitor.ts") || context.parentURL?.endsWith("/history-store.ts")) {
        if (${JSON.stringify([...stubs])}.includes(id)) {
          return { shortCircuit: true, url: ${JSON.stringify("data:text/javascript," + encodeURIComponent(source))} };
        }
        if (id === "@/components/monitor-cards") return next("../../components/monitor-cards.ts", context);
        if (["./live-history", "./sensor-energy", "./history-store", "./recorded-history", "./repeat-load"].includes(id)) return next(id + ".ts", context);
      }
      return next(id, context);
    }
  `;
  register("data:text/javascript," + encodeURIComponent(resolver), import.meta.url);
  t.after(() => {
    cleanup?.();
    for (const key of ["window", "document", "fixtures"]) Reflect.deleteProperty(globalThis, key);
  });
  const { useLiveMonitorPolling, useLiveMonitorStore, currentMonitorSession } = await import("../src/features/monitor/use-live-monitor.ts");
  const state = useLiveMonitorStore.getState;
  const flush = () => new Promise(resolve => setImmediate(resolve));
  useLiveMonitorPolling(1000, false);
  await flush();
  assert.equal(state().samples.at(-1)?.cpuTempC, 41);
  // Opening both the floating monitor and dashboard must share one timer.
  const closeFirst = cleanup!;
  useLiveMonitorPolling(1000, false);
  await flush();
  assert.equal(state().samples.length, 1);
  closeFirst();
  now += 5000;
  fail = true;
  tick!();
  await flush();
  assert.equal(state().failures, 1);
  assert.equal(state().systemFailures, 1);
  assert.ok(state().system?.gpu?.available);
  assert.equal(state().samples.at(-1)?.gpus.length, 0);
  assert.equal(state().counters, null);
  assert.equal(state().samples.at(-1)?.cpuPowerW, null);
  now += 5000;
  fail = false;
  countersFail = true;
  tick!();
  await flush();
  assert.equal(windowCpuWh(state().samples), null);
  assert.equal(state().samples.at(-1)?.cpuTempC, 41);
  now += 3600;
  tick!();
  await flush();
  assert.equal(windowCpuWh(state().samples), 0.1);
  tick!();
  doc.hidden = true;
  doc.dispatchEvent(new Event("visibilitychange"));
  doc.hidden = false;
  doc.dispatchEvent(new Event("visibilitychange"));
  await flush();
  assert.equal(state().samples.length, 4);
  now += 3600;
  tick!();
  await flush();
  assert.equal(windowCpuWh(state().samples), 0.1);
  tick!();
  cleanup!();
  await flush();
  assert.equal(state().samples.length, 5);
  assert.ok(requested);
  assert.ok(Math.abs(windowEnergy(state().samples, 0).energyTotals["0"]-0.2)<1e-10);
  const {historyKey} = await import("../src/features/monitor/use-live-monitor.ts");
  await t.test("identical adapters with different UUIDs have independent history", () => {
    const card = { index: 0, visible_ordinal: 0, name: "same", memory_total_gb: 12 };
    assert.notEqual(historyKey("0", {...card,uuid:"A"}),historyKey("0",{...card,uuid:"B"}));
    assert.equal(historyKey("0",card),historyKey("0",{...card,uuid:undefined}));
  });
  await t.test("different physical GPUs do not share an ordinal history",()=>{
    assert.notEqual(historyKey("0",{visible_ordinal:0,index:0,name:"A"}),historyKey("0",{visible_ordinal:0,index:1,name:"B"}));
  });
  await t.test("preparing system data does not inflate API clock latency",async()=>{
    setupDelay = 1200;
    const at = now;
    useLiveMonitorPolling(1000,false);
    await flush();
    assert.equal(state().samples.at(-1)?.cpuTime,at);
    cleanup!();
    setupDelay = 0;
  });
  await t.test("stale package data cannot enter charts or energy totals", async()=>{
    cleanup!();
    age=12000;
    now+=1000;
    useLiveMonitorPolling(1000,false);
    await flush();
    assert.equal(state().samples.at(-1)?.cpuPowerW,null);
    assert.equal(state().samples.at(-1)?.cpuTempC,null);
    assert.equal(state().samples.at(-1)?.gpus[0].powerW,40);
    age=0;
    cleanup!();
  });
  await t.test("account changes discard both dashboard history and in-flight API responses",async()=>{
    now+=3000;
    useLiveMonitorPolling(1000,false);
    await flush();
    assert.ok(state().api);
    tick!();
    const heldSession = currentMonitorSession();
    window.dispatchEvent(new Event("cleared"));
    assert.notEqual(currentMonitorSession(), heldSession);
    await flush();
    assert.equal(state().api,null);
    assert.equal(state().samples.length,0);
    now+=3000;
    tick!();
    await flush();
    assert.equal(state().samples.length,1);
    assert.ok(state().samples[0].breakBefore);
    cleanup!();
    window.dispatchEvent(Object.assign(new Event("storage"),{key:"account"}));
    assert.deepEqual(state(),useLiveMonitorStore.getInitialState());
  });
  await t.test("rate changes preserve a sample while a long missed interval breaks energy",async()=>{
    reuse = Symbol("same subscriber");
    useLiveMonitorPolling(1000,false);
    await flush();
    now += 1000;
    tick!();
    useLiveMonitorPolling(5000,false);
    await flush();
    assert.equal(state().samples.at(-1)?.t, now);
    assert.ok(!state().samples.at(-1)?.breakBefore);
    useLiveMonitorPolling(1000,false);
    now += 1000;
    tick!();
    await flush();
    now += 16000;
    tick!();
    await flush();
    assert.ok(state().samples.at(-1)?.breakBefore);
    cleanup!();
    reuse = undefined;
  });
  await t.test("model polling carries its cursor across window changes, never across failures or pauses", async () => {
    now += 1000;
    intervals.length = 0;
    useLiveMonitorPolling(1000, false);
    await flush();
    const first = state().api!.activity!.sampled_at;
    customMinutes = 90;
    now += 1000;
    tick!();
    await flush();
    assert.equal(state().samples.at(-1)?.decode, 0);
    const second = state().api!.activity!.sampled_at;
    fail = true;
    now += 1000;
    tick!();
    await flush();
    fail = false;
    now += 1000;
    tick!();
    await flush();
    assert.equal(state().samples.at(-1)?.decode, null);
    cleanup!();
    now += 1000;
    useLiveMonitorPolling(1000, false);
    await flush();
    assert.deepEqual(intervals, [
      [300, undefined], [5400, first], [5400, second], [5400, undefined], [5400, undefined],
    ]);
    assert.equal(state().samples.at(-1)?.decode, null);
    cleanup!();
    customMinutes = null;
  });
  await t.test("background ranges and delayed history replies cannot survive account changes", async () => {
    const { useMonitorHistoryStore } = await import("../src/features/monitor/history-store.ts");
    const history = useMonitorHistoryStore.getState;
    historyWindow = HISTORY_WINDOWS_MS[2];
    intervals.length = 0;
    await history().refresh();
    useLiveMonitorPolling(1000, false);
    await flush();
    const cleared = history().cleared;
    const late = history().refresh();
    window.dispatchEvent(Object.assign(new Event("storage"), { key: "account" }));
    await assert.rejects(late, { name: "AbortError" });
    assert.equal(history().status, null);
    assert.equal(history().cleared, cleared + 1);
    now += 1000;
    tick!();
    await flush();
    assert.deepEqual(intervals, [[7 * 86400, undefined], [300, undefined]]);
    cleanup!();
    historyWindow = undefined;
  });
  await t.test("wall rollback during fetch does not stall the timer",async()=>{
    useLiveMonitorPolling(1000,false);
    await flush();
    rollback=true;
    tick!();
    await flush();
    assert.ok(delay <= 1000);
  });
});
