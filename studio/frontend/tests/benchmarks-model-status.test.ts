// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const root = new URL("../src/features/benchmarks/", import.meta.url);

for (const order of ["newer poll", "Chat pick", "during hydration", "unmount", "unchanged"]) {
  test("pending model status respects " + order, async (t) => {
    const adopted: string[] = [];
    const chat = {
      params: { checkpoint: "A" }, activeGgufVariant: null,
      hydratePersistedSettings: async () => {
        if (order === "during hydration") chat.setCheckpoint("B");
      },
      setCheckpoint: (id: string) => { chat.params.checkpoint = id; },
    };
    let read!: () => void;
    let finish!: () => void;
    const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
    Object.defineProperty(globalThis, "window", {
      configurable: true, value: {
        setInterval: (callback: () => void) => { read = callback; },
        clearInterval: () => {},
      },
    });
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, "window", previous);
      else Reflect.deleteProperty(globalThis, "window");
    });
    let reads = 0;
    type Status = { active_model: string };
    const chatModule = {
      useChatRuntimeStore: { getState: () => chat },
      getInferenceStatus: async () => {
        const initial = ++reads === 1;
        if (initial) await new Promise<void>((resolve) => { finish = resolve; });
        return { active_model: initial ? "A" : "B" };
      },
      resolveInferenceCheckpointId: (s: Status) => s.active_model,
      applyActiveModelStatusToStore: (s: Status) => adopted.push(s.active_model),
    };
    const api = loadWithStubs(new URL("api/chat-base.ts", root), loose({
      "@/features/chat": chatModule,
    }));
    const state = { runs: [], runsLoaded: true, config: {}, loaded: {} };
    const { BenchmarksPage } = loadWithStubs<typeof import("../src/features/benchmarks/benchmarks-page.tsx")>(
      new URL("benchmarks-page.tsx", root), loose({
        react, "react/jsx-runtime": jsxRuntime, "./api/chat-base": api,
        "@/features/chat": chatModule,
        "./stores/benchmarks-store": { useBenchmarksStore: (select: (s: typeof state) => unknown) => select(state) },
        "./lib/benchmark-account": { benchmarkFetch: async () => ({ ok: false }) },
        "@/hooks/use-system": { useSystemInfo: () => ({ cpu: {}, memory: {} }) },
        "./lib/machine-gpus": { machineGpus: () => ({ cards: [] }) },
      }),
    );
    const view = open(BenchmarksPage);
    await view.settle();
    if (order === "Chat pick") chat.setCheckpoint("B");
    if (order === "newer poll") {
      read();
      await view.settle();
    }
    if (order === "unmount") view.close();
    finish();
    await new Promise((done) => setImmediate(done));
    const expected = order === "newer poll" ? ["B"] : order === "unchanged" ? ["A"] : [];
    assert.deepEqual(adopted, expected);
    assert.equal(chat.params.checkpoint, ["newer poll", "Chat pick", "during hydration"].includes(order) ? "B" : "A");
    view.close();
  });
}
