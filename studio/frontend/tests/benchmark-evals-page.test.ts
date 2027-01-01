// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as fewshot from "../src/features/benchmark/lib/fewshot.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

async function page() {
  const t = (key: string) => key;
  const evals = {
    selectedModel: "A", activeGgufVariant: null, selectedGgufVariant: null,
    residentModel: "A", models: [], loadingModel: null, pick() {},
  };
  const requests: unknown[] = [];
  const state = {
    isRunning: false, task: "mmlu", model: "A" as string | null, reset() {},
    run: (_model: string, _task: string, params: { num_fewshot: number }) => {
      requests.push(params.num_fewshot);
    },
  };
  const store = Object.assign((select: (s: typeof state) => unknown) => select(state), {
    getState: () => state,
  });
  let finish!: (config: { num_fewshot: number }) => void;
  const pending = new Promise((resolve) => { finish = resolve; });
  const { BenchmarkPage } = loadWithStubs<typeof import("../src/features/benchmark/benchmark-page.tsx")>(
    new URL("../src/features/benchmark/benchmark-page.tsx", import.meta.url),
    loose({
      react, "react/jsx-runtime": jsxRuntime, "./lib/fewshot": fewshot,
      "@/i18n": { useT: () => t },
      "@/hooks": { useDebouncedValue: (value: string) => value },
      "@/features/chat": { useChatRuntimeStore: store },
      "./stores/benchmark-runtime-store": { useBenchmarkRuntimeStore: store },
      "./api/benchmark-api": {
        fetchBenchmarkTasks: async () => ({ tasks: [] }),
        fetchBenchmarkTaskConfig: () => pending,
      },
    }),
  );
  const view = open(() => BenchmarkPage({ evals }));
  await view.settle();
  return { view, state, evals, requests, finish };
}

for (const override of [undefined, 0, 3]) {
  test("a slow task default respects the few-shot setting " + override, async () => {
    const { view, requests, finish } = await page();
    if (override !== undefined) view.find("CountInput")[0].props.onCommit(override);
    await view.settle();
    finish({ num_fewshot: 5 });
    await view.settle();
    assert.equal(view.find("CountInput")[0].props.value, override ?? 5);
    await view.click("benchmark.runButton");
    assert.deepEqual(requests, [override ?? 5]);
    view.close();
  });
}

test("the running model is independent of a later Chat pick or an attached run", async () => {
  const { view, state, evals } = await page();
  state.isRunning = true;
  evals.selectedModel = "B";
  await view.settle();
  assert.equal(view.find("EvalRunningPanel")[0].props.model, "A");
  state.model = null;
  await view.settle();
  assert.equal(view.find("EvalRunningPanel")[0].props.model, null);
  view.close();
});
