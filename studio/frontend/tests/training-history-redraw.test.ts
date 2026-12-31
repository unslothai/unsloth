// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type Element, jsxRuntime, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const anyModule = new Proxy({}, { get: (_target, name) => String(name) });
const t = (key: string) => key;

/** Draws one component again and again with real state; children are not drawn. */
async function drawing(path: string, name: string, stubs: Record<string, unknown>, props: object) {
  const { open } = await import("./helpers/component-view.ts");
  const loaded = loadWithStubs<Record<string, (props: object) => unknown>>(
    new URL(path, import.meta.url),
    { react, "react/jsx-runtime": jsxRuntime, "@/i18n": { useT: () => t, translate: t, useLocale: () => "en", formatRelativeTime: () => "ago" }, ...stubs },
  );
  return open(loaded[name] as never, () => props as never);
}

test("a past run's charts keep their points when the page around them draws again", async () => {
  const steps = [1, 2, 3];
  const detail = {
    run: { status: "completed", final_step: 3, total_steps: 3 },
    config: {},
    metrics: {
      loss_step_history: steps, loss_history: [3, 2, 1],
      lr_step_history: steps, lr_history: [1, 1, 1],
      grad_norm_step_history: steps, grad_norm_history: [1, 1, 1],
      eval_step_history: [], eval_loss_history: [], rl_history: [{ step: 1, reward: 1 }],
    },
  };
  const view = await drawing(
    "../src/features/studio/historical-training-view.tsx",
    "HistoricalTrainingView",
    {
      "@/components/ui/button": anyModule,
      "@/components/ui/spinner": anyModule,
      "@/lib/play-icon": anyModule,
      "@hugeicons/react": anyModule,
      "@/features/training": {
        getTrainingRun: async () => detail,
        onTrainingRunUpdated: () => () => {},
        parseBackendTrainingMethod: () => "qlora",
        parseRlHistory: (points: object[]) => [...points],
        useTrainingActions: () => ({}),
      },
      "@/features/training/lib/parallel-plan": { normalizeRunParallel: () => null },
      "./sections/charts-section": { ChartsSection: "ChartsSection" },
      "./sections/progress-section": { ProgressSection: "ProgressSection" },
      "./sections/progress-section-lib": { historicalSessionStartStep: () => 0 },
      "./sections/run-config-override": { mapRunConfigToOverride: () => ({}) },
    },
    { runId: "run-1" },
  );
  await view.settle();
  const [before] = view.find("ChartsSection") as Element[];
  assert.deepEqual(before.props.lossHistory, [
    { step: 1, value: 3 }, { step: 2, value: 2 }, { step: 3, value: 1 },
  ]);
  await view.settle();
  const [after] = view.find("ChartsSection") as Element[];
  for (const name of ["lossHistory", "lrHistory", "gradNormHistory", "evalLossHistory", "rlHistory"]) {
    assert.equal(after.props[name], before.props[name], name);
  }
  view.close();
});
