// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the live benchmark picker is inert and ignores picks from an already open menu", async () => {
  const { BenchModelPicker } = loadWithStubs<typeof import("../src/features/benchmarks/components/bench-model-picker.tsx")>(
    new URL("../src/features/benchmarks/components/bench-model-picker.tsx", import.meta.url),
    {
      "react/jsx-runtime": jsxRuntime,
      "@/features/model-picker": { ModelSelector: "ModelSelector" },
      "@/lib/utils": { cn: () => "" },
    },
  );
  const picks: string[] = [];
  let locked = false;
  const view = open(() => BenchModelPicker({ models: [], locked, onPick: (id) => picks.push(id) }));
  for (locked of [false, true, false]) {
    await view.settle();
    assert.equal(Boolean(view.find("div")[0].props.inert), locked);
    view.find("ModelSelector")[0].props.onValueChange?.("model", {});
  }
  assert.deepEqual(picks, ["model", "model"]);
  view.close();
});
