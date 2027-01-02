// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the running picker cannot receive focus or forward selections until unlocked", async () => {
  const { BenchModelPicker } = loadWithStubs<
    typeof import("../src/features/benchmarks/components/bench-model-picker.tsx")
  >(new URL("../src/features/benchmarks/components/bench-model-picker.tsx", import.meta.url),
    loose({ react, "react/jsx-runtime": jsxRuntime }),
  );
  let locked = false;
  const picks: string[] = [];
  const view = open(() => BenchModelPicker({
    models: [], locked, onPick: (name) => picks.push(name),
  }));
  const picker = () => view.find("ModelSelector")[0].props;
  await view.settle();
  picker().onValueChange("A", {});
  locked = true;
  await view.settle();
  picker().onValueChange?.("B", {});
  assert.deepEqual(picks, ["A"]);
  assert.equal(view.find("div")[0].props.inert, true);
  assert.equal(picker().open, false);
  locked = false;
  await view.settle();
  assert.ok(!view.find("div")[0].props.inert);
  picker().onValueChange("C", {});
  assert.deepEqual(picks, ["A", "C"]);
  view.close();
});
