// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as react from "react";
import { createRoot } from "react-dom/client";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Hooks = {
  useEngines: () => { engines: object[] };
  EnginesInViewContext: react.Context<boolean>;
};
type Delay = (hidden: boolean) => number | null;

test("a closed Run settings panel asks for the engines every 30 s, and at once when it opens", async () => {
  const delays: Delay[] = [];
  let asked = 0;
  const { useEngines, EnginesInViewContext } = loadWithStubs<Hooks>(
    new URL("../src/features/model-picker/hooks/use-engines.ts", import.meta.url),
    {
      react,
      "../api/engines": {
        listEngines: async () => {
          asked += 1;
          return [{ engine: "vllm", installed: true, job: { state: "idle" } }];
        },
      },
      "@/features/hub/download-manager/external-jobs": { isExternalJob: () => false },
      "@/features/hub/download-manager/visibility-poll": {
        startVisibilityPoll: (run: () => Promise<boolean>, delay: Delay) => {
          delays.push(delay);
          return { restart: () => void run(), refresh() {}, stop() {} };
        },
      },
      "../../../lib/managed-engine.ts": {},
    },
    { relativePassthrough: true },
  );
  const seen: object[][] = [];
  const Picker = () => {
    seen.push(useEngines().engines);
    return null;
  };
  const root = createRoot(createContainer() as never);
  const show = (open: boolean) =>
    react.act(async () =>
      root.render(react.createElement(EnginesInViewContext.Provider, { value: open }, react.createElement(Picker))),
    );
  await show(false);
  assert.equal(asked, 1);
  assert.equal(delays.at(-1)?.(false), 30_000);
  const known = seen.at(-1);
  assert.equal(known?.length, 1);
  await show(true);
  assert.equal(asked, 2);
  assert.equal(delays.at(-1)?.(false), 3_000);
  assert.equal(seen.at(-1), known, "the same answer keeps the same list");
  await react.act(async () => root.unmount());
});
