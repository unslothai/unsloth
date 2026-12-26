// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";
import { readSrc } from "./helpers/kit.ts";

const adapterSource = readSrc("features/chat/api/chat-adapter.ts");
const start = adapterSource.lastIndexOf("  return {\n    async *run(args) {");
const wrapper = adapterSource.slice(start, adapterSource.indexOf("\n  };\n}", start) + 5);
const js = ts.transpileModule(`function wrap(adapter) {\n${wrapper}\n}`, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
}).outputText;

async function failuresOf(run: (controller: AbortController) => Promise<void>) {
  const failures: string[] = [];
  const controller = new AbortController();
  const deps = {
    noteRunStartedThisSession() {},
    invalidateMinPRecoveries() {},
    preStreamRunThreadIdsForAdapter: () => ["chat"],
    useChatRuntimeStore: { getState: () => ({ activeThreadId: "chat" }) },
    findPreStreamRunReservation: () => "reservation",
    adoptPreStreamRunReservation() {},
    releasePreStreamRunReservation: () => true,
    notifyPromptQueueRunFailed: (id: string) => failures.push(id),
  };
  const wrap = new Function(...Object.keys(deps), `${js}\nreturn wrap;`)(...Object.values(deps));
  const wrapped = wrap({
    async *run() {
      await run(controller);
    },
  });
  try {
    for await (const _ of wrapped.run({ abortSignal: controller.signal, unstable_threadId: "chat" }));
  } catch {
    // The run's own error.
  }
  return failures;
}

test("a reply stopped before it starts is not reported to the queue as a failure", async () => {
  const stop = async (controller: AbortController) => controller.abort();
  const stopAndThrow = async (controller: AbortController) => {
    controller.abort();
    throw new DOMException("stopped", "AbortError");
  };
  assert.deepEqual(await failuresOf(stop), []);
  assert.deepEqual(await failuresOf(stopAndThrow), []);
});

test("a reply that ends before it starts still releases the queue", async () => {
  assert.deepEqual(await failuresOf(async () => {}), ["chat"]);
});
