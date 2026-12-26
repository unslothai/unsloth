// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { productionFunctions } from "./helpers/tsx-ast.ts";

const js = productionFunctions("components/assistant-ui/thread.tsx", [
  "appendQueuedPrompt",
  "saveUnsentPromptQueues",
]);

for (const accepted of [true, false]) {
  test(`a queued prompt stays saved while its files upload, accepted: ${accepted}`, async () => {
    let saved: string[] = [];
    const upload = accepted ? Promise.resolve() : Promise.reject(new Error("upload failed"));
    const target = {
      append: (_prompt: unknown, _automatic: boolean, onAccepted: () => void) =>
        upload.then(onAccepted),
      getDocumentThreadId: () => "chat",
      temporary: false,
    };
    const items = ["with a file", "next"].map((prompt) => ({ prompt, target, dispatched: false }));
    const run = { id: "run", index: 0, items };
    const deps = {
      promptQueueRuns: new Map([["run", run]]),
      promptQueueActiveRunIds: new Set(),
      savePromptQueues: (queues: Map<string, typeof items>) => {
        saved = (queues.get("chat") ?? []).map((item) => item.prompt);
      },
      consumePromptQueueDeepResearch() {},
      schedulePromptQueueTargetStatePoll() {},
      handleQueuedPromptAppendFailure: (_run: unknown, item: (typeof items)[number]) => {
        item.dispatched = false;
      },
    };
    const append = new Function(
      ...Object.keys(deps),
      `${js}\nconst syncPromptQueueUI = saveUnsentPromptQueues;\nreturn appendQueuedPrompt;`,
    )(...Object.values(deps));
    append(run, items[0]);
    assert.deepEqual([items[0].dispatched, saved], [true, ["with a file", "next"]]);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(saved, accepted ? ["next"] : ["with a file", "next"]);
  });
}
