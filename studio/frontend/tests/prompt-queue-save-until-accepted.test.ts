// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";
import { readSrc } from "./helpers/kit.ts";

const source = ts.createSourceFile(
  "thread.tsx",
  readSrc("components/assistant-ui/thread.tsx"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);
const js = ts.transpileModule(
  ["appendQueuedPrompt", "saveUnsentPromptQueues"]
    .map((name) => {
      const node = source.statements.find(
        (statement) => ts.isFunctionDeclaration(statement) && statement.name?.text === name,
      );
      assert.ok(node, `Missing production function ${name}`);
      return node.getText(source);
    })
    .join("\n"),
  { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } },
).outputText;

for (const accepted of [true, false]) {
  test(`a queued prompt stays saved while its files upload, accepted: ${accepted}`, async () => {
    let saved: string[] = [];
    let finish!: () => void;
    let fail!: (error: Error) => void;
    const upload = new Promise<void>((resolve, reject) => {
      finish = resolve;
      fail = reject;
    });
    const upload_ = async (_prompt: unknown, _automatic: boolean, onAccepted: () => void) => {
      await upload;
      onAccepted();
    };
    const target = { append: upload_, getDocumentThreadId: () => "chat", temporary: false };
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
    if (accepted) finish();
    else fail(new Error("upload failed"));
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(saved, accepted ? ["next"] : ["with a file", "next"]);
  });
}
