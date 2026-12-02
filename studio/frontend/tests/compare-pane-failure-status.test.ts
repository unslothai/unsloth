// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const composer = readSrc("features/chat/shared-composer.tsx");

function slice(from: string, to: string): string {
  const start = composer.indexOf(from);
  const end = composer.indexOf(to, start);
  assert.ok(start >= 0 && end > start, `${from} .. ${to}`);
  return composer.slice(start, end);
}

function body(source: string): string {
  const wrapped = stripTypeScriptTypes(`async function f() {\n${source}\n}`);
  return wrapped.slice(wrapped.indexOf("{") + 1, wrapped.lastIndexOf("}"));
}

const registerHandle = new Function(
  "handlesRef",
  "name",
  "aui",
  body(
    slice(
      "const currentHandles = handlesRef.current;",
      "return () => {\n      delete currentHandles[name];",
    ),
  ),
);

const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
const runCompare = new AsyncFunction(
  "handlesRef",
  "model1",
  "model2",
  "toast",
  "compareStepSucceededRef",
  `const compareModelDisplayName = (id) => id;
   const setComparing = () => {};
   const onComparingChange = () => {};
   const ensureModelLoaded = async () => "loaded";
   const throwIfCompareCancelled = () => {};
   const compareSignal = undefined;
   const releaseCompareModelLifecycle = () => {};
   const acquireCompareModelLifecycle = () => {};
   const compareSelectionNeedsLoad = () => false;
   const handle1 = handlesRef.current.model1;
   const handle2 = handlesRef.current.model2;
   ${body(`${slice("const name1 =", "} catch (err) {")}} finally {}`)}`,
);

const queueAfterCompare = new Function(
  "comparing",
  "prevComparingRef",
  "isQueueRunningRef",
  "compareStepSucceededRef",
  "prevRunningRef",
  "resetPromptQueue",
  "advanceQueue",
  "toast",
  body(
    slice(
      "const wasComparing = prevComparingRef.current;",
      "}, [comparing]);",
    ),
  ),
);

function comparePane(reply: () => { status: unknown }) {
  const listeners = new Set<() => void>();
  let state = { isRunning: false, messages: [] as unknown[] };
  const set = (next: typeof state) => {
    state = next;
    for (const listener of [...listeners]) listener();
  };
  const thread = {
    getState: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  return {
    threadListItem: () => ({ getState: () => ({ id: "pane", remoteId: null }) }),
    threads: () => ({
      __internal_getAssistantRuntime: () => ({
        threads: { getById: () => thread },
      }),
    }),
    thread: () => ({
      getState: () => state,
      startRun() {
        const user = { id: "u", role: "user" };
        set({ isRunning: true, messages: [user] });
        setImmediate(() =>
          set({
            isRunning: false,
            messages: [user, { id: "a", role: "assistant", ...reply() }],
          }),
        );
      },
    }),
  };
}

function recordingToast() {
  const events: { kind: string; title: string; description?: string }[] = [];
  const toast = (title: string) => {
    events.push({ kind: "info", title });
    return "toast";
  };
  toast.success = (title: string) => events.push({ kind: "success", title });
  toast.error = (title: string, options?: { description?: string }) =>
    events.push({ kind: "error", title, description: options?.description });
  return { toast, events };
}

const model1 = { id: "unsloth/gemma-4-E2B-it-GGUF", isLora: false };
const model2 = { id: "unsloth/Qwen3-0.6B-GGUF", isLora: false };

async function compareWith(pane2Status: unknown) {
  const handlesRef = { current: {} as Record<string, unknown> };
  registerHandle(
    handlesRef,
    "model1",
    comparePane(() => ({ status: { type: "complete", reason: "stop" } })),
  );
  registerHandle(
    handlesRef,
    "model2",
    comparePane(() => ({ status: pane2Status })),
  );
  const { toast, events } = recordingToast();
  const succeeded = { current: false };
  await runCompare(handlesRef, model1, model2, toast, succeeded);
  return { events, succeeded };
}

test("a pane whose run errors makes the compare incomplete, not complete", async () => {
  const { events, succeeded } = await compareWith({
    type: "incomplete",
    reason: "error",
    error: "Qwen3-0.6B-GGUF cannot accept images.",
  });

  assert.equal(succeeded.current, false);
  assert.equal(events.some((e) => e.kind === "success"), false);
  const failure = events.find((e) => e.kind === "error");
  assert.equal(failure?.title, "Compare incomplete");
  assert.equal(failure?.description, "Model 2 (unsloth/Qwen3-0.6B-GGUF) failed.");
  assert.doesNotMatch(failure?.description ?? "", /Model 1/);
});

test("a failed compare step stops the prompt queue instead of sending the next prompt", async () => {
  const { succeeded } = await compareWith({
    type: "incomplete",
    reason: "error",
    error: "boom",
  });
  let advanced = 0;
  let reset = 0;
  const { toast } = recordingToast();
  queueAfterCompare(
    false,
    { current: true },
    { current: true },
    succeeded,
    { current: true },
    () => reset++,
    () => advanced++,
    toast,
  );

  assert.equal(advanced, 0);
  assert.equal(reset, 1);
});

test("both panes answering still reports compare complete", async () => {
  const { events, succeeded } = await compareWith({
    type: "complete",
    reason: "stop",
  });

  assert.equal(succeeded.current, true);
  assert.deepEqual(
    events.filter((e) => e.kind !== "info").map((e) => [e.kind, e.title]),
    [["success", "Compare complete"]],
  );
});
