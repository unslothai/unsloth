// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const { readIncompleteInfo } = await import(
  "../src/features/chat/utils/continuation.ts"
);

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

const PANE_FAILURE_KEYS = new Function(
  `return ${composer.match(/const COMPARE_PANE_FAILURE_KEYS = (\{[^}]+\}) as const;/)?.[1]};`,
)();

const registerHandle = new Function(
  "handlesRef",
  "name",
  "aui",
  "readIncompleteInfo",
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
  "translate",
  "COMPARE_PANE_FAILURE_KEYS",
  "compareSearch",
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
  "resetPromptQueue",
  "advanceQueue",
  "toast",
  "translate",
  body(
    slice(
      "const wasComparing = prevComparingRef.current;",
      "}, [comparing]);",
    ),
  ),
);

const queueAfterPoll = new Function(
  "running",
  "prevRunningRef",
  "compareQueueRef",
  "isQueueRunningRef",
  "comparing",
  "advanceQueue",
  body(slice("const wasRunning = prevRunningRef.current;", "}, [running, comparing]);")),
);

type Reply = { status: unknown; metadata?: unknown };

function comparePane(reply: Reply, started?: (search?: boolean) => void) {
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
      startRun({ runConfig }: { runConfig?: { custom?: { compareSearch?: boolean } } }) {
        started?.(runConfig?.custom?.compareSearch);
        const user = { id: "u", role: "user" };
        set({ isRunning: true, messages: [user] });
        setImmediate(() =>
          set({
            isRunning: false,
            messages: [user, { id: "a", role: "assistant", ...reply }],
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

// Reply shapes as the chat adapter leaves them when a run ends.
const finished = { type: "complete", reason: "unknown" };
const stamped = (reason: string): Reply => ({
  status: finished,
  metadata: { custom: { incomplete: { reason } } },
});
const answered: Reply = { status: finished };
const errored: Reply = {
  status: { type: "incomplete", reason: "error", error: "boom" },
};
const aborted: Reply = { status: { type: "incomplete", reason: "cancelled" } };
const cancelledElsewhere: Reply = {
  ...errored,
  metadata: { custom: { incomplete: { reason: "cancelled" } } },
};

async function compareWith(pane1: Reply, pane2: Reply, succeededBefore = true) {
  const handlesRef = { current: {} as Record<string, unknown> };
  registerHandle(handlesRef, "model1", comparePane(pane1), readIncompleteInfo);
  registerHandle(handlesRef, "model2", comparePane(pane2), readIncompleteInfo);
  const { toast, events } = recordingToast();
  // Start opposite to the expected outcome so the step must write the flag.
  const succeeded = { current: succeededBefore };
  await runCompare(handlesRef, model1, model2, toast, succeeded, enText, PANE_FAILURE_KEYS);
  return { events, succeeded };
}

const renderSearch = new Function(
  "model1", "model2", "modelSearch", "setModelSearch", "draftId", "searchDisabled", "useState", "isExternalModelId",
  body(slice("const localPair =", "const externalUsesStudioTools =")) +
    "return { compareSearch, toolsEnabled, setToolsEnabled };",
);

test("only an explicit local Search choice goes to both runs, including when clicked again mid-run", async () => {
  let choice: unknown;
  let modelDefault = true;
  const render = (right = model2.id, disabled = false, pair = "pair") => renderSearch(
    model1, { id: right }, modelDefault, (next: boolean) => { modelDefault = next; }, pair, disabled,
    () => [choice, (next: unknown) => { choice = next; }],
    (id: string) => id.startsWith("external::"),
  );
  assert.equal(render().compareSearch, undefined);
  render().setToolsEnabled(false);
  assert.equal(modelDefault, false);
  assert.equal(render("external::provider::model").compareSearch, undefined);
  assert.equal(render("replacement").compareSearch, undefined);
  assert.equal(render(model2.id, true).compareSearch, undefined);
  assert.equal(render(model2.id, false, "other").compareSearch, undefined);

  const handlesRef = { current: {} as Record<string, unknown> };
  const searches: (boolean | undefined)[] = [];
  for (const pane of ["model1", "model2"]) {
    const thread = comparePane(answered, (search) => {
      searches.push(search);
      if (pane === "model1") render().setToolsEnabled(!render().toolsEnabled);
    });
    registerHandle(handlesRef, pane, thread, readIncompleteInfo);
  }
  for (const atSend of [false, true]) {
    modelDefault = !atSend;
    const { compareSearch } = render();
    await runCompare(handlesRef, model1, model2, recordingToast().toast,
      { current: false }, enText, PANE_FAILURE_KEYS, compareSearch);
    assert.deepEqual(searches.splice(0), [atSend, atSend]);
    assert.equal(render().compareSearch, !atSend);
  }
});

const failureOf = (events: { kind: string; description?: string }[]) =>
  events.find((e) => e.kind === "error")?.description;

test("a pane whose run errors makes the compare incomplete, not complete", async () => {
  const { events, succeeded } = await compareWith(answered, errored);

  assert.equal(succeeded.current, false);
  assert.equal(events.some((e) => e.kind === "success"), false);
  assert.equal(events.find((e) => e.kind === "error")?.title, "Compare incomplete");
  assert.equal(failureOf(events), "Model 2 (unsloth/Qwen3-0.6B-GGUF) failed.");
});

test("a stalled run that ends without an error status still counts as failed", async () => {
  const { events, succeeded } = await compareWith(stamped("interrupted"), answered);

  assert.equal(succeeded.current, false);
  assert.equal(failureOf(events), "Model 1 (unsloth/gemma-4-E2B-it-GGUF) failed.");
});

test("each failed pane is named, and a cancelled run reads as stopped", async () => {
  for (const stopped of [aborted, cancelledElsewhere]) {
    const { events, succeeded } = await compareWith(errored, stopped);

    assert.equal(succeeded.current, false);
    assert.equal(
      failureOf(events),
      "Model 1 (unsloth/gemma-4-E2B-it-GGUF) failed. Model 2 (unsloth/Qwen3-0.6B-GGUF) was stopped.",
    );

    const alone = await compareWith(answered, stopped);
    assert.equal(alone.succeeded.current, false);
    assert.equal(failureOf(alone.events), "Model 2 (unsloth/Qwen3-0.6B-GGUF) was stopped.");
  }
});

test("replies cut at the length limit or left empty still complete the compare", async () => {
  const { events, succeeded } = await compareWith(stamped("length"), stamped("empty"), false);

  assert.equal(succeeded.current, true);
  assert.deepEqual(
    events.filter((e) => e.kind !== "info").map((e) => [e.kind, e.title]),
    [["success", "Compare complete"]],
  );
});

function queueStepAfter(succeeded: { current: boolean }) {
  const calls = { advanced: 0, reset: 0 };
  queueAfterCompare(
    false,
    { current: true },
    { current: true },
    succeeded,
    () => calls.reset++,
    () => calls.advanced++,
    recordingToast().toast,
    enText,
  );
  const previous = { current: true };
  for (const running of [true, false]) {
    queueAfterPoll(running, previous, { current: true }, { current: !calls.reset }, false, () => calls.advanced++);
  }
  return calls;
}

test("a shared composer without a two-model run still advances on an idle poll", () => {
  let advanced = 0;
  queueAfterPoll(false, { current: true }, { current: false }, { current: true }, false, () => advanced++);
  assert.equal(advanced, 1);
});

test("a failed compare step stops the prompt queue; a successful one sends the next prompt", async () => {
  const failed = await compareWith(answered, errored);
  assert.deepEqual(queueStepAfter(failed.succeeded), { advanced: 0, reset: 1 });

  const passed = await compareWith(answered, answered, false);
  assert.deepEqual(queueStepAfter(passed.succeeded), { advanced: 1, reset: 0 });
});

test("queue waits for history, consumes each step once and honors stop", () => {
  const sent: string[] = [];
  let pending: number | null = null;
  const dispatch = new Function(
    "pendingIndex", "historyLoading", "isQueueRunningRef", "schedulePrompt", "sendRef", "queueRef",
    body(slice("if (pendingIndex === null", "}, [pendingIndex, historyLoading]);")),
  );
  const prompts = ["first", "middle", "last"];
  const render = (loading: boolean, running = true) => dispatch(
    pending, loading, { current: running }, (i: number | null) => { pending = i; },
    { current: (text: string) => sent.push(text) }, { current: prompts },
  );
  for (const i of prompts.keys()) {
    pending = i;
    render(true);
    assert.equal(sent.length, i);
    render(false);
    render(false);
  }
  pending = 0;
  render(false, false);
  assert.deepEqual(sent, prompts);
});

test("a list sends only its own text while the draft is being edited", () => {
  const content = new Function(
    "queuedPrompt", "isQueueRunningRef", "composingRef", "addingFiles", "convertingImages",
    "pendingImages", "pendingAudio", "sendUnavailableReason", "handlesRef", "requireStableCheckpoint",
    body(slice("const queued = queuedPrompt", "let compareLifecycleLease:")) + "\nreturn content;",
  );
  assert.deepEqual(content(
    "saved", { current: true }, { current: true }, 1, 1,
    [{ image: "draft" }], [{ name: "clip" }], undefined, { current: {} }, false,
  ), [{ type: "text", text: "saved" }]);
});

test("the adapter cannot pick up draft audio during a list", () => {
  const mirror = new Function(
    "isQueueRunning", "pendingAudio", "mirroredAudioRef", "setPendingAudioStore", "clearPendingAudioStore",
    body(slice("const first = isQueueRunning", "}, [isQueueRunning, pendingAudio,")),
  );
  const mirrored = { current: false };
  let clip: string | null = null;
  for (const running of [false, true, false]) {
    mirror(running, [{ base64: "draft" }], mirrored,
      (value: string) => { clip = value; }, () => { clip = null; });
    assert.equal(clip, running ? null : "draft");
  }
});
