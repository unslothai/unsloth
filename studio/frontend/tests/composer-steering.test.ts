// SPDX-License-Identifier: AGPL-3.0-only
import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";
import { composerCallbackJs, composerEffectJs, createCallback } from "./helpers/composer-callbacks.ts";
import { productionFunctions } from "./helpers/tsx-ast.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { awaitsUserAnswer } from "../src/features/chat/utils/ask-user.ts";
import {
  localPromptQueueModelBoundary,
  shouldAbortPendingQueueForModelBoundary,
  shouldAbortPendingQueueForSettingsChange,
} from "../src/features/chat/utils/prompt-queue-model-boundary.ts";
import type { Attachment, PendingAttachment } from "@assistant-ui/react";
import * as draftAttachments from "../src/features/chat/draft-attachment-adapter.ts";
import { createPastedTextFile, isPastedTextFile, pastedTextOf } from "../src/features/chat/utils/pasted-text.ts";
import * as typedSites from "../src/features/chat/utils/typed-sites.ts";
import * as queuedAttachments from "../src/features/chat/utils/queued-text-attachments.ts";
import { isMcpToolOnly } from "../src/features/chat/api/mcp-image.ts";
import {
  resolveDeferredQueuedModelSettings,
  snapshotQueuedChatRunSettings,
} from "../src/features/chat/utils/queued-chat-run-settings.ts";
import { reorderPromptQueueItems } from "../src/features/chat/utils/prompt-queue-reorder.ts";
import { steeringInsertionIndex } from "../src/features/chat/utils/composer-preferences.ts";
import { chatModelLifecycleGate } from "../src/features/chat/utils/model-lifecycle-gate.ts";
import { parseExternalModelId } from "../src/features/chat/external-providers.ts";
import {
  planUserPromptQueueStop,
  userStopTargetCancelMode,
} from "../src/features/chat/utils/prompt-queue-user-stop.ts";

const { normalizeQueuedPrompt, queuedPromptHasContent, queuedPromptUnread } = queuedAttachments;
const names = [
  "startPromptQueue",
  "steerPromptQueueTarget",
  "steerPromptQueueItem",
  "findPromptQueueRunByItemId",
  "pausePromptQueueRun",
  "resumePromptQueueRun",
  "getPromptQueueRunsForThreadIds",
  "getActivePromptQueueItem",
  "createQueuedPrompt",
  "readQueuedPromptFiles",
  "getPromptQueueTargetIds",
  "getPromptQueueRunTargetIds",
  "promptQueueRunMatchesThreadIds",
  "findPromptQueueRunByTarget",
  "findPromptQueueRunByThreadIds",
  "isPromptQueueTargetRunning",
  "isActivePromptQueueItem",
  "parkUntilTargetIdle",
  "waitForPromptQueueTargetIdle",
  "dispatchQueuedPrompt",
  "dropTakenOverPrompts",
  "isPromptQueueRunReadyToDispatch",
  "handlePromptQueueRunState",
  "isPromptQueueRunTargetRunning",
  "advancePromptQueue",
  "handlePromptQueueRunFailed",
  "retainPendingPromptQueueItemsAfterFailure",
  "holdPromptQueueRun",
  "noteFailedDocument",
  "holdForFailedDocument",
  "reclaimUnacceptedPrompt",
  "unpausePromptQueueRun",
  "restorePromptQueue",
  "addPromptQueueRun",
  "invalidatePromptQueueAttempt",
  "recapturePrompts",
  "holdPausedPromptQueueItems",
  "promptQueueRunIsHeld",
  "isPromptQueueItemOnHold",
  "canEditPromptQueueItem",
  "canRemovePromptQueueItem",
  "removePromptQueueItem",
  "clearPromptQueue",
  "setPromptQueueItemEditDraft",
  "editPromptQueueItem",
  "handleQueuedPromptAppendFailure",
];
const js = productionFunctions("components/assistant-ui/thread.tsx", names);
const probeJs = productionFunctions("components/assistant-ui/thread.tsx", ["learnAwaitedDocuments"]);
const checkJs = productionFunctions("components/assistant-ui/thread.tsx", ["targetHasIndexingDocuments"]);

type Target = ReturnType<typeof makeTarget>;
type Item = {
  id: string;
  prompt: string;
  target: Target;
  dispatched: boolean;
  accepted?: boolean;
  held?: boolean;
  automatic: boolean;
};
type Run = {
  id: string;
  items: Item[];
  index: number;
  generation: number;
  paused: boolean;
  waitingForTargetIdle: boolean;
};
function makeTarget(id: string, running = true) {
  return {
    getRunningThreadIds: () => (id ? [id] : []),
    getDocumentThreadId: () => id || null,
    knowledgeBaseIds: ["reports"],
    usesThreadDocuments: false,
    getQueueProjectId: () => null,
    isIndexing: () => false,
    running,
    awaitingAnswer: () => false,
    usesLocalModel: true,
    researchStarted: () => false,
    complete: () => undefined,
    cancels: 0,
    permanentCancels: 0,
    deepResearch: 0,
    isRunning() {
      return this.running;
    },
    cancelActiveRun() {
      this.cancels += 1;
    },
    cancel() {
      this.permanentCancels += 1;
    },
    consumeDeepResearch() {
      this.deepResearch += 1;
    },
  };
}
function world(trackDocuments = false, listKnowledgeBaseDocuments?: () => Promise<unknown[]>) {
  const runs = new Map<string, Run>();
  const appended: string[] = [];
  const scopedCancels: string[][] = [];
  let serial = 0;
  let modelLoading = false;
  let takenOver = false;
  let dispatchRetries = 0;
  let targetPolls = 0;
  const errors: string[] = [];
  let indexing: () => Promise<boolean> = async () => false;
  const noop = () => undefined;
  const deps = {
    normalizeQueuedPrompt,
    queuedPromptHasContent,
    queuedPromptUnread,
    promptQueueRuns: runs,
    promptQueueRunOrder: [],
    promptQueueActiveRunIds: new Set(),
    promptQueueDispatchingRunIds: new Set(),
    compactIds: (ids: unknown[]) => [...new Set(ids.filter(Boolean))],
    createPromptQueueRunId: () => `run-${++serial}`,
    createPromptQueueItemId: () => `item-${++serial}`,
    planUserPromptQueueStop,
    userStopTargetCancelMode,
    steeringInsertionIndex,
    cancelPreStreamRunForThreadIds: (ids: string[]) => scopedCancels.push(ids),
    useChatRuntimeStore: {
      getState: () => ({ runningByThreadId: {}, modelLoading }),
    },
    syncPromptQueueUI: noop,
    ensurePromptQueueSubscription: noop,
    requestPromptQueuePump: noop,
    requestPromptQueuePumpIfReady: noop,
    clearPromptQueueRetryTimer: noop,
    schedulePromptQueueTargetStatePoll: () => {
      targetPolls += 1;
    },
    scheduleQueuedPromptDispatch: () => {
      dispatchRetries += 1;
    },
    PROMPT_QUEUE_DISPATCH_RETRY_MS: 500,
    PROMPT_QUEUE_INDEXING_RETRY_MS: 1,
    deletePromptQueueRun: (run: Run) => runs.delete(run.id),
    PROMPT_QUEUE_MAX_DISPATCH_RETRIES: 5,
    toast: { info: noop, error: (title: string) => errors.push(title) },
    translate: enText,
    discardQueuedChatRunSettingsForThread: noop,
    targetHasIndexingDocuments: () => indexing(),
    learnAwaitedDocuments: noop,
    listKnowledgeBaseDocuments,
    knowledgeBaseUploadCount: () => 0,
    indexingDocument: (doc: { status: string }) => doc.status === "running",
    resolveProjectId: async () => null,
    groupRoundPending: () => false,
    isPromptQueueTakenOver: () => takenOver,
    appendQueuedPrompt: (_run: Run, item: Item) => {
      appended.push(item.prompt);
      item.dispatched = true;
      item.accepted = true;
    },
  };
  const engine = new Function(
    ...Object.keys(deps),
    `${trackDocuments ? probeJs : ""}\n${listKnowledgeBaseDocuments ? checkJs : ""}\n${js}\nreturn {startPromptQueue, steerPromptQueueItem, dispatchQueuedPrompt, isPromptQueueRunReadyToDispatch, handlePromptQueueRunState, handlePromptQueueRunFailed, resumePromptQueueRun, pausePromptQueueRun, restorePromptQueue, promptQueueRunIsHeld, setPromptQueueItemEditDraft, editPromptQueueItem, handleQueuedPromptAppendFailure, clearPromptQueue, noteFailedDocument};`,
  )(...Object.values(deps)) as {
    handlePromptQueueRunFailed: (
      threadId?: string,
      localOnly?: boolean,
    ) => void;
    resumePromptQueueRun: (threadIds?: string[]) => void;
    pausePromptQueueRun: (threadIds?: string[]) => void;
    restorePromptQueue: (
      prompts: { prompt: string }[],
      target: Target,
      recapture: () => Promise<Target | null>,
    ) => void;
    promptQueueRunIsHeld: (run: Run) => boolean;
    clearPromptQueue: (runId: string) => void;
    noteFailedDocument: (threadIds: string[], filename: string, scope: { type: "kb"; kbId: string }, id: string) => void;
    setPromptQueueItemEditDraft: (id: string, draft: string | null) => boolean;
    editPromptQueueItem: (id: string, prompt: string) => boolean;
    handleQueuedPromptAppendFailure: (
      run: Run,
      item: Item,
      error: unknown,
    ) => void;
    startPromptQueue: (
      items: string[],
      target: Target,
      wait?: boolean,
      behavior?: "queue" | "steer",
    ) => void;
    steerPromptQueueItem: (id: string) => boolean;
    dispatchQueuedPrompt: (
      run: Run,
      item: Item,
      generation?: number,
    ) => Promise<void>;
    isPromptQueueRunReadyToDispatch: (run: Run) => boolean;
    handlePromptQueueRunState: (
      run: Run,
      runningByThreadId: Record<string, boolean>,
    ) => void;
  };
  return {
    ...engine,
    runs,
    appended,
    scopedCancels,
    errors,
    setModelLoading: (loading: boolean) => {
      modelLoading = loading;
    },
    setTakenOver: (taken: boolean) => {
      takenOver = taken;
    },
    dispatchRetries: () => dispatchRetries,
    targetPolls: () => targetPolls,
    setIndexing: (probe: () => Promise<boolean>) => {
      indexing = probe;
    },
    run: () => [...runs.values()][0]!,
  };
}

test("a pending question holds the next prompt without polling", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  target.awaitingAnswer = () => true;
  w.startPromptQueue(["later"], target);
  const run = w.run();
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, []);
  assert.equal(run.waitingForTargetIdle, true);
  assert.equal(w.dispatchRetries(), 0);
  assert.equal(w.targetPolls(), 0);
  target.awaitingAnswer = () => false;
  w.handlePromptQueueRunState(run, { chat: true });
  w.handlePromptQueueRunState(run, {});
  assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, ["later"]);
});

test("queued prompts pause when their document fails, and Resume sends them", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["answering", "about the file", "more"], target);
  const run = w.run();
  run.items[0].dispatched = true;
  w.noteFailedDocument(["chat"], "report.pdf", { type: "kb", kbId: "reports" }, "doc");
  assert.equal(run.paused, false, "the reply under way is left alone");
  assert.equal(target.cancels, 0);
  run.index = 1;
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual([w.appended, run.paused], [[], true]);
  assert.deepEqual(w.errors, [enText("shell.navigation.chatQueuePaused")]);
  w.resumePromptQueueRun(["chat"]);
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, ["about the file"]);
});

test("switching knowledge bases does not pause an unrelated queue", async () => {
  const w = world();
  w.startPromptQueue(["first"], makeTarget("chat", false));
  w.noteFailedDocument(["chat"], "other.pdf", { type: "kb", kbId: "other" }, "other-doc");
  await w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  assert.deepEqual(w.appended, ["first"]);
});

for (const lateNotice of [false, true]) {
  test(`one Resume covers separate sends waiting on the same file, late notice: ${lateNotice}`, async () => {
    let status = "running";
    const w = world(true, async () => [{ id: "doc", filename: "report.pdf", status }]);
    const target = makeTarget("chat", false);
    w.startPromptQueue(["one"], target);
    w.startPromptQueue(["two"], target);
    const run = w.run();
    status = "failed";
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.equal(run.paused, true);
    w.resumePromptQueueRun(["chat"]);
    if (lateNotice) w.noteFailedDocument(["chat"], "report.pdf", { type: "kb", kbId: "reports" }, "doc");
    await w.dispatchQueuedPrompt(run, run.items[0]);
    run.index = 1;
    await w.dispatchQueuedPrompt(run, run.items[1]);
    assert.deepEqual(w.appended, ["one", "two"]);
    assert.equal(w.errors.length, 1);
  });
}

test("a batch shares one initial document check and waits for it before dispatch", async () => {
  const w = world(true);
  let checks = 0;
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  w.setIndexing(async () => {
    if (++checks === 1) await pending;
    return false;
  });
  w.startPromptQueue(["one", "two", "three"], makeTarget("chat", false));
  const sending = w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  await Promise.resolve();
  assert.equal(checks, 1);
  assert.deepEqual(w.appended, []);
  release();
  await sending;
  assert.equal(checks, 2);
  assert.deepEqual(w.appended, ["one"]);
});

test("prompts another tab took over are dropped, not sent twice", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["taken A", "taken B"], target);
  w.setTakenOver(true);
  await w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  assert.deepEqual([w.appended, w.runs.size], [[], 0]);

  w.setTakenOver(false);
  w.startPromptQueue(["taken while its file uploads", "next"], target);
  w.run().items[0].dispatched = true;
  w.setTakenOver(true);
  w.handleQueuedPromptAppendFailure(w.run(), w.run().items[0], new Error("taken"));
  assert.deepEqual([w.runs.size, w.dispatchRetries()], [0, 0]);

  w.setTakenOver(false);
  w.startPromptQueue(["active", "taken C"], target);
  w.run().items[0].dispatched = true;
  w.setTakenOver(true);
  w.startPromptQueue(["typed here"], target);
  assert.deepEqual(w.run().items.map((item) => item.prompt), ["active", "typed here"]);
});

for (const how of ["stop", "failed reply", "steer", "row steer"] as const) {
  test(`a prompt the chat does not have yet goes back to the queue: ${how}`, () => {
    const w = world();
    const target = makeTarget("chat", false);
    w.startPromptQueue(["preparing", "next"], target);
    const run = w.run();
    run.items[0].dispatched = true;
    if (how === "stop") w.pausePromptQueueRun(["chat"]);
    if (how === "failed reply") w.handlePromptQueueRunFailed("chat");
    if (how === "steer") w.startPromptQueue(["urgent"], target, true, "steer");
    if (how === "row steer") w.steerPromptQueueItem(run.items[1].id);
    const expected = {
      stop: ["preparing", "next"],
      "failed reply": ["preparing", "next"],
      steer: ["urgent", "preparing", "next"],
      "row steer": ["next", "preparing"],
    }[how];
    assert.deepEqual(run.items.map((item) => item.prompt), expected);
    assert.equal(run.items.some((item) => item.dispatched), false);
    assert.equal(run.index, 0);
    assert.equal(run.paused, how === "stop" || how === "failed reply");
    assert.ok(target.cancels > 0, "the attempt under way must not send it too");
    assert.equal(target.permanentCancels, 0);
  });
}

test("steer interrupts the dispatched prompt, preserves later prompts and completed history", async () => {
  const w = world();
  const old = makeTarget("chat");
  const fresh = makeTarget("chat");
  const sibling = makeTarget("sibling");
  w.startPromptQueue(["completed", "active", "later A", "later B"], old);
  const run = w.run();
  run.items[0].dispatched = true;
  run.items[1].dispatched = true;
  run.items[1].accepted = true;
  run.index = 1;
  w.startPromptQueue(["sibling prompt"], sibling);
  w.startPromptQueue([" urgent "], fresh, true, "steer");
  assert.deepEqual(
    run.items.map((i) => i.prompt),
    ["completed", "urgent", "later A", "later B"],
  );
  assert.equal(run.index, 1);
  assert.equal(run.paused, false);
  assert.equal(run.generation, 1);
  assert.equal(old.cancels, 1);
  assert.equal(old.permanentCancels, 0);
  assert.equal(fresh.cancels, 1);
  assert.equal(sibling.cancels, 0);
  assert.deepEqual(w.scopedCancels, [["chat"]]);
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, [], "wait for the actual response to stop");
  fresh.running = false;
  run.waitingForTargetIdle = false;
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, ["urgent"]);
});

test("only prompts the queue sends by itself count as automatic", () => {
  const w = world();
  const target = makeTarget("chat");
  w.startPromptQueue(["one", "two", "three"], target, true);
  const run = w.run();
  const automatic = () => run.items.map((item) => item.automatic);
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  assert.deepEqual([run.index, automatic()], [0, [true, true, true]]);

  w.pausePromptQueueRun(["chat"]);
  target.running = true;
  w.resumePromptQueueRun(["chat"]);
  assert.equal(run.items[0].automatic, true, "it still waits for a reply");
  w.pausePromptQueueRun(["chat"]);
  target.running = false;
  w.resumePromptQueueRun(["chat"]);
  assert.deepEqual(automatic(), [false, true, true]);

  w.pausePromptQueueRun(["chat"]);
  assert.equal(w.steerPromptQueueItem(run.items[2].id), true);
  assert.deepEqual(run.items.map((item) => [item.prompt, item.automatic]), [
    ["three", false],
    ["one", false],
    ["two", true],
  ]);
  target.running = true;
  w.startPromptQueue(["urgent"], target, true, "steer");
  assert.deepEqual([run.items[0].prompt, run.items[0].automatic], ["urgent", false]);
});

test("steer starts before every pending item while a queue is waiting or paused", () => {
  for (const paused of [true, false]) {
    const w = world();
    const target = makeTarget("chat");
    w.startPromptQueue(["pending A", "pending B"], target, true);
    const run = w.run();
    run.paused = paused;
    w.startPromptQueue(["urgent A", "urgent B"], target, true, "steer");
    assert.deepEqual(
      run.items.map((i) => i.prompt),
      ["urgent A", "urgent B", "pending A", "pending B"],
    );
    assert.equal(run.index, 0);
    assert.equal(run.paused, false);
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
  }
});

test("an in-flight indexing probe cannot dispatch the old item after a steer", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["old first", "old second"], target);
  const run = w.run();
  const old = run.items[0];
  let resolve!: (value: boolean) => void;
  w.setIndexing(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const staleDispatch = w.dispatchQueuedPrompt(run, old);
  w.startPromptQueue(["urgent"], target, false, "steer");
  resolve(false);
  await staleDispatch;
  assert.deepEqual(w.appended, []);
  assert.deepEqual(
    run.items.map((i) => i.prompt),
    ["urgent", "old first", "old second"],
  );
  w.setIndexing(async () => false);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, ["urgent"]);
});

test("normal queue follow-ups append without interrupting", () => {
  const w = world();
  const target = makeTarget("chat");
  w.startPromptQueue(["first"], target, true);
  w.startPromptQueue(["second"], target, true, "queue");
  assert.deepEqual(
    w.run().items.map((i) => i.prompt),
    ["first", "second"],
  );
  assert.equal(target.cancels, 0);
  assert.deepEqual(w.scopedCancels, []);
});

test("row steer retains the selected item and history, cancelling its shared target once", async () => {
  const w = world();
  const target = makeTarget("chat");
  const sibling = makeTarget("other chat");
  w.startPromptQueue(["completed", "active", "later A", "later B"], target);
  const run = w.run();
  run.items[0].dispatched = true;
  run.items[1].dispatched = true;
  run.items[1].accepted = true;
  run.index = 1;
  const selected = run.items[3];
  w.startPromptQueue(["untouched"], sibling);

  assert.equal(w.steerPromptQueueItem(selected.id), true);
  assert.deepEqual(
    run.items.map((item) => item.prompt),
    ["completed", "later B", "later A"],
  );
  assert.equal(run.items[1], selected);
  assert.equal(run.index, 1);
  assert.equal(run.generation, 1);
  assert.equal(target.cancels, 1);
  assert.equal(target.permanentCancels, 0);
  assert.equal(sibling.cancels, 0);
  assert.deepEqual(w.scopedCancels, [["chat"]]);
  await w.dispatchQueuedPrompt(run, selected);
  assert.deepEqual(w.appended, []);
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  await w.dispatchQueuedPrompt(run, selected);
  assert.deepEqual(w.appended, ["later B"]);
  assert.equal(w.steerPromptQueueItem(selected.id), false);
  assert.equal(target.cancels, 1);
});

test("row steer puts the chosen prompt first in paused and waiting queues", () => {
  for (const paused of [true, false]) {
    for (const selectedIndex of [0, 2]) {
      const w = world();
      const target = makeTarget("chat");
      w.startPromptQueue(["first", "second", "third"], target, true);
      const run = w.run();
      run.paused = paused;
      const before = [...run.items];
      const selected = before[selectedIndex];
      assert.equal(w.steerPromptQueueItem(selected.id), true);
      assert.deepEqual(run.items, [
        selected,
        ...before.filter((i) => i !== selected),
      ]);
      assert.equal(run.index, 0);
      assert.equal(run.paused, false);
      assert.equal(target.cancels, 1);
    }
  }
});

test("row steer handles a sole pending prompt without dropping or duplicating it", () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["only prompt"], target);
  const run = w.run();
  const selected = run.items[0];
  assert.equal(w.steerPromptQueueItem(selected.id), true);
  assert.deepEqual(run.items, [selected]);
  assert.equal(run.index, 0);
  assert.equal(run.paused, false);
});

test("row steer rejects stale, dispatched, unavailable and active research prompts", () => {
  const w = world();
  const target = makeTarget("chat");
  w.startPromptQueue(["active", "pending"], target);
  const run = w.run();
  run.items[0].dispatched = true;
  run.items[0].accepted = true;
  const before = [...run.items];
  assert.equal(w.steerPromptQueueItem("missing"), false);
  assert.equal(w.steerPromptQueueItem(run.items[0].id), false);
  target.researchStarted = () => true;
  assert.equal(w.steerPromptQueueItem(run.items[1].id), false);
  target.researchStarted = () => false;
  target.getRunningThreadIds = () => [];
  target.getDocumentThreadId = () => null;
  assert.equal(w.steerPromptQueueItem(run.items[1].id), false);
  assert.deepEqual(run.items, before);
  assert.equal(target.cancels, 0);
  assert.deepEqual(w.scopedCancels, []);
});

test("row steer invalidates an in-flight document probe and waits for model loading", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["first", "second", "third"], target);
  const run = w.run();
  const selected = run.items[2];
  let resolve!: (value: boolean) => void;
  w.setIndexing(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const staleDispatch = w.dispatchQueuedPrompt(run, run.items[0]);
  w.setModelLoading(true);
  assert.equal(w.steerPromptQueueItem(selected.id), true);
  resolve(false);
  await staleDispatch;
  assert.deepEqual(w.appended, []);
  w.setIndexing(async () => false);
  await w.dispatchQueuedPrompt(run, selected);
  assert.deepEqual(w.appended, []);
  assert.equal(selected.dispatched, false);
  w.setModelLoading(false);
  await w.dispatchQueuedPrompt(run, selected);
  assert.equal(w.isPromptQueueRunReadyToDispatch(run), false);
  assert.deepEqual(w.appended, ["third"]);
  assert.deepEqual(
    run.items.map((item) => item.prompt),
    ["third", "first", "second"],
  );
});

test("a new steering queue waits for cancellation and rejects an unidentified target", async () => {
  const w = world();
  const target = makeTarget("chat");
  w.startPromptQueue(["urgent"], target, true, "steer");
  assert.equal(w.run().index, 0);
  assert.equal(target.cancels, 1);
  await w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  assert.deepEqual(w.appended, []);
  assert.throws(
    () => w.startPromptQueue(["wrong chat"], makeTarget(""), true, "steer"),
    /no longer available/,
  );
  assert.equal(w.runs.size, 1);
  assert.deepEqual(w.scopedCancels, [["chat"]]);
});

const factoryJs = composerCallbackJs("startHydratedPromptQueue");
const targetFactoryJs = composerCallbackJs("createPromptQueueTarget");

test("queued files use resolved model capabilities before append", () => {
  assert.match(
    targetFactoryJs,
    /const resolvedRunSettings = deferModelResolution[\s\S]*?resolveDeferredQueuedModelSettings\([\s\S]*?useChatRuntimeStore\.getState\(\)[\s\S]*?pythonToolRunsInStudio\([\s\S]*?prepareQueuedPromptFiles\([\s\S]*?withAttachmentOriginal\([\s\S]*?keepQueuedFilesForPython[\s\S]*?queuedPromptMessage\(readyPrompt\)/,
  );
});

type Sender = {
  append: (prompt: object, automatic: boolean, onAccepted: () => void) => Promise<void>;
  recapture?: () => Promise<Sender>;
};

function targetFactory<T = Sender>(deps: object): () => Promise<T> {
  return createCallback(targetFactoryJs, deps);
}

function queueTargetDeps(settings: object, append: (message: { attachments: object[] }) => void = () => {}) {
  const item = { id: "chat", remoteId: "chat" };
  const thread = { getState: () => ({ messages: [] }), append };
  const threads = {
    getItemById: () => ({ getState: () => item, initialize: async () => item }),
    getById: () => thread,
  };
  return {
    aui: {
      threads: () => ({ __internal_getAssistantRuntime: () => ({ threads }) }),
      threadListItem: () => ({ getState: () => item }),
    },
    detached: false,
    referenceThreadId: "chat",
    chatHistoryClearBoundary: { capture: () => 0 },
    promptQueueTargetMountedRef: { current: true },
    useChatRuntimeStore: { getState: () => ({ ...settings, hydratePersistedSettings: async () => undefined }) },
    compactIds: (ids: unknown[]) => [...new Set(ids.filter(Boolean))],
    withChatMaxTokens: (chat: unknown) => chat,
    snapshotQueuedChatRunSettings: () => settings,
    chatOwnedSamplingKeys: () => [],
    withChatOwnedSettings: (state: unknown) => state,
    persistChatModelSelection: { intent: () => 1 },
    parseExternalModelId,
    registerQueuedChatRunSettings: () => 1,
    addQueuedChatRunSettingsThreadIds: () => undefined,
    discardQueuedChatRunSettings: () => undefined,
    syncPromptQueueUI: () => undefined,
    isPromptQueueTakenOver: () => false,
    getAuthSessionEpoch: () => 0,
  };
}

for (const researched of [true, false]) {
  test(`a file queued during Deep research ${researched ? "is" : "is not"} kept for Python ${researched ? "after the run" : "while it is still to run"}`, async () => {
    const settings: Record<string, unknown> = {
      params: { checkpoint: "local" }, supportsTools: true, deepResearchEnabled: true,
      codeToolsEnabled: false, pillsUnderResearch: { codeToolsEnabled: true },
      draftMemoryOff: [],
    };
    const kept: boolean[] = [];
    let registered: Record<string, unknown> = {};
    const deps = {
      ...queueTargetDeps(settings),
      useResearchRunStore: { getState: () => ({ claimedThreadIds: { chat: researched } }) },
      registerQueuedChatRunSettings: (_ids: unknown, run: Record<string, unknown>) => {
        registered = run;
        return 1;
      },
      withDeepResearchSpent: (run: typeof settings) =>
        ({ ...run, ...(run.pillsUnderResearch as object), deepResearchEnabled: false, pillsUnderResearch: null }),
      pythonToolRunsInStudio: (run: typeof settings) => run.codeToolsEnabled === true,
      prepareQueuedPromptFiles: async (prompt: object, prepare: (file: unknown, attachment: unknown) => unknown) => {
        prepare({}, {});
        return prompt;
      },
      withAttachmentOriginal: (...args: unknown[]) => void kept.push(args[4] as boolean),
      lacksPythonCopy: () => false,
      queuedPromptMessage: (prompt: unknown) => prompt,
    };
    const create = targetFactory(deps);
    await (await create()).append({ prompt: "read it" }, false, () => undefined);
    assert.deepEqual(kept, [researched]);
    assert.deepEqual([registered.codeToolsEnabled, registered.deepResearchEnabled], [researched, !researched]);
  });
}

function mountCapture(captures: Map<string, unknown>, composerIdentity: string, createPromptQueueTarget: unknown): () => void {
  const deps = { promptQueueCaptures: captures, composerIdentity, createPromptQueueTarget };
  return createCallback<() => () => void>(composerEffectJs("promptQueueCaptures.set("), deps)();
}

for (const upload of ["fails", "works", "waits for Tools", "scan without Tools", "MCP turned off"] as const) {
  test(`a queued attachment waits for the right tools: ${upload}`, async () => {
    const photo = upload === "MCP turned off";
    const name = photo ? "photo.png" : upload === "scan without Tools" ? "scan.pdf" : "data.zip";
    let tools = upload === "fails" || upload === "works";
    const notes: string[] = [];
    const captures = new Map<string, () => Promise<Sender>>();
    const settings = { params: { checkpoint: "local" }, draftMemoryOff: [] };
    const sent: { attachments: object[] }[] = [];
    const original = { sha256: "ab".repeat(32), sizeBytes: 3 };
    const originals = loadWithStubs<typeof import("../src/features/chat/attachment-originals.ts")>(
      new URL("../src/features/chat/attachment-originals.ts", import.meta.url),
      {
        "@/lib/audio-utils": {},
        "@/lib/base64-bytes": {},
        "./api/chat-api": { uploadChatAttachmentOriginal: async () => upload === "fails" ? Promise.reject(new Error("upload")) : original },
        "./utils/project-files": { projectPlaceOf: () => undefined },
      },
    );
    const sandbox = loadWithStubs<typeof import("../src/features/chat/sandbox-attachments.ts")>(
      new URL("../src/features/chat/sandbox-attachments.ts", import.meta.url),
      { "./attachment-originals": originals, "./open-document-accept": {}, "./text-attachment-accept": {}, "./utils/document-annotations": {}, "./utils/project-files": {} },
    );
    const deps = {
      ...queuedAttachments,
      ...queueTargetDeps(settings, (message) => sent.push(message)),
      pythonToolRunsInStudio: () => tools,
      toast: { error: (note: string) => notes.push(note) },
      withAttachmentOriginal: originals.withAttachmentOriginal,
      isMcpToolOnly,
      mcpToolOnlyEnabled: async () => tools,
      lacksPythonCopy: sandbox.lacksPythonCopy,
      promptQueueCaptures: captures,
    };
    const create = targetFactory(deps);
    const prompt = {
      prompt: "What is in it?",
      attachments: [photo
        ? { type: "image", name, mcpToolOnly: true, content: [{ type: "image", image: "data:image/png;base64,AA==", mcpToolOnly: true }] }
        : { type: "document", name, content: [{ type: "text", text: sandbox.toolOnlyPlaceholder(name) }] }],
      attachmentFiles: [new File(["data"], name)],
    };
    let accepted = false;
    let sender = await create();
    if (!tools) {
      deps.promptQueueTargetMountedRef.current = false;
      const reopened = { ...deps, promptQueueTargetMountedRef: { current: true } };
      const captureAgain = targetFactory(reopened);
      const leave = mountCapture(captures, "chat", create);
      leave();
      const reason = photo ? /MCP image settings/ : /Turn on Tools/;
      await assert.rejects(sender.append(prompt, false, () => (accepted = true)), reason);
      assert.match(notes[0], reason);
      assert.deepEqual([accepted, sent.length, prompt.attachmentFiles.length], [false, 0, 1]);
      assert.equal(await sender.recapture!(), null);
      mountCapture(captures, "chat", captureAgain);
      leave();
      tools = true;
      sender = await sender.recapture!();
    }
    const appending = sender.append(prompt, false, () => (accepted = true));
    if (upload === "fails") {
      await assert.rejects(appending, /Could not upload data\.zip/);
      assert.equal(prompt.attachmentFiles.length, 1, "the next try uploads it again");
    } else {
      await appending;
      assert.deepEqual(sent[0].attachments, photo ? prompt.attachments : [{ ...prompt.attachments[0], original }]);
    }
    assert.deepEqual([accepted, sent.length], upload === "fails" ? [false, 0] : [true, 1]);
  });
}

async function targetForSelection(
  checkpoint: string,
  modelLoading: boolean,
  incoming: string | null,
  selectionSuperseded = false,
) {
  let settings!: ReturnType<typeof snapshotQueuedChatRunSettings>;
  const runtime = {
    params: { checkpoint, temperature: 0.4 },
    activeGgufVariant: "old-Q4.gguf",
    loadingModelPick: incoming ? { id: incoming, selectionSuperseded } : null,
    modelLoading,
    permissionMode: "ask",
    toolsEnabled: true,
    ragEnabled: false,
    incognito: false,
    draftMemoryOff: [],
    hydratePersistedSettings: async () => undefined,
  };
  const deps = {
    awaitsUserAnswer,
    aui: {
      threads: () => ({}),
      threadListItem: () => ({ getState: () => ({ id: "chat", remoteId: "chat" }) }),
    },
    detached: false,
    referenceThreadId: "chat",
    chatHistoryClearBoundary: { capture: () => 0 },
    promptQueueTargetMountedRef: { current: true },
    indexingActiveRef: { current: false },
    useChatRuntimeStore: { getState: () => runtime },
    compactIds: (ids: unknown[]) => [...new Set(ids.filter(Boolean))],
    withChatMaxTokens: (chat: unknown) => chat,
    snapshotQueuedChatRunSettings: (...args: Parameters<typeof snapshotQueuedChatRunSettings>) => {
      settings = snapshotQueuedChatRunSettings(...args);
      return settings;
    },
    chatOwnedSamplingKeys: () => [],
    withChatOwnedSettings: (state: unknown) => state,
    persistChatModelSelection: { intent: () => 1, supersededBy: () => null },
    parseExternalModelId,
    pythonToolRunsInStudio: () => false,
    prepareQueuedPromptFiles: async (prompt: unknown) => prompt,
    resolveDeferredQueuedModelSettings,
    withAttachmentOriginal: async (_pending: unknown, complete: unknown) => complete,
    getAuthSessionEpoch: () => 0,
    hasPreStreamRunReservation: () => false,
  };
  const create = targetFactory<Target>(deps);
  return {
    target: Object.assign(makeTarget("chat", false), await create()),
    settings,
  };
}

function hydratedFactory(
  w: ReturnType<typeof world>,
  target: Target,
  hydrate: () => Promise<Target | null> = () => Promise.resolve(target),
  cancelAudioUpload = () => undefined,
) {
  const pending = new Map();
  const deps = {
    referenceThreadId: "chat",
    promptQueueStartPendingRef: { current: pending },
    pendingQueueStartIsStale: () => false,
    useChatRuntimeStore: {
      getState: () => ({
        modelLoading: true,
        queuedSettingsEpoch: 0,
        incognito: false,
      }),
    },
    localPromptQueueModelBoundary,
    shouldAbortPendingQueueForModelBoundary,
    shouldAbortPendingQueueForSettingsChange,
    createPromptQueueTarget: hydrate,
    cancelAudioUpload,
    startPromptQueue: w.startPromptQueue,
    toast: { error: (message: string) => assert.fail(message) },
  };
  return createCallback(factoryJs, deps) as (
    prompts: string[],
    wait: boolean,
    onStarted?: () => void,
    onAborted?: () => void,
    capturedAt?: {
      localModelBoundaryGeneration: number;
      queuedSettingsEpoch: number;
      temporary: boolean;
    },
    behavior?: "queue" | "steer",
  ) => boolean;
}

test("an accepted hydrated queue cancels the composer audio upload", async () => {
  const w = world();
  const target = makeTarget("chat");
  let cancellations = 0;
  const accept = hydratedFactory(
    w,
    target,
    () => Promise.resolve(target),
    () => {
      cancellations += 1;
    },
  );
  assert.equal(accept(["queued draft"], true), true);
  await Promise.resolve();
  assert.equal(cancellations, 1);
});

test("an aborted hydrated queue leaves the composer audio upload active", async () => {
  const w = world();
  let cancellations = 0;
  let aborted = 0;
  const accept = hydratedFactory(
    w,
    makeTarget("chat"),
    () => Promise.resolve(null),
    () => {
      cancellations += 1;
    },
  );
  assert.equal(
    accept(
      ["queued draft"],
      true,
      undefined,
      () => {
        aborted += 1;
      },
    ),
    true,
  );
  await Promise.resolve();
  assert.equal(aborted, 1);
  assert.equal(cancellations, 0);
});

for (const firstBehavior of ["queue", "steer"] as const) {
  for (const latestBehavior of ["queue", "steer"] as const) {
    for (const latestWait of [true, false]) {
      test(`pending follow-up intent: ${firstBehavior} to ${latestBehavior}, wait=${latestWait}`, async () => {
        const w = world();
        const target = makeTarget("chat");
        const resolves: ((target: Target) => void)[] = [];
        const accept = hydratedFactory(
          w,
          target,
          () => new Promise((resolve) => resolves.push(resolve)),
        );
        let cleared = 0;
        const onStarted = () => {
          cleared++;
        };
        accept(
          ["same draft"],
          true,
          onStarted,
          undefined,
          undefined,
          firstBehavior,
        );
        accept(
          ["same draft"],
          latestWait,
          onStarted,
          undefined,
          undefined,
          latestBehavior,
        );
        for (const resolve of resolves) resolve(target);
        await new Promise<void>((resolve) => setImmediate(resolve));
        assert.deepEqual(
          w.run().items.map((item) => item.prompt),
          ["same draft"],
        );
        assert.equal(resolves.length, 1, "hydrate the same pending draft only once");
        assert.equal(cleared, 1);
        assert.equal(target.cancels, Number(latestBehavior === "steer"));
        if (latestBehavior === "queue") {
          assert.equal(w.run().index, latestWait ? -1 : 0);
        }
      });
    }
  }
}

test("pending follow-up intent preserves distinct drafts and later repeat submissions", async () => {
  const w = world();
  const target = makeTarget("chat");
  const accept = hydratedFactory(w, target);
  let cleared = 0;
  const onStarted = () => {
    cleared++;
  };
  accept(["first draft"], true, onStarted);
  accept(["second draft"], true, onStarted);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(accept(["first draft"], true, onStarted), true);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(
    w.run().items.map((item) => item.prompt),
    ["first draft", "second draft", "first draft"],
  );
  assert.equal(cleared, 3);
});

test("three follow-ups are accepted and reorderable during loading, then dispatch in order after the first response", async () => {
  const w = world();
  w.setModelLoading(true);
  const target = makeTarget("chat");
  const accept = hydratedFactory(w, target);
  const cleared: string[] = [];
  for (const text of ["second", "third", "fourth"]) {
    assert.equal(
      accept([text], true, () => cleared.push(text)),
      true,
    );
  }
  await Promise.resolve();
  assert.deepEqual(
    cleared,
    ["second", "third", "fourth"],
    "the composer clears each accepted prompt so another can be entered",
  );
  const run = w.run();
  assert.deepEqual(
    run.items.map((i) => i.prompt),
    cleared,
  );
  assert.ok(run.items.every((i) => !i.dispatched));
  assert.equal(run.index, -1);
  run.items = reorderPromptQueueItems(run.items, 2, 0)!;
  assert.deepEqual(
    run.items.map((i) => i.prompt),
    ["fourth", "second", "third"],
  );
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, []);
  assert.equal(w.dispatchRetries(), 1);
  w.setModelLoading(false);
  w.handlePromptQueueRunState(run, {});
  assert.equal(
    run.index,
    -1,
    "finishing the model load must not skip the first response",
  );
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  assert.equal(run.index, 0);
  for (const text of ["fourth", "second", "third"]) {
    const item: Item = run.items[run.index];
    assert.equal(item.prompt, text);
    await w.dispatchQueuedPrompt(run, item);
    target.running = true;
    w.handlePromptQueueRunState(run, {});
    target.running = false;
    w.handlePromptQueueRunState(run, {});
  }
  assert.deepEqual(w.appended, ["fourth", "second", "third"]);
  assert.equal(w.runs.size, 0);
});

test("model preparation keeps a follow-up draft until the final switch boundary", async () => {
  const w = world();
  const target = makeTarget("chat");
  const lease = chatModelLifecycleGate.tryAcquire("preparing");
  assert.notEqual(lease, null);
  try {
    const accept = hydratedFactory(w, target);
    let cleared = false;
    accept(["keep this draft"], true, () => {
      cleared = true;
    });
    await Promise.resolve();
    assert.equal(
      cleared,
      false,
      "preflight must not clear a draft into a queue the switch will delete",
    );
    assert.equal(w.runs.size, 0);
    localPromptQueueModelBoundary.advance();
    localPromptQueueModelBoundary.advance();
    chatModelLifecycleGate.markLoading(lease!);
    await new Promise<void>((resolve) => setImmediate(resolve));
    accept(["keep this draft"], true, () => {
      cleared = true;
    });
    await Promise.resolve();
    assert.equal(cleared, true);
    assert.deepEqual(
      w.run().items.map((item) => item.prompt),
      ["keep this draft"],
    );
  } finally {
    chatModelLifecycleGate.release(lease!);
  }
});

test("a failed initial load pauses accepted follow-ups for recovery", async () => {
  for (const waitForInitial of [true, false]) {
    const w = world();
    const target = makeTarget("chat", false);
    w.startPromptQueue(
      ["recover first", "recover second"],
      target,
      waitForInitial,
    );
    const run = w.run();
    const ids = run.items.map((item) => item.id);
    w.handlePromptQueueRunFailed("chat");
    assert.equal(w.runs.size, 1, "accepted prompts must survive a failed load");
    assert.equal(run.paused, true);
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), false);
    assert.deepEqual(
      run.items.map((item) => item.id),
      ids,
    );
    w.handlePromptQueueRunFailed("chat");
    assert.deepEqual(
      run.items.map((item) => item.id),
      ids,
    );
    w.resumePromptQueueRun(["chat"]);
    assert.equal(run.index, 0);
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.deepEqual(w.appended, ["recover first"]);
  }
});

test("a failed manual load cannot send queued local prompts on the rollback model", async () => {
  const w = world();
  const local = makeTarget("chat", false);
  const external = makeTarget("external", false);
  external.usesLocalModel = false;
  w.startPromptQueue(["wait for chosen model"], local);
  w.startPromptQueue(["external still works"], external);
  const run = w.run();
  w.handlePromptQueueRunFailed(undefined, true);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(
    w.appended,
    [],
    "rollback must not silently change the queued model",
  );
  const sibling = [...w.runs.values()][1];
  await w.dispatchQueuedPrompt(sibling, sibling.items[0]);
  assert.deepEqual(w.appended, ["external still works"]);
  w.resumePromptQueueRun(["chat"]);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, [
    "external still works",
    "wait for chosen model",
  ]);
});

test("a mixed queue finishes its external response before blocking the local follow-up", async () => {
  const w = world();
  const external = makeTarget("chat", false);
  external.usesLocalModel = false;
  const local = makeTarget("chat", false);
  w.startPromptQueue(["external response"], external);
  w.startPromptQueue(["local follow-up"], local);
  const run = w.run();
  await w.dispatchQueuedPrompt(run, run.items[0]);
  external.running = true;
  w.handlePromptQueueRunState(run, {});
  w.handlePromptQueueRunFailed(undefined, true);
  assert.equal(external.cancels, 0);
  assert.equal(external.permanentCancels, 0);
  external.running = false;
  w.handlePromptQueueRunState(run, {});
  assert.equal(run.index, 1);
  assert.equal(w.isPromptQueueRunReadyToDispatch(run), false);
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, ["external response"]);
  w.resumePromptQueueRun(["chat"]);
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, ["external response", "local follow-up"]);
});

test("resuming a blocked local follow-up preserves the pending external document check", async () => {
  const w = world();
  const external = makeTarget("chat", false);
  external.usesLocalModel = false;
  w.startPromptQueue(["external response"], external);
  w.startPromptQueue(["local follow-up"], makeTarget("chat", false));
  const run = w.run();
  let resolve!: (indexing: boolean) => void;
  w.setIndexing(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const pending = w.dispatchQueuedPrompt(run, run.items[0]);
  w.handlePromptQueueRunFailed(undefined, true);
  w.resumePromptQueueRun(["chat"]);
  w.resumePromptQueueRun(["chat"]);
  resolve(false);
  await pending;
  assert.deepEqual(w.appended, ["external response"]);
  external.running = true;
  w.handlePromptQueueRunState(run, {});
  external.running = false;
  w.handlePromptQueueRunState(run, {});
  w.setIndexing(async () => false);
  await w.dispatchQueuedPrompt(run, run.items[1]);
  assert.deepEqual(w.appended, ["external response", "local follow-up"]);
});

test("load failure invalidates a local document probe without duplicate dispatch on resume", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["pending"], target);
  const run = w.run();
  let resolve!: (indexing: boolean) => void;
  w.setIndexing(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const pending = w.dispatchQueuedPrompt(run, run.items[0]);
  w.handlePromptQueueRunFailed(undefined, true);
  w.resumePromptQueueRun(["chat"]);
  w.setIndexing(async () => false);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  resolve(false);
  await pending;
  assert.deepEqual(w.appended, ["pending"]);
});

test("steering during loading leaves the queued prompt pending until loading finishes", async () => {
  const w = world();
  w.setModelLoading(true);
  const target = makeTarget("chat", false);
  w.startPromptQueue(["steer next"], target, false, "steer");
  const run = w.run();
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, []);
  assert.equal(run.items[0].dispatched, false);
  w.setModelLoading(false);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, ["steer next"]);
});

for (const phase of ["legacy", "preparing", "loading", "unloading"] as const) {
  for (const local of [true, false]) {
    for (const boundaryChanges of [0, 1, 2]) {
      test(`hydration: ${phase}, local=${local}, boundaries=${boundaryChanges}`, async () => {
        const w = world();
        const target = makeTarget("chat");
        target.usesLocalModel = local;
        const lease = chatModelLifecycleGate.tryAcquire(
          phase === "legacy" ? undefined : phase,
        )!;
        let resolve!: (target: Target) => void;
        try {
          const accept = hydratedFactory(
            w,
            target,
            () =>
              new Promise((r) => {
                resolve = r;
              }),
          );
          let started = 0;
          let aborted = 0;
          accept(
            ["saved follow-up"],
            true,
            () => {
              started++;
            },
            () => {
              aborted++;
            },
          );
          accept(
            ["saved follow-up"],
            true,
            () => {
              started++;
            },
            () => {
              aborted++;
            },
          );
          for (let n = 0; n < boundaryChanges; n++)
            localPromptQueueModelBoundary.advance();
          resolve(target);
          await new Promise<void>((r) => setImmediate(r));
          const accepted =
            !local || (phase === "loading" && boundaryChanges === 0);
          assert.equal(started, Number(accepted));
          assert.equal(aborted, Number(!accepted));
          assert.equal(w.runs.size, Number(accepted));
        } finally {
          chatModelLifecycleGate.release(lease);
        }
      });
    }
  }
}

test("an external queue still dispatches while the local model loads", async () => {
  const w = world();
  w.setModelLoading(true);
  const target = makeTarget("external", false);
  target.usesLocalModel = false;
  w.startPromptQueue(["external prompt"], target);
  await w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  assert.deepEqual(w.appended, ["external prompt"]);
  assert.equal(w.dispatchRetries(), 0);
});

test("a real model boundary still rejects a pending factory and preserves its draft", async () => {
  const w = world();
  const target = makeTarget("chat");
  let resolve!: (target: Target) => void;
  const accept = hydratedFactory(
    w,
    target,
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  let cleared = false;
  let aborted = false;
  accept(
    ["old model"],
    true,
    () => {
      cleared = true;
    },
    () => {
      aborted = true;
    },
  );
  localPromptQueueModelBoundary.advance();
  resolve(target);
  await Promise.resolve();
  assert.equal(cleared, false);
  assert.equal(aborted, true);
  assert.equal(w.runs.size, 0);
});

test("loading defers model resolution while retaining queued sampling and permission preferences", () => {
  const state = {
    params: { checkpoint: "outgoing-model", temperature: 0.4 },
    activeGgufVariant: "old-Q4.gguf",
    permissionMode: "ask",
    toolsEnabled: true,
  };
  const typed = state as unknown as Parameters<
    typeof snapshotQueuedChatRunSettings
  >[0];
  const loading = snapshotQueuedChatRunSettings(typed, {
    deferModelResolution: true,
  });
  assert.equal(loading.params.checkpoint, "");
  assert.equal(loading.activeGgufVariant, null);
  assert.equal(loading.params.temperature, 0.4);
  assert.equal(loading.permissionMode, "ask");
  assert.equal(loading.toolsEnabled, true);
  assert.equal(state.params.checkpoint, "outgoing-model");
  const ready = snapshotQueuedChatRunSettings(typed);
  assert.equal(ready.params.checkpoint, "outgoing-model");
  assert.equal(ready.activeGgufVariant, "old-Q4.gguf");
});

test("deferred model settings take only the resolved model capability", () => {
  const captured = snapshotQueuedChatRunSettings(
    {
      params: { checkpoint: "outgoing-model", temperature: 0.4 },
      supportsTools: false,
      codeToolsEnabled: true,
      permissionMode: "ask",
    } as unknown as Parameters<typeof snapshotQueuedChatRunSettings>[0],
    { deferModelResolution: true },
  );
  const supported = resolveDeferredQueuedModelSettings(captured, {
    params: { ...captured.params, checkpoint: "incoming-tools-model" },
    supportsTools: true,
  });
  const unsupported = resolveDeferredQueuedModelSettings(captured, {
    params: { ...captured.params, checkpoint: "incoming-plain-model" },
    supportsTools: false,
  });
  assert.equal(supported.params.checkpoint, "incoming-tools-model");
  assert.equal(supported.supportsTools, true);
  assert.equal(unsupported.params.checkpoint, "incoming-plain-model");
  assert.equal(unsupported.supportsTools, false);
  assert.equal(supported.codeToolsEnabled, true);
  assert.equal(captured.params.checkpoint, "");
});

for (const behavior of ["queue", "steer"] as const) {
  for (const failed of [false, true]) {
    test(`external-to-local switch waits for the incoming model: ${behavior}, failed=${failed}`, async () => {
      const w = world();
      w.setModelLoading(true);
      const { target, settings } = await targetForSelection(
        "external::provider::hosted-model", true, "incoming-local",
      );
      w.startPromptQueue(["wait for the selected model"], target, false, behavior);
      const run = w.run();
      await w.dispatchQueuedPrompt(run, run.items[0]);
      assert.deepEqual(w.appended, [], "never send to the outgoing hosted provider");
      assert.equal(target.usesLocalModel, true);
      assert.equal(settings.params.checkpoint, "");
      assert.equal(settings.activeGgufVariant, null);
      assert.equal(settings.params.temperature, 0.4);
      assert.equal(settings.permissionMode, "ask");
      assert.equal(settings.toolsEnabled, true);
      if (failed) {
        w.handlePromptQueueRunFailed(undefined, true);
        w.setModelLoading(false);
        await w.dispatchQueuedPrompt(run, run.items[0]);
        assert.equal(w.isPromptQueueRunReadyToDispatch(run), false);
        assert.deepEqual(w.appended, []);
        assert.equal(run.items[0].prompt, "wait for the selected model");
      } else {
        w.setModelLoading(false);
        await w.dispatchQueuedPrompt(run, run.items[0]);
        assert.deepEqual(w.appended, ["wait for the selected model"]);
      }
    });
  }
}

test("an external-to-local preparation keeps the follow-up in the composer", async () => {
  const lease = chatModelLifecycleGate.tryAcquire("preparing")!;
  try {
    const w = world();
    const { target } = await targetForSelection(
      "external::provider::hosted-model", true, "incoming-local",
    );
    let cleared = false;
    hydratedFactory(w, target)(["keep this draft"], false, () => { cleared = true; });
    await Promise.resolve();
    assert.equal(cleared, false);
    assert.equal(w.runs.size, 0);
  } finally {
    chatModelLifecycleGate.release(lease);
  }
});

test("external queues retain their provider across unrelated local loading and failure", async () => {
  const outgoing = "external::provider::hosted-model";
  const before = await targetForSelection(outgoing, false, null);
  const unrelated = await targetForSelection(outgoing, true, null);
  const stalePick = await targetForSelection(outgoing, false, "old-local-pick");
  const incoming = await targetForSelection(outgoing, true, "incoming-local");
  assert.equal(incoming.target.usesLocalModel, true);
  for (const { target, settings } of [before, unrelated, stalePick]) {
    assert.equal(target.usesLocalModel, false);
    assert.equal(settings.params.checkpoint, outgoing);
    const w = world();
    w.setModelLoading(true);
    w.startPromptQueue(["hosted follow-up"], target);
    w.handlePromptQueueRunFailed(undefined, true);
    const run = w.run();
    assert.equal(run.paused, false);
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.deepEqual(w.appended, ["hosted follow-up"]);
  }
});

for (const checkpoint of ["outgoing-local", ""]) {
  test(`local loading still defers model resolution: checkpoint=${checkpoint || "empty"}`, async () => {
    for (const pick of ["incoming-local", null]) {
      const { target, settings } = await targetForSelection(
        checkpoint,
        true,
        pick,
      );
      assert.equal(target.usesLocalModel, true);
      assert.equal(settings.params.checkpoint, "");
      assert.equal(settings.activeGgufVariant, null);
    }
    const ready = await targetForSelection(checkpoint, false, null);
    assert.equal(ready.settings.params.checkpoint, checkpoint);
    assert.equal(ready.settings.activeGgufVariant, "old-Q4.gguf");
  });
}

test("a model load starting during the document probe defers the pending append", async () => {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(["wait for model"], target);
  let resolve!: (value: boolean) => void;
  w.setIndexing(
    () =>
      new Promise((r) => {
        resolve = r;
      }),
  );
  const pending = w.dispatchQueuedPrompt(w.run(), w.run().items[0]);
  w.setModelLoading(true);
  resolve(false);
  await pending;
  assert.deepEqual(w.appended, []);
  assert.equal(w.run().items[0].dispatched, false);
  assert.equal(w.dispatchRetries(), 1);
});

for (const behavior of ["queue", "steer"] as const) {
  test(`an explicit hosted selection during a local load retains its provider: ${behavior}`, async () => {
    const w = world();
    w.setModelLoading(true);
    const selected = "external::new-provider::selected-model";
    const { target, settings } = await targetForSelection(
      selected, true, "incoming-local", true,
    );
    assert.equal(target.usesLocalModel, false);
    assert.equal(settings.params.checkpoint, selected);
    w.startPromptQueue(["use the selected provider"], target, false, behavior);
    w.handlePromptQueueRunFailed(undefined, true);
    const run = w.run();
    await w.dispatchQueuedPrompt(run, run.items[run.index]);
    assert.deepEqual(w.appended, ["use the selected provider"]);
  });
}

for (const mode of ["composer", "queue-row"] as const) {
  test(`${mode} steer survives old-run completion before dispatch timer`, async () => {
    const w = world();
    const target = makeTarget("chat", true);
    if (mode === "composer") {
      w.startPromptQueue(["urgent steer"], target, true, "steer");
    } else {
      w.startPromptQueue(["urgent steer"], target, true);
      assert.equal(w.steerPromptQueueItem(w.run().items[0].id), true);
    }
    const run = w.run();
    const steer = run.items[0];
    assert.equal(target.cancels, 1);
    assert.equal(steer.dispatched, false);
    // Old run still alive in the store, then idle before the queued pump runs.
    w.handlePromptQueueRunState(run, { chat: true });
    target.running = false;
    w.handlePromptQueueRunState(run, {});
    assert.equal(
      w.runs.has(run.id),
      true,
      "old-run completion deleted the unsent steer from the queue",
    );
    await w.dispatchQueuedPrompt(run, steer);
    assert.deepEqual(w.appended, ["urgent steer"]);
  });
}

test("an old cancellation edge preserves the steer ahead of later queued prompts", async () => {
  const w = world();
  const target = makeTarget("chat", true);
  w.startPromptQueue(["old response", "later prompt"], target);
  const run = w.run();
  run.items[0].dispatched = true;
  run.items[0].accepted = true;
  w.startPromptQueue(["urgent steer"], target, true, "steer");
  const steer = run.items[0];
  w.handlePromptQueueRunState(run, { chat: true });
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  assert.equal(run.items[run.index], steer);
  await w.dispatchQueuedPrompt(run, steer);
  assert.deepEqual(w.appended, ["urgent steer"]);
  // Only completion of the steer itself may advance to the later prompt.
  target.running = true;
  w.handlePromptQueueRunState(run, { chat: true });
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  await w.dispatchQueuedPrompt(run, run.items[run.index]);
  assert.deepEqual(w.appended, ["urgent steer", "later prompt"]);
});

test("a normal queue waiting at index -1 still starts after the current response", async () => {
  const w = world();
  const target = makeTarget("chat", true);
  w.startPromptQueue(["next prompt"], target, true, "queue");
  const run = w.run();
  assert.equal(run.index, -1);
  target.running = false;
  w.handlePromptQueueRunState(run, {});
  assert.equal(run.index, 0);
  await w.dispatchQueuedPrompt(run, run.items[0]);
  assert.deepEqual(w.appended, ["next prompt"]);
  assert.equal(target.cancels, 0);
});

const settle = () => new Promise((resolve) => setImmediate(resolve));
const prompts = (run: Run) => run.items.map((item) => item.prompt);

function idleQueue(...queued: string[]) {
  const w = world();
  const target = makeTarget("chat", false);
  w.startPromptQueue(queued, target);
  const run = w.run();
  const drain = async () => {
    const from = w.appended.length;
    while (w.runs.has(run.id) && w.isPromptQueueRunReadyToDispatch(run)) {
      await w.dispatchQueuedPrompt(run, run.items[run.index]);
      w.handlePromptQueueRunState(run, { chat: true });
      w.handlePromptQueueRunState(run, {});
    }
    return w.appended.slice(from);
  };
  const resume = async () => {
    w.resumePromptQueueRun(["chat"]);
    await settle();
    return drain();
  };
  return { w, target, run, drain, resume, stop: () => w.pausePromptQueueRun(["chat"]) };
}

for (const [behavior, sent] of [["queue", ["new A", "new B"]], ["steer", ["new B", "new A"]]] as const) {
  test(`${behavior} after Stop goes out while older prompts stay held`, async () => {
    const { w, target, run, drain, resume, stop } = idleQueue("old A", "old B");
    stop();
    w.startPromptQueue(["new A"], target, false, behavior);
    w.startPromptQueue(["new B"], target, false, behavior);
    assert.deepEqual(await drain(), sent);
    assert.equal(w.promptQueueRunIsHeld(run), true);
    assert.deepEqual(await resume(), ["old A", "old B"]);
  });
}

test("a failed prompt pauses the rest", async () => {
  const { w, run, drain, resume } = idleQueue("fails", "next", "last");
  await w.dispatchQueuedPrompt(run, run.items[0]);
  w.handlePromptQueueRunFailed("chat");
  assert.deepEqual(await drain(), []);
  assert.deepEqual(await resume(), ["next", "last"]);
});

test("a prompt that cannot be sent is kept, paused", async (t) => {
  t.mock.method(console, "error", () => undefined);
  const { w, run, target, drain, resume } = idleQueue("first", "second");
  for (let attempt = 0; attempt < 6; attempt += 1) {
    run.items[0].dispatched = true;
    w.handleQueuedPromptAppendFailure(run, run.items[0], new Error("offline"));
  }
  assert.deepEqual([await drain(), w.errors.length, target.permanentCancels], [[], 1, 0]);
  assert.deepEqual(await resume(), ["first", "second"]);
});

test("a prompt waits for its open editor", async () => {
  const { w, run, drain } = idleQueue("draft", "after");
  const [item] = run.items;
  w.setPromptQueueItemEditDraft(item.id, "draft");
  await w.dispatchQueuedPrompt(run, item);
  assert.deepEqual(await drain(), []);
  assert.deepEqual(w.appended, []);
  item.prompt = "edited";
  w.setPromptQueueItemEditDraft(item.id, null);
  assert.deepEqual(await drain(), ["edited", "after"]);
  assert.equal(w.setPromptQueueItemEditDraft(item.id, "late"), false);
});

test("a restored queue joins held, and Resume recaptures its settings", async () => {
  const { w, run, drain, resume } = idleQueue("typed since");
  const atResume = makeTarget("chat", false);
  w.restorePromptQueue([{ prompt: "A" }, { prompt: "B" }], makeTarget("chat", false), async () => atResume);
  assert.equal(w.runs.size, 1);
  assert.deepEqual(await drain(), ["typed since"]);
  assert.deepEqual(await resume(), ["A", "B"]);
  assert.ok(run.items.slice(1).every((item) => item.target === atResume));
});

for (const recaptures of [true, false]) {
  test(`Resume after a prompt could not be sent ${recaptures ? "takes the chat's settings now if its own never can" : "keeps the settings it was queued with"}`, async () => {
    const w = world();
    const [queued, now] = [makeTarget("chat", false), makeTarget("chat", false)];
    w.startPromptQueue(["What is in it?"], queued);
    if (recaptures) Object.assign(queued, { recapture: async () => now });
    const run = w.run();
    for (let attempt = 0; attempt < 6; attempt += 1) w.handleQueuedPromptAppendFailure(run, run.items[0], new Error("refused"));
    assert.deepEqual([run.paused, w.errors], [true, ["Queue paused"]]);
    w.resumePromptQueueRun(["chat"]);
    await settle();
    assert.equal(run.items[0].target === now, recaptures);
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
  });
}

test("a queue restored on its own waits for Resume", () => {
  const w = world();
  w.restorePromptQueue([{ prompt: "A" }], makeTarget("chat", false), async () => null);
  assert.equal(w.promptQueueRunIsHeld(w.run()), true);
});

test("Clear all keeps only the prompt being answered", async () => {
  const { w, run, target } = idleQueue("answering", "second", "third");
  await w.dispatchQueuedPrompt(run, run.items[0]);
  w.clearPromptQueue(run.id);
  assert.deepEqual(prompts(run), ["answering"]);
  assert.equal(target.cancels + target.permanentCancels, 0);
  const waiting = idleQueue("first", "second");
  waiting.w.clearPromptQueue(waiting.run.id);
  assert.deepEqual([waiting.w.runs.size, waiting.w.dispatchRetries()], [0, 0]);
});

test("Send now sends one prompt and leaves the others paused", async () => {
  const { w, run, drain, resume, stop } = idleQueue("A", "B", "C");
  stop();
  w.steerPromptQueueItem(run.items[1].id);
  assert.deepEqual(await drain(), ["B"]);
  assert.deepEqual(await resume(), ["A", "C"]);
});

test("Send now on a restored prompt recaptures, and still sends if that fails", async () => {
  const w = world();
  const [atLoad, fresh] = [makeTarget("chat", false), makeTarget("chat", false)];
  const captures = [fresh, null];
  w.restorePromptQueue([{ prompt: "A" }, { prompt: "B" }], atLoad, async () => captures.shift()!);
  const run = w.run();
  for (const [index, target] of [[1, fresh], [1, atLoad]] as const) {
    const item = run.items[index];
    w.steerPromptQueueItem(item.id);
    await settle();
    assert.deepEqual([run.items[run.index], item.target], [item, target]);
    await w.dispatchQueuedPrompt(run, item);
    w.handlePromptQueueRunState(run, { chat: true });
    w.handlePromptQueueRunState(run, {});
  }
  assert.deepEqual(w.appended, ["B", "A"]);
});

async function composerWith(
  type: Attachment["type"], file: File, read: () => Promise<object[]>, text = "What is this?", sites: string[] = [],
) {
  const w = world();
  const target = makeTarget("chat");
  const pending = {
    id: "file", type, name: file.name, contentType: file.type, file,
    status: { type: "requires-action", reason: "composer-send" },
  } as PendingAttachment;
  const adapterOf = (content: () => Promise<object[]>) =>
    new draftAttachments.DraftScopedAttachmentAdapter(
      {
        accept: "*",
        add: async () => pending,
        remove: async () => undefined,
        send: async () => assert.fail("the queue uploads the file when it sends"),
        read: async () => ({ ...pending, content: await content(), status: { type: "complete" } }),
      } as never,
      () => () => true,
    );
  const draft = { text, attachments: [] as Attachment[] };
  for await (const added of adapterOf(read).add({ file })) draft.attachments = [added];
  for await (const _added of adapterOf(async () => []).add({ file })) continue;
  const notes: string[] = [];
  const readded: File[] = [];
  const start = hydratedFactory(w, target);
  const deps = {
    ...queuedAttachments,
    ...draftAttachments,
    ...typedSites,
    siteChoice: { current: { key: "chat", text, sites } },
    isPastedTextFile,
    pastedTextOf,
    aui: {
      composer: () => ({
        getState: () => ({ ...draft }),
        setText: (text: string) => (draft.text = text),
        clearAttachments: async () => void (draft.attachments = []),
        attachment: ({ id }: { id: string }) => ({
          remove: async () => void (draft.attachments = draft.attachments.filter((other) => other.id !== id)),
        }),
      }),
    },
    captureUnsent: () => {
      const before = { ...draft };
      return (text = before.text) => Object.assign(draft, before, { text });
    },
    restoreDraftFiles: (files: File[]) => readded.push(...files),
    flushResourcesSync: (run: () => void) => run(),
    clearStoredDraft: () => assert.equal(w.runs.size, 1, "the queue holds the message before its draft goes"),
    armJustSent: () => undefined,
    startHydratedPromptQueue: start,
    toast: { info: (note: string) => notes.push(note) },
    translate: enText,
  };
  const submit = createCallback<(wait: boolean, behavior: "queue" | "steer") => boolean>(
    composerCallbackJs("queueTextAttachmentsPrompt"), deps,
  );
  const queueable = createCallback<(state: { composer: typeof draft }) => boolean>(
    composerCallbackJs("attachmentsAreQueueableText"), deps,
  );
  const queues = () => queueable({ composer: draft });
  const replyEnds = () => {
    target.running = false;
    w.handlePromptQueueRunState(w.run(), {});
  };
  return { w, target, draft, notes, readded, start, submit, queues, replyEnds };
}

for (const [type, file] of [
  ["image", new File(["pixels"], "cat.jpg", { type: "image/jpeg" })],
  ["document", new File(["%PDF"], "lease.pdf", { type: "application/pdf" })],
] as const) {
  test(`${file.name} sent behind a reply leaves the composer and is sent once from its chat's queue`, async () => {
    const content = [{ type: "text", text: `read ${file.name}` }];
    const { w, draft, submit, queues, replyEnds } = await composerWith(type, file, async () => content);
    assert.equal(queues(), true, "it waits in the chat's queue, not in the composer another chat closes");
    assert.equal(submit(true, "queue"), true);
    await settle();
    assert.deepEqual(draft, { text: "", attachments: [] });
    const run = w.run();
    const [item] = run.items as unknown as { attachments: Attachment[]; attachmentFiles: File[] }[];
    assert.deepEqual([item.attachments[0].content, item.attachmentFiles], [content, [file]]);
    assert.deepEqual(w.appended, []);
    replyEnds();
    await w.dispatchQueuedPrompt(run, run.items[0]);
    w.handlePromptQueueRunState(run, { chat: true });
    w.handlePromptQueueRunState(run, {});
    assert.deepEqual([w.appended, w.runs.size], [["What is this?"], 0]);
  });
}

test("a site selected with pasted text attached is approved when the queued message runs, one in the paste is not", async () => {
  const typed = "Compare this with iana.org";
  const paste = createPastedTextFile("Times are on https://example.com/times\n");
  const { w, submit } = await composerWith("document", paste, async () => [], typed, ["iana.org", "example.com"]);
  assert.equal(submit(true, "queue"), true);
  await settle();
  const [item] = w.run().items as unknown as queuedAttachments.QueuedPrompt[];
  const message = queuedAttachments.queuedPromptMessage(item);
  assert.match(item.prompt, /example\.com/);
  assert.equal(typedSites.userTypedHost("iana.org", [message]), true);
  assert.equal(typedSites.userTypedHost("example.com", [message]), false);
  assert.deepEqual(item.submission?.pasted, [[typed.length, item.prompt.length]]);
  const edited = { ...item, prompt: `${item.prompt} more` };
  assert.equal(typedSites.userTypedHost("iana.org", [queuedAttachments.queuedPromptMessage(edited)]), false);
});

for (const incognito of [false, true]) {
  test(`sites are ${incognito ? "not offered in a temporary chat" : "offered in a saved chat"}`, () => {
    const offered = createCallback<() => string[]>(composerCallbackJs("sites"), {
      ...typedSites, incognito, composerText: "Read iana.org",
    });
    assert.deepEqual(offered(), incognito ? [] : ["iana.org"]);
  });
}

for (const [how, read] of [
  ["fails to read", async () => assert.fail("MCP settings changed")],
  ["reads as nothing", async () => []],
] as const) {
  test(`a file that ${how} for the queue goes back to the composer with its message`, async () => {
    const { w, draft, notes, start, submit, replyEnds } = await composerWith("image", new File(["pixels"], "cat.jpg"), read);
    submit(true, "queue");
    start(["And this?"], true);
    await settle();
    assert.deepEqual([draft.text, draft.attachments.length], ["What is this?", 1]);
    assert.deepEqual(notes, ["Message was not queued"]);
    const run = w.run();
    assert.deepEqual(run.items.map(({ prompt }) => prompt), ["And this?"]);
    replyEnds();
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.deepEqual([w.isPromptQueueRunReadyToDispatch(run), w.appended], [false, []], "what follows it waits for Resume");
    w.resumePromptQueueRun(["chat"]);
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
  });
}

for (const change of ["text", "another file"] as const) {
  test(`a photo still in the composer after the queue read it is attached afresh: ${change} added meanwhile`, async () => {
    const file = new File(["pixels"], "cat.jpg");
    const content = [{ type: "image", image: "data:" }];
    const { w, draft, readded, submit } = await composerWith("image", file, async () => content);
    submit(true, "queue");
    const other = { ...draft.attachments[0], id: "other", file: new File(["%PDF"], "lease.pdf") } as Attachment;
    if (change === "text") draft.text += " A tabby?";
    else draft.attachments = [...draft.attachments, other];
    await settle();
    const [item] = w.run().items as unknown as { prompt: string; attachments: Attachment[] }[];
    assert.deepEqual([item.prompt, item.attachments[0].content], ["What is this?", content]);
    assert.equal(draft.text, change === "text" ? "What is this? A tabby?" : "What is this?");
    assert.deepEqual([draft.attachments, readded], [change === "text" ? [] : [other], [file]]);
  });
}

for (const edit of ["editPromptQueueItem", "setPromptQueueItemEditDraft"] as const) {
  test(`a file that fails to read brings back the text as edited in the queue: ${edit}`, async () => {
    let fail: (error: Error) => void = () => undefined;
    const { w, draft, submit } = await composerWith(
      "image", new File(["pixels"], "cat.jpg"), () => new Promise((_resolve, reject) => (fail = reject)),
    );
    submit(true, "queue");
    await settle();
    w[edit](w.run().items[0].id, "Which breed is this?");
    fail(new Error("unreadable"));
    await settle();
    assert.deepEqual([draft.text, draft.attachments.length], ["Which breed is this?", 1]);
  });
}

test("a photo removed from the queue while it is read does not come back", async () => {
  let fail: (error: Error) => void = () => undefined;
  const { w, draft, notes, submit } = await composerWith(
    "image", new File(["pixels"], "cat.jpg"), () => new Promise((_resolve, reject) => (fail = reject)),
  );
  submit(true, "queue");
  await settle();
  w.clearPromptQueue(w.run().id);
  fail(new Error("unreadable"));
  await settle();
  assert.deepEqual([draft.text, notes, w.runs.size], ["", [], 0]);
});

for (const ending of ["finished", "stopped", "failed"] as const) {
  test(`a photo still being read and the text after it wait in the queue: reply ${ending}`, async () => {
    let read: (content: object[]) => void = () => undefined;
    const { w, start, submit, replyEnds } = await composerWith(
      "image", new File(["pixels"], "cat.jpg"), () => new Promise((resolve) => (read = resolve)),
    );
    submit(true, "queue");
    start(["And this?"], true);
    await settle();
    const run = w.run();
    assert.deepEqual(run.items.map(({ prompt }) => prompt), ["What is this?", "And this?"]);
    if (ending === "stopped") w.pausePromptQueueRun(["chat"]);
    if (ending === "failed") w.handlePromptQueueRunFailed("chat");
    replyEnds();
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.deepEqual([w.isPromptQueueRunReadyToDispatch(run), w.appended], [false, []]);
    read([{ type: "image", image: "data:" }]);
    await settle();
    assert.equal(run.paused, ending !== "finished");
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), ending === "finished");
    w.resumePromptQueueRun(["chat"]);
    assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
    await w.dispatchQueuedPrompt(run, run.items[0]);
    assert.deepEqual(w.appended, ["What is this?"]);
  });
}

test("a file that fails to read behind another queued prompt does not hold that one", async () => {
  const { w, start, submit, replyEnds } = await composerWith("image", new File(["pixels"], "cat.jpg"), async () => []);
  start(["First"], true);
  submit(true, "queue");
  start(["And this?"], true);
  await settle();
  const run = w.run();
  assert.deepEqual(run.items.map(({ prompt, held }) => [prompt, Boolean(held)]), [["First", false], ["And this?", true]]);
  replyEnds();
  assert.equal(w.isPromptQueueRunReadyToDispatch(run), true);
});

test("photos whose read a reload cut short come back to the composer in order, not as empty queued prompts", async () => {
  const [file, second] = [new File(["pixels"], "cat.jpg"), new File(["pixels"], "dog.jpg")];
  const saved = [
    { prompt: "What is this?", attachments: [{ content: [] }], attachmentFiles: [file] },
    { prompt: "And that?", attachments: [{ content: [] }], attachmentFiles: [second] },
    { prompt: "And this?", attachments: [{ content: [{ type: "image" }] }], attachmentFiles: [file] },
  ];
  const back: unknown[] = [];
  let queued: { prompt: string }[] = [];
  const deps = {
    ...queuedAttachments,
    threadListItemRemoteId: "chat",
    incognito: false,
    disableQueue: false,
    threadScopedSettingsPending: false,
    findPromptQueueRunByThreadIds: () => null,
    claimPromptQueue: async () => () => saved,
    createPromptQueueTarget: async () => makeTarget("chat"),
    captureUnsent: (unsent: unknown) => () => back.push(unsent),
    restorePromptQueue: (prompts: { prompt: string }[]) => (queued = prompts),
    dropSavedPromptQueueMarks: () => undefined,
  };
  createCallback(composerEffectJs("claimPromptQueue("), deps)();
  await settle();
  assert.deepEqual(back, [{ text: "What is this?\n\nAnd that?", attachments: [{ file }, { file: second }] }]);
  assert.deepEqual(queued.map(({ prompt }) => prompt), ["And this?"]);
});

test("a queue in a temporary or side chat is not stored", () => {
  const outputText = productionFunctions("components/assistant-ui/thread.tsx", ["saveUnsentPromptQueues"]);
  const run = (id: string, kind: object) => [
    id,
    { index: -1, items: [{ prompt: id, target: { temporary: false, detached: false, ...kind, getDocumentThreadId: () => id } }] },
  ];
  let stored: string[] = [];
  new Function("promptQueueRuns", "savePromptQueues", `${outputText}saveUnsentPromptQueues();`)(
    new Map([run("chat", {}), run("temporary", { temporary: true }), run("side", { detached: true })] as never),
    (queues: Map<string, unknown>) => (stored = [...queues.keys()]),
  );
  assert.deepEqual(stored, ["chat"]);
});

test("audio and video still wait in the composer", async () => {
  const { queues } = await composerWith("file", new File(["RIFF"], "memo.wav", { type: "audio/wav" }), async () => []);
  assert.equal(queues(), false);
});
