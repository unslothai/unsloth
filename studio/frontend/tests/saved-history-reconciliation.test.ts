// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import ts from "./helpers/typescript.mjs";

import type { ExportedMessageRepository, MessageStatus } from "@assistant-ui/react";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  beginSavedHistoryReconciliation,
  isSavedHistoryReconciliationSuperseded,
  reconcileOrdinarySavedMessagesInExport,
  reconcileOrdinarySavedMessagesInView,
  shouldReconcileOrdinaryStoredAssistant,
} = await import(
  "../src/features/chat/utils/saved-history-reconciliation.ts"
);
const { subscribeGenerationRecoveryTriggers } = await import(
  "../src/features/chat/utils/chat-generation-recovery.ts"
);

const assistantRuntime = (id: string, text: string) =>
  ({
    id,
    role: "assistant" as const,
    createdAt: new Date(0),
    content: [{ type: "text" as const, text }],
    status: { type: "complete", reason: "unknown" } as MessageStatus,
    metadata: { custom: {}, steps: [], unstable_annotations: [], unstable_data: [], unstable_state: null },
  });

const storedAssistant = (id: string, text: string) => ({
  id,
  threadId: "thread-1",
  parentId: "user-1",
  role: "assistant" as const,
  content: [{ type: "text" as const, text }],
  createdAt: 0,
});

test("ordinary saved assistant text reconciles into the open export", () => {
  const exported = {
    headId: "assistant-1",
    messages: [
      {
        parentId: "user-1",
        message: assistantRuntime("assistant-1", "Old checkpoint"),
      },
    ],
  };
  const { messages, changed } = reconcileOrdinarySavedMessagesInExport(
    exported,
    [storedAssistant("assistant-1", "New saved checkpoint")],
    { editingMessageId: null },
  );
  assert.equal(changed, true);
  const text = (messages[0].message.content as unknown as { text: string }[])[0].text;
  assert.equal(text, "New saved checkpoint");
});

for (const savedText of ["Partial reply", "Finished reply"]) {
  test(`a saved completion clears a stale interruption with text "${savedText}"`, () => {
    const runtime = assistantRuntime("assistant-1", "Partial reply");
    runtime.status = { type: "incomplete", reason: "error" };
    const exported = {
      messages: [{
        parentId: "user-1",
        message: {
          ...runtime,
          metadata: {
            ...runtime.metadata,
            custom: { incomplete: { reason: "interrupted" }, localView: true },
          },
        },
      }],
    };

    const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
      exported,
      [storedAssistant("assistant-1", savedText)],
      { editingMessageId: null },
    );

    assert.equal(changed, true);
    assert.deepEqual(messages[0].message.content, [{ type: "text", text: savedText }]);
    assert.deepEqual(messages[0].message.status, { type: "complete", reason: "unknown" });
    assert.equal(messages[0].message.metadata.custom?.incomplete, undefined);
    assert.equal(messages[0].message.metadata.custom?.localView, true);
  });
}

test("a reply another tab finished brings its time and statistics along", () => {
  const runtime = assistantRuntime("assistant-1", "Partial");
  const message = {
    ...runtime,
    metadata: { ...runtime.metadata, custom: { incomplete: { reason: "interrupted" }, localView: true } },
  };
  const reconcile = (text: string, metadata: Record<string, unknown>) =>
    reconcileOrdinarySavedMessagesInExport(
      { messages: [{ parentId: "user-1", message }] },
      [{ ...storedAssistant("assistant-1", text), metadata }],
      { editingMessageId: null },
    ).messages[0].message.metadata as { timing?: unknown; custom: Record<string, unknown> };

  const running = reconcile("Partial reply", { incomplete: { reason: "interrupted" }, serverTimings: { cache_n: 1 } });
  assert.equal(running.timing, undefined);
  assert.equal(running.custom.serverTimings, undefined);

  const timing = { streamStartTime: 1, totalStreamTime: 5180, totalChunks: 3, toolCallCount: 0 };
  const saved = { timing, serverTimings: { predicted_per_second: 9 }, stopReason: "stop", notShown: true };
  const finished = reconcile("Partial reply, finished", saved);
  assert.deepEqual(finished.timing, timing);
  assert.equal(reconcile("Partial reply", { ...saved, incomplete: { reason: "cancelled" } }).timing, undefined);
  const { notShown: _, ...statistics } = saved;
  assert.deepEqual(finished.custom, { incomplete: undefined, localView: true, ...statistics });
});

test("a saved interruption becomes visible without a new text delta", () => {
  const runtime = assistantRuntime("assistant-1", "Partial reply");
  const stored = {
    ...storedAssistant("assistant-1", "Partial reply"),
    metadata: { incomplete: { reason: "interrupted" as const } },
  };
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message: runtime }] },
    [stored],
    { editingMessageId: null },
  );

  assert.equal(changed, true);
  assert.deepEqual(messages[0].message.status, { type: "incomplete", reason: "error" });
  assert.deepEqual(messages[0].message.metadata.custom?.incomplete, stored.metadata.incomplete);
});

test("an older checkpoint cannot clear an interruption on a longer reply", () => {
  const runtime = assistantRuntime("assistant-1", "Partial reply");
  const message = {
    ...runtime,
    status: { type: "incomplete", reason: "error" } as const,
    metadata: { ...runtime.metadata, custom: { incomplete: { reason: "interrupted" } } },
  };
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message }] },
    [storedAssistant("assistant-1", "Partial")],
    { editingMessageId: null },
  );

  assert.equal(changed, false);
  assert.equal(messages[0].message, message);
});

test("a reply shortened in another window replaces the longer open reply", () => {
  const runtime = assistantRuntime("assistant-1", "Blue is a color. Violet is another.");
  let imported: ExportedMessageRepository | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => ({ headId: "assistant-1", messages: [{ parentId: "user-1", message: runtime }] }),
      import: (data: ExportedMessageRepository) => {
        imported = data;
      },
    }),
  };

  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [{ ...storedAssistant("assistant-1", "Blue is a color."), metadata: { revision: 1 } }],
    { editingMessageId: null, toThreadMessage: () => assert.fail("nothing to append") },
  );

  assert.equal(changed, true);
  const message = imported?.messages[0].message;
  assert.deepEqual(message?.content, [{ type: "text", text: "Blue is a color." }]);
  assert.equal(message?.metadata.custom.revision, 1);
});

test("a shorter checkpoint at the same edit revision keeps the longer reply", () => {
  const runtime = assistantRuntime("assistant-1", "Blue is a color. Violet is another.");
  const message = { ...runtime, metadata: { ...runtime.metadata, custom: { revision: 1 } } };
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message }] },
    [{ ...storedAssistant("assistant-1", "Blue is a color."), metadata: { revision: 1 } }],
    { editingMessageId: null },
  );

  assert.equal(changed, false);
  assert.equal(messages[0].message, message);
});

test("a restored reply still advances the other window's edit revision", () => {
  const runtime = assistantRuntime("assistant-1", "Blue is a color.");
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message: runtime }] },
    [{ ...storedAssistant("assistant-1", "Blue is a color."), metadata: { revision: 2 } }],
    { editingMessageId: null },
  );
  assert.equal(changed, true);
  assert.equal(messages[0].message.metadata.custom.revision, 2);
});

test("a saved edit drops the previous Gemini continuation replay", () => {
  const runtime = assistantRuntime("assistant-1", "Blue is a color. Violet is another.");
  const message = {
    ...runtime,
    metadata: {
      ...runtime.metadata,
      custom: {
        geminiContinuationReplay: {
          turns: [{ text: "Blue is a color.", thoughtSignature: "signature" }],
          visiblePrefix: "Blue is a color. Violet is another.",
        },
        localView: true,
      },
    },
  };
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message }] },
    [{ ...storedAssistant("assistant-1", "Blue is a color."), metadata: { revision: 1 } }],
    { editingMessageId: null },
  );
  assert.equal(changed, true);
  assert.deepEqual(messages[0].message.metadata.custom, { localView: true, revision: 1 });
});

test("a reply edited in another window takes over what that window kept of Claude's tool steps", () => {
  const step = (signature: string) => ({ toolu_1: [{ type: "thinking", signature }] });
  const runtime = assistantRuntime("assistant-1", "Blue is a color. Violet is another.");
  const message = { ...runtime, metadata: { ...runtime.metadata, custom: { claudeSteps: step("old") } } };
  for (const claudeSteps of [undefined, step("new")]) {
    const { messages } = reconcileOrdinarySavedMessagesInExport(
      { messages: [{ parentId: "user-1", message }] },
      [{ ...storedAssistant("assistant-1", "Blue is a color."), metadata: { revision: 1, claudeSteps } }],
      { editingMessageId: null },
    );
    assert.deepEqual(messages[0].message.metadata.custom.claudeSteps, claudeSteps);
  }
});

test("a read from before a local edit cannot restore the longer reply", () => {
  const runtime = assistantRuntime("assistant-1", "Blue is a color.");
  const message = { ...runtime, metadata: { ...runtime.metadata, custom: { revision: 1 } } };
  const { changed, messages } = reconcileOrdinarySavedMessagesInExport(
    { messages: [{ parentId: "user-1", message }] },
    [storedAssistant("assistant-1", "Blue is a color. Violet is another.")],
    { editingMessageId: null },
  );
  assert.equal(changed, false);
  assert.equal(messages[0].message, message);
});

test("history refresh leaves the active chat's running repository alone", () => {
  let exported = false;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      getState: () => ({ isRunning: true, messages: [] }),
      export: () => {
        exported = true;
        return {
          messages: [{
            parentId: "user-1",
            message: assistantRuntime("assistant-1", "Old reply"),
          }],
        };
      },
      import: () => assert.fail("must not import into a live repository"),
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [storedAssistant("assistant-1", "New reply")],
    { editingMessageId: null, toThreadMessage: () => assert.fail("nothing to append") },
  );
  assert.equal(changed, false);
  assert.equal(exported, false);
});

for (const runningAtRead of [true, false]) {
  test(`${runningAtRead ? "a read begun mid-run leaves" : "an idle read updates"} the finished reply status`, () => {
    let imported: { messages: { message: { status?: unknown } }[] } | undefined;
    const view = {
      threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
      thread: () => ({
        getState: () => ({ isRunning: false, messages: [] }),
        export: () => ({
          messages: [{ parentId: "user-1", message: assistantRuntime("assistant-1", "Final reply") }],
        }),
        import: (data: typeof imported) => {
          imported = data;
        },
      }),
    };
    const checkpoint = {
      ...storedAssistant("assistant-1", "Final reply"),
      metadata: { incomplete: { reason: "interrupted" as const } },
    };
    const changed = reconcileOrdinarySavedMessagesInView(view, "thread-1", [checkpoint], {
      editingMessageId: null,
      toThreadMessage: () => assert.fail("nothing to append"),
      runningAtRead,
    });
    assert.equal(changed, !runningAtRead);
    assert.deepEqual(
      imported?.messages[0].message.status,
      runningAtRead ? undefined : { type: "incomplete", reason: "error" },
    );
  });
}

test("a running assistant message is not reconciled", () => {
  const runtime = assistantRuntime("assistant-1", "Old checkpoint");
  runtime.status = { type: "running" };
  assert.equal(
    shouldReconcileOrdinaryStoredAssistant({
      stored: storedAssistant("assistant-1", "New saved checkpoint"),
      runtime,
      editingMessageId: null,
    }),
    false,
  );
});

test("the message being edited is not reconciled", () => {
  assert.equal(
    shouldReconcileOrdinaryStoredAssistant({
      stored: storedAssistant("assistant-1", "New saved checkpoint"),
      runtime: assistantRuntime("assistant-1", "Old checkpoint"),
      editingMessageId: "assistant-1",
    }),
    false,
  );
});

test("a superseded reconciliation generation is dropped", () => {
  const threadId = "thread-1";
  const first = beginSavedHistoryReconciliation(threadId);
  const second = beginSavedHistoryReconciliation(threadId);
  assert.equal(isSavedHistoryReconciliationSuperseded(threadId, first), true);
  assert.equal(isSavedHistoryReconciliationSuperseded(threadId, second), false);
});

test("history refresh leaves a chat that is still loading to the history loader", () => {
  let touched = false;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      getState: () => ({ isLoading: true, messages: [] }),
      export: () => {
        touched = true;
        return { headId: null, messages: [] };
      },
      import: () => {
        touched = true;
      },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [storedAssistant("assistant-1", "Saved reply")],
    {
      editingMessageId: null,
      toThreadMessage: (record) => assistantRuntime(record.id, "Saved reply"),
    },
  );
  assert.equal(changed, false);
  assert.equal(touched, false);
});

test("reconcileOrdinarySavedMessagesInView imports without writing storage", () => {
  let imported = false;
  const view = {
    threadListItem: () => ({
      getState: () => ({ remoteId: "thread-1" }),
    }),
    thread: () => ({
      export: () => ({
        headId: "assistant-1",
        messages: [
          {
            parentId: "user-1",
            message: assistantRuntime("assistant-1", "Old checkpoint"),
          },
        ],
      }),
      import: () => {
        imported = true;
      },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [storedAssistant("assistant-1", "New saved checkpoint")],
    { editingMessageId: null, toThreadMessage: () => assert.fail("nothing to append") },
  );
  assert.equal(changed, true);
  assert.equal(imported, true);
});

test("window focus triggers recovery when the document is visible", () => {
  const windowTarget = new EventTarget();
  const documentTarget = Object.assign(new EventTarget(), {
    visibilityState: "visible",
  });
  let recoveries = 0;
  const unsubscribe = subscribeGenerationRecoveryTriggers(
    windowTarget,
    documentTarget,
    () => {
      recoveries += 1;
    },
  );
  windowTarget.dispatchEvent(new Event("focus"));
  unsubscribe();
  assert.equal(recoveries, 1);
});

// The wake handler is the only caller; removing it leaves every other test green.
test("recoverCurrentThread reconciles ordinary saved messages", () => {
  const source = fileURLToPath(
    new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
  );
  const parsed = ts.createSourceFile(
    "runtime-provider.tsx",
    readFileSync(source, "utf8"),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  let handler: ts.Node | null = null;
  const walk = (node: ts.Node): void => {
    if (
      ts.isVariableDeclaration(node) &&
      ts.isIdentifier(node.name) &&
      node.name.text === "recoverCurrentThread"
    ) {
      handler = node;
      return;
    }
    ts.forEachChild(node, walk);
  };
  walk(parsed);
  assert.ok(handler, "recoverCurrentThread not found");
  const calls = new Set<string>();
  let reconcileGuarded = false;
  const collect = (node: ts.Node): void => {
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression)) {
      calls.add(node.expression.text);
      if (node.expression.text === "reconcileOrdinarySavedMessagesInView") {
        assert.match(node.getText(), /toThreadMessage/, "reconcile must be able to append external turns");
        for (let p = node.parent; p; p = p.parent) {
          if (ts.isIfStatement(p) && p.expression.getText() === "fromBackend") {
            reconcileGuarded = true;
          }
        }
      }
    }
    ts.forEachChild(node, collect);
  };
  collect(handler);
  for (const name of [
    "beginSavedHistoryReconciliation",
    "isSavedHistoryReconciliationSuperseded",
    "reconcileOrdinarySavedMessagesInView",
  ]) {
    assert.ok(calls.has(name), `${name} not called from recoverCurrentThread`);
  }
  assert.ok(reconcileGuarded, "reconciliation must skip legacy fallback reads");
  assert.match(
    readFileSync(source, "utf8"),
    /subscribeThreadSwitchRecovery\([\s\S]*?recoverCurrentThread,\s*\(\) => ownsVisibleThread\(\) && aui\.thread\(\)\.getState\(\)\.isLoading,/,
    "a thread switch must reconcile the view",
  );
});

const userRuntime = (id: string, text: string) =>
  ({
    id,
    role: "user" as const,
    createdAt: new Date(0),
    content: [{ type: "text" as const, text }],
    attachments: [],
    metadata: { custom: {} },
  });

const stored = (id: string, role: "user" | "assistant", parentId: string | null, createdAt: number) => ({
  id,
  threadId: "thread-1",
  parentId,
  role,
  content: [{ type: "text" as const, text: id }],
  createdAt,
});

const toRuntime = (record: { id: string; role: string }) =>
  (record.role === "user" ? userRuntime(record.id, record.id) : assistantRuntime(record.id, record.id)) as never;

const { appendExternalStoredTurns, subscribeThreadSwitchRecovery } = await import(
  "../src/features/chat/utils/saved-history-reconciliation.ts"
);

const openView = () => ({
  headId: "a1",
  messages: [
    { parentId: null, message: userRuntime("u1", "u1") },
    { parentId: "u1", message: assistantRuntime("a1", "a1") },
  ],
});

test("turns added by another client are appended and become the head", () => {
  const next = appendExternalStoredTurns(
    openView() as never,
    [stored("u1", "user", null, 1), stored("a1", "assistant", "u1", 2), stored("a2", "assistant", "u2", 4), stored("u2", "user", "a1", 3)],
    toRuntime,
  );
  assert.ok(next);
  assert.deepEqual(next.messages.map((item) => item.message.id), ["u1", "a1", "u2", "a2"]);
  assert.equal(next.messages[2].parentId, "a1");
  assert.equal(next.headId, "a2");
});

test("nothing is appended when the view already has every stored turn", () => {
  assert.equal(
    appendExternalStoredTurns(openView() as never, [stored("u1", "user", null, 1), stored("a1", "assistant", "u1", 2)], toRuntime),
    null,
  );
});

test("a running view is left alone", () => {
  const view = openView();
  (view.messages[1].message as { status: unknown }).status = { type: "running" };
  assert.equal(
    appendExternalStoredTurns(view as never, [stored("u2", "user", "a1", 3)], toRuntime),
    null,
  );
});

test("the Agent moves to a new branch, as it has no switcher", () => {
  const first = [stored("u1", "user", null, 1), stored("a1", "assistant", "u1", 2)];
  const edited = [stored("u1b", "user", null, 3), stored("a1b", "assistant", "u1b", 4)];
  const turns = [...first, ...edited];
  const next = appendExternalStoredTurns(openView() as never, turns, toRuntime, undefined, false, true);
  assert.equal(next?.headId, "a1b");
});

test("a turn on another branch is added without moving the head", () => {
  const next = appendExternalStoredTurns(
    openView() as never,
    [stored("a1b", "assistant", "u1", 3)],
    toRuntime,
  );
  assert.ok(next);
  assert.equal(next.headId, "a1");
  assert.equal(next.messages.length, 3);
});

test("the open view imports external turns on reconcile", () => {
  let imported: { headId?: string | null; messages: unknown[] } | null = null;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({ export: () => openView() as never, import: (data: { headId?: string | null; messages: unknown[] }) => { imported = data; } }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [stored("u1", "user", null, 1), stored("a1", "assistant", "u1", 2), stored("u2", "user", "a1", 3)] as never,
    { editingMessageId: null, toThreadMessage: toRuntime },
  );
  assert.equal(changed, true);
  assert.equal(imported!.headId, "u2");
});

test("an assistant reply still streaming elsewhere is added so recovery can follow it", () => {
  const streaming = {
    ...stored("a2", "assistant", "u2", 4),
    metadata: { generationRunId: "run-phone", generationStatus: "running" },
  };
  const next = appendExternalStoredTurns(
    openView() as never,
    [stored("u1", "user", null, 1), stored("a1", "assistant", "u1", 2), stored("u2", "user", "a1", 3), streaming],
    toRuntime,
  );
  assert.deepEqual(next?.messages.map((item) => item.message.id), ["u1", "a1", "u2", "a2"]);
  assert.equal(next?.headId, "a2");
});

test("an open edit is not interrupted by external turns", () => {
  let imported = false;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({ export: () => openView() as never, import: () => { imported = true; } }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [stored("u2", "user", "a1", 3)] as never,
    { editingMessageId: "u1", toThreadMessage: toRuntime },
  );
  assert.equal(changed, false);
  assert.equal(imported, false);
});

test("switching threads reconciles only the view that owns the new active thread", async () => {
  type State = { activeThreadId: string | null };
  const listeners = new Set<(state: State, prev: State) => void>();
  let state: State = { activeThreadId: "thread-1" };
  const store = {
    subscribe: (listener: (state: State, prev: State) => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  const set = (activeThreadId: string | null) => {
    const prev = state;
    state = { activeThreadId };
    for (const listener of listeners) listener(state, prev);
  };
  const recovered: string[] = [];
  let loading = false;
  const stops = ["thread-1", "thread-2"].map((own) =>
    subscribeThreadSwitchRecovery(store, (id) => id === own, () => recovered.push(own), () => loading),
  );
  set("thread-2");
  loading = true;
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(recovered, [], "the initial history load owns the read");
  loading = false;
  set(null);
  set("thread-2");
  set(null);
  set("thread-1");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(recovered, ["thread-2", "thread-1"]);
  for (const stop of stops) stop();
  set("thread-2");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(recovered, ["thread-2", "thread-1"]);
});

test("the head follows the newest saved leaf, as the history loader does", () => {
  const next = appendExternalStoredTurns(
    openView() as never,
    [
      stored("u1", "user", null, 1),
      stored("a1", "assistant", "u1", 2),
      stored("u2", "user", "a1", 3),
      stored("u2-edit", "user", "a1", 5),
      stored("a2-edit", "assistant", "u2-edit", 6),
      stored("a2-retry", "assistant", "u2", 7),
    ],
    toRuntime,
  );
  assert.equal(next?.headId, "a2-retry");
});

test("a read that raced a local delete appends nothing", () => {
  const idsAtRead = new Set(["u1", "a1", "a1-deleted"]);
  assert.equal(
    appendExternalStoredTurns(openView() as never, [stored("a1-deleted", "assistant", "u1", 3)], toRuntime, idsAtRead),
    null,
  );
  assert.ok(
    appendExternalStoredTurns(openView() as never, [stored("u2", "user", "a1", 3)], toRuntime, new Set(["u1", "a1"])),
  );
});

test("an open prompt-edit composer blocks the import", () => {
  let imported = false;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => openView() as never,
      import: () => { imported = true; },
      getState: () => ({ messages: [{ composer: { isEditing: true } }, { composer: { isEditing: false } }] }),
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(
    view,
    "thread-1",
    [stored("u2", "user", "a1", 3)] as never,
    { editingMessageId: null, toThreadMessage: toRuntime },
  );
  assert.equal(changed, false);
  assert.equal(imported, false);
});

test("confirmed remote deletion removes an open reply and re-parents surviving turns", () => {
  const initial = {
    headId: "deleted",
    messages: [
      { parentId: null, message: userRuntime("prompt", "prompt") },
      { parentId: "prompt", message: assistantRuntime("deleted", "deleted") },
      { parentId: "deleted", message: userRuntime("follow-up", "follow-up") },
      { parentId: "follow-up", message: assistantRuntime("next", "next") },
      { parentId: "next", message: userRuntime("pending", "pending") },
    ],
  };
  const server = [
    stored("prompt", "user", null, 1),
    stored("follow-up", "user", "prompt", 3),
    stored("next", "assistant", "follow-up", 4),
  ];
  let output: typeof initial | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => initial,
      import: (updated: typeof initial) => { output = updated; },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    topology: { messages: server, confirmedAtRead: new Set(["prompt", "deleted", "follow-up", "next"]) },
  });
  assert.equal(changed, true);
  assert.ok(output);
  assert.deepEqual(output.messages.map(({ message, parentId }) => [message.id, parentId]), [
    ["prompt", null],
    ["follow-up", "prompt"],
    ["next", "follow-up"],
    ["pending", "next"],
  ]);
  assert.equal(output.headId, "pending");
  const revision = (id: string) =>
    (output?.messages.find(({ message }) => message.id === id)?.message.metadata?.custom as
      | { revision?: number }
      | undefined)?.revision;
  assert.equal(revision("follow-up"), 1);
  assert.equal(revision("next"), undefined);
});

test("remote parent repair keeps the same snapshot's saved reply revision", () => {
  let open = {
    headId: "reply",
    messages: [
      { parentId: null, message: userRuntime("root", "root") },
      { parentId: "root", message: userRuntime("deleted", "deleted") },
      { parentId: "deleted", message: assistantRuntime("reply", "reply") },
    ],
  };
  const replay = {
    turns: [{ text: "reply", thoughtSignature: "signature" }],
    visiblePrefix: "reply",
  };
  const server = [
    stored("root", "user", null, 1),
    { ...stored("reply", "assistant", "root", 3), metadata: { revision: 1, geminiContinuationReplay: replay } },
  ];
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({ export: () => open as never, import: (updated: typeof open) => { open = updated; } }),
  };
  assert.equal(reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    topology: { messages: server, confirmedAtRead: new Set(["root", "deleted", "reply"]) },
  }), true);
  assert.equal(open.messages[1].parentId, "root");
  const custom = open.messages[1].message.metadata.custom as Record<string, unknown>;
  assert.equal(custom.revision, 1);
  assert.deepEqual(custom.geminiContinuationReplay, replay);
});

test("a mixed legacy thread keeps its loaded chain when nothing was deleted", () => {
  const initial = {
    headId: "a2",
    messages: [
      { parentId: null, message: userRuntime("u1", "u1") },
      { parentId: "u1", message: assistantRuntime("a1", "a1") },
      { parentId: "a1", message: userRuntime("u2", "u2") },
      { parentId: "u2", message: assistantRuntime("a2", "a2") },
    ],
  };
  const server = [
    stored("u1", "user", null, 1),
    stored("a1", "assistant", null, 2),
    stored("u2", "user", "a1", 3),
    stored("a2", "assistant", "u2", 4),
  ];
  let imported = false;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => initial,
      import: () => { imported = true; },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    topology: { messages: server, confirmedAtRead: new Set(["u1", "a1", "u2", "a2"]) },
  });
  assert.equal(changed, false);
  assert.equal(imported, false);
});

test("deleting the first prompt elsewhere keeps the turns that became roots", () => {
  const initial = {
    headId: "a1",
    messages: [
      { parentId: null, message: userRuntime("u1", "u1") },
      { parentId: "u1", message: assistantRuntime("a1", "a1") },
    ],
  };
  const server = [stored("u2", "user", null, 3), stored("a2", "assistant", "u2", 4)];
  let output: typeof initial | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => initial,
      import: (updated: typeof initial) => { output = updated; },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    idsAtRead: new Set(["u1", "a1"]),
    topology: { messages: server, confirmedAtRead: new Set(["u1", "a1"]) },
  });
  assert.equal(changed, true);
  assert.deepEqual(output?.messages.map(({ message, parentId }) => [message.id, parentId]), [
    ["u2", null],
    ["a2", "u2"],
  ]);
  assert.equal(output?.headId, "a2");
});

test("a remote delete on the viewed branch keeps that branch when sibling roots exist", () => {
  const at = <T extends object>(message: T, ms: number) => ({ ...message, createdAt: new Date(ms) });
  const initial = {
    headId: "a1",
    messages: [
      { parentId: null, message: at(userRuntime("u1", "u1"), 1) },
      { parentId: "u1", message: at(assistantRuntime("a1", "a1"), 2) },
      { parentId: null, message: at(userRuntime("u1e", "u1e"), 3) },
      { parentId: "u1e", message: at(assistantRuntime("a1e", "a1e"), 4) },
    ],
  };
  const server = [stored("u1", "user", null, 1), stored("u1e", "user", null, 3), stored("a1e", "assistant", "u1e", 4)];
  let output: typeof initial | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => initial,
      import: (updated: typeof initial) => { output = updated; },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    idsAtRead: new Set(["u1", "a1", "u1e", "a1e"]),
    topology: { messages: server, confirmedAtRead: new Set(["u1", "a1", "u1e", "a1e"]) },
  });
  assert.equal(changed, true);
  assert.equal(output?.headId, "u1");
});

test("regrowing after a remote edit and delete keeps the viewed root", () => {
  const at = <T extends object>(message: T, ms: number) => ({ ...message, createdAt: new Date(ms) });
  const initial = {
    headId: "a1",
    messages: [
      { parentId: null, message: at(userRuntime("u1", "u1"), 1) },
      { parentId: "u1", message: at(assistantRuntime("a1", "a1"), 2) },
    ],
  };
  const server = [stored("u1", "user", null, 1), stored("u1e", "user", null, 3), stored("a1e", "assistant", "u1e", 4)];
  let output: typeof initial | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => initial,
      import: (updated: typeof initial) => { output = updated; },
    }),
  };
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    idsAtRead: new Set(["u1", "a1"]),
    topology: { messages: server, confirmedAtRead: new Set(["u1", "a1"]) },
  });
  assert.equal(changed, true);
  assert.deepEqual(new Set(output?.messages.map(({ message }) => message.id)), new Set(["u1", "u1e", "a1e"]));
  assert.equal(output?.headId, "u1");
});

test("a first prompt edited in another window is added as a sibling root", () => {
  let output: { headId?: string | null; messages: { parentId: string | null; message: { id: string } }[] } | undefined;
  const view = {
    threadListItem: () => ({ getState: () => ({ remoteId: "thread-1" }) }),
    thread: () => ({
      export: () => openView() as never,
      import: (updated: typeof output) => { output = updated; },
    }),
  };
  const server = [
    stored("u1", "user", null, 1),
    stored("a1", "assistant", "u1", 2),
    stored("u1e", "user", null, 3),
    stored("a1e", "assistant", "u1e", 4),
  ];
  const changed = reconcileOrdinarySavedMessagesInView(view as never, "thread-1", server as never, {
    editingMessageId: null,
    toThreadMessage: toRuntime,
    idsAtRead: new Set(["u1", "a1"]),
  });
  assert.equal(changed, true);
  assert.deepEqual(output?.messages.map(({ message, parentId }) => [message.id, parentId]), [
    ["u1", null],
    ["a1", "u1"],
    ["u1e", null],
    ["a1e", "u1e"],
  ]);
  assert.equal(output?.headId, "a1");
});

test("unparented legacy turns do not become sibling roots", () => {
  assert.equal(
    appendExternalStoredTurns(
      openView() as never,
      [stored("u1", "user", null, 1), stored("a1", "assistant", null, 2), stored("u2", "user", null, 3), stored("a2", "assistant", null, 4)],
      toRuntime,
    ),
    null,
  );
});
