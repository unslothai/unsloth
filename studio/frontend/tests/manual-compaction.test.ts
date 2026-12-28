// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { getThreadState, LocalThreadRuntimeCore } from "@assistant-ui/core/internal";
import {
  liveThreadRunning,
  registerLiveThreadView,
  subscribeLiveThreadViews,
} from "../src/features/chat/utils/live-thread-head.ts";
import {
  hasPreStreamRunReservation,
  releasePreStreamRunReservation,
  reservePreStreamRun,
  subscribePreStreamRunReservations,
} from "../src/features/chat/utils/pre-stream-run-reservation.ts";
import {
  compactionDividerCount,
  compactionDividerRows,
  compactionToolCallDividers,
} from "../src/components/assistant-ui/message-derived.ts";
import { ggufCompactionRequestFields } from "../src/features/chat/utils/auto-compaction.ts";
import {
  appendCompactionMarker,
  type CompactionMarker,
  compactionAnchorToolCallId,
  compactionNoticeKind,
  type ContextTruncation,
} from "../src/features/chat/utils/context-truncation.ts";
import {
  isCompactCommand,
  requestThreadCompaction,
  takeThreadCompactionRequest,
} from "../src/features/chat/stores/compact-request-store.ts";

import { readSrc } from "./helpers/kit.ts";

const fit = (
  boundary: number,
  extra: Partial<ContextTruncation> = {},
): ContextTruncation => ({
  dropped_messages: boundary,
  boundary_messages: boundary,
  fits: true,
  ...extra,
});

test("/compact is the command typed alone, in any case", () => {
  assert.equal(isCompactCommand("/compact"), true);
  assert.equal(isCompactCommand("  /COMPACT \n"), true);
  assert.equal(isCompactCommand("/compact the chat please"), false);
  assert.equal(isCompactCommand("compact"), false);
});

test("a compaction request applies to the thread's next request only", () => {
  requestThreadCompaction("t1");
  requestThreadCompaction("t1");
  assert.equal(takeThreadCompactionRequest("t2"), false);
  assert.equal(takeThreadCompactionRequest(undefined), false);
  assert.equal(takeThreadCompactionRequest("t1"), true);
  assert.equal(takeThreadCompactionRequest("t1"), false);
});

test("compact now asks a GGUF or MLX model to compact, even with auto-compaction off", () => {
  const asked = { context_overflow: "truncate_oldest", compact_context: true };
  for (const autoCompactEnabled of [true, false]) {
    assert.deepEqual(
      ggufCompactionRequestFields({ isGguf: true, autoCompactEnabled, compactNow: true }),
      asked,
    );
    assert.deepEqual(
      ggufCompactionRequestFields({
        isGguf: false,
        isMlx: true,
        autoCompactEnabled,
        compactNow: true,
      }),
      asked,
    );
  }
  assert.deepEqual(
    ggufCompactionRequestFields({ isGguf: false, autoCompactEnabled: true, compactNow: true }),
    {},
  );
});

test("a tool loop's replayed cut is not a new marker, a new reset is", () => {
  let markers: CompactionMarker[] | undefined;
  markers = appendCompactionMarker(markers, fit(0, { dropped_messages: 0 }), null);
  assert.equal(markers, undefined);
  markers = appendCompactionMarker(markers, fit(4, { checkpoint_started: true }), null);
  markers = appendCompactionMarker(markers, fit(4), "call-1");
  markers = appendCompactionMarker(markers, fit(4, { checkpoint_started: true }), "call-2");
  assert.deepEqual(
    markers?.map((marker) => marker.afterToolCallId),
    [null, "call-2"],
  );
});

const toolCall = (toolCallId: string) => ({ type: "tool-call", toolCallId });

test("a compaction inside a tool loop is drawn after the call it followed", () => {
  const midLoop = fit(0, { dropped_messages: 6, checkpoint_started: true });
  const messages = [
    { id: "u1", role: "user" },
    {
      id: "a1",
      role: "assistant",
      parts: [toolCall("call-1"), toolCall("call-2"), toolCall("call-3")],
      metadata: {
        custom: {
          contextTruncation: midLoop,
          compactionMarkers: [{ afterToolCallId: "call-2", truncation: midLoop }],
        },
      },
    },
  ];

  assert.equal(compactionDividerRows(messages).size, 0);
  assert.deepEqual(compactionToolCallDividers(messages).get("a1")?.get("call-2"), [midLoop]);
  assert.equal(compactionDividerCount(messages), 1);
});

test("a request that compacted before replying keeps its divider above the prompt", () => {
  const atStart = fit(4, { checkpoint_started: true, manual: true });
  const inLoop = fit(4, { dropped_messages: 3, checkpoint_started: true });
  const messages = [
    { id: "u1", role: "user" },
    { id: "a1", role: "assistant" },
    { id: "u2", role: "user" },
    {
      id: "a2",
      role: "assistant",
      parts: [toolCall("call-9")],
      metadata: {
        custom: {
          contextTruncation: inLoop,
          compactionMarkers: [
            { afterToolCallId: null, truncation: atStart },
            { afterToolCallId: "call-9", truncation: inLoop },
          ],
        },
      },
    },
  ];

  assert.deepEqual([...compactionDividerRows(messages)], [["u2", atStart]]);
  assert.deepEqual(compactionToolCallDividers(messages).get("a2")?.get("call-9"), [inLoop]);
  assert.equal(compactionDividerCount(messages), 2);
});

test("a marker naming a call the reply no longer shows falls back to the prompt", () => {
  const midLoop = fit(0, { dropped_messages: 2, checkpoint_started: true });
  const messages = [
    { id: "u1", role: "user" },
    {
      id: "a1",
      role: "assistant",
      parts: [],
      metadata: {
        custom: {
          contextTruncation: midLoop,
          compactionMarkers: [{ afterToolCallId: "gone", truncation: midLoop }],
        },
      },
    },
  ];

  assert.deepEqual([...compactionDividerRows(messages)], [["u1", midLoop]]);
  assert.equal(compactionToolCallDividers(messages).size, 0);
});

test("the composer reads /compact before any send path, and only for GGUF or MLX", async () => {
  const thread = await readSrc("components/assistant-ui/thread.tsx");
  const submit = thread.slice(thread.indexOf("const handleSubmit = useCallback("));
  const command = submit.indexOf("isCompactCommand(composerText)");
  assert.ok(command > 0);
  assert.ok(command < submit.indexOf("if (disabled || shouldBlockSend())"));
  assert.match(submit, /requestThreadCompaction\(referenceThreadId\)/);
  assert.match(submit, /resumesThought\(\{/);
  assert.match(submit, /!runtime\.supportsTools \|\|/);
  assert.match(submit, /runtime\.incognito \|\| isThreadIncognito\(referenceThreadId\)/);
  // A cloud model skips the local gate: it summarizes rather than starting a checkpoint.
  assert.match(
    submit,
    /!isExternalModelId\(runtime\.params\.checkpoint\) &&\s+\(!runtime\.supportsTools \|\|/,
  );
  const adapter = await readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /\(isGgufForCompaction \|\| isMlxForCompaction \|\| isNpuForCompaction \|\|\s+isCloudForCompaction\);/,
  );
  assert.match(
    adapter,
    /autoCompactPercentForModel\(externalProvider, externalModelId\),\s*runtime\.autoCompactPercent,\s*\),\n\s+compactNow,\n\s+\}\),/,
  );
  assert.match(adapter, /takeThreadCompactionRequest\(resolvedThreadId\) &&/);
  assert.match(adapter, /compactNow,\n\s+\}\),/);
  // Only a reset started by this request counts; a replayed manual epoch is not one.
  assert.match(
    adapter,
    /marker\.truncation\.manual === true &&\s+marker\.truncation\.checkpoint_started === true/,
  );
  assert.match(adapter, /compactNow &&\n\s+!droppedHistoryWarned &&\n\s+!compactionMarkers\?\.some\(/);
  assert.match(adapter, /"This chat was not compacted"/);
});

test("a fit that recalled anchors before the recall it already emitted", () => {
  const recalled = fit(4, { checkpoint_started: true, recalled_chunks: 3 });
  const search = { toolCallId: "recall", toolName: "search_conversation" };
  const terminal = { toolCallId: "call-1", toolName: "terminal" };
  assert.equal(compactionAnchorToolCallId([search], recalled), null);
  assert.equal(compactionAnchorToolCallId([terminal, search], recalled), "call-1");
  assert.equal(compactionAnchorToolCallId([terminal, search], fit(4)), "recall");
  assert.equal(compactionAnchorToolCallId([], fit(4)), null);
});

test("a reply keeps each checkpoint at its tool during streaming and after reload", () => {
  const reset = (dropped: number) =>
    fit(0, { dropped_messages: dropped, checkpoint_started: true });
  const first = reset(4);
  const second = reset(3);
  const last = reset(2);
  const messages = [
    { id: "u1", role: "user" },
    {
      id: "a1",
      role: "assistant",
      parts: [toolCall("c1"), toolCall("c2"), toolCall("c3")],
      metadata: {
        custom: {
          contextTruncation: last,
          compactionMarkers: [
            { afterToolCallId: "c1", truncation: first },
            { afterToolCallId: "c2", truncation: second },
            { afterToolCallId: "c3", truncation: last },
          ],
        },
      },
    },
  ];

  const { parts, ...saved } = messages[1];
  const restored = [messages[0], { ...saved, content: parts }];
  assert.equal(
    compactionToolCallDividers(messages).get("a1"),
    compactionToolCallDividers([...messages]).get("a1"),
  );
  const missing = [messages[0], { ...saved, parts: parts?.slice(1) }];
  assert.equal(compactionDividerRows(missing).get("u1"), first);
  assert.equal(compactionToolCallDividers(missing).get("a1")?.has("c1"), false);
  for (const thread of [messages, restored]) {
    const dividers = compactionToolCallDividers(thread);
    assert.deepEqual(dividers.get("a1"), new Map([
      ["c1", [first]], ["c2", [second]], ["c3", [last]],
    ]));
    assert.equal(compactionToolCallDividers(thread), dividers);
    assert.equal(compactionDividerCount(thread), 3);
  }
});

test("two checkpoints at one call retain their order and a replay adds nothing", () => {
  const first = fit(4);
  const second = fit(4, { checkpoint_started: true });
  const messages = [{
    id: "a1",
    role: "assistant",
    parts: [toolCall("c1")],
    metadata: {
      custom: {
        contextTruncation: second,
        compactionMarkers: [first, fit(4), second].map((truncation) => ({
          afterToolCallId: "c1", truncation,
        })),
      },
    },
  }];
  assert.deepEqual(compactionToolCallDividers(messages).get("a1")?.get("c1"), [first, second]);
  assert.equal(compactionDividerCount(messages), 2);
});

test("two replies reusing a tool call id keep their own dividers", () => {
  const reset = (dropped: number) =>
    fit(0, { dropped_messages: dropped, checkpoint_started: true });
  const reply = (id: string, truncation: ContextTruncation) => ({
    id,
    role: "assistant",
    parts: [toolCall("tool_call_0")],
    metadata: {
      custom: {
        contextTruncation: truncation,
        compactionMarkers: [{ afterToolCallId: "tool_call_0", truncation }],
      },
    },
  });
  const first = reset(4);
  const second = reset(5);
  const messages = [
    { id: "u1", role: "user" },
    reply("a1", first),
    { id: "u2", role: "user" },
    reply("a2", second),
  ];

  const dividers = compactionToolCallDividers(messages);
  assert.equal(dividers.get("a1")?.get("tool_call_0")?.[0], first);
  assert.equal(dividers.get("a2")?.get("tool_call_0")?.[0], second);
  assert.equal(compactionDividerCount(messages), 2);
});

function menuCallback(name: string, deps: Record<string, unknown>, argument: number | null = 0) {
  const source = ts.createSourceFile(
    "menu.tsx",
    readSrc("features/chat/components/chat-header-menu.tsx"),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  let expression: ts.Expression | undefined;
  function visit(node: ts.Node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(source) === name) {
      const value = node.initializer;
      expression = value && ts.isCallExpression(value) && argument !== null ? value.arguments[argument] : value;
    }
    ts.forEachChild(node, visit);
  }
  visit(source);
  assert.ok(expression, `menu callback ${name} exists`);
  const code = ts.transpileModule(`return (${expression.getText(source)});`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
  return new Function(...Object.keys(deps), code)(...Object.values(deps));
}

function compactMenu(threadId: string) {
  const runtime = {
    modelLoading: false,
    runningByThreadId: {} as Record<string, boolean>,
    loadedIsGguf: true,
    loadedIsMlx: false,
    supportsTools: true,
    activeGgufVariant: "Q4_K_M",
    activeNativePathToken: null,
    params: { checkpoint: "local-model" },
  };
  const menu = { item: { id: threadId, type: "single" } };
  const notices: string[] = [];
  const branch = { ids: ["user", "reply"] as string[] | null };
  let supported = true;
  const click = menuCallback("compact", {
    menu,
    useChatRuntimeStore: { getState: () => runtime },
    liveThreadBranch: (id: string) => id === threadId ? branch.ids : null,
    resumesThought: (target: unknown) => {
      assert.deepEqual(target, {
        loadedIsGguf: runtime.loadedIsGguf,
        loadedIsMlx: runtime.loadedIsMlx,
        activeGgufVariant: runtime.activeGgufVariant,
        activeNativePathToken: runtime.activeNativePathToken,
        checkpoint: runtime.params.checkpoint,
      });
      return supported;
    },
    isNpuModelId: (value: string) => value.startsWith("lemonade:"),
    requestThreadCompaction,
    isExternalModelId: (id: string) => id.startsWith("external::"),
    hasPreStreamRunReservation,
    liveThreadRunning,
    toast: { info: (text: string) => notices.push(text) },
    t: (key: string) => key,
  }) as () => void;
  return { click, runtime, menu, branch, notices, unsupported: () => { supported = false; } };
}

test("the compact button queues the same one-shot request for the selected chat", () => {
  for (const id of ["menu-chat-1", "menu-chat-2"]) {
    const menu = compactMenu(id);
    menu.click();
    menu.click();
    // The queued rule in the thread confirms it, so the menu raises no toast.
    assert.deepEqual(menu.notices, []);
    assert.equal(takeThreadCompactionRequest("another-chat"), false);
    assert.equal(takeThreadCompactionRequest(id), true);
    assert.equal(takeThreadCompactionRequest(id), false);
  }
});

test("the compact button does not queue empty, hidden, unsupported or busy chats", () => {
  for (const blocked of ["empty", "hidden", "unsupported", "running", "loading", "compare"]) {
    const menu = compactMenu(`menu-${blocked}`);
    if (blocked === "empty") menu.branch.ids = [];
    if (blocked === "hidden") menu.branch.ids = null;
    if (blocked === "unsupported") menu.unsupported();
    if (blocked === "running") menu.runtime.runningByThreadId[menu.menu.item.id] = true;
    if (blocked === "loading") menu.runtime.modelLoading = true;
    if (blocked === "compare") menu.menu.item.type = "compare";
    menu.click();
    assert.equal(takeThreadCompactionRequest(menu.menu.item.id), false, blocked);
    assert.deepEqual(menu.notices, blocked === "empty" || blocked === "hidden"
      ? ["chatMenu.compactEmpty"]
      : blocked === "unsupported" ? ["chatMenu.compactUnsupported"] : [], blocked);
  }
});

test("the compact button works on a cloud model, which needs neither tools nor a local runtime", () => {
  const menu = compactMenu("cloud-chat");
  menu.runtime.params.checkpoint = "external::provider-1::vendor/model";
  menu.runtime.loadedIsGguf = false;
  menu.runtime.supportsTools = false;
  menu.unsupported();
  menu.click();
  assert.deepEqual(menu.notices, []);
  assert.equal(takeThreadCompactionRequest("cloud-chat"), true);
});

test("the compact button requires tool capability for both local backends", () => {
  for (const mlx of [false, true]) {
    const menu = compactMenu(`tools-${mlx}`);
    menu.runtime.loadedIsGguf = !mlx;
    menu.runtime.loadedIsMlx = mlx;
    menu.runtime.supportsTools = false;
    menu.click();
    assert.equal(takeThreadCompactionRequest(menu.menu.item.id), false);
    assert.deepEqual(menu.notices, ["chatMenu.compactUnsupported"]);
    menu.runtime.supportsTools = true;
    menu.click();
    assert.equal(takeThreadCompactionRequest(menu.menu.item.id), true);
    assert.deepEqual(menu.notices, ["chatMenu.compactUnsupported"]);
  }
});

test("the compact button queues for a tool-capable NPU model", () => {
  const menu = compactMenu("npu-chat");
  menu.unsupported();
  menu.runtime.loadedIsGguf = false;
  menu.runtime.params.checkpoint = "lemonade:qwen3-0.6b-FLM";
  menu.click();
  assert.equal(takeThreadCompactionRequest("npu-chat"), true);
  assert.deepEqual(menu.notices, []);
  assert.match(
    readSrc("components/assistant-ui/thread.tsx"),
    /\}\) \|\| isNpuModelId\(runtime\.params\.checkpoint\)/,
  );
});

test("the compact button waits for its accepted send's preflight to release", () => {
  for (const [id, siblingId] of [["preflight-a", "preflight-b"], ["preflight-b", "preflight-a"]]) {
    const menu = compactMenu(id);
    const isBusy = () => {
      const preStreamRunActive = menuCallback("preStreamRunActive", {
        menu: menu.menu,
        hasPreStreamRunReservation,
        subscribePreStreamRunReservations,
        useSyncExternalStore: (
          subscribe: typeof subscribePreStreamRunReservations,
          snapshot: () => boolean,
          serverSnapshot: () => boolean,
        ) => {
          assert.equal(subscribe, subscribePreStreamRunReservations);
          assert.equal(serverSnapshot(), false);
          return snapshot();
        },
      }, null);
      return menuCallback("busy", {
        menu: menu.menu,
        preStreamRunActive,
        liveRunActive: false,
        useChatRuntimeStore: (selector: (state: typeof menu.runtime) => boolean) => selector(menu.runtime),
      }, null) as boolean;
    };
    assert.equal(isBusy(), false);
    const token = reservePreStreamRun([id]);
    const sibling = reservePreStreamRun([siblingId]);
    assert.ok(token);
    assert.ok(sibling);
    try {
      assert.equal(isBusy(), true);
      menu.click();
      assert.equal(takeThreadCompactionRequest(id), false);
      assert.deepEqual(menu.notices, []);
      releasePreStreamRunReservation(token);
      assert.equal(isBusy(), false);
      menu.click();
      assert.equal(takeThreadCompactionRequest(id), true);
      assert.equal(takeThreadCompactionRequest(siblingId), false);
      assert.deepEqual(menu.notices, []);
    } finally {
      releasePreStreamRunReservation(token);
      releasePreStreamRunReservation(sibling);
      takeThreadCompactionRequest(id);
      takeThreadCompactionRequest(siblingId);
    }
  }
});

test("the compact button waits for a directly issued assistant run", async () => {
  for (const [id, siblingId] of [["direct-a", "direct-b"], ["direct-b", "direct-a"]]) {
    let finish!: () => void;
    const gate = new Promise<void>((resolve) => { finish = resolve; });
    const core = new LocalThreadRuntimeCore({ getModelContext: () => ({}) }, {
      adapters: { chatModel: { run: async () => {
        await gate;
        return { content: [{ type: "text", text: "continued" }], status: { type: "complete", reason: "stop" } };
      } } },
    });
    const item = { id: `local-${id}`, remoteId: id, externalId: undefined, title: undefined, status: "regular" as const, isMain: true };
    const main = { id: item.id };
    const view = {
      subscribe: (listener: () => void) => core.subscribe(listener),
      threads: () => ({ getState: () => ({ mainThreadId: main.id }) }),
      threadListItem: () => ({ getState: () => item }),
      thread: () => ({ getState: () => getThreadState(core, item) }),
    };
    let notifications = 0;
    const unsubscribe = subscribeLiveThreadViews(() => { notifications++; });
    const unregister = registerLiveThreadView(view);
    assert.equal(notifications, 1);
    const menu = compactMenu(id);
    const started = core.startRun({ parentId: null, sourceId: null, runConfig: {} });
    try {
      assert.equal(liveThreadRunning(id), true);
      assert.equal(liveThreadRunning(siblingId), false);
      main.id = "other-selected-chat";
      assert.equal(liveThreadRunning(id), false);
      main.id = item.id;
      assert.equal(hasPreStreamRunReservation([id]), false);
      assert.deepEqual(menu.runtime.runningByThreadId, {});
      menu.click();
      assert.equal(takeThreadCompactionRequest(id), false);
      assert.deepEqual(menu.notices, []);
      const sibling = compactMenu(siblingId);
      sibling.click();
      assert.equal(takeThreadCompactionRequest(siblingId), true);
      const isBusy = () => {
        const liveRunActive = menuCallback("liveRunActive", {
        menu: menu.menu, liveThreadRunning, subscribeLiveThreadViews,
        useSyncExternalStore: (subscribe: typeof subscribeLiveThreadViews, snapshot: () => boolean, serverSnapshot: () => boolean) => {
          assert.equal(subscribe, subscribeLiveThreadViews);
          assert.equal(serverSnapshot(), false);
          return snapshot();
        },
      }, null);
        return menuCallback("busy", {
        menu: menu.menu, preStreamRunActive: false, liveRunActive,
        useChatRuntimeStore: (selector: (state: typeof menu.runtime) => boolean) => selector(menu.runtime),
        }, null);
      };
      assert.equal(isBusy(), true);
      const beforeFinish = notifications;
      finish();
      await started;
      assert.ok(notifications > beforeFinish);
      assert.equal(liveThreadRunning(id), false);
      assert.equal(isBusy(), false);
      menu.click();
      assert.equal(takeThreadCompactionRequest(id), true);
      item.remoteId = siblingId;
      const otherStarted = core.startRun({ parentId: null, sourceId: null, runConfig: {} });
      assert.equal(liveThreadRunning(id), false);
      assert.equal(liveThreadRunning(siblingId), true);
      const beforeUnmount = notifications;
      unregister();
      assert.ok(notifications > beforeUnmount);
      assert.equal(liveThreadRunning(siblingId), false);
      const afterUnmount = notifications;
      await otherStarted;
      assert.equal(notifications, afterUnmount);
    } finally {
      finish();
      await started;
      unregister();
      unsubscribe();
      takeThreadCompactionRequest(id);
    }
  }
});

test("the compact menu item binds its action, icon and busy state", () => {
  const source = ts.createSourceFile(
    "menu.tsx",
    readSrc("features/chat/components/chat-header-menu.tsx"),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  const items: ts.JsxElement[] = [];
  function visit(node: ts.Node) {
    if (ts.isJsxElement(node) && node.openingElement.tagName.getText(source) === "Item" &&
      node.getText(source).includes('t("chatMenu.compact")')) items.push(node);
    ts.forEachChild(node, visit);
  }
  visit(source);
  assert.equal(items.length, 1);
  const item = items[0];
  function expression(tag: ts.JsxOpeningLikeElement, name: string) {
    const attribute = tag.attributes.properties.find((prop) =>
      ts.isJsxAttribute(prop) && prop.name.getText(source) === name,
    ) as ts.JsxAttribute | undefined;
    assert.ok(attribute?.initializer && ts.isJsxExpression(attribute.initializer));
    assert.ok(attribute.initializer.expression);
    return attribute.initializer.expression.getText(source);
  }
  assert.equal(expression(item.openingElement, "onSelect"), "compact");
  const disabled = new Function("menu", "busy", `return (${expression(item.openingElement, "disabled")});`);
  assert.equal(disabled({ item: { type: "single" } }, false), false);
  assert.equal(disabled({ item: { type: "single" } }, true), true);
  assert.equal(disabled({ item: { type: "compare" } }, false), true);
  assert.equal(expression(item.openingElement, "icon"), "CollapseIcon");
});

test("a queued compaction reads as queued, can be cancelled, and is announced", () => {
  const divider = readSrc("components/assistant-ui/compaction-divider.tsx");
  // Never the finished label before the request has run, on either backend.
  assert.match(divider, /label=\{cloud \? "Summarizes the chat on your next message" : "Shortens the chat on your next message"\}/);
  assert.match(divider, /data-compaction-pending=\{pending \? "true" : undefined\}/);
  assert.match(divider, /border-dashed/);
  // Plain text: the finished marker keeps the hover details, the queued one opens nothing.
  assert.match(divider, /\{pending \? \(\s*<span\s+data-slot="compaction-divider-label"/);
  // The longer queued label wraps in a narrow pane rather than pushing Cancel out of the column.
  assert.match(divider, /pending \? "min-w-0" : "shrink-0"/);
  assert.match(divider, /className="inline-flex min-w-0 items-center gap-1\.5 leading-tight"/);
  assert.doesNotMatch(divider, /Your next message (is sent|starts)/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /onCancel=\{\(\) => useCompactRequestStore\.getState\(\)\.clear\(threadId\)\}/);
  // Brought into view only when a request arrives, not on every mount or thread switch.
  assert.match(thread, /<span role="status" className="sr-only">/);
  // Anchored on whatever message ends the shown branch, a prompt whose reply failed included,
  // and hidden while a run is live so it never claims a request the run already took.
  assert.match(thread, /\(\{ thread, message \}\) => message\.isLast && !thread\.isRunning,/);
  assert.doesNotMatch(thread, /message\.isLast && message\.role === "assistant",\s*\);\s*const cloud/);
  assert.match(thread, /\{requested && idle\n/);
  assert.match(thread, /!previous\.requested\[threadId\] &&\s*!aui\.thread\(\)\.getState\(\)\.isRunning/);
  assert.match(thread, /<PendingCompactionStatus threadId=\{threadId\} \/>/);
});

test("a /compact whose summary failed raises the dropped warning, not a second no-op notice", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  // The explicit request is told even after the once-per-thread warning was spent.
  assert.match(
    adapter,
    /\(compactNow \|\| !rollingContextNoticeThreads\.has\(resolvedThreadId\)\) &&\s*!droppedHistoryWarned/,
  );
  assert.match(adapter, /droppedHistoryWarned = true;\s*toast\.warning\(COMPACTION_NOTICE_LABEL\[noticeKind\]/);
  assert.match(adapter, /compactNow &&\s*!droppedHistoryWarned &&\s*!compactionMarkers\?\.some\(/);
  // The failed summary is a dropped kind, and it never carries the manual checkpoint the no-op check reads.
  assert.equal(
    compactionNoticeKind({ dropped_messages: 4, fits: true, summary_failed: true }),
    "dropped-after-failed-summary",
  );
});
