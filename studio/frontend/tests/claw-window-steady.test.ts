// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Claw window opens a long conversation without reading it whole and with its opening read
// started early; a sent message and its "Working..." keep their place until the reply replaces
// them; a queued prompt shows at its height and leaves without moving the conversation; and
// status-strip links open Settings at their section.

import assert from "node:assert/strict";
import test from "node:test";

import {
  THREAD_OPEN_MAX_AGE_MS,
  expectThreadOpen,
  setThreadOpenReader,
  takeThreadOpen,
} from "../src/lib/thread-open-prefetch.ts";
import { readSrc } from "./helpers/kit.ts";

function slice(source: string, from: string, to: string): string {
  const start = source.indexOf(from);
  assert.ok(start !== -1, `not found: ${from}`);
  const end = source.indexOf(to, start + from.length);
  assert.ok(end !== -1, `not found: ${to}`);
  return source.slice(start, end);
}

test("an expected thread is read once, by whichever side comes second, and taken once", async () => {
  const reads: string[] = [];
  setThreadOpenReader(null);
  expectThreadOpen("claw-thread");
  assert.equal(reads.length, 0);
  setThreadOpenReader((threadId) => {
    reads.push(threadId);
    return Promise.resolve({ threadId });
  });
  assert.deepEqual(reads, ["claw-thread"]);
  assert.equal(takeThreadOpen("another-thread"), null);
  const read = takeThreadOpen("claw-thread");
  assert.ok(read);
  assert.deepEqual(await read, { threadId: "claw-thread" });
  assert.equal(takeThreadOpen("claw-thread"), null);

  // Registered first, the reader starts as the thread is named.
  expectThreadOpen("second");
  assert.deepEqual(reads, ["claw-thread", "second"]);
  assert.ok(takeThreadOpen("second"));
  setThreadOpenReader(null);
});

test("a failed early read is left to the runtime, and an old one is not used", async () => {
  setThreadOpenReader(() => Promise.reject(new Error("offline")));
  expectThreadOpen("failing");
  const read = takeThreadOpen("failing");
  assert.ok(read);
  await assert.rejects(read);

  const realNow = performance.now.bind(performance);
  let shift = 0;
  Object.defineProperty(performance, "now", { configurable: true, value: () => realNow() + shift });
  try {
    setThreadOpenReader(() => Promise.resolve("rows"));
    expectThreadOpen("stale");
    shift = THREAD_OPEN_MAX_AGE_MS + 1;
    assert.equal(takeThreadOpen("stale"), null);
  } finally {
    Object.defineProperty(performance, "now", { configurable: true, value: realNow });
    setThreadOpenReader(null);
  }
});

test("the claw names its thread at startup and the runtime takes that read", () => {
  const store = readSrc("features/claw/store.ts");
  assert.match(store, /expectThreadOpen\(threadId\)/);
  assert.match(store, /window\.location\.pathname !== "\/claw"/);
  const runtime = readSrc("features/chat/runtime-provider.tsx");
  const opening = slice(runtime, "function readThreadOpening(", "setThreadOpenReader(readThreadOpening);");
  const load = slice(runtime, "async load() {", "append({ parentId, message }");
  // The early read is the history load's own: runs first, then messages, in the display view.
  const call = (source: string, id: string) =>
    slice(source, "loadGenerationOverlaySnapshot(", '{ view: "display" })')
      .replaceAll(/\s+/g, " ")
      .replace(id, "ID");
  assert.equal(call(opening, "threadId"), call(load, "remoteId"));
  assert.match(load, /takeThreadOpen\(remoteId\)/);
  // A failed early read is read again as usual.
  assert.match(load, /\?\.catch\(\(\) => null\)\) \?\? null;\s*const snapshot = started \?\? await loadGenerationOverlaySnapshot\(/);
});

test("Chat's context count leaves the shown claw thread alone, before reading anything", () => {
  const usage = readSrc("features/chat/utils/refresh-context-usage.ts");
  const start = slice(usage, "export async function refreshContextUsage(", "countsInFlight.get(");
  assert.match(start, /if \(threadId && countedElsewhere\?\.\(threadId\)\) return;/);
  const runtime = readSrc("features/chat/runtime-provider.tsx");
  assert.match(runtime, /setContextUsageCountedElsewhere\(isShownClawThread\);/);
});

test("the window's copies of a sent turn are built like the messages that replace them", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const turn = slice(thread, "const ClawAnsweringTurn: FC = () => {", "const UserMessage: FC = () => {");
  for (const part of [
    "aui-user-message-content-wrapper",
    "<UserMessageFooter />",
    "aui-user-reveal-sentinel",
    "aui-assistant-message-content",
    "aui-assistant-message-footer mt-1.5",
    "aui-assistant-reveal-sentinel",
  ]) {
    assert.ok(turn.includes(part), `the pending turn lacks ${part}`);
  }
  // The saved message takes the copy's place without its arrival animation.
  assert.match(turn, /shownPrompts\.add\(send\.inboundId\)/);
  // A send the turn took keeps "Working..." due before the status says the turn runs here.
  assert.match(turn, /answering\?\.turnHere \|\| sends\.length > 0/);
  const indicator = slice(thread, "const GeneratingIndicator: FC = () => {", "return <GeneratingStatus />;");
  assert.match(indicator, /part\.type === "text" && part\.text === ""/);
  assert.match(indicator, /useClawReplyDue\(\)/);
});

test("a running reply keeps its height when the first token replaces Working...", () => {
  const css = readSrc("index.css");
  assert.match(
    css,
    /:where\(\.aui-assistant-message-content > \*\):where\(\.generating-glint \+ \[data-status="running"\]\) \{\s*margin-top: 0;/,
  );
});

test("the queue list is loaded while a reply runs, and a mid-reply shrink keeps its blank", () => {
  const loader = readSrc("components/assistant-ui/prompt-queue-list-loader.ts");
  assert.match(loader, /export function preloadPromptQueueList\(\)/);
  const lazyList = readSrc("components/assistant-ui/lazy-prompt-queue-list.tsx");
  assert.match(lazyList, /const \[Loaded\] = useState\(loadedPromptQueueList\);/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /if \(replyRunning\) preloadPromptQueueList\(\);/);
  const shrink = slice(thread, "const justSent = performance.now()", "if (prev != null && composerHeight > prev)");
  assert.match(shrink, /const midReply = aui\.thread\(\)\.getState\(\)\.isRunning && !justSent;/);
  assert.match(shrink, /\(!midReply && autoScrollContext\.getIsAtBottom\(\)\)/);
});

test("status-strip links open Settings at their own section", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /onClick=\{\(\) => openSettings\("claw"\)\}/);
  assert.match(header, /onClick=\{\(\) => openSettings\("telegram"\)\}/);
  assert.match(header, /onClick=\{\(\) => openSettings\("approvals"\)\}/);
  assert.doesNotMatch(header, /setPane\("settings"\)/);
  const pane = readSrc("features/claw/settings/claw-settings-pane.tsx");
  assert.match(pane, /anchor="claw"/);
  assert.match(pane, /anchor="approvals"/);
  assert.match(readSrc("features/claw/settings/telegram-section.tsx"), /anchor="telegram"/);
  const show = slice(pane, "function useShowSettingsSection(", "/** The claw's settings,");
  assert.match(show, /scrollIntoView\(\{ block: "start"/);
  assert.match(show, /settings-search-hit/);
  // Below the overlaying header, not under it.
  assert.match(readSrc("features/claw/settings/settings-ui.tsx"), /scroll-mt-\[calc\(/);
});
