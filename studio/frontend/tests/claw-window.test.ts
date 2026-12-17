// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { validateClawSearch } from "../src/features/claw/claw-search.ts";
import { isClawCommand } from "../src/features/claw/commands.ts";
import {
  type ClawEventState,
  type PendingSend,
  applyClawEvent,
  openApprovals,
} from "../src/features/claw/events.ts";
import { clawMessagePlaces } from "../src/features/claw/queue.ts";
import { resolvePendingSend } from "../src/features/claw/events.ts";
import type { ClawApproval, ClawStatus } from "../src/features/claw/types.ts";
import { readSrc } from "./helpers/kit.ts";

function status(overrides: Partial<ClawStatus> = {}): ClawStatus {
  return {
    running: true,
    starting: false,
    controller: "studio",
    enabled: true,
    configured: true,
    name: "Jarvis",
    access: "sandbox",
    timezone: "UTC",
    model: { id: null, state: "ready" },
    thread_id: "t1",
    project_id: "p1",
    session_id: "project-p1",
    started_at: 1,
    turn: { active: false, started_at: null, origins: [], run_id: null, thread_id: null },
    queue: [],
    approvals: [],
    jobs_running: [],
    channels: {
      telegram: {
        token_set: true,
        token_from_env: false,
        bot_username: "jarvis_bot",
        paired: true,
        owner_user_id: 5,
        enabled: true,
        connected: true,
        pairing: null,
        last_error: null,
      },
    },
    browser: { host_live: false },
    help: [],
    notices: [],
    events_seq: 10,
    last_error: null,
    ...overrides,
  };
}

function state(overrides: Partial<ClawEventState> = {}): ClawEventState {
  return {
    status: status(),
    pendingSends: [],
    commandCards: [],
    unseen: 0,
    lastSeq: 10,
    savedIds: [],
    ...overrides,
  };
}

function send(overrides: Partial<PendingSend> = {}): PendingSend {
  return {
    clientId: "c1",
    text: "Hi",
    files: 0,
    inboundId: null,
    at: 1,
    queued: false,
    saved: false,
    ...overrides,
  };
}

const approval: ClawApproval = {
  key: "k1",
  kind: "tool",
  tool: "terminal",
  summary: "rm -rf out",
  origin: "chat",
  host_access: false,
  thread_id: "t1",
  run_id: "claw-1",
  tool_call_id: "c1",
  created_at: 1,
  expires_at: 2,
  outcome: null,
  by: null,
};

test("events past the last one seen move the cursor; the input state is left alone", () => {
  const before = state();
  const { state: after } = applyClawEvent(before, { seq: 11, type: "queue", queue: [] });
  assert.equal(after.lastSeq, 11);
  assert.equal(before.lastSeq, 10);
});

test("the waiting messages follow queue events", () => {
  const queue = [{ inbound_id: "i1", channel: "telegram" as const, text: "hi", files: 0, created_at: 1 }];
  const { state: after } = applyClawEvent(state(), { seq: 11, type: "queue", queue });
  assert.deepEqual(after.status?.queue, queue);
});

test("a saved message marks its pending send, leaves the queue and reloads the thread", () => {
  const pendingSends = [send({ clientId: "a", inboundId: "i1" }), send({ clientId: "b" })];
  const queue = [{ inbound_id: "i1", channel: "studio" as const, text: "one", files: 0, created_at: 1 }];
  const result = applyClawEvent(state({ pendingSends, status: status({ queue }) }), {
    seq: 11,
    type: "inbound_saved",
    inbound_ids: ["i1"],
  });
  assert.deepEqual(
    result.state.pendingSends.map((pending) => [pending.clientId, pending.saved]),
    [["a", true], ["b", false]],
  );
  assert.deepEqual(result.state.status?.queue, []);
  assert.deepEqual(result.effects, [{ kind: "historyUpdated" }]);
  // Shown until the turn ends: the conversation has it by then.
  const done = applyClawEvent(result.state, { seq: 12, type: "turn_finished", status: "completed" });
  assert.deepEqual(done.state.pendingSends.map((pending) => pending.clientId), ["b"]);
  assert.deepEqual(done.state.savedIds, []);
});

// What the lane emits for a message (core/claw/lane.py): the arrival's queue snapshot, then, as a
// turn takes it, a snapshot without it, inbound_saved and turn_started (twice: before and once
// its run exists). The snapshots are read off the event loop, so they can come late.
const waitingRow = { inbound_id: "i1", channel: "studio" as const, text: "Hi", files: 0, created_at: 1 };
type Step = { event?: Record<string, unknown>; resolve?: string; refetch?: Partial<ClawStatus> };

function replay(start: ClawEventState, steps: Step[]): string[][] {
  let current = start;
  const seen: string[][] = [];
  let seq = 11;
  for (const step of steps) {
    if (step.event) {
      current = applyClawEvent(current, { seq: seq++, ...step.event } as never).state;
    }
    if (step.resolve) {
      current = { ...current, pendingSends: resolvePendingSend(current, "c1", step.resolve) };
    }
    if (step.refetch && current.status) {
      current = { ...current, status: { ...current.status, ...step.refetch } };
    }
    const places = clawMessagePlaces(current.status, current.pendingSends);
    seen.push(places.waiting.map((item) => item.text));
    // Never in both places, and this window's send is somewhere until the conversation has it.
    assert.ok(
      places.answering.every((pending) => !places.waiting.some((item) => item.id === pending.clientId)),
    );
  }
  return seen;
}

test("a message sent while nothing runs is never shown as waiting, whatever the event order", () => {
  const active = (runId: string | null) => ({ type: "turn_started", run_id: runId, thread_id: "t1" });
  const orders: Step[][] = [
    // As usual: the snapshots in order, the send answered before the turn takes it.
    [
      { event: { type: "queue", queue: [waitingRow] } },
      { resolve: "i1" },
      { event: { type: "queue", queue: [] } },
      { event: { type: "inbound_saved", inbound_ids: ["i1"] } },
      { event: active(null) },
      { event: active("claw-1") },
    ],
    // The arrival's snapshot comes after the turn took the message and started.
    [
      { event: { type: "inbound_saved", inbound_ids: ["i1"] } },
      { event: active(null) },
      { event: { type: "queue", queue: [waitingRow] } },
      { resolve: "i1" },
      { event: { type: "queue", queue: [] } },
    ],
    // The send's answer comes after the turn's start; a status read lands mid-turn.
    [
      { event: { type: "queue", queue: [waitingRow] } },
      { event: { type: "inbound_saved", inbound_ids: ["i1"] } },
      { event: active(null) },
      { refetch: { queue: [] } },
      { resolve: "i1" },
      { event: active("claw-1") },
    ],
  ];
  for (const steps of orders) {
    const start = state({ pendingSends: [send()] });
    assert.deepEqual(clawMessagePlaces(start.status, start.pendingSends).waiting, []);
    assert.deepEqual(clawMessagePlaces(start.status, start.pendingSends).answering.length, 1);
    for (const waiting of replay(start, steps)) assert.deepEqual(waiting, []);
  }
});

test("a message sent behind a running reply waits, from Send until a turn takes it", () => {
  const busy = status({
    turn: { active: true, started_at: 1, origins: ["studio"], run_id: "claw-1", thread_id: "t1" },
  });
  const start = state({ status: busy, pendingSends: [send({ queued: true })] });
  const seen = replay(start, [
    { resolve: "i1" },
    { event: { type: "queue", queue: [waitingRow] } },
    { event: { type: "turn_finished", status: "completed" } },
    { event: { type: "queue", queue: [] } },
    { event: { type: "inbound_saved", inbound_ids: ["i1"] } },
    { event: { type: "turn_started", run_id: null, thread_id: "t1" } },
  ]);
  assert.deepEqual(seen, [["Hi"], ["Hi"], [], [], [], []]);
  assert.deepEqual(clawMessagePlaces(start.status, start.pendingSends).waiting.map((w) => w.id), ["c1"]);
  // Not withdrawable until the claw has it; one row (one key) throughout.
  const answered = { ...start, pendingSends: resolvePendingSend(start, "c1", "i1") };
  const listed = applyClawEvent(answered, { seq: 11, type: "queue", queue: [waitingRow] }).state;
  const row = clawMessagePlaces(listed.status, listed.pendingSends).waiting;
  assert.deepEqual(row.map((item) => [item.id, item.inboundId]), [["c1", "i1"]]);
  assert.deepEqual(clawMessagePlaces(start.status, start.pendingSends).waiting[0]?.inboundId, null);
});

test("Telegram messages wait only behind a running reply, and a withdrawn one leaves at once", () => {
  const telegram = { ...waitingRow, inbound_id: "t9", channel: "telegram" as const, text: "Also" };
  const idle = status({ queue: [telegram] });
  assert.deepEqual(clawMessagePlaces(idle, []).waiting, []);
  const busy = status({
    queue: [telegram],
    turn: { active: true, started_at: 1, origins: ["telegram"], run_id: null, thread_id: "t1" },
  });
  assert.deepEqual(
    clawMessagePlaces(busy, []).waiting.map((item) => [item.channel, item.text]),
    [["telegram", "Also"]],
  );
  assert.deepEqual(clawMessagePlaces(busy, [], ["t9"]).waiting, []);
});

test("a turn's start and end mark the claw busy and reload the thread", () => {
  const started = applyClawEvent(state(), {
    seq: 11,
    time: 500,
    type: "turn_started",
    run_id: "claw-9",
    thread_id: "t1",
    origins: ["telegram"],
  });
  assert.equal(started.state.status?.turn.active, true);
  assert.equal(started.state.status?.turn.run_id, "claw-9");
  assert.equal(started.state.status?.turn.started_at, 500);
  assert.deepEqual(started.effects, [{ kind: "historyUpdated" }]);
  const finished = applyClawEvent(started.state, {
    seq: 12,
    type: "turn_finished",
    thread_id: "t1",
    status: "completed",
  });
  assert.equal(finished.state.status?.turn.active, false);
  // The meter reads the conversation's new size from the status.
  assert.deepEqual(finished.effects.map((effect) => effect.kind), [
    "historyUpdated",
    "refetchStatus",
    "turnFinished",
  ]);
});

test("a turn is busy from its start, before its run exists", () => {
  // Sent while the model is still checked or loaded: no run yet, the window says it prepares.
  const early = applyClawEvent(state(), { seq: 1, time: 100, type: "turn_started", run_id: null, thread_id: "t1" });
  assert.equal(early.state.status?.turn.active, true);
  assert.equal(early.state.status?.turn.run_id, null);
  const live = applyClawEvent(early.state, { seq: 2, time: 900, type: "turn_started", run_id: "claw-1", thread_id: "t1" });
  assert.equal(live.state.status?.turn.run_id, "claw-1");
  assert.equal(live.state.status?.turn.started_at, 100);
  // Until the reply's message appears, the thread shows Chat's pending reply under the prompt.
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /\(answering\?\.turnHere \|\| sends\.length > 0\) && lastRole === "user"/);
  assert.match(thread, /data-claw-preparing=""[\s\S]{0,240}<GeneratingStatus \/>/);
});

test("the header's meter is the claw's own figure, and every waiting message can be withdrawn", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /state\.status\?\.context_tokens/);
  assert.doesNotMatch(header, /meterHost/);
  // Chat's prompt queue shows the claw's waiting messages: no list of the claw's own.
  const composer = readSrc("features/claw/chat/claw-composer.tsx");
  assert.doesNotMatch(composer, /data-claw-queue|unqueueClawMessage/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /onRemove=\{clawQueue\.remove\}[\s\S]{0,200}remote=\{true\}/);
  // Every one can be withdrawn once the claw has it, whichever channel sent it.
  const queue = readSrc("features/claw/chat/claw-queue.tsx");
  assert.match(queue, /canRemove: item\.inboundId !== null,/);
  assert.doesNotMatch(queue, /channel === "studio"/);
});

test("a new conversation switches the window and clears command cards", () => {
  const cards = [{ id: "c", text: "x", markdown: false, kind: "reply" as const }];
  const result = applyClawEvent(state({ commandCards: cards }), {
    seq: 11,
    type: "conversation_changed",
    thread_id: "t2",
    origin: "telegram",
  });
  assert.equal(result.state.status?.thread_id, "t2");
  assert.deepEqual(result.state.commandCards, []);
  assert.deepEqual(result.effects, [{ kind: "conversationChanged", threadId: "t2" }]);
});

test("a delivery counts as unseen and says whether Telegram had it", () => {
  const result = applyClawEvent(state(), {
    seq: 11,
    type: "delivery",
    kind: "finding",
    job: "gguf-watch",
    text: "3 new",
    telegram: false,
  });
  assert.equal(result.state.unseen, 1);
  assert.deepEqual(result.effects[1], {
    kind: "delivery",
    job: "gguf-watch",
    text: "3 new",
    telegram: false,
    alert: false,
  });
});

test("a late command reply becomes a card", () => {
  const result = applyClawEvent(state(), {
    seq: 11,
    type: "command_reply",
    reply: "Loaded unsloth/x.",
    markdown: false,
  });
  assert.equal(result.state.commandCards.length, 1);
  assert.equal(result.state.commandCards[0].text, "Loaded unsloth/x.");
});

test("notices arrive and are cleared by id", () => {
  const notice = { id: "n1", at: 1, text: "Stopped.", kind: "turn" };
  const added = applyClawEvent(state(), { seq: 11, type: "studio_notice", notice });
  assert.deepEqual(added.state.status?.notices.map((n) => n.id), ["n1"]);
  const cleared = applyClawEvent(added.state, { seq: 12, type: "studio_notices_cleared", ids: ["n1"] });
  assert.deepEqual(cleared.state.status?.notices, []);
});

test("approvals open, settle elsewhere and drop out of the open list", () => {
  const opened = applyClawEvent(state(), { seq: 11, type: "approval", approval });
  assert.equal(openApprovals(opened.state.status).length, 1);
  assert.equal(opened.effects[0].kind, "approval");
  const settled = applyClawEvent(opened.state, {
    seq: 12,
    type: "approval_settled",
    key: "k1",
    outcome: "allowed",
    by: "telegram",
  });
  assert.equal(openApprovals(settled.state.status).length, 0);
  assert.equal(settled.state.status?.approvals[0].by, "telegram");
});

test("browser actions, pairing, jobs and settings reach their consumers", () => {
  const kinds = (type: string, extra: Record<string, unknown> = {}) =>
    applyClawEvent(state(), { seq: 11, type, ...extra }).effects.map((effect) => effect.kind);
  assert.deepEqual(kinds("browser_action", { host_id: "h" }), ["browserAction"]);
  assert.deepEqual(kinds("job_run"), ["jobsChanged", "refetchStatus"]);
  assert.deepEqual(kinds("jobs_changed"), ["jobsChanged"]);
  assert.deepEqual(kinds("settings"), ["settingsChanged", "refetchStatus"]);
  assert.deepEqual(kinds("status"), ["refetchStatus"]);
  assert.deepEqual(kinds("notice", { model_state: "none" }), ["refetchStatus"]);
  assert.deepEqual(kinds("notice"), []);
  assert.deepEqual(kinds("something_new"), []);
  const paired = applyClawEvent(state(), { seq: 11, type: "pairing", state: "paired", owner_user_id: 7 });
  assert.equal(paired.state.status?.channels.telegram.pairing?.state, "paired");
});

test("a restarted Studio counts events from scratch", () => {
  const result = applyClawEvent(state({ lastSeq: 400 }), { type: "ping", seq: 3, running: true });
  assert.equal(result.state.lastSeq, 3);
  assert.deepEqual(result.effects, [{ kind: "refetchStatus" }]);
});

test("slash text without files is a command; with files it is a message", () => {
  assert.equal(isClawCommand("/status", 0), true);
  assert.equal(isClawCommand("  /new  ", 0), true);
  assert.equal(isClawCommand("/status", 1), false);
  assert.equal(isClawCommand("see /tmp/x", 0), false);
  assert.equal(isClawCommand("/ not a command", 0), false);
});

test("the Claw window's search keeps a conversation and a known tab only", () => {
  assert.deepEqual(validateClawSearch({ conversation: "t1", pane: "jobs" }), {
    conversation: "t1",
    pane: "jobs",
  });
  assert.deepEqual(validateClawSearch({ pane: "chat" }), {});
  assert.deepEqual(validateClawSearch({ pane: "nope", conversation: "" }), {});
});

test("claw threads show copy and read aloud only", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /\{inClawThread \? <ClawAssistantActionBar \/> : <AssistantActionBar \/>\}/);
  const clawBar = thread.slice(
    thread.indexOf("const ClawAssistantActionBar: FC"),
    thread.indexOf("const FloatingResponseModelBadge"),
  );
  assert.match(clawBar, /<CopyButton \/>/);
  assert.match(clawBar, /<ActionBarPrimitive\.Speak/);
  assert.doesNotMatch(clawBar, /Reload|EditAssistantMessage|ForkMessageButton|DeleteMessageButton/);
  assert.match(thread, /if \(inClawThread\) \{\s*\/\/ The claw writes its conversation: no edit, rewind, fork or delete\.\s*return \(\s*<UserMessageActionBar showTime=\{showTime\}>\s*<CopyButton \/>\s*<\/UserMessageActionBar>/);
  assert.match(thread, /const inClawThread = useInClawThread\(\);\s*if \(inClawThread\) return null;/);
});

test("claw approval cards offer Allow and Deny only", () => {
  const controls = readSrc("components/assistant-ui/tool-confirmation-controls.tsx");
  assert.match(controls, /const fullAccessAllowed = useFullAccessAllowed\(\) && !inClawThread;/);
  assert.match(controls, /\{disclosure \|\| computer \|\| inClawThread \? null : \(/);
  assert.match(controls, /\{alwaysApp && !disclosure && !inClawThread \? \(/);
});

test("a claw thread opened in Chat moves to the Claw window", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(
    page,
    /if \(thread\?\.systemProject === "claw" && !claw\) \{[\s\S]{0,120}navigate\(\{ to: "\/claw", search: \{ conversation: threadId \}, replace: true \}\);/,
  );
});

test("the composer sends to the claw ahead of every chat gate", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const submit = thread.indexOf("if (clawSubmit) {");
  assert.ok(submit > 0);
  assert.ok(submit < thread.indexOf("if (usePromptEnhanceRun.getState().running)", submit));
  assert.ok(submit < thread.indexOf("isRewindCommand(composerText)", submit));
});

test("a send the claw's queue lists before the send returns shows once, under one key", () => {
  const busy = status({
    turn: { active: true, started_at: 1, origins: ["studio"], run_id: "claw-1", thread_id: "t1" },
    queue: [{ inbound_id: "i9", channel: "studio", client_id: "c9", text: "And this", files: 0, created_at: 2 }],
  });
  const before = clawMessagePlaces(busy, [send({ clientId: "c9", text: "And this", queued: true })]);
  assert.deepEqual(
    before.waiting.map((item) => [item.id, item.inboundId]),
    [["c9", "i9"]],
  );
  assert.deepEqual(before.answering, []);
  const after = clawMessagePlaces(busy, [
    send({ clientId: "c9", text: "And this", queued: true, inboundId: "i9" }),
  ]);
  assert.deepEqual(after.waiting.map((item) => item.id), ["c9"]);
  // Another window's send (its client id unknown here) keeps the claw's id.
  const other = clawMessagePlaces(busy, []);
  assert.deepEqual(other.waiting.map((item) => item.id), ["i9"]);
});
