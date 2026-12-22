// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { validateClawSearch } from "../src/features/claw/claw-search.ts";
import {
  type ClawEventState,
  type PendingSend,
  applyClawEvent,
  openApprovals,
  resolvePendingSend,
} from "../src/features/claw/events.ts";
import { clawMessagePlaces } from "../src/features/claw/queue.ts";
import type { ClawQueued, ClawStatus } from "../src/features/claw/types.ts";

const idle = { active: false, started_at: null, origins: [], run_id: null, thread_id: null };
const busy: ClawStatus["turn"] = { ...idle, active: true, started_at: 1, run_id: "claw-1", thread_id: "t1" };

const status = (overrides: Partial<ClawStatus> = {}) =>
  ({
    running: true,
    thread_id: "t1",
    turn: idle,
    queue: [], approvals: [], notices: [],
    channels: { telegram: { paired: false, pairing: null } },
    ...overrides,
  }) as unknown as ClawStatus;

const state = (overrides: Partial<ClawEventState> = {}): ClawEventState => ({
  status: status(),
  pendingSends: [], commandCards: [], unseen: 0, lastSeq: 10, savedIds: [],
  ...overrides,
});

const flags = { queued: false, saved: false };
const sent: PendingSend = { clientId: "c1", text: "Hi", files: 0, inboundId: null, at: 1, ...flags };
const row: ClawQueued = { inbound_id: "i1", channel: "studio", text: "Hi", files: 0, created_at: 1 };

const apply = (from: ClawEventState, type: string, fields: Record<string, unknown> = {}) =>
  applyClawEvent(from, { seq: from.lastSeq + 1, type, ...fields });

const places = (from: ClawEventState) => clawMessagePlaces(from.status, from.pendingSends);

test("an event moves the cursor, leaves the input state alone and has its own effects", () => {
  const before = state();
  assert.equal(apply(before, "queue", { queue: [] }).state.lastSeq, 11);
  assert.equal(before.lastSeq, 10);
  for (const [type, fields, kinds] of [
    ["browser_action", { host_id: "h" }, ["browserAction"]],
    ["job_run", {}, ["jobsChanged", "refetchStatus"]],
    ["jobs_changed", {}, ["jobsChanged"]],
    ["settings", {}, ["settingsChanged", "refetchStatus"]],
    ["status", {}, ["refetchStatus"]],
    ["notice", { model_state: "none" }, ["refetchStatus"]],
    ["notice", {}, []],
    ["something_new", {}, []],
  ] as const) {
    assert.deepEqual(apply(before, type, fields).effects.map((effect) => effect.kind), kinds, type);
  }
  const ended = apply(before, "job_run", { phase: "finished", thread_id: "run-thread" });
  assert.deepEqual(ended.effects.at(-1), { kind: "runEnded", threadId: "run-thread" });
  const paired = apply(before, "pairing", { state: "paired", owner_user_id: 7 });
  assert.equal(paired.state.status?.channels.telegram.pairing?.state, "paired");
});

test("a saved message marks its pending send, leaves the queue and reloads the thread", () => {
  const pendingSends = [{ ...sent, clientId: "a", inboundId: "i1" }, { ...sent, clientId: "b" }];
  const start = state({ pendingSends, status: status({ queue: [row] }) });
  const saved = apply(start, "inbound_saved", { inbound_ids: ["i1"] });
  assert.deepEqual(saved.state.pendingSends.map((item) => item.saved), [true, false]);
  assert.deepEqual(saved.state.status?.queue, []);
  assert.deepEqual(saved.effects, [{ kind: "historyUpdated" }]);
  const done = apply(saved.state, "turn_finished", { status: "completed" }).state;
  assert.deepEqual(done.pendingSends.map((item) => item.clientId), ["b"]);
  assert.deepEqual(done.savedIds, []);
});

// Event order per core/claw/lane.py; queue snapshots are read off the event loop and can arrive late.
type Step = (from: ClawEventState) => ClawEventState;
const event = (type: string, fields: Record<string, unknown>): Step => (from) => apply(from, type, fields).state;
const steps = {
  listed: event("queue", { queue: [row] }),
  emptied: event("queue", { queue: [] }),
  saved: event("inbound_saved", { inbound_ids: ["i1"] }),
  started: event("turn_started", { run_id: null, thread_id: "t1" }),
  running: event("turn_started", { run_id: "claw-1", thread_id: "t1" }),
  finished: event("turn_finished", { status: "completed" }),
  refetched: (from: ClawEventState) => ({ ...from, status: status({ turn: from.status?.turn }) }),
  answered: (from: ClawEventState) => ({ ...from, pendingSends: resolvePendingSend(from, "c1", "i1") }),
};

function waitingAfterEach(start: ClawEventState, order: (keyof typeof steps)[]): string[][] {
  let current = start;
  return order.map((step) => {
    current = steps[step](current);
    const { waiting, answering } = places(current);
    const shown = new Set(waiting.map((item) => item.id));
    assert.ok(answering.every((item) => !shown.has(item.clientId)));
    return [...shown];
  });
}

test("a message sent while nothing runs is never shown as waiting, whatever the event order", () => {
  const start = state({ pendingSends: [sent] });
  assert.deepEqual(places(start), { waiting: [], answering: start.pendingSends });
  for (const order of [
    ["listed", "answered", "emptied", "saved", "started", "running"],
    ["saved", "started", "listed", "answered", "emptied"],
    ["listed", "saved", "started", "refetched", "answered", "running"],
  ] as const) {
    for (const waiting of waitingAfterEach(start, [...order])) assert.deepEqual(waiting, []);
  }
});

test("a message sent behind a running reply waits, from Send until a turn takes it", () => {
  const start = state({ status: status({ turn: busy }), pendingSends: [{ ...sent, queued: true }] });
  assert.deepEqual(places(start).waiting.map((item) => [item.id, item.inboundId]), [["c1", null]]);
  assert.deepEqual(
    waitingAfterEach(start, ["answered", "listed", "finished", "emptied", "saved", "started"]),
    [["c1"], ["c1"], [], [], [], []],
  );
});

test("a send the claw's queue lists before the send returns shows once, under one key", () => {
  const from = status({ turn: busy, queue: [{ ...row, client_id: "c1" }] });
  for (const inboundId of [null, "i1"]) {
    const { waiting, answering } = clawMessagePlaces(from, [{ ...sent, queued: true, inboundId }]);
    assert.deepEqual(waiting.map((item) => [item.id, item.inboundId]), [["c1", "i1"]]);
    assert.deepEqual(answering, []);
  }
  assert.deepEqual(clawMessagePlaces(from, []).waiting.map((item) => item.id), ["i1"], "another window's send");
});

test("Telegram messages wait only behind a running reply, and a withdrawn one leaves at once", () => {
  const queue: ClawQueued[] = [{ ...row, inbound_id: "t9", channel: "telegram", text: "Also" }];
  const waiting = (turn: ClawStatus["turn"], withdrawing: string[] = []) =>
    clawMessagePlaces(status({ queue, turn }), [], withdrawing).waiting.map((item) => [item.channel, item.text]);
  assert.deepEqual(waiting(idle), []);
  assert.deepEqual(waiting(busy), [["telegram", "Also"]]);
  assert.deepEqual(waiting(busy, ["t9"]), []);
});

test("a turn is busy from its start, before its run exists, until its end", () => {
  const early = apply(state(), "turn_started", { time: 100, run_id: null, thread_id: "t1" });
  assert.deepEqual(early.effects, [{ kind: "historyUpdated" }]);
  assert.deepEqual(early.state.status?.turn, { ...busy, started_at: 100, run_id: null });
  const live = apply(early.state, "turn_started", { time: 900, run_id: "claw-1", thread_id: "t1" });
  assert.deepEqual(live.state.status?.turn, { ...busy, started_at: 100 });
  const finished = apply(live.state, "turn_finished", { thread_id: "t1", status: "completed" });
  assert.equal(finished.state.status?.turn.active, false);
  assert.deepEqual(
    finished.effects.map((effect) => effect.kind),
    ["historyUpdated", "refetchStatus", "turnFinished"],
  );
});

test("a late command reply becomes a card, and a new conversation clears it", () => {
  const card = apply(state(), "command_reply", { reply: "Loaded unsloth/x.", markdown: false }).state;
  assert.deepEqual(card.commandCards.map((item) => item.text), ["Loaded unsloth/x."]);
  const result = apply(card, "conversation_changed", { thread_id: "t2", origin: "telegram" });
  assert.equal(result.state.status?.thread_id, "t2");
  assert.deepEqual(result.state.commandCards, []);
  assert.deepEqual(result.effects, [{ kind: "conversationChanged", threadId: "t2" }]);
});

test("a delivery counts as unseen and says whether Telegram had it", () => {
  const delivery = { job: "gguf-watch", text: "3 new", telegram: false };
  const result = apply(state(), "delivery", { ...delivery, kind: "finding", job_kind: "job" });
  assert.equal(result.state.unseen, 1);
  assert.deepEqual(result.effects[1], { ...delivery, kind: "delivery", source: "job", alert: false });
});

test("notices are cleared by id, and an approval settled elsewhere leaves the open list", () => {
  const noticed = apply(state(), "studio_notice", { notice: { id: "n1", at: 1, text: "Stopped.", kind: "turn" } });
  assert.deepEqual(noticed.state.status?.notices.map((item) => item.id), ["n1"]);
  const cleared = apply(noticed.state, "studio_notices_cleared", { ids: ["n1"] });
  assert.deepEqual(cleared.state.status?.notices, []);

  const opened = apply(state(), "approval", { approval: { key: "k1", tool: "terminal", outcome: null } });
  assert.equal(openApprovals(opened.state.status).length, 1);
  assert.equal(opened.effects[0].kind, "approval");
  const settled = apply(opened.state, "approval_settled", { key: "k1", outcome: "allowed", by: "telegram" });
  assert.equal(openApprovals(settled.state.status).length, 0);
  assert.equal(settled.state.status?.approvals[0].by, "telegram");
});

test("a restarted Studio counts events from scratch", () => {
  const result = applyClawEvent(state({ lastSeq: 400 }), { type: "ping", seq: 3, running: true });
  assert.equal(result.state.lastSeq, 3);
  assert.deepEqual(result.effects, [{ kind: "refetchStatus" }]);
});

test("the Claw window's search keeps a conversation and a known tab only", () => {
  const known = { conversation: "t1", pane: "jobs" };
  assert.deepEqual(validateClawSearch(known), known);
  assert.deepEqual(validateClawSearch({ pane: "chat" }), {});
  assert.deepEqual(validateClawSearch({ pane: "nope", conversation: "" }), {});
});
