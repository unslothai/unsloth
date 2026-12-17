// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { validateClawSearch } from "../src/features/claw/claw-search.ts";
import { isClawCommand } from "../src/features/claw/commands.ts";
import {
  type ClawEventState,
  applyClawEvent,
  openApprovals,
} from "../src/features/claw/events.ts";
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
  return { status: status(), pendingSends: [], commandCards: [], unseen: 0, lastSeq: 10, ...overrides };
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

test("the queue strip follows queue events", () => {
  const queue = [{ inbound_id: "i1", channel: "telegram" as const, text: "hi", files: 0, created_at: 1 }];
  const { state: after } = applyClawEvent(state(), { seq: 11, type: "queue", queue });
  assert.deepEqual(after.status?.queue, queue);
});

test("a saved message clears its pending send and reloads the thread", () => {
  const pendingSends = [
    { clientId: "a", text: "one", files: 0, inboundId: "i1", at: 1 },
    { clientId: "b", text: "two", files: 0, inboundId: null, at: 2 },
  ];
  const result = applyClawEvent(state({ pendingSends }), {
    seq: 11,
    type: "inbound_saved",
    inbound_ids: ["i1"],
  });
  assert.deepEqual(result.state.pendingSends.map((send) => send.clientId), ["b"]);
  assert.deepEqual(result.effects, [{ kind: "historyUpdated" }]);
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
  const composer = readSrc("features/claw/chat/claw-composer.tsx");
  assert.match(composer, /status\?\.turn\.active === true &&\s*!status\.turn\.run_id/);
});

test("the header's meter is the claw's own figure, and every waiting message can be withdrawn", () => {
  const header = readSrc("features/claw/chat/claw-header.tsx");
  assert.match(header, /state\.status\?\.context_tokens/);
  assert.doesNotMatch(header, /meterHost/);
  const composer = readSrc("features/claw/chat/claw-composer.tsx");
  // No channel check around the Remove button: Telegram messages can be withdrawn too.
  assert.doesNotMatch(composer, /item\.channel === "studio" \?/);
  assert.match(composer, /data-claw-unqueue/);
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
