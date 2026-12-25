// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type { AssistantClient } from "@assistant-ui/react";
import { createElement } from "react";
import {
  SETTLED_WAKE_MS,
  createSettledRoundGate,
  onlyTailGrew,
  tailRoundStart,
} from "../src/components/assistant-ui/settled-round-gate.ts";
import { sameRound } from "../src/components/assistant-ui/settled-round-props.ts";

const running = { type: "running" };
const done = { type: "complete" };
const think = (text: string, status = done) => ({ type: "reasoning", text, status });
const call = (id: string, result?: unknown) => ({
  type: "tool-call",
  toolCallId: id,
  result,
  status: result === undefined ? running : done,
});
const answer = (text: string) => ({ type: "text", text, status: running });

type Message = Parameters<typeof onlyTailGrew>[0];

function reply(parts: Message["parts"], extra: Record<string, unknown> = {}): Message {
  return {
    id: "reply",
    status: { type: "running" },
    attachments: [],
    parts,
    content: [...parts],
    metadata: { custom: {} },
    ...extra,
  };
}

function fakeRow(first: Message) {
  const listeners = new Set<() => void>();
  let message = first;
  let thread: Record<string, unknown> = {
    isRunning: true,
    composer: { text: "", isEmpty: true, attachments: [] },
    messages: [{ id: "prompt" }, message],
  };
  const client = {
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    on: () => () => {},
    thread: () => ({ getState: () => thread }),
    message: () => ({ getState: () => message }),
  };
  return {
    client: client as unknown as AssistantClient,
    listeners,
    publish(next: Message | null, threadPatch: Record<string, unknown> = {}) {
      if (next) message = next;
      const [prompt] = thread.messages as unknown[];
      thread = { ...thread, messages: next ? [prompt, message] : thread.messages, ...threadPatch };
      for (const listener of listeners) listener();
    },
  };
}

function hear(row: ReturnType<typeof fakeRow>, starts: number[]) {
  const gate = createSettledRoundGate(row.client);
  const heard = starts.map(() => 0);
  const stops = starts.map((start, at) => gate.round(start).subscribe(() => void (heard[at] += 1)));
  return { heard, stop: () => stops.forEach((stop) => stop()) };
}

const rounds = [think("plan"), call("a", "ok"), think("next"), call("b", "ok")];

test("growing text reaches finished rounds once per wake, and the round being written every time", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const row = fakeRow(reply([...rounds, think("so", running)]));
  const { heard, stop } = hear(row, [0, 1, 4]);
  for (let token = 0; token < 6; token += 1) {
    row.publish(reply([...rounds, think(`so ${token}`, running)], { metadata: { custom: { token } } }));
  }
  assert.deepEqual(heard, [0, 0, 6]);
  t.mock.timers.tick(SETTLED_WAKE_MS);
  assert.deepEqual(heard, [1, 1, 6]);
  t.mock.timers.tick(SETTLED_WAKE_MS * 4);
  assert.deepEqual(heard, [1, 1, 6], "nothing new, nothing told");
  stop();
});

test("anything but growing text reaches every round at once, and leaves no late wake", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const row = fakeRow(reply([...rounds, answer("Hi")]));
  const { heard, stop } = hear(row, [0, 3]);
  const changes: [string, Message | null, Record<string, unknown>?][] = [
    ["a part is added", reply([...rounds, answer("Hi"), call("c")])],
    ["a result arrives", reply([...rounds, answer("Hi"), call("c", "ok")])],
    ["the reply ends", reply([...rounds, answer("Hi"), call("c", "ok")], { status: { type: "complete" } })],
    ["the thread stops", null, { isRunning: false }],
  ];
  row.publish(reply([...rounds, answer("Hi there")]));
  assert.deepEqual(heard, [0, 0]);
  for (const [at, [what, next, thread]] of changes.entries()) {
    row.publish(next, thread);
    assert.deepEqual(heard, [at + 1, at + 1], what);
  }
  t.mock.timers.tick(SETTLED_WAKE_MS * 2);
  assert.deepEqual(heard, [4, 4]);
  stop();
});

test("the last subscriber out stops the gate and its timer", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const row = fakeRow(reply([...rounds, answer("Hi")]));
  const { heard, stop } = hear(row, [0, 1]);
  row.publish(reply([...rounds, answer("Hi there")]));
  stop();
  assert.equal(row.listeners.size, 0);
  t.mock.timers.tick(SETTLED_WAKE_MS);
  assert.deepEqual(heard, [0, 0]);
});

test("a round that leaves and comes back, as in strict mode, hears each change once", () => {
  const row = fakeRow(reply([...rounds, answer("Hi")]));
  const gate = createSettledRoundGate(row.client);
  assert.equal(gate.round(0), gate.round(0), "one client per round");
  let heard = 0;
  const listen = () => gate.round(0).subscribe(() => void (heard += 1));
  listen()();
  const stop = listen();
  assert.equal(row.listeners.size, 1);
  row.publish(reply([...rounds, answer("Hi"), call("c")]));
  assert.equal(heard, 1);
  stop();
  stop();
  assert.equal(row.listeners.size, 0);
});

test("only more text in the last part counts as growth", () => {
  const was = reply([...rounds, answer("Hi")]);
  const grew = (parts: Message["parts"], extra?: Record<string, unknown>) => onlyTailGrew(was, reply(parts, extra));
  assert.equal(grew([...rounds, answer("Hi there")]), true);
  assert.equal(grew([...rounds, answer("Hi")], { attachments: [{ id: "x" }] }), false);
  assert.equal(grew([...rounds, answer("  ")]), false, "blank text folds into the round above it");
  assert.equal(grew([...rounds, { ...answer("Hi there"), status: done }]), false);
  assert.equal(grew([think("plan, edited"), ...rounds.slice(1), answer("Hi there")]), false);
  assert.equal(grew([...rounds, answer("Hi there")], { status: { type: "complete" } }), false);
  assert.equal(onlyTailGrew(reply([...rounds, call("c")]), reply([...rounds, call("c")])), false, "a call's arguments");
});

test("a round of several thoughts is written as one", () => {
  assert.equal(tailRoundStart([call("a"), think("x"), think("y")]), 1);
  assert.equal(tailRoundStart([think("x"), answer("y")]), 1);
  assert.equal(tailRoundStart([answer("y")]), 0);
});

test("a round is the same while its parts are", () => {
  const Part = () => null;
  const tools = { by_name: {} };
  const part = (index: number, components: object = { Text: Part, tools }) => createElement(Part, { key: index, index, components } as never);
  const round = (startIndex: number, endIndex: number, children: unknown) => ({ startIndex, endIndex, children }) as never;
  assert.equal(sameRound(round(0, 1, [part(0), part(1)]), round(0, 1, [part(0), part(1)])), true);
  assert.equal(sameRound(round(0, 0, [part(0)]), round(0, 1, [part(0), part(1)])), false);
  assert.equal(sameRound(round(0, 0, [part(0)]), round(0, 0, [part(1)])), false);
  assert.equal(sameRound(round(0, 0, [part(0)]), round(0, 0, [part(0, { Text: Part, tools: {} , extra: 1 })])), false);
  assert.equal(sameRound(round(0, 0, "a"), round(0, 0, "b")), false);
});

test("thinking and tool rounds are both settled rounds", () => {
  const thread = readFileSync(new URL("../src/components/assistant-ui/thread.tsx", import.meta.url), "utf8");
  assert.match(thread, /ReasoningGroup: settledRound\(ReasoningGroup\),/);
  assert.match(thread, /ToolGroup: settledRound\(ToolGroupThenCompaction\),/);
});
