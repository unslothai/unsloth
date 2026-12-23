// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { allJobs, buildTasks } from "../src/features/claw/chat/activity-tasks.ts";
import { headline, runSteps, shorten } from "../src/features/claw/chat/task-steps.ts";
import type { ClawConversation, ClawJob, ClawJobs, ClawRun } from "../src/features/claw/types.ts";

const chat = (id: string, at: number, rest: Partial<ClawConversation> = {}) =>
  ({ thread_id: id, created_at: at, updated_at: at, opening: "hi", done: true, ...rest }) as ClawConversation;
const run = (id: string, at: number, rest: Partial<ClawRun> = {}) =>
  ({ id, status: "succeeded", outcome: "finding", started_at: at, thread_id: `t-${id}`, ...rest }) as ClawRun;
const job = (slug: string, last: ClawRun | null, rest: Partial<ClawJob> = {}) =>
  ({ slug, enabled: true, completed: false, running: null, created_at: 1, last_run: last, ...rest }) as ClawJob;

const failed = job("bad", run("b", 4, { status: "failed" }));
const jobs = [job("news", run("n", 6)), failed, job("busy", run("r", 2), { running: { thread_id: "t-r", run_id: null } }), job("over", run("o", 3), { enabled: false, completed: true })];
const build = (rest: Partial<Parameters<typeof buildTasks>[0]> = {}) => {
  const groups = buildTasks({
    chats: [chat("now", 9, { done: false }), chat("b", 5), chat("c", 4)],
    current: "now",
    jobs,
    moreChats: false,
    filter: { status: null, hideScheduled: false },
    live: { working: new Set(), waiting: new Set() },
    ...rest,
  });
  return Object.fromEntries(Object.entries(groups).map(([name, list]) => [name, list.map(({ key }) => key)]));
};

test("the current chat and the jobs still set up are current, the rest is earlier", () => {
  const idle = { attention: ["job:bad"], current: ["chat:now", "job:busy", "job:news"], earlier: ["chat:b", "chat:c", "job:over"] };
  assert.deepEqual(build(), idle);
  assert.deepEqual(build({ moreChats: true }).earlier, ["chat:b", "chat:c"], "waits for older chats");
  const marked = build({ chats: [chat("now", 9), chat("b", 5)] });
  assert.deepEqual([marked.current, marked.earlier], [["job:busy", "job:news"], ["chat:now", "chat:b", "job:over"]]);
});

test("the current chat keeps its place while it replies, waits for an approval and ends", () => {
  const live = (working: string[], waiting: string[] = []) => ({ working: new Set(working), waiting: new Set(waiting) });
  const old = { chats: [chat("now", 1, { done: false }), chat("b", 0)] };
  const idle = build(old);
  assert.equal(idle.current[0], "chat:now", "above jobs that ran after it");
  assert.deepEqual(build({ ...old, live: live(["now"]) }), idle);
  assert.deepEqual(build({ ...old, live: live(["now"], ["now"]) }), idle);
  assert.deepEqual(build({ live: live([], ["t-n"]) }).attention, ["job:news", "job:bad"], "a job that waits does move");
});

test("the filter keeps one group, and a chat nobody wrote in is not a task", () => {
  const only = (status: "attention" | "current" | "earlier", rest: Parameters<typeof build>[0] = {}, hideScheduled = false) =>
    Object.values(build({ filter: { status, hideScheduled }, ...rest })).flat();
  assert.deepEqual(only("attention"), ["job:bad"]);
  assert.deepEqual(only("attention", { live: { working: new Set(["now"]), waiting: new Set(["now"]) } }), ["chat:now", "job:bad"]);
  assert.deepEqual(only("current"), ["chat:now", "job:busy", "job:news"]);
  assert.deepEqual(only("earlier", {}, true), ["chat:b", "chat:c"]);
  const unwritten = build({ jobs: [], chats: [chat("now", 9, { done: false, opening: null, titled: false })] });
  assert.deepEqual(Object.values(unwritten).flat(), []);
});

test("the heartbeat is a job, and is left out until it is turned on or has run", () => {
  const beat = { enabled: false, every_minutes: 30, next_run_at: null, running: null, last_run: null };
  const shown = (heartbeat: object) => allJobs({ jobs: [], heartbeat } as unknown as ClawJobs).map((one) => [one.slug, one.completed]);
  assert.deepEqual(shown(beat), []);
  assert.deepEqual(shown({ ...beat, enabled: true }), [["heartbeat", false]]);
  assert.deepEqual(shown({ ...beat, last_run: run("h", 1) }), [["heartbeat", true]]);
});

test("runs read oldest first, with quiet ones in a row as one step", () => {
  const quiet = { outcome: "nothing" };
  const list = [run("5", 5), run("4", 4, quiet), run("3", 3, quiet), run("2", 2, { status: "failed" }), run("1", 1, quiet)];
  assert.deepEqual(
    runSteps(list).map((step) => [step.run.id, step.count]),
    [["1", 1], ["2", 1], ["4", 2], ["5", 1]],
  );
});

test("a message becomes a short title and the rest", () => {
  assert.deepEqual(headline("**Two emails**, both from Ana. She asks about [the notes](x).\n- One\n- Two"), {
    title: "Two emails, both from Ana",
    rest: "She asks about the notes. One Two",
  });
  assert.deepEqual(headline("21:14 UTC: one new complaint"), { title: "21:14 UTC: one new complaint", rest: "" });
  const long = headline("word ".repeat(40));
  assert.ok(long.title.length <= 91 && long.title.endsWith("…") && long.rest.startsWith("word"));
  assert.deepEqual(headline(null), { title: "", rest: "" });
  assert.equal(shorten("How are you? What's new?"), "How are you? What's new?");
});
