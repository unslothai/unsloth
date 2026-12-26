// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { allJobs, buildTasks } from "../src/features/claw/chat/activity-tasks.ts";
import { runSteps } from "../src/features/claw/chat/task-steps.ts";
import type { ClawConversation, ClawJob, ClawJobs, ClawRun } from "../src/features/claw/types.ts";

const chat = (id: string, at: number, rest: Partial<ClawConversation> = {}) =>
  ({ thread_id: id, created_at: at, updated_at: at, opening: "hi", done: true, ...rest }) as ClawConversation;
const run = (id: string, at: number, rest: Partial<ClawRun> = {}) =>
  ({ id, status: "succeeded", outcome: "finding", started_at: at, thread_id: `t-${id}`, ...rest }) as ClawRun;
const job = (slug: string, last: ClawRun | null, rest: Partial<ClawJob> = {}) =>
  ({ slug, enabled: true, completed: false, running: null, created_at: 1, last_run: last, ...rest }) as ClawJob;

const jobs = [
  job("news", run("n", 6)),
  job("bad", run("b", 4, { status: "failed" })),
  job("busy", run("r", 2), { running: { thread_id: "t-r", run_id: null } }),
  job("over", run("o", 3), { enabled: false, completed: true }),
];
const live = (working: string[], waiting: string[] = []) =>
  ({ live: { working: new Set(working), waiting: new Set(waiting) } });
const build = (rest: Partial<Parameters<typeof buildTasks>[0]> = {}) => {
  const groups = buildTasks({
    chats: [chat("now", 9, { done: false }), chat("b", 5), chat("c", 4)],
    current: "now",
    jobs,
    moreChats: false,
    filter: { status: null, hideScheduled: false },
    ...live([]),
    ...rest,
  });
  return Object.fromEntries(Object.entries(groups).map(([name, list]) => [name, list.map(({ key }) => key)]));
};

test("the current chat and the jobs still set up are current, the rest is earlier", () => {
  assert.deepEqual(build(), {
    attention: ["job:bad"],
    current: ["chat:now", "job:busy", "job:news"],
    earlier: ["chat:b", "chat:c", "job:over"],
  });
  assert.deepEqual(build({ moreChats: true }).earlier, ["chat:b", "chat:c"], "waits for older chats");
  assert.deepEqual(build({ chats: [chat("now", 9)] }).earlier, ["chat:now", "job:over"], "a chat that ended");
});

test("the current chat keeps its place while it replies or waits; a job that waits moves", () => {
  const old = { chats: [chat("now", 1, { done: false }), chat("b", 0)] };
  const idle = build(old);
  assert.equal(idle.current[0], "chat:now", "above jobs that ran after it");
  assert.deepEqual(build({ ...old, ...live(["now"], ["now"]) }), idle);
  assert.deepEqual(build(live([], ["t-n"])).attention, ["job:news", "job:bad"]);
});

test("the filter keeps one group, and a chat nobody wrote in is not a task", () => {
  const only = (status: "attention" | "earlier", rest: Parameters<typeof build>[0] = {}) =>
    Object.values(build({ filter: { status, hideScheduled: status === "earlier" }, ...rest })).flat();
  assert.deepEqual(only("attention", live(["now"], ["now"])), ["chat:now", "job:bad"]);
  assert.deepEqual(only("earlier"), ["chat:b", "chat:c"]);
  const unwritten = chat("now", 9, { done: false, opening: null, titled: false });
  assert.deepEqual(Object.values(build({ jobs: [], chats: [unwritten] })).flat(), []);
});

test("the heartbeat is a job, and is left out until it is turned on or has run", () => {
  const beat = { enabled: false, every_minutes: 30, next_run_at: null, running: null, last_run: null };
  for (const [change, shown] of [
    [{}, []],
    [{ enabled: true }, [["heartbeat", false]]],
    [{ last_run: run("h", 1) }, [["heartbeat", true]]],
  ] as const) {
    const listed = allJobs({ jobs: [], heartbeat: { ...beat, ...change } } as unknown as ClawJobs);
    assert.deepEqual(listed.map((one) => [one.slug, one.completed]), shown);
  }
});

test("runs read oldest first, with quiet ones in a row as one step", () => {
  const quiet = { outcome: "nothing" };
  const list = [run("4", 4), run("3", 3, quiet), run("2", 2, quiet), run("1", 1, { status: "failed" })];
  assert.deepEqual(runSteps(list).map((step) => [step.run.id, step.count]), [["1", 1], ["3", 2], ["4", 1]]);
});
