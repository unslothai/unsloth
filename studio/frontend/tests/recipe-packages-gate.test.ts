// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  type PackagesAction,
  type PackagesStatus,
  createPackagesGate,
  packagesPercent,
} from "../src/features/recipe-studio/utils/packages-gate.ts";

const running: PackagesStatus = {
  installed: false,
  state: "running",
  phase: "downloading",
  packages: ["duckdb"],
  done: 1,
  total: 2,
};
const failed: PackagesStatus = {
  installed: false,
  state: "failed",
  reason: "offline",
};
const done: PackagesStatus = { installed: true, state: "done" };

const missing = () =>
  Response.json(
    { detail: { code: "data_recipes_installing", message: "Installing." } },
    { status: 503 },
  );

function setup(answers: (PackagesStatus | Error)[]) {
  const asked: PackagesAction[] = [];
  const shown: (PackagesStatus | null)[] = [];
  let sent = 0;
  const gate = createPackagesGate({
    ask: async (action) => {
      asked.push(action);
      const next = answers.shift() ?? running;
      if (next instanceof Error) throw next;
      return next;
    },
    show: (status) => shown.push(status),
    refusal: () => "not installed",
    sleep: () => new Promise((resolve) => setTimeout(resolve, 0)),
  });
  // The server has them once the last answer was read.
  const request = async () => {
    sent += 1;
    return sent === 1 ? missing() : Response.json({ valid: true });
  };
  return { gate, request, asked, shown, sent: () => sent };
}

const until = async (check: () => boolean) => {
  for (let i = 0; i < 500 && !check(); i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
  assert.ok(check());
};

test("a request waits for the install and is then sent again", async () => {
  const { gate, request, shown, sent } = setup([
    running,
    new Error("busy"),
    done,
  ]);
  const response = await gate.send(request);
  assert.deepEqual(await response.json(), { valid: true });
  assert.equal(sent(), 2);
  assert.ok(shown.includes(running));
  assert.equal(shown.at(-1), null);
});

test("other answers pass through untouched", async () => {
  const { gate, asked } = setup([]);
  const busy = Response.json({ detail: "GPU busy" }, { status: 503 });
  assert.equal(await gate.send(async () => busy), busy);
  assert.deepEqual(await busy.json(), { detail: "GPU busy" });
  assert.deepEqual(asked, []);
});

test("after a failure, Try again installs and goes on with the request", async () => {
  const { gate, request, asked, shown } = setup([failed, running, done]);
  const answer = gate.send(request);
  await until(() => shown.at(-1)?.state === "failed");
  assert.equal(shown.at(-1)?.reason, "offline");
  gate.retry();
  assert.equal((await answer).status, 200);
  assert.deepEqual(asked, ["packages", "packages/install", "packages"]);
});

test("Cancel stops the install and fails the request with a clear text", async () => {
  const { gate, request, asked, shown } = setup([running]);
  const answer = gate.send(request);
  await until(() => shown.includes(running));
  gate.cancel();
  await assert.rejects(answer, /not installed/);
  assert.ok(asked.includes("packages/cancel"));
  assert.equal(shown.at(-1), null);
});

test("two requests share one wait", async () => {
  const { gate, asked } = setup([running, done]);
  const sent = [0, 0];
  const request = (index: number) => async () => {
    sent[index] += 1;
    return sent[index] === 1 ? missing() : Response.json({});
  };
  await Promise.all([gate.send(request(0)), gate.send(request(1))]);
  assert.deepEqual(asked, ["packages", "packages"]);
});

test("the bar moves with the downloads", () => {
  const phases: PackagesStatus[] = [
    { ...running, phase: "preparing" },
    { ...running, done: 0 },
    running,
    { ...running, phase: "installing" },
  ];
  const values = phases.map(packagesPercent);
  assert.deepEqual(values, [...values].sort((a, b) => a - b));
  assert.equal(new Set(values).size, 4);
});
