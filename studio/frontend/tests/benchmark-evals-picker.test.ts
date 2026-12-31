// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { modelPickRequests } from "../src/features/chat/api/model-pick-requests.ts";

type Api = Parameters<typeof modelPickRequests>[0];
type Account = NonNullable<Parameters<typeof modelPickRequests>[1]>;

function picker() {
  let current = true;
  const sent: string[] = [];
  const active = () => current;
  const request: Account["request"] = async (path) => {
    if (!active()) throw new Error("Account changed");
    sent.push(String(path));
    return new Response("{}");
  };
  const swap = () => { current = false; };
  let afterPrompt = () => {};
  const send = async (name: string, transport: Account["request"]) => {
    await Promise.resolve();
    afterPrompt();
    await transport(name);
    return {};
  };
  const api = {
    fetchGgufStagedMetadata: (_: unknown, transport: Account["request"]) => send("metadata", transport),
    validateModel: (_: unknown, opts: Account) => send("validate", opts.request),
    unloadModel: (_: unknown, _headers: unknown, transport: Account["request"]) => send("unload", transport),
    loadModel: (payload: { model_path: string }, opts: Account) => send(payload.model_path, opts.request),
  } as unknown as Api;
  const bound = modelPickRequests(api, { active, request });
  const target = { model_path: "target" } as Parameters<Api["loadModel"]>[0];
  const steps = [
    () => bound.fetchGgufStagedMetadata({ model_path: "target" }),
    () => bound.validateModel(target),
    () => bound.unloadModel({ model_path: "previous" }),
    () => bound.loadModel(target),
    () => bound.loadModel({ ...target, model_path: "rollback" }),
  ];
  return { api, sent, steps, swap, switchDuringPrompt: () => { afterPrompt = swap; } };
}

test("the same account can load and restore, ordinary Chat keeps its own calls", async () => {
  const { api, steps, sent } = picker();
  assert.equal(modelPickRequests(api), api);
  for (const step of steps) await step();
  assert.deepEqual(sent, ["metadata", "validate", "unload", "target", "rollback"]);
});

test("switching accounts during a prompt prevents the next send, including rollback", async () => {
  for (let i = 0; i < 5; i++) {
    const { steps, sent, switchDuringPrompt } = picker();
    switchDuringPrompt();
    await assert.rejects(steps[i](), /Account changed/);
    assert.deepEqual(sent, []);
  }
});

test("a stale response cannot be adopted or trigger a rollback", async () => {
  const { steps, sent, swap } = picker();
  const load = steps[3]();
  await Promise.resolve();
  swap();
  await assert.rejects(load, /account changed/);
  await assert.rejects(steps[4](), /account changed/);
  assert.deepEqual(sent, ["target"]);
});
