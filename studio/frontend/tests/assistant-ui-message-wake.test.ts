// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { ThreadRuntimeImpl } from "@assistant-ui/core/internal";
/* eslint-disable @typescript-eslint/no-explicit-any -- drives assistant-ui's untyped internals */
const upstream = (ThreadRuntimeImpl.prototype as any)._getMessageRuntime;
await import("../src/lib/assistant-ui-message-wake.ts");
const ours = (ThreadRuntimeImpl.prototype as any)._getMessageRuntime;
const { LocalThreadRuntimeCore } = (await import(
  "../node_modules/@assistant-ui/core/dist/runtimes/local/local-thread-runtime-core.js" as string
)) as any;

const message = (id: string, role: string, text: string) => ({
  id, role, createdAt: new Date(0), content: [{ type: "text", text }], metadata: { custom: {} },
  ...(role === "user" ? { attachments: [] } : { status: { type: "complete", reason: "stop" } }),
});

function thread() {
  const speech = { speak: () => ({ status: { type: "running" }, cancel: () => undefined, subscribe: () => () => undefined }) };
  const core = new LocalThreadRuntimeCore(
    { getModelContext: () => ({}) },
    { adapters: { chatModel: { run: async () => ({ content: [] }) }, feedback: { submit: () => undefined }, speech } },
  );
  const binding = { path: { ref: "t" }, getState: () => core, subscribe: (f: () => void) => core.subscribe(f) };
  const item = { path: { ref: "i" }, getState: () => ({ id: "t", status: "regular" }), subscribe: () => () => undefined };
  return { core, runtime: () => new ThreadRuntimeImpl(binding as any, item as any) as any };
}

/** What React shows: the state read at mount, then again on each wake. */
function mirror(runtime: any, make: unknown) {
  const mounted = new Map<string, { state: any; edit: any; wakes: number; stop: () => void }>();
  return {
    mounted,
    follow(ids: string[]) {
      for (const [id, row] of mounted) {
        if (ids.includes(id)) continue;
        row.stop();
        mounted.delete(id);
      }
      for (const id of ids) {
        if (mounted.has(id)) continue;
        Object.getPrototypeOf(runtime)._getMessageRuntime = make;
        const own = runtime.getMessageById(id);
        const row = { state: own.getState(), edit: own.composer.getState(), wakes: 0, stop: () => undefined };
        const stops = [
          own.subscribe(() => ((row.state = own.getState()), row.wakes++)),
          own.composer.subscribe(() => ((row.edit = own.composer.getState()), row.wakes++)),
        ];
        row.stop = () => void stops.forEach((stop: () => void) => stop());
        mounted.set(id, row);
      }
    },
    shown: () => [...mounted].map(([id, { state, edit }]) => [id, { ...state }, { ...edit }]),
  };
}

test("messages show what upstream shows through a random chat, and a streamed token wakes only the last one", () => {
  let seed = 11;
  const random = (n: number) => ((seed = (seed * 48271) % 2147483647), seed % n);
  const met = new Map<string, number>();
  for (let run = 0; run < 60; run++) {
    const { core, runtime } = thread();
    const [a, b] = [mirror(runtime(), upstream), mirror(runtime(), ours)];
    let made = 0;
    const repo = core.repository;
    const any = () => core.messages[random(core.messages.length)].id as string;
    const settle = () => {
      const ids = core.messages.map((m: any) => m.id);
      a.follow(ids);
      b.follow(ids);
    };
    const link = (parent: string | null, role: string) => {
      const next = message(`m${made++}`, role, "hi");
      repo.addOrUpdateMessage(parent, next);
      repo.resetHead(next.id);
      core._notifySubscribers();
    };
    const write = (id: string, text: string) => {
      const { message: old, parentId } = repo.getMessage(id);
      repo.addOrUpdateMessage(parentId, { ...old, content: [{ type: "text", text }] });
    };
    const steps: Record<string, () => void> = {
      token: () => (write(repo.headId, `t${random(1e6)}`), core._notifySubscribers()),
      toolResult: () => (write(any(), `r${random(1e6)}`), core._notifySubscribers()),
      twoAtOnce: () => (write(any(), `r${random(1e6)}`), steps.token()),
      append: () => link(repo.headId, made % 2 ? "assistant" : "user"),
      sibling: () => link(repo.getMessage(any()).parentId, "assistant"),
      switchBranch: () => {
        const branches = core.getBranches(any());
        core.switchToBranch(branches[random(branches.length)]);
      },
      remove: () => core.messages.length > 2 && (repo.deleteMessage(any()), core._notifySubscribers()),
      edit: () => {
        const id = any();
        if (!core.getEditComposer(id)) core.beginEdit(id);
      },
      typeInEdit: () => core.getEditComposer(any())?.setText(`draft ${random(99)}`),
      cancelEdit: () => core.getEditComposer(any())?.cancel(),
      feedback: () => core.submitFeedback({ messageId: any(), type: random(2) ? "positive" : "negative" }),
      speak: () => core.speak(any()),
      hush: () => core.speech && core.stopSpeaking(),
      importReordered: () => {
        const { headId, messages } = core.export();
        const last = core.messages.at(-1);
        const parents = new Map<string, any>(messages.map((m: any) => [m.message.id, m.parentId]));
        const depth = (id: string | null): number => (id === null ? 0 : 1 + depth(parents.get(id) ?? null));
        messages.sort((x: any, y: any) => depth(x.message.id) - depth(y.message.id) || y.message.id.localeCompare(x.message.id));
        core.import({ headId, messages: messages.map((m: any) => (m.message === last ? { ...m, message: { ...last } } : m)) });
      },
      lateListener: () => {
        const id = any();
        for (const { mounted } of [a, b]) {
          mounted.get(id)?.stop();
          mounted.delete(id);
        }
      },
    };
    link(null, "user");
    link("m0", "assistant");
    settle();
    steps.token();
    const names = Object.keys(steps);
    let before = "";
    for (let step = 0; step < 60; step++) {
      const name = random(2) ? "token" : names[random(names.length)];
      const counts = [...b.mounted].map(([id, row]) => [id, row.wakes] as const);
      const last = core.messages.at(-1).id;
      steps[name]();
      if (name === "token" && before === "token") {
        const woken = counts.filter(([id, wakes]) => b.mounted.get(id)?.wakes !== wakes).map(([id]) => id);
        assert.deepEqual(woken.filter((id) => id !== last), [], `run ${run} step ${step}`);
      }
      assert.deepEqual(new Map(b.shown() as any), new Map(a.shown() as any), `run ${run} step ${step}: ${name}`);
      settle();
      before = name;
      met.set(name, (met.get(name) ?? 0) + 1);
    }
  }
  assert.equal(met.size, 15, [...met.keys()].join());
});

test("a streamed token costs one listener however long the chat, and the thread is let go with the last one", () => {
  const { core, runtime } = thread();
  for (let at = 0; at < 300; at++) core.repository.addOrUpdateMessage(at ? `m${at - 1}` : null, message(`m${at}`, at % 2 ? "assistant" : "user", "hi"));
  const side = mirror(runtime(), ours);
  const idle = core._subscriptions.size;
  side.follow(core.messages.map((m: any) => m.id));
  assert.equal(core._subscriptions.size, idle + 1);
  side.follow([]);
  assert.equal(core._subscriptions.size, idle);
});

test("a listener that joined late hears of the change it missed on the next token, as upstream", () => {
  for (const make of [upstream, ours]) {
    const { core, runtime } = thread();
    for (const id of ["m0", "m1", "m2"]) core.repository.addOrUpdateMessage(core.repository.headId, message(id, "assistant", "hi"));
    const replace = (id: string, text: string) => {
      const { message: old, parentId } = core.repository.getMessage(id);
      core.repository.addOrUpdateMessage(parentId, { ...old, content: [{ type: "text", text }] });
      core._notifySubscribers();
    };
    const shared = runtime();
    mirror(shared, make).follow(["m1", "m2"]);
    replace("m2", "a");
    const late = shared.getMessageById("m0");
    late.getState();
    replace("m0", "missed");
    let heard = 0;
    late.subscribe(() => heard++);
    replace("m2", "b");
    assert.deepEqual([heard, late.getState().content[0].text], [1, "missed"]);
  }
});
