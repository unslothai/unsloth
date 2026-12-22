// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The message client with part clients made on request, against assistant-ui's own on the same message:
// the same states, the same identities kept and dropped, the same calls reaching the runtime.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

// Deleting MessageChannel makes tap use setTimeout; a MessageChannel would keep Node's loop alive.
delete (globalThis as { MessageChannel?: unknown }).MessageChannel;
/* eslint-disable @typescript-eslint/no-explicit-any -- drives assistant-ui's untyped internals */
const at = (file: string): Promise<any> => import(`../node_modules/@assistant-ui/${file}`);
const { createResourceRoot, flushResourcesSync, resource } = await at("tap/dist/index.js");
const { withAssistantTapContextProvider } = await at("store/dist/utils/tap-assistant-context.js");
const { getClientIndex } = await at("store/dist/utils/tap-client-stack-context.js");
const { getClientState, tapClientResource } = await at("store/dist/tapClientResource.js");
const { MessageRuntimeImpl } = await at("core/dist/runtime/api/message-runtime.js");
const upstream = (await at("core/dist/store/runtime-clients/message-runtime-client.js")).MessageClient;
const ours = (await import("../src/lib/assistant-ui-message-client.ts")).MessageClient as any;

type Part = Record<string, unknown> & { type: string };
const COMPLETE = { type: "complete" };
const RUNNING = { type: "running" };

function mount(client: any, first: any) {
  let message = first;
  let parts = 0;
  const calls: unknown[] = [];
  const subscribers = new Set<() => void>();
  const subscribe = (f: () => void) => (subscribers.add(f), () => void subscribers.delete(f));
  const thread = {
    getEditComposer: () => undefined,
    addToolResult: (o: unknown) => void calls.push(["result", o]),
    resumeToolCall: (o: unknown) => void calls.push(["resume", o]),
    subscribe: () => () => undefined,
    unstable_on: () => () => undefined,
  };
  const runtime = new MessageRuntimeImpl(
    { path: { ref: "m" }, getState: () => message, subscribe },
    { path: { ref: "t" }, getState: () => thread, subscribe },
  );
  const byIndex = runtime.getMessagePartByIndex;
  runtime.getMessagePartByIndex = (i: number) => (parts++, byIndex(i));
  const Root = resource(() =>
    withAssistantTapContextProvider({ clientRef: { current: null }, emit: () => undefined }, () =>
      tapClientResource(client({ runtime, threadIdRef: { current: "t" } })),
    ),
  );
  const root = createResourceRoot();
  const sub = root.render(Root());
  return {
    calls,
    root,
    partRuntimes: () => parts,
    subscribers: () => subscribers.size,
    proxy: () => sub.getValue().methods,
    state: () => sub.getValue().state,
    set: (next: any) => {
      message = next;
      flushResourcesSync(() => [...subscribers].forEach((f) => f()));
    },
  };
}

const message = (content: Part[], extra: object = {}) => ({
  id: "m1",
  parentId: null,
  role: "assistant",
  status: RUNNING,
  content,
  metadata: { custom: {} },
  ...extra,
});
const text = (t: string): Part => ({ type: "text", text: t });
const tool = (id: string, result?: unknown): Part => ({
  type: "tool-call", toolCallId: id, toolName: "python", args: { code: id }, argsText: id, ...(result === undefined ? {} : { result }),
});

/** Which entries of `now` are the same object as in `before`. */
const kept = (before: unknown[], now: unknown[]) => now.map((v, i) => before.includes(v) && before.indexOf(v) === i);

test("states, kept identities and part clients match assistant-ui's through a random agent reply", () => {
  let seed = 7;
  const random = (n: number) => ((seed = (seed * 48271) % 2147483647), seed % n);
  for (let run = 0; run < 40; run++) {
    let current = message([text("a")]);
    const a = mount(upstream, current);
    const b = mount(ours, current);
    let calls = 0;
    for (let step = 0; step < 40; step++) {
      const content = [...current.content];
      const i = random(content.length || 1);
      const op = random(9);
      if (op === 0) content.push(text(`t${step}`));
      else if (op === 1) content.push(tool(`c${run}_${step}`));
      else if (op === 2 && content.length) {
        const last = content.length - 1;
        content[last] = content[last].type === "text" ? text(`${content[last].text as string}x`) : { ...content[last], result: "done" };
      } else if (op === 3 && content.length > 1) content.splice(i, 1);
      else if (op === 4) content.splice(i, 0, tool(`i${run}_${step}`, "r"));
      else if (op === 5) content.push({ type: "reasoning", text: `r${step}` });
      else if (op === 6 && content.length) content[i] = { ...content[i] };
      const extra = op === 7 ? { status: random(2) ? COMPLETE : RUNNING } : op === 8 ? { metadata: { custom: { step } } } : {};
      current = { ...current, content, ...extra };

      const before = [a, b].map((m) => ({
        parts: m.state().parts as unknown[],
        clients: m.state().parts.map((_: unknown, k: number) => m.proxy().part({ index: k })) as any[],
      }));
      a.set(current);
      b.set(current);
      const [sa, sb] = [a.state(), b.state()];
      assert.deepEqual(sb, sa, `run ${run} step ${step} op ${op}`);
      assert.deepEqual(kept(before[1].parts, sb.parts), kept(before[0].parts, sa.parts), "the same part states are kept");
      const [ca, cb] = [a, b].map((m) => m.state().parts.map((_: unknown, k: number) => m.proxy().part({ index: k })) as any[]);
      assert.deepEqual(kept(before[1].clients, cb), kept(before[0].clients, ca), "the same part clients are kept");
      // A client held from before the update, its part maybe gone, answers as upstream's does.
      before[0].clients.forEach((old, k) => assert.deepEqual(before[1].clients[k].getState(), old.getState()));
      sa.parts.forEach((state: Part, k: number) => {
        assert.equal(getClientState(cb[k]), sb.parts[k]);
        assert.equal(getClientIndex(cb[k]), getClientIndex(ca[k]));
        if (state.type !== "tool-call") return;
        for (const m of [a, b]) {
          const client = m.proxy().part({ toolCallId: state.toolCallId });
          assert.equal(client, m.proxy().part({ index: k }));
          client.addToolResult(`${step}`);
          client.resumeToolCall({ step });
        }
        calls += 2;
      });
      assert.deepEqual(b.calls, a.calls);
    }
    assert.ok(calls > 0, "tool calls were exercised");
    a.root.unmount();
    b.root.unmount();
    assert.equal(b.subscribers(), 0);
  }
});

test("a part nobody asks for costs no client and no subscription", () => {
  const long = message(Array.from({ length: 50 }, (_, i) => (i % 2 ? tool(`c${i}`, "r") : text(`t${i}`))));
  const a = mount(upstream, long);
  const b = mount(ours, long);
  assert.ok(a.partRuntimes() >= 50, "assistant-ui makes one per part");
  assert.equal(b.partRuntimes(), 0);
  assert.ok(b.subscribers() < a.subscribers() / 5, `${b.subscribers()} against ${a.subscribers()} subscriptions`);
  assert.equal(b.proxy().part({ index: 3 }).getState().toolCallId, "c3");
  assert.equal(b.partRuntimes(), 0, "reading a part's state needs no runtime for it");
});

test("what assistant-ui refuses is refused the same way", () => {
  const messages = [upstream, ours].map((client) => {
    const m = mount(client, message([text("a"), tool("c1")]));
    const said: string[] = [];
    for (const ask of [{ index: 2 }, { index: -1 }, { toolCallId: "nope" }]) {
      try {
        m.proxy().part(ask);
      } catch (error) {
        said.push((error as Error).message);
      }
    }
    try {
      m.proxy().part({ index: 0 }).addToolResult("x");
    } catch (error) {
      said.push((error as Error).message);
    }
    const part = m.proxy().part({ index: 0 });
    said.push(JSON.stringify(part), String("then" in part), String(part.then));
    return said;
  });
  assert.equal(messages[0].length, 7);
  assert.deepEqual(messages[1], messages[0]);
});

test("this follows core 0.1.17 and store 0.2.9", () => {
  const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  assert.equal(pkg.dependencies["@assistant-ui/core"], "0.1.17", "re-check assistant-ui-message-client.ts on upgrade");
  assert.equal(pkg.dependencies["@assistant-ui/store"], "0.2.9", "re-check assistant-ui-message-client.ts on upgrade");
});
