// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";
import ts from "./helpers/typescript.mjs";
import { readLimitedBlob } from "../src/lib/read-limited-blob.ts";

import { readSrc } from "./helpers/kit.ts";

type Load = { status: string; url?: string; blob?: Blob; tooLarge?: boolean };

function imageHook() {
  const source = readSrc("components/assistant-ui/use-sandbox-image.ts");
  const code = ts.transpileModule(source.replace(/^import .*$/gm, ""), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
  const slots: unknown[] = [];
  const effects: { deps: unknown[]; cleanup?: () => void }[] = [];
  const pending: (() => void)[] = [];
  const requests: {
    signal: AbortSignal;
    resolve: (response: unknown) => void;
  }[] = [];
  const live = new Set<string>();
  let cursor = 0;
  let serial = 0;
  const context = {
    exports: {} as {
      useSandboxImage: (
        url: string | null,
        type?: string,
        maxBytes?: number,
      ) => { state: Load };
    },
    AbortController,
    isLaterVersion: () => false,
    readLimitedBlob,
    URL: {
      createObjectURL: () => {
        const url = `blob:${++serial}`;
        live.add(url);
        return url;
      },
      revokeObjectURL: (url: string) => {
        live.delete(url);
      },
    },
    useRef: () => {
      const i = cursor++;
      return slots[i] ?? (slots[i] = { current: null });
    },
    useState: (initial: unknown) => {
      const i = cursor++;
      if (!(i in slots))
        slots[i] = typeof initial === "function" ? initial() : initial;
      return [
        slots[i],
        (value: unknown) => {
          slots[i] = value;
        },
      ];
    },
    useEffect: (fn: () => (() => void) | undefined, deps: unknown[]) => {
      const i = cursor++;
      if (
        !effects[i] ||
        deps.some((value, j) => value !== effects[i].deps[j])
      ) {
        pending.push(() => {
          effects[i]?.cleanup?.();
          effects[i] = { deps, cleanup: fn() };
        });
      }
    },
    authFetch: (_url: string, init: { signal: AbortSignal }) =>
      new Promise((resolve) => {
        requests.push({ signal: init.signal, resolve });
      }),
  };
  runInNewContext(code, context);
  return {
    live,
    requests,
    render(url: string | null, maxBytes?: number) {
      cursor = 0;
      return context.exports.useSandboxImage(url, undefined, maxBytes).state;
    },
    commit() {
      while (pending.length) pending.shift()!();
    },
    unmount() {
      effects.forEach((effect) => effect.cleanup?.());
    },
  };
}

const flush = async () => {
  for (let i = 0; i < 8; i++) await Promise.resolve();
};
const imageBlob = { type: "image/png" };
const response = { ok: true, blob: async () => imageBlob };

for (const declared of [100, 1, null]) {
  test(`a preview cancels an oversized response with Content-Length ${declared}`, async () => {
    const hook = imageHook();
    hook.render("A", 4);
    hook.commit();
    let reads = 0;
    let cancelled = false;
    const stream = new ReadableStream(
      {
        pull(controller) {
          reads++;
          controller.enqueue(new Uint8Array(3));
        },
        cancel() {
          cancelled = true;
        },
      },
      { highWaterMark: 0 },
    );
    hook.requests[0].resolve(
      new Response(stream, {
        headers:
          declared === null ? {} : { "Content-Length": String(declared) },
      }),
    );
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(hook.render("A", 4).tooLarge, true);
    assert.equal(reads, declared === 100 ? 0 : 2);
    assert.equal(cancelled, true);
    assert.equal(stream.locked, false);
    assert.equal(hook.live.size, 0);
    hook.unmount();
  });
}

test("leaving a preview during a read aborts the request; a smaller next image still loads", async () => {
  const hook = imageHook();
  hook.render("A", 4);
  hook.commit();
  const { signal } = hook.requests[0];
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(new Uint8Array(2));
      signal.addEventListener("abort", () => controller.error(signal.reason));
    },
  });
  hook.requests[0].resolve(new Response(stream));
  await flush();
  assert.equal(stream.locked, true);
  hook.render("B", 4);
  hook.commit();
  assert.equal(signal.aborted, true);
  hook.requests[1].resolve(
    new Response("okay", { headers: { "Content-Type": "image/png" } }),
  );
  await new Promise((resolve) => setTimeout(resolve, 0));
  const current = hook.render("B", 4);
  assert.equal(stream.locked, false);
  assert.equal(current.status, "loaded");
  assert.equal(current.blob?.type, "image/png");
  assert.equal(await current.blob?.text(), "okay");
  assert.equal(hook.live.size, 1);
  hook.unmount();
  assert.equal(hook.live.size, 0);
});

for (const previous of ["loaded", "failed"] as const) {
  test(`A to B to A does not reuse a cancelled ${previous} result`, async () => {
    const hook = imageHook();
    hook.render("A");
    hook.commit();
    hook.requests[0].resolve(previous === "loaded" ? response : { ok: false });
    await flush();
    const old = hook.render("A");
    assert.equal(old.status, previous);
    const pendingB = hook.render("B");
    assert.equal(pendingB.status, "idle");
    assert.equal(pendingB.blob, undefined);
    hook.commit();
    assert.equal(hook.requests[0].signal.aborted, true);
    assert.equal(hook.live.size, 0);
    assert.equal(
      hook.render("A").status,
      "idle",
      "a cancelled generation must not render during a fresh retry",
    );
    hook.commit();
    hook.requests[1].resolve({ ok: false });
    await flush();
    assert.equal(
      hook.render("A").status,
      "idle",
      "late B must not replace pending A",
    );
    hook.requests[2].resolve(response);
    await flush();
    const current = hook.render("A");
    assert.equal(current.status, "loaded");
    assert.equal(current.blob, imageBlob, "downloads reuse the fetched bytes");
    assert.ok(current.url && hook.live.has(current.url));
    assert.notEqual(current.url, old.url);
    hook.unmount();
    assert.equal(hook.live.size, 0);
  });
}
