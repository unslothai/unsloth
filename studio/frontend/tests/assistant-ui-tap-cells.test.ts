// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The memo, ref and const hooks without reducer machinery, and fibers with arrays cut to size, against
// tap's own: the same values, identities and recomputations through commits and discarded renders.

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

// Deleting MessageChannel makes tap use setTimeout; a MessageChannel would keep Node's loop alive.
delete (globalThis as { MessageChannel?: unknown }).MessageChannel;
/* eslint-disable @typescript-eslint/no-explicit-any -- drives assistant-ui's untyped internals */
const at = (file: string): Promise<any> => import(`../node_modules/@assistant-ui/tap/dist/${file}`);
const tap = await at("index.js");
const upstreamFiber = await at("core/ResourceFiber.js");
const { commitRoot, createResourceFiberRoot, setRootVersion } = await at("core/helpers/root.js");
const cells: any = await import("../src/lib/assistant-ui-tap-cells.ts");
const ourFiber: any = await import("../src/lib/assistant-ui-tap-fiber.ts");
const { ASSISTANT_UI_INNER, assistantUiInner } = await import("../vite-plugin-assistant-ui-inner.ts");

type Hooks = { tapMemo: any; tapRef: any; tapConst: any };

function harness(hooks: Hooks, fibers: any, strict: "root" | null) {
  const log: string[] = [];
  let made = 0;
  let set: (v: number) => void = () => undefined;
  const root = createResourceFiberRoot((cb: () => boolean) => void (cb() && version++));
  let version = 0;
  const type = tap.resource(({ a, b }: { a: number; b: number }) => {
    const [state, setState] = tap.tapState(0);
    set = setState;
    const ref = hooks.tapRef(a);
    const constant = hooks.tapConst(() => ({ made: ++made }), []);
    const plain = hooks.tapConst("plain", []);
    const memo = hooks.tapMemo(() => (log.push(`memo ${a} ${state}`), { sum: a + state }), [a, state]);
    const nothing = hooks.tapMemo(() => undefined, [b]);
    tap.tapEffect(() => (log.push(`effect ${memo.sum}`), () => void log.push(`cleanup ${memo.sum}`)), [memo]);
    return { ref, constant, plain, memo, nothing };
  });
  const fiber = fibers.createResourceFiber(type, root, undefined, strict);
  return {
    log,
    fiber,
    setState: (v: number) => set(v),
    render: (props: object) => (setRootVersion(root, version), fibers.renderResourceFiber(fiber, props)),
    commit: (result: any) => (commitRoot(root), fibers.commitResourceFiber(fiber, result)),
    unmount: () => fibers.unmountResourceFiber(fiber),
    /** As React does when it drops a render: the next one starts from the committed version. */
    discard: () => (version++, setRootVersion(root, version), version--, setRootVersion(root, version)),
  };
}

for (const strict of ["root", null] as const) {
  test(`values, identities and recomputations match tap's${strict ? " in strict mode" : ""}`, () => {
    let seed = 11;
    const random = (n: number) => ((seed = (seed * 48271) % 2147483647), seed % n);
    for (let run = 0; run < 50; run++) {
      const pair = [harness(tap, upstreamFiber, strict), harness(cells, ourFiber, strict)];
      const last: any[] = [undefined, undefined];
      let props = { a: 0, b: 0 };
      for (let step = 0; step < 25; step++) {
        const op = random(6);
        if (op === 0) props = { ...props, a: random(3) };
        if (op === 1) props = { ...props, b: random(3) };
        if (op === 2 && step > 0) {
          const v = random(3);
          pair.forEach((h) => h.setState(v));
        }
        const results = pair.map((h) => h.render(props));
        const seen = results.map((r, i) => {
          const o = r.output;
          const was = last[i];
          return {
            sum: o.memo.sum, ref: o.ref.current, plain: o.plain, nothing: o.nothing, made: o.constant.made,
            same: was && [o.memo === was.memo, o.ref === was.ref, o.constant === was.constant],
          };
        });
        assert.deepEqual(seen[1], seen[0], `run ${run} step ${step} op ${op}`);
        if (op === 3 && step > 0) pair.forEach((h) => h.discard());
        else pair.forEach((h, i) => (h.commit(results[i]), (last[i] = results[i].output)));
        assert.deepEqual(pair[1].log, pair[0].log, `run ${run} step ${step} op ${op}`);
      }
      pair.forEach((h) => h.unmount());
      assert.deepEqual(pair[1].log, pair[0].log);
    }
  });
}

test("a hook count that changes between renders is still refused", () => {
  for (const [hooks, fibers] of [[tap, upstreamFiber], [cells, ourFiber]]) {
    const type = tap.resource(({ n }: { n: number }) => Array.from({ length: n }, () => hooks.tapRef(0)));
    for (const [first, then] of [[1, 2], [2, 1]]) {
      const fiber = fibers.createResourceFiber(type, createResourceFiberRoot(() => undefined), undefined, null);
      fibers.renderResourceFiber(fiber, { n: first });
      assert.throws(() => fibers.renderResourceFiber(fiber, { n: then }), /Rendered/);
    }
  }
});

test("a memo, ref or const holds no dispatch and no queue of its own", () => {
  const type = tap.resource(() => (cells.tapMemo(() => 1, []), cells.tapRef(1), cells.tapConst(1, []), null));
  const fiber = ourFiber.createResourceFiber(type, createResourceFiberRoot(() => undefined), undefined, null);
  ourFiber.renderResourceFiber(fiber, {});
  assert.equal(fiber.cells.length, 3);
  assert.equal(new Set(fiber.cells.map((c: any) => c.queue)).size, 1, "one shared empty queue");
  assert.ok(fiber.cells.every((c: any) => !("dispatch" in c) && c.queue.size === 0));
});

test("every import of a replaced file inside assistant-ui resolves to its stand-in, and nothing else does", () => {
  const packages = fileURLToPath(new URL("../node_modules/@assistant-ui/", import.meta.url));
  const found = new Set<string>();
  for (const name of ["tap", "core", "store", "react"]) {
    for (const file of readdirSync(`${packages}${name}/dist`, { recursive: true, encoding: "utf8" })) {
      if (!file.endsWith(".js")) continue;
      const source = [...ASSISTANT_UI_INNER.keys()][0].split("/tap/dist/")[0];
      const importer = `${source}/${name}/dist/${file.replaceAll("\\", "/")}`;
      for (const [, id] of readFileSync(importer, "utf8").matchAll(/from "(\.[^"]+)"/g)) {
        const target = new URL(id, `file://${importer.startsWith("/") ? "" : "/"}${importer}`).pathname;
        const expected = [...ASSISTANT_UI_INNER].find(([original]) => target.endsWith(original))?.[1];
        assert.equal(assistantUiInner(id, importer), expected, `${id} from ${importer}`);
        assert.equal(assistantUiInner(id, importer.replaceAll("/", "\\")), expected, "with Windows separators");
        if (expected) found.add(expected);
      }
    }
  }
  assert.equal(found.size, new Set(ASSISTANT_UI_INNER.values()).size, "every stand-in is reached");
  const own = fileURLToPath(new URL("../src/lib/assistant-ui-tap-fiber.ts", import.meta.url));
  assert.equal(assistantUiInner("../../node_modules/@assistant-ui/tap/dist/core/ResourceFiber.js", own), undefined);
});
