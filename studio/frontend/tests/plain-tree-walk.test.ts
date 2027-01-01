// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type { Node, Parent } from "unist";
import * as library from "unist-util-visit-parents";

import { withoutNodeNames } from "../vite-plugin-plain-tree-walk.ts";

type Walk = typeof library.visitParents;

const file = new URL(import.meta.resolve("unist-util-visit-parents/do-not-use-color"));
const source = readFileSync(new URL("./index.js", file), "utf8");
const plain = withoutNodeNames(source);

const load = async (): Promise<Walk> => {
  const absolute = plain.replace(/(?<=^import .* from )'([^']+)'/gm, (_, id: string) => {
    const url = id.startsWith(".") ? new URL(id, file) : import.meta.resolve(id);
    return JSON.stringify(String(url));
  });
  const url = `data:text/javascript,${encodeURIComponent(absolute)}`;
  return ((await import(url)) as typeof library).visitParents;
};

test("the library still names every node, and only that is taken out", () => {
  assert.match(source, /Object\.defineProperty\(visit, 'name'/);
  assert.doesNotMatch(plain, /defineProperty/);
  const left = new Set(plain.split("\n"));
  const gone = source.split("\n").filter((line) => !left.has(line));
  assert.equal(gone.filter((line) => /return|visitor|parents|offset/.test(line)).length, 0);
});

test("the walk is the same: order, ancestors, skip, exit, jumps, edits", async () => {
  const visitParents = await load();
  let seed = 11;
  const random = (n: number) => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return (seed >>> 16) % n; // the low bits repeat after a few calls
  };
  const grow = (depth: number): Node =>
    depth === 0 || random(3) === 0
      ? ({ type: "text", value: String(random(99)) } as Node)
      : ({
          type: ["root", "element", "strong"][random(3)],
          tagName: "td",
          children: Array.from({ length: random(5) }, () => grow(depth - 1)),
        } as Node);

  const run = (walk: Walk, tree: Node, plan: number[], check: unknown, reverse: boolean) => {
    const seen: string[] = [];
    let step = 0;
    const visitor = (node: Node, ancestors: Parent[]) => {
      seen.push(`${JSON.stringify(node)} < ${ancestors.map((one) => one.type).join()}`);
      if (seen.length > 200) return library.EXIT;
      switch (plan[step++ % plan.length]) {
        case 0:
          return library.SKIP;
        case 1:
          return seen.length > 12 ? library.EXIT : undefined;
        case 2:
          return ancestors.length > 0 ? 1 : undefined;
        case 3:
          ancestors.at(-1)?.children.push({ type: "text" });
          return undefined;
        case 4:
          return [library.SKIP, 2] as [typeof library.SKIP, number];
        default:
          return undefined;
      }
    };
    const call = walk as (...args: unknown[]) => void;
    if (check === undefined) call(tree, visitor, reverse);
    else call(tree, check, visitor, reverse);
    return { seen, tree };
  };

  const checks = [undefined, null, "text", ["td", "element"], { type: "strong" }, (node: Node) => "children" in node];
  for (let i = 0; i < 3000; i++) {
    const tree = grow(4);
    const plan = Array.from({ length: 7 }, () => random(14));
    const check = checks[random(checks.length)];
    const reverse = random(2) === 1;
    assert.deepEqual(
      run(visitParents, structuredClone(tree), plan, check, reverse),
      run(library.visitParents, structuredClone(tree), plan, check, reverse),
    );
  }
});
