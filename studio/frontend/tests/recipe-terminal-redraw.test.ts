// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { groupLogLines, createLogBase } from "../src/lib/log-lines.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Node = { type: unknown; props: Record<string, unknown>; key?: string };

const view = readSrc(
  "features/recipe-studio/components/executions/execution-overview-tab.tsx",
);

test("a log line keeps its number when older lines are cut, whatever the batch", () => {
  const base = createLogBase();
  const all = Array.from({ length: 1700 }, (_, k) => `line ${k % 7} ${k}`);
  const numbers = new Map<string, number>();
  for (let end = 1400; end <= all.length; end += (end % 5) + 1) {
    const lines = all.slice(Math.max(0, end - 1500), end);
    const from = base(lines);
    assert.equal(base(lines), from, "drawing twice changes nothing");
    lines.forEach((line, i) => {
      assert.equal(numbers.get(line) ?? from + i, from + i, line);
      numbers.set(line, from + i);
    });
  }
});

test("a log of equal lines and another run's log are numbered without a clash", () => {
  const base = createLogBase();
  assert.equal(base(["a", "a", "a"]), 0);
  assert.equal(base(["a", "a", "b"]), 1);
  assert.equal(base(["x", "y"]), 0, "another log starts again");
  assert.equal(base([]), 0);
  assert.equal(base(["x"]), 0);
});

test("a new line of a full terminal draws only the first and the last block", () => {
  let draws = 0;
  type Block = (props: { start: number; lines: string[] }) => Node;
  let kept: unknown;
  const { ExecutionOverviewTab } = loadWithStubs<{
    ExecutionOverviewTab: (props: object) => Node;
  }>(
    new URL(
      "../src/features/recipe-studio/components/executions/execution-overview-tab.tsx",
      import.meta.url,
    ),
    {
      react: {
        memo: (component: Block, same: (a: object, b: object) => boolean) =>
          Object.assign(component, { same }),
        useMemo: (make: () => unknown) => make(),
        useState: (make: () => unknown) => [(kept ??= make())],
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "@/components/ui/badge": {},
      "@/components/ui/table": {},
      "@/lib/log-lines": { createLogBase, groupLogLines },
      "../../executions/execution-helpers": { isExecutionInProgress: () => true },
      "./executions-view-helpers": { formatMetricValue: String },
    },
  );
  const blocks = (lines: string[]) => {
    const found: Node[] = [];
    const walk = (node: unknown): void => {
      if (Array.isArray(node)) return node.forEach(walk);
      const element = node as Node | null;
      if (!element?.props) return;
      if (element.type instanceof Function) found.push(element);
      walk(element.props.children);
    };
    walk(
      ExecutionOverviewTab({
        execution: { status: "active" },
        showSummaryCards: false,
        terminalLines: lines,
      }),
    );
    return found;
  };
  const all = Array.from({ length: 1501 }, (_, k) => `[10:00:00 AM] [INFO] ${k}`);
  const before = blocks(all.slice(0, 1500));
  const after = blocks(all.slice(1));
  const rows = after.flatMap((block) => {
    const drawn = (block.type as Block)(block.props as never);
    return (drawn.props.children as Node[]).map((row) => row.props.children);
  });
  assert.deepEqual(rows, all.slice(1), "same lines, same order");
  for (const block of after) {
    const place = (node: Node) => Math.floor((node.props.start as number) / 100);
    const was = before.find((old) => place(old) === place(block));
    const { same } = block.type as unknown as { same: (a: object, b: object) => boolean };
    if (!was || !same(was.props, block.props)) draws += 1;
  }
  assert.equal(after.length, 16);
  assert.equal(draws, 2);
  assert.match(view, /overflowAnchor: "none"/, "cut lines must not move a view that is scrolled up");
});
