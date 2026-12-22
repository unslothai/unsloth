// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/*
 * tap's memo, ref and const hooks without the parts of a reducer they never use. Upstream 0.5.10 builds
 * all three on `tapReducer`, so each one allocates a dispatch closure, two scopes and a Set for updates
 * that can never arrive. assistant-ui runs about 18 of them per message part, mounted or not: 137,000 in
 * a 600-turn chat. Commit, rollback and strict-mode double calls follow upstream.
 */

import { isDevelopment } from "../../node_modules/@assistant-ui/tap/dist/core/helpers/env.js";
import { getCurrentResourceFiber } from "../../node_modules/@assistant-ui/tap/dist/core/helpers/execution-context.js";
import { markCellDirty } from "../../node_modules/@assistant-ui/tap/dist/core/helpers/root.js";
import type { tapConst as upstreamConst } from "../../node_modules/@assistant-ui/tap/dist/hooks/tap-const.js";
import { depsShallowEqual } from "../../node_modules/@assistant-ui/tap/dist/hooks/utils/depsShallowEqual.js";
import { tapHook } from "../../node_modules/@assistant-ui/tap/dist/hooks/utils/tapHook.js";

type Memoized = { value: unknown; deps: readonly unknown[] };

/** Shared by every cell: these hooks never queue an update, and root.js only clears the queue. */
const NO_UPDATES: ReadonlySet<never> & { clear: () => void } = new Set<never>();

/** The fields root.js commits and rolls back. */
class Cell {
  type = "reducer" as const;
  queue = NO_UPDATES;
  dirty = false;
  workInProgress: unknown;
  current: unknown;
  constructor(initial: unknown) {
    this.workInProgress = initial;
    this.current = initial;
  }
}

const newMemoCell = () => new Cell(null);

export function tapMemo<T>(fn: () => T, deps: readonly unknown[]): T {
  const fiber = getCurrentResourceFiber();
  const cell = tapHook("reducer", newMemoCell as never) as unknown as Cell;
  const previous = cell.workInProgress as Memoized | null;
  if (previous !== null && depsShallowEqual(previous.deps, deps)) return previous.value as T;
  const value = fn();
  if (isDevelopment && fiber.devStrictMode) void fn();
  markCellDirty(fiber, cell as never);
  cell.workInProgress = { value, deps } satisfies Memoized;
  return value;
}

/** Upstream also takes the dependency list its lint rule wants, and ignores it too. */
export const tapConst = (<T>(getValue: T | (() => T)): T => {
  const cell = tapHook("reducer", (() => {
    if (typeof getValue !== "function") return new Cell(getValue);
    const value = (getValue as () => T)();
    if (isDevelopment && getCurrentResourceFiber().devStrictMode) void (getValue as () => T)();
    return new Cell(value);
  }) as never) as unknown as Cell;
  return cell.workInProgress as T;
}) as typeof upstreamConst;

export function tapRef<T>(initialValue?: T): { current: T | undefined } {
  const cell = tapHook("reducer", (() => new Cell({ current: initialValue })) as never) as unknown as Cell;
  return cell.workInProgress as { current: T | undefined };
}
