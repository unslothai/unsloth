// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hundreds of cards or rows built in one go froze the page for over a second. The first ones and those near the
// window are built at once; the rest in idle time a few at a time, so the page ends up the same, or once near.

import { type RefObject, startTransition, useEffect, useState } from "react";
import { scheduleQuietIdleTask } from "./schedule-idle-task";

/** Cards that fill a large window. */
const FIRST = 60;
const PER_TURN = 36;
const NEAR = "800px 0px";

type Entry = [Element, { order: number; build: () => void; idle: boolean }];
const inOrder = ([, a]: Entry, [, b]: Entry) => a.order - b.order;
const waiting = new Map<Entry[0], Entry[1]>();
const forIdleTime = () => [...waiting].filter(([, entry]) => entry.idle);
let near: IntersectionObserver | undefined;
let cancelTurn: (() => void) | undefined;

function scroller(element: Element): Element | null {
  for (let at = element.parentElement; at; at = at.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(at).overflowY)) return at;
  }
  return null;
}

function buildNow(elements: Iterable<Element>): void {
  for (const element of elements) {
    const entry = waiting.get(element);
    leave(element);
    entry?.build();
  }
}

function leave(element: Element): void {
  waiting.delete(element);
  near?.unobserve(element);
  if (waiting.size > 0) return;
  near?.disconnect();
  near = undefined;
  cancelTurn?.();
  cancelTurn = undefined;
}

function planTurn(): void {
  cancelTurn = scheduleQuietIdleTask(() => {
    cancelTurn = undefined;
    const next = forIdleTime().sort(inOrder).slice(0, PER_TURN);
    startTransition(() => buildNow(next.map(([element]) => element)));
    if (forIdleTime().length > 0) planTurn();
  });
}

/** Runs `build` once the element is near the window or, with `idle`, its turn comes; the returned function gives the
 *  place up. */
export function buildLater(element: Element, order: number, build: () => void, idle = true): () => void {
  if (typeof IntersectionObserver !== "undefined") {
    near ??= new IntersectionObserver(
      (entries) =>
        buildNow(entries.filter((entry) => entry.isIntersecting).map((entry) => entry.target)),
      // The page scrolls inside an element, which clips a margin around the window.
      { root: scroller(element), rootMargin: NEAR },
    );
    near.observe(element);
  }
  waiting.set(element, { order, build, idle: idle || !near });
  if (!cancelTurn && (idle || !near)) planTurn();
  return () => leave(element);
}

/** Builds the last ones now, for a key that jumps to the end of a list. */
export function buildEnd(): void {
  buildNow([...waiting].sort(inOrder).slice(-FIRST).map(([element]) => element));
}

/** Whether the entry at `order` in its list is due: at once for the `first` ones, once near for the rest, and with
 *  `idle` in idle time too, for a list that find in page, Tab and screen readers go through. It stays so; until then
 *  the caller renders `placeholder`, an empty box of the same size. */
export function useBuilt(
  placeholder: RefObject<Element | null>,
  order: number,
  { first = FIRST, idle = true }: { first?: number; idle?: boolean } = {},
): boolean {
  const [built, setBuilt] = useState(order < first);
  // A search can bring a waiting entry to the top.
  if (!built && order < first) setBuilt(true);
  useEffect(() => {
    if (!built && placeholder.current) {
      return buildLater(placeholder.current, order, () => setBuilt(true), idle);
    }
  }, [built, order, placeholder, idle]);
  return built;
}
