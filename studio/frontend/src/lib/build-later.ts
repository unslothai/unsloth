// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hundreds of cards or rows built in one go froze the page for over a second. The first ones and those near the
// window are built at once, the rest in idle time a few at a time, so the page ends up the same. Rows that cost more
// only get their text in idle time and are built once near.

import { type RefObject, startTransition, useLayoutEffect, useState } from "react";
import { flushSync } from "react-dom";
import { scheduleQuietIdleTask } from "./schedule-idle-task";

/** Cards that fill a large window. */
const FIRST = 60;
const PER_TURN = { built: 36, text: 120 };
const NEAR = "800px 0px";

/** What an entry shows: an empty box, its text alone, or everything. */
export type Stage = "empty" | "text" | "built";
type Turn = "text" | "built";
interface Waiting {
  order: number;
  show: (stage: Turn) => void;
  /** What its idle turn shows; null once it had that. */
  turn: Turn | null;
  near?: IntersectionObserver;
}
type Entry = [Element, Waiting];
const inOrder = ([, a]: Entry, [, b]: Entry) => a.order - b.order;
const waiting = new Map<Entry[0], Entry[1]>();
const forIdleTime = () => [...waiting].filter(([, entry]) => entry.turn);
/** One for each scroller: search can open over a Library that is still being built. */
const observers = new Map<Element | null, IntersectionObserver>();
let cancelTurn: (() => void) | undefined;

function scroller(element: Element): Element | null {
  for (let at = element.parentElement; at; at = at.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(at).overflowY)) return at;
  }
  return null;
}

function onScreen(element: Element): boolean {
  const { top, bottom } = element.getBoundingClientRect();
  return bottom > 0 && top < window.innerHeight;
}

function watch(element: Element): IntersectionObserver | undefined {
  if (typeof IntersectionObserver === "undefined") return undefined;
  const root = [...observers.keys()].find((each) => each?.contains(element)) ?? scroller(element);
  let observer = observers.get(root);
  if (!observer) {
    observer = new IntersectionObserver(
      (entries) =>
        // At once: an arrow key pressed before React draws them would step over them.
        flushSync(() =>
          buildNow(entries.filter((entry) => entry.isIntersecting).map((entry) => entry.target)),
        ),
      // The page scrolls inside an element, which clips a margin around the window.
      { root, rootMargin: NEAR },
    );
    observers.set(root, observer);
  }
  observer.observe(element);
  return observer;
}

function buildNow(elements: Iterable<Element>): void {
  for (const element of elements) {
    const entry = waiting.get(element);
    leave(element);
    entry?.show("built");
  }
}

function leave(element: Element): void {
  waiting.get(element)?.near?.unobserve(element);
  waiting.delete(element);
  if (waiting.size > 0) return;
  observers.clear();
  cancelTurn?.();
  cancelTurn = undefined;
}

function planTurn(): void {
  cancelTurn = scheduleQuietIdleTask(() => {
    cancelTurn = undefined;
    const due = forIdleTime().sort(inOrder);
    const turn = due[0]?.[1].turn ?? "built";
    const next = due.filter(([, entry]) => entry.turn === turn).slice(0, PER_TURN[turn]);
    startTransition(() => {
      if (turn === "built") return buildNow(next.map(([element]) => element));
      for (const [, entry] of next) {
        entry.turn = null;
        entry.show(turn);
      }
    });
    if (forIdleTime().length > 0) planTurn();
  });
}

/** Shows an element on screen as built at once, else once it is near the window; when its idle turn comes it shows
 *  `turn`. The returned function gives the place up. */
export function buildLater(
  element: Element,
  order: number,
  show: (stage: Turn) => void,
  turn: Turn | null = "built",
): () => void {
  if (onScreen(element)) {
    show("built");
    return () => undefined;
  }
  const near = watch(element);
  const entry: Waiting = { order, show, near, turn: near ? turn : "built" };
  waiting.set(element, entry);
  if (!cancelTurn && entry.turn) planTurn();
  return () => leave(element);
}

/** Builds the last ones in `list` now, for a key that jumps to its end. */
export function buildEnd(list: Element): void {
  const inList = [...waiting].filter(([element]) => list.contains(element)).sort(inOrder);
  buildNow(inList.slice(-FIRST).map(([element]) => element));
}

/** Builds the ones beside `element` now, for a key that steps to them faster than they come near. */
export function buildBeside(element: Element | null): void {
  const beside = [element?.previousElementSibling, element?.nextElementSibling];
  buildNow(beside.filter((each) => each != null && waiting.has(each)) as Element[]);
}

/** What the entry at `order` in its list shows: everything at once for the `first` ones, once near for the rest, and
 *  `turn` in idle time, for find in page, Tab and screen readers. It never goes back; until it is built the caller
 *  renders `placeholder`, a box of the same size. */
export function useBuilt(
  placeholder: RefObject<Element | null>,
  order: number,
  { first = FIRST, turn = "built" }: { first?: number; turn?: Turn } = {},
): Stage {
  const [stage, setStage] = useState<Stage>(order < first ? "built" : "empty");
  // A search can bring a waiting entry to the top.
  if (stage !== "built" && order < first) setStage("built");
  useLayoutEffect(() => {
    // Before the paint: an upload or a delete moves every card behind it to another column, where it starts anew.
    if (stage !== "built" && placeholder.current) {
      return buildLater(placeholder.current, order, setStage, stage === "empty" ? turn : null);
    }
  }, [stage, order, placeholder, turn]);
  return stage;
}
