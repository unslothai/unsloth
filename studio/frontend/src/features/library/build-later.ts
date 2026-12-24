// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hundreds of cards built in one go froze the page for over a second. The first ones and those near the window are
// built at once, the rest in idle time a few at a time, so the page ends up the same.

import { type RefObject, startTransition, useEffect, useState } from "react";
import { scheduleQuietIdleTask } from "@/lib/schedule-idle-task";

/** Fills the tallest window at the narrowest cards. */
export const FIRST_BUILT = 60;
const PER_TURN = 12;
const NEAR = "800px 0px";

const waiting = new Map<Element, { order: number; build: () => void }>();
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
    const next = [...waiting]
      .sort(([, a], [, b]) => a.order - b.order)
      .slice(0, PER_TURN);
    startTransition(() => buildNow(next.map(([element]) => element)));
    if (waiting.size > 0) planTurn();
  });
}

/** Runs `build` once the element is near the window or its turn comes; the returned function gives the place up. */
export function buildLater(element: Element, order: number, build: () => void): () => void {
  if (typeof IntersectionObserver !== "undefined") {
    near ??= new IntersectionObserver(
      (entries) =>
        buildNow(entries.filter((entry) => entry.isIntersecting).map((entry) => entry.target)),
      // The page scrolls inside an element, which clips a margin around the window.
      { root: scroller(element), rootMargin: NEAR },
    );
    near.observe(element);
  }
  waiting.set(element, { order, build });
  if (!cancelTurn) planTurn();
  return () => leave(element);
}

/** Whether the entry at `order` in its list is due. It stays so; until then the caller renders `placeholder`, an
 *  empty box of the same size. */
export function useBuilt(placeholder: RefObject<Element | null>, order: number): boolean {
  const [built, setBuilt] = useState(order < FIRST_BUILT);
  useEffect(() => {
    if (!built && placeholder.current) {
      return buildLater(placeholder.current, order, () => setBuilt(true));
    }
  }, [built, order, placeholder]);
  return built;
}
