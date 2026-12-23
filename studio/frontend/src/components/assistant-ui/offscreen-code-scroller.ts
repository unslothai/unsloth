// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect } from "react";
import { isWebKitGTK } from "@/components/ui/theme-view-transition";

/* WebKitGTK gives every scroller its own GPU layer and keeps its tiles while it is off screen, about 11 MB a
 * capped code block at 2.5x. A block out of reach stops being a scroller (index.css) and is one again before
 * it scrolls into view. */
export const SCROLLER_PARKED_ATTR = "data-scroller-parked";
const REACH_MARGIN = "300px 0px";

const ENABLED =
  typeof navigator !== "undefined" &&
  typeof IntersectionObserver !== "undefined" &&
  isWebKitGTK(navigator.platform, navigator.userAgent);

const observers = new WeakMap<Element, IntersectionObserver>();

const parkedWidths = new WeakMap<Element, number>();

/** Borders stand in for the scrollbars, so no line or row moves. */
function park(bodies: HTMLElement[]): void {
  // Read every body before writing to any: one layout for the batch.
  const boxes = bodies.map((body) => ({
    body,
    width: body.offsetWidth,
    right: body.offsetWidth - body.clientWidth,
    bottom: body.offsetHeight - body.clientHeight,
  }));
  for (const { body, width, right, bottom } of boxes) {
    body.style.setProperty("--parked-scrollbar-right", `${right}px`);
    body.style.setProperty("--parked-scrollbar-bottom", `${bottom}px`);
    body.setAttribute(SCROLLER_PARKED_ATTR, "");
    parkedWidths.set(body, width);
  }
}

/** A column that changes width can add or drop a scrollbar, which only a live scroller shows. */
export function resizeParkedScrollers(entries: Pick<ResizeObserverEntry, "target">[]): void {
  const bodies = entries
    .map(({ target }) => target as HTMLElement)
    .filter((body) => body.offsetWidth > 0 && body.offsetWidth !== parkedWidths.get(body));
  for (const body of bodies) body.removeAttribute(SCROLLER_PARKED_ATTR);
  park(bodies);
}

const resizes = ENABLED && typeof ResizeObserver !== "undefined" ? new ResizeObserver(resizeParkedScrollers) : null;

export function updateParkedScrollers(entries: Pick<IntersectionObserverEntry, "target" | "isIntersecting">[]): void {
  const leaving: HTMLElement[] = [];
  const arriving: HTMLElement[] = [];
  // One delivery can hold a body leaving and coming back: only its last entry is where it is now.
  const latest = new Map(entries.map(({ target, isIntersecting }) => [target as HTMLElement, isIntersecting]));
  for (const [body, isIntersecting] of latest) {
    if (isIntersecting === !body.hasAttribute(SCROLLER_PARKED_ATTR)) continue;
    if (isIntersecting) arriving.push(body);
    // A detached row (message-window-controller) has no box to measure.
    else if (body.offsetWidth > 0) leaving.push(body);
  }
  park(leaving);
  for (const body of leaving) resizes?.observe(body);
  for (const body of arriving) {
    resizes?.unobserve(body);
    body.removeAttribute(SCROLLER_PARKED_ATTR);
    body.style.removeProperty("--parked-scrollbar-right");
    body.style.removeProperty("--parked-scrollbar-bottom");
  }
}

/** Ref callback for a code block body in the thread; returns its cleanup. */
export function parkOffscreenScroller(body: HTMLElement | null): (() => void) | undefined {
  const viewport = ENABLED ? body?.closest(".aui-thread-viewport") : null;
  if (!body || !viewport) return;
  let observer = observers.get(viewport);
  if (!observer) {
    observer = new IntersectionObserver(updateParkedScrollers, { root: viewport, rootMargin: REACH_MARGIN });
    observers.set(viewport, observer);
  }
  observer.observe(body);
  return () => {
    observer.unobserve(body);
    resizes?.unobserve(body);
  };
}

/** The same for a body held in a ref, which exists only while `mounted`. */
export function useOffscreenCodeScroller(body: RefObject<HTMLElement | null>, mounted: boolean): void {
  useLayoutEffect(() => (mounted ? parkOffscreenScroller(body.current) : undefined), [body, mounted]);
}
