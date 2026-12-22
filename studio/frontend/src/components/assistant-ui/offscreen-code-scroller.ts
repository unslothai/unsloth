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

export function updateParkedScrollers(entries: Pick<IntersectionObserverEntry, "target" | "isIntersecting">[]): void {
  // Read every body before writing to any: one layout for the batch.
  const changes = entries.flatMap(({ target, isIntersecting }) => {
    const body = target as HTMLElement;
    if (isIntersecting === !body.hasAttribute(SCROLLER_PARKED_ATTR)) return [];
    // A detached row (message-window-controller) has no box to measure.
    if (!isIntersecting && body.offsetWidth === 0) return [];
    return [{
      body,
      near: isIntersecting,
      right: body.offsetWidth - body.clientWidth,
      bottom: body.offsetHeight - body.clientHeight,
    }];
  });
  for (const { body, near, right, bottom } of changes) {
    if (near) {
      body.removeAttribute(SCROLLER_PARKED_ATTR);
      body.style.removeProperty("--parked-scrollbar-right");
      body.style.removeProperty("--parked-scrollbar-bottom");
    } else {
      // Borders stand in for the scrollbars, so no line or row moves.
      body.style.setProperty("--parked-scrollbar-right", `${right}px`);
      body.style.setProperty("--parked-scrollbar-bottom", `${bottom}px`);
      body.setAttribute(SCROLLER_PARKED_ATTR, "");
    }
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
  return () => observer.unobserve(body);
}

/** The same for a body held in a ref, which exists only while `mounted`. */
export function useOffscreenCodeScroller(body: RefObject<HTMLElement | null>, mounted: boolean): void {
  useLayoutEffect(() => (mounted ? parkOffscreenScroller(body.current) : undefined), [body, mounted]);
}
