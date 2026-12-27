// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect } from "react";
import { isWebKitGTK } from "@/components/ui/theme-view-transition";

/* WebKitGTK keeps GPU tiles for off-screen scrollers. */
export const SCROLLER_PARKED_ATTR = "data-scroller-parked";
const REACH_MARGIN = "300px 0px";

const ENABLED =
  typeof navigator !== "undefined" &&
  typeof IntersectionObserver !== "undefined" &&
  isWebKitGTK(navigator.platform, navigator.userAgent);

const observers = new WeakMap<Element, IntersectionObserver>();

const parkedAt = new WeakMap<Element, { width: number; wide: boolean }>();

// Parked, a body shows no scrollbar, but lines that no longer fit (or fit again) still tell that it needs one.
const isWide = (body: HTMLElement) => body.scrollWidth > body.clientWidth;

function park(bodies: HTMLElement[]): void {
  const boxes = bodies.map((body) => ({
    body,
    width: body.offsetWidth,
    wide: isWide(body),
    right: body.offsetWidth - body.clientWidth,
    bottom: body.offsetHeight - body.clientHeight,
  }));
  for (const { body, width, wide, right, bottom } of boxes) {
    body.style.setProperty("--parked-scrollbar-right", `${right}px`);
    body.style.setProperty("--parked-scrollbar-bottom", `${bottom}px`);
    body.setAttribute(SCROLLER_PARKED_ATTR, "");
    parkedAt.set(body, { width, wide });
  }
}

export function resizeParkedScrollers(entries: Pick<ResizeObserverEntry, "target">[]): void {
  const bodies = entries
    .map(({ target }) => target as HTMLElement)
    .filter((body) => {
      const at = parkedAt.get(body);
      return body.offsetWidth > 0 && (body.offsetWidth !== at?.width || isWide(body) !== at.wide);
    });
  for (const body of bodies) body.removeAttribute(SCROLLER_PARKED_ATTR);
  park(bodies);
}

const resizes = ENABLED && typeof ResizeObserver !== "undefined" ? new ResizeObserver(resizeParkedScrollers) : null;

export function updateParkedScrollers(entries: Pick<IntersectionObserverEntry, "target" | "isIntersecting">[]): void {
  const leaving: HTMLElement[] = [];
  const arriving: HTMLElement[] = [];
  // Only a body's last entry in a delivery reflects where it is now.
  const latest = new Map(entries.map(({ target, isIntersecting }) => [target as HTMLElement, isIntersecting]));
  for (const [body, isIntersecting] of latest) {
    if (isIntersecting === !body.hasAttribute(SCROLLER_PARKED_ATTR)) continue;
    if (isIntersecting) arriving.push(body);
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

export function useOffscreenCodeScroller(body: RefObject<HTMLElement | null>, mounted: boolean): void {
  useLayoutEffect(() => (mounted ? parkOffscreenScroller(body.current) : undefined), [body, mounted]);
}
