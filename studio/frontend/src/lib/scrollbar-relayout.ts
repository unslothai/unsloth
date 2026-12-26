// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** WebKit can leave a list's rows at their old width, under a scrollbar that just appeared. */
export function relayoutUnderScrollbar(scroller: HTMLElement): void {
  if (scroller.offsetWidth <= scroller.clientWidth || scroller.scrollWidth <= scroller.clientWidth) return;
  scroller.style.paddingRight = "1px";
  void scroller.offsetWidth;
  scroller.style.paddingRight = "";
}

/** A ref: the observer runs after layout and before paint, so the wrong width never shows. */
export function scrollbarRelayoutRef(scroller: HTMLElement | null): (() => void) | undefined {
  if (!scroller || typeof ResizeObserver === "undefined") return;
  const observer = new ResizeObserver(() => relayoutUnderScrollbar(scroller));
  observer.observe(scroller);
  return () => observer.disconnect();
}
