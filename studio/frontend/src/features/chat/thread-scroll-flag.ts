// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const THREAD_SCROLLED_ATTR = "data-thread-scrolled";
// Not set by ref: child refs attach and sync first.
export const HOST_ATTR = "data-thread-scroll-host";
const SCROLLERS = ".aui-thread-viewport, [data-header-fade-scroller]";

export function syncThreadScroll(scroller: HTMLElement | null): void {
  const host = scroller?.closest<HTMLElement>(`[${HOST_ATTR}]`);
  if (!host || !scroller) return;
  host.toggleAttribute(THREAD_SCROLLED_ATTR, scroller.scrollTop > 0);
}

export function syncShownThreadScroll(root: HTMLElement | null): void {
  const host = root?.closest<HTMLElement>(`[${HOST_ATTR}]`);
  if (!host || !root) return;
  const scroller = root.querySelector<HTMLElement>(SCROLLERS);
  host.toggleAttribute(THREAD_SCROLLED_ATTR, (scroller?.scrollTop ?? 0) > 0);
}

function onThreadScroll(this: HTMLElement, event: Event): void {
  const scroller = event.target;
  if (!(scroller instanceof HTMLElement) || !scroller.matches(SCROLLERS)) return;
  if (scroller.closest(`[${HOST_ATTR}]`) === this) syncThreadScroll(scroller);
}

export function trackThreadScroll(host: HTMLElement | null): (() => void) | undefined {
  if (!host) return undefined;
  host.addEventListener("scroll", onThreadScroll, { capture: true, passive: true });
  return () => host.removeEventListener("scroll", onThreadScroll, { capture: true });
}
