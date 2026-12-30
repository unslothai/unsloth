// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* Software compositing recomputes blur each frame, so glass turns near-opaque in motion. */

export const GLASS_MOTION_SURFACES = [
  ".unsloth-composer-surface",
  ".unsloth-files-panel",
  '[data-slot$="menu-content"]',
  '[data-slot$="menu-sub-content"]',
  '[data-slot="select-content"]',
  '[data-slot="combobox-content"]',
  '[data-slot="popover-content"]',
  '[data-slot="hover-card-content"]',
  ".menu-soft-surface",
  ".menu-soft-surface-up",
  ".dropdown-surface",
  ".tooltip-compact",
  ".tooltip-rich",
  '[data-slot="dialog-content"]',
  "[data-glass-float]",
  ".aui-thread-scroll-to-bottom",
].join(", ");

const LOCAL_ONLY = '.tooltip-compact, .tooltip-rich, [data-slot="hover-card-content"]';
const PAGE_SIDEBAR = '[data-slot="sidebar-inner"]';
const PAGE_FRAME = "[data-windows-glass-frame]";
const PAGE_CLASSES = ["unsloth-composer-surface", "unsloth-files-panel"];
const PAGE_REFRESH_MS = 2000;
const THREAD_SCROLLER = ".aui-thread-viewport";
const TEXT_FIELDS = 'textarea, input, [contenteditable]:not([contenteditable="false"])';

/** Not presses: swapping glass per click costs more than the click. */
export const INTERACTION_EVENTS = ["keydown", "input"] as const;

export const GLASS_MOVING_ATTR = "data-glass-moving";
export const GLASS_SETTLING_ATTR = "data-glass-settling";
export const STATIC_GLASS_ATTR = "data-glass-static";
export const SETTLING_MS = 100;
export const SETTLE_MS = 200;
export const MOUNT_HOLD_MS = 350;
export const ANIMATION_HOLD_MS = 1000;

type Timer = ReturnType<typeof setTimeout>;

export interface GlassMotion {
  hold(el: Element, ms: number): void;
  holdMotion(el: Element, ms: number, pageMs?: number): void;
  resumeStanding(): void;
  scrollTargets(scroller: Element): Element[] | null;
  stop(): void;
}

let active: GlassMotion | null = null;

export function holdGlassMotion(el: Element | null, ms: number, pageMs = ms): void {
  if (el && active) active.holdMotion(el, ms, pageMs);
}

export function resumeStandingGlass(): void {
  active?.resumeStanding();
}

function isElement(node: unknown): node is Element {
  return typeof Element !== "undefined" && node instanceof Element;
}

export function startGlassMotion(doc: Document = document): GlassMotion {
  const timers = new Map<Element, Timer>();
  const settling = new Map<Element, Timer>();
  const settled = (el: Element) => {
    settling.delete(el);
    if (el.hasAttribute(GLASS_SETTLING_ATTR)) el.removeAttribute(GLASS_SETTLING_ATTR);
  };
  // No transitions while blur returns, or transition-all recomputes it each frame.
  const release = (el: Element) => {
    timers.delete(el);
    until.delete(el);
    if (!el.hasAttribute(GLASS_MOVING_ATTR)) return;
    el.setAttribute(GLASS_SETTLING_ATTR, "");
    el.removeAttribute(GLASS_MOVING_ATTR);
    const prev = settling.get(el);
    if (prev !== undefined) clearTimeout(prev);
    settling.set(el, setTimeout(() => settled(el), SETTLING_MS));
  };
  const until = new Map<Element, number>();
  const hold = (el: Element, ms: number, extend = false) => {
    const end = performance.now() + ms;
    if (extend && (until.get(el) ?? Number.NEGATIVE_INFINITY) >= end) return;
    const prev = timers.get(el);
    if (prev !== undefined) clearTimeout(prev);
    // Same-value attribute writes still restyle.
    if (!el.hasAttribute(GLASS_MOVING_ATTR)) el.setAttribute(GLASS_MOVING_ATTR, "");
    until.set(el, end);
    timers.set(el, setTimeout(() => release(el), ms));
  };

  // macOS native glass keeps its sidebar: the window is the frosted layer.
  let page: Element[] = [];
  let pageAt = Number.NEGATIVE_INFINITY;
  const pageGlass = (): Element[] => {
    const now = performance.now();
    if (now - pageAt < PAGE_REFRESH_MS && page.every((el) => el.isConnected)) return page;
    page = [];
    pageAt = now;
    if (doc.documentElement?.getAttribute("data-glass") !== "macos") {
      const sidebar = doc.querySelector(PAGE_SIDEBAR);
      if (sidebar) {
        page.push(sidebar);
        const frame = sidebar.closest(PAGE_FRAME);
        if (frame) page.push(frame);
      }
    }
    for (const name of PAGE_CLASSES) for (const el of doc.getElementsByClassName(name)) page.push(el);
    return page;
  };
  // Flagging a still copy re-rasterises its blur on each hold and release.
  const isStill = (el: Element) =>
    el.hasAttribute(STATIC_GLASS_ATTR) || el.closest(PAGE_FRAME)?.hasAttribute(STATIC_GLASS_ATTR) === true;
  let standingUntil = Number.NEGATIVE_INFINITY;
  const holdMotion = (el: Element | null, ms: number, pageMs = ms) => {
    if (el) hold(el, ms);
    if (el && el.matches(LOCAL_ONLY)) return;
    standingUntil = Math.max(standingUntil, performance.now() + pageMs);
    for (const standing of pageGlass()) if (standing !== el && !isStill(standing)) hold(standing, pageMs, true);
  };
  const resumeStanding = () => {
    const left = standingUntil - performance.now();
    if (left > 0) holdMotion(null, left);
  };

  const scrollTargets = (scroller: Element): Element[] | null => {
    if (scroller.matches(TEXT_FIELDS)) return null;
    const out: Element[] = [];
    const own = scroller.closest(GLASS_MOTION_SURFACES);
    if (own) out.push(own);
    const parent = scroller.parentElement;
    if (parent && !own && scroller.matches(THREAD_SCROLLER)) {
      for (const sibling of parent.children) {
        if (sibling === scroller) continue;
        if (sibling.matches(GLASS_MOTION_SURFACES)) out.push(sibling);
        for (const el of sibling.querySelectorAll(GLASS_MOTION_SURFACES)) out.push(el);
      }
    }
    return out;
  };

  let lastScroller: Element | null = null;
  let lastTargets: Element[] | null = null;
  let lastScrollAt = 0;
  const onScroll = (event: Event) => {
    const target = event.target;
    const scroller = isElement(target)
      ? target
      : target === doc
        ? doc.scrollingElement
        : null;
    if (!scroller) return;
    const now = performance.now();
    if (scroller !== lastScroller || now - lastScrollAt > SETTLE_MS) {
      lastScroller = scroller;
      lastTargets = scrollTargets(scroller);
    }
    lastScrollAt = now;
    if (!lastTargets) return;
    for (const el of lastTargets) hold(el, SETTLE_MS);
    holdMotion(null, SETTLE_MS);
  };

  const onInteraction = (event: Event) => {
    const target = event.target;
    const own = isElement(target) ? target.closest(GLASS_MOTION_SURFACES) : null;
    holdMotion(own, SETTLE_MS);
  };

  const onAnimationStart = (event: Event) => {
    const el = event.target;
    if (isElement(el) && el.matches(GLASS_MOTION_SURFACES)) holdMotion(el, ANIMATION_HOLD_MS, MOUNT_HOLD_MS);
  };
  const onAnimationEnd = (event: Event) => {
    const el = event.target;
    if (isElement(el) && timers.has(el)) holdMotion(el, SETTLE_MS);
  };

  const onMutations = (records: MutationRecord[]) => {
    if (lastScroller && !lastScroller.isConnected) {
      lastScroller = null;
      lastTargets = null;
    }
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (!isElement(node)) continue;
        const surfaces = [...node.querySelectorAll(GLASS_MOTION_SURFACES)];
        if (node.matches(GLASS_MOTION_SURFACES)) surfaces.unshift(node);
        for (const el of surfaces) holdMotion(el, MOUNT_HOLD_MS);
      }
    }
  };
  const observer =
    typeof MutationObserver !== "undefined" ? new MutationObserver(onMutations) : null;
  if (observer && doc.body) observer.observe(doc.body, { childList: true });

  const opts = { capture: true, passive: true } as const;
  doc.addEventListener("scroll", onScroll, opts);
  for (const type of INTERACTION_EVENTS) doc.addEventListener(type, onInteraction, opts);
  doc.addEventListener("animationstart", onAnimationStart, opts);
  doc.addEventListener("animationend", onAnimationEnd, opts);
  doc.addEventListener("animationcancel", onAnimationEnd, opts);

  const stop = () => {
    if (active === controller) active = null;
    observer?.disconnect();
    doc.removeEventListener("scroll", onScroll, opts);
    for (const type of INTERACTION_EVENTS) doc.removeEventListener(type, onInteraction, opts);
    doc.removeEventListener("animationstart", onAnimationStart, opts);
    doc.removeEventListener("animationend", onAnimationEnd, opts);
    doc.removeEventListener("animationcancel", onAnimationEnd, opts);
    until.clear();
    for (const [el, timer] of timers) {
      clearTimeout(timer);
      timers.delete(el);
      if (el.hasAttribute(GLASS_MOVING_ATTR)) el.removeAttribute(GLASS_MOVING_ATTR);
    }
    for (const [el, timer] of settling) {
      clearTimeout(timer);
      settled(el);
    }
    lastScroller = null;
    lastTargets = null;
    page = [];
  };
  const controller: GlassMotion = { hold, holdMotion, resumeStanding, scrollTargets, stop };
  active = controller;
  return controller;
}
