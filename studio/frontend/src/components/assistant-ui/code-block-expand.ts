// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const ACTION_BUTTON_CLASS =
  "aui-chat-icon-btn flex size-8 cursor-pointer items-center justify-center rounded-full text-chat-icon-fg transition-all hover:bg-chat-icon-bg-hover hover:text-chat-icon-fg-hover disabled:cursor-not-allowed disabled:opacity-50";

function scrollerOf(element: HTMLElement): HTMLElement | null {
  for (let node = element.parentElement; node; node = node.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(node).overflowY)) return node;
  }
  return null;
}

const topOf = (element: Element) => element.getBoundingClientRect().top;

export function foldInPlace(
  { block, bar, body }: { block: HTMLElement; bar: Element; body: HTMLElement },
  expanded: boolean,
  toggle: () => void,
): void {
  const firstLine = topOf(body) - body.scrollTop;
  const barTop = topOf(bar);
  toggle();
  const moved = expanded ? topOf(body) - firstLine : topOf(block) - barTop;
  if (moved) scrollerOf(block)?.scrollBy({ top: moved, behavior: "instant" });
  if (!expanded) body.scrollTop = topOf(body) - firstLine;
}

export function unpinBar(block: HTMLElement, bar: Element): void {
  const moved = topOf(block) - topOf(bar);
  if (moved < -1) scrollerOf(block)?.scrollBy({ top: moved, behavior: "instant" });
}

export function setCodeBlockExpanded(actions: HTMLElement, expanded: boolean): void {
  const wrapper = actions.parentElement;
  const body = wrapper?.querySelector<HTMLElement>('[data-streamdown="code-block-body"]');
  const bar = actions.firstElementChild;
  const toggle = () => void wrapper?.toggleAttribute("data-code-expanded", expanded);
  if (!body || !bar) toggle();
  else foldInPlace({ block: actions, bar, body }, expanded, toggle);
}

export type Pinned = "held" | "passing" | null;

// Masked, not covered: a wallpaper must show through the bar.
function cutUnder(bar: HTMLElement, under: () => Iterable<HTMLElement>): (on: boolean) => void {
  let scroller: HTMLElement | null = null;
  let last = 0;
  let lead = 0;
  let settle: ReturnType<typeof setTimeout> | undefined;
  const cut = () => {
    const seeThrough = document.documentElement.dataset.glass === "macos" || bar.closest("[data-wallpaper-ready]");
    const end = bar.getBoundingClientRect().bottom;
    const cuts = [...under()].map((box) => [box, end - topOf(box)] as const);
    for (const [box, depth] of cuts) {
      const covered = seeThrough && depth > 0;
      box.toggleAttribute("data-under-bar", Boolean(covered));
      if (covered) box.style.setProperty("--bar-cut", `${depth + lead}px`);
    }
  };
  // A step ahead: the mask can lag a frame behind the scroll.
  const follow = () => {
    const top = scroller?.scrollTop ?? 0;
    lead = Math.max(0, top - last, lead / 2);
    last = top;
    cut();
    clearTimeout(settle);
    settle = setTimeout(stop, 100);
  };
  const stop = () => {
    lead = 0;
    cut();
  };
  return (on) => {
    scroller?.removeEventListener("scroll", follow);
    clearTimeout(settle);
    const next = on ? scrollerOf(bar) : null;
    if (next !== scroller) last = next?.scrollTop ?? 0;
    scroller = next;
    scroller?.addEventListener("scroll", follow, { passive: true });
    stop();
  };
}

export function watchPinned(
  bar: HTMLElement,
  under: () => Iterable<HTMLElement>,
  report: (pinned: Pinned) => void,
): () => void {
  if (typeof IntersectionObserver === "undefined") return () => undefined;
  const px = (value: string) => Number.parseFloat(value) || 0;
  let observer: IntersectionObserver | undefined;
  const cut = cutUnder(bar, under);
  const watch = () => {
    observer?.disconnect();
    const scroller = scrollerOf(bar);
    if (!scroller) return;
    const line = px(getComputedStyle(scroller).paddingTop) + px(getComputedStyle(bar).top) + 1;
    observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        const ratio = entry.intersectionRatio;
        const above = ratio < 1 && entry.boundingClientRect.top < (entry.rootBounds?.top ?? 0);
        report(above ? (ratio > 0.9 ? "held" : "passing") : null);
        cut(above && ratio > 0);
      },
      // Far down, or a jump past the block goes unreported.
      { root: scroller, rootMargin: `${-line}px 0px 1000000px 0px`, threshold: [0, 0.9, 1] },
    );
    observer.observe(bar);
  };
  watch();
  const tail = bar.closest('[data-slot="reasoning-tail"]');
  const folds = tail ? new MutationObserver(watch) : undefined;
  if (tail) folds?.observe(tail, { attributeFilter: ["data-capped"] });
  return () => {
    observer?.disconnect();
    folds?.disconnect();
    cut(false);
    report(null);
  };
}

export function markPinned(element: HTMLElement, pinned: Pinned): void {
  if (pinned) element.setAttribute("data-pinned", pinned);
  else element.removeAttribute("data-pinned");
}

export function markCodePinned(block: HTMLElement, pinned: Pinned): void {
  markPinned(block, pinned);
  const trace = block.closest('[data-slot="reasoning-root"]');
  trace?.toggleAttribute("data-code-held", trace.querySelector('.isolate[data-pinned="held"]') !== null);
}

export function exceedsFoldCap(box: HTMLElement): boolean {
  const cap = Number.parseFloat(getComputedStyle(box).getPropertyValue("--fold-cap"));
  return box.scrollHeight > (Number.isFinite(cap) ? cap : box.clientHeight) + 1;
}
