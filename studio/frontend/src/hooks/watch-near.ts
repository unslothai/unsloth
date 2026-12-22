// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type WatchNear = (
  element: Element,
  report: (near: boolean) => void,
) => () => void;

export function scrollerOf(element: Element): Element | null {
  for (let node = element.parentElement; node; node = node.parentElement)
    if (/auto|scroll|overlay/.test(getComputedStyle(node).overflowY))
      return node;
  return null;
}

function holdsSelection(element: Element): boolean {
  const selection = document.getSelection();
  return Boolean(
    selection &&
      (element.contains(selection.anchorNode) ||
        element.contains(selection.focusNode)),
  );
}

const FLYING_VIEWPORTS_PER_SECOND = 10;
const SETTLE_MS = 100;

/** Reports when an element comes within one viewport of its scroller, at once and on every change.
 *  Told once it matters: not while the view flies past, nor while the element holds an end of the
 *  selection, which redrawing it would drop. */
export function watchNear(): WatchNear {
  const reports = new Map<Element, (near: boolean) => void>();
  const waiting = new Map<Element, boolean>();
  let observer: IntersectionObserver | null = null;
  let root: Element | null = null;
  let seen = { top: 0, at: 0 };
  let timer = 0;

  const flying = () => {
    const top = root ? root.scrollTop : scrollY;
    const at = performance.now();
    const speed = (Math.abs(top - seen.top) * 1000) / Math.max(at - seen.at, 1);
    seen = { top, at };
    return (
      speed > FLYING_VIEWPORTS_PER_SECOND * (root?.clientHeight || innerHeight)
    );
  };

  const stop = () => {
    clearTimeout(timer);
    timer = 0;
    document.removeEventListener("selectionchange", flush);
  };
  const flush = () => {
    if (!waiting.size) return;
    stop();
    if (flying()) {
      timer = window.setTimeout(flush, SETTLE_MS);
      return;
    }
    for (const [element, near] of waiting) {
      if (holdsSelection(element)) continue;
      waiting.delete(element);
      reports.get(element)?.(near);
    }
    if (waiting.size) document.addEventListener("selectionchange", flush);
  };

  return (element, report) => {
    if (typeof IntersectionObserver === "undefined") {
      report(true);
      return () => undefined;
    }
    if (!observer) {
      root = scrollerOf(element);
      observer = new IntersectionObserver(
        (entries) => {
          // Nothing is told while a closed tab hides the view, so it returns as it was left.
          for (const { target, isIntersecting, boundingClientRect } of entries)
            if (isIntersecting || boundingClientRect.width)
              waiting.set(target, isIntersecting);
          if (!timer) flush();
        },
        { root, rootMargin: "100% 0px" },
      );
    }
    reports.set(element, report);
    observer.observe(element);
    const { top, bottom, width } = element.getBoundingClientRect();
    const view = root?.getBoundingClientRect();
    const [start, end] = view ? [view.top, view.bottom] : [0, innerHeight];
    const reach = end - start;
    report(width > 0 && bottom > start - reach && top < end + reach);
    return () => {
      reports.delete(element);
      waiting.delete(element);
      observer?.unobserve(element);
      if (reports.size) return;
      observer?.disconnect();
      observer = null;
      stop();
    };
  };
}
