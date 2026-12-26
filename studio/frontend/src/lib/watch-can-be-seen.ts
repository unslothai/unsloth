// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MARGIN = "200px 0px";

/**
 * Reports whether any part of the element can be seen (assumed true at the start), in time for the
 * frame that shows it. Returns the cleanup.
 */
export function watchCanBeSeen(
  element: HTMLElement,
  onChange: (canBeSeen: boolean) => void,
): () => void {
  if (typeof IntersectionObserver === "undefined") return () => {};

  let near = true;
  let reported = true;
  const report = (next: boolean) => {
    if (next === reported) return;
    reported = next;
    onChange(next);
  };
  const update = () => report(near && !document.hidden);

  // The observer reports after a frame is painted, so a jump past the margin needs this check.
  const showIfInView = () => {
    if (reported || document.hidden) return;
    const { top, bottom, width } = element.getBoundingClientRect();
    if (width > 0 && bottom > 0 && top < window.innerHeight) report(true);
  };
  const onVisibility = () => {
    update();
    showIfInView();
  };
  const showForPrint = () => report(true);

  // scrollMargin is the margin inside scrolling elements; older engines ignore it.
  const options: IntersectionObserverInit & { scrollMargin: string } = {
    rootMargin: MARGIN,
    scrollMargin: MARGIN,
  };
  const observer = new IntersectionObserver((entries) => {
    near = entries[entries.length - 1].isIntersecting;
    update();
  }, options);
  observer.observe(element);
  // A hidden page that is shown again only changes the size.
  const sizes =
    typeof ResizeObserver === "undefined"
      ? null
      : new ResizeObserver(showIfInView);
  sizes?.observe(element);
  const early = { capture: true, passive: true };
  document.addEventListener("scroll", showIfInView, early);
  window.addEventListener("resize", showIfInView);
  document.addEventListener("visibilitychange", onVisibility);
  window.addEventListener("beforeprint", showForPrint);
  window.addEventListener("afterprint", update);

  return () => {
    observer.disconnect();
    sizes?.disconnect();
    document.removeEventListener("scroll", showIfInView, early);
    window.removeEventListener("resize", showIfInView);
    document.removeEventListener("visibilitychange", onVisibility);
    window.removeEventListener("beforeprint", showForPrint);
    window.removeEventListener("afterprint", update);
  };
}
