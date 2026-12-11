// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useRef } from "react";

const DRAG_THRESHOLD_PX = 4;

/**
 * A sideways strip with a hidden scrollbar: a mouse drags it, a vertical wheel scrolls it, and
 * `data-at-end` marks when nothing is left to the right (so its fade can drop). Touch keeps native scrolling.
 */
export function useDragScroll<T extends HTMLElement>(): (element: T | null) => void {
  const cleanup = useRef<(() => void) | null>(null);
  return useCallback((element: T | null) => {
    cleanup.current?.();
    cleanup.current = null;
    if (!element) return;

    const markEnd = () => {
      const atEnd = element.scrollLeft + element.clientWidth >= element.scrollWidth - 1;
      element.toggleAttribute("data-at-end", atEnd);
    };
    let start: { x: number; left: number; id: number } | null = null;
    let dragged = false;

    const onPointerDown = (event: PointerEvent) => {
      if (event.pointerType !== "mouse" || event.button !== 0) return;
      start = { x: event.clientX, left: element.scrollLeft, id: event.pointerId };
      dragged = false;
    };
    const onPointerMove = (event: PointerEvent) => {
      if (!start || event.pointerId !== start.id) return;
      const dx = event.clientX - start.x;
      if (!dragged && Math.abs(dx) < DRAG_THRESHOLD_PX) return;
      if (!dragged) {
        dragged = true;
        element.setPointerCapture(start.id);
        element.style.cursor = "grabbing";
      }
      element.scrollLeft = start.left - dx;
    };
    const onPointerUp = (event: PointerEvent) => {
      if (!start || event.pointerId !== start.id) return;
      start = null;
      element.style.cursor = "";
    };
    // A drag ends on a chip: swallow that one click so the drag does not also pick a filter.
    const onClick = (event: MouseEvent) => {
      if (!dragged) return;
      dragged = false;
      event.preventDefault();
      event.stopPropagation();
    };
    const onWheel = (event: WheelEvent) => {
      if (element.scrollWidth <= element.clientWidth) return;
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
      element.scrollLeft += event.deltaY;
      event.preventDefault();
    };

    element.addEventListener("pointerdown", onPointerDown);
    element.addEventListener("pointermove", onPointerMove);
    element.addEventListener("pointerup", onPointerUp);
    element.addEventListener("pointercancel", onPointerUp);
    element.addEventListener("click", onClick, true);
    element.addEventListener("wheel", onWheel, { passive: false });
    element.addEventListener("scroll", markEnd, { passive: true });
    const resize = new ResizeObserver(markEnd);
    resize.observe(element);
    markEnd();
    cleanup.current = () => {
      element.removeEventListener("pointerdown", onPointerDown);
      element.removeEventListener("pointermove", onPointerMove);
      element.removeEventListener("pointerup", onPointerUp);
      element.removeEventListener("pointercancel", onPointerUp);
      element.removeEventListener("click", onClick, true);
      element.removeEventListener("wheel", onWheel);
      element.removeEventListener("scroll", markEnd);
      resize.disconnect();
    };
  }, []);
}
