// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useReducedMotionConfig } from "motion/react";
import { type RefObject, useEffect, useLayoutEffect, useRef } from "react";
import { useSummaryOrder } from "../stores/summary-order-store";

// Motion's own timing for layout changes.
const GLIDE: KeyframeAnimationOptions = { duration: 450, easing: "cubic-bezier(0.4, 0, 0.1, 1)" };

const sectionsOf = (group: HTMLElement | null) =>
  group?.querySelectorAll<HTMLElement>("[data-summary-section]") ?? [];

/** Sections glide only when their order changes. Motion's layout prop also moved them for every new row, by a
 *  transform that stayed for good when its frame loop stopped: the rows then lay over each other (#29547). */
export function useSectionGlide(group: RefObject<HTMLElement | null>, order: readonly string[]): void {
  const still = useReducedMotionConfig();
  const before = useRef(new Map<Element, number>());
  const glides = useRef(new Map<Element, Animation>());

  useEffect(
    () =>
      useSummaryOrder.subscribe((state, prev) => {
        if (state.order === prev.order) return;
        // Before React moves them; a second change in the same commit keeps the first tops.
        if (before.current.size > 0) return;
        for (const section of sectionsOf(group.current)) {
          before.current.set(section, section.getBoundingClientRect().top);
        }
      }),
    [group],
  );

  // biome-ignore lint/correctness/useExhaustiveDependencies: runs when the order changes.
  useLayoutEffect(() => {
    const tops = before.current;
    before.current = new Map();
    if (still || tops.size === 0) return;
    // After Motion has measured the new places, before the next paint.
    queueMicrotask(() => {
      for (const section of sectionsOf(group.current)) {
        const top = tops.get(section);
        // The held card follows the pointer.
        if (top === undefined || section.hasAttribute("data-lifted")) continue;
        glides.current.get(section)?.cancel();
        const offset = top - section.getBoundingClientRect().top;
        if (Math.abs(offset) < 1) continue;
        const glide = section.animate([{ transform: `translateY(${offset}px)` }, { transform: "none" }], GLIDE);
        glides.current.set(section, glide);
        glide.onfinish = () => glides.current.delete(section);
      }
    });
  }, [order]);
}
