// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useCallback, useEffect, useLayoutEffect } from "react";

const FADE_PX = 104;
const FADE_SHARE = 0.2;

/** `reach`: how much longer the fade is than what is scrolled past, so a small scroll does not cut sharply. */
export function useEdgeFades(ref: RefObject<HTMLElement | null>, content: unknown, reach = 1): () => void {
  const measure = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const sideways = el.scrollWidth - el.clientWidth > 1;
    const at = sideways ? el.scrollLeft : el.scrollTop;
    const room = sideways ? el.scrollWidth - el.clientWidth : el.scrollHeight - el.clientHeight;
    const most = Math.min(FADE_PX, (sideways ? el.clientWidth : el.clientHeight) * FADE_SHARE);
    const length = (left: number) => (left > 1 ? Math.min(most, left * reach) : 0);
    const [before, after] = [length(at), length(room - at)];
    el.style.setProperty("--fade-to", sideways ? "right" : "bottom");
    el.style.setProperty("--fade-before", `${before}px`);
    el.style.setProperty("--fade-after", `${after}px`);
    el.toggleAttribute("data-faded", before > 0 || after > 0);
  }, [ref, reach]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: measured again when the content changes
  useLayoutEffect(measure, [measure, content]);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [measure, ref]);
  return measure;
}
