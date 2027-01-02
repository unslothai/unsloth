// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect, useState } from "react";

export function useEdgeFade(
  box: RefObject<HTMLElement | null>,
  content: unknown,
  { most = 28, sideways = false } = {},
): { maskImage?: string } {
  const [{ start, end }, setEdges] = useState({ start: 0, end: 0 });
  // biome-ignore lint/correctness/useExhaustiveDependencies: other content, other height
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const read = () => {
      const hidden = (px: number) => (px > 2 ? Math.min(Math.round(px), most) : 0);
      const at = sideways ? Math.abs(element.scrollLeft) : element.scrollTop;
      const room = sideways
        ? element.scrollWidth - element.clientWidth
        : element.scrollHeight - element.clientHeight;
      const edges = [hidden(at), hidden(room - at)];
      if (sideways && getComputedStyle(element).direction === "rtl")
        edges.reverse();
      const [start, end] = edges;
      setEdges((now) =>
        now.start === start && now.end === end ? now : { start, end },
      );
    };
    read();
    const observer = new ResizeObserver(read);
    observer.observe(element);
    if (element.children.length < 40)
      for (const child of element.children) observer.observe(child);
    element.addEventListener("scroll", read, { passive: true });
    return () => {
      observer.disconnect();
      element.removeEventListener("scroll", read);
    };
  }, [box, content, most, sideways]);
  if (!(start || end)) return {};
  return {
    maskImage: `linear-gradient(${sideways ? "to right, " : ""}${start ? `transparent, black ${start}px` : "black"}, ${end ? `black calc(100% - ${end}px), transparent` : "black"})`,
  };
}
