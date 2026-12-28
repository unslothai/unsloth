// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect, useState } from "react";

export function useEdgeFade(
  box: RefObject<HTMLElement | null>,
  content: unknown,
  most = 28,
): { maskImage?: string } {
  const [{ top, bottom }, setEdges] = useState({ top: 0, bottom: 0 });
  // biome-ignore lint/correctness/useExhaustiveDependencies: other content, other height
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const read = () => {
      const hidden = (px: number) => (px > 2 ? Math.min(Math.round(px), most) : 0);
      const above = hidden(element.scrollTop);
      const below = hidden(
        element.scrollHeight - element.clientHeight - element.scrollTop,
      );
      setEdges((now) =>
        now.top === above && now.bottom === below
          ? now
          : { top: above, bottom: below },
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
  }, [box, content, most]);
  if (!(top || bottom)) return {};
  return {
    maskImage: `linear-gradient(${top ? `transparent, black ${top}px` : "black"}, ${bottom ? `black calc(100% - ${bottom}px), transparent` : "black"})`,
  };
}
