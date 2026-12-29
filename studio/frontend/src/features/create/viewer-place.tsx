// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useLayoutEffect, useRef, useState } from "react";

import {
  type MediaViewerPlace,
  MediaViewerPlaceContext,
} from "@/components/media-viewer-place";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { MEDIA_RAIL_ROOT_ATTR } from "@/hooks/use-media-rail-width";

import { viewerPlace } from "./viewer-place-math";

const same = (a: MediaViewerPlace | null, b: MediaViewerPlace | null) =>
  JSON.stringify(a) === JSON.stringify(b);

/** An opened picture keeps the page's places: its thumbnails lie where the strip is, its prompt where the page's is. */
export function ViewerPlace({
  open,
  children,
}: { open: boolean; children: ReactNode }) {
  const anchor = useRef<HTMLSpanElement>(null);
  const [place, setPlace] = useState<MediaViewerPlace | null>(null);
  const scale = useUiSpaceScale();
  useLayoutEffect(() => {
    const dock = anchor.current
      ?.closest(`[${MEDIA_RAIL_ROOT_ATTR}]`)
      ?.querySelector<HTMLElement>(".create-dock");
    const page = dock?.parentElement;
    if (!open || !dock || !page) return;
    const measure = () => {
      const next = viewerPlace(
        page.getBoundingClientRect(),
        dock.getBoundingClientRect(),
        Number.parseFloat(getComputedStyle(dock).paddingBottom) || 0,
        { width: window.innerWidth, height: window.innerHeight },
        scale,
      );
      setPlace((now) => (same(now, next) ? now : next));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(page);
    observer.observe(dock);
    return () => observer.disconnect();
  }, [open, scale]);
  return (
    <>
      <span ref={anchor} hidden={true} />
      <MediaViewerPlaceContext.Provider value={open ? place : null}>
        {children}
      </MediaViewerPlaceContext.Provider>
    </>
  );
}
