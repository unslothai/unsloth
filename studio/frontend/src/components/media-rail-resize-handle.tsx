// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useRef, useState } from "react";

import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import {
  MEDIA_RAIL_ROOT_ATTR,
  MEDIA_RAIL_WIDTH_MIN,
  type MediaRailKind,
  useMediaRailWidth,
} from "@/hooks/use-media-rail-width";
import { cn } from "@/lib/utils";

const RAIL_BOX_WIDTH: Record<MediaRailKind, string> = {
  images: "min(var(--media-rail-width,calc(336px*var(--ui-space-scale,1))),calc(100% - var(--media-header-min-width,13rem)))",
  video: "min(var(--media-rail-width,calc(336px*var(--ui-space-scale,1))),calc(100% - var(--media-header-min-width,13rem)))",
  audio: "min(var(--media-rail-width,calc(336px*var(--ui-space-scale,1))),calc(100% - 13rem))",
};

export function MediaRailResizeHandle({
  kind,
  placement = "rail",
  className,
}: {
  kind: MediaRailKind;
  placement?: "rail" | "page";
  className?: string;
}) {
  const rail = useMediaRailWidth(kind);
  const anchorRef = useRef<HTMLSpanElement>(null);
  const root = () =>
    anchorRef.current?.closest<HTMLElement>(`[${MEDIA_RAIL_ROOT_ATTR}]`) ?? null;
  const [cap, setCap] = useState<number | null>(null);
  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    const block = placement === "page" ? anchor?.parentElement : anchor?.parentElement?.parentElement;
    if (!block) return;
    const update = () => {
      const style = getComputedStyle(block);
      const inner =
        placement === "page"
          ? block.clientWidth
          : block.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
      // A 0px header inset beats the fallback, as in CSS var().
      const rightInset = parseFloat(
        style.getPropertyValue("--studio-chat-header-right-inset").trim() ||
          style.getPropertyValue("--studio-window-control-inset").trim(),
      ) || 0;
      const previewMinimum = kind === "audio" ? 13 * rem : 14 * rem * rail.scale + rightInset;
      setCap((inner - previewMinimum) / rail.scale);
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(block);
    return () => observer.disconnect();
  }, [kind, placement, rail.scale]);
  // The cap can fall below the stored minimum at high UI scale.
  const max = cap === null ? rail.max : Math.max(0, Math.min(rail.max, cap));
  const width = Math.min(rail.width, max);
  const handle = (
    <PanelResizeHandle
      edge="right"
      open={true}
      width={width}
      stored={rail.stored}
      min={Math.min(MEDIA_RAIL_WIDTH_MIN, max)}
      max={max}
      scale={rail.scale}
      clamp={(px) => Math.min(rail.clamp(px), max)}
      // A capped pull past the edge keeps the stored preference.
      setWidth={(px) => rail.setWidth(Math.min(px, max))}
      resetWidth={rail.resetWidth}
      doubleClickResets={true}
      onToggle={() => {}}
      target={root}
      cssVar="--media-rail-width"
      measure={() => width}
      label="Resize settings panel"
      toggleLabel="Resize settings panel"
      hideTooltip={true}
      dataSlot="media-rail-resize-handle"
      className="pointer-events-auto"
    />
  );
  if (placement === "page") {
    return (
      <span
        ref={anchorRef}
        className={cn(
          "pointer-events-none absolute bottom-0 left-0 top-[var(--studio-content-top-inset,0px)] z-50",
          className,
        )}
        style={{ width: RAIL_BOX_WIDTH[kind] }}
      >
        {handle}
      </span>
    );
  }
  return (
    <span ref={anchorRef} className={className}>
      {handle}
    </span>
  );
}
