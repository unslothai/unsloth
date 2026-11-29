// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type CSSProperties, useLayoutEffect, useState } from "react";

import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { createPanelWidthStore } from "@/hooks/use-panel-width";

const LIST_MIN = 260;
/** The detail pane keeps at least this much, so its timing grid stays readable. */
const DETAIL_MIN = 420;

// The former fixed widths: 380px, 480px from the 4xl breakpoint (160rem).
const fallback =
  typeof window !== "undefined" &&
  window.matchMedia?.("(min-width: 160rem)").matches
    ? 480
    : 380;

const store = createPanelWidthStore({
  key: "unsloth_api_log_list_width",
  min: LIST_MIN,
  max: 1400,
  fallback,
  maxViewportFraction: 0.75,
});

/** Drag the divider between the request list and its detail to give either side more room. */
export function useRequestLogSplit() {
  const pane = store.useWidth();
  // State, not a ref: the grid mounts only once there are requests.
  const [grid, setGrid] = useState<HTMLElement | null>(null);
  const [gridWidth, setGridWidth] = useState<number | null>(null);

  useLayoutEffect(() => {
    if (!grid) return;
    const update = () => setGridWidth(grid.clientWidth);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(grid);
    return () => observer.disconnect();
  }, [grid]);

  const cap = gridWidth
    ? Math.max(LIST_MIN, gridWidth / pane.scale - DETAIL_MIN)
    : pane.max;
  const max = Math.min(pane.max, cap);
  const width = Math.min(pane.width, max);

  return {
    ref: setGrid,
    style: {
      "--api-log-list-width": `${width * pane.scale}px`,
    } as CSSProperties,
    handle: (
      <PanelResizeHandle
        edge="right"
        open={true}
        width={width}
        stored={pane.stored}
        min={LIST_MIN}
        max={max}
        scale={pane.scale}
        clamp={(px) => Math.min(store.clamp(px), max)}
        setWidth={(px) => pane.setWidth(Math.min(px, max))}
        resetWidth={pane.resetWidth}
        // The list does not collapse: click does nothing, drag and arrow keys resize, Home resets.
        onToggle={() => {}}
        target={() => grid}
        cssVar="--api-log-list-width"
        measure={() => width}
        label="Resize request list"
        toggleLabel="Resize request list"
        hideTooltip={true}
        dataSlot="api-log-split-handle"
        className="pointer-events-auto"
      />
    ),
  };
}
