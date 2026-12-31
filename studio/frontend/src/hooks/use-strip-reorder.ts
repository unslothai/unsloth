// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type React from "react";
import { useCallback, useLayoutEffect, useRef, useState } from "react";

export interface StripDropCue {
  id: string;
  edge: "before" | "after";
}

// Custom type: drop targets see no file or link.
export const GALLERY_ITEM_DRAG_TYPE = "application/x-unsloth-gallery-item";
export const GALLERY_CLIP_DRAG_TYPE = "application/x-unsloth-gallery-clip";

/** Skips portalled menu and dialog events */
function fromTile(event: React.SyntheticEvent<HTMLElement>): boolean {
  return event.currentTarget.contains(event.target as Node);
}

/** Tiles need `data-reorder-id` in display order; a null afterId means front. */
export function useStripReorder(
  onMove: ((id: string, afterId: string | null) => void) | null,
  {
    axis = "x",
    dragData = (id) => id,
    dragType = GALLERY_ITEM_DRAG_TYPE,
  }: {
    axis?: "x" | "y";
    /** What an image drop target reads as the dragged item's id. */
    dragData?: (id: string) => string;
    dragType?: string;
  } = {},
) {
  const vertical = axis === "y";
  const backKey = vertical ? "ArrowUp" : "ArrowLeft";
  const forwardKey = vertical ? "ArrowDown" : "ArrowRight";
  // A memoized tile may hold stale props.
  const latestMove = useRef(onMove);
  useLayoutEffect(() => {
    latestMove.current = onMove;
  }, [onMove]);
  const dragIdRef = useRef<string | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [cue, setCue] = useState<StripDropCue | null>(null);

  const end = useCallback(() => {
    dragIdRef.current = null;
    setDraggingId(null);
    setCue(null);
  }, []);

  function resolve(
    strip: HTMLElement,
    at: number,
  ): { afterId: string | null; cue: StripDropCue } | null {
    const dragged = dragIdRef.current;
    if (!dragged) return null;
    const tiles = [...strip.querySelectorAll<HTMLElement>("[data-reorder-id]")];
    const order = tiles.map((tile) => tile.dataset.reorderId ?? "");
    let index = tiles.findIndex((tile) => {
      const rect = tile.getBoundingClientRect();
      return vertical ? at < rect.top + rect.height / 2 : at < rect.left + rect.width / 2;
    });
    if (index < 0) index = tiles.length;
    const from = order.indexOf(dragged);
    if (from < 0 || index === from || index === from + 1) return null;
    return {
      afterId: index === 0 ? null : order[index - 1],
      cue:
        index < order.length
          ? { id: order[index], edge: "before" }
          : { id: order[order.length - 1], edge: "after" },
    };
  }

  const stripProps = {
    onDragOver: (event: React.DragEvent<HTMLElement>) => {
      if (!dragIdRef.current || !event.dataTransfer.types.includes(dragType)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "move";
      const next = resolve(event.currentTarget, vertical ? event.clientY : event.clientX)?.cue ?? null;
      setCue((prev) =>
        prev?.id === next?.id && prev?.edge === next?.edge ? prev : next,
      );
    },
    onDragLeave: (event: React.DragEvent<HTMLElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
        setCue(null);
      }
    },
    onDrop: (event: React.DragEvent<HTMLElement>) => {
      const dragged = dragIdRef.current;
      if (!dragged || !event.dataTransfer.types.includes(dragType)) return;
      event.preventDefault();
      const drop = resolve(event.currentTarget, vertical ? event.clientY : event.clientX);
      end();
      if (drop) onMove?.(dragged, drop.afterId);
    },
  };

  const tileProps = useCallback((id: string) => {
    return {
      "data-reorder-id": id,
      draggable: true,
      onDragStart: (event: React.DragEvent<HTMLElement>) => {
        if (!fromTile(event)) return;
        dragIdRef.current = id;
        setDraggingId(id);
        event.dataTransfer.effectAllowed = "copyMove";
        const source = (event.target as HTMLElement).dataset.dragId ?? id;
        event.dataTransfer.setData(dragType, dragData(source));
      },
      onDragEnd: end,
      onKeyDown: (event: React.KeyboardEvent<HTMLElement>) => {
        if (
          !latestMove.current ||
          !fromTile(event) ||
          !event.altKey ||
          (event.key !== backKey && event.key !== forwardKey)
        ) {
          return;
        }
        const strip = event.currentTarget.parentElement;
        if (!strip) return;
        const order = [
          ...strip.querySelectorAll<HTMLElement>("[data-reorder-id]"),
        ].map((tile) => tile.dataset.reorderId ?? "");
        const from = order.indexOf(id);
        event.preventDefault();
        if (event.key === backKey && from > 0) {
          latestMove.current(id, from > 1 ? order[from - 2] : null);
        } else if (event.key === forwardKey && from >= 0 && from < order.length - 1) {
          latestMove.current(id, order[from + 1]);
        }
      },
    };
  }, [backKey, forwardKey, dragType, dragData, end]);

  return { stripProps, tileProps, cue, draggingId };
}
