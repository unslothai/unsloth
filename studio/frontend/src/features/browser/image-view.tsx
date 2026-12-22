// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { type PointerEvent, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

const PADDING = 16;
const DRAG_START_PX = 4;
/** One wheel notch is about 100 pixels: a fifth larger. A pinch sends many small steps. */
const WHEEL_ZOOM = 0.002;

type Size = { width: number; height: number };
/** A point of the picture (0 to 1 across it) and where on screen it must stay. */
type Anchor = { x: number; y: number; clientX: number; clientY: number };

function clampRatio(value: number): number {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0.5;
}

/** A picture that opens fitted. Past that it scrolls, and drags, with the zoomed spot held still. */
export function ImageView({
  src,
  name,
  scale,
  onScale,
  onError,
  draggable,
}: {
  src: string;
  name: string;
  /** Size relative to the fitted picture. */
  scale: number;
  onScale?: (scale: number) => void;
  onError: () => void;
  /** Off while the pointer marks areas instead. */
  draggable: boolean;
}) {
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const [room, setRoom] = useState<Size | null>(null);
  const [natural, setNatural] = useState<Size | null>(null);
  const anchor = useRef<Anchor | null>(null);
  const drag = useRef<{ id: number; x: number; y: number; left: number; top: number; moved: boolean } | null>(null);
  const [dragging, setDragging] = useState(false);

  useLayoutEffect(() => {
    if (!scroller) return;
    // The border box: scrollbars that come and go must not change the fit, which would bring them back.
    const measure = () =>
      setRoom({
        width: Math.max(1, scroller.offsetWidth - 2 * PADDING),
        height: Math.max(1, scroller.offsetHeight - 2 * PADDING),
      });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(scroller);
    return () => observer.disconnect();
  }, [scroller]);

  const fit = room && natural ? Math.min(1, room.width / natural.width, room.height / natural.height) : null;
  const size = fit && natural ? { width: natural.width * fit * scale, height: natural.height * fit * scale } : null;
  const pannable = Boolean(size && room && (size.width > room.width || size.height > room.height));

  const anchorAt = useCallback(
    (clientX: number, clientY: number): Anchor | null => {
      const box = imageRef.current?.getBoundingClientRect();
      if (!box?.width) return null;
      return {
        x: clampRatio((clientX - box.left) / box.width),
        y: clampRatio((clientY - box.top) / box.height),
        clientX,
        clientY,
      };
    },
    [],
  );

  // The menu and the shortcuts zoom around the middle of what shows, noted as the reader moves.
  const noteMiddle = useCallback(() => {
    const box = scroller?.getBoundingClientRect();
    if (box) anchor.current = anchorAt(box.left + box.width / 2, box.top + box.height / 2);
  }, [scroller, anchorAt]);

  const width = size?.width;
  const height = size?.height;
  useLayoutEffect(() => {
    const held = anchor.current;
    const box = imageRef.current?.getBoundingClientRect();
    if (scroller && held && box && width && height) {
      scroller.scrollBy(box.left + held.x * width - held.clientX, box.top + held.y * height - held.clientY);
    }
    noteMiddle();
  }, [scroller, width, height, noteMiddle]);

  const zoomAt = useCallback(
    (next: number, clientX: number, clientY: number) => {
      anchor.current = anchorAt(clientX, clientY);
      onScale?.(next);
    },
    [anchorAt, onScale],
  );

  useEffect(() => {
    if (!scroller || !onScale) return;
    // A pinch arrives as a wheel with Ctrl held. Not React's onWheel: it is passive, so the app would zoom too.
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const pixels = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? event.deltaY * 16 : event.deltaY;
      zoomAt(scale * Math.exp(-pixels * WHEEL_ZOOM * (Math.abs(pixels) < 40 ? 5 : 1)), event.clientX, event.clientY);
    };
    scroller.addEventListener("wheel", onWheel, { passive: false });
    return () => scroller.removeEventListener("wheel", onWheel);
  }, [scroller, scale, onScale, zoomAt]);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    // Touch scrolls by itself.
    if (!draggable || !pannable || event.button !== 0 || event.pointerType === "touch") return;
    // A press on a scrollbar is not on the content box.
    const box = event.currentTarget.getBoundingClientRect();
    if (event.clientX - box.left > event.currentTarget.clientWidth || event.clientY - box.top > event.currentTarget.clientHeight) return;
    const { scrollLeft, scrollTop } = event.currentTarget;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, left: scrollLeft, top: scrollTop, moved: false };
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const current = drag.current;
    if (current?.id !== event.pointerId) return;
    const dx = event.clientX - current.x;
    const dy = event.clientY - current.y;
    if (!current.moved) {
      if (Math.hypot(dx, dy) < DRAG_START_PX) return;
      current.moved = true;
      setDragging(true);
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    event.currentTarget.scrollTo(current.left - dx, current.top - dy);
  };
  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (drag.current?.id !== event.pointerId) return;
    drag.current = null;
    setDragging(false);
  };

  return (
    <div
      ref={setScroller}
      onScroll={noteMiddle}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={(event) => {
        // Between fitted and the picture's own pixels, at the spot clicked.
        if (draggable && fit) zoomAt(Math.abs(scale - 1) > 0.001 ? 1 : 1 / fit, event.clientX, event.clientY);
      }}
      className={cn(
        "flex size-full overflow-auto bg-muted/20 [overflow-anchor:none]",
        draggable && pannable && (dragging ? "cursor-grabbing select-none" : "cursor-grab"),
      )}
      style={{ padding: PADDING }}
    >
      <img
        ref={imageRef}
        src={src}
        alt={name}
        onError={onError}
        onLoad={(event) => {
          const { naturalWidth, naturalHeight } = event.currentTarget;
          if (naturalWidth && naturalHeight) setNatural({ width: naturalWidth, height: naturalHeight });
        }}
        onDragStart={(event) => event.preventDefault()}
        // Auto margins centre it and, unlike centred flex content, leave every edge reachable by scrolling.
        className={cn("m-auto shrink-0", size ? "max-w-none" : "max-h-full max-w-full object-contain")}
        style={size ?? undefined}
      />
    </div>
  );
}
