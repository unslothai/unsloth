// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  EraserIcon,
  MinusSignIcon,
  PlusSignIcon,
  RectangularIcon,
  Redo03Icon,
  Undo03Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type PointerEvent as ReactPointerEvent,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";

import { Slider } from "@/components/ui/slider";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PaintbrushIcon } from "@/lib/paintbrush-icon";
import { cn } from "@/lib/utils";

import type { LocalizedEditMode } from "./api";
import { ANNOTATION_COLORS, TRANSPARENCY_CHECKER } from "./edit-conditioning";
import { type AppliedMask, MASK_OVERLAY_RGBA, maskBelongs, tintMaskPixels } from "./lib/mask-from-text";
import {
  brushRadius,
  colorsInLayer,
  draggedRect,
  emptyHistory,
  paintColors,
  type PaintHistory,
  type PaintOp,
  type PaintPoint,
  type PaintRect,
  paintState,
  pushOp,
  redoOp,
  undoOp,
  visibleOps,
} from "./lib/paint-ops";

const MAX_ZOOM = 8;

type Tool = "brush" | "eraser" | "rect";
type Op = PaintOp<HTMLCanvasElement>;

export interface PaintMemory {
  image: string;
  mode: LocalizedEditMode;
  history: PaintHistory<HTMLCanvasElement>;
}

export interface PaintedLayer {
  /** Small, for the settings panel. */
  preview: string;
  /** What is sent, at the picture's size. Encoded on the first call: it is slow on a large picture. */
  png: () => string;
}

const MASK_COLOR = `rgb(${MASK_OVERLAY_RGBA.mask.slice(0, 3).join(" ")})`;
const TOOLS: ReadonlyArray<{ id: Tool; label: string; icon: IconSvgElement }> = [
  { id: "brush", label: "Brush", icon: PaintbrushIcon },
  { id: "eraser", label: "Eraser", icon: EraserIcon },
  { id: "rect", label: "Rectangle", icon: RectangularIcon },
];

function BarButton({
  label,
  title = label,
  icon,
  pressed,
  disabled,
  onClick,
}: {
  label: string;
  title?: string;
  icon: IconSvgElement;
  pressed?: boolean;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-pressed={pressed}
      title={title}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "grid size-9 shrink-0 cursor-pointer place-items-center rounded-full text-foreground outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-30",
        pressed ? "bg-foreground text-background" : "enabled:hover:bg-wash-8",
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4.5" />
    </button>
  );
}

const BarGap = () => (
  <span aria-hidden={true} className="mx-1.5 h-4.5 w-px shrink-0 bg-border" />
);

function drawOp(ctx: CanvasRenderingContext2D, op: Op): void {
  const { width, height } = ctx.canvas;
  if (op.kind === "clear") {
    ctx.clearRect(0, 0, width, height);
    return;
  }
  if (op.kind === "bitmap") {
    if (op.replace) ctx.clearRect(0, 0, width, height);
    if (!op.empty) ctx.drawImage(op.bitmap, 0, 0, width, height);
    return;
  }
  if (op.kind === "rect") {
    const { x, y, width: w, height: h } = op.rect;
    ctx.fillStyle = ctx.strokeStyle = op.color;
    if (op.line > 0) {
      ctx.lineWidth = op.line;
      ctx.lineJoin = "round";
      ctx.strokeRect(x, y, w, h);
    } else ctx.fillRect(x, y, w, h);
    return;
  }
  drawStroke(ctx, op, op.points);
}

function drawStroke(
  ctx: CanvasRenderingContext2D,
  op: Extract<Op, { kind: "stroke" }>,
  points: readonly PaintPoint[],
): void {
  if (points.length === 0) return;
  ctx.save();
  if (op.erase) ctx.globalCompositeOperation = "destination-out";
  ctx.strokeStyle = op.color;
  ctx.lineWidth = op.radius * 2;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (const point of points) ctx.lineTo(point.x, point.y);
  ctx.stroke();
  ctx.restore();
}

/** The segments a stroke was painted in: one path in one go differs along its soft edges. */
function drawSegments(ctx: CanvasRenderingContext2D, op: Extract<Op, { kind: "stroke" }>): void {
  drawStroke(ctx, op, op.points.slice(0, 1));
  for (let i = 1; i < op.points.length; i++) drawStroke(ctx, op, op.points.slice(i - 1, i + 1));
}

function drawLayer(width: number, height: number, done: readonly Op[], whole: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("No 2D canvas");
  for (const op of visibleOps(done.slice(0, whole))) drawOp(ctx, op);
  for (const op of done.slice(whole)) if (op.kind === "stroke") drawSegments(ctx, op);
  return canvas;
}

const PREVIEW_SIDE = 512;

function shrunk(paint: HTMLCanvasElement): HTMLCanvasElement {
  const scale = Math.min(1, PREVIEW_SIDE / Math.max(paint.width, paint.height));
  const small = document.createElement("canvas");
  small.width = Math.max(1, Math.round(paint.width * scale));
  small.height = Math.max(1, Math.round(paint.height * scale));
  const ctx = small.getContext("2d");
  if (!ctx) throw new Error("No 2D canvas");
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(paint, 0, 0, small.width, small.height);
  return small;
}

function isBlankCanvas(canvas: HTMLCanvasElement): boolean {
  const data = canvas.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height).data;
  if (!data) return true;
  for (let i = 3; i < data.length; i += 4) if (data[i] > 0) return false;
  return true;
}

function exportLayer(paint: HTMLCanvasElement, mode: LocalizedEditMode): string {
  if (mode === "annotate") return paint.toDataURL("image/png");
  const out = document.createElement("canvas");
  out.width = paint.width;
  out.height = paint.height;
  const ctx = out.getContext("2d");
  if (!ctx) throw new Error("No 2D canvas");
  ctx.drawImage(paint, 0, 0);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, out.width, out.height);
  return out.toDataURL("image/png");
}

function decode(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not read the image"));
    img.src = src;
  });
}

async function maskBitmap(
  dataUrl: string,
  width: number,
  height: number,
  overlay: "mask" | "paint" | null,
): Promise<HTMLCanvasElement> {
  const img = await decode(dataUrl);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("No 2D canvas");
  ctx.drawImage(img, 0, 0, width, height);
  if (overlay === null) return canvas;
  const [r, g, b] = MASK_OVERLAY_RGBA[overlay];
  const tinted = tintMaskPixels(ctx.getImageData(0, 0, width, height).data, [r, g, b, 255]);
  ctx.putImageData(new ImageData(tinted, width, height), 0, 0);
  return canvas;
}

function typingIn(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && target.closest("input, textarea, select, [contenteditable]") !== null;
}

export function PaintStage({
  image,
  mode,
  hidden,
  memoryRef,
  applyMask,
  onMaskApplied,
  onLayerChange,
  onColorsChange,
}: {
  image: string;
  mode: LocalizedEditMode;
  hidden: boolean;
  memoryRef: RefObject<PaintMemory | null>;
  applyMask: AppliedMask | null;
  onMaskApplied: () => void;
  onLayerChange: (layer: PaintedLayer | null) => void;
  onColorsChange?: (names: string[]) => void;
}) {
  const annotate = mode === "annotate";
  const [tool, setTool] = useState<Tool>("brush");
  const [brushPct, setBrushPct] = useState(8);
  const [color, setColor] = useState(ANNOTATION_COLORS[0].value);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const [fitted, setFitted] = useState<{ width: number; height: number } | null>(null);
  const [zoom, setZoom] = useState(1);
  const box = fitted && { width: Math.floor(fitted.width * zoom), height: Math.floor(fitted.height * zoom) };
  const [steps, setSteps] = useState({ undo: 0, redo: 0 });
  const [pointer, setPointer] = useState<PaintPoint | null>(null);
  const [drag, setDrag] = useState<PaintRect | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const areaRef = useRef<HTMLDivElement | null>(null);
  const live = useRef<
    ({ pointer: number; pen?: boolean } & ({ op: Extract<Op, { kind: "stroke" }> } | { from: PaintPoint } | { pan: true })) | null
  >(null);
  const touches = useRef(new Map<number, PaintPoint>());
  const pinch = useRef<{ zoom: number; apart: number; at: PaintPoint } | null>(null);
  const ink = annotate ? color : mode === "paint" ? "#ffffff" : MASK_COLOR;
  const [loaded, setLoaded] = useState<{ mode: LocalizedEditMode; image: string } | null>(null);
  const ready = loaded?.mode === mode && loaded.image === image && size !== null;
  const shown = useRef<object | null>(null);
  /** How many steps the last full redraw covered; those after it were painted segment by segment. */
  const whole = useRef(0);

  const publish = useCallback(() => {
    const canvas = canvasRef.current;
    const kept = memoryRef.current;
    if (!canvas || !kept) return;
    const { done, undone } = kept.history;
    setSteps({ undo: done.length, redo: undone.length });
    const state = paintState(done);
    const small = state === "blank" ? null : shrunk(canvas);
    const blank = !small || (state === "check" && isBlankCanvas(small) && isBlankCanvas(canvas));
    const version = {};
    shown.current = version;
    const { width, height } = canvas;
    const redrawn = whole.current;
    let png: string | undefined;
    const encode = () => {
      const now = canvasRef.current;
      // The canvas may hold a stroke still being painted, a later layer, or be gone.
      const same = now && shown.current === version && !live.current;
      const url = exportLayer(same ? now : drawLayer(width, height, done, redrawn), mode);
      // What toDataURL gives instead of an error when the browser cannot encode the canvas.
      if (url === "data:,") throw new Error("Could not encode the layer");
      return url;
    };
    onLayerChange(blank ? null : { preview: exportLayer(small, mode), png: () => (png ??= encode()) });
    onColorsChange?.(
      blank || !annotate
        ? []
        : paintColors(done).flatMap((value) => ANNOTATION_COLORS.find((c) => c.value === value)?.name ?? []),
    );
  }, [annotate, memoryRef, mode, onColorsChange, onLayerChange]);

  const setHistory = useCallback(
    (history: PaintHistory<HTMLCanvasElement>, redraw: boolean) => {
      const kept = memoryRef.current;
      const ctx = canvasRef.current?.getContext("2d");
      if (!kept || !ctx) return;
      memoryRef.current = { ...kept, history };
      if (redraw) {
        ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
        for (const op of visibleOps(history.done)) drawOp(ctx, op);
        whole.current = history.done.length;
      }
      publish();
    },
    [memoryRef, publish],
  );

  // The old layer is dropped at once, so Generate never pairs it with the new source.
  useEffect(() => {
    let current = true;
    live.current = null;
    if (memoryRef.current?.image !== image || memoryRef.current.mode !== mode) {
      memoryRef.current = { image, mode, history: emptyHistory() };
      onLayerChange(null);
      onColorsChange?.([]);
    }
    decode(image)
      .then((img) => {
        if (!current) return;
        setSize({ width: img.naturalWidth, height: img.naturalHeight });
        setLoaded({ mode, image });
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, [image, mode, memoryRef, onLayerChange, onColorsChange]);

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const kept = memoryRef.current;
    if (!ready || !canvas || !kept || !size) return;
    canvas.width = size.width;
    canvas.height = size.height;
    setHistory(kept.history, true);
  }, [ready, size, memoryRef, setHistory]);

  useEffect(() => {
    if (!applyMask || !ready || !size) return;
    if (!maskBelongs(applyMask, image, annotate)) {
      onMaskApplied();
      return;
    }
    let current = true;
    const overlay = annotate ? null : mode === "paint" ? "paint" : "mask";
    maskBitmap(applyMask.dataUrl, size.width, size.height, overlay)
      .then((bitmap) => {
        const latest = memoryRef.current;
        if (!current || !latest) return;
        const pixels = annotate
          ? bitmap.getContext("2d")?.getImageData(0, 0, bitmap.width, bitmap.height).data
          : undefined;
        const op: Op = {
          kind: "bitmap",
          bitmap,
          replace: !applyMask.additive,
          empty: applyMask.empty === true,
          colors: pixels && colorsInLayer(pixels, ANNOTATION_COLORS.map((c) => c.value)),
        };
        setHistory(pushOp(latest.history, op), true);
        onMaskApplied();
      })
      .catch(() => current && onMaskApplied());
    return () => {
      current = false;
    };
  }, [annotate, applyMask, image, memoryRef, mode, onMaskApplied, ready, setHistory, size]);

  useLayoutEffect(() => {
    const area = areaRef.current;
    if (!area || !size) return;
    const fit = () => {
      const { offsetWidth, offsetHeight } = area;
      if (!offsetWidth || !offsetHeight) return;
      const scale = Math.min(offsetWidth / size.width, offsetHeight / size.height);
      setFitted({ width: size.width * scale, height: size.height * scale });
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(area);
    return () => observer.disconnect();
  }, [size]);

  const placeOf = useCallback((client: PaintPoint): PaintPoint | null => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect?.width || !rect.height) return null;
    return { x: (client.x - rect.left) / rect.width, y: (client.y - rect.top) / rect.height };
  }, []);
  const zoomTo = useCallback((next: number, place: PaintPoint | null, client: PaintPoint) => {
    flushSync(() => setZoom(Math.min(MAX_ZOOM, Math.max(1, next))));
    const rect = canvasRef.current?.getBoundingClientRect();
    const area = areaRef.current;
    if (!rect || !area || !place) return;
    area.scrollLeft += rect.left + place.x * rect.width - client.x;
    area.scrollTop += rect.top + place.y * rect.height - client.y;
  }, []);
  const zoomBy = (factor: number) => {
    const rect = areaRef.current?.getBoundingClientRect();
    if (!rect) return;
    const middle = { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    zoomTo(zoom * factor, placeOf(middle), middle);
  };
  useEffect(() => {
    const area = areaRef.current;
    if (!area) return;
    // Not React's onWheel: it is passive and cannot stop page zoom.
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const client = { x: event.clientX, y: event.clientY };
      zoomTo(zoom * Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.05 : 0.01)), placeOf(client), client);
    };
    area.addEventListener("wheel", onWheel, { passive: false });
    return () => area.removeEventListener("wheel", onWheel);
  }, [placeOf, zoom, zoomTo]);

  const undo = useCallback(() => {
    if (memoryRef.current && !live.current) setHistory(undoOp(memoryRef.current.history), true);
  }, [memoryRef, setHistory]);
  const redo = useCallback(() => {
    if (memoryRef.current && !live.current) setHistory(redoOp(memoryRef.current.history), true);
  }, [memoryRef, setHistory]);

  useEffect(() => {
    if (hidden) return;
    const onKey = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if ((key !== "z" && !(key === "y" && event.ctrlKey)) || !(event.metaKey || event.ctrlKey) || event.altKey) return;
      if (event.defaultPrevented || typingIn(event.target)) return;
      event.preventDefault();
      if (event.shiftKey || key === "y") redo();
      else undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hidden, redo, undo]);

  const at = (event: ReactPointerEvent<HTMLCanvasElement>): PaintPoint => {
    const rect = event.currentTarget.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * (size?.width ?? 0),
      y: ((event.clientY - rect.top) / rect.height) * (size?.height ?? 0),
    };
  };
  const radius = size ? brushRadius(brushPct, size.width, size.height, annotate) : 0;

  const pinchState = () => {
    const [a, b] = [...touches.current.values()];
    return { apart: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)), middle: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } };
  };
  const dropLive = () => {
    if (!live.current) return;
    live.current = null;
    setDrag(null);
    if (memoryRef.current) setHistory(memoryRef.current.history, true);
  };
  const startPinch = () => {
    dropLive();
    const { apart, middle } = pinchState();
    const place = placeOf(middle);
    pinch.current = place && { zoom, apart, at: place };
  };

  const onDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ready || !ctx || ![0, 1, 5].includes(event.button)) return;
    const pen = event.pointerType === "pen";
    // A hand resting on the screen beside the pen neither paints nor zooms.
    if (event.pointerType === "touch" && live.current?.pen) return;
    if (pen && touches.current.size > 0) {
      touches.current.clear();
      pinch.current = null;
      dropLive();
    }
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
    }
    if (event.pointerType === "touch") {
      touches.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (touches.current.size > 1) {
        startPinch();
        return;
      }
    }
    if (live.current) return;
    const pointer = event.pointerId;
    if (event.button === 1) {
      event.preventDefault();
      live.current = { pointer, pan: true };
      return;
    }
    const point = at(event);
    const erase = tool === "eraser" || event.button === 5;
    if (tool === "rect" && !erase) {
      live.current = { pointer, pen, from: point };
      return;
    }
    const op = { kind: "stroke", erase, color: ink, radius, points: [point] } as const;
    const stroke = { ...op, points: [point] };
    live.current = { pointer, pen, op: stroke };
    drawStroke(ctx, stroke, [point]);
  };
  const onMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (touches.current.has(event.pointerId)) touches.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pinch.current) {
      if (touches.current.size < 2) return;
      const { apart, middle } = pinchState();
      zoomTo((pinch.current.zoom * apart) / pinch.current.apart, pinch.current.at, middle);
      return;
    }
    const point = at(event);
    setPointer(point);
    const drawing = live.current;
    const ctx = canvasRef.current?.getContext("2d");
    if (!drawing || !ctx || !size || drawing.pointer !== event.pointerId) return;
    if ("pan" in drawing) {
      areaRef.current?.scrollBy(-event.movementX, -event.movementY);
      return;
    }
    if ("from" in drawing) {
      setDrag(draggedRect(drawing.from, point, size.width, size.height));
      return;
    }
    const last = drawing.op.points[drawing.op.points.length - 1];
    drawing.op.points.push(point);
    drawStroke(ctx, drawing.op, [last, point]);
  };
  const onUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    touches.current.delete(event.pointerId);
    if (pinch.current) {
      if (touches.current.size === 0) pinch.current = null;
      return;
    }
    const drawing = live.current;
    const kept = memoryRef.current;
    if (!drawing || drawing.pointer !== event.pointerId) return;
    if (event.type === "pointercancel") {
      dropLive();
      return;
    }
    live.current = null;
    setDrag(null);
    if (!kept || !size || "pan" in drawing) return;
    if ("op" in drawing) {
      setHistory(pushOp(kept.history, drawing.op), false);
      return;
    }
    const rect = draggedRect(drawing.from, at(event), size.width, size.height);
    if (rect) setHistory(pushOp(kept.history, { kind: "rect", color: ink, rect, line: annotate ? radius * 2 : 0 }), true);
  };

  const scale = box && size ? box.width / size.width : 0;
  const sizeless = tool === "rect" && !annotate;
  return (
    <div
      data-testid="images-paint-stage"
      className={cn(
        "flex min-h-0 flex-1 flex-col items-center gap-3 px-6 py-4 low:gap-1.5 low:py-1",
        hidden && "hidden",
      )}
    >
      <div
        ref={areaRef}
        className={cn(
          "relative flex min-h-20 w-full min-w-0 flex-1 low:min-h-0",
          zoom > 1 ? "overflow-auto" : "overflow-hidden",
        )}
      >
        <div
          className="media-stage-shadow relative m-auto shrink-0 overflow-hidden shadow-sm"
          style={{ width: box?.width ?? 0, height: box?.height ?? 0, ...TRANSPARENCY_CHECKER }}
        >
          <img src={image} alt="The image being edited" draggable={false} className="block size-full select-none" />
          <canvas
            ref={canvasRef}
            data-testid={annotate || mode === "paint" ? "localized-edit-canvas" : "mask-canvas"}
            aria-label={annotate ? "Draw marks on the image" : "Paint the area to change"}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
            onPointerLeave={() => setPointer(null)}
            className={cn(
              "absolute inset-0 size-full touch-none",
              tool === "rect" ? "cursor-crosshair" : "cursor-none",
              mode === "mask" && "opacity-55",
            )}
          />
          {drag && (
            <div
              className="pointer-events-none absolute border border-white shadow-[0_0_0_1px_rgb(0_0_0/0.5)]"
              style={{
                backgroundColor: "rgb(255 255 255 / 0.2)",
                left: drag.x * scale,
                top: drag.y * scale,
                width: drag.width * scale,
                height: drag.height * scale,
              }}
            />
          )}
          {pointer && tool !== "rect" && (
            <div
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full border border-white shadow-[0_0_0_1px_rgb(0_0_0/0.6)]"
              style={{
                left: pointer.x * scale,
                top: pointer.y * scale,
                width: Math.max(4, radius * 2 * scale),
                height: Math.max(4, radius * 2 * scale),
              }}
            />
          )}
        </div>
      </div>
      <div
        role="toolbar"
        aria-label="Painting tools"
        className="create-pane flex max-w-full shrink-0 flex-wrap items-center justify-center gap-0.5 rounded-[26px] bg-card p-1.5 shadow-[var(--composer-shadow)]"
      >
        {TOOLS.map(({ id, label, icon }) => (
          <BarButton
            key={id}
            label={label}
            icon={icon}
            pressed={tool === id}
            onClick={() => setTool(id)}
          />
        ))}
        <div
          className={cn(
            "ml-2.5 mr-1.5 flex items-center gap-2.5 text-muted-foreground transition-opacity",
            sizeless && "opacity-40",
          )}
        >
          <span aria-hidden={true} className="size-1.5 rounded-full bg-current" />
          <Slider
            aria-label="Brush size"
            className="w-24 low:@max-[44rem]:w-12 data-disabled:opacity-100 [--slider-thumb-size:calc(14px*var(--ui-space-scale,1))]"
            disabled={sizeless}
            value={[brushPct]}
            min={1}
            max={25}
            step={1}
            onValueChange={([next]) => setBrushPct(next)}
          />
          <span aria-hidden={true} className="size-3.5 rounded-full bg-current" />
        </div>
        {annotate && (
          <div className="ml-1.5 flex items-center gap-2 pr-1">
            {ANNOTATION_COLORS.map((c) => (
              <button
                key={c.value}
                type="button"
                aria-label={c.name}
                title={c.name}
                aria-pressed={color === c.value}
                onClick={() => setColor(c.value)}
                className={cn(
                  "size-5 cursor-pointer rounded-full outline-none ring-offset-2 ring-offset-card transition-transform hover:scale-110 focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none",
                  color === c.value && "ring-2 ring-foreground",
                )}
                style={{ backgroundColor: c.value }}
              />
            ))}
          </div>
        )}
        <span className="contents @max-[36rem]:hidden low:@max-[44rem]:hidden">
          <BarGap />
        </span>
        <div className="flex items-center gap-0.5">
          <BarButton label="Undo" icon={Undo03Icon} disabled={steps.undo === 0} onClick={undo} />
          <BarButton label="Redo" icon={Redo03Icon} disabled={steps.redo === 0} onClick={redo} />
          <BarButton
            label="Clear"
            icon={TrashIcon}
            disabled={steps.undo === 0}
            onClick={() => memoryRef.current && setHistory(pushOp(memoryRef.current.history, { kind: "clear" }), true)}
          />
          <span className="contents low:@max-[44rem]:hidden">
            <BarGap />
          </span>
          <BarButton label="Zoom out" icon={MinusSignIcon} disabled={zoom <= 1} onClick={() => zoomBy(1 / 1.5)} />
          <button
            type="button"
            aria-label="Fit the picture"
            title="Fit the picture"
            className="h-9 min-w-12 low:@max-[44rem]:hidden cursor-pointer rounded-full text-center text-ui-13 font-medium tabular-nums text-foreground outline-none transition-colors hover:bg-wash-8 focus-visible:ring-2 focus-visible:ring-ring"
            onClick={() => setZoom(1)}
          >
            {Math.round(zoom * 100)}%
          </button>
          <BarButton
            label="Zoom in"
            title="Zoom in (or pinch, or Ctrl/Cmd and scroll)"
            icon={PlusSignIcon}
            disabled={zoom >= MAX_ZOOM}
            onClick={() => zoomBy(1.5)}
          />
        </div>
      </div>
    </div>
  );
}
