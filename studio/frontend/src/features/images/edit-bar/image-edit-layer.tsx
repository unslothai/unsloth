// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type CSSProperties, type PointerEvent as ReactPointerEvent, useEffect, useLayoutEffect, useRef, useState } from "react";

import { FLOATING, type ViewerEditor } from "@/components/media-viewer";
import { useT } from "@/i18n";
import { isImeKey } from "@/lib/ime-key";
import { cn } from "@/lib/utils";
import { type Box, ERASE_COLOR, type Pin, type Point, type Stroke, cropBox, grownBox, hasShape, isLoop, shapeRatio } from "./edit-geometry";
import { useEditJob } from "./edit-job";
import { useEditSession } from "./edit-session";

type Size = { width: number; height: number };

const share = (box: Box, size: Size): CSSProperties => ({
  left: `${(box.left / size.width) * 100}%`,
  top: `${(box.top / size.height) * 100}%`,
  width: `${(box.width / size.width) * 100}%`,
  height: `${(box.height / size.height) * 100}%`,
});

const around = (box: Box, size: Size): CSSProperties =>
  share({ left: -box.left, top: -box.top, width: box.width, height: box.height }, size);

function pointIn(event: { clientX: number; clientY: number }, element: Element): Point {
  const rect = element.getBoundingClientRect();
  return {
    x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
    y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
  };
}

function Strokes({
  strokes,
  size,
  fillLoops = false,
  className,
}: { strokes: readonly Stroke[]; size: Size; fillLoops?: boolean; className?: string }) {
  if (strokes.length === 0 || !size.width) return null;
  const shorter = Math.min(size.width, size.height);
  return (
    <svg
      aria-hidden="true"
      viewBox={`0 0 ${size.width} ${size.height}`}
      className={cn("pointer-events-none absolute inset-0 size-full", className)}
    >
      {strokes.map((stroke, at) => (
        <path
          // biome-ignore lint/suspicious/noArrayIndexKey: strokes are only added and removed at the end
          key={at}
          d={stroke.points
            .map(({ x, y }, i) => `${i ? "L" : "M"}${(x * size.width).toFixed(1)} ${(y * size.height).toFixed(1)}`)
            .concat(stroke.points.length === 1 ? ["l0.01 0"] : [])
            .join("")}
          fill={fillLoops && isLoop(stroke) ? stroke.color : "none"}
          stroke={stroke.color}
          strokeWidth={Math.max(2, stroke.width * shorter)}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </svg>
  );
}

function DrawSurface({ size, erase }: { size: Size; erase: boolean }) {
  const { set } = useEditSession.getState();
  const width = useEditSession((state) => state.thickness);
  const ink = useEditSession((state) => state.color);
  const [drawing, setDrawing] = useState<Stroke | null>(null);
  const live = useRef<Stroke | null>(null);
  const brush = useRef<HTMLSpanElement>(null);
  const across = width * Math.min(size.width, size.height);
  const moveBrush = (event: ReactPointerEvent) => {
    const at = pointIn(event, event.currentTarget);
    if (!brush.current) return;
    brush.current.style.left = `${at.x * 100}%`;
    brush.current.style.top = `${at.y * 100}%`;
    brush.current.style.opacity = event.pointerType === "touch" ? "0" : "1";
  };
  const end = () => {
    const stroke = live.current;
    live.current = null;
    setDrawing(null);
    if (!stroke) return;
    const { marks, erased } = useEditSession.getState();
    set(erase ? { erased: [...erased, stroke] } : { marks: [...marks, stroke] });
  };
  return (
    <div
      className="absolute inset-0 cursor-none touch-none"
      onPointerDown={(event) => {
        event.stopPropagation();
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        live.current = {
          color: erase ? ERASE_COLOR : ink,
          width,
          points: [pointIn(event, event.currentTarget)],
        };
        setDrawing(live.current);
      }}
      onPointerMove={(event) => {
        moveBrush(event);
        const stroke = live.current;
        if (!stroke) return;
        const surface = event.currentTarget;
        const moves = event.nativeEvent.getCoalescedEvents?.() ?? [];
        const points = (moves.length > 0 ? moves : [event.nativeEvent]).map((move) => pointIn(move, surface));
        live.current = { ...stroke, points: [...stroke.points, ...points] };
        setDrawing(live.current);
      }}
      onPointerUp={end}
      onPointerCancel={end}
      onPointerLeave={() => {
        if (brush.current) brush.current.style.opacity = "0";
      }}
    >
      {drawing && <Strokes strokes={[drawing]} size={size} className={erase ? "opacity-60" : undefined} />}
      <span
        ref={brush}
        aria-hidden="true"
        className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 rounded-full opacity-0 shadow-[0_0_0_1.5px_#fff,0_0_0_2.5px_rgba(0,0,0,0.5)]"
        style={{
          width: Math.max(6, across),
          height: Math.max(6, across),
          background: erase ? "rgb(255 32 32 / 0.35)" : ink,
        }}
      />
    </div>
  );
}

function PinNote({ pin }: { pin: Pin }) {
  const t = useT();
  const { set } = useEditSession.getState();
  const field = useRef<HTMLTextAreaElement>(null);
  useEffect(() => field.current?.focus(), []);
  const pins = () => useEditSession.getState().pins;
  const remove = () =>
    set({ pins: pins().filter((other) => other.id !== pin.id).map((other, at) => ({ ...other, id: at + 1 })), openPin: null });
  return (
    <div
      className={cn(
        "absolute z-20 flex w-64 items-start gap-1 rounded-2xl p-1.5 pl-3 shadow-lg",
        FLOATING,
        "hover:bg-card dark:hover:bg-[color-mix(in_oklab,var(--card),var(--foreground)_6%)]",
        pin.at.x > 0.6 ? "-translate-x-full" : "",
        pin.at.y > 0.7 ? "-translate-y-full" : "",
      )}
      style={{
        left: `calc(${pin.at.x * 100}% + ${pin.at.x > 0.6 ? -20 : 20}px)`,
        top: `calc(${pin.at.y * 100}% + ${pin.at.y > 0.7 ? 14 : -14}px)`,
      }}
      onPointerDown={(event) => event.stopPropagation()}
    >
      <textarea
        dir="auto"
        ref={field}
        value={pin.text}
        rows={1}
        aria-label={t("imageEdit.pinNote", { number: pin.id })}
        placeholder={t("imageEdit.pinPlaceholder")}
        onChange={(event) =>
          set({ pins: pins().map((other) => (other.id === pin.id ? { ...other, text: event.target.value } : other)) })
        }
        onKeyDown={(event) => {
          if (event.key !== "Enter" || event.shiftKey || isImeKey(event.nativeEvent)) return;
          event.preventDefault();
          if (pin.text.trim()) set({ openPin: null });
          else remove();
        }}
        className="field-sizing-content max-h-28 min-w-0 flex-1 resize-none bg-transparent py-1 text-sm outline-none placeholder:text-muted-foreground"
      />
      <button
        type="button"
        aria-label={t("imageEdit.removePin", { number: pin.id })}
        title={t("imageEdit.removePin", { number: pin.id })}
        onClick={remove}
        className="flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      >
        <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-4" />
      </button>
    </div>
  );
}

function Pins({ active }: { active: boolean }) {
  const t = useT();
  const pins = useEditSession((state) => state.pins);
  const openPin = useEditSession((state) => state.openPin);
  const { set } = useEditSession.getState();
  const add = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (event.button !== 0) return;
    event.preventDefault();
    const at = pointIn(event, event.currentTarget);
    const kept = pins.filter((pin) => pin.text.trim()).map((pin, index) => ({ ...pin, id: index + 1 }));
    set({ pins: [...kept, { id: kept.length + 1, at, text: "" }], openPin: kept.length + 1 });
  };
  const opened = pins.find((pin) => pin.id === openPin);
  return (
    <>
      {active && <div className="absolute inset-0 cursor-crosshair touch-none" onPointerDown={add} />}
      {pins.map((pin) => (
        <button
          key={pin.id}
          type="button"
          disabled={!active}
          aria-label={t("imageEdit.pinNote", { number: pin.id })}
          title={pin.text || undefined}
          onClick={() => set({ openPin: pin.id })}
          className="absolute z-10 flex size-7 -translate-x-1/2 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full bg-[#ff2020] text-xs font-semibold text-white shadow-[0_0_0_2px_#fff,0_2px_6px_rgba(0,0,0,0.35)] outline-none focus-visible:ring-4 focus-visible:ring-ring"
          style={{ left: `${pin.at.x * 100}%`, top: `${pin.at.y * 100}%` }}
        >
          {pin.id}
        </button>
      ))}
      {active && opened && <PinNote key={opened.id} pin={opened} />}
    </>
  );
}

const NUDGE: Record<string, Point> = {
  ArrowLeft: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
  ArrowUp: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
};

function ResizeSurface({ size }: { size: Size }) {
  const t = useT();
  const shape = useEditSession((state) => state.shape);
  const extend = useEditSession((state) => state.extend);
  const center = useEditSession((state) => state.center);
  const { set } = useEditSession.getState();
  const ratio = shapeRatio(shape);
  const larger = grownBox(size.width, size.height, ratio);
  const first = useRef(hasShape(size.width, size.height, ratio));
  useEffect(() => {
    if (first.current) useEditSession.getState().set({ shape: "16:9" });
  }, []);
  const grab = useRef<{ from: Point; center: Point } | null>(null);
  if (extend) {
    return (
      <div className="pointer-events-none absolute border-2 border-dashed border-white/80 bg-black/30" style={around(larger, size)} />
    );
  }
  const box = cropBox(size.width, size.height, ratio, center);
  const middle = { x: (box.left + box.width / 2) / size.width, y: (box.top + box.height / 2) / size.height };
  return (
    <div className="absolute inset-0 touch-none overflow-hidden">
      {/* biome-ignore lint/a11y/useSemanticElements: a frame to move, not a form field */}
      <div
        role="group"
        // biome-ignore lint/a11y/noNoninteractiveTabindex: the arrow keys move it
        tabIndex={0}
        aria-label={t("imageEdit.cropHint")}
        className="absolute cursor-move shadow-[0_0_0_9999px_rgba(0,0,0,0.6)] outline-2 -outline-offset-2 outline-white focus-visible:outline-4 focus-visible:-outline-offset-4"
        style={share(box, size)}
        onKeyDown={(event) => {
          const by = NUDGE[event.key];
          if (!by) return;
          event.preventDefault();
          const step = event.shiftKey ? 0.1 : 0.02;
          set({ center: { x: middle.x + by.x * step, y: middle.y + by.y * step } });
        }}
        onPointerDown={(event) => {
          event.stopPropagation();
          if (event.button !== 0) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          grab.current = {
            from: { x: event.clientX, y: event.clientY },
            center: middle,
          };
        }}
        onPointerMove={(event) => {
          const held = grab.current;
          if (!held) return;
          set({
            center: {
              x: held.center.x + (event.clientX - held.from.x) / size.width,
              y: held.center.y + (event.clientY - held.from.y) / size.height,
            },
          });
        }}
        onPointerUp={() => {
          grab.current = null;
        }}
        onPointerCancel={() => {
          grab.current = null;
        }}
      >
        <span aria-hidden="true" className="absolute inset-y-0 left-1/3 w-px bg-white/40" />
        <span aria-hidden="true" className="absolute inset-y-0 left-2/3 w-px bg-white/40" />
        <span aria-hidden="true" className="absolute inset-x-0 top-1/3 h-px bg-white/40" />
        <span aria-hidden="true" className="absolute inset-x-0 top-2/3 h-px bg-white/40" />
      </div>
    </div>
  );
}

function Original({ read }: { read: () => Promise<Blob> }) {
  const peek = useEditSession((state) => state.peek);
  const [url, setUrl] = useState<string | null>(null);
  const latest = useRef(read);
  useEffect(() => {
    if (!peek || url) return;
    let live = true;
    void latest.current().then(
      (blob) => live && setUrl(URL.createObjectURL(blob)),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [peek, url]);
  useEffect(() => () => void (url && URL.revokeObjectURL(url)), [url]);
  return peek && url ? <img src={url} alt="" className="absolute inset-0 size-full bg-black object-contain" /> : null;
}

export default function ImageEditLayer({ itemKey, before }: { itemKey: string; before?: ViewerEditor["before"] }) {
  const root = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<Size>({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = root.current;
    if (!element) return;
    const measure = () => setSize({ width: element.clientWidth, height: element.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const mode = useEditSession((state) => state.mode);
  const marks = useEditSession((state) => state.marks);
  const erased = useEditSession((state) => state.erased);
  const job = useEditJob((state) => (state.job?.key === itemKey ? state.job : null));
  const drawing = job ? null : mode;
  const described = mode !== "erase" && mode !== "resize" && (!job || job.tool === "describe");
  const shape = useEditSession((state) => state.shape);
  const extend = useEditSession((state) => state.extend);
  let shrink = 1;
  if (job?.canvas) shrink = Math.min(job.canvas.of.width / job.canvas.width, job.canvas.of.height / job.canvas.height);
  else if (drawing === "resize" && extend && size.width > 0) {
    const larger = grownBox(size.width, size.height, shapeRatio(shape));
    shrink = Math.min(size.width / larger.width, size.height / larger.height);
  }
  // Rounded, or the picture's own rounding keeps nudging it.
  shrink = Math.round(shrink * 100) / 100;
  useLayoutEffect(() => useEditSession.getState().set({ shrink }), [shrink]);
  return (
    <div ref={root} data-edit-layer="" className={cn("absolute inset-0", !drawing && "pointer-events-none")}>
      {size.width > 0 && (
        <>
          {described && <Strokes strokes={marks} size={size} />}
          {(mode === "erase" || job?.tool === "erase") && <Strokes strokes={erased} size={size} fillLoops={true} className="opacity-60" />}
          {(drawing === "markup" || drawing === "erase") && <DrawSurface size={size} erase={drawing === "erase"} />}
          {described && <Pins active={drawing === "comment"} />}
          {drawing === "resize" && <ResizeSurface size={size} />}
        </>
      )}
      {before && <Original key={itemKey} read={before} />}
      {job && (
        <div className="absolute overflow-hidden" style={job.canvas ? around(job.canvas, job.canvas.of) : { inset: 0 }}>
          {job.progress?.preview ? (
            <img src={job.progress.preview} alt="" className="size-full object-fill" />
          ) : (
            <span className="block size-full animate-pulse bg-black/30 motion-reduce:animate-none" />
          )}
        </div>
      )}
    </div>
  );
}
