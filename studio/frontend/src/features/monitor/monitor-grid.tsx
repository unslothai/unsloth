// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  DragDropVerticalIcon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  MAX_SPAN,
  type WidgetSize,
  type WidgetSpan,
  arrangeWidgets,
  clampSpan,
  mergeOrder,
  moveWidget,
  useMonitorLayoutStore,
} from "./layout";

export type MonitorWidget = {
  id: string;
  title: string;
  span: WidgetSpan;
  element: ReactNode;
};

// Spans are stored for the four column grid; narrower grids cap them.
const SPAN_CLASS: Record<WidgetSpan, string> = {
  1: "",
  2: "@2xl/page:col-span-2",
  3: "@2xl/page:col-span-2 @5xl/page:col-span-3",
  4: "@2xl/page:col-span-2 @5xl/page:col-span-4",
};
const HEIGHT_STEP_PX = 8;
const EDGES = [
  {
    key: "top",
    sx: 0,
    sy: -1,
    className: "inset-x-5 -top-1.5 h-3 cursor-ns-resize",
  },
  {
    key: "bottom",
    sx: 0,
    sy: 1,
    className: "inset-x-5 -bottom-1.5 h-3 cursor-ns-resize",
  },
  {
    key: "left",
    sx: -1,
    sy: 0,
    className: "inset-y-5 -left-1.5 w-3 cursor-ew-resize",
  },
  {
    key: "right",
    sx: 1,
    sy: 0,
    className: "inset-y-5 -right-1.5 w-3 cursor-ew-resize",
  },
  {
    key: "top-left",
    sx: -1,
    sy: -1,
    className: "-top-1.5 -left-1.5 size-5 cursor-nwse-resize",
  },
  {
    key: "top-right",
    sx: 1,
    sy: -1,
    className: "-top-1.5 -right-1.5 size-5 cursor-nesw-resize",
  },
  {
    key: "bottom-left",
    sx: -1,
    sy: 1,
    className: "-bottom-1.5 -left-1.5 size-5 cursor-nesw-resize",
  },
] as const;

function gridMetrics(grid: HTMLElement): {
  columns: number;
  column: number;
  gap: number;
} {
  const style = window.getComputedStyle(grid);
  const columns = Math.max(
    1,
    style.gridTemplateColumns.split(" ").filter(Boolean).length,
  );
  const gap = Number.parseFloat(style.columnGap) || 0;
  return {
    columns,
    gap,
    column: (grid.clientWidth - gap * (columns - 1)) / columns,
  };
}

function WidgetFrame({
  widget,
  size,
  editing,
  dragging,
  gridRef,
  onDragStart,
  onDragEnter,
  onDragEnd,
  onMove,
  onResize,
  onHide,
  focusRef,
}: {
  widget: MonitorWidget;
  size: WidgetSize | undefined;
  editing: boolean;
  dragging: boolean;
  gridRef: RefObject<HTMLDivElement | null>;
  onDragStart: () => void;
  onDragEnter: () => void;
  onDragEnd: () => void;
  onMove: (delta: -1 | 1) => void;
  onResize: (size: WidgetSize | null) => void;
  onHide: () => void;
  focusRef: (node: HTMLButtonElement | null) => void;
}): ReactElement {
  const frameRef = useRef<HTMLDivElement>(null);
  const resizing = useRef(false);
  const [draft, setDraft] = useState<WidgetSize | null>(null);
  const shown = draft ?? size;
  const span = shown?.span ?? widget.span;
  const height = shown?.height;

  /** `sx` / `sy`: growth direction per axis; 0 leaves it alone. */
  function startResize(
    event: PointerEvent<HTMLElement>,
    sx: -1 | 0 | 1,
    sy: -1 | 0 | 1,
  ): void {
    const frame = frameRef.current;
    const grid = gridRef.current;
    if (!frame || !grid || event.button !== 0) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    resizing.current = true;
    event.currentTarget.setPointerCapture(event.pointerId);
    const start = { x: event.clientX, y: event.clientY };
    const box = frame.getBoundingClientRect();
    const { columns, column, gap } = gridMetrics(grid);
    const handle = event.currentTarget;
    let latest: WidgetSize = { span, height };
    const move = (moveEvent: globalThis.PointerEvent): void => {
      const width = box.width + sx * (moveEvent.clientX - start.x);
      const fit = Math.max(
        1,
        Math.min(columns, Math.round((width + gap) / (column + gap))),
      );
      let nextSpan = span;
      if (sx === 0) {
        nextSpan = span;
      } else if (columns >= MAX_SPAN) {
        nextSpan = clampSpan(fit);
      } else if (columns > 1) {
        nextSpan = fit >= columns ? (Math.max(span, columns) as WidgetSpan) : 1;
      }
      const rawHeight = box.height + sy * (moveEvent.clientY - start.y);
      latest = {
        span: nextSpan,
        height:
          sy === 0
            ? height
            : Math.max(
                HEIGHT_STEP_PX,
                Math.round(rawHeight / HEIGHT_STEP_PX) * HEIGHT_STEP_PX,
              ),
      };
      setDraft(latest);
    };
    const end = (): void => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", end);
      handle.removeEventListener("pointercancel", end);
      resizing.current = false;
      setDraft(null);
      onResize(latest);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", end);
    handle.addEventListener("pointercancel", end);
  }

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>): void {
    if (event.target !== event.currentTarget) {
      return;
    }
    const back = event.key === "ArrowLeft" || event.key === "ArrowUp";
    const forward = event.key === "ArrowRight" || event.key === "ArrowDown";
    if (
      event.shiftKey &&
      (event.key === "ArrowLeft" || event.key === "ArrowRight")
    ) {
      event.preventDefault();
      onResize({ ...size, span: clampSpan(span + (back ? -1 : 1)) });
    } else if (back || forward) {
      event.preventDefault();
      onMove(back ? -1 : 1);
    } else if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      onHide();
    }
  }

  return (
    <div
      ref={frameRef}
      data-widget={widget.id}
      className={cn(
        "@container/page relative grid min-w-0",
        SPAN_CLASS[span],
        dragging && "opacity-40",
      )}
      style={height != null ? { minHeight: height } : undefined}
      draggable={editing}
      onDragStart={(event) => {
        if (!editing || resizing.current) {
          event.preventDefault();
          return;
        }
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData("text/plain", widget.id);
        onDragStart();
      }}
      onDragEnter={editing ? onDragEnter : undefined}
      onDragOver={editing ? (event) => event.preventDefault() : undefined}
      onDrop={editing ? (event) => event.preventDefault() : undefined}
      onDragEnd={editing ? onDragEnd : undefined}
    >
      {widget.element}
      {editing && (
        <div className="absolute inset-0 z-10 cursor-grab rounded-2xl border-2 border-dashed border-muted-foreground/35 bg-foreground/[0.02] active:cursor-grabbing">
          {EDGES.map((edge) => (
            <div
              key={edge.key}
              aria-hidden={true}
              className={cn("absolute z-20 touch-none", edge.className)}
              onPointerDown={(event) => startResize(event, edge.sx, edge.sy)}
              onDoubleClick={() => onResize(null)}
            />
          ))}
          <div className="absolute top-0 left-1/2 z-30 flex -translate-x-1/2 -translate-y-1/2 items-center gap-0.5 rounded-full border border-border/60 bg-background p-0.5 text-muted-foreground shadow-sm">
            <button
              ref={focusRef}
              type="button"
              aria-label={`Move ${widget.title}. Arrow keys move, Shift with Left or Right resizes, Delete hides.`}
              title="Drag to move"
              onKeyDown={onKeyDown}
              className="inline-flex size-7 cursor-grab items-center justify-center rounded-full outline-none transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring"
            >
              <HugeiconsIcon icon={DragDropVerticalIcon} className="size-4" />
            </button>
            <button
              type="button"
              aria-label={`Hide ${widget.title}`}
              title="Hide card"
              className="inline-flex size-7 items-center justify-center rounded-full transition-colors hover:bg-muted hover:text-foreground"
              onClick={onHide}
              draggable={false}
            >
              <HugeiconsIcon icon={ViewOffSlashIcon} className="size-4" />
            </button>
          </div>
          <button
            type="button"
            aria-label={`Resize ${widget.title}`}
            title="Drag to resize, double-click to reset"
            draggable={false}
            onPointerDown={(event) => startResize(event, 1, 1)}
            onDoubleClick={() => onResize(null)}
            className="absolute right-0 bottom-0 z-30 flex size-7 cursor-nwse-resize touch-none items-end justify-end p-1.5 text-muted-foreground hover:text-foreground"
          >
            <svg
              viewBox="0 0 10 10"
              className="size-2.5"
              fill="none"
              stroke="currentColor"
              strokeWidth={1.5}
              strokeLinecap="round"
              aria-hidden={true}
            >
              <path d="M9 1 1 9M9 5 5 9" />
            </svg>
          </button>
        </div>
      )}
    </div>
  );
}

export function MonitorGrid({
  widgets,
  editing,
}: {
  widgets: readonly MonitorWidget[];
  editing: boolean;
}): ReactElement {
  const gridRef = useRef<HTMLDivElement>(null);
  const order = useMonitorLayoutStore((state) => state.order);
  const hidden = useMonitorLayoutStore((state) => state.hidden);
  const sizes = useMonitorLayoutStore((state) => state.sizes);
  const { setOrder, setSize, setHidden } = useMonitorLayoutStore.getState();
  const [dragId, setDragId] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const lastTarget = useRef<string | null>(null);
  const overlays = useRef(new Map<string, HTMLButtonElement>());

  const byId = new Map(widgets.map((widget) => [widget.id, widget]));
  const arranged = arrangeWidgets(
    widgets.map((widget) => widget.id),
    order,
  );
  const hiddenSet = new Set(hidden);
  const visible = arranged.filter((id) => !hiddenSet.has(id));

  useEffect(() => {
    if (focusId) {
      overlays.current.get(focusId)?.focus();
    }
  }, [focusId]);

  const commit = (next: string[]): void => setOrder(mergeOrder(order, next));

  return (
    <div
      ref={gridRef}
      className="grid grid-cols-1 gap-5 @2xl/page:grid-cols-2 @5xl/page:grid-cols-4"
    >
      {visible.map((id) => {
        const widget = byId.get(id);
        if (!widget) {
          return null;
        }
        return (
          <WidgetFrame
            key={id}
            widget={widget}
            size={sizes[id]}
            editing={editing}
            dragging={dragId === id}
            gridRef={gridRef}
            focusRef={(node) => {
              if (node) {
                overlays.current.set(id, node);
              } else {
                overlays.current.delete(id);
              }
            }}
            onDragStart={() => {
              lastTarget.current = id;
              setDragId(id);
            }}
            onDragEnter={() => {
              // Entering the card just swapped past would swap it straight back.
              if (!dragId || id === lastTarget.current) {
                return;
              }
              lastTarget.current = id;
              if (id !== dragId) {
                commit(moveWidget(arranged, dragId, id));
              }
            }}
            onDragEnd={() => {
              setDragId(null);
              lastTarget.current = null;
            }}
            onMove={(delta) => {
              const at = visible.indexOf(id) + delta;
              const target = visible[at];
              if (target) {
                commit(moveWidget(arranged, id, target));
                setFocusId(null);
                window.requestAnimationFrame(() => setFocusId(id));
              }
            }}
            onResize={(size) => setSize(id, size)}
            onHide={() => {
              // Keep keyboard focus in the grid once this card's controls unmount.
              const at = visible.indexOf(id);
              const next = visible[at + 1] ?? visible[at - 1];
              setHidden(id, true);
              setFocusId(null);
              if (next) {
                window.requestAnimationFrame(() => setFocusId(next));
              }
            }}
          />
        );
      })}
    </div>
  );
}

export function LayoutEditBar({
  widgets,
  onDone,
}: {
  widgets: readonly MonitorWidget[];
  onDone: () => void;
}): ReactElement {
  const hidden = useMonitorLayoutStore((state) => state.hidden);
  const { setHidden, reset } = useMonitorLayoutStore.getState();
  const hiddenSet = new Set(hidden);
  const restorable = widgets.filter((widget) => hiddenSet.has(widget.id));
  return (
    <div
      data-testid="monitor-layout-bar"
      className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl border border-dashed border-border px-4 py-2.5 text-ui-12"
    >
      <span className="text-muted-foreground">
        Drag cards to reorder. Drag an edge to resize.
      </span>
      {restorable.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-muted-foreground">Hidden:</span>
          {restorable.map((widget) => (
            <button
              key={widget.id}
              type="button"
              onClick={() => setHidden(widget.id, false)}
              className="inline-flex h-7 items-center gap-1 rounded-full border border-border/60 pr-2.5 pl-2 text-foreground transition-colors hover:bg-muted"
            >
              <HugeiconsIcon icon={ViewIcon} className="size-3.5" />
              {widget.title}
            </button>
          ))}
        </div>
      )}
      <div className="ml-auto flex items-center gap-2">
        <Button
          variant="ghost"
          size="sm"
          className="rounded-full"
          onClick={reset}
        >
          Reset layout
        </Button>
        <Button
          variant="dark"
          size="sm"
          className="rounded-full"
          onClick={onDone}
        >
          Done
        </Button>
      </div>
    </div>
  );
}

export function HiddenCardsHint({
  widgets,
  onShow,
}: {
  widgets: readonly MonitorWidget[];
  onShow: () => void;
}): ReactElement | null {
  const hidden = useMonitorLayoutStore((state) => state.hidden);
  const hiddenSet = new Set(hidden);
  const count = widgets.filter((widget) => hiddenSet.has(widget.id)).length;
  if (count === 0) {
    return null;
  }
  return (
    <button
      type="button"
      onClick={onShow}
      className="mx-auto inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-ui-12 text-muted-foreground transition-colors hover:text-foreground"
    >
      <HugeiconsIcon icon={ViewOffSlashIcon} className="size-3.5" />
      {count === 1 ? "1 hidden card" : `${count} hidden cards`}
      <span className="text-foreground">Show</span>
    </button>
  );
}
