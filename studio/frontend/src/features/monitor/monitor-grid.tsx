// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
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
  wideWhenNarrow?: boolean;
  element: ReactNode;
};

const SPAN_CLASS: Record<WidgetSpan, string> = {
  1: "",
  2: "@md/page:col-span-2",
  3: "@md/page:col-span-2 @5xl/page:col-span-3",
  4: "@md/page:col-span-2 @5xl/page:col-span-4",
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

function scrollParent(node: HTMLElement): HTMLElement | null {
  for (let el = node.parentElement; el; el = el.parentElement) {
    const { overflowY } = window.getComputedStyle(el);
    if (
      (overflowY === "auto" || overflowY === "scroll") &&
      el.scrollHeight > el.clientHeight
    ) {
      return el;
    }
  }
  return null;
}

function edgeScrollStep(scroller: HTMLElement, y: number): number {
  const zone = 64;
  const { top, bottom } = scroller.getBoundingClientRect();
  if (y < top + zone) {
    return -Math.ceil((top + zone - y) / 4);
  }
  if (y > bottom - zone) {
    return Math.ceil((y - bottom + zone) / 4);
  }
  return 0;
}

function WidgetFrame({
  widget,
  size,
  editing,
  dragging,
  gridRef,
  onDragStart,
  onDragOver,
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
  onDragOver: (targetId: string | null) => void;
  onDragEnd: () => void;
  onMove: (delta: -1 | 1) => void;
  onResize: (size: WidgetSize | null) => void;
  onHide: () => void;
  focusRef: (node: HTMLButtonElement | null) => void;
}): ReactElement {
  const t = useT();
  const frameRef = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<WidgetSize | null>(null);
  const shown = draft ?? size;
  const span = shown?.span ?? widget.span;
  const height = shown?.height;
  const stopDrag = useRef<(() => void) | null>(null);

  // Exiting edit mode mid-drag removes the overlay before its pointerup.
  useEffect(() => {
    if (!editing) {
      stopDrag.current?.();
    }
  }, [editing]);
  useEffect(() => () => stopDrag.current?.(), []);

  // Not HTML5 drag and drop: Tauri's file-drop handler intercepts it.
  function startDrag(event: PointerEvent<HTMLDivElement>): void {
    const frame = frameRef.current;
    if (
      !frame ||
      event.button !== 0 ||
      (event.target as HTMLElement).closest("[data-no-drag]")
    ) {
      return;
    }
    event.preventDefault();
    const box = frame.getBoundingClientRect();
    const grab = { x: event.clientX - box.left, y: event.clientY - box.top };
    const pointer = { x: event.clientX, y: event.clientY };
    const scroller = scrollParent(frame);
    let offset = { x: 0, y: 0 };
    let active = false;
    let raf = 0;

    const follow = (): void => {
      const rect = frame.getBoundingClientRect();
      offset = {
        x: pointer.x - grab.x - (rect.left - offset.x),
        y: pointer.y - grab.y - (rect.top - offset.y),
      };
      frame.style.transform = `translate(${offset.x}px, ${offset.y}px)`;
      const target = document
        .elementsFromPoint(pointer.x, pointer.y)
        .map((el) => el.closest<HTMLElement>("[data-widget]"))
        .find((el) => el && el !== frame);
      onDragOver(target?.dataset.widget ?? null);
    };
    const tick = (): void => {
      if (scroller) {
        scroller.scrollTop += edgeScrollStep(scroller, pointer.y);
      }
      follow();
      raf = window.requestAnimationFrame(tick);
    };
    const move = (moveEvent: globalThis.PointerEvent): void => {
      pointer.x = moveEvent.clientX;
      pointer.y = moveEvent.clientY;
      if (
        !active &&
        Math.hypot(pointer.x - event.clientX, pointer.y - event.clientY) > 4
      ) {
        active = true;
        onDragStart();
        raf = window.requestAnimationFrame(tick);
      }
    };
    // On window: a reorder moves the node and drops pointer capture.
    const end = (): void => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      window.cancelAnimationFrame(raf);
      frame.style.transform = "";
      stopDrag.current = null;
      if (active) {
        onDragEnd();
      }
    };
    stopDrag.current = end;
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  }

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
        "group/frame @container/page relative grid min-w-0",
        SPAN_CLASS[span],
        span === 1 && widget.wideWhenNarrow && "@md/page:@max-5xl/page:col-span-2",
        dragging && "z-40 opacity-80 shadow-2xl",
      )}
      style={height != null ? { minHeight: height } : undefined}
    >
      {widget.element}
      {editing && (
        <div
          className="absolute inset-0 z-10 cursor-grab touch-none select-none rounded-2xl border-2 border-dashed border-muted-foreground/35 bg-[color-mix(in_oklab,var(--foreground)_calc(2%*var(--contrast-wash-gain,1)),transparent)] active:cursor-grabbing"
          onPointerDown={startDrag}
        >
          {EDGES.map((edge) => (
            <div
              key={edge.key}
              aria-hidden={true}
              className={cn("absolute z-20 touch-none", edge.className)}
              onPointerDown={(event) => startResize(event, edge.sx, edge.sy)}
              onDoubleClick={() => onResize(null)}
            />
          ))}
          <div
            data-monitor-frame-controls={true}
            className={cn(
              "absolute top-0 left-1/2 z-30 flex -translate-x-1/2 -translate-y-1/2 items-center gap-0.5 rounded-full border border-border/60 bg-background p-0.5 text-muted-foreground shadow-sm transition-opacity",
              dragging
                ? "opacity-100"
                : "pointer-events-none opacity-0 group-hover/frame:pointer-events-auto group-hover/frame:opacity-100 group-focus-within/frame:pointer-events-auto group-focus-within/frame:opacity-100 [@media(hover:none)]:pointer-events-auto [@media(hover:none)]:opacity-100",
            )}
          >
            <button
              ref={focusRef}
              type="button"
              aria-label={t("monitorPage.moveCard", { title: widget.title })}
              title={t("monitorPage.dragToMove")}
              onKeyDown={onKeyDown}
              className="inline-flex size-7 cursor-grab items-center justify-center rounded-full outline-none transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring"
            >
              <HugeiconsIcon icon={DragDropVerticalIcon} className="size-4" />
            </button>
            <button
              type="button"
              aria-label={t("monitorPage.hideCardNamed", { title: widget.title })}
              title={t("monitorPage.hideCard")}
              className="inline-flex size-7 items-center justify-center rounded-full transition-colors hover:bg-muted hover:text-foreground"
              onClick={onHide}
              data-no-drag={true}
            >
              <HugeiconsIcon icon={ViewOffSlashIcon} className="size-4" />
            </button>
          </div>
          <button
            type="button"
            aria-label={t("monitorPage.resizeCard", { title: widget.title })}
            title={t("monitorPage.resizeHint")}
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
      className="grid grid-cols-1 gap-3 @max-5xl/monitor:gap-2.5 @md/page:grid-cols-2 @5xl/page:grid-cols-4"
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
              lastTarget.current = null;
              setDragId(id);
            }}
            onDragOver={(target) => {
              // Unequal sizes leave the pointer on the card just swapped; re-swapping bounces.
              if (target === lastTarget.current) {
                return;
              }
              lastTarget.current = target;
              if (target) {
                const { order: saved } = useMonitorLayoutStore.getState();
                const current = arrangeWidgets(
                  widgets.map((widget) => widget.id),
                  saved,
                );
                setOrder(mergeOrder(saved, moveWidget(current, id, target)));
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
  const t = useT();
  const hidden = useMonitorLayoutStore((state) => state.hidden);
  const { setHidden, reset } = useMonitorLayoutStore.getState();
  const hiddenSet = new Set(hidden);
  const restorable = widgets.filter((widget) => hiddenSet.has(widget.id));
  return (
    <div
      data-testid="monitor-layout-bar"
      className="flex flex-wrap items-center justify-center gap-x-3 gap-y-2 rounded-2xl border border-dashed border-border px-4 py-2.5 text-ui-12 md:grid md:grid-cols-[1fr_auto_1fr]"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2">
        <span className="text-muted-foreground">
          {t("monitorPage.editHint")}
        </span>
        {restorable.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-muted-foreground">{t("monitorPage.hidden")}</span>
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
      </div>
      <div className="flex items-center gap-2">
        <Button
          variant="ghost"
          size="sm"
          className="rounded-full"
          onClick={reset}
        >
          {t("monitorPage.resetLayout")}
        </Button>
        <Button
          variant="dark"
          size="sm"
          className="rounded-full"
          onClick={onDone}
        >
          {t("common.done")}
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
  const t = useT();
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
      {t("monitorPage.hiddenCards", { count })}
      <span className="text-foreground">{t("monitorPage.show")}</span>
    </button>
  );
}
