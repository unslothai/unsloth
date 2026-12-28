// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type KeyboardEvent,
  type PointerEvent,
  useMemo,
  useRef,
  useState,
} from "react";

import { cn } from "@/lib/utils";
import type { AudioSourceSelection } from "../audio-run-request";
import {
  type RangeEdge,
  type RangeLimits,
  type WaveRange,
  addRange,
  dragToRange,
  formatRange,
  formatRangeTime,
  moveRange,
  nextFreeRange,
  normalizeRanges,
  nudgeStep,
  pxToSeconds,
  rangeLabel,
  removeRange,
  secondsBeyondEnd,
  secondsToFraction,
  timelineEnd,
} from "../components/waveform-range";
import { formatSeconds } from "../components/waveform-peaks";
import { useSourceSound } from "../transcript/use-source-sound";
import { SOFT } from "./look";
import { Wave } from "./wave";

const DRAG_THRESHOLD_PX = 4;

type Drag =
  | {
      kind: "create";
      pointerId: number;
      startX: number;
      anchorS: number;
      active: boolean;
    }
  | {
      kind: "edge";
      pointerId: number;
      index: number;
      edge: RangeEdge;
      grabS: number;
      base: WaveRange[];
    };

export function PartsPick({
  source,
  parts: ranges,
  most: maxRanges,
  tail,
  grows,
  problem,
  onChange,
}: {
  source: AudioSourceSelection;
  parts: readonly WaveRange[];
  most: number;
  tail: number;
  grows: boolean;
  problem: string | null;
  onChange: (next: WaveRange[]) => void;
}) {
  const audio = useSourceSound(source, source.durationS ?? null);
  const durationS = audio.length;
  const label = source.name ?? "the song";
  const beyondEndS = tail;
  const disabled = maxRanges === 0;
  const duration = durationS && durationS > 0 ? durationS : 0;
  const limits: RangeLimits = useMemo(
    () => ({ durationS: duration, maxRanges, beyondEndS }),
    [duration, maxRanges, beyondEndS],
  );
  const timeline = timelineEnd(limits);
  const areaRef = useRef<HTMLDivElement | null>(null);
  const listRef = useRef<HTMLUListElement | null>(null);
  const drag = useRef<Drag | null>(null);
  const suppressClick = useRef(false);
  const [preview, setPreview] = useState<WaveRange[] | null>(null);
  const [focused, setFocused] = useState<number | null>(null);
  const shown = preview ?? ranges;
  const ready = duration > 0 && !disabled;
  const canAdd = ready && nextFreeRange(ranges, limits) !== null;

  const secondsAt = (clientX: number) => {
    const box = areaRef.current?.getBoundingClientRect();
    if (!box) return 0;
    return pxToSeconds(clientX - box.left, box.width, timeline);
  };

  const commit = (next: WaveRange[]) => onChange(normalizeRanges(next, limits));

  const focusChip = (index: number) => {
    const chips =
      listRef.current?.querySelectorAll<HTMLElement>("[data-range-chip]");
    if (!chips || chips.length === 0) return;
    chips[Math.max(0, Math.min(index, chips.length - 1))]?.focus();
  };

  const remove = (index: number) => {
    commit(removeRange(ranges, index));
    setFocused(null);
    requestAnimationFrame(() => focusChip(index));
  };

  const onRangeKey = (
    event: KeyboardEvent<HTMLElement>,
    index: number,
    edge: RangeEdge,
  ) => {
    if (disabled) return;
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      remove(index);
      return;
    }
    const step = nudgeStep(event);
    if (step === null) return;
    event.preventDefault();
    commit(moveRange(ranges, index, edge, step, limits));
  };

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (!ready || event.button !== 0) return;
    const area = areaRef.current?.parentElement;
    if (!area?.contains(event.target as Node)) return;
    drag.current = {
      kind: "create",
      pointerId: event.pointerId,
      startX: event.clientX,
      anchorS: secondsAt(event.clientX),
      active: false,
    };
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const current = drag.current;
    if (!current || current.pointerId !== event.pointerId) return;
    const at = secondsAt(event.clientX);
    if (current.kind === "create") {
      if (!current.active) {
        if (Math.abs(event.clientX - current.startX) < DRAG_THRESHOLD_PX)
          return;
        current.active = true;
        // Captured only once it is a drag, so a plain click still seeks.
        event.currentTarget.setPointerCapture(event.pointerId);
      }
      const range = dragToRange(current.anchorS, at, limits);
      setPreview(range ? addRange(ranges, range, limits) : [...ranges]);
      return;
    }
    setPreview(
      moveRange(
        current.base,
        current.index,
        current.edge,
        at - current.grabS,
        limits,
      ),
    );
  };

  const endDrag = (event: PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const current = drag.current;
    if (!current || current.pointerId !== event.pointerId) return;
    drag.current = null;
    const moved = current.kind === "edge" || current.active;
    if (moved) {
      // The click ending a drag must not seek; a touch drag may send none, so it lapses.
      suppressClick.current = true;
      window.setTimeout(() => {
        suppressClick.current = false;
      }, 0);
    }
    if (!cancelled && moved && preview) commit(preview);
    setPreview(null);
  };

  const startEdgeDrag = (
    event: PointerEvent<HTMLElement>,
    index: number,
    edge: RangeEdge,
  ) => {
    if (!ready || event.button !== 0) return;
    event.stopPropagation();
    event.preventDefault();
    const root = event.currentTarget.closest<HTMLElement>("[data-range-root]");
    root?.setPointerCapture(event.pointerId);
    drag.current = {
      kind: "edge",
      pointerId: event.pointerId,
      index,
      edge,
      grabS: secondsAt(event.clientX),
      base: [...ranges],
    };
    focusChip(index);
  };

  return (
    <div className="grid gap-2.5 rounded-[20px] bg-wash-4 p-3">
      <div
        data-range-root=""
        className={cn("relative", ready && "touch-none select-none")}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={(event) => endDrag(event, false)}
        onPointerCancel={(event) => endDrag(event, true)}
        onClickCapture={(event) => {
          if (!suppressClick.current) return;
          suppressClick.current = false;
          event.stopPropagation();
          event.preventDefault();
        }}
      >
        <div className="flex h-16 gap-1">
          <span className="min-w-0 basis-0" style={{ flexGrow: duration || 1 }}>
            <Wave
              sound={audio.sound}
              length={durationS}
              loaded={audio.loaded}
              playing={audio.playing}
              height={64}
              name={label}
              onSeek={audio.toggle ? audio.jump : undefined}
            />
          </span>
          {duration > 0 && tail > 0 && (
            <span
              aria-hidden={true}
              className={cn(
                "grid min-w-0 basis-0 place-items-center overflow-hidden rounded-[12px] text-ui-12 tabular-nums text-muted-foreground transition-[flex-grow]",
                grows
                  ? "bg-primary/15 text-foreground"
                  : "border-[1.5px] border-dashed border-muted-foreground/30",
              )}
              style={{ flexGrow: tail }}
            >
              {grows && `+${formatSeconds(tail)}`}
            </span>
          )}
        </div>
        {duration > 0 && (
          <div ref={areaRef} className="pointer-events-none absolute inset-0">
            {shown.map((range, index) => {
              const left = secondsToFraction(range.start_s, timeline) * 100;
              const width =
                secondsToFraction(range.end_s, timeline) * 100 - left;
              return (
                <div
                  // biome-ignore lint/suspicious/noArrayIndexKey: ranges are kept sorted; the index is their name.
                  key={index}
                  className={cn(
                    "absolute inset-y-0 rounded-[10px] bg-primary/20 ring-1 ring-primary/60",
                    focused === index && "ring-2 ring-primary",
                    ready && "pointer-events-auto cursor-grab",
                  )}
                  style={{ left: `${left}%`, width: `${width}%` }}
                  onPointerDown={(event) => startEdgeDrag(event, index, "both")}
                >
                  {(["start", "end"] as const).map((edge) => {
                    const value =
                      edge === "start" ? range.start_s : range.end_s;
                    return (
                      <div
                        key={edge}
                        role="slider"
                        tabIndex={ready ? 0 : -1}
                        aria-label={`${edge === "start" ? "Start" : "End"} of part ${index + 1}`}
                        aria-valuemin={0}
                        aria-valuemax={Math.round(timeline * 10) / 10}
                        aria-valuenow={Math.round(value * 10) / 10}
                        aria-valuetext={formatRangeTime(value)}
                        aria-disabled={!ready}
                        className={cn(
                          "absolute inset-y-0 flex w-4 cursor-ew-resize items-center justify-center rounded-[10px] outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:w-7",
                          edge === "start"
                            ? "left-0 -translate-x-1/2"
                            : "right-0 translate-x-1/2",
                        )}
                        onPointerDown={(event) =>
                          startEdgeDrag(event, index, edge)
                        }
                        onKeyDown={(event) => onRangeKey(event, index, edge)}
                        onFocus={() => setFocused(index)}
                        onBlur={() => setFocused(null)}
                      >
                        <span className="h-7 w-1 rounded-full bg-foreground" />
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        )}
      </div>
      {maxRanges > 0 && (
        <div className="flex min-h-8 flex-wrap items-center gap-1.5">
          <ul ref={listRef} aria-label={`Parts of ${label}`} className="contents">
            {ranges.map((range, index) => {
              const beyond = secondsBeyondEnd(range, duration);
              return (
                <li
                  // biome-ignore lint/suspicious/noArrayIndexKey: ranges are kept sorted; the index is their name.
                  key={index}
                  className="flex h-8 items-center rounded-full bg-wash-6 text-ui-13"
                >
                  <button
                    type="button"
                    data-range-chip=""
                    aria-label={`${rangeLabel(index, range)}${beyond > 0 ? `, ${beyond} seconds past the end` : ""}`}
                    aria-keyshortcuts="Delete Backspace ArrowLeft ArrowRight"
                    title="Arrow keys move it, Shift+arrow by a second, Delete removes it"
                    className="h-full rounded-l-full pl-3 pr-1 tabular-nums outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    onKeyDown={(event) => onRangeKey(event, index, "both")}
                    onFocus={() => setFocused(index)}
                    onBlur={() => setFocused(null)}
                  >
                    {formatRange(range)}
                  </button>
                  <button
                    type="button"
                    title="Leave this part as it is"
                    aria-label={`Leave part ${index + 1} as it is`}
                    className="grid h-full w-8 cursor-pointer place-items-center rounded-r-full text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
                    onClick={() => remove(index)}
                  >
                    <HugeiconsIcon
                      icon={Cancel01Icon}
                      strokeWidth={1.9}
                      className="size-3.5"
                    />
                  </button>
                </li>
              );
            })}
          </ul>
          {ranges.length < maxRanges && (
            <button
              type="button"
              className={cn(SOFT, "h-8 px-3 text-ui-13")}
              disabled={!canAdd}
              onClick={() => {
                const next = nextFreeRange(ranges, limits);
                if (!next) return;
                const updated = addRange(ranges, next, limits);
                commit(updated);
                const at = updated.findIndex(
                  (range) => range.start_s === next.start_s,
                );
                requestAnimationFrame(() => focusChip(at));
              }}
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.9} />
              {ranges.length === 0 ? "Pick a part" : "Another part"}
            </button>
          )}
          <p
            role={problem ? "alert" : undefined}
            className={cn(
              "px-1 text-ui-13",
              problem ? "text-destructive" : "text-muted-foreground",
            )}
          >
            {problem ??
              (ranges.length === 0
                ? "or drag across the wave"
                : "Drag its ends to move them")}
          </p>
        </div>
      )}
    </div>
  );
}
