// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { useEdgeFades } from "@/hooks/use-edge-fades";
import { widened, windowAround, windowHolding } from "@/lib/rail-window";
import { cn } from "@/lib/utils";

export interface MediaRailItem {
  id: string;
  label: string;
  src?: string;
  load?: () => Promise<Blob>;
  fallbackUrl?: string;
  onSeen?: () => void;
}

function RailThumb({ item, current, onPick }: { item: MediaRailItem; current: boolean; onPick: () => void }) {
  const button = useRef<HTMLButtonElement>(null);
  const [seen, setSeen] = useState(false);
  const [loaded, setLoaded] = useState<string | null>(null);
  const latest = useRef(item);
  useEffect(() => {
    latest.current = item;
  });
  useEffect(() => {
    const node = button.current;
    if (!node || seen) return;
    const observer = new IntersectionObserver(
      (entries) => entries.some((entry) => entry.isIntersecting) && setSeen(true),
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [seen]);
  const given = item.src !== undefined;
  useEffect(() => {
    if (!seen || given) return;
    latest.current.onSeen?.();
    let live = true;
    let url: string | null = null;
    latest.current.load?.().then(
      (blob) => {
        if (!live) return;
        url = URL.createObjectURL(blob);
        setLoaded(url);
      },
      () => live && setLoaded(latest.current.fallbackUrl ?? null),
    );
    return () => {
      live = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [seen, given]);
  const src = item.src ?? loaded;
  return (
    <button
      ref={button}
      type="button"
      aria-label={item.label}
      aria-current={current || undefined}
      data-rail-current={current ? "" : undefined}
      onClick={onPick}
      className={cn(
        "relative size-14 shrink-0 scroll-m-20 sm:scroll-my-32 cursor-pointer overflow-hidden rounded-md bg-muted shadow-[0_1px_4px_rgba(0,0,0,0.12)] outline-none transition-transform duration-150 focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none",
        current ? "ring-2 ring-foreground" : "scale-90 hover:scale-100",
      )}
    >
      {src && <img src={src} alt="" draggable={false} decoding="async" className="size-full object-cover" />}
    </button>
  );
}

export function MediaRail({
  label,
  items,
  current,
  onPick,
  onMore,
  fromRight,
}: {
  label: string;
  items: readonly MediaRailItem[];
  current: string | undefined;
  onPick: (id: string) => void;
  onMore?: () => void;
  /** Stands on the right, this many pixels from the window's edge. */
  fromRight?: number;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const at = items.findIndex((item) => item.id === current);
  const [range, setRange] = useState(() => windowAround(Math.max(0, at), items.length));
  const shown = windowHolding(range, at, items.length);
  if (shown !== range) setRange(shown);
  const measure = useEdgeFades(scroller, `${shown.from}-${shown.to}`, 3);

  const before = useRef<{ from: number; size: number } | null>(null);
  useLayoutEffect(() => {
    const el = scroller.current;
    const last = before.current;
    before.current = null;
    if (!el || !last || last.from === shown.from) return;
    if (el.scrollWidth > el.clientWidth + 1) el.scrollLeft += el.scrollWidth - last.size;
    else el.scrollTop += el.scrollHeight - last.size;
  }, [shown.from]);

  const latestMore = useRef(onMore);
  useEffect(() => {
    latestMore.current = onMore;
  });
  const extend = (end: "before" | "after") => {
    const el = scroller.current;
    if (!el) return;
    if (end === "after" && shown.to >= items.length) {
      latestMore.current?.();
      return;
    }
    if (end === "before") {
      if (shown.from === 0) return;
      before.current = {
        from: shown.from,
        size: el.scrollWidth > el.clientWidth + 1 ? el.scrollWidth : el.scrollHeight,
      };
    }
    setRange(widened(shown, end, items.length));
  };
  const onScroll = () => {
    measure();
    const el = scroller.current;
    if (!el) return;
    const sideways = el.scrollWidth > el.clientWidth + 1;
    const start = sideways ? el.scrollLeft : el.scrollTop;
    const left = (sideways ? el.scrollWidth - el.clientWidth : el.scrollHeight - el.clientHeight) - start;
    if (left < 200) extend("after");
    else if (start < 200) extend("before");
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: asked again as items and thumbnails arrive
  useEffect(() => {
    const el = scroller.current;
    if (!el || el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1) return;
    extend(shown.to < items.length || shown.from === 0 ? "after" : "before");
  }, [shown.from, shown.to, items.length]);
  useEffect(() => {
    if (at >= 0 && at >= items.length - 5) latestMore.current?.();
  }, [at, items.length]);

  const opened = useRef(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: follows the open picture
  useLayoutEffect(() => {
    const block = opened.current ? "nearest" : "center";
    opened.current = true;
    scroller.current?.querySelector("[data-rail-current]")?.scrollIntoView({ block, inline: block });
  }, [current]);

  return (
    <>
      {fromRight === undefined && (
        <div
          aria-hidden="true"
          className="media-rail-scrim pointer-events-none absolute inset-y-0 left-0 w-32 max-sm:inset-x-0 max-sm:top-auto max-sm:h-32 max-sm:w-auto"
        />
      )}
      <div
        ref={scroller}
        role="group"
        aria-label={label}
        style={fromRight === undefined ? undefined : { left: "auto", right: fromRight }}
        onScroll={onScroll}
        className="edge-fade-scroll absolute inset-y-0 left-0 z-10 overflow-x-hidden overflow-y-auto overscroll-contain sm:[--fade-start:2.5rem] [overflow-anchor:none] max-sm:inset-x-0 max-sm:top-auto max-sm:overflow-x-auto max-sm:overflow-y-hidden"
      >
        <div className="flex w-fit flex-col gap-1 px-3 pt-17 pb-6 max-sm:mx-auto max-sm:flex-row max-sm:px-3 max-sm:py-4">
          {items.slice(shown.from, shown.to).map((item) => (
            <RailThumb key={item.id} item={item} current={item.id === current} onPick={() => onPick(item.id)} />
          ))}
        </div>
      </div>
    </>
  );
}
