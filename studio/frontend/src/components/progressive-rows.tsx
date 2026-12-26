// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ReactNode,
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

const PRELOAD_PX = 800;
const FETCH_SETTLE_MS = 250;
const GESTURE_TAIL_MS = 200;

// One page per scroll, or tall windows drain pages.
const ARMING_EVENTS = ["scroll", "wheel", "touchstart", "touchmove"] as const;

/** memo needs a stable `render`. */
const Row = memo(function Row<T>({
  item,
  render,
}: { item: T; render: (item: T) => ReactNode }) {
  return render(item);
}) as <T>(props: { item: T; render: (item: T) => ReactNode }) => ReactNode;

export function ProgressiveRows<T extends { id: string }>({
  items,
  pageSize,
  renderItem,
  end,
  hasMore = false,
  onReachEnd,
  mountAll = false,
}: {
  items: readonly T[];
  pageSize: number;
  renderItem: (item: T) => ReactNode;
  end?: ReactNode;
  hasMore?: boolean;
  onReachEnd?: () => Promise<void> | void;
  mountAll?: boolean;
}) {
  const [limit, setLimit] = useState(mountAll ? Number.POSITIVE_INFINITY : pageSize);
  const sentinelRef = useRef<HTMLLIElement>(null);
  const intersectingRef = useRef(false);
  const fetchingRef = useRef(false);
  const armedRef = useRef(false);
  const fetchFromRef = useRef(0);
  const itemCountRef = useRef(items.length);
  const drawnAtRef = useRef(0);
  const mountedMore = items.length > limit;
  const fetchMore = hasMore && Boolean(onReachEnd);
  const showSentinel = mountedMore || fetchMore;

  const advance = useCallback(
    (root: Element | null) => {
      if (items.length > limit) {
        setLimit((count) => count + pageSize);
        return;
      }
      if (!fetchMore || fetchingRef.current || !root || !armedRef.current) return;
      armedRef.current = false;
      fetchingRef.current = true;
      fetchFromRef.current = items.length;
      setLimit((count) => Math.max(count, items.length) + pageSize);
      void Promise.resolve(onReachEnd?.()).finally(() => {
        setTimeout(() => {
          if (itemCountRef.current <= fetchFromRef.current) fetchingRef.current = false;
        }, FETCH_SETTLE_MS);
      });
    },
    [items.length, limit, pageSize, fetchMore, onReachEnd],
  );

  // Scrolls before rows draw would refetch via the old sentinel.
  useEffect(() => {
    itemCountRef.current = items.length;
    if (fetchingRef.current && items.length > fetchFromRef.current) {
      fetchingRef.current = false;
      drawnAtRef.current = performance.now();
    }
  }, [items.length]);

  // re-observe: IntersectionObserver won't repeat while still intersecting
  useEffect(() => {
    const sentinel = sentinelRef.current;
    if (!showSentinel || !sentinel) return;
    const root = sentinel.closest<HTMLElement>("[data-sidebar='content']");
    const observer = new IntersectionObserver(
      (entries) => {
        intersectingRef.current = entries.some((entry) => entry.isIntersecting);
        if (intersectingRef.current) advance(root);
      },
      { root, rootMargin: `0px 0px ${PRELOAD_PX}px 0px` },
    );
    observer.observe(sentinel);
    let lastTop = root?.scrollTop ?? 0;
    let touchY: number | null = null;
    const onArm = (event: Event) => {
      if (event.type === "touchstart") {
        touchY = (event as TouchEvent).touches[0]?.clientY ?? null;
        return;
      }
      if (event.type === "scroll") {
        const top = root?.scrollTop ?? 0;
        const down = top > lastTop;
        lastTop = top;
        if (!down) return;
      } else if (event.type === "wheel" && (event as WheelEvent).deltaY <= 0) {
        return;
      } else if (event.type === "touchmove") {
        const y = (event as TouchEvent).touches[0]?.clientY;
        const down = touchY !== null && y !== undefined && y < touchY;
        if (y !== undefined) touchY = y;
        if (!down) return;
      }
      if (fetchingRef.current || performance.now() - drawnAtRef.current < GESTURE_TAIL_MS) return;
      armedRef.current = true;
      if (intersectingRef.current) advance(root);
    };
    const armTarget = fetchMore ? root : null;
    for (const name of ARMING_EVENTS) {
      armTarget?.addEventListener(name, onArm, { passive: true });
    }
    return () => {
      observer.disconnect();
      for (const name of ARMING_EVENTS)
        armTarget?.removeEventListener(name, onArm);
    };
  }, [showSentinel, fetchMore, advance]);
  return (
    <>
      {items.slice(0, limit).map((item) => (
        <Row key={item.id} item={item} render={renderItem} />
      ))}
      {showSentinel ? (
        <li ref={sentinelRef} aria-hidden className="h-px" />
      ) : (
        end
      )}
    </>
  );
}
