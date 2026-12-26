// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Only write highlights to the DOM, or the observer retriggers itself.

import { completeProgressiveMounts } from "@/components/assistant-ui/progressive-messages";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  cancelRevealPasses,
  clearHighlights,
  firstMatchFromViewport,
  indexReaches,
  mutatesSearchableText,
  paintHighlights,
  paintWindow,
  rangeForMatch,
  resolveFindScope,
  resolvePortalSurfaces,
  revealRangeWhenPainted,
  selectRangeFallback,
  supportsHighlightApi,
  viewportOffset,
} from "../lib/find-dom.ts";
import {
  EMPTY_TEXT_INDEX,
  FIND_SKIP_ATTRIBUTE,
  type FindElementLike,
  type FindMatch,
  type FindTextIndex,
  MAX_MATCHES,
  buildTextIndex,
  dropProbeFurthestFrom,
  findMatches,
  renumbersMatches,
} from "../lib/find-text-index.ts";

/** A throttle rather than a debounce: streaming text stays findable. */
export const REINDEX_INTERVAL_MS = 300;

export interface FindResults {
  count: number;
  active: number;
  capped: boolean;
  truncated: boolean;
  next: () => void;
  previous: () => void;
}

function ordinalOfStart(matches: FindMatch[], start: number): number {
  let lo = 0;
  let hi = matches.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const at = matches[mid].start;
    if (at === start) return mid;
    if (at < start) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

export function useFindInPage(
  query: string,
  queryPending = false,
): FindResults {
  const [results, setResults] = useState<{
    count: number;
    active: number;
    capped: boolean;
    truncated: boolean;
  }>({ count: 0, active: -1, capped: false, truncated: false });

  const scopeRef = useRef<Element | null>(null);
  const indexRef = useRef<FindTextIndex>(EMPTY_TEXT_INDEX);
  const matchesRef = useRef<FindMatch[]>([]);
  /** Ordinals shift as the capped window slides. */
  const activeStartRef = useRef<number | null>(null);
  const cappedRef = useRef(false);
  const activeRef = useRef(-1);
  const queryRef = useRef(query);
  const staleRef = useRef(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const queryPendingRef = useRef(queryPending);
  queryPendingRef.current = queryPending;

  const apply = useCallback((reveal: boolean) => {
    if (queryPendingRef.current) return;
    const index = indexRef.current;
    const matches = matchesRef.current;
    const count = matches.length;
    let active = activeRef.current;
    if (count === 0) active = -1;
    else if (active < 0) active = 0;
    else if (active >= count) active = count - 1;
    activeRef.current = active;

    const activeRange =
      active >= 0 ? rangeForMatch(index, matches[active]) : null;

    if (supportsHighlightApi()) {
      const window_ = paintWindow(count, Math.max(active, 0));
      const ranges: Range[] = [];
      for (let i = window_.from; i < window_.to; i += 1) {
        const range =
          i === active ? activeRange : rangeForMatch(index, matches[i]);
        if (range) ranges.push(range);
      }
      paintHighlights(ranges, activeRange);
    } else {
      selectRangeFallback(activeRange);
    }

    if (reveal && activeRange) revealRangeWhenPainted(activeRange);

    activeStartRef.current = active >= 0 ? matches[active].start : null;

    const capped = cappedRef.current;
    setResults((previous) =>
      previous.count === count &&
      previous.active === active &&
      previous.capped === capped &&
      previous.truncated === index.truncated
        ? previous
        : { count, active, capped, truncated: index.truncated },
    );
  }, []);

  const search = useCallback(
    (reveal: boolean, fromViewport: boolean) => {
      const index = indexRef.current;
      let anchoredAt: number | null = null;
      const matches = findMatches(
        index,
        queryRef.current,
        MAX_MATCHES + 1,
        () => {
          anchoredAt = viewportOffset(index);
          return anchoredAt;
        },
      );
      cappedRef.current = matches.length > MAX_MATCHES;
      if (cappedRef.current) dropProbeFurthestFrom(matches, anchoredAt);
      // Read before `apply` writes it.
      const wasAt = activeStartRef.current;
      matchesRef.current = matches;
      if (fromViewport) {
        activeRef.current = firstMatchFromViewport(index, matches);
      } else {
        // Offsets still match only because the text grew at the tail.
        const at = wasAt === null ? -1 : ordinalOfStart(matches, wasAt);
        activeRef.current =
          at === -1 ? firstMatchFromViewport(index, matches) : at;
      }
      apply(reveal);
    },
    [apply],
  );

  const reindex = useCallback((): boolean => {
    staleRef.current = false;
    const before = indexRef.current;
    const scope = scopeRef.current;
    indexRef.current = scope
      ? buildTextIndex(
          scope as unknown as FindElementLike,
          resolvePortalSurfaces(scope) as unknown as FindElementLike[],
        )
      : EMPTY_TEXT_INDEX;
    return renumbersMatches(before, indexRef.current, activeStartRef.current);
  }, []);

  useEffect(() => {
    const scope = resolveFindScope();
    scopeRef.current = scope;
    reindex();
    // A fresh open always starts from the reader.
    search(false, true);

    let live = true;
    const fill = new AbortController();
    void completeProgressiveMounts(
      (viewport) => indexReaches(scope, viewport),
      fill.signal,
    ).then(() => {
      if (!live) return;
      search(false, reindex());
    });

    let scrolledAt = Number.NEGATIVE_INFINITY;
    let reindexBy = Number.POSITIVE_INFINITY;
    const noteScroll = () => {
      scrolledAt = performance.now();
    };
    const flush = () => {
      const now = performance.now();
      const wait = Math.min(
        REINDEX_INTERVAL_MS - (now - scrolledAt),
        reindexBy - now,
      );
      if (wait > 0) {
        timerRef.current = setTimeout(flush, wait);
        return;
      }
      timerRef.current = null;
      if (!staleRef.current) return;
      search(false, reindex());
    };

    const invalidate = () => {
      staleRef.current = true;
      if (queryRef.current.length === 0) return;
      if (timerRef.current !== null) return;
      reindexBy = performance.now() + 4 * REINDEX_INTERVAL_MS;
      timerRef.current = setTimeout(flush, REINDEX_INTERVAL_MS);
    };

    // Resizes can hide columns without DOM mutations.
    window.addEventListener("resize", invalidate);
    window.addEventListener("wheel", noteScroll, { capture: true, passive: true });
    window.addEventListener("touchmove", noteScroll, {
      capture: true,
      passive: true,
    });

    let sized: ResizeObserver | null = null;
    if (scope && typeof ResizeObserver !== "undefined") {
      let measured = false;
      sized = new ResizeObserver(() => {
        if (!measured) {
          measured = true;
          return;
        }
        invalidate();
      });
      sized.observe(scope);
    }

    // Body, not scope: portals are siblings of the shell.
    const watched = scope?.ownerDocument?.body ?? scope;
    let observer: MutationObserver | null = null;
    if (watched && typeof MutationObserver !== "undefined") {
      observer = new MutationObserver((records) => {
        if (!records.some(mutatesSearchableText)) return;
        invalidate();
      });
      observer.observe(watched, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: true,
        attributeFilter: [
          "inert",
          "hidden",
          "aria-hidden",
          "open",
          "data-state",
          FIND_SKIP_ATTRIBUTE,
        ],
      });
    }

    return () => {
      live = false;
      fill.abort();
      cancelRevealPasses();
      window.removeEventListener("resize", invalidate);
      window.removeEventListener("wheel", noteScroll, { capture: true });
      window.removeEventListener("touchmove", noteScroll, { capture: true });
      sized?.disconnect();
      observer?.disconnect();
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      clearHighlights();
      if (!supportsHighlightApi()) selectRangeFallback(null);
      indexRef.current = EMPTY_TEXT_INDEX;
      matchesRef.current = [];
    };
  }, [reindex, search]);

  useLayoutEffect(() => {
    if (queryPending) {
      cancelRevealPasses();
      clearHighlights();
      if (!supportsHighlightApi()) selectRangeFallback(null);
      return;
    }
    if (queryRef.current === query) apply(false);
  }, [apply, query, queryPending]);

  useEffect(() => {
    queryRef.current = query;
    if (staleRef.current) reindex();
    search(true, true);
  }, [query, reindex, search]);

  const step = useCallback(
    (delta: number) => {
      const matches = matchesRef.current;
      const count = matches.length;
      if (count === 0) return;
      activeRef.current = (activeRef.current + delta + count) % count;
      const target = matches[activeRef.current];
      if (staleRef.current) {
        const range = rangeForMatch(indexRef.current, target);
        if (!(range?.startContainer.isConnected && range.endContainer.isConnected)) {
          activeStartRef.current = target.start;
          search(true, reindex());
          return;
        }
      }
      apply(true);
    },
    [apply, reindex, search],
  );

  const next = useCallback(() => step(1), [step]);
  const previous = useCallback(() => step(-1), [step]);

  return { ...results, next, previous };
}
