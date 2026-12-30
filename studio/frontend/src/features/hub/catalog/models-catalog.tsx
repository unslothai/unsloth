// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import type { HubFailure } from "@/features/hub/lib/network";
import { cn } from "@/lib/utils";
import {
  type ReactNode,
  type Ref,
  type RefObject,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type {
  CachedInventoryRow,
  DiscoverRow,
  LocalInventoryRow,
  ModelsTab,
} from "../types";
import {
  DiscoverList,
  DownloadedList,
  InventoryWarningRow,
} from "./models-catalog-lists";
import {
  type AllModelsView,
  type InventorySort,
  RESULT_GRID_ROW_HEIGHT_PX,
  RESULT_ROW_HEIGHT_PX,
  RESULT_SPLIT_ROW_HEIGHT_PX,
} from "./models-table";

// Phones and small tablets (768px and under) show one card per row.
const SINGLE_COLUMN_QUERY = "(max-width: 768px)";

function getSingleColumnSnapshot(): boolean {
  return window.matchMedia(SINGLE_COLUMN_QUERY).matches;
}

function subscribeSingleColumn(callback: () => void): () => void {
  const mql = window.matchMedia(SINGLE_COLUMN_QUERY);
  mql.addEventListener("change", callback);
  return () => mql.removeEventListener("change", callback);
}

export interface ModelsCatalogState {
  tab: ModelsTab;
  discoverRows: DiscoverRow[];
  cachedRows: CachedInventoryRow[];
  localRows: LocalInventoryRow[];
  selectedId: string | null;
  isLoading: boolean;
  downloadedReady: boolean;
  inventoryError: boolean;
  inventoryWarning: boolean;
  /** The search field holds more than spaces. */
  queryTyped: boolean;
  searchError: string | null;
  searchFailure?: HubFailure | null;
  online: boolean;
  isDataset: boolean;
  inventoryTokens: readonly string[];
  scannedCount: number;
  loadingIntentCount: number;
  hasMore: boolean;
  manualFetchAvailable: boolean;
  hasActiveFilters: boolean;
  typeFilterActive: boolean;
  showFormatDots: boolean;
}

export interface ModelsCatalogPagination {
  scrollRef: RefObject<HTMLDivElement | null>;
  sentinelRef: Ref<HTMLDivElement>;
  isLoadingMore: boolean;
}

export interface ModelsCatalogHandlers {
  onSelect: (id: string) => void;
  onFetchMore: () => void;
  onClearFilters: () => void;
  onRetry: () => void;
  onInventoryChange?: () => void;
  onSwitchDevice?: () => void;
  onConfigure?: (id: string) => void;
}

function assignRef<T>(ref: RefObject<T | null>, value: T | null) {
  (ref as { current: T | null }).current = value;
}

export const ModelsCatalog = memo(function ModelsCatalog({
  state,
  pagination,
  handlers,
  header,
  downloadedHeader,
  scrollHeader,
  suppressEmptyState = false,
  resetScrollKey,
  discoverView,
  inventorySort,
}: {
  state: ModelsCatalogState;
  pagination: ModelsCatalogPagination;
  handlers: ModelsCatalogHandlers;
  header?: ReactNode;
  downloadedHeader?: ReactNode;
  scrollHeader?: ReactNode;
  suppressEmptyState?: boolean;
  resetScrollKey?: string;
  discoverView: AllModelsView;
  inventorySort: InventorySort;
}) {
  const {
    tab,
    discoverRows,
    cachedRows,
    localRows,
    selectedId,
    isLoading,
    downloadedReady,
    inventoryError,
    inventoryWarning,
    queryTyped,
    searchError,
    searchFailure,
    online,
    isDataset,
    inventoryTokens,
    scannedCount,
    loadingIntentCount,
    hasMore,
    hasActiveFilters,
    typeFilterActive,
    showFormatDots,
  } = state;
  const { scrollRef, sentinelRef, isLoadingMore } = pagination;
  const {
    onSelect,
    onFetchMore,
    onClearFilters,
    onRetry,
    onInventoryChange,
    onSwitchDevice,
    onConfigure,
  } = handlers;
  const [scrolled, setScrolled] = useState(false);
  const [streamingActive, setStreamingActive] = useState(false);
  const [discoverHeaderHeight, setDiscoverHeaderHeight] = useState(0);
  const headerRef = useRef<HTMLDivElement>(null);
  const lastHeaderHeightRef = useRef(0);
  const previousResetScrollKeyRef = useRef(resetScrollKey);
  const previousScannedCountRef = useRef(scannedCount);
  const previousLoadingIntentRef = useRef(loadingIntentCount);
  const discoverScrollRef = useRef<HTMLDivElement>(null);
  const downloadedScrollRef = useRef<HTMLDivElement>(null);
  const [discoverScrollEl, setDiscoverScrollEl] =
    useState<HTMLDivElement | null>(null);
  const [downloadedScrollEl, setDownloadedScrollEl] =
    useState<HTMLDivElement | null>(null);
  const activeTabRef = useRef(tab);
  // Some browsers drop the hidden pane's scrollTop, so mirror it live.
  const savedScrollTopsRef = useRef<Record<ModelsTab, number>>({
    discover: 0,
    downloaded: 0,
  });
  const savedScrollHeightsRef = useRef<Record<ModelsTab, number>>({
    discover: 0,
    downloaded: 0,
  });
  const deviceType = usePlatformStore((s) => s.deviceType);
  const singleColumn = useSyncExternalStore(
    subscribeSingleColumn,
    getSingleColumnSnapshot,
    () => false,
  );
  const columns = discoverView === "two" && !singleColumn ? 2 : 1;

  const setDiscoverScrollNode = useCallback((node: HTMLDivElement | null) => {
    discoverScrollRef.current = node;
    setDiscoverScrollEl(node);
  }, []);

  const setDownloadedScrollNode = useCallback((node: HTMLDivElement | null) => {
    downloadedScrollRef.current = node;
    setDownloadedScrollEl(node);
  }, []);

  // Don't read scrollTop off the outgoing pane: overflow toggling can clamp it to 0 first.
  useLayoutEffect(() => {
    let restoreFrame: number | null = null;
    const previousTab = activeTabRef.current;
    if (previousTab !== tab) {
      const previousEl =
        previousTab === "discover"
          ? discoverScrollRef.current
          : downloadedScrollRef.current;
      if (previousEl) {
        savedScrollTopsRef.current[previousTab] = previousEl.scrollTop;
        savedScrollHeightsRef.current[previousTab] = previousEl.scrollHeight;
      }
    }
    const nextEl =
      tab === "discover"
        ? discoverScrollRef.current
        : downloadedScrollRef.current;
    if (nextEl) {
      const saved = savedScrollTopsRef.current[tab];
      if (nextEl.scrollTop !== saved) {
        nextEl.scrollTop = saved;
      }
      savedScrollHeightsRef.current[tab] = nextEl.scrollHeight;
      restoreFrame = window.requestAnimationFrame(() => {
        if (activeTabRef.current === tab && nextEl.scrollTop !== saved) {
          nextEl.scrollTop = saved;
        }
      });
    }
    activeTabRef.current = tab;
    assignRef(scrollRef, nextEl);
    const nextScrolled = (nextEl?.scrollTop ?? 0) > 0;
    setScrolled((current) =>
      current === nextScrolled ? current : nextScrolled,
    );
    return () => {
      if (restoreFrame !== null) {
        window.cancelAnimationFrame(restoreFrame);
      }
    };
  }, [scrollRef, tab]);

  useEffect(() => {
    const discoverEl = discoverScrollRef.current;
    const downloadedEl = downloadedScrollRef.current;
    // Only mirror the active pane; the inactive one can fire spurious 0 events.
    const onDiscoverScroll = () => {
      if (!discoverEl || activeTabRef.current !== "discover") {
        return;
      }
      savedScrollTopsRef.current.discover = discoverEl.scrollTop;
      savedScrollHeightsRef.current.discover = discoverEl.scrollHeight;
      const nextScrolled = discoverEl.scrollTop > 0;
      setScrolled((current) =>
        current === nextScrolled ? current : nextScrolled,
      );
    };
    const onDownloadedScroll = () => {
      if (!downloadedEl || activeTabRef.current !== "downloaded") {
        return;
      }
      savedScrollTopsRef.current.downloaded = downloadedEl.scrollTop;
      savedScrollHeightsRef.current.downloaded = downloadedEl.scrollHeight;
      const nextScrolled = downloadedEl.scrollTop > 0;
      setScrolled((current) =>
        current === nextScrolled ? current : nextScrolled,
      );
    };
    discoverEl?.addEventListener("scroll", onDiscoverScroll, { passive: true });
    downloadedEl?.addEventListener("scroll", onDownloadedScroll, {
      passive: true,
    });
    return () => {
      discoverEl?.removeEventListener("scroll", onDiscoverScroll);
      downloadedEl?.removeEventListener("scroll", onDownloadedScroll);
    };
  }, []);

  useEffect(
    () => () => {
      if (
        scrollRef.current === discoverScrollRef.current ||
        scrollRef.current === downloadedScrollRef.current
      ) {
        assignRef(scrollRef, null);
      }
    },
    [scrollRef],
  );

  useLayoutEffect(() => {
    if (resetScrollKey === previousResetScrollKeyRef.current) {
      return;
    }
    previousResetScrollKeyRef.current = resetScrollKey;
    const el = discoverScrollRef.current;
    if (el) {
      el.scrollTop = 0;
    }
    savedScrollTopsRef.current.discover = 0;
  }, [resetScrollKey]);

  useLayoutEffect(() => {
    if (tab !== "discover") {
      return;
    }
    const node = headerRef.current;
    if (!node) {
      lastHeaderHeightRef.current = 0;
      setDiscoverHeaderHeight((current) => (current === 0 ? current : 0));
      return;
    }
    let frame: number | null = null;
    const measure = () => {
      frame = null;
      const next = node.offsetHeight;
      if (next !== lastHeaderHeightRef.current) {
        lastHeaderHeightRef.current = next;
        setDiscoverHeaderHeight(next);
      }
    };
    const schedule = () => {
      if (frame !== null) {
        return;
      }
      frame = window.requestAnimationFrame(measure);
    };
    measure();
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(schedule);
      observer.observe(node);
    }
    return () => {
      if (frame !== null) {
        window.cancelAnimationFrame(frame);
      }
      observer?.disconnect();
    };
  }, [tab, header]);

  useEffect(() => {
    if (tab !== "discover") {
      previousScannedCountRef.current = scannedCount;
      previousLoadingIntentRef.current = loadingIntentCount;
      setStreamingActive((current) => (current ? false : current));
      return;
    }
    const previousCount = previousScannedCountRef.current;
    const previousLoadingIntent = previousLoadingIntentRef.current;
    previousScannedCountRef.current = scannedCount;
    previousLoadingIntentRef.current = loadingIntentCount;
    const rowsScanned = scannedCount > previousCount;
    const fetchRequested = loadingIntentCount > previousLoadingIntent;
    let nextActive = false;
    let linger = false;
    if (isLoading || isLoadingMore) {
      nextActive = true;
    } else if (rowsScanned || fetchRequested) {
      nextActive = true;
      linger = true;
    }
    setStreamingActive((current) =>
      current === nextActive ? current : nextActive,
    );
    const timer = linger
      ? window.setTimeout(() => setStreamingActive(false), 1400)
      : null;
    return () => {
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [tab, isLoading, isLoadingMore, scannedCount, loadingIntentCount]);

  const showDiscoverLoading = tab === "discover" && streamingActive;
  // Keep overflow-y auto on both panes: `hidden` clamps scrollTop to 0 and corrupts the mirror.
  const scrollPaneClassName =
    "absolute inset-0 min-h-0 overflow-x-hidden overflow-y-auto pb-6 pt-0 [overflow-anchor:none] [scrollbar-width:thin] max-md:[scrollbar-gutter:auto] " +
    (discoverView === "split"
      ? "[scrollbar-gutter:stable]"
      : "[scrollbar-gutter:stable_both-edges]");
  // Split mode tightens the right padding only once the detail pane sits beside it (lg).
  const splitView = discoverView === "split";
  const columnClassName = splitView
    ? "mx-auto w-full max-w-[var(--hub-measure)] px-5 sm:px-8 lg:pr-2"
    : "mx-auto w-full max-w-[var(--hub-measure)] px-5 sm:px-8";
  const controls = scrollHeader && (
    <div className="-mx-5 sm:-mx-8">{scrollHeader}</div>
  );
  const discoverActive = tab === "discover";
  const downloadedActive = tab === "downloaded";
  const discoverInactiveHeight = Math.max(
    savedScrollHeightsRef.current.discover,
    Math.ceil(discoverRows.length / columns) *
      (discoverView === "split"
        ? RESULT_SPLIT_ROW_HEIGHT_PX
        : RESULT_ROW_HEIGHT_PX) +
      lastHeaderHeightRef.current,
  );
  const downloadedInactiveHeight = Math.max(
    savedScrollHeightsRef.current.downloaded,
    (cachedRows.length + localRows.length) * RESULT_GRID_ROW_HEIGHT_PX,
  );

  return (
    <div className="relative flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      {/* Outside the scroll container so toggling it never shifts virtualized rows. */}
      {downloadedActive && inventoryWarning && (
        <InventoryWarningRow
          isDataset={isDataset}
          onRetry={() => onInventoryChange?.()}
        />
      )}
      <div className="relative min-h-0 flex-1">
        <div
          aria-hidden="true"
          data-scrolled={scrolled || undefined}
          className="hub-scroll-fade pointer-events-none absolute inset-x-0 top-0 z-10 h-7"
        />
        <div
          ref={setDiscoverScrollNode}
          data-hub-scroll="true"
          aria-hidden={!discoverActive}
          tabIndex={discoverActive ? undefined : -1}
          className={cn(
            scrollPaneClassName,
            !discoverActive && "pointer-events-none invisible",
          )}
        >
          {discoverActive ? (
            <div className={columnClassName}>
              <div ref={headerRef}>
                {controls}
                {header}
              </div>
              <DiscoverList
                discoverRows={discoverRows}
                onSelect={onSelect}
                isLoading={isLoading}
                queryTyped={queryTyped}
                scrollElement={discoverScrollEl}
                scrollMargin={discoverHeaderHeight}
                suppressEmptyState={suppressEmptyState}
                sentinelRef={sentinelRef}
                searchError={searchError}
                searchFailure={searchFailure}
                online={online}
                isDataset={isDataset}
                deviceType={deviceType}
                scannedCount={scannedCount}
                isLoadingMore={isLoadingMore}
                hasMore={hasMore}
                hasActiveFilters={hasActiveFilters}
                onFetchMore={onFetchMore}
                onClearFilters={onClearFilters}
                onRetry={onRetry}
                onSwitchDevice={onSwitchDevice}
                view={discoverView}
                columns={columns}
                selectedId={selectedId}
                showFormatDots={showFormatDots}
              />
            </div>
          ) : (
            <div
              aria-hidden="true"
              style={{ height: discoverInactiveHeight }}
            />
          )}
        </div>
        <div
          ref={setDownloadedScrollNode}
          data-hub-scroll="true"
          aria-hidden={!downloadedActive}
          tabIndex={downloadedActive ? undefined : -1}
          className={cn(
            scrollPaneClassName,
            !downloadedActive && "pointer-events-none invisible",
          )}
        >
          {downloadedActive ? (
            <div className={columnClassName}>
              {controls}
              {downloadedHeader ? (
                <div className="flex flex-col gap-3 pt-6">
                  {downloadedHeader}
                </div>
              ) : null}
              <DownloadedList
                cachedRows={cachedRows}
                localRows={localRows}
                selectedId={selectedId}
                onSelect={onSelect}
                downloadedReady={downloadedReady}
                inventoryError={inventoryError}
                queryTyped={queryTyped}
                typeFilterActive={typeFilterActive}
                onClearFilters={onClearFilters}
                scrollElement={downloadedScrollEl}
                isDataset={isDataset}
                inventoryTokens={inventoryTokens}
                deviceType={deviceType}
                compact={splitView}
                columns={columns}
                sort={inventorySort}
                onInventoryChange={onInventoryChange}
                onConfigure={onConfigure}
                showFormatDots={showFormatDots}
              />
            </div>
          ) : (
            <div
              aria-hidden="true"
              style={{ height: downloadedInactiveHeight }}
            />
          )}
        </div>
      </div>
      <output
        aria-live="polite"
        aria-label={showDiscoverLoading ? "Loading models" : undefined}
        className={cn(
          "pointer-events-none absolute inset-x-0 bottom-0 z-10 h-[3px] transition-opacity duration-150",
          showDiscoverLoading ? "opacity-100" : "opacity-0",
        )}
      >
        <div
          className="hub-loading-bar"
          data-active={showDiscoverLoading || undefined}
        />
      </output>
    </div>
  );
});
