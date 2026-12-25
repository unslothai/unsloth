// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/utils";
import {
  makeRepoPinRank,
  pinCoversId,
  pinDropAnchor,
  pinKey,
  usePinnedModelsStore,
  usePinnedRowDrag,
} from "@/features/model-picker";
import { DROP_CUE_CLASS } from "@/features/chat";
import {
  CubeIcon,
  Download01Icon,
  PinIcon,
  Search01Icon,
  StarIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { Ref } from "react";
import type { HubFailure } from "@/features/hub/lib/network";
import { useLayoutEffect, useMemo, useState } from "react";
import {
  inventoryRowMatches,
  scoreInventoryRow,
} from "../lib/inventory-search";
import type {
  CachedInventoryRow,
  DiscoverRow,
  LocalInventoryRow,
} from "../types";
import {
  compareInventoryItemsByRecent,
  type InventoryItem,
  inventoryItemFormatRank,
  inventoryItemSize,
  inventoryItemTitle,
} from "./inventory-sort";
import { inventoryPinId } from "./inventory-pin";
import {
  DiscoverFetchMoreFooter,
  DiscoverFetchMoreState,
  EmptyState,
  InventoryErrorState,
  NetworkErrorState,
  SkeletonList,
} from "./catalog-states";
import { useIsMobile } from "@/hooks/use-mobile";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import {
  type NestableInventoryItem,
  splitPinnedWithSharedAssets,
  withListedUserNames,
} from "./shared-assets";
import {
  CATALOG_COLUMN_GAP_PX,
  InventoryRow,
  VirtualRows,
} from "./models-catalog-rows";
import {
  type AllModelsView,
  type InventorySort,
  RESULT_CARD_HEIGHT_PX,
  RESULT_CARD_MOBILE_HEIGHT_PX,
  RESULT_GRID_HEIGHT_PX,
  RESULT_GRID_ROW_HEIGHT_PX,
  RESULT_ROW_HEIGHT_PX,
  RESULT_ROW_MOBILE_HEIGHT_PX,
  RESULT_SPLIT_HEIGHT_PX,
  RESULT_SPLIT_ROW_HEIGHT_PX,
  ResultCard,
  ResultSplitRow,
} from "./models-table";

const PINNED_DROP_CUE_BASE =
  "before:pointer-events-none before:absolute before:inset-x-2 before:z-10 before:h-0 before:border-t-[1.5px] before:border-primary before:content-['']";
const PINNED_DROP_CUE = {
  top: `${PINNED_DROP_CUE_BASE} before:top-0`,
  bottom: `${PINNED_DROP_CUE_BASE} before:bottom-0`,
} as const;

export function InventoryWarningRow({
  isDataset,
  onRetry,
}: {
  isDataset: boolean;
  onRetry: () => void;
}) {
  return (
    <div className="mx-5 mt-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-ui-12p5 text-muted-foreground">
      <div className="flex items-center justify-between gap-3">
        <span>
          Some on-device sources couldn't be scanned. Showing available{" "}
          {isDataset ? "datasets" : "models"}.
        </span>
        <button
          type="button"
          className="shrink-0 text-ui-12 font-medium text-foreground transition-colors hover:text-primary"
          onClick={onRetry}
        >
          Retry
        </button>
      </div>
    </div>
  );
}

export function DiscoverList({
  discoverRows,
  onSelect,
  isLoading,
  query,
  scrollElement,
  scrollMargin = 0,
  suppressEmptyState = false,
  sentinelRef,
  searchError,
  searchFailure,
  online,
  isDataset,
  deviceType,
  scannedCount,
  isLoadingMore,
  hasMore,
  hasActiveFilters,
  onFetchMore,
  onClearFilters,
  onRetry,
  onSwitchDevice,
  view,
  columns,
  selectedId,
  showFormatDots = true,
}: {
  discoverRows: DiscoverRow[];
  onSelect: (id: string) => void;
  selectedId?: string | null;
  isLoading: boolean;
  query: string;
  scrollElement: HTMLDivElement | null;
  scrollMargin?: number;
  suppressEmptyState?: boolean;
  sentinelRef: Ref<HTMLDivElement>;
  searchError: string | null;
  searchFailure?: HubFailure | null;
  online: boolean;
  isDataset: boolean;
  deviceType: string | null;
  scannedCount: number;
  isLoadingMore: boolean;
  hasMore: boolean;
  hasActiveFilters: boolean;
  onFetchMore: () => void;
  onClearFilters: () => void;
  onRetry: () => void;
  onSwitchDevice?: () => void;
  view: AllModelsView;
  columns: number;
  showFormatDots?: boolean;
}) {
  const isSplit = view === "split";
  const isMobile = useIsMobile();
  const rowHeight = isSplit
    ? RESULT_SPLIT_ROW_HEIGHT_PX
    : isMobile
      ? RESULT_ROW_MOBILE_HEIGHT_PX
      : RESULT_ROW_HEIGHT_PX;
  const cellHeight = isSplit
    ? RESULT_SPLIT_HEIGHT_PX
    : isMobile
      ? RESULT_CARD_MOBILE_HEIGHT_PX
      : RESULT_CARD_HEIGHT_PX;

  return (
    <>
      {online || discoverRows.length > 0 ? (
        discoverRows.length > 0 ? (
          <>
            <VirtualRows
              items={discoverRows}
              scrollElement={scrollElement}
              scrollMargin={scrollMargin}
              columns={columns}
              rowHeight={rowHeight}
              cellHeight={cellHeight}
              getKey={(row) => row.id}
              renderRow={(row) =>
                isSplit ? (
                  <ResultSplitRow
                    row={row}
                    deviceType={deviceType}
                    isDataset={isDataset}
                    selected={row.id === selectedId}
                    showFormatDot={showFormatDots}
                    onSelect={onSelect}
                  />
                ) : (
                  <ResultCard
                    row={row}
                    deviceType={deviceType}
                    isDataset={isDataset}
                    showFormatDot={showFormatDots}
                    onSelect={onSelect}
                  />
                )
              }
            />
            {/* searchFailure, not `online`: that is the backoff TTL, which
                lapses on a timer, so the notice and its Retry vanished before
                anything had proved recovery. The cause clears on success. It
                covers the avatar and card case too, which marks the same origin
                without the listing ever failing. */}
            {(hasMore || searchError || searchFailure) && (
              <DiscoverFetchMoreFooter
                hasActiveFilters={hasActiveFilters}
                isLoadingMore={isLoadingMore}
                onFetchMore={onFetchMore}
                // searchFailure too: infinite scroll is gated on reachability, so the button would be inert.
                failed={Boolean(searchError || searchFailure)}
                failureText={searchFailure?.message ?? searchError ?? ""}
                onRetry={onRetry}
              />
            )}
          </>
        ) : suppressEmptyState ? null : searchError ? (
          <NetworkErrorState
            message={searchError}
            failure={searchFailure}
            onRetry={onRetry}
            resourceLabel={isDataset ? "datasets" : "models"}
          />
        ) : hasMore ? (
          <DiscoverFetchMoreState
            scannedCount={scannedCount}
            hasActiveFilters={hasActiveFilters}
            isLoadingMore={isLoadingMore}
            onFetchMore={onFetchMore}
            onClearFilters={onClearFilters}
          />
        ) : isLoading ? (
          <SkeletonList />
        ) : (
          <EmptyState
            icon={query.trim() ? Search01Icon : CubeIcon}
            title={
              query.trim()
                ? `No matching ${isDataset ? "datasets" : "models"}`
                : `No ${isDataset ? "datasets" : "models"} available`
            }
            body={
              query.trim()
                ? "Try a broader search or remove some filters."
                : "The current filters are excluding every result."
            }
          />
        )
      ) : suppressEmptyState ? null : (
        <NetworkErrorState
          // The raw SDK error includes the request URL (with the query), so prefer the classified one.
          message={searchFailure ? "" : (searchError ?? "")}
          failure={searchFailure}
          onRetry={onRetry}
          onSwitchDevice={onSwitchDevice}
          resourceLabel={isDataset ? "datasets" : "models"}
        />
      )}

      <div ref={sentinelRef} className="h-px" />
    </>
  );
}

export function DownloadedList({
  cachedRows,
  localRows,
  selectedId,
  onSelect,
  downloadedReady,
  inventoryError,
  query,
  typeFilterActive = false,
  onClearFilters,
  scrollElement,
  columns = 1,
  isDataset,
  inventoryTokens,
  deviceType,
  compact = false,
  sort,
  onInventoryChange,
  onConfigure,
  showFormatDots = true,
}: {
  cachedRows: CachedInventoryRow[];
  localRows: LocalInventoryRow[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  downloadedReady: boolean;
  inventoryError: boolean;
  query: string;
  typeFilterActive?: boolean;
  onClearFilters?: () => void;
  scrollElement: HTMLDivElement | null;
  columns?: number;
  isDataset: boolean;
  inventoryTokens: readonly string[];
  deviceType: string | null;
  compact?: boolean;
  sort: InventorySort;
  onInventoryChange?: () => void;
  onConfigure?: (id: string) => void;
  showFormatDots?: boolean;
}) {
  const pinnedIds = usePinnedModelsStore((s) => s.pinned);
  const pinnedSet = useMemo(() => new Set(pinnedIds), [pinnedIds]);
  const inventoryItems = useMemo<InventoryItem[]>(() => {
    const merged = withListedUserNames([
      ...cachedRows.map((row) => ({ variant: "cached" as const, row })),
      ...localRows.map((row) => ({ variant: "local" as const, row })),
    ]);
    // Pinned rows order by pin recency, not the active sort.
    const rank = makeRepoPinRank(isDataset ? [] : pinnedIds);
    const pinRank = (item: InventoryItem) => {
      const pinId = inventoryPinId(item.row);
      return pinId ? rank(pinId) : Number.MAX_SAFE_INTEGER;
    };
    if (inventoryTokens.length > 0) {
      return merged
        .map((item, index) => ({
          item,
          index,
          score: scoreInventoryRow(item.row, inventoryTokens),
        }))
        .sort(
          (a, b) =>
            pinRank(a.item) - pinRank(b.item) ||
            b.score - a.score ||
            a.index - b.index,
        )
        .map((entry) => entry.item);
    }
    if (sort === "recent") {
      return merged
        .map((item, index) => ({ item, index }))
        .sort(
          (a, b) =>
            pinRank(a.item) - pinRank(b.item) ||
            compareInventoryItemsByRecent(a.item, b.item) ||
            a.index - b.index,
        )
        .map((entry) => entry.item);
    }
    return merged
      .map((item, index) => ({ item, index }))
      .sort(
        (a, b) =>
          pinRank(a.item) - pinRank(b.item) ||
          (sort === "size"
            ? inventoryItemSize(b.item) - inventoryItemSize(a.item)
            : sort === "format"
              ? inventoryItemFormatRank(a.item) -
                inventoryItemFormatRank(b.item)
              : 0) ||
          inventoryItemTitle(a.item).localeCompare(
            inventoryItemTitle(b.item),
          ) ||
          a.index - b.index,
      )
      .map((entry) => entry.item);
  }, [cachedRows, localRows, inventoryTokens, sort, pinnedIds, isDataset]);
  const hasInventoryRows = cachedRows.length > 0 || localRows.length > 0;
  const pinnedCount = useMemo(
    () =>
      inventoryItems.filter((item) => {
        const pinId = isDataset ? null : inventoryPinId(item.row);
        return pinId != null && pinCoversId(pinnedIds, pinId);
      }).length,
    [inventoryItems, pinnedIds, isDataset],
  );
  const { pinned: pinnedItems, unpinned: unpinnedItems } = useMemo(
    () =>
      // A search ranks matches first, so a matching row never moves under a dimmed model.
      inventoryTokens.length > 0
        ? {
            pinned: inventoryItems.slice(0, pinnedCount),
            unpinned: inventoryItems.slice(pinnedCount),
          }
        : splitPinnedWithSharedAssets(inventoryItems, pinnedCount),
    [inventoryItems, pinnedCount, inventoryTokens],
  );
  // By cell: two formats of one repo share a pin key. No datasets: pin keys carry no repo type.
  const pinKeyByRow = new Map<string, string>();
  for (const item of pinnedItems) {
    const id = isDataset ? null : inventoryPinId(item.row);
    if (id && pinnedSet.has(pinKey(id))) {
      pinKeyByRow.set(`${item.variant}-${item.row.id}`, pinKey(id));
    }
  }
  // Pointer events: the desktop webview never forwards HTML5 drag events.
  const pinnedDrag = usePinnedRowDrag({
    scope: isDataset ? "hub-datasets" : "hub-models",
    order: () => [...pinKeyByRow.keys()],
    onDrop: (fromRow, drop) => {
      const from = pinKeyByRow.get(fromRow);
      const target = pinKeyByRow.get(drop.key);
      if (!from || !target) return;
      const store = usePinnedModelsStore.getState();
      const anchor = pinDropAnchor(store.pinned, from, target, drop.edge);
      if (!anchor) return;
      store.beginPinnedDrag();
      store.movePinned(from, anchor);
      store.endPinnedDrag(true);
    },
  });
  const [virtualRowsWrapper, setVirtualRowsWrapper] =
    useState<HTMLDivElement | null>(null);
  const [scrollMargin, setScrollMargin] = useState(0);
  useLayoutEffect(() => {
    if (!virtualRowsWrapper || !scrollElement) return;
    const measure = () => {
      const margin = Math.max(
        0,
        Math.round(
          virtualRowsWrapper.getBoundingClientRect().top -
            scrollElement.getBoundingClientRect().top +
            scrollElement.scrollTop,
        ),
      );
      setScrollMargin((current) => (current === margin ? current : margin));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(virtualRowsWrapper.parentElement ?? scrollElement);
    return () => observer.disconnect();
  }, [virtualRowsWrapper, scrollElement]);
  const rowHeightPx = compact
    ? RESULT_SPLIT_ROW_HEIGHT_PX
    : RESULT_GRID_ROW_HEIGHT_PX;
  const cellHeightPx = compact ? RESULT_SPLIT_HEIGHT_PX : RESULT_GRID_HEIGHT_PX;
  // The pinned grid is laid out by hand, so scale it to match VirtualRows.
  const pinnedScale = useUiSpaceScale();
  const pinnedRowHeightPx = Math.round(rowHeightPx * pinnedScale);
  const pinnedCellHeightPx = Math.round(cellHeightPx * pinnedScale);
  const pinnedColumnGapPx = Math.round(CATALOG_COLUMN_GAP_PX * pinnedScale);
  const renderInventoryRow = (item: NestableInventoryItem) => (
    <InventoryRow
      // Two columns can place the row beside its model, where the connector would point at nothing.
      nested={item.nested === true && columns === 1}
      row={item.row}
      selected={selectedId === item.row.id}
      isDataset={isDataset}
      dimmed={!inventoryRowMatches(item.row, inventoryTokens)}
      deviceType={deviceType}
      compact={compact}
      showFormatDot={showFormatDots}
      onSelect={onSelect}
      onChange={onInventoryChange}
      onConfigure={onConfigure}
    />
  );

  if (!downloadedReady && !hasInventoryRows) {
    return (
      <div className="flex min-h-[calc(240px*var(--ui-space-scale,1))] items-center justify-center gap-3 text-ui-13 text-muted-foreground">
        <Spinner className="size-4" />
        Loading local inventory...
      </div>
    );
  }

  if (inventoryError && cachedRows.length === 0 && localRows.length === 0) {
    return (
      <InventoryErrorState
        isDataset={isDataset}
        onRetry={() => onInventoryChange?.()}
      />
    );
  }

  if (cachedRows.length === 0 && localRows.length === 0) {
    if (!query.trim() && typeFilterActive) {
      return (
        <EmptyState
          icon={Search01Icon}
          title="No matching models on device"
          body="No downloaded or local model matches the selected type filter."
          action={
            onClearFilters && (
              <button
                type="button"
                onClick={onClearFilters}
                className="inline-flex h-8 items-center gap-1.5 rounded-full bg-transparent px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] dark:hover:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
              >
                Show all types
              </button>
            )
          }
        />
      );
    }
    return (
      <EmptyState
        icon={query.trim() ? Search01Icon : Download01Icon}
        title={query.trim() ? "No matches on device" : "Nothing on device yet"}
        body={
          query.trim()
            ? `Clear the search or try a different query. No cached or local ${isDataset ? "dataset" : "model"} matches it.`
            : isDataset
              ? "Downloaded datasets, recipe outputs, and uploaded files will appear here."
              : "Downloaded repositories and indexed local folders will appear here."
        }
      />
    );
  }

  return (
    <>
      {pinnedItems.length > 0 && (
        <>
          <div className="flex items-center gap-1.5 px-1 pb-2 pt-3 text-ui-11 font-semibold uppercase tracking-wider text-muted-foreground">
            <HugeiconsIcon icon={StarIcon} className="size-3.5" />
            Favorites
          </div>
          {/* Pinned rows are few, so render them as a plain grid matching the
              virtualized list's lane count and row spacing. */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: `repeat(${Math.max(1, columns)}, minmax(0, 1fr))`,
              columnGap: pinnedColumnGapPx,
              rowGap: pinnedRowHeightPx - pinnedCellHeightPx,
              paddingBottom: pinnedRowHeightPx - pinnedCellHeightPx,
            }}
          >
            {pinnedItems.map((item) => {
              const rowKey = `${item.variant}-${item.row.id}`;
              const edge = pinKeyByRow.has(rowKey)
                ? pinnedDrag.lineEdge(rowKey)
                : undefined;
              return (
                <div
                  key={rowKey}
                  {...(pinKeyByRow.has(rowKey) ? pinnedDrag.rowProps(rowKey) : {})}
                  className={cn(
                    "relative min-w-0",
                    edge && [DROP_CUE_CLASS, PINNED_DROP_CUE[edge]],
                  )}
                  style={{
                    height: pinnedCellHeightPx,
                    opacity: pinnedDrag.draggingKey === rowKey ? 0.4 : undefined,
                  }}
                >
                  {renderInventoryRow(item)}
                </div>
              );
            })}
          </div>
          {unpinnedItems.length > 0 && (
            <div className="px-1 pb-2 pt-2 text-ui-11 font-semibold uppercase tracking-wider text-muted-foreground">
              All {isDataset ? "datasets" : "models"}
            </div>
          )}
        </>
      )}
      <div ref={setVirtualRowsWrapper}>
        <VirtualRows
          items={unpinnedItems}
          scrollElement={scrollElement}
          scrollMargin={scrollMargin}
          columns={columns}
          rowHeight={rowHeightPx}
          cellHeight={cellHeightPx}
          getKey={(item) => `${item.variant}-${item.row.id}`}
          renderRow={renderInventoryRow}
        />
      </div>
    </>
  );
}
