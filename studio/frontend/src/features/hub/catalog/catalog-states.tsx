// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CloudOffIcon,
  CubeIcon,
  FilterIcon,
  Refresh01Icon,
  WifiDisconnected02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { memo, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useHubAvailability } from "../hooks/use-online-status";
import {
  clearRemoteBackoff,
  hubResponseFailure,
  type HubFailure,
} from "../lib/network";
import { useIsAccountOwner } from "@/features/auth";
import { updateHubSource, useSettingsDialogStore } from "@/features/settings";
import { translate, useT } from "@/i18n";
import { useHubName, useHubSource } from "@/lib/hf-endpoint";

// Only navigator offline earns "You're offline"; DNS filters and blockers are not offline.
function describeFailure(
  failure: HubFailure | null | undefined,
  resourceLabel: "models" | "datasets",
  hub: string,
  offersModelScope: boolean,
): {
  title: string;
  body: string;
  offlineLike: boolean;
  tokenRejected?: boolean;
} {
  switch (failure?.kind) {
    case "browser-offline":
      return {
        title: translate("picker.offlineTitle"),
        body: translate(
          resourceLabel === "datasets"
            ? "composerModelPicker.hubFailure.offlineDatasets"
            : "composerModelPicker.hubFailure.offlineModels",
          { hub },
        ),
        offlineLike: true,
      };
    case "timeout":
      return {
        title: translate("composerModelPicker.hubFailure.timedOut", { hub }),
        body: failure.message,
        offlineLike: false,
      };
    case "auth-rejected":
      return {
        title: translate("composerModelPicker.hubFailure.tokenRejected", { hub }),
        body: failure.message,
        offlineLike: false,
        tokenRejected: true,
      };
    case "rate-limited":
      return {
        title: translate("picker.rateLimitedTitle"),
        body: translate("picker.rateLimitedBody", {
          noun: translate(
            resourceLabel === "datasets"
              ? "studio.datasetPicker.noun"
              : "studio.modelPicker.noun",
          ),
        }),
        offlineLike: false,
      };
    case "network-opaque":
    case "unknown":
    default:
      break;
  }
  return {
    title: translate("composerModelPicker.hubFailure.unreachable", { hub }),
    body: translate(
      offersModelScope
        ? "composerModelPicker.hubFailure.unreachableModelScope"
        : "composerModelPicker.hubFailure.unreachableRetry",
      { hub },
    ),
    offlineLike: false,
  };
}

function useOffersModelScope(): boolean {
  const isOwner = useIsAccountOwner();
  const source = useHubSource();
  return isOwner && source === "huggingface";
}

function UseModelScopeButton() {
  const t = useT();
  const offersModelScope = useOffersModelScope();
  const [switching, setSwitching] = useState(false);
  const [failed, setFailed] = useState(false);
  if (!offersModelScope) return null;
  return (
    <span className="inline-flex items-center gap-2">
      <Button
        size="sm"
        disabled={switching}
        title={t("picker.useModelScopeHint")}
        onClick={() => {
          setSwitching(true);
          setFailed(false);
          updateHubSource("modelscope")
            .catch(() => setFailed(true))
            .finally(() => setSwitching(false));
        }}
        className="rounded-full"
      >
        {t("picker.useModelScope")}
      </Button>
      {failed ? (
        <span className="text-ui-11 text-destructive">
          {t("picker.useModelScopeFailed")}
        </span>
      ) : null}
    </span>
  );
}

function UpdateTokenButton() {
  const t = useT();
  const openSettings = useSettingsDialogStore((s) => s.openDialog);
  return (
    <Button
      size="sm"
      onClick={() => openSettings("general")}
      className="rounded-full"
    >
      {t("picker.updateToken")}
    </Button>
  );
}

export function NetworkErrorState({
  message,
  failure,
  onRetry,
  onSwitchDevice,
  resourceLabel = "models",
}: {
  message: string;
  failure?: HubFailure | null;
  onRetry: () => void;
  onSwitchDevice?: () => void;
  resourceLabel?: "models" | "datasets";
}) {
  const t = useT();
  // An SDK 401 error carries only text, so the refusal is recovered from the message.
  const shown = failure ?? hubResponseFailure({ message });
  const { title, body, offlineLike, tokenRejected } = describeFailure(
    shown,
    resourceLabel,
    useHubName(),
    useOffersModelScope(),
  );
  const icon = offlineLike ? WifiDisconnected02Icon : CloudOffIcon;

  return (
    <div className="flex min-h-[calc(260px*var(--ui-space-scale,1))] flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="inline-flex size-11 items-center justify-center rounded-md bg-amber-500/10 text-amber-700 dark:text-amber-300">
        <HugeiconsIcon icon={icon} strokeWidth={1.6} className="size-5" />
      </div>
      <div className="space-y-1">
        <p className="text-ui-14 font-semibold tracking-tight text-foreground">
          {title}
        </p>
        <p className="max-w-md text-ui-12p5 leading-5 text-muted-foreground">
          {body}
        </p>
        {tokenRejected ? null : (
          <p className="text-ui-11 text-muted-foreground/70">{message}</p>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-center gap-2">
        {tokenRejected ? <UpdateTokenButton /> : null}
        {!offlineLike && !tokenRejected ? <UseModelScopeButton /> : null}
        {onSwitchDevice ? (
          <button
            type="button"
            onClick={onSwitchDevice}
            className="inline-flex items-center gap-1.5 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] px-3 py-2 text-ui-12 [&_svg]:-my-2 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
          >
            On Device
          </button>
        ) : null}
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex h-8 items-center gap-1.5 rounded-full bg-transparent px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] dark:hover:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
        >
          <HugeiconsIcon
            icon={Refresh01Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          {t("composerModelPicker.hubFailure.tryAgain")}
        </button>
      </div>
    </div>
  );
}

export function HubFailureHint({
  message,
  onRetry,
}: {
  message: string | null;
  onRetry: () => void;
}) {
  const t = useT();
  const { phase, failure: availabilityFailure } = useHubAvailability();
  const failure = availabilityFailure ?? hubResponseFailure({ message });
  const { title, body, offlineLike, tokenRejected } = describeFailure(
    failure,
    "models",
    useHubName(),
    useOffersModelScope(),
  );
  return (
    <div className="flex flex-col gap-2 px-2.5 py-2">
      <div className="space-y-0.5">
        <p className="text-xs font-medium text-foreground">{title}</p>
        <p className="text-xs leading-relaxed text-muted-foreground">{body}</p>
        {(failure && failure.kind !== "rate-limited") || !message ? null : (
          <p className="text-xs text-muted-foreground/70">{message}</p>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {tokenRejected ? <UpdateTokenButton /> : null}
        {!offlineLike && !tokenRejected ? <UseModelScopeButton /> : null}
        <Button
          variant="ghost"
          size="sm"
          onClick={() => {
            clearRemoteBackoff();
            onRetry();
          }}
          className="h-8 rounded-full"
        >
          <HugeiconsIcon
            icon={Refresh01Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          {t("composerModelPicker.hubFailure.tryAgain")}
        </Button>
      </div>
    </div>
  );
}

export function DiscoverFetchMoreState({
  scannedCount,
  hasActiveFilters,
  isLoadingMore,
  onFetchMore,
  onClearFilters,
}: {
  scannedCount: number;
  hasActiveFilters: boolean;
  isLoadingMore: boolean;
  onFetchMore: () => void;
  onClearFilters: () => void;
}) {
  const hubName = useHubName();
  return (
    <div className="flex min-h-[calc(260px*var(--ui-space-scale,1))] flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="inline-flex size-11 items-center justify-center rounded-md bg-muted text-muted-foreground">
        <HugeiconsIcon icon={FilterIcon} strokeWidth={1.5} className="size-5" />
      </div>
      <div className="space-y-1">
        <p className="text-ui-14 font-semibold tracking-tight text-foreground">
          No matches yet
        </p>
        <p className="max-w-md text-ui-12p5 leading-5 text-muted-foreground">
          Scanned {scannedCount.toLocaleString()} results. Load another page to
          keep searching {hubName}.
        </p>
      </div>
      <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
        {hasActiveFilters && (
          <button
            type="button"
            onClick={onClearFilters}
            className="inline-flex items-center gap-1.5 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] px-3 py-2 text-ui-12 [&_svg]:-my-2 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
          >
            Clear filters
          </button>
        )}
        <button
          type="button"
          onClick={onFetchMore}
          disabled={isLoadingMore}
          className="inline-flex h-8 items-center gap-1.5 rounded-full bg-transparent px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] disabled:cursor-not-allowed disabled:opacity-50 dark:hover:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
        >
          <HugeiconsIcon
            icon={Refresh01Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
          {isLoadingMore ? "Loading..." : "Load more"}
        </button>
      </div>
    </div>
  );
}

export function DiscoverFetchMoreFooter({
  hasActiveFilters,
  isLoadingMore,
  onFetchMore,
  failed = false,
  failureText,
  onRetry,
}: {
  hasActiveFilters: boolean;
  isLoadingMore: boolean;
  onFetchMore: () => void;
  failed?: boolean;
  /** Shown here because this footer outlives the toast. */
  failureText?: string;
  onRetry?: () => void;
}) {
  return (
    <div className="relative z-10 flex flex-col items-center gap-2 rounded-lg bg-card px-4 py-4 text-center">
      {/* Only warn about hidden results when a filter is actually narrowing them. */}
      {hasActiveFilters && (
        <p className="text-ui-11p5 leading-4 text-muted-foreground">
          Some results may be hidden by your filters.
        </p>
      )}
      {/* Rows stay on screen when the feed fails, so show the cause here; the toast is transient. */}
      {failed && (
        <p className="max-w-md text-ui-11p5 leading-4 text-muted-foreground">
          {failureText || "These results may be out of date."}
        </p>
      )}
      <button
        type="button"
        onClick={failed && onRetry ? onRetry : onFetchMore}
        disabled={isLoadingMore}
        className="inline-flex items-center gap-1.5 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] px-3 py-2 text-ui-12 [&_svg]:-my-2 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]"
      >
        <HugeiconsIcon
          icon={Refresh01Icon}
          strokeWidth={1.75}
          className="size-3.5"
        />
        {isLoadingMore ? "Loading..." : failed ? "Try again" : "Load more"}
      </button>
    </div>
  );
}

export function InventoryErrorState({
  isDataset,
  onRetry,
}: {
  isDataset: boolean;
  onRetry: () => void;
}) {
  return (
    <div className="flex min-h-[calc(260px*var(--ui-space-scale,1))] flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="inline-flex size-11 items-center justify-center rounded-md bg-amber-500/10 text-amber-700 dark:text-amber-300">
        <HugeiconsIcon
          icon={CloudOffIcon}
          strokeWidth={1.6}
          className="size-5"
        />
      </div>
      <div className="space-y-1">
        <p className="text-ui-14 font-semibold tracking-tight text-foreground">
          Couldn't load your library
        </p>
        <p className="max-w-md text-ui-12p5 leading-5 text-muted-foreground">
          Something went wrong reading your downloaded{" "}
          {isDataset ? "datasets" : "models"}. Check that the backend is running
          and try again.
        </p>
      </div>
      <button
        type="button"
        onClick={onRetry}
        className="inline-flex h-8 items-center gap-1.5 rounded-full bg-transparent px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] dark:hover:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
      >
        <HugeiconsIcon
          icon={Refresh01Icon}
          strokeWidth={1.75}
          className="size-3.5"
        />
        Try again
      </button>
    </div>
  );
}

export function EmptyState({
  title,
  body,
  icon = CubeIcon,
  action,
}: {
  title: string;
  body: string;
  icon?: IconSvgElement;
  action?: ReactNode;
}) {
  return (
    <div className="flex min-h-[calc(220px*var(--ui-space-scale,1))] flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="inline-flex size-11 items-center justify-center rounded-md bg-muted text-muted-foreground">
        <HugeiconsIcon icon={icon} strokeWidth={1.5} className="size-5" />
      </div>
      <div className="space-y-1">
        <p className="text-ui-14 font-semibold tracking-tight text-foreground">
          {title}
        </p>
        <p className="max-w-md text-ui-12p5 leading-5 text-muted-foreground">
          {body}
        </p>
      </div>
      {action}
    </div>
  );
}

function SkeletonRow() {
  return (
    <div className="flex items-center gap-3 px-3 py-2.5">
      <div className="size-8 shrink-0 animate-pulse rounded-sm bg-muted" />
      <div className="min-w-0 flex-1 space-y-1.5">
        <div className="h-[calc(13px*var(--ui-space-scale,1))] w-1/2 animate-pulse rounded-full bg-muted" />
        <div className="h-[calc(11px*var(--ui-space-scale,1))] w-3/4 animate-pulse rounded-full bg-muted/70" />
      </div>
    </div>
  );
}

const SKELETON_ROW_ESTIMATE_PX = 56;
const MIN_SKELETON_ROWS = 4;
const MAX_SKELETON_ROWS = 24;
const DEFAULT_SKELETON_ROWS = 6;

// Follows the UI font scale, or the list under- or over-fills.
function clampSkeletonCount(height: number, scale: number): number {
  if (!Number.isFinite(height) || height <= 0) return DEFAULT_SKELETON_ROWS;
  const rowHeight = SKELETON_ROW_ESTIMATE_PX * scale;
  return Math.max(
    MIN_SKELETON_ROWS,
    Math.min(MAX_SKELETON_ROWS, Math.ceil(height / rowHeight)),
  );
}

export const SkeletonList = memo(function SkeletonList({ count }: { count?: number }) {
  const ref = useRef<HTMLUListElement>(null);
  const [autoCount, setAutoCount] = useState(count ?? DEFAULT_SKELETON_ROWS);
  const rowCount = count ?? autoCount;
  const scale = useUiSpaceScale();

  useLayoutEffect(() => {
    if (count != null) return;
    const container = ref.current?.parentElement;
    if (!container || typeof window === "undefined") return;

    let frame: number | null = null;
    const update = () => {
      frame = null;
      setAutoCount(clampSkeletonCount(container.clientHeight, scale));
    };
    const schedule = () => {
      if (frame !== null) return;
      frame = window.requestAnimationFrame(update);
    };
    schedule();

    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", schedule);
      return () => {
        if (frame !== null) window.cancelAnimationFrame(frame);
        window.removeEventListener("resize", schedule);
      };
    }

    const observer = new ResizeObserver(schedule);
    observer.observe(container);
    return () => {
      if (frame !== null) window.cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [count, scale]);

  return (
    <ul ref={ref} className="divide-y divide-border" aria-hidden="true">
      {Array.from({ length: rowCount }).map((_, i) => (
        <li key={i}>
          <SkeletonRow />
        </li>
      ))}
    </ul>
  );
});
