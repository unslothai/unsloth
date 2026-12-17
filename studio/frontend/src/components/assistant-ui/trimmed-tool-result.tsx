// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import type {
  ToolCallMessagePartComponent,
  ToolCallMessagePartProps,
} from "@assistant-ui/react";
import { useAuiState } from "@assistant-ui/react";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useSyncExternalStore,
} from "react";
import { getChatToolResult } from "@/features/chat";
import { useLocale, useT } from "@/i18n";
import { Spinner } from "@/components/ui/spinner";
import {
  fullToolResult,
  loadFullToolResult,
  retainFullToolResult,
  subscribeFullToolResults,
  trimmedToolResultOf,
} from "./trimmed-tool-result-store";

type TrimmedResultState = {
  key: string;
  size: number;
  status: "idle" | "loading" | "failed" | "loaded";
  load: () => void;
};

const TrimmedResultContext = createContext<TrimmedResultState | null>(null);

/** Decimal units, as file managers show sizes. */
function formatSize(bytes: number, locale: string): string {
  const units = ["byte", "kilobyte", "megabyte", "gigabyte"] as const;
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit++;
  }
  return new Intl.NumberFormat(locale, {
    style: "unit",
    unit: units[unit],
    unitDisplay: "short",
    maximumFractionDigits: value < 10 && unit > 0 ? 1 : 0,
  }).format(value);
}

/** Where a card's full result loads early: near the viewport, so images beside the card show. */
const MEDIA_MARGIN = "600px 0px";

function useNearViewport(
  ref: { current: Element | null },
  enabled: boolean,
  onNear: () => void,
  rootMargin = "0px",
): void {
  useEffect(() => {
    const node = ref.current;
    if (!enabled || !node || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          observer.disconnect();
          onNear();
        }
      },
      { rootMargin },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref, enabled, onNear, rootMargin]);
}

const noSubscription = () => () => {};

/**
 * A tool card. When the display view sent its result as a preview, the card shows the preview
 * with a notice, and the full result once the card opens (or, for images and widgets shown beside
 * a collapsed card, once it comes near). The tree keeps one shape either way, so a result that
 * loads never remounts an open card.
 */
export function ToolPartWithFullResult({
  Component,
  props,
}: {
  Component: ToolCallMessagePartComponent;
  props: ToolCallMessagePartProps;
}) {
  const trimmed = trimmedToolResultOf(props);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const messageId = useAuiState(({ message }) => message.id);
  const key = `${threadId ?? ""}\u0000${messageId}\u0000${props.toolCallId}`;
  const entry = useSyncExternalStore(
    trimmed ? subscribeFullToolResults : noSubscription,
    () => (trimmed ? fullToolResult(key) : undefined),
    () => undefined,
  );
  const size = trimmed?.size ?? 0;
  const toolCallId = props.toolCallId;
  const load = useCallback(() => {
    if (!threadId) return;
    loadFullToolResult(key, size, () => getChatToolResult(threadId, messageId, toolCallId));
  }, [key, size, threadId, messageId, toolCallId]);
  const sentinel = useRef<HTMLDivElement>(null);
  const media = Boolean(trimmed?.media) && entry === undefined;
  useNearViewport(sentinel, media, load, MEDIA_MARGIN);
  const status = entry?.status ?? "idle";
  const value = useMemo<TrimmedResultState | null>(
    () => (trimmed ? { key, size, status, load } : null),
    [trimmed, key, size, status, load],
  );
  const shown =
    entry?.status === "loaded"
      ? { ...props, result: entry.result, resultTrimmed: undefined }
      : props;
  return (
    <TrimmedResultContext.Provider value={value}>
      <Component {...shown} />
      {media ? <div ref={sentinel} aria-hidden="true" /> : null}
    </TrimmedResultContext.Provider>
  );
}

/**
 * Inside an open card: says the result is a preview and loads the rest when it shows; keeps a
 * loaded result while the card stays open.
 */
export function TrimmedToolResultNotice() {
  const state = useContext(TrimmedResultContext);
  const t = useT();
  const locale = useLocale();
  const ref = useRef<HTMLDivElement>(null);
  const idle = state?.status === "idle";
  const load = state?.load;
  const key = state?.key;
  const onNear = useCallback(() => load?.(), [load]);
  useNearViewport(ref, idle, onNear);
  useEffect(() => (key ? retainFullToolResult(key) : undefined), [key]);
  if (!state || state.status === "loaded") return null;
  const size = formatSize(state.size, locale);
  return (
    <div
      ref={ref}
      data-tool-result-trimmed={state.status}
      role="status"
      className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground"
    >
      {state.status === "loading" ? (
        <>
          <Spinner className="size-3" />
          <span>{t("chatExtras.toolResult.loading", { size })}</span>
        </>
      ) : (
        <>
          <span>
            {t(
              state.status === "failed"
                ? "chatExtras.toolResult.failed"
                : "chatExtras.toolResult.preview",
              { size },
            )}
          </span>
          <button
            type="button"
            onClick={state.load}
            className="rounded-full px-1.5 py-0.5 font-medium text-foreground underline-offset-2 transition-colors hover:bg-muted"
          >
            {t(
              state.status === "failed"
                ? "chatExtras.toolResult.retry"
                : "chatExtras.toolResult.load",
            )}
          </button>
        </>
      )}
    </div>
  );
}
