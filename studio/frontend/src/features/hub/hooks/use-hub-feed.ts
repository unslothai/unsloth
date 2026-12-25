// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useState } from "react";
import { useHfEndpoint } from "@/lib/hf-endpoint";
import { type ChannelId, findChannel } from "../lib/channels";
import {
  feedIdentity,
  isChannelEntryFresh,
  useHubFeedStore,
} from "../stores/hub-feed-store";
import {
  type HfModelResult,
  fetchChannelFirstPage,
} from "./use-hub-model-search";

const FEED_CHANNEL: ChannelId = "unsloth-trending";
// The cache cap: room for rows this host cannot run.
const FEED_PAGE_SIZE = 24;
const MAX_RETRIES = 5;
const BACKOFF_BASE_MS = 800;
const BACKOFF_CAP_MS = 15_000;
const NO_RESULTS: HfModelResult[] = [];

function backoffDelay(attempt: number): number {
  const base = Math.min(BACKOFF_CAP_MS, BACKOFF_BASE_MS * 2 ** attempt);
  return Math.round(base * (0.5 + Math.random() * 0.5));
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

function withoutGgufTag(
  tags: readonly string[] | undefined,
): string[] | undefined {
  const kept = tags?.filter((tag) => tag !== "gguf");
  return kept?.length ? kept : undefined;
}

/** The Hub feed's trending models: the cached page at once, refreshed when it is no longer fresh. */
export function useHubFeed(opts: {
  accessToken: string | undefined;
  online: boolean;
  enabled: boolean;
  deviceType: string | null;
}): { results: HfModelResult[]; isLoading: boolean } {
  const { accessToken, online, enabled, deviceType } = opts;
  const hfEndpoint = useHfEndpoint();
  const tokenFingerprint = useMemo(
    () => feedIdentity(hfEndpoint, accessToken),
    [hfEndpoint, accessToken],
  );
  const results = useHubFeedStore(
    (s) => s.channels[FEED_CHANNEL]?.results ?? NO_RESULTS,
  );
  const [firstLoad, setFirstLoad] = useState(false);

  useEffect(() => {
    if (!enabled) return;
    const store = useHubFeedStore.getState();
    if (store.tokenFingerprint !== tokenFingerprint) {
      store.clearForToken(tokenFingerprint);
    }
    if (!online) return;
    const cached = useHubFeedStore.getState().channels[FEED_CHANNEL];
    if (isChannelEntryFresh(cached, FEED_CHANNEL, tokenFingerprint)) return;
    const preset = findChannel(FEED_CHANNEL);
    if (!preset) return;

    // Going offline, a new token or leaving the feed ends the run through this controller.
    const controller = new AbortController();
    let retry: ReturnType<typeof setTimeout> | undefined;

    const attemptFetch = async (attempt: number): Promise<void> => {
      if (controller.signal.aborted) return;
      if (attempt === 0) setFirstLoad(!cached?.results.length);
      try {
        const page = await fetchChannelFirstPage({
          channel: {
            owner: preset.owner,
            tags: withoutGgufTag(preset.tags),
            query: preset.query,
            idSuffix: preset.idSuffix,
          },
          sortBy: preset.sort,
          sortDirection: "desc",
          accessToken,
          signal: controller.signal,
          pageSize: FEED_PAGE_SIZE,
          deviceType,
          keepUnsupportedTags: true,
        });
        if (controller.signal.aborted) return;
        if (page.results.length > 0) {
          store.setChannelEntry(FEED_CHANNEL, page.results, tokenFingerprint);
        }
        setFirstLoad(false);
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return;
        if (attempt >= MAX_RETRIES) {
          setFirstLoad(false);
          return;
        }
        retry = setTimeout(
          () => void attemptFetch(attempt + 1),
          backoffDelay(attempt),
        );
      }
    };

    queueMicrotask(() => void attemptFetch(0));
    return () => {
      controller.abort();
      clearTimeout(retry);
    };
  }, [enabled, online, tokenFingerprint, accessToken, deviceType]);

  return { results, isLoading: firstLoad && results.length === 0 };
}
