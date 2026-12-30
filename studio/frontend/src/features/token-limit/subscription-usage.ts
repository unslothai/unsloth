// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT, getAuthSessionEpoch } from "@/features/auth";
import {
  type CodexUsageWindow,
  fetchCodexUsage,
} from "@/features/chat/api/providers-api";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { subscribeResidentStatusRefresh } from "@/features/hub/lib/resident-status-refresh";
import type { Locale, useT } from "@/i18n";
import { useEffect, useMemo } from "react";
import { create } from "zustand";

const POLL_MS = 120_000;
const FRESH_MS = 30_000;

export type SubscriptionUsage = {
  id: string;
  name: string;
  windows: CodexUsageWindow[];
};

const useStore = create<{
  windows: Record<string, CodexUsageWindow[]>;
  settled: Record<string, true>;
}>(() => ({ windows: {}, settled: {} }));
const readAt = new Map<string, number>();

window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
  readAt.clear();
  useStore.setState({ windows: {}, settled: {} });
});

export async function refreshSubscriptionUsage(
  ids: readonly string[],
  maxAge = 0,
): Promise<void> {
  const session = getAuthSessionEpoch();
  await Promise.all(
    ids.map(async (id) => {
      const started = Date.now();
      if (started - (readAt.get(id) ?? 0) < maxAge) return;
      readAt.set(id, started);
      const windows = await fetchCodexUsage(id).catch(() => null);
      if (getAuthSessionEpoch() !== session) return;
      if (readAt.get(id) !== started) return;
      useStore.setState((state) => ({
        settled: { ...state.settled, [id]: true },
        ...(windows && { windows: { ...state.windows, [id]: windows } }),
      }));
    }),
  );
}

export function watchSubscriptionUsage(ids: readonly string[]): () => void {
  if (ids.length === 0) return () => {};
  const refresh = () => void refreshSubscriptionUsage(ids, FRESH_MS);
  const unsubscribe = subscribeResidentStatusRefresh(refresh);
  const poll = window.setInterval(() => {
    if (!document.hidden) refresh();
  }, POLL_MS);
  refresh();
  return () => {
    unsubscribe();
    window.clearInterval(poll);
  };
}

export function useSubscriptionUsage(): SubscriptionUsage[] {
  const connected = useExternalProvidersStore((state) =>
    JSON.stringify(
      state.providers
        .filter(
          (provider) =>
            provider.providerType === "openai_codex" &&
            provider.authStatus === "connected",
        )
        .map(({ id, name }) => [id, name]),
    ),
  );
  const windows = useStore((state) => state.windows);
  return useMemo(
    () =>
      (JSON.parse(connected) as [string, string][]).map(([id, name]) => ({
        id,
        name,
        windows: windows[id] ?? [],
      })),
    [connected, windows],
  );
}

export function useSubscriptionsSettled(usage: SubscriptionUsage[]): boolean {
  const settled = useStore((state) => state.settled);
  return usage.every(({ id }) => settled[id]);
}

export function useWatchSubscriptionUsage(usage: SubscriptionUsage[]): void {
  const ids = usage.map(({ id }) => id).join();
  useEffect(
    () => watchSubscriptionUsage(ids ? ids.split(",") : []),
    [ids],
  );
}

export function currentWindows(
  usage: readonly SubscriptionUsage[],
  now = Date.now(),
): SubscriptionUsage[] {
  return usage
    .map((each) => ({
      ...each,
      windows: each.windows.filter(
        ({ reset_at }) => reset_at === null || reset_at * 1000 > now,
      ),
    }))
    .filter(({ windows }) => windows.length > 0);
}

export function windowLabel(
  { seconds }: Pick<CodexUsageWindow, "seconds">,
  t: ReturnType<typeof useT>,
  locale: Locale,
): string {
  if (!seconds) return t("tokenLimit.title");
  if (seconds === 604_800) return t("scheduledTasks.form.weekly");
  const [unit, size] =
    seconds % 86_400 === 0
      ? (["day", 86_400] as const)
      : seconds % 3_600 === 0
        ? (["hour", 3_600] as const)
        : (["minute", 60] as const);
  return new Intl.NumberFormat(locale, {
    style: "unit",
    unit,
    unitDisplay: "long",
  }).format(Math.ceil(seconds / size));
}

export const windowPercent = ({ used_percent }: CodexUsageWindow): number =>
  Math.min(100, Math.floor(used_percent));
