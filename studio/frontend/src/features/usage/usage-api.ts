// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useEffect, useState } from "react";
import type { UsageRange, UsageReport, UsageSearch } from "./usage-report";

const REFRESH_MS = 60_000;
const LOAD_ERROR = "Could not load usage";

function usageQuery(
  range: UsageRange,
  { source = "", provider = "" }: { source?: string; provider?: string },
): string {
  return new URLSearchParams({
    range,
    source,
    provider,
    tz_offset_minutes: String(new Date().getTimezoneOffset()),
    tz: Intl.DateTimeFormat().resolvedOptions().timeZone ?? "",
  }).toString();
}

async function fetchUsage(
  path: string,
  query: string,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await authFetch(`/api/usage${path}?${query}`, { signal });
  if (!response.ok) {
    throw new Error(await readFastApiError(response, LOAD_ERROR));
  }
  return response;
}

export async function exportUsageCsv(
  range: UsageRange,
  search: UsageSearch,
): Promise<string> {
  return (await fetchUsage("/export", usageQuery(range, search))).text();
}

export async function saveModelPrice(
  model: string,
  price: { input: number; output: number; cache_read?: number } | null,
): Promise<void> {
  const response = await authFetch("/api/usage/price", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, price }),
  });
  if (!response.ok) {
    throw new Error(await readFastApiError(response, "Try again."));
  }
}

export function useUsageReport(
  range: UsageRange,
  { source, provider }: UsageSearch,
): {
  report: UsageReport | null;
  error: string | null;
  stale: boolean;
  loading: boolean;
  refresh: () => void;
} {
  const query = usageQuery(range, { source, provider });
  const [loaded, setLoaded] = useState<{
    query: string;
    report: UsageReport;
  } | null>(null);
  const [failed, setFailed] = useState<{ query: string; error: string } | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [asked, setAsked] = useState(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: asked reruns it
  useEffect(() => {
    const controller = new AbortController();
    const load = async (): Promise<void> => {
      if (document.hidden) {
        return;
      }
      setLoading(true);
      try {
        const response = await fetchUsage("", query, controller.signal);
        const report = (await response.json()) as UsageReport;
        if (!controller.signal.aborted) {
          setLoaded({ query, report });
          setFailed(null);
        }
      } catch (cause) {
        if (!controller.signal.aborted) {
          setFailed({
            query,
            error: cause instanceof Error ? cause.message : LOAD_ERROR,
          });
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    };
    const refresh = () => void load();
    refresh();
    const timer = window.setInterval(refresh, REFRESH_MS);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [query, asked]);
  const error = failed?.query === query ? failed.error : null;
  const report =
    loaded && (loaded.query === query || !error) ? loaded.report : null;
  return {
    report,
    error,
    stale: report !== null && loaded?.query !== query,
    loading,
    refresh: () => setAsked((count) => count + 1),
  };
}
