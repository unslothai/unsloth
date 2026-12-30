// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useEffect, useState } from "react";
import type { UsageRange, UsageReport } from "./usage-report";

const REFRESH_MS = 30_000;

async function fetchUsage(
  path: string,
  range: UsageRange,
  signal?: AbortSignal,
): Promise<Response> {
  const query = new URLSearchParams({
    range,
    tz_offset_minutes: String(new Date().getTimezoneOffset()),
    tz: Intl.DateTimeFormat().resolvedOptions().timeZone ?? "",
  });
  const response = await authFetch(`/api/usage${path}?${query}`, { signal });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not load token usage"),
    );
  }
  return response;
}

export async function exportUsageCsv(range: UsageRange): Promise<string> {
  return (await fetchUsage("/export", range)).text();
}

/** Keeps the last report on screen while the next one loads. */
export function useUsageReport(range: UsageRange): {
  report: UsageReport | null;
  error: string | null;
} {
  const [report, setReport] = useState<UsageReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    const load = async (): Promise<void> => {
      if (document.hidden) {
        return;
      }
      try {
        const response = await fetchUsage("", range, controller.signal);
        const next = (await response.json()) as UsageReport;
        if (!controller.signal.aborted) {
          setReport(next);
          setError(null);
        }
      } catch (cause) {
        if (!controller.signal.aborted) {
          // Another range's numbers must not stand in for this one's.
          setReport((last) => (last?.range === range ? last : null));
          setError(
            cause instanceof Error
              ? cause.message
              : "Could not load token usage",
          );
        }
      }
    };
    const onVisibility = () => void load();
    void load();
    const timer = window.setInterval(onVisibility, REFRESH_MS);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [range]);
  return { report, error };
}
