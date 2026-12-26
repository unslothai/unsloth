// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type PageStatus = { requests?: number; quietMs?: number } | null;

export type PageWait = {
  maxMs: number;
  changingMaxMs: number;
  quietMs: number;
  idleQuietMs?: number;
  now: () => number;
  sleep: (ms: number) => Promise<unknown>;
  status: () => Promise<PageStatus>;
  moved: () => boolean;
  aborted?: () => boolean;
};

const POLL_MS = 120;

export async function waitForPage(wait: PageWait): Promise<"settled" | "loading" | "moved"> {
  const started = wait.now();
  // DOM work follows a request, so timers count from when it closes.
  let free: number | null = null;
  let opened = false;
  let counted = true;
  while (!wait.aborted?.()) {
    if (wait.moved()) return "moved";
    const status = await wait.status();
    if (!status) return "settled";
    const loading = (status.requests ?? 0) > 0;
    const now = wait.now();
    const waited = now - started;
    if (loading) opened = true;
    if (status.requests === undefined) counted = false;
    free = loading ? null : (free ?? (opened ? now : started));
    const quiet = opened && free !== null ? Math.min(status.quietMs ?? 0, now - free) : (status.quietMs ?? 0);
    const needed = opened || !counted ? wait.quietMs : Math.min(wait.quietMs, wait.idleQuietMs ?? wait.quietMs);
    if (free !== null && (quiet >= needed || now - free >= wait.changingMaxMs)) return "settled";
    if (waited >= wait.maxMs) return loading ? "loading" : "settled";
    await wait.sleep(POLL_MS);
  }
  return "settled";
}
