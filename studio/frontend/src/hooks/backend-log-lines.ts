// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The desktop startup screen and copied diagnostics keep this many backend and installer lines. */
export const BACKEND_LOG_LINE_LIMIT = 500;

/** The kept tail after `lines` arrive, oldest first. */
export function appendLogLines(kept: readonly string[], lines: readonly string[]): string[] {
  return [...kept, ...lines].slice(-BACKEND_LOG_LINE_LIMIT);
}

/**
 * Backend and installer lines, queued until the next flush. `kept` moves on the flush itself, not
 * when React commits it, so a diagnostics copy in between still sees every line.
 */
export class BackendLogBuffer {
  private tail: string[] = [];
  private queued: { line: string; startup: boolean }[] = [];

  get kept(): string[] {
    return this.tail;
  }

  push(line: string, startup: boolean): void {
    this.queued.push({ line, startup });
  }

  /** Moves the queue into the kept tail; null when nothing was queued. */
  flush(): { kept: string[]; startupLines: string[] } | null {
    if (this.queued.length === 0) return null;
    const queued = this.queued;
    this.queued = [];
    this.tail = appendLogLines(this.tail, queued.map((entry) => entry.line));
    return {
      kept: this.tail,
      startupLines: queued.filter((entry) => entry.startup).map((entry) => entry.line),
    };
  }

  replace(kept: string[]): void {
    this.tail = kept;
  }

  /** Every line received so far, queued ones included. */
  snapshot(): string[] {
    return appendLogLines(this.tail, this.queued.map((entry) => entry.line));
  }
}
