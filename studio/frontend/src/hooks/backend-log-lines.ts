// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  INITIAL_STARTUP_MESSAGE,
  startupMessageFromLog,
  type StartupMessage,
} from "../components/tauri/startup-messages.ts";

export const BACKEND_LOG_LINE_LIMIT = 500;

export function appendLogLines(kept: readonly string[], lines: readonly string[]): string[] {
  const remaining = BACKEND_LOG_LINE_LIMIT - lines.length;
  if (remaining <= 0) return lines.slice(-BACKEND_LOG_LINE_LIMIT);
  return (kept.length > remaining ? kept.slice(-remaining) : kept).concat(lines);
}

export class BackendLogBuffer {
  private tail: string[] = [];
  private queued: string[] = [];
  private oldest = 0;
  private startup: StartupMessage = INITIAL_STARTUP_MESSAGE;
  private startupLines: string[] = [];

  get kept(): string[] {
    return this.tail;
  }

  push(line: string, startup: boolean): void {
    if (this.queued.length < BACKEND_LOG_LINE_LIMIT) {
      this.queued.push(line);
    } else {
      this.queued[this.oldest] = line;
      this.oldest = (this.oldest + 1) % BACKEND_LOG_LINE_LIMIT;
    }
    // Keep startup transitions even after their log lines leave the ring.
    if (startup) {
      const next = startupMessageFromLog(this.startup, line);
      if (next !== this.startup) this.startupLines.push(line);
      this.startup = next;
    }
  }

  flush(): { kept: string[]; startupLines: string[] } | null {
    if (this.queued.length === 0) return null;
    this.tail = this.snapshot();
    this.queued.length = 0;
    this.oldest = 0;
    const startupLines = this.startupLines;
    this.startupLines = [];
    this.startup = INITIAL_STARTUP_MESSAGE;
    return { kept: this.tail, startupLines };
  }

  replace(kept: string[]): void {
    this.tail = kept;
  }

  snapshot(): string[] {
    if (this.oldest === 0) return appendLogLines(this.tail, this.queued);
    return this.queued.slice(this.oldest).concat(this.queued.slice(0, this.oldest));
  }
}
