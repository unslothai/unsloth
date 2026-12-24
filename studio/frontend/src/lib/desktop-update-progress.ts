// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { parseBackendDownloadProgress } from "@/components/tauri/backend-download-progress";

// Percent at which each part ends, from the timings of real updates.
const BACKEND_START = 2;
const DEPS_START = 5;
const DEPS_END = 38;
const BACKEND_END = 78;
const DOWNLOAD_END = 95;
const INSTALLING = 97;

// Only stages setup.sh and setup.ps1 run in the same order.
const STAGES: readonly [string, number][] = [
  ["node", 3],
  ["transformers", 42],
  ["llama.cpp", 60],
  ["whisper.cpp", 62],
  ["audio.cpp", BACKEND_END],
];
const STAGE_LINE = /^ {2}(\S+) {2,}\S/;
const DEPS_COUNT = /\] +(\d+)\/(\d+) /g;

function reachedBy(line: string): number {
  const stage = STAGE_LINE.exec(line)?.[1];
  if (stage === "deps") {
    const [, step, total] = [...line.matchAll(DEPS_COUNT)].at(-1) ?? [];
    return total
      ? DEPS_START +
          (DEPS_END - DEPS_START) * Math.min(1, Number(step) / Number(total))
      : 0;
  }
  return STAGES.find(([name]) => name === stage)?.[1] ?? 0;
}

export interface BackendProgress {
  reached: number;
  shown: number;
}
export const BACKEND_NOT_STARTED: BackendProgress = {
  reached: BACKEND_START,
  shown: BACKEND_START,
};

// Not read from the log, which drops old lines. Setup can restart itself, so this only moves forward.
export function advanceBackend(
  progress: BackendProgress,
  line: string,
): BackendProgress {
  const reached = Math.max(progress.reached, reachedBy(line));
  const file = parseBackendDownloadProgress(line)?.percent;
  const next = STAGES.find(([, end]) => end > reached)?.[1] ?? BACKEND_END;
  const shown = Math.max(
    progress.shown,
    file == null ? reached : reached + ((next - reached) * file) / 100,
  );
  return { reached, shown };
}

export function desktopUpdatePercent(
  status: string,
  backend: BackendProgress,
  downloaded: number,
): number {
  switch (status) {
    case "updating-backend":
      return Math.round(backend.shown);
    case "downloading":
      return Math.round(
        BACKEND_END + ((DOWNLOAD_END - BACKEND_END) * downloaded) / 100,
      );
    case "installing":
      return INSTALLING;
    default:
      return 0;
  }
}

const COUNT_LINE = /^ {2}\S+ +\[[=-]+\] +(\d+\/\d+) +(.*)$/;
const STAGE_TEXT = /^ {2}(\S+) {2,}(\S.*)$/;

export function readableUpdateLog(logs: readonly string[]): string[] {
  const shown: string[] = [];
  let file: string | null = null;
  for (const line of logs) {
    if (!line.trim()) continue;
    const download = parseBackendDownloadProgress(line);
    const name = download && line.trim().split(": ")[0];
    if (name && name === file) shown.pop();
    file = name;
    shown.push(
      line
        .replace(COUNT_LINE, "$1  $2")
        .replace(STAGE_TEXT, "$1: $2")
        .replace(/^ {10,}/, "")
        .replace(/([0-9a-f]{7})[0-9a-f]{25,}/g, "$1"),
    );
  }
  return shown;
}
