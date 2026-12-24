// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { parseBackendDownloadProgress } from "@/components/tauri/backend-download-progress";

// Where each part ends on the one bar, from the timings of real updates: the server part takes
// 20 to 90 seconds, the app itself is a 25 MB download.
const BACKEND_START = 2;
const DEPS_START = 5;
const DEPS_END = 38;
const BACKEND_END = 78;
const DOWNLOAD_END = 95;
const INSTALLING = 97;

/** What `unsloth studio update` prints on finishing a stage, in the order setup.sh and setup.ps1
 *  both run them. Stages one of them runs earlier (python, gpu) would make the bar jump. */
const STAGES: readonly [string, number][] = [
  ["node", 3],
  ["transformers", 42],
  ["llama.cpp", 60],
  ["whisper.cpp", 62],
  ["audio.cpp", BACKEND_END],
];
const STAGE_LINE = /^ {2}(\S+) {2,}\S/;
// install_python_stack.py redraws this in place, so one line can hold several counts.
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

function backendPercent(logs: readonly string[]): number {
  let reached = BACKEND_START;
  let shown = BACKEND_START;
  // Setup can start over with a newer copy of itself, so a repeated stage must not move it back.
  for (const line of logs) {
    reached = Math.max(reached, reachedBy(line));
    const file = parseBackendDownloadProgress(line)?.percent;
    const next = STAGES.find(([, end]) => end > reached)?.[1] ?? BACKEND_END;
    shown = Math.max(
      shown,
      file == null ? reached : reached + ((next - reached) * file) / 100,
    );
  }
  return shown;
}

/** How far the whole update is, 0 to 100. The app restarts before it would read 100. */
export function desktopUpdatePercent(
  status: string,
  logs: readonly string[],
  downloaded: number,
): number {
  switch (status) {
    case "updating-backend":
      return Math.round(backendPercent(logs));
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

/** The installer's output without its terminal layout: drawn bars, columns, and a line per download tick. */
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
