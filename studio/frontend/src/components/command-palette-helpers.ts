// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pure and React-free so node --test can import them directly.

// eslint-disable-next-line no-restricted-imports -- Type-only leaf import; avoids pulling chat barrel.
import type { PermissionMode } from "@/features/chat/stores/chat-runtime-store";
import type { LoadedModelEntry } from "@/features/loaded-models";
// eslint-disable-next-line no-restricted-imports -- Type-only leaf import; scheduled-tasks barrel is startup-only.
import type { ScheduledTask } from "@/features/scheduled-tasks/api";

/**
 * Permission modes that may be switched directly from the command palette.
 * `"full"` is deliberately excluded so the palette never bypasses the Full Access
 * safety confirmation dialog.
 */
export const PALETTE_PERMISSION_MODES = ["ask", "auto", "off"] as const;

export type DirectPermissionMode = (typeof PALETTE_PERMISSION_MODES)[number];

export function isDirectPermissionMode(
  mode: PermissionMode,
): mode is DirectPermissionMode {
  return (PALETTE_PERMISSION_MODES as readonly string[]).includes(mode);
}

/** Models that can currently be unloaded (excludes models still loading). */
export function ejectableLoadedModels(
  entries: readonly LoadedModelEntry[],
): LoadedModelEntry[] {
  return entries.filter((entry) => !entry.loading);
}

export interface UnloadAllResult {
  attempted: number;
  succeeded: number;
  failed: number;
  errors: string[];
}

export type EjectOutcomeLike = { status: string } | void;

function isEjectFreed(outcome: EjectOutcomeLike): boolean {
  if (!outcome || typeof outcome !== "object") return true;
  return outcome.status === "ejected" || outcome.status === "alreadyFree";
}

/**
 * Unloads every ejectable model concurrently and summarizes the outcome without throwing,
 * so a single runtime error never hides the rest of the freed models.
 */
export async function unloadAllLoadedModels(
  entries: readonly LoadedModelEntry[],
  eject: (entry: LoadedModelEntry) => Promise<EjectOutcomeLike>,
): Promise<UnloadAllResult> {
  const targets = ejectableLoadedModels(entries);
  if (targets.length === 0) {
    return { attempted: 0, succeeded: 0, failed: 0, errors: [] };
  }
  const settled = await Promise.allSettled(targets.map((entry) => eject(entry)));
  let succeeded = 0;
  let failed = 0;
  const errors: string[] = [];
  for (const result of settled) {
    if (result.status === "fulfilled") {
      if (isEjectFreed(result.value)) {
        succeeded += 1;
      } else {
        failed += 1;
        errors.push(
          result.value && typeof result.value === "object"
            ? result.value.status
            : "not_ejected",
        );
      }
    } else {
      failed += 1;
      errors.push(
        result.reason instanceof Error
          ? result.reason.message
          : String(result.reason),
      );
    }
  }
  return { attempted: targets.length, succeeded, failed, errors };
}

export interface LoadedModelSubtitleLabels {
  loading: string;
  stillInMemory: string;
  alsoServing: string;
}

export function loadedModelSubtitle(
  entry: LoadedModelEntry,
  kindLabel: string,
  formatMib: (mib?: number) => string | null,
  labels: LoadedModelSubtitleLabels,
): string {
  const detail = entry.loading
    ? labels.loading
    : entry.inactive
      ? labels.stillInMemory
      : entry.servingCheckpoint
        ? labels.alsoServing
        : entry.detail;
  return [kindLabel, detail, formatMib(entry.residentMib)]
    .filter(Boolean)
    .join(" · ");
}

export function isScheduledTaskActive(task: ScheduledTask): boolean {
  const status = task.lastRun?.status;
  return status === "queued" || status === "running";
}

/** Enabled tasks first, then paused, sorted alphabetically by title for predictable navigation. */
export function sortRunnableScheduledTasks(
  tasks: readonly ScheduledTask[],
): ScheduledTask[] {
  return [...tasks].sort((a, b) => {
    if (a.enabled !== b.enabled) {
      return a.enabled ? -1 : 1;
    }
    return a.title.localeCompare(b.title, undefined, { sensitivity: "base" });
  });
}

export function scheduledTaskKeywords(task: ScheduledTask): string[] {
  const keywords = ["scheduled", "schedule", "task", "run", task.title];
  if (task.model) {
    keywords.push(task.model);
  }
  return keywords;
}
