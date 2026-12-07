// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports
import type { PermissionMode } from "@/features/chat/stores/chat-runtime-store";
import type { LoadedModelEntry } from "@/features/loaded-models";
// eslint-disable-next-line no-restricted-imports
import type { ScheduledTask } from "@/features/scheduled-tasks/api";
import { create } from "zustand";

/** Excludes "full" so the palette never bypasses the Full Access confirmation dialog. */
export const PALETTE_PERMISSION_MODES = ["ask", "auto", "off"] as const;

export type DirectPermissionMode = (typeof PALETTE_PERMISSION_MODES)[number];

export function isDirectPermissionMode(
  mode: PermissionMode,
): mode is DirectPermissionMode {
  return (PALETTE_PERMISSION_MODES as readonly string[]).includes(mode);
}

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

/** Module state: the palette unmounts on close while an unload runs on. */
export const usePaletteUnloadStore = create<{ running: boolean }>(() => ({
  running: false,
}));

/** One palette unload at a time: a second stop-chats prompt declines the first. */
export async function runPaletteUnload<T>(
  action: () => Promise<T>,
): Promise<T | undefined> {
  if (usePaletteUnloadStore.getState().running) return undefined;
  usePaletteUnloadStore.setState({ running: true });
  try {
    return await action();
  } finally {
    usePaletteUnloadStore.setState({ running: false });
  }
}

/** Ejects sequentially so stop-chat prompts can't cancel each other. */
export async function unloadAllLoadedModels(
  entries: readonly LoadedModelEntry[],
  eject: (entry: LoadedModelEntry) => Promise<EjectOutcomeLike>,
): Promise<UnloadAllResult> {
  const result = await runPaletteUnload(() => ejectInTurn(entries, eject));
  return result ?? { attempted: 0, succeeded: 0, failed: 0, errors: [] };
}

async function ejectInTurn(
  entries: readonly LoadedModelEntry[],
  eject: (entry: LoadedModelEntry) => Promise<EjectOutcomeLike>,
): Promise<UnloadAllResult> {
  const targets = ejectableLoadedModels(entries);
  let succeeded = 0;
  let failed = 0;
  let declined = 0;
  const errors: string[] = [];
  for (const entry of targets) {
    try {
      const outcome = await eject(entry);
      if (outcome && outcome.status === "declined") {
        declined += 1;
      } else if (isEjectFreed(outcome)) {
        succeeded += 1;
      } else {
        failed += 1;
        errors.push(
          outcome && typeof outcome === "object"
            ? outcome.status
            : "not_ejected",
        );
      }
    } catch (reason) {
      failed += 1;
      errors.push(reason instanceof Error ? reason.message : String(reason));
    }
  }
  return { attempted: targets.length - declined, succeeded, failed, errors };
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

export function scheduledTaskKeywords(
  task: ScheduledTask,
  extraLabels: readonly string[] = [],
): string[] {
  const keywords = ["scheduled", "schedule", "task", "run", task.title];
  if (task.model) {
    keywords.push(task.model);
  }
  for (const label of extraLabels) {
    if (label) {
      keywords.push(label);
    }
  }
  return keywords;
}

/** Wall-clock deadline so 120-240 Hz displays don't expire before the 180 ms exit animation. */
export function scheduleAfterModalClose(
  action: () => void,
  isModalStillOpen: () => boolean,
  scheduleFrame: (cb: () => void) => void = (cb) => {
    requestAnimationFrame(cb);
  },
  maxWaitMs = 500,
  now: () => number = () => Date.now(),
): void {
  const deadline = now() + maxWaitMs;
  const step = () => {
    if (!isModalStillOpen() || now() >= deadline) {
      action();
      return;
    }
    scheduleFrame(step);
  };
  scheduleFrame(step);
}

/** Retries across animation frames because lazy routes (e.g. ChatPageSlot) register shortcuts after navigation. */
export function retryShortcutUntilHandled(
  attempt: () => boolean,
  shouldContinue: () => boolean = () => true,
  scheduleFrame: (cb: () => void) => void = (cb) => {
    requestAnimationFrame(cb);
  },
  maxWaitMs = 3000,
  now: () => number = () => Date.now(),
): void {
  const deadline = now() + maxWaitMs;
  const step = () => {
    if (!shouldContinue()) return;
    if (attempt() || now() >= deadline) return;
    scheduleFrame(step);
  };
  step();
}
