// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TransferSample } from "@/lib/transfer-stats";
import type { InventoryHint } from "../inventory/types";
import type { DownloadJobState } from "./api";
import type { DownloadKind, ResolvedTransport } from "./constants";
import type { TransportConflictInfo } from "./types";

export interface ManagedDownload {
  key: string;
  kind: DownloadKind;
  repoId: string;
  variant: string | null;
  inventoryKind?: Exclude<InventoryHint["kind"], "dataset">;
  state: DownloadJobState;
  downloadedBytes: number;
  measuredTransfer?: boolean;
  // Excludes `.incomplete` bytes.
  completedBytes: number;
  completeOnDisk: boolean;
  expectedBytes: number;
  presentation?: DownloadPresentation;
  fraction: number;
  bytesPerSec: number;
  etaSeconds: number;
  error: string | null;
  startedAt: number;
  completedAt?: number;
  serverGeneration?: number;
  serverAttempt?: number;
  scopedFiles?: string[];
  checkpoint?: boolean;
  transport?: ResolvedTransport;
  cancelTransport?: ResolvedTransport;
  external?: boolean;
  activity?: string;
  details?: string[];
  downloadDir?: string | null;
  updateCachePath?: string;
  retained?: boolean;
  engramPrecision?: string | null;
}

export interface DownloadRequest {
  kind: DownloadKind;
  repoId: string;
  variant: string | null;
  inventoryKind?: Exclude<InventoryHint["kind"], "dataset">;
  expectedBytes: number;
  presentation?: DownloadPresentation;
  scopeId?: string | null;
  files?: string[];
  checkpoint?: boolean;
  callerToast?: CallerToast;
  skipXetNotice?: boolean;
  downloadDir?: string | null;
  updateCachePath?: string;
  /** GGUF: standalone Engram table to fetch; null: the quant's own; undefined: unknown, adoption keeps the job's. */
  engramPrecision?: string | null;
}

export interface DownloadPresentation {
  label: string;
  filename: string;
  expectedBytes: number;
  cachedPlanPrefixBytes?: number;
}

export interface CallerToast {
  title: string;
  description: string;
  noticeOnly?: boolean;
  stillValid?: () => boolean;
}

/** Mirrors backend `_scope_variant`; no GGUF quant starts with "@". */
export function scopedVariant(scopeId: string): string {
  return `@${scopeId}`;
}

export function downloadInventoryHintKind(
  kind: DownloadKind,
  variant: string | null,
  inventoryKind?: Exclude<InventoryHint["kind"], "dataset">,
): InventoryHint["kind"] {
  if (kind === "dataset") return "dataset";
  if (inventoryKind) return inventoryKind;
  return variant && !variant.startsWith("@") ? "gguf" : "model";
}

export function scopedDownloadInventoryKind(
  files: readonly string[] | null | undefined,
): Exclude<InventoryHint["kind"], "dataset"> {
  return files?.some((file) => file.trim().toLowerCase().endsWith(".gguf"))
    ? "gguf"
    : "model";
}

export function downloadRequestInventoryKind(
  request: Pick<
    DownloadRequest,
    "kind" | "variant" | "inventoryKind" | "files"
  >,
): DownloadRequest["inventoryKind"] {
  if (request.inventoryKind) {
    return request.inventoryKind;
  }
  if (
    request.kind !== "model" ||
    !request.variant?.startsWith("@") ||
    !request.files?.length
  ) {
    return undefined;
  }
  return scopedDownloadInventoryKind(request.files);
}

export interface JobListeners {
  onComplete?: (variant: string | null, bytes: number) => unknown;
  onCancelled?: (variant: string | null) => unknown;
  onError?: (variant: string | null) => unknown;
}

export interface ConflictEntry {
  info: TransportConflictInfo;
  pending: DownloadRequest;
}

export interface DownloadManagerState {
  jobs: Record<string, ManagedDownload>;
  conflicts: Record<string, ConflictEntry>;
  completedHintSignature: string;
  completedInventoryHints: InventoryHint[];
}

export interface FloorHold {
  attempt: number;
  remainingBytes: number;
  until: number;
}

export interface JobRuntime {
  kind: DownloadKind;
  repoId: string;
  epoch: number;
  pollTimer: number | null;
  pollStartedAt: number;
  pollingStarted: boolean;
  abort: AbortController | null;
  inFlight: boolean;
  cancelRequested: boolean;
  watchdog: number | null;
  speedSamples: TransferSample[];
  pendingGenerationChange?: boolean;
  floorHold?: FloorHold | null;
  idleSinceMs: number | null;
  lastProgressPollAt: number | null;
  pollFailureStartedAt: number | null;
  visibilityListener: (() => void) | null;
}

export interface ProgressLike {
  progress_scope?: "active_files" | null;
  downloaded_bytes: number;
  completed_bytes?: number;
  complete_on_disk?: boolean;
  expected_bytes: number;
  progress: number;
  cache_path?: string | null;
  target_present?: boolean | null;
  /** False: cache unscanned, contents unknown. */
  cache_measured?: boolean;
}

export type Terminal = "complete" | "cancelled" | "error" | "gone";
