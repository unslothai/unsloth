// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DownloadRequest,
  ManagedDownload,
} from "./download-manager-types";
import { isTrainingDownloadVariant } from "./training-downloads";

type RetrySubject = Pick<
  ManagedDownload,
  | "kind"
  | "repoId"
  | "variant"
  | "expectedBytes"
  | "inventoryKind"
  | "presentation"
  | "scopedFiles"
  | "checkpoint"
  | "downloadDir"
  | "updateCachePath"
  | "external"
  | "state"
  | "engramPrecision"
>;

export function isRetryableDownload(job: RetrySubject): boolean {
  if (job.external || isTrainingDownloadVariant(job.variant)) return false;
  return !job.variant?.startsWith("@") || (job.scopedFiles?.length ?? 0) > 0;
}

export function isRetryableModelVariant(job: RetrySubject): boolean {
  return (
    job.kind === "model" &&
    !!job.variant &&
    !job.variant.startsWith("@") &&
    isRetryableDownload(job)
  );
}

/** Scoped variants go as scope_id. */
export function retryRequestFor(job: RetrySubject): DownloadRequest {
  const scopeId = job.variant?.startsWith("@") ? job.variant.slice(1) : null;
  return {
    kind: job.kind,
    repoId: job.repoId,
    variant: job.variant,
    expectedBytes: job.expectedBytes,
    ...(scopeId ? { scopeId } : {}),
    ...(job.inventoryKind ? { inventoryKind: job.inventoryKind } : {}),
    ...(job.presentation ? { presentation: job.presentation } : {}),
    ...(job.scopedFiles ? { files: job.scopedFiles } : {}),
    ...(job.checkpoint !== undefined ? { checkpoint: job.checkpoint } : {}),
    ...(job.engramPrecision ? { engramPrecision: job.engramPrecision } : {}),
    ...(job.updateCachePath ? { updateCachePath: job.updateCachePath } : {}),
    // Only a cancel pins its folder.
    ...(job.state === "cancelled" && job.downloadDir !== undefined
      ? { downloadDir: job.downloadDir }
      : {}),
  };
}
