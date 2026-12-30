// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type GgufReviewResponse,
  approveGgufReview,
  ggufReviewScan,
} from "../api/remote-code-api";
import { useRemoteCodeConsentDialogStore } from "../stores/remote-code-consent-dialog-store";

/** Shows what was flagged in a model file. True once the user chose to load it anyway. */
export async function confirmGgufReview(
  review: GgufReviewResponse,
): Promise<boolean> {
  const confirmed = await useRemoteCodeConsentDialogStore
    .getState()
    .requestConsent(ggufReviewScan(review));
  if (!confirmed || !review.approvable) return false;
  await approveGgufReview(review.fingerprint);
  return true;
}

export function ggufReviewOf(detail: unknown): GgufReviewResponse | null {
  const review = detail as Partial<GgufReviewResponse> | null | undefined;
  return (review?.error_kind === "gguf_review_required" ||
    review?.error_kind === "gguf_blocked") &&
    Array.isArray(review.findings)
    ? (review as GgufReviewResponse)
    : null;
}

export function ggufNotLoadedMessage(modelName: string): string {
  return `${modelName} was not loaded because its model file was flagged. Load it again to see why.`;
}
