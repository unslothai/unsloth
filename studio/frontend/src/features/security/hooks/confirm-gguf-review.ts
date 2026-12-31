// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type GgufReviewResponse,
  approveGgufReview,
  ggufReviewScan,
} from "../api/remote-code-api";
import { useRemoteCodeConsentDialogStore } from "../stores/remote-code-consent-dialog-store";

export async function confirmGgufReview(
  review: GgufReviewResponse,
  request?: typeof import("@/features/auth").authFetch,
): Promise<boolean> {
  const confirmed = await useRemoteCodeConsentDialogStore
    .getState()
    .requestConsent(ggufReviewScan(review));
  if (!confirmed || !review.approvable) return false;
  await approveGgufReview(review.fingerprint, request);
  return true;
}

export function ggufNotLoadedMessage(modelName: string): string {
  return `${modelName} was not loaded because its model file was flagged. Load it again to see why.`;
}
