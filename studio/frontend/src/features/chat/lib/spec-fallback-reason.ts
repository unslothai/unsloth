// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "../types/api";

type SpecFallbackStatus = Pick<
  InferenceStatusResponse,
  | "spec_fallback_reason"
  | "spec_drafter_kind"
  | "spec_dspark_sidecar_absent"
  | "spec_dflash_sidecar_absent"
>;

/** A drafter the repo does not publish is not a download that failed, so it gets its own reason. */
export function shownSpecFallbackReason(
  status: SpecFallbackStatus,
): string | null {
  const reason = status.spec_fallback_reason ?? null;
  if (reason !== "drafter_not_found") return reason;
  const absent =
    status.spec_drafter_kind === "dspark"
      ? status.spec_dspark_sidecar_absent
      : status.spec_drafter_kind === "dflash"
        ? status.spec_dflash_sidecar_absent
        : false;
  return absent === true ? "drafter_not_published" : reason;
}
