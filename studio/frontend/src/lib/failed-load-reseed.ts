// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ReseedAction = "record" | "auto" | "none";

export function reseedAction(
  status: { loaded?: boolean | null } | null | undefined,
  hasRecord: boolean,
  afterFailedLoad: boolean,
): ReseedAction {
  if (status?.loaded) return hasRecord ? "record" : "none";
  if (afterFailedLoad && status) return "auto";
  return "none";
}
