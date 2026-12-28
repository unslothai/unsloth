// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Mirrors backend VIDEO_GENERATION_FAILED_MSG.
const VIDEO_GENERATION_FAILED = "Video generation failed.";

export interface VideoFailureToast {
  title: string;
  errorType: string | null;
  detail: string | null;
}

export function videoFailureToast(error: string | null | undefined): VideoFailureToast | null {
  const msg = error?.trim() || VIDEO_GENERATION_FAILED;
  if (!msg.startsWith(VIDEO_GENERATION_FAILED)) {
    // Only our own: a provider's reason can hold the word too.
    if (msg.toLowerCase().includes("cancelled") && !msg.startsWith("The provider")) return null;
    return { title: msg, errorType: null, detail: null };
  }
  const reason = msg.slice(VIDEO_GENERATION_FAILED.length).trim();
  if (!reason) return { title: VIDEO_GENERATION_FAILED, errorType: null, detail: null };
  const named = /^([A-Za-z_][\w.]*)(?::\s*([\s\S]*))?$/.exec(reason);
  if (named) {
    return { title: VIDEO_GENERATION_FAILED, errorType: named[1], detail: named[2]?.trim() || null };
  }
  return { title: VIDEO_GENERATION_FAILED, errorType: null, detail: reason };
}
