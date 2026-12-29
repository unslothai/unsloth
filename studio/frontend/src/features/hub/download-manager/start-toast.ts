// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

import { DOWNLOAD_KIND, type DownloadKind } from "./constants";

import type { CallerToast } from "./download-manager-types";
import {
  XET_NOTICE_DESCRIPTION_CLASS,
  XET_NOTICE_DURATION_MS,
} from "./xet-progress-notice";

export function startToastId(jobKey: string): string {
  return `download-start:${jobKey}`;
}

// Kind-scoped so a Chat pick cannot erase a dataset notice on /hub.
const liveStartToasts = new Map<
  string,
  { route: string; kind: DownloadKind }
>();

let modelSelectionEpoch = 0;

function downloadKindOfJobKey(jobKey: string): DownloadKind {
  return jobKey.startsWith(`${DOWNLOAD_KIND.DATASET}:`)
    ? DOWNLOAD_KIND.DATASET
    : DOWNLOAD_KIND.MODEL;
}

/** Capture at start: preflight can outlive the route. */
export function currentRoute(): string {
  return typeof window === "undefined" ? "" : window.location.pathname;
}

export function currentStartToastSelectionEpoch(): number {
  return modelSelectionEpoch;
}

export function showStartToast(
  jobKey: string,
  message: { title: string; description: string },
  originRoute: string = currentRoute(),
  originSelectionEpoch: number = currentStartToastSelectionEpoch(),
): void {
  const kind = downloadKindOfJobKey(jobKey);
  if (
    originRoute !== currentRoute() ||
    (kind === DOWNLOAD_KIND.MODEL &&
      originSelectionEpoch !== currentStartToastSelectionEpoch())
  ) {
    return;
  }
  liveStartToasts.set(startToastId(jobKey), { route: originRoute, kind });
  toast.info(message.title, {
    id: startToastId(jobKey),
    description: message.description,
    duration: XET_NOTICE_DURATION_MS,
    classNames: { description: XET_NOTICE_DESCRIPTION_CLASS },
  });
}

export function liveCallerToast(
  message: CallerToast | undefined,
): CallerToast | undefined {
  if (!message) return undefined;
  return (message.stillValid?.() ?? true) ? message : undefined;
}

export function showCallerToast(
  jobKey: string,
  message: CallerToast | undefined,
  originRoute?: string,
  originSelectionEpoch?: number,
): void {
  if (!message || message.noticeOnly) return;
  showStartToast(jobKey, message, originRoute, originSelectionEpoch);
}

export function dismissStartToast(jobKey: string): void {
  const id = startToastId(jobKey);
  liveStartToasts.delete(id);
  toast.dismiss(id);
}

export function dismissStartToasts(): void {
  const here = currentRoute();
  for (const [id, context] of liveStartToasts) {
    if (context.route === here) continue;
    liveStartToasts.delete(id);
    toast.dismiss(id);
  }
}

export function dismissStartToastsForModelSelection(): void {
  modelSelectionEpoch += 1;
  for (const [id, context] of liveStartToasts) {
    if (context.kind !== DOWNLOAD_KIND.MODEL) continue;
    liveStartToasts.delete(id);
    toast.dismiss(id);
  }
}
