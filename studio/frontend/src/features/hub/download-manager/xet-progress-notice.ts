// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DOWNLOAD_KIND,
  type DownloadKind,
  type ResolvedTransport,
  TRANSPORT,
} from "./constants";

// The server holds the cap and count.

export const XET_NOTICE_DURATION_MS = 8000;

// Tall toasts cover Model hub's toolbar.
export const XET_NOTICE_TITLE = "Download is running";
export const XET_NOTICE_DESCRIPTION =
  "Xet sends the file in small pieces, so the bar can sit at 0% and then jump to done. Nothing is stuck.";
export const XET_NOTICE_DESCRIPTION_CLASS = "!text-muted-foreground";
export const RESTART_NOTICE_TITLE = "Restarting this download";
export const RESTART_NOTICE_DESCRIPTION =
  "The earlier partial can't be resumed, so this download is starting over.";
export const RESTART_XET_NOTICE_DESCRIPTION =
  "The partial can't be resumed, so Xet is starting over. The bar may stay at 0% and jump to done.";

function appendCallerDescription(
  description: string,
  callerToast?: { description: string } | null,
): string {
  const extra = callerToast?.description?.trim();
  return extra ? `${description} ${extra}` : description;
}

export function composeNoticeDescription(
  callerToast?: { description: string } | null,
): string {
  return appendCallerDescription(XET_NOTICE_DESCRIPTION, callerToast);
}

export function composeRestartNoticeDescription({
  xet,
  callerToast,
}: {
  xet: boolean;
  callerToast?: { description: string } | null;
}): string {
  return appendCallerDescription(
    xet ? RESTART_XET_NOTICE_DESCRIPTION : RESTART_NOTICE_DESCRIPTION,
    callerToast,
  );
}

export function shouldShowXetNotice(args: {
  kind: DownloadKind;
  transport: ResolvedTransport;
  attached: boolean;
  live: boolean;
}): boolean {
  return (
    args.kind === DOWNLOAD_KIND.MODEL &&
    args.transport === TRANSPORT.XET &&
    !args.attached &&
    args.live
  );
}
