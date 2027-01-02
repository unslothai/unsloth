// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The opt-in alerts for a tool call or browser agent question left on Allow / Deny.
// approval-waiting.ts loads this module once a call settles and one of them is on.

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { notifyNative } from "@/lib/native-notifications";
import { useChatPreferencesStore } from "../stores/chat-preferences-store.ts";
import { playApprovalChime } from "./approval-chime.ts";

let sequence = 0;

function sendApprovalNotification(stillWanted: () => boolean): void {
  sequence += 1;
  const title = translate("notifications.approvalNeeded");
  const body = translate("notifications.approvalNeededBody");
  if (isTauri) {
    notifyNative({
      key: `approval-needed:${sequence}`,
      title,
      body,
      requestPermission: false,
      stillWanted,
    }).catch(() => undefined);
    return;
  }
  if (
    typeof window === "undefined" ||
    !("Notification" in window) ||
    window.Notification.permission !== "granted"
  ) {
    return;
  }
  try {
    // No tag: a same-tag replacement alerts only with renotify, so a later request would be silent.
    const notification = new window.Notification(title, { body });
    notification.onclick = () => {
      window.focus();
      notification.close();
    };
  } catch {
    // Some browsers only allow notifications from a service worker.
  }
}

/** One or more calls just settled: chime if on, and notify if on while in the background. */
export function alertApprovalNeeded(
  stillWaiting: () => boolean,
  inBackground: () => boolean,
): void {
  const preferences = useChatPreferencesStore.getState;
  // Asked again once the audio is awake or the notification can go out: a switch may be off by then.
  const chimeWanted = () => stillWaiting() && preferences().chimeWhenApprovalNeeded;
  const notificationWanted = () =>
    stillWaiting() && preferences().notifyWhenApprovalNeeded && inBackground();
  if (chimeWanted()) void playApprovalChime(chimeWanted);
  if (notificationWanted()) sendApprovalNotification(notificationWanted);
}
