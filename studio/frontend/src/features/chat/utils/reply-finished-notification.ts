// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import {
  notifyNative,
  primeNativeNotificationPermission,
} from "@/lib/native-notifications";
import { useChatPreferencesStore } from "../stores/chat-preferences-store.ts";
import { playReplyChime } from "./approval-chime.ts";

export const REPLY_SETTLE_MS = 3_000;

let sequence = 0;
let pending: ReturnType<typeof setTimeout> | null = null;
// Moves on with each run that starts or ends, so an alert still on its way can tell it is late.
let round = 0;

// Re-enabling sound previews it. Never replay a reply from before the switch changed.
let chimeVersion = 0;
useChatPreferencesStore.subscribe((next, previous) => {
  if (next.chimeWhenReplyFinishes !== previous.chimeWhenReplyFinishes) chimeVersion++;
});

function browserNotificationApi(): typeof Notification | null {
  if (typeof window === "undefined" || !("Notification" in window)) {
    return null;
  }
  return window.Notification;
}

function windowIsInBackground(): boolean {
  if (typeof document === "undefined") {
    return false;
  }
  return (
    document.visibilityState !== "visible" ||
    (typeof document.hasFocus === "function" && !document.hasFocus())
  );
}

export function cancelReplyFinishedNotification(): void {
  round += 1;
  if (pending !== null) {
    clearTimeout(pending);
    pending = null;
  }
}

/** A reply ended: chime if on, and notify if on while in the background, once it settles. */
export function notifyReplyFinished(): void {
  const { chimeWhenReplyFinishes, notifyWhenReplyFinishes } =
    useChatPreferencesStore.getState();
  if (!chimeWhenReplyFinishes && !notifyWhenReplyFinishes) {
    return;
  }
  cancelReplyFinishedNotification();
  // Finished in view: looking away before the timer does not notify. The chime plays either way.
  const notify = notifyWhenReplyFinishes && windowIsInBackground();
  if (!chimeWhenReplyFinishes && !notify) {
    return;
  }
  const finished = round;
  const chime = chimeWhenReplyFinishes ? chimeVersion : null;
  const chimeWanted = () => finished === round && chime === chimeVersion;
  const notificationWanted = () =>
    finished === round &&
    useChatPreferencesStore.getState().notifyWhenReplyFinishes &&
    windowIsInBackground();
  pending = setTimeout(() => {
    pending = null;
    if (chimeWanted()) void playReplyChime(chimeWanted);
    if (notify && notificationWanted()) sendReplyFinished(notificationWanted);
  }, REPLY_SETTLE_MS);
}

function sendReplyFinished(stillWanted: () => boolean): void {
  sequence += 1;
  const title = translate("notifications.replyFinished");
  const body = translate("notifications.replyFinishedBody");
  if (isTauri) {
    notifyNative({
      key: `reply-finished:${sequence}`,
      title,
      body,
      requestPermission: false,
      stillWanted,
    }).catch(() => undefined);
    return;
  }
  const api = browserNotificationApi();
  if (api?.permission !== "granted") {
    return;
  }
  try {
    // No tag: a same-tag replacement alerts only with renotify.
    const notification = new api(title, { body });
    notification.onclick = () => {
      window.focus();
      notification.close();
    };
  } catch {
    // Some browsers need a service worker.
  }
}

// Needs a user gesture.
export async function requestReplyFinishedPermission(): Promise<boolean> {
  if (isTauri) {
    return primeNativeNotificationPermission();
  }
  const api = browserNotificationApi();
  if (!api) {
    return false;
  }
  if (api.permission === "granted") {
    return true;
  }
  if (api.permission === "denied") {
    return false;
  }
  try {
    return (await api.requestPermission()) === "granted";
  } catch {
    return false;
  }
}
