// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { create } from "zustand";
import { useChatPreferencesStore } from "../stores/chat-preferences-store.ts";

// "Always allow" parks briefly too; only longer parks wait on the user.
export const APPROVAL_SETTLE_MS = 1_500;

type PendingConfirmations = Readonly<Record<string, { threadId: string }>>;

/** Who asks: chat tool cards, or the browser agent's bar (browser/agent/agent-store.ts). */
export type ApprovalSource = "tools" | "browser";

type ConfirmationSource = {
  getState: () => { toolConfirmations: PendingConfirmations };
  subscribe: (
    listener: (
      state: { toolConfirmations: PendingConfirmations },
      previous: { toolConfirmations: PendingConfirmations },
    ) => void,
  ) => () => void;
};

const NONE: ReadonlySet<string> = new Set();

export const useApprovalWaitingStore = create<{
  threadIds: ReadonlySet<string>;
}>(() => ({ threadIds: NONE }));

// Keyed `${source}:${id}`, so each source's sync only drops its own calls.
const parked = new Map<
  string,
  { source: ApprovalSource; threadId: string; since: number }
>();
const settled = new Set<string>();
let timer: ReturnType<typeof setTimeout> | null = null;
let attentionRequested = false;

// Desktop: a browser page in its own webview takes the focus from this document while the window
// keeps it. Tauri reports no window focus loss for that, on Windows either, where it tracks which
// of the window's webviews has the focus (tauri-runtime-wry, add_focus_change_listeners).
let desktopWindowFocused = false;

if (isTauri && typeof document !== "undefined") {
  void import("@tauri-apps/api/window")
    .then(({ getCurrentWindow }) => {
      desktopWindowFocused = document.hasFocus();
      return getCurrentWindow().onFocusChanged(({ payload }) => {
        desktopWindowFocused = payload;
      });
    })
    .catch(() => undefined);
}

function windowIsInBackground(): boolean {
  if (typeof document === "undefined") return false;
  if (document.visibilityState !== "visible") return true;
  return (
    typeof document.hasFocus === "function" &&
    !document.hasFocus() &&
    !desktopWindowFocused
  );
}

function setWindowAttention(on: boolean): void {
  if (!isTauri) return;
  void import("@tauri-apps/api/window")
    .then(({ getCurrentWindow, UserAttentionType }) =>
      getCurrentWindow().requestUserAttention(
        on ? UserAttentionType.Informational : null,
      ),
    )
    .catch(() => undefined);
}

function publish(now: number): void {
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  const threadIds = new Set<string>();
  const newlySettled: string[] = [];
  let nextDue = Number.POSITIVE_INFINITY;
  for (const [key, { threadId, since }] of parked) {
    const due = since + APPROVAL_SETTLE_MS;
    if (due > now) {
      nextDue = Math.min(nextDue, due);
      continue;
    }
    if (!settled.has(key)) {
      settled.add(key);
      newlySettled.push(key);
    }
    // No saved chat yet: still ask for attention.
    if (threadId) threadIds.add(threadId);
  }
  if (nextDue !== Number.POSITIVE_INFINITY) {
    timer = setTimeout(() => {
      timer = null;
      publish(Date.now());
    }, nextDue - now);
  }

  const previous = useApprovalWaitingStore.getState().threadIds;
  if (
    previous.size !== threadIds.size ||
    [...threadIds].some((id) => !previous.has(id))
  ) {
    useApprovalWaitingStore.setState({
      threadIds: threadIds.size > 0 ? threadIds : NONE,
    });
  }

  if (newlySettled.length > 0) alertApprovalNeeded(newlySettled);
  if (newlySettled.length > 0 && windowIsInBackground()) {
    attentionRequested = true;
    setWindowAttention(true);
  } else if (settled.size === 0 && attentionRequested) {
    attentionRequested = false;
    setWindowAttention(false);
  }
}

// Turning an alert off cancels pending deliveries, even if it is switched back
// on before the module loads, the audio wakes, or the native send completes.
let chimeVersion = 0;
let notificationVersion = 0;
useChatPreferencesStore.subscribe((next, previous) => {
  if (next.chimeWhenApprovalNeeded !== previous.chimeWhenApprovalNeeded) chimeVersion++;
  if (next.notifyWhenApprovalNeeded !== previous.notifyWhenApprovalNeeded) notificationVersion++;
});

// The chime and the system notification are opt in (Settings > Chat). Their module, with its
// strings, loads only once one is on and a call settles.
function alertApprovalNeeded(keys: readonly string[]): void {
  const { chimeWhenApprovalNeeded, notifyWhenApprovalNeeded } =
    useChatPreferencesStore.getState();
  const chime = chimeWhenApprovalNeeded ? chimeVersion : null;
  const notify = notifyWhenApprovalNeeded && windowIsInBackground() ? notificationVersion : null;
  if (chime === null && notify === null) return;
  const stillWaiting = () => keys.some((key) => settled.has(key));
  void import("./approval-alert.ts")
    .then((alert) => {
      alert.alertApprovalNeeded(
        () => chime === chimeVersion && stillWaiting(),
        () => notify === notificationVersion && stillWaiting() && windowIsInBackground(),
      );
    })
    .catch(() => undefined);
}

export function syncApprovalWaiting(
  confirmations: PendingConfirmations,
  now: number = Date.now(),
  source: ApprovalSource = "tools",
): void {
  const prefix = `${source}:`;
  for (const [key, entry] of parked) {
    if (
      entry.source === source &&
      !Object.prototype.hasOwnProperty.call(
        confirmations,
        key.slice(prefix.length),
      )
    ) {
      parked.delete(key);
      settled.delete(key);
    }
  }
  for (const [id, { threadId }] of Object.entries(confirmations)) {
    const key = prefix + id;
    const known = parked.get(key);
    // An adopted first turn gains its chat but keeps its park time.
    if (known) known.threadId = threadId;
    else parked.set(key, { source, threadId, since: now });
  }
  publish(now);
}

export function watchApprovalWaiting(source: ConfirmationSource): () => void {
  syncApprovalWaiting(source.getState().toolConfirmations);
  const unsubscribe = source.subscribe((state, previous) => {
    if (state.toolConfirmations !== previous.toolConfirmations) {
      syncApprovalWaiting(state.toolConfirmations);
    }
  });
  return () => {
    unsubscribe();
    syncApprovalWaiting({});
  };
}
