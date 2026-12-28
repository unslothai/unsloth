// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";

import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "@/features/auth";
import { useIsMobile } from "@/hooks/use-mobile";
import { browserAccountKey } from "@/lib/account-transition";

const DISMISSED_PREFIX = "unsloth_side_panel_intro_dismissed:";

function dismissedKey(): string {
  return DISMISSED_PREFIX + browserAccountKey();
}

const listeners = new Set<() => void>();

export function sidePanelIntroDismissed(): boolean {
  try {
    return localStorage.getItem(dismissedKey()) === "true";
  } catch {
    return true;
  }
}

export function dismissSidePanelIntro(): void {
  try {
    localStorage.setItem(dismissedKey(), "true");
  } catch {
    // storage unavailable
  }
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key.startsWith(DISMISSED_PREFIX)) {
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(AUTH_SESSION_STORED_EVENT, listener);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(AUTH_SESSION_STORED_EVENT, listener);
    window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, listener);
  };
}

export const useSidePanelIntroDismissed = () =>
  useSyncExternalStore(subscribe, sidePanelIntroDismissed, () => true);

export function useSidePanelIntroDone(): boolean {
  const dismissed = useSidePanelIntroDismissed();
  const isMobile = useIsMobile();
  return dismissed || isMobile;
}
