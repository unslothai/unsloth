// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session";
import { useSyncExternalStore } from "react";

// Skills last mentioned, picked or created here, newest first; the catalog carries no times.
const STORAGE_KEY = "unsloth_recent_skills";
const MAX_RECENT = 20;
const EMPTY: readonly string[] = [];

let recent: readonly string[] = read();
const listeners = new Set<() => void>();

function read(): readonly string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? saved.filter((name): name is string => typeof name === "string") : EMPTY;
  } catch {
    return EMPTY;
  }
}

function write(next: readonly string[]): void {
  recent = next;
  try {
    if (next.length) localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Storage full or blocked: the order still holds for this session.
  }
  for (const listener of listeners) listener();
}

export function noteRecentSkills(names: readonly string[]): void {
  if (names.length === 0) return;
  const fresh = [...new Set(names)];
  write([...fresh, ...recent.filter((name) => !fresh.includes(name))].slice(0, MAX_RECENT));
}

export function useRecentSkills(): readonly string[] {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => recent,
    () => EMPTY,
  );
}

// The next account on this browser must not see the last one's skills.
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => write(EMPTY));
}
