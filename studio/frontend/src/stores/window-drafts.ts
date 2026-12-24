// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Memory only: unsaved text must survive its window closing, never reach another account.

import { type SetStateAction, useState } from "react";
import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, AUTH_SESSION_MARK_KEY } from "@/features/auth";

const useWindowDraftsStore = create<Record<string, object>>(() => ({}));

export function readWindowDraft<T extends object>(key: string): T | null {
  return (useWindowDraftsStore.getState()[key] as T | undefined) ?? null;
}

export function setWindowDraft(key: string, draft: object | null): void {
  const drafts = { ...useWindowDraftsStore.getState() };
  if (draft) drafts[key] = draft;
  else delete drafts[key];
  useWindowDraftsStore.setState(drafts, true);
}

export function moveWindowDraft(from: string, to: string): void {
  const draft = readWindowDraft(from);
  if (draft) setWindowDraft(to, draft);
  setWindowDraft(from, null);
}

/** For a box beside the window: typing there is newer than what the window kept. */
export function dropFromWindowDraft(key: string, name: string): void {
  const draft = readWindowDraft<Record<string, unknown>>(key);
  if (draft?.[name] === undefined) return;
  const rest = { ...draft, [name]: undefined };
  setWindowDraft(key, Object.values(rest).some((value) => value !== undefined) ? rest : null);
}

export function useWindowDraft<T extends object>(key: string): T | null {
  return useWindowDraftsStore((drafts) => (drafts[key] as T | undefined) ?? null);
}

// What each kept field was typed over, and the form of the window that wrote the draft.
const OVER = Symbol("over");
const BY = Symbol("by");
type Kept<T> = Partial<T> & { [OVER]?: Partial<T>; [BY]?: T };

const isGroup = (value: unknown): value is object =>
  value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype;
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const changedIn = <V>(saved: V, value: V): V =>
  isGroup(saved) && isGroup(value)
    ? (Object.fromEntries(
        Object.entries(value).filter(([key, each]) => !same(each, saved[key as keyof V])),
      ) as V)
    : value;
const onto = <V>(saved: V, change: V): V =>
  isGroup(saved) && isGroup(change) ? { ...saved, ...change } : change;

// A field saved again since it was typed shows the newer value, not the kept one.
function stillOver<T extends object>(kept: Kept<T> | null, over: Partial<T>): Kept<T> {
  const changes = { ...kept } as Kept<T>;
  for (const name of Object.keys(changes) as (keyof T)[]) {
    if (!isGroup(over[name]) && !same(kept?.[OVER]?.[name], over[name])) delete changes[name];
  }
  return changes;
}

// Only what differs from `saved` is kept, so an untouched field follows a change made elsewhere.
// A null key is a closed window.
export function useWindowForm<T extends object>(
  key: string | null,
  saved: () => T,
  // Groups whose settings stand on their own; any other group is kept as it was on screen.
  loose: readonly (keyof T)[] = [],
  // The values now, where `saved` only marks a field untouched and the window shows them live.
  current?: () => Partial<T>,
) {
  const open = () => ({
    key,
    saved: saved(),
    changes: stillOver(key === null ? null : readWindowDraft<Kept<T>>(key), (current ?? saved)()),
  });
  const [seen, setForm] = useState(open);
  let form = seen;
  if (seen.key !== key) {
    // A closing window keeps its text on screen while it fades.
    form = key === null ? { ...seen, key } : open();
    setForm(form);
  }

  function set<K extends keyof T>(name: K, next: SetStateAction<T[K]>): void {
    if (key === null) return;
    const draft = readWindowDraft<Kept<T>>(key);
    // Another window's draft may still hold what this one dropped on opening.
    const changes = { ...(draft && draft[BY] !== form.saved ? form.changes : draft) } as Kept<T>;
    const now = name in changes ? onto(form.saved[name], changes[name] as T[K]) : form.saved[name];
    const value = typeof next === "function" ? (next as (now: T[K]) => T[K])(now) : next;
    // Taken at the first edit: a value shown live may have changed since the window opened.
    if (!(name in changes)) {
      changes[OVER] = { ...changes[OVER], [name]: (current?.() ?? form.saved)[name] } as Partial<T>;
    }
    if (same(value, form.saved[name])) delete changes[name];
    else changes[name] = loose.includes(name) ? changedIn(form.saved[name], value) : value;
    changes[BY] = form.saved;
    setWindowDraft(key, Object.keys(changes).length > 0 ? changes : null);
    setForm({ ...form, changes });
  }

  const values: T = { ...form.saved };
  for (const name of Object.keys(form.changes) as (keyof T)[]) {
    values[name] = onto(form.saved[name], (form.changes as Partial<T>)[name] as T[keyof T]);
  }
  return {
    field: <K extends keyof T>(name: K) =>
      [values[name], (next: SetStateAction<T[K]>) => set(name, next)] as const,
    forget: () => {
      if (key !== null) setWindowDraft(key, null);
    },
  };
}

if (typeof window !== "undefined") {
  const clear = () => useWindowDraftsStore.setState({}, true);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clear);
  // Another tab signing out reaches this one only as a storage event.
  window.addEventListener("storage", ({ key, newValue }) => {
    if ((key === AUTH_SESSION_MARK_KEY || key === null) && newValue === null) clear();
  });
}
