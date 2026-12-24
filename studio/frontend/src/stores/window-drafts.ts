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

// Only what differs from `saved` is kept, also inside a group of settings, so an untouched field
// follows a change made elsewhere.
// A null key is a closed window. `isNew`: nothing is saved yet, and the defaults may depend on the
// day, so a group is kept as it was on screen.
export function useWindowForm<T extends object>(key: string | null, saved: () => T, isNew = false) {
  const open = () => ({
    key,
    saved: saved(),
    changes: (key === null ? null : readWindowDraft<Partial<T>>(key)) ?? {},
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
    const changes: Partial<T> = { ...readWindowDraft<Partial<T>>(key) };
    const current = name in changes ? onto(form.saved[name], changes[name] as T[K]) : form.saved[name];
    const value =
      typeof next === "function" ? (next as (current: T[K]) => T[K])(current) : next;
    if (same(value, form.saved[name])) delete changes[name];
    else changes[name] = isNew ? value : changedIn(form.saved[name], value);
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
