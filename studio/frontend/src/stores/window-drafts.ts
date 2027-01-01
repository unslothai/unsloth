// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Memory only: drafts survive window close but never reach another account.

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

export function dropFromWindowDraft(key: string, name: string): void {
  const draft = readWindowDraft<Record<string, unknown>>(key);
  if (draft?.[name] === undefined) return;
  const rest = { ...draft, [name]: undefined };
  setWindowDraft(key, Object.values(rest).some((value) => value !== undefined) ? rest : null);
}

export function useWindowDraft<T extends object>(key: string): T | null {
  return useWindowDraftsStore((drafts) => (drafts[key] as T | undefined) ?? null);
}

const OVER = Symbol("over");
const BY = Symbol("by");
type Over<T> = Partial<Record<keyof T, unknown>>;
type Kept<T> = Partial<T> & { [OVER]?: Over<T>; [BY]?: T };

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

function stillOver<T extends object>(kept: Kept<T> | null, over: Over<T>): Kept<T> {
  const changes = { ...kept } as Kept<T>;
  for (const name of Object.keys(changes) as (keyof T)[]) {
    if (!isGroup(over[name]) && !same(kept?.[OVER]?.[name], over[name])) delete changes[name];
  }
  return changes;
}

// Keeps only changes, so untouched fields follow outside edits.
export function useWindowForm<T extends object>(
  key: string | null,
  saved: () => T,
  // Only these groups keep per-setting changes.
  loose: readonly (keyof T)[] = [],
  current?: () => Over<T>,
  baseline: "first-edit" | "last-edit" = "first-edit",
) {
  const open = () => ({
    key,
    saved: saved(),
    changes: stillOver(key === null ? null : readWindowDraft<Kept<T>>(key), (current ?? saved)()),
  });
  const [seen, setForm] = useState(open);
  let form = seen;
  if (seen.key !== key) {
    form = key === null ? { ...seen, key } : open();
    setForm(form);
  }

  function set<K extends keyof T>(name: K, next: SetStateAction<T[K]>): void {
    if (key === null) return;
    const draft = readWindowDraft<Kept<T>>(key);
    const changes = { ...(draft && draft[BY] !== form.saved ? form.changes : draft) } as Kept<T>;
    const now = name in changes ? onto(form.saved[name], changes[name] as T[K]) : form.saved[name];
    const value = typeof next === "function" ? (next as (now: T[K]) => T[K])(now) : next;
    if (baseline === "last-edit" || !(name in changes)) {
      changes[OVER] = { ...changes[OVER], [name]: (current?.() ?? form.saved)[name] } as Over<T>;
    }
    if (same(value, form.saved[name])) delete changes[name];
    else changes[name] = loose.includes(name) ? changedIn(form.saved[name], value) : value;
    changes[BY] = form.saved;
    setWindowDraft(key, Object.keys(changes).length > 0 ? changes : null);
    setForm({ ...form, changes });
  }

  function getValues(): T {
    const changes = baseline === "last-edit" && current && Object.keys(form.changes).length
      ? stillOver(form.changes, current())
      : form.changes;
    const values = { ...form.saved };
    for (const name of Object.keys(changes) as (keyof T)[]) {
      values[name] = onto(form.saved[name], (changes as Partial<T>)[name] as T[keyof T]);
    }
    return values;
  }
  const values = getValues();
  return {
    field: <K extends keyof T>(name: K) =>
      [values[name], (next: SetStateAction<T[K]>) => set(name, next)] as const,
    values,
    getValues,
    forget: () => {
      if (key !== null) setWindowDraft(key, null);
    },
    clear: () => {
      if (key === null) return;
      setWindowDraft(key, null);
      setForm({ ...form, changes: {} });
    },
  };
}

if (typeof window !== "undefined") {
  const clear = () => useWindowDraftsStore.setState({}, true);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clear);
  window.addEventListener("storage", ({ key, newValue }) => {
    if ((key === AUTH_SESSION_MARK_KEY || key === null) && newValue === null) clear();
  });
}
