// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const PULL_KINDS = ["create", "draft", "manual"] as const;
export type PullKind = (typeof PULL_KINDS)[number];

const KIND_KEY = "unsloth_chat_pull_kind";
const DISMISSED_KEY = "unsloth_chat_pulls_dismissed";
const DISMISSED_MAX = 200;

function load(key: string): unknown {
  try {
    return JSON.parse(window.localStorage.getItem(key) ?? "null");
  } catch {
    return null;
  }
}

function save(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Blocked storage: kept until the page reloads.
  }
}

const savedDismissed = load(DISMISSED_KEY);

export const usePullStore = create<{
  kind: PullKind;
  dismissed: string[];
  /** The project whose pull request is being written. */
  writing: string | null;
}>(() => ({
  kind: PULL_KINDS.find((kind) => kind === load(KIND_KEY)) ?? "create",
  dismissed: Array.isArray(savedDismissed) ? savedDismissed : [],
  writing: null,
}));

export function setPullKind(kind: PullKind): void {
  usePullStore.setState({ kind });
  save(KIND_KEY, kind);
}

export function dismissPull(url: string): void {
  const dismissed = [...usePullStore.getState().dismissed, url].slice(-DISMISSED_MAX);
  usePullStore.setState({ dismissed });
  save(DISMISSED_KEY, dismissed);
}
