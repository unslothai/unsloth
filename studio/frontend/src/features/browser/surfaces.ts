// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import type { TranslationKey } from "@/i18n";
import type { IconSvgElement } from "@hugeicons/react";
import type { ComponentType } from "react";
import { create } from "zustand";

/** Studio views that open as panel tabs beside web pages and files. */
export type SurfaceTarget =
  | { surface: "files" }
  | { surface: "plan" }
  | { surface: "side" }
  | { surface: "activity" }
  | { surface: "research"; runId: string };

export type SurfaceId = SurfaceTarget["surface"];

export type SurfaceEntry = { kind: "surface" } & SurfaceTarget;

export type SurfaceView = {
  icon: IconSvgElement;
  title: TranslationKey;
  description: TranslationKey;
  /** Shown in place of the description while the chat has nothing for this view. */
  empty: TranslationKey;
  /** What the launcher opens for the chat on screen, or null while there is nothing to show. */
  useTarget: () => SurfaceTarget | null;
  component: ComponentType<{ entry: SurfaceEntry; active: boolean }>;
  shortcut?: ShortcutId;
};

export const SURFACE_ORDER: readonly SurfaceId[] = [
  "plan",
  "activity",
  "files",
  "side",
  "research",
];

// Registered by the chat feature, which owns their data; the browser only lays them out.
export const useSurfaceViews = create<{
  views: Partial<Record<SurfaceId, SurfaceView>>;
}>(() => ({ views: {} }));

export function registerSurface(id: SurfaceId, view: SurfaceView): void {
  useSurfaceViews.setState((state) => ({
    views: { ...state.views, [id]: view },
  }));
}

/** One tab per view; research is one per run. */
export function surfaceOpenKey(target: SurfaceTarget): string {
  return target.surface === "research"
    ? `surface:research:${target.runId}`
    : `surface:${target.surface}`;
}

/** Work running in the chat's views, so the closed panel's toggle can say so. Set by the chat feature. */
export const usePanelRunning = create<{ running: boolean }>(() => ({
  running: false,
}));

/** Opens the chat's run settings, which live beside the panel rather than in it. Set by the chat feature. */
export const usePanelRunSettings = create<{ open: (() => void) | null }>(() => ({
  open: null,
}));
