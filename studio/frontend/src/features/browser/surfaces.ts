// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import type { TranslationKey } from "@/i18n";
import type { IconSvgElement } from "@hugeicons/react";
import type { ComponentType } from "react";
import { create } from "zustand";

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
  empty: TranslationKey;
  useTarget: () => SurfaceTarget | null;
  component: ComponentType<{ entry: SurfaceEntry; active: boolean }>;
  shortcut?: ShortcutId;
};

/** Offered in the launchers. Plan shows inside Activity; a research run opens from its own card. */
export const SURFACE_ORDER: readonly SurfaceId[] = ["activity", "files", "side"];

export const useSurfaceViews = create<{
  views: Partial<Record<SurfaceId, SurfaceView>>;
}>(() => ({ views: {} }));

export function registerSurface(id: SurfaceId, view: SurfaceView): void {
  useSurfaceViews.setState((state) => ({
    views: { ...state.views, [id]: view },
  }));
}

export function surfaceOpenKey(target: SurfaceTarget): string {
  return target.surface === "research"
    ? `surface:research:${target.runId}`
    : `surface:${target.surface}`;
}

export const usePanelRunning = create<{ running: boolean }>(() => ({
  running: false,
}));

export const usePanelRunSettings = create<{ open: (() => void) | null }>(() => ({
  open: null,
}));
