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
  | { surface: "edits" }
  | { surface: "research"; runId: string };

export type SurfaceId = SurfaceTarget["surface"];

export type SurfaceEntry = { kind: "surface" } & SurfaceTarget;

/**
 * What feeds the views: the chat runtime today, any other agent later. Each hook
 * answers from plain data, so a view's availability never reaches into chat code.
 */
export type SurfaceHost = {
  useHasCalls: () => boolean;
  useHasSteps: () => boolean;
  useHasFiles: () => boolean;
  useHasEdits: () => boolean;
  useResearchRunId: () => string | undefined;
};

const NO_HOST: SurfaceHost = {
  useHasCalls: () => false,
  useHasSteps: () => false,
  useHasFiles: () => false,
  useHasEdits: () => false,
  useResearchRunId: () => undefined,
};

const useSurfaceHostStore = create<{ host: SurfaceHost }>(() => ({
  host: NO_HOST,
}));

/** Set once, at startup: a host's hooks differ, so swapping it under a mounted view breaks hook order. */
export function setSurfaceHost(host: SurfaceHost): void {
  useSurfaceHostStore.setState({ host });
}

/** The given host, else the one feeding the panel now. */
export function useSurfaceHost(given?: SurfaceHost): SurfaceHost {
  const current = useSurfaceHostStore((state) => state.host);
  return given ?? current;
}

export type SurfaceView = {
  icon: IconSvgElement;
  title: TranslationKey;
  description: TranslationKey;
  empty: TranslationKey;
  /** Omit the host for the one feeding the panel now. */
  useTarget: (host?: SurfaceHost) => SurfaceTarget | null;
  component: ComponentType<{ entry: SurfaceEntry; active: boolean }>;
  shortcut?: ShortcutId;
};

/** Offered in the launchers. Plan shows inside Activity; a research run opens from its own card. */
export const SURFACE_ORDER: readonly SurfaceId[] = ["activity", "files", "edits", "side"];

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
