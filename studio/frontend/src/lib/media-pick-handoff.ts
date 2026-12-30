// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { ModelSelectorChangeMeta } from "../features/model-picker/components/model-selector/types.ts";

export type MediaPickPage = "images" | "video" | "audio";

export interface MediaPick {
  page: MediaPickPage;
  /** A path on this computer. It stays out of the address, or any link could load a local file. */
  id: string;
  meta: ModelSelectorChangeMeta;
  audioTools?: readonly string[] | null;
  at: number;
}

/** The page is on its way; an older pick was left behind by a page that never opened. */
const PICK_LIFETIME_MS = 30_000;

export const useMediaPickStore = create<{ pick: MediaPick | null }>(() => ({ pick: null }));

export function handMediaPick(pick: Omit<MediaPick, "at">): void {
  useMediaPickStore.setState({ pick: { ...pick, at: Date.now() } });
}

export function useHandedMediaPick(page: MediaPickPage): MediaPick | null {
  return useMediaPickStore((state) => (state.pick?.page === page ? state.pick : null));
}

/** True once per pick, for the page that starts it. */
export function takeMediaPick(pick: MediaPick): boolean {
  if (useMediaPickStore.getState().pick !== pick) return false;
  useMediaPickStore.setState({ pick: null });
  return Date.now() - pick.at < PICK_LIFETIME_MS;
}
