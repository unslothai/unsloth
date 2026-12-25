// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import type { StagedDownloadEntry } from "@/features/hub/download-manager/use-staged-download";
import type { DiffusionLoadRequest } from "../api";
import type { LoadedEditModel } from "./edit-models";

export interface EditModelOffer {
  id: string;
  label: string;
  detail: string | null;
  body: DiffusionLoadRequest;
  entries: StagedDownloadEntry[];
}

export interface EditDownload {
  offer: EditModelOffer;
  phase: "downloading" | "loading";
  progress: { downloadedBytes: number; totalBytes: number } | null;
  onDisk: () => void;
  stop: () => void;
  ready: Promise<LoadedEditModel>;
}

/** Outside the viewer, so a download outlives it. */
export const useEditDownload = create<{ now: EditDownload | null }>(() => ({ now: null }));

export const patchEditDownload = (change: Partial<EditDownload>) =>
  useEditDownload.setState(({ now }) => ({ now: now && { ...now, ...change } }));
