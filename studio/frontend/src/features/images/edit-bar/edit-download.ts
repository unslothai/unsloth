// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import type { StagedDownloadEntry } from "@/features/hub/download-manager/use-staged-download";
import { canChooseImageEncoder } from "@/lib/diffusion-pipeline-load-target";
import type { DiffusionDownloadPlan, DiffusionLoadRequest } from "../api";
import type { LoadedEditModel } from "./edit-models";

/** The load that opens exactly the files the plan names. */
export const plannedBody = (body: DiffusionLoadRequest, plan: DiffusionDownloadPlan): DiffusionLoadRequest => ({
  ...body,
  planned_te_bf16_auto: plan.planned_te_bf16_auto,
  ...(canChooseImageEncoder(plan) ? { text_encoder_quant: "fp8", require_cached_text_encoder: "fp8" } : {}),
});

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
  failed: () => void;
  ready: Promise<LoadedEditModel>;
}

export const useEditDownload = create<{ now: EditDownload | null }>(() => ({ now: null }));

export const patchEditDownload = (change: Partial<EditDownload>) =>
  useEditDownload.setState(({ now }) => ({ now: now && { ...now, ...change } }));
