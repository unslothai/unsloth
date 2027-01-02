// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  cancelExternalJob,
  finishExternalJob,
  startExternalJob,
  updateExternalActivity,
  updateExternalJob,
} from "@/features/hub/download-manager/external-jobs";
import { getState } from "@/features/hub/download-manager/download-manager-state";
import { type NpuDownloadEvent, type NpuModel, npuDownloadLabel } from "./api";
import { npuDisplayName } from "./display-name";

const REPORT_MS = 1000;

export type NpuDownloadOutcome = "complete" | "cancelled" | "error";

export interface NpuDownloadMirror {
  sized: (event: NpuDownloadEvent) => void;
  progress: (percent: number | null) => void;
  show: () => void;
  cancel: () => Promise<void>;
  finish: (outcome: NpuDownloadOutcome, error?: string) => void;
}

export function mirrorNpuDownload(
  id: string,
  model: Pick<NpuModel, "id" | "hf_repo" | "size_gb"> | undefined,
  cancel: () => Promise<void>,
): NpuDownloadMirror {
  const key = `npu:${id}`;
  let total = Math.round((model?.size_gb ?? 0) * 1e9);
  const start = () =>
    startExternalJob({
      key,
      repoId: model ? npuDisplayName(model) : id,
      variant: "NPU",
      expectedBytes: total,
      cancel,
    });
  start();
  let percent: number | null = null;
  const report = () =>
    updateExternalJob(key, {
      downloadedBytes: Math.round((total * (percent ?? 0)) / 100),
      expectedBytes: total,
    });
  let timer: ReturnType<typeof setInterval> | undefined;
  const publish = () => {
    if (!total) {
      updateExternalActivity(key, npuDownloadLabel(percent), []);
      return;
    }
    report();
    // Samples let the speed of a stalled transfer decay.
    timer ??= setInterval(report, REPORT_MS);
  };
  return {
    sized: ({ bytes_total, total_files }) => {
      // Lemonade reports sizes per file, not the total.
      if (bytes_total && total_files === undefined && bytes_total !== total) {
        total = bytes_total;
        publish();
      }
    },
    progress: (next) => {
      percent = next;
      publish();
    },
    show: () => {
      if (getState().jobs[key]) return;
      start();
      publish();
    },
    cancel: () => cancelExternalJob(key),
    finish: (outcome, error) => {
      clearInterval(timer);
      finishExternalJob(key, outcome, error);
    },
  };
}
