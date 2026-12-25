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
  /** Only Studio's own downloader reports the whole model's bytes; Lemonade's are per file. */
  sized: (event: NpuDownloadEvent) => void;
  progress: (percent: number | null) => void;
  /** Puts the row back when signing out cleared the panel; the pull itself went on. */
  show: () => void;
  cancel: () => Promise<void>;
  finish: (outcome: NpuDownloadOutcome, error?: string) => void;
}

/** Shows an NPU pull in the downloads panel, which cannot poll it: Lemonade's runtime owns it. */
export function mirrorNpuDownload(
  id: string,
  model: NpuModel | undefined,
  cancel: () => Promise<void>,
): NpuDownloadMirror {
  const key = `npu:${id}`;
  let total = Math.round((model?.size_gb ?? 0) * 1e9);
  const start = () =>
    startExternalJob({
      key,
      // Without the owner, so a Hub card of the same repo does not take this for its own download.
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
  // Events come once per percent, so without this a stalled pull would keep its last speed.
  const timer = setInterval(report, REPORT_MS);
  return {
    sized: ({ bytes_total, total_files }) => {
      if (bytes_total && total_files === undefined) total = bytes_total;
    },
    progress: (next) => {
      percent = next;
      report();
      // Read only while the size is unknown, when the bar cannot show how far it is.
      updateExternalActivity(key, npuDownloadLabel(percent), []);
    },
    show: () => {
      if (getState().jobs[key]) return;
      start();
      report();
      updateExternalActivity(key, npuDownloadLabel(percent), []);
    },
    cancel: () => cancelExternalJob(key),
    finish: (outcome, error) => {
      clearInterval(timer);
      finishExternalJob(key, outcome, error);
    },
  };
}
