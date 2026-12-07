// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import {
  downloadFile,
  downloadUrlStreaming,
} from "@/lib/native-files";
import { RecipeGetError, downloadRecipeJobDataset } from "../../api";
import type { RecipeExecutionRecord } from "../../execution-types";
import { hasCompleteLocalDataset } from "../../executions/execution-helpers";

/** "started": a browser anchor click resolves before the request is sent. "partial": rows
 * this client still holds, when the server no longer has the run. */
export type DownloadOutcome = "saved" | "started" | "partial";

function sanitizeFilenameStem(value: string): string {
  const cleaned = value
    .trim()
    .replace(/[^\w.-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return cleaned || "recipe-dataset";
}

function buildDownloadFilename(execution: RecipeExecutionRecord): string {
  const runName = execution.run_name?.trim();
  if (runName) {
    return sanitizeFilenameStem(runName);
  }
  return sanitizeFilenameStem(execution.id);
}

async function triggerClientJsonlDownload(
  rows: Record<string, unknown>[],
  filenameStem: string,
): Promise<void> {
  const body =
    rows.map((row) => JSON.stringify(row)).join("\n") + (rows.length > 0 ? "\n" : "");
  await downloadFile(body, `${filenameStem}.jsonl`, "application/x-ndjson");
}

export async function downloadExecutionDataset(
  execution: RecipeExecutionRecord,
): Promise<DownloadOutcome> {
  const filenameStem = buildDownloadFilename(execution);

  if (execution.jobId) {
    const download = await downloadRecipeJobDataset(execution.jobId, {
      artifactPath: execution.artifact_path,
      filename: filenameStem,
    }).catch((error: unknown) => {
      // The server can discard in-memory rows while this client still holds a preview.
      // Artifact-backed runs can refer to files that cached JSONL cannot restore.
      if (!execution.artifact_path && error instanceof RecipeGetError && error.status === 404) {
        return null;
      }
      throw error;
    });
    if (download) {
      await downloadUrlStreaming(download.url, download.filename);
      return isTauri ? "saved" : "started";
    }
  }

  if (execution.dataset.length === 0) {
    throw new Error("This run does not have a dataset to download yet.");
  }

  await triggerClientJsonlDownload(execution.dataset, filenameStem);
  return hasCompleteLocalDataset(execution) ? "saved" : "partial";
}
