// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { bumpInventoryVersion } from "@/features/hub";
import { toastError, toastSuccess } from "@/shared/toast";
import {
  getRecipeJobAnalysis,
  getRecipeJobDataset,
  getRecipeJobStatus,
  streamRecipeJobEvents,
} from "../api";
import type {
  RecipeExecutionKind,
  RecipeExecutionProgress,
  RecipeExecutionRecord,
  RecipeExecutionStatus,
} from "../execution-types";
import {
  DATASET_PAGE_SIZE,
  mapJobStatus,
  normalizeAnalysis,
  normalizeDatasetRows,
  toErrorMessage,
} from "./execution-helpers";
import {
  appendExecutionLogLine,
  applyExecutionStatusSnapshot,
  toExecutionLogLine,
} from "./runtime";

type TrackRecipeExecutionParams = {
  label: string;
  kind: RecipeExecutionKind;
  rows: number;
  jobId: string;
  initialExecution: RecipeExecutionRecord;
  notify: boolean;
  onUpsert: (record: RecipeExecutionRecord) => void;
  onSetPreviewErrors: (errors: string[]) => void;
  onPreviewSuccess?: () => void;
};

export type TrackRecipeExecutionResult = {
  success: boolean;
  terminal: boolean;
};

function isTerminalStatus(status: RecipeExecutionStatus): boolean {
  return status === "completed" || status === "error" || status === "cancelled";
}

function normalizeCompletedProgress(input: {
  latestExecution: RecipeExecutionRecord;
  rows: number;
}): {
  progress: RecipeExecutionProgress;
  columnProgress: RecipeExecutionProgress | null;
} {
  const { latestExecution, rows } = input;
  const progressTotal =
    typeof latestExecution.progress?.total === "number" &&
    latestExecution.progress.total > 0
      ? latestExecution.progress.total
      : latestExecution.rows > 0
        ? latestExecution.rows
        : rows;

  const progress: RecipeExecutionProgress = {
    ...(latestExecution.progress ?? {}),
    done: progressTotal,
    total: progressTotal,
    percent: 100,
    eta_sec: 0,
  };

  const columnProgress =
    latestExecution.column_progress &&
    typeof latestExecution.column_progress.total === "number" &&
    latestExecution.column_progress.total > 0
      ? {
          ...latestExecution.column_progress,
          done: latestExecution.column_progress.total,
          percent: 100,
          eta_sec: 0,
        }
      : latestExecution.column_progress;

  return { progress, columnProgress };
}

// One tracker per job, even if its recipe is reopened.
const trackedJobs = new Map<string, Promise<TrackRecipeExecutionResult>>();

export function trackRecipeExecution(
  params: TrackRecipeExecutionParams,
): Promise<TrackRecipeExecutionResult> {
  const { jobId } = params;
  const running = trackedJobs.get(jobId);
  if (running) {
    return running;
  }
  const tracked = followRecipeJob(params).finally(() => {
    trackedJobs.delete(jobId);
  });
  trackedJobs.set(jobId, tracked);
  return tracked;
}

async function followRecipeJob({
  label,
  kind,
  rows,
  jobId,
  initialExecution,
  notify,
  onUpsert,
  onSetPreviewErrors,
  onPreviewSuccess,
}: TrackRecipeExecutionParams): Promise<TrackRecipeExecutionResult> {
  let done = false;
  let lastStatus: RecipeExecutionStatus = initialExecution.status;
  let completedEventPayload: Record<string, unknown> | null = null;
  let latestExecution: RecipeExecutionRecord = initialExecution;
  let lastDatasetPollAt = 0;
  let wakePollSleep: (() => void) | null = null;
  const sleepUntilNextPoll = (ms: number): Promise<void> =>
    new Promise((resolve) => {
      const finish = () => {
        window.clearTimeout(timer);
        wakePollSleep = null;
        resolve();
      };
      const timer = window.setTimeout(finish, ms);
      wakePollSleep = finish;
    });

  const eventsAbortController = new AbortController();
  void streamRecipeJobEvents({
    jobId,
    signal: eventsAbortController.signal,
    lastEventId: latestExecution.lastEventId,
    onEvent: (event) => {
      let changed = false;

      if (typeof event.id === "number") {
        latestExecution = {
          ...latestExecution,
          lastEventId: event.id,
        };
        changed = true;
      }

      const logLine = toExecutionLogLine(event);
      if (logLine) {
        latestExecution = {
          ...latestExecution,
          log_lines: appendExecutionLogLine(latestExecution.log_lines, logLine),
        };
        changed = true;
      }

      const eventType =
        typeof event.payload.type === "string"
          ? event.payload.type
          : event.event;

      if (eventType === "job.started") {
        latestExecution = {
          ...latestExecution,
          status: "active",
        };
        onUpsert(latestExecution);
        return;
      }

      if (eventType === "job.completed") {
        lastStatus = "completed";
        completedEventPayload = event.payload;
        done = true;
        latestExecution = {
          ...latestExecution,
          status: "completed",
          finishedAt: latestExecution.finishedAt ?? Date.now(),
          artifact_path:
            typeof event.payload.artifact_path === "string"
              ? event.payload.artifact_path
              : latestExecution.artifact_path,
          error:
            typeof event.payload.error === "string" ? event.payload.error : null,
        };
        onUpsert(latestExecution);
        wakePollSleep?.();
        return;
      }

      if (eventType === "job.error") {
        lastStatus = "error";
        done = true;
        latestExecution = {
          ...latestExecution,
          status: "error",
          finishedAt: latestExecution.finishedAt ?? Date.now(),
          error:
            typeof event.payload.error === "string"
              ? event.payload.error
              : (latestExecution.error ?? `${label} failed.`),
        };
        onUpsert(latestExecution);
        wakePollSleep?.();
        return;
      }

      if (eventType === "job.cancelling") {
        latestExecution = {
          ...latestExecution,
          status: "cancelling",
        };
        onUpsert(latestExecution);
        return;
      }

      if (eventType === "job.cancelled") {
        lastStatus = "cancelled";
        done = true;
        latestExecution = {
          ...latestExecution,
          status: "cancelled",
          finishedAt: latestExecution.finishedAt ?? Date.now(),
          error: latestExecution.error ?? "Run cancelled.",
        };
        onUpsert(latestExecution);
        wakePollSleep?.();
        return;
      }

      if (changed) {
        onUpsert(latestExecution);
      }
    },
  }).catch(() => {
    // polling is fallback source of truth
  });

  try {
    while (!done) {
      const status = await getRecipeJobStatus(jobId);
      if (done && isTerminalStatus(lastStatus)) {
        break;
      }
      const mappedStatus = mapJobStatus(status.status);
      lastStatus = mappedStatus;
      const updated = applyExecutionStatusSnapshot(latestExecution, status);
      if (updated !== latestExecution) {
        latestExecution = updated;
        onUpsert(latestExecution);
      }

      done = isTerminalStatus(mappedStatus);
      if (!done && Date.now() - lastDatasetPollAt >= 2500) {
        lastDatasetPollAt = Date.now();
        try {
          const datasetPage = Math.max(1, latestExecution.datasetPage ?? 1);
          const datasetPageSize =
            latestExecution.datasetPageSize ?? DATASET_PAGE_SIZE;
          const datasetResponse = await getRecipeJobDataset(jobId, {
            limit: datasetPageSize,
            offset: (datasetPage - 1) * datasetPageSize,
          });
          const dataset = normalizeDatasetRows(datasetResponse.dataset);
          const datasetTotal =
            typeof datasetResponse.total === "number"
              ? datasetResponse.total
              : dataset.length;
          if (dataset.length > 0 || datasetTotal > 0) {
            latestExecution = {
              ...latestExecution,
              // The same rows keep their reference, or the open table is rebuilt at every poll.
              dataset:
                JSON.stringify(dataset) ===
                JSON.stringify(latestExecution.dataset)
                  ? latestExecution.dataset
                  : dataset,
              datasetTotal,
              datasetPage,
              datasetPageSize,
            };
            onUpsert(latestExecution);
          }
        } catch {
          // 404 until the first batch lands.
        }
      }
      if (!done) {
        await sleepUntilNextPoll(1200);
      }
    }
  } catch (error) {
    const terminal = isTerminalStatus(lastStatus);
    if (!terminal) {
      const message = toErrorMessage(error, `${label} failed.`);
      latestExecution = {
        ...latestExecution,
        error: message,
      };
      onUpsert(latestExecution);
      if (notify) {
        toastError(`${label} failed`, message);
      }
      return { success: false, terminal: false };
    }
  } finally {
    eventsAbortController.abort();
  }

  if (lastStatus === "completed") {
    // One read is final: usage precedes job.completed on one queue, applied under the lock this read takes.
    try {
      const finalStatus = await getRecipeJobStatus(jobId);
      latestExecution = applyExecutionStatusSnapshot(
        latestExecution,
        finalStatus,
      );
    } catch {
      // The event and the results below are enough.
    }

    const completedPayload = completedEventPayload as Record<
      string,
      unknown
    > | null;
    const eventAnalysis = completedPayload ? completedPayload.analysis : null;
    const eventDataset = completedPayload ? completedPayload.dataset : null;
    const eventProcessorArtifacts =
      completedPayload &&
      typeof completedPayload.processor_artifacts === "object" &&
      completedPayload.processor_artifacts !== null
        ? (completedPayload.processor_artifacts as Record<string, unknown>)
        : null;
    const eventDatasetRows = Array.isArray(eventDataset) ? eventDataset : [];
    const shouldFetchPreviewDataset =
      kind === "preview" && !Array.isArray(eventDataset);
    const shouldFetchAnalysis =
      !completedEventPayload ||
      typeof eventAnalysis !== "object" ||
      eventAnalysis === null ||
      kind === "full";

    const [analysisResult, datasetResult] = await Promise.allSettled([
      shouldFetchAnalysis
        ? getRecipeJobAnalysis(jobId)
        : Promise.resolve(eventAnalysis),
      shouldFetchPreviewDataset || kind === "full"
        ? getRecipeJobDataset(jobId, { limit: DATASET_PAGE_SIZE, offset: 0 })
        : // The event carries every record produced, which is not always the number asked for.
          Promise.resolve({
            dataset: eventDatasetRows,
            total: eventDatasetRows.length,
          }),
    ]);

    const analysis =
      analysisResult.status === "fulfilled"
        ? normalizeAnalysis(analysisResult.value)
        : latestExecution.analysis;
    const datasetResponse =
      datasetResult.status === "fulfilled" ? datasetResult.value : null;
    const dataset = datasetResponse
      ? normalizeDatasetRows(datasetResponse.dataset)
      : latestExecution.dataset;
    const datasetTotal =
      datasetResponse && typeof datasetResponse.total === "number"
        ? datasetResponse.total
        : latestExecution.datasetTotal;
    const completedProgress = normalizeCompletedProgress({
      latestExecution,
      rows,
    });

    latestExecution = {
      ...latestExecution,
      status: "completed",
      progress: completedProgress.progress,
      column_progress: completedProgress.columnProgress,
      analysis,
      dataset,
      datasetTotal,
      datasetPage: 1,
      datasetPageSize: DATASET_PAGE_SIZE,
      error: null,
      processor_artifacts:
        eventProcessorArtifacts ?? latestExecution.processor_artifacts,
      finishedAt: latestExecution.finishedAt ?? Date.now(),
    };
    onUpsert(latestExecution);
    if (kind === "full") {
      bumpInventoryVersion();
    }

    if (notify) {
      if (kind === "preview") {
        onSetPreviewErrors([]);
        onPreviewSuccess?.();
        toastSuccess(`Preview generated (${rows} rows).`);
      } else {
        toastSuccess("Full run completed.");
      }
    }
    return { success: true, terminal: true };
  }

  if (lastStatus === "cancelled") {
    latestExecution = {
      ...latestExecution,
      status: "cancelled",
      error: latestExecution.error ?? "Run cancelled.",
      finishedAt: latestExecution.finishedAt ?? Date.now(),
    };
    onUpsert(latestExecution);
    if (notify) {
      toastError(`${label} cancelled`, "The execution was cancelled.");
    }
    return { success: false, terminal: true };
  }

  latestExecution = {
    ...latestExecution,
    status: "error",
    error: latestExecution.error ?? `${label} failed.`,
    finishedAt: latestExecution.finishedAt ?? Date.now(),
  };
  onUpsert(latestExecution);
  if (notify) {
    toastError(`${label} failed`, latestExecution.error ?? "Execution failed.");
  }
  return { success: false, terminal: true };
}
