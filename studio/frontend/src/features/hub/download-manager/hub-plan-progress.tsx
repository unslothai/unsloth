// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useShallow } from "zustand/react/shallow";

import {
  downloadManager,
  useDownloadManagerStore,
} from "./download-manager-controller";
import { presentedProgress } from "./download-presentation";
import { DownloadProgressBar } from "./download-progress-bar";
import { assetLabel } from "./required-assets";
import { stagedEntryKey } from "./staged-run";
import type { Plan } from "./use-hub-download-queue";

type PlanEntry = Plan["entries"][number];

export function hubPlanStepLabel(plan: Plan, entry: PlanEntry | undefined, running: boolean): string {
  if (!entry || !running) return "Queued";
  const what =
    entry.checkpoint !== false ? "Model file" : assetLabel(entry, "Required assets");
  const keys = plan.entries.map(stagedEntryKey);
  return keys.length > 1
    ? `${what} · ${keys.indexOf(stagedEntryKey(entry)) + 1} of ${keys.length}`
    : what;
}

export function HubPlanProgress({ plan }: { plan: Plan }) {
  const jobs = useDownloadManagerStore(
    useShallow((s) =>
      plan.remaining.map((entry) =>
        Object.values(s.jobs).find(
          (j) =>
            j.repoId === entry.repoId &&
            j.variant === "@hub-assets" &&
            (j.state === "running" || j.state === "cancelling") &&
            entry.files.length === j.scopedFiles?.length &&
            entry.files.every((f) => j.scopedFiles?.includes(f)),
        ),
      ),
    ),
  );
  const running = plan.remaining.flatMap((entry, i) => {
    const job = jobs[i];
    return job ? [{ entry, job }] : [];
  });
  const rows = running.length > 0 ? running : [{ entry: plan.remaining[0], job: undefined }];
  return (
    <div className="flex flex-col gap-3 px-3">
      {rows.map(({ entry, job }, i) => (
        <div key={entry ? stagedEntryKey(entry) : i}>
          <div className="mb-2 flex justify-between text-ui-11 text-muted-foreground">
            <span>{hubPlanStepLabel(plan, entry, Boolean(job))}</span>
            {i === 0 && job && (
              <button
                type="button"
                disabled={running.some((row) => row.job.state === "cancelling")}
                onClick={() => {
                  for (const row of running) void downloadManager.cancel(row.job.key);
                }}
              >
                Cancel download
              </button>
            )}
          </div>
          <DownloadProgressBar
            progress={
              job
                ? presentedProgress(job)
                : { expectedBytes: Math.max(0, entry?.bytes ?? 0), downloadedBytes: 0, fraction: 0 }
            }
            bytesPerSec={job?.bytesPerSec ?? 0}
            cancelling={job?.state === "cancelling"}
            etaSeconds={job?.etaSeconds}
            activity={job?.activity}
          />
        </div>
      ))}
    </div>
  );
}
