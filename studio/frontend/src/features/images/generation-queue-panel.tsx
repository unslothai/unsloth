// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ArrowDown, ArrowUp, X } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { COMPOSER_QUEUE, keepQueuePlace } from "@/features/create";

import type { ImageQueueJob } from "./api";
import { promptSnippet, queueJobSummary, queuedJobs, runningJobs } from "./lib/generation-queue";

export function GenerationQueuePanel({
  jobs,
  onCancel,
  onMove,
  onClear,
}: {
  jobs: ImageQueueJob[];
  onCancel: (job: ImageQueueJob) => void;
  onMove: (job: ImageQueueJob, index: number) => void;
  onClear: () => void;
}) {
  const running = runningJobs(jobs);
  const queued = queuedJobs(jobs);
  if (running.length === 0 && queued.length === 0) return null;
  return (
    <div className={COMPOSER_QUEUE} data-testid="images-queue-panel" onClick={keepQueuePlace}>
      <div className="flex items-center justify-between py-1.5 pl-2.5 pr-1">
        <span className="font-medium">Queue · {queued.length} waiting</span>
        {queued.length > 0 && (
          <Button variant="ghost" size="sm" className="px-3 text-ui-12 text-muted-foreground" onClick={onClear}>
            Clear
          </Button>
        )}
      </div>
      <ol className="hover-scrollbar max-h-40 overflow-y-auto">
        {running.map((job) => (
          <QueueRow key={job.id} job={job} label={<Spinner className="size-3" />}>
            <RowButton label="Stop this job" prompt={job.prompt} onClick={() => onCancel(job)}>
              <X className="size-3.5" />
            </RowButton>
          </QueueRow>
        ))}
        {queued.map((job, index) => (
          <QueueRow key={job.id} job={job} label={(job.place ?? index) + 1}>
            <RowButton label="Move up" prompt={job.prompt} disabled={index === 0} onClick={() => onMove(job, index - 1)}>
              <ArrowUp className="size-3.5" />
            </RowButton>
            <RowButton
              label="Move down"
              prompt={job.prompt}
              disabled={index === queued.length - 1}
              onClick={() => onMove(job, index + 1)}
            >
              <ArrowDown className="size-3.5" />
            </RowButton>
            <RowButton label="Remove from queue" prompt={job.prompt} onClick={() => onCancel(job)}>
              <X className="size-3.5" />
            </RowButton>
          </QueueRow>
        ))}
      </ol>
    </div>
  );
}

function QueueRow({
  job,
  label,
  children,
}: {
  job: ImageQueueJob;
  label: ReactNode;
  children: ReactNode;
}) {
  return (
    <li className="flex items-center gap-2.5 rounded-xl px-2.5 py-1.5 hover:bg-wash-5" data-status={job.status}>
      <span className="flex w-4 shrink-0 justify-center text-muted-foreground tabular-nums">{label}</span>
      <div className="min-w-0 flex-1">
        <div className="truncate" title={job.prompt}>
          {promptSnippet(job.prompt)}
        </div>
        <div className="text-ui-12 text-muted-foreground">{queueJobSummary(job)}</div>
      </div>
      <div className="flex shrink-0 items-center">{children}</div>
    </li>
  );
}

function RowButton({
  label,
  prompt,
  disabled,
  onClick,
  children,
}: {
  label: string;
  prompt: string;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Button
      variant="ghost"
      size="icon"
      className="size-7 text-muted-foreground"
      aria-label={`${label}: ${promptSnippet(prompt)}`}
      title={label}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </Button>
  );
}
