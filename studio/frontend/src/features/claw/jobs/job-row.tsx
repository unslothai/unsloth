// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { DropdownMenuSeparator } from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlayGlyph } from "@/lib/play-icon";
import { Edit03Icon, ViewIcon } from "@hugeicons/core-free-icons";
import { type ReactElement, useState } from "react";
import { clawJobAction, deleteClawJob } from "../api";
import { elapsedLabel } from "../chat/claw-state";
import { TopicIcon } from "../chat/topic-icon";
import type { ClawJob } from "../types";
import { useNow } from "../use-now";
import { ClawJobDialog } from "./claw-job-dialog";
import { JobItem, MenuRow, StopRunRow, runFailed, runWaits, useJobActions } from "./job-item";
import { JobModel } from "./job-model";
import { jobTitle } from "./job-name";
import {
  RunningLabel,
  outcomeLabel,
  useJobSchedule,
  useWhen,
} from "./run-labels";
import { RunHistory, RunHistoryDialog } from "./run-list";

export function JobRow({
  job,
  reload,
}: { job: ClawJob; reload: () => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { act, openRun } = useJobActions(reload);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [editing, setEditing] = useState(false);
  const [history, setHistory] = useState(false);
  const now = useNow(job.running ? 1000 : null);
  const schedule = useJobSchedule()(job.spec);
  const last = job.last_run;
  const title = jobTitle(job.slug);
  const failed = !job.running && runFailed(last);
  const run = () => act(() => clawJobAction(job.slug, "run"));
  return (
    <div data-claw-job={job.slug}>
      <JobItem
        icon={<TopicIcon text={`${job.slug} ${job.title}`} fallback="⚙️" />}
        title={title}
        status={
          job.running ? (
            <RunningLabel>
              {t("claw.jobs.running", {
                time: elapsedLabel(last?.started_at ?? now, now),
              })}
            </RunningLabel>
          ) : last && runWaits(last) ? (
            outcomeLabel(last, t, when)
          ) : failed ? (
            last?.retry_at ? (
              outcomeLabel(last, t, when)
            ) : (
              t("claw.jobs.lastFailed")
            )
          ) : job.finished ? (
            last?.status === "stopped" ? outcomeLabel(last, t, when) : t("scheduledTasks.completed")
          ) : (
            <>
              {schedule}
              <JobModel job={job} />
            </>
          )
        }
        failed={failed}
        failure={last ? outcomeLabel(last, t, when) : undefined}
        dimmed={!job.enabled || job.finished}
        onOpen={() => setEditing(true)}
        menu={
          <>
            {job.running ? (
              <MenuRow
                icon={ViewIcon}
                label={t("claw.jobs.openLive")}
                onSelect={() =>
                  openRun(job.running?.thread_id as string, job.slug)
                }
              />
            ) : (
              <MenuRow
                icon={PlayGlyph}
                label={t("claw.jobs.run")}
                onSelect={run}
              />
            )}
            <StopRunRow run={last} onSelect={() => act(() => clawJobAction(job.slug, "stop"))} />
            <MenuRow
              icon={Edit03Icon}
              label={t("scheduledTasks.edit")}
              onSelect={() => setEditing(true)}
            />
            <RunHistory slug={job.slug} openRun={openRun} onViewAll={() => setHistory(true)} />
            <DropdownMenuSeparator />
            <MenuRow
              icon={TrashIcon}
              label={t("claw.jobs.delete")}
              onSelect={() => setConfirmDelete(true)}
              danger={true}
            />
          </>
        }
        action={
          job.finished ? null : (
            <Switch
              checked={job.enabled}
              onCheckedChange={(enabled) =>
                act(() => clawJobAction(job.slug, enabled ? "resume" : "pause"))
              }
              aria-label={title}
            />
          )
        }
      />
      {editing ? (
        <ClawJobDialog
          job={job}
          onClose={() => setEditing(false)}
          onSaved={reload}
          onRetry={run}
        />
      ) : null}
      {history ? (
        <RunHistoryDialog slug={job.slug} title={title} openRun={openRun} onClose={() => setHistory(false)} />
      ) : null}
      <ConfirmDestructiveDialog
        open={confirmDelete}
        onOpenChange={setConfirmDelete}
        title={t("claw.jobs.deleteConfirm", { name: title })}
        description={t("claw.jobs.deleteBody")}
        confirmLabel={t("claw.jobs.delete")}
        onConfirm={() => act(() => deleteClawJob(job.slug))}
      />
    </div>
  );
}
