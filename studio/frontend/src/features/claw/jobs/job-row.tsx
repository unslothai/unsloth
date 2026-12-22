// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import {
  MoreHorizontalIcon,
  PencilEdit02Icon,
  TrashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { clawJobAction, deleteClawJob, patchClawJob } from "../api";
import { elapsedLabel } from "../chat/claw-state";
import { TopicIcon } from "../chat/topic-icon";
import type { ClawJob } from "../types";
import { useNow } from "../use-now";
import { ClawJobDialog } from "./claw-job-dialog";
import { DeliverSelect } from "./deliver-select";
import {
  BARE_SELECT,
  JobItem,
  MinutesSelect,
  ROW_BUTTON,
  Setting,
  useJobActions,
} from "./job-item";
import { failureReason, outcomeLabel, useJobSchedule, useWhen } from "./run-labels";
import { RunList } from "./run-list";

const TIME_LIMITS = [5, 10, 15, 30, 60, 120];

export function JobRow({
  job,
  reload,
}: { job: ClawJob; reload: () => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { act, openRun } = useJobActions(reload);
  const [open, setOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [editing, setEditing] = useState(false);
  const now = useNow(job.running ? 1000 : null);
  const last = job.last_run;
  const schedule = useJobSchedule()(job.spec);
  const run = () => act(() => clawJobAction(job.slug, "run"));
  const status = job.running ? (
    <span className="inline-flex items-center gap-1.5">
      <Spinner className="size-3" />
      {t("claw.jobs.running", {
        time: elapsedLabel(last?.started_at ?? now, now),
      })}
    </span>
  ) : job.enabled ? (
    job.finished ? (
      `${t("scheduledTasks.completed")}${last?.started_at ? ` · ${when(last.started_at)}` : ""}`
    ) : (
      `${schedule} · ${t("claw.jobs.next")} ${when(job.next_run_at) || "-"}`
    )
  ) : (
    `${t("claw.jobs.paused")} · ${schedule}`
  );
  const failed = last?.status === "failed" || Boolean(last?.retry_at);
  const problem =
    job.running || !last || !failed
      ? null
      : job.failures > 1 && !last.retry_at
        ? `${t("claw.jobs.failures", { count: job.failures })} · ${failureReason(last, t)}`
        : outcomeLabel(last, t, when);
  return (
    <div data-claw-job={job.slug}>
      <JobItem
        icon={<TopicIcon text={`${job.slug} ${job.title}`} fallback="⚙️" />}
        title={job.slug}
        status={status}
        problem={problem}
        problemTitle={last?.error ?? undefined}
        dimmed={!job.enabled || job.finished}
        open={open}
        onToggle={() => setOpen((shown) => !shown)}
        actions={
          <>
            {job.running ? (
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  openRun(job.running?.thread_id as string, job.slug)
                }
              >
                {t("claw.jobs.openLive")}
              </Button>
            ) : null}
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <button
                  type="button"
                  className={ROW_BUTTON}
                  aria-label={t("claw.jobs.more")}
                  title={t("claw.jobs.more")}
                >
                  <HugeiconsIcon
                    icon={MoreHorizontalIcon}
                    strokeWidth={1.75}
                    className="size-4"
                  />
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                align="end"
                className="app-user-menu menu-soft-surface menu-flat-destructive ring-0 w-48 font-heading rounded-[14px] border-0"
              >
                <DropdownMenuItem
                  disabled={job.running !== null}
                  onSelect={run}
                >
                  <PlayIcon strokeWidth={1.75} className="size-icon" />
                  {t("claw.jobs.run")}
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setEditing(true)}>
                  <HugeiconsIcon
                    icon={PencilEdit02Icon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                  {t("scheduledTasks.edit")}
                </DropdownMenuItem>
                {job.finished ? null : (
                  <DropdownMenuItem
                    onSelect={() =>
                      act(() =>
                        clawJobAction(
                          job.slug,
                          job.enabled ? "pause" : "resume",
                        ),
                      )
                    }
                  >
                    {job.enabled ? (
                      <HugeiconsIcon
                        icon={PauseIcon}
                        strokeWidth={1.75}
                        className="size-icon"
                      />
                    ) : (
                      <PlayIcon strokeWidth={1.75} className="size-icon" />
                    )}
                    {job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
                  </DropdownMenuItem>
                )}
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  variant="destructive"
                  onSelect={() => setConfirmDelete(true)}
                >
                  <HugeiconsIcon
                    icon={TrashIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                  {t("claw.jobs.delete")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </>
        }
      >
        <Setting
          label={t("claw.jobs.delivers")}
          hint={t("claw.jobs.deliversHint")}
        >
          <DeliverSelect
            value={job.deliver}
            onChange={(deliver) =>
              act(() => patchClawJob(job.slug, { deliver }))
            }
            className={BARE_SELECT}
          />
        </Setting>
        <Setting label={t("claw.jobs.timeLimit")}>
          <MinutesSelect
            value={job.timeout_minutes}
            choices={TIME_LIMITS}
            label={t("claw.jobs.timeLimit")}
            format={(minutes) => t("claw.jobs.minutes", { count: minutes })}
            onChange={(timeoutMinutes) =>
              act(() =>
                patchClawJob(job.slug, { timeout_minutes: timeoutMinutes }),
              )
            }
          />
        </Setting>
        <RunList slug={job.slug} latest={last} openRun={openRun} />
      </JobItem>
      {editing ? (
        <ClawJobDialog
          job={job}
          onClose={() => setEditing(false)}
          onSaved={reload}
        />
      ) : null}
      <ConfirmDestructiveDialog
        open={confirmDelete}
        onOpenChange={setConfirmDelete}
        title={t("claw.jobs.deleteConfirm", { name: job.slug })}
        description={t("claw.jobs.deleteBody")}
        confirmLabel={t("claw.jobs.delete")}
        onConfirm={() => act(() => deleteClawJob(job.slug))}
      />
    </div>
  );
}
