// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { PlayGlyph } from "@/lib/play-icon";
import { Settings01Icon, ViewIcon } from "@hugeicons/core-free-icons";
import { type ReactElement, useState } from "react";
import { clawJobAction, patchClawSettings } from "../api";
import type { ClawJobs, ClawSettings } from "../types";
import { HeartbeatDialog } from "./heartbeat-dialog";
import { JobItem, MenuRow, StopRunRow, runFailed, runWaits, useJobActions } from "./job-item";
import { JobModel } from "./job-model";
import { RunningLabel, outcomeLabel, useWhen } from "./run-labels";
import { RunHistory, RunHistoryDialog } from "./run-list";

export function HeartbeatItem({
  beat,
  reload,
}: {
  beat: ClawJobs["heartbeat"];
  reload: () => void;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const { act, openRun } = useJobActions(reload);
  const [editing, setEditing] = useState(false);
  const [history, setHistory] = useState(false);
  const patch = (heartbeat: Partial<ClawSettings["heartbeat"]>) =>
    act(() => patchClawSettings({ heartbeat }));
  const run = () => act(() => clawJobAction("heartbeat", "run"));
  const last = beat.last_run;
  const failed = beat.enabled && !beat.running && runFailed(last);
  const title = t("claw.jobs.heartbeat");
  return (
    <div data-claw-heartbeat="">
      <JobItem
        icon={
          <span className="text-ui-20 leading-none" aria-hidden={true}>
            💓
          </span>
        }
        title={title}
        status={
          beat.running ? (
            <RunningLabel>{t("claw.jobs.outcome.running")}</RunningLabel>
          ) : beat.enabled && last && runWaits(last) ? (
            outcomeLabel(last, t, when)
          ) : failed ? (
            last?.retry_at ? (
              outcomeLabel(last, t, when)
            ) : (
              t("claw.jobs.lastFailed")
            )
          ) : beat.enabled ? (
            <>
              {t("claw.jobs.everyMinutes", { minutes: beat.every_minutes })}
              <JobModel job={beat} />
            </>
          ) : (
            t("claw.jobs.heartbeatOff")
          )
        }
        failed={failed}
        failure={last ? outcomeLabel(last, t, when) : undefined}
        dimmed={!beat.enabled}
        onOpen={() => setEditing(true)}
        menu={
          <>
            {beat.running ? (
              <MenuRow
                icon={ViewIcon}
                label={t("claw.jobs.openLive")}
                onSelect={() =>
                  openRun(beat.running?.thread_id as string, "heartbeat")
                }
              />
            ) : (
              <MenuRow
                icon={PlayGlyph}
                label={t("claw.jobs.run")}
                onSelect={run}
              />
            )}
            <StopRunRow run={last} onSelect={() => act(() => clawJobAction("heartbeat", "stop"))} />
            <MenuRow
              icon={Settings01Icon}
              label={t("claw.tabs.settings")}
              onSelect={() => setEditing(true)}
            />
            <RunHistory slug="heartbeat" openRun={openRun} onViewAll={() => setHistory(true)} />
          </>
        }
        action={
          <Switch
            checked={beat.enabled}
            onCheckedChange={(enabled) => patch({ enabled })}
            aria-label={title}
          />
        }
      />
      {history ? (
        <RunHistoryDialog slug="heartbeat" title={title} openRun={openRun} onClose={() => setHistory(false)} />
      ) : null}
      {editing ? (
        <HeartbeatDialog
          beat={beat}
          patch={patch}
          onRetry={run}
          onClose={() => setEditing(false)}
        />
      ) : null}
    </div>
  );
}
