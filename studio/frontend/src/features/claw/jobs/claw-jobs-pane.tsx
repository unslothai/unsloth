// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { browserTimeZone } from "@/lib/time-format";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import { getClawJobs } from "../api";
import { useAskClaw } from "../chat/use-ask-claw";
import { useClawView } from "../chat/use-claw-view";
import { CARD_FILL, SETTINGS_CARD } from "../settings/settings-ui";
import { onClawEffect, useClawStore } from "../store";
import type { ClawJobs } from "../types";
import { ClawJobDialog } from "./claw-job-dialog";
import { HeartbeatItem } from "./heartbeat-item";
import { JobRow } from "./job-row";

export function ClawJobsPane(): ReactElement {
  const t = useT();
  const zone = useClawStore((state) => state.status?.timezone);
  const name =
    useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const { setPane } = useClawView();
  const ask = useAskClaw();
  const creating = useClawStore((state) => state.newJobOpen);
  const setCreating = (newJobOpen: boolean) =>
    useClawStore.setState({ newJobOpen });
  const [data, setData] = useState<ClawJobs | null>(null);
  const [failed, setFailed] = useState(false);
  const load = useCallback(() => {
    getClawJobs().then(
      (next) => {
        setData(next);
        setFailed(false);
      },
      () => setFailed(true),
    );
  }, []);
  useEffect(() => {
    load();
    const timer = window.setInterval(load, 15_000);
    const off = onClawEffect((effect) => {
      if (
        effect.kind === "jobsChanged" ||
        effect.kind === "settingsChanged" ||
        effect.kind === "turnFinished"
      )
        load();
    });
    return () => {
      window.clearInterval(timer);
      off();
    };
  }, [load]);
  if (!data) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-sm text-muted-foreground">
        {failed ? (
          <span className="flex flex-col items-center gap-3">
            {t("claw.jobs.loadFailed")}
            <Button size="sm" variant="outline" onClick={load}>
              {t("scheduledTasks.retry")}
            </Button>
          </span>
        ) : (
          <Spinner className="size-5" />
        )}
      </div>
    );
  }
  const example = t("claw.jobs.emptyExample");
  return (
    <div
      className="mx-auto flex w-full max-w-[calc(44rem*var(--ui-space-scale,1))] flex-col px-5 pb-10"
      data-claw-pane="jobs"
    >
      <div className="mb-2 flex min-h-8 items-center justify-between gap-3">
        <h2>
          <button
            type="button"
            onClick={() => setPane("chat")}
            aria-label={`${t("browser.back")}: ${t("claw.panel.activity")}`}
            title={t("claw.panel.activity")}
            className="-ml-2 flex cursor-pointer items-center gap-1.5 rounded-full py-1 pr-3 pl-1.5 text-ui-15 text-muted-foreground transition-colors hover:bg-nav-surface-hover hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            data-claw-jobs-back=""
          >
            <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={2} className="size-4 rtl:rotate-180" />
            {t("scheduledTasks.title")}
          </button>
        </h2>
        <Button
          size="sm"
          variant="outline"
          onClick={() => setCreating(true)}
          data-claw-new-job=""
        >
          <HugeiconsIcon
            icon={PlusSignIcon}
            strokeWidth={2}
            className="size-4"
          />
          {t("claw.jobs.newJob")}
        </Button>
      </div>
      {creating ? (
        <ClawJobDialog
          job={null}
          taken={data.jobs.map((job) => job.slug)}
          onClose={() => setCreating(false)}
          onSaved={load}
        />
      ) : null}
      {data.jobs.length === 0 ? (
        <div
          className="flex flex-col items-center gap-3 px-3 py-10 text-center text-ui-13"
          data-claw-jobs-empty=""
        >
          <p className="text-muted-foreground">
            {t("claw.jobs.empty", { name })}
          </p>
          <button
            type="button"
            className={`max-w-sm cursor-pointer rounded-2xl ${CARD_FILL} px-4 py-3 text-foreground transition-colors hover:bg-muted`}
            onClick={() => ask(example)}
          >
            {example}
          </button>
        </div>
      ) : null}
      <div className={SETTINGS_CARD}>
        {data.jobs.map((job) => (
          <JobRow key={job.slug} job={job} reload={load} />
        ))}
        <HeartbeatItem beat={data.heartbeat} reload={load} />
      </div>
      {data.jobs.length > 0 && zone && zone !== browserTimeZone() ? (
        <p className="px-3 pt-3 text-ui-12 text-muted-foreground">
          {t("claw.jobs.timesIn", { zone, name })}{" "}
          <button
            type="button"
            onClick={() => setPane("settings")}
            className="cursor-pointer font-medium text-foreground underline-offset-2 hover:underline"
          >
            {t("claw.jobs.changeZone")}
          </button>
        </p>
      ) : null}
    </div>
  );
}
