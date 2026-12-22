// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useEffect, useState } from "react";
import { getClawJobRuns } from "../api";
import { useClawStore } from "../store";
import type { ClawRun } from "../types";
import { outcomeLabel, useWhen, verdictDot } from "./run-labels";

const SHOWN = 4;

export function RunList({
  slug,
  latest,
  openRun,
}: {
  slug: string;
  latest: ClawRun | null;
  openRun: (threadId: string, name: string) => void;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const [runs, setRuns] = useState<ClawRun[] | null>(null);
  const [all, setAll] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a run starting, retrying or ending is the refetch trigger.
  useEffect(() => {
    let live = true;
    getClawJobRuns(slug).then(
      (result) => {
        if (!live) return;
        setRuns(result.runs);
        const named = Object.fromEntries(
          result.runs
            .filter((run) => run.thread_id)
            .map((run) => [run.thread_id as string, slug]),
        );
        useClawStore.setState((state) => ({
          runThreads: { ...state.runThreads, ...named },
        }));
      },
      () => live && setRuns([]),
    );
    return () => {
      live = false;
    };
  }, [slug, latest?.id, latest?.status, latest?.retry_at]);
  return (
    <div className="flex flex-col py-2.5 text-ui-13" data-claw-run-list={slug}>
      <span className="pb-1 text-foreground">{t("studio.tabs.history")}</span>
      {runs === null ? (
        <Spinner className="my-2 size-4" />
      ) : runs.length === 0 ? (
        <span className="py-1 text-muted-foreground">
          {t("claw.jobs.noRuns")}
        </span>
      ) : (
        (all ? runs : runs.slice(0, SHOWN)).map((run) => {
          const outcome = outcomeLabel(run, t, when);
          const text = run.outcome === "finding" ? run.message : null;
          return (
            <button
              key={run.id}
              type="button"
              disabled={!run.thread_id}
              onClick={() => openRun(run.thread_id as string, slug)}
              title={[outcome, run.message ?? run.error]
                .filter(Boolean)
                .join(" · ")}
              className="-mx-2 flex min-h-8 min-w-0 cursor-pointer items-center gap-2.5 rounded-lg px-2 text-left text-muted-foreground transition-colors enabled:hover:bg-muted enabled:hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-default"
            >
              <span
                className={cn(
                  "size-1.5 shrink-0 rounded-full",
                  verdictDot(run),
                )}
              />
              <span className="min-w-0 flex-1 truncate">{text || outcome}</span>
              <span className="shrink-0 text-ui-12 tabular-nums">
                {when(run.started_at ?? run.finished_at)}
              </span>
            </button>
          );
        })
      )}
      {runs !== null && runs.length > SHOWN ? (
        <button
          type="button"
          onClick={() => setAll((shown) => !shown)}
          className="mt-1 w-fit cursor-pointer text-ui-12 font-medium text-foreground underline-offset-2 hover:underline"
        >
          {all
            ? t("shell.navigation.showLess")
            : t("shell.navigation.showMore")}
        </button>
      ) : null}
    </div>
  );
}
