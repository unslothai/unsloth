// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// An eval while it runs, in the setup column's place, and how it ended, over the results.

import { LogPopover } from "@/components/log-popover";
import { Button } from "@/components/ui/button";
import {
  ErrorNote,
  MetaRow,
  RunningCard,
} from "@/features/benchmarks/components/bench-parts";
import { BENCH_CARD } from "@/features/benchmarks/components/bench-ui";
import { type TranslationKey, useT } from "@/i18n";
import { stripAnsi } from "@/lib/strip-ansi";
import { cn } from "@/lib/utils";
import {
  Alert02Icon,
  CancelCircleIcon,
  CheckmarkCircle01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useMemo } from "react";
import { modelName } from "../lib/score-bars";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

const PHASE_LABEL_KEY: Record<string, TranslationKey> = {
  starting: "benchmark.runPanel.starting",
  running: "benchmark.runPanel.running",
  success: "benchmark.runPanel.complete",
  error: "benchmark.runPanel.failed",
  canceled: "benchmark.runPanel.cancelled",
};

function formatDuration(s: string): string {
  const parts = s.split(":").map(Number);
  if (parts.length === 2) {
    const [m, sec] = parts;
    return m === 0 ? `${sec}s` : `${m}m ${sec}s`;
  }
  if (parts.length === 3) {
    const [h, m, sec] = parts;
    return h === 0 ? `${m}m ${sec}s` : `${h}h ${m}m ${sec}s`;
  }
  return s;
}

/** Items scored and time taken, as far as the last progress line said. */
function useRunCount(): { count: string | null; elapsed: string | null } {
  const t = useT();
  const phase = useBenchmarkRuntimeStore((s) => s.phase);
  const progressDetail = useBenchmarkRuntimeStore((s) => s.progressDetail);
  if (!progressDetail) return { count: null, elapsed: null };
  return {
    count: t("benchmark.runPanel.progressCount", {
      // The bar's last update can come before its last item.
      current: phase === "success" ? progressDetail.total : progressDetail.current,
      total: progressDetail.total,
    }),
    elapsed: progressDetail.elapsed
      ? t("benchmark.runPanel.elapsed", {
          time: formatDuration(progressDetail.elapsed),
        })
      : null,
  };
}

function RunLog(): ReactElement | null {
  const t = useT();
  const logLines = useBenchmarkRuntimeStore((s) => s.logLines);
  const logText = useMemo(
    () =>
      logLines
        .filter((e) => e.stream === "stdout" || e.stream === "stderr")
        .map((e) => stripAnsi(e.line))
        .join("\n"),
    [logLines],
  );
  if (!logText) return null;
  return (
    <LogPopover
      text={logText}
      showLabel={t("benchmark.runPanel.showLog")}
      hideLabel={t("benchmark.runPanel.hideLog")}
    />
  );
}

export function EvalRunningPanel({
  task,
  model,
  children,
}: {
  task: string | null;
  model: string | null;
  /** The settings it was started with; a run this page only found going has none to show. */
  children?: ReactNode;
}): ReactElement {
  const t = useT();
  const stage = useBenchmarkRuntimeStore((s) => s.stage);
  const progress = useBenchmarkRuntimeStore((s) => s.progressPercent);
  const eta = useBenchmarkRuntimeStore((s) => s.progressDetail?.eta);
  const stopping = useBenchmarkRuntimeStore((s) => s.cancelRequested);
  const canCancel = useBenchmarkRuntimeStore((s) => s.canCancel);
  const requestCancel = useBenchmarkRuntimeStore((s) => s.requestCancel);
  const { count, elapsed } = useRunCount();
  const doing = stage || t(progress > 0 ? PHASE_LABEL_KEY.running : PHASE_LABEL_KEY.starting);
  return (
    <RunningCard
      eyebrow={t("benchmark.runPanel.title")}
      title={task ?? doing}
      step={count ?? (task ? doing : undefined)}
      fraction={progress / 100}
      clock={
        <>
          <span>{elapsed}</span>
          <span>
            {eta && t("benchmark.runPanel.left", { time: formatDuration(eta) })}
          </span>
        </>
      }
      stopLabel={t("common.cancel")}
      stopNote={<RunLog />}
      stopping={stopping}
      onStop={canCancel ? () => void requestCancel() : undefined}
    >
      {model && (
        <MetaRow
          label={t("benchmark.history.model")}
          value={modelName(model)}
          title={model}
        />
      )}
      {children}
    </RunningCard>
  );
}

const ENDED = {
  success: { icon: CheckmarkCircle01Icon, tone: "text-emerald-500" },
  error: { icon: Alert02Icon, tone: "text-destructive" },
  canceled: { icon: CancelCircleIcon, tone: "text-muted-foreground" },
} as const;

/** How the last run ended, until it is closed or another one starts. */
export function EvalRunNote({
  onClose,
}: {
  onClose: () => void;
}): ReactElement | null {
  const t = useT();
  const phase = useBenchmarkRuntimeStore((s) => s.phase);
  const task = useBenchmarkRuntimeStore((s) => s.task);
  const error = useBenchmarkRuntimeStore((s) => s.error);
  const { count, elapsed } = useRunCount();
  if (phase !== "success" && phase !== "error" && phase !== "canceled")
    return null;
  const { icon, tone } = ENDED[phase];
  return (
    <section className={cn(BENCH_CARD, "flex flex-col gap-3 py-3 pl-5 pr-3")}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <HugeiconsIcon
          icon={icon}
          strokeWidth={1.75}
          className={cn("size-4.5 shrink-0", tone)}
        />
        <div className="flex min-w-0 flex-1 basis-48 flex-wrap items-baseline gap-x-2">
          <span className="text-ui-13 font-medium text-foreground">
            {t(PHASE_LABEL_KEY[phase])}
          </span>
          <span className="truncate text-ui-12 tabular-nums text-muted-foreground">
            {[task, count, elapsed].filter(Boolean).join(" · ")}
          </span>
        </div>
        <div className="flex shrink-0 items-center">
          <RunLog />
          <Button
            variant="ghost"
            size="sm"
            onClick={onClose}
            className="text-muted-foreground hover:text-foreground"
          >
            {t("common.close")}
          </Button>
        </div>
      </div>
      {error && <ErrorNote>{error}</ErrorNote>}
    </section>
  );
}
