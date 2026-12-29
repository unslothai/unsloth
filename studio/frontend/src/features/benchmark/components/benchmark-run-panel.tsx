// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The live run card, drawn like Config sweeps' so both tabs read the same while a run is on.

import { LogPopover } from "@/components/log-popover";
import { SectionCard } from "@/components/section-card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { useT, type TranslationKey } from "@/i18n";
import { stripAnsi } from "@/lib/strip-ansi";
import { ChartAverageIcon, StopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useMemo } from "react";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

const PHASE_LABEL_KEY: Record<string, TranslationKey> = {
  starting: "benchmark.runPanel.starting",
  running: "benchmark.runPanel.running",
  success: "benchmark.runPanel.complete",
  error: "benchmark.runPanel.failed",
  canceled: "benchmark.runPanel.cancelled",
};

function formatDuration(s: string | null | undefined): string {
  if (!s) return "--";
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

export function BenchmarkRunPanel({
  task,
  onClose,
}: {
  task?: string | null;
  onClose: () => void;
}) {
  const t = useT();
  const phase = useBenchmarkRuntimeStore((s) => s.phase);
  const error = useBenchmarkRuntimeStore((s) => s.error);
  const stage = useBenchmarkRuntimeStore((s) => s.stage);
  const logLines = useBenchmarkRuntimeStore((s) => s.logLines);
  const requestCancel = useBenchmarkRuntimeStore((s) => s.requestCancel);
  const progress = useBenchmarkRuntimeStore((s) => s.progressPercent);
  const progressDetail = useBenchmarkRuntimeStore((s) => s.progressDetail);

  const isTerminal =
    phase === "success" || phase === "error" || phase === "canceled";
  const isActive = phase === "starting" || phase === "running";
  const phaseLabel = isTerminal
    ? PHASE_LABEL_KEY[phase]
    : progress > 0
      ? PHASE_LABEL_KEY.running
      : PHASE_LABEL_KEY.starting;
  const lines = useMemo(
    () => logLines.filter((e) => e.stream === "stdout" || e.stream === "stderr"),
    [logLines],
  );
  const logText = useMemo(() => lines.map((e) => stripAnsi(e.line)).join("\n"), [lines]);

  return (
    <SectionCard
      icon={<HugeiconsIcon icon={ChartAverageIcon} className="size-5" />}
      title={
        task
          ? `${t("benchmark.runPanel.title")} · ${task}`
          : t("benchmark.runPanel.title")
      }
      description={(isActive && stage) || t(phaseLabel)}
      className="shadow-border border border-border/60 bg-card/90 ring-0"
      headerAction={
        isActive ? (
          <Button
            variant="destructive"
            size="sm"
            onClick={() => void requestCancel()}
            className="h-8 rounded-full px-3.5 text-xs shadow-sm"
          >
            <HugeiconsIcon icon={StopIcon} className="size-3" />
            {t("common.cancel")}
          </Button>
        ) : isTerminal ? (
          <Button
            variant="ghost"
            size="sm"
            onClick={onClose}
            className="h-8 rounded-full px-3.5 text-xs"
          >
            {t("common.close")}
          </Button>
        ) : undefined
      }
    >
      <div className="flex flex-col gap-2">
        {/* Always there, so the card keeps its height from start to finish. */}
        <div className="flex min-h-7 items-center gap-2 text-xs tabular-nums text-muted-foreground">
          {progressDetail && (
            <span className="min-w-0 truncate">
              {t("benchmark.runPanel.progressCount", {
                // The bar's last update can come before its last item.
                current: phase === "success" ? progressDetail.total : progressDetail.current,
                total: progressDetail.total,
              })}
              {" · "}
              {t("benchmark.runPanel.elapsed", {
                time: formatDuration(progressDetail.elapsed),
              })}
              {isActive &&
                ` · ${t("benchmark.runPanel.left", { time: formatDuration(progressDetail.eta) })}`}
            </span>
          )}
          <span className="ml-auto">{Math.round(progress)}%</span>
          {lines.length > 0 && (
            <LogPopover
              text={logText}
              showLabel={t("benchmark.runPanel.showLog")}
              hideLabel={t("benchmark.runPanel.hideLog")}
            />
          )}
        </div>
        <Progress
          value={progress}
          className="h-2 bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]"
        />
        {error && (
          <p className="rounded-xl bg-destructive/10 px-3 py-2 text-ui-12 text-destructive">
            {error}
          </p>
        )}
      </div>
    </SectionCard>
  );
}
