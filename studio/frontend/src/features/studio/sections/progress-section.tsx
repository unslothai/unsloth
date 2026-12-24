// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SectionCard } from "@/components/section-card";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Progress } from "@/components/ui/progress";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import { MLX_OPTIMIZER_OPTIONS, OPTIMIZER_OPTIONS } from "@/config/training";
import { useIsAccountOwner } from "@/features/auth";
import { setTrainingCompareHandoff } from "@/features/chat";
import { tryFineTuneInDecisionApi } from "@/features/settings";
import {
  getTrainingMethodLabel,
  type TrainingViewData,
  useDuplicateTrainingRun,
  useTrainingActions,
  useTrainingConfigStore,
  useTrainingRuntimeStore,
} from "@/features/training";
import { formatTemperature } from "@/components/monitor-details";
import { useTemperatureUnit } from "@/lib/temperature-unit";
import { useGpuUtilization } from "@/hooks";
import type { RunParallelInfo } from "@/features/training/types/parallel";
import type { GpuUtilization } from "@/hooks/use-gpu-utilization";
import { type TranslationKey, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  Alert02Icon,
  ChartAverageIcon,
  Clock01Icon,
  DashboardSpeed01Icon,
  GpuIcon,
  Notebook01Icon,
  RamMemoryIcon,
  TaskDone01Icon,
  TemperatureIcon,
  Timer01Icon,
  ZapIcon,
} from "@hugeicons/core-free-icons";
import { FolderExportIcon } from "@/lib/folder-icons";
import { StopIcon } from "@/lib/media-control-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Link, useNavigate } from "@tanstack/react-router";
import { type ReactElement, type ReactNode, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ChartSettingsSheet } from "./charts/chart-settings-sheet";
import {
  etaStepsPerSecond,
  formatDuration,
  formatNumber,
  phaseColors,
  sessionEtaSeconds,
  sessionStepsPerSecond,
} from "./progress-section-lib";
import type { RunConfigOverride } from "./run-config-override";
import { RankMemoryStrip, RunParallelChip } from "./run-parallel";

type ConfigGroup = {
  section: string;
  rows: [string, string | number | null | undefined][];
};

const phaseLabelKeys = {
  idle: "studio.progress.phase.idle",
  downloading_model: "studio.progress.phase.downloadingModel",
  downloading_dataset: "studio.progress.phase.downloadingDataset",
  loading_model: "studio.progress.phase.loadingModel",
  loading_dataset: "studio.progress.phase.loadingDataset",
  configuring: "studio.progress.phase.configuring",
  training: "studio.progress.phase.training",
  finalizing: "studio.progress.phase.finalizing",
  training_drafter: "studio.progress.phase.trainingDrafter",
  completed: "studio.progress.phase.completed",
  error: "studio.progress.phase.error",
  stopped: "studio.progress.phase.stopped",
} satisfies Record<TrainingViewData["phase"], TranslationKey>;

function configRow(
  label: string,
  value: string | number | null | undefined,
): [string, string | number | null | undefined] {
  return [label, value];
}

interface ProgressSectionProps {
  data: TrainingViewData;
  isHistorical?: boolean;
  configOverride?: RunConfigOverride;
  runId?: string | null;
}

export function ProgressSection({
  data,
  isHistorical = false,
  configOverride,
  runId,
}: ProgressSectionProps): ReactElement {
  const t = useT();
  const navigate = useNavigate();
  const platformDeviceType = usePlatformStore((s) => s.deviceType);
  const isOwner = useIsAccountOwner();
  const trainingMethodLabel = getTrainingMethodLabel(data.trainingMethod);

  const config = useTrainingConfigStore(
    useShallow((state) => ({
      epochs: state.epochs,
      batchSize: state.batchSize,
      learningRate: state.learningRate,
      maxSteps: state.maxSteps,
      contextLength: state.contextLength,
      warmupSteps: state.warmupSteps,
      optimizerType: state.optimizerType,
      loraRank: state.loraRank,
      loraAlpha: state.loraAlpha,
      loraDropout: state.loraDropout,
      loraVariant: state.loraVariant,
    })),
  );

  const [stopDialogOpen, setStopDialogOpen] = useState(false);
  const [stopRequestedLocal, setStopRequestedLocal] = useState(false);
  const [enablingDecisionApi, setEnablingDecisionApi] = useState(false);

  const stopRequested = data.isTrainingRunning && stopRequestedLocal;
  const metricColumns =
    5 + (data.projectName ? 1 : 0) + (data.datasetName ? 1 : 0);

  const pct =
    data.totalSteps > 0
      ? Math.min(
        100,
        Math.max(
          0,
          Math.round((data.currentStep / data.totalSteps) * 100),
        ),
      )
      : Math.round(data.progressPercent);

  const isDrafter = data.phase === "training_drafter";
  // Older status APIs retain the last training counters while saving the drafter.
  const drafter = data.message.endsWith(": saving") ? null : data.drafterProgress;
  const drafterCompleted = drafter?.completed_prompts ?? drafter?.step;
  const drafterTotal = drafter?.total_prompts ?? drafter?.total_steps;
  const drafterPercent = drafterCompleted != null && drafterTotal != null && drafterTotal > 0
    ? Math.min(100, Math.floor((drafterCompleted / drafterTotal) * 100))
    : null;

  const elapsed = data.elapsedSeconds;
  const sessionStartStep = data.sessionStartStep ?? 0;
  const derivedEta =
    sessionStartStep > 0
      ? sessionEtaSeconds(
        data.currentStep,
        sessionStartStep,
        data.totalSteps,
        elapsed,
      )
      : elapsed != null && pct > 0
        ? Math.round((elapsed * (100 - pct)) / Math.max(pct, 1))
        : null;
  const eta = data.etaSeconds ?? derivedEta;

  const stepsPerSecond =
    etaStepsPerSecond(data.currentStep, data.totalSteps, data.etaSeconds) ??
    sessionStepsPerSecond(data.currentStep, sessionStartStep, elapsed);
  const showHalfwayHint =
    data.phase === "training" && pct >= 50 && pct < 100;
  const showCompletedHint = data.phase === "completed" && !data.isDecision;
  const handleCompareInChat = async () => {
    setTrainingCompareHandoff(data.modelName, data.outputDir);
    await navigate({ to: "/chat" });
  };

  const exportRunName = data.outputDir
    ? (data.outputDir.replace(/[/\\]+$/, "").split(/[/\\]/).pop() || null)
    : null;
  const hasFinishedOutput =
    !data.isTrainingRunning &&
    !!exportRunName &&
    !data.resumedLater &&
    data.artifactsAvailable !== false &&
    (data.phase === "completed" || data.phase === "stopped");
  const canExportGguf = hasFinishedOutput && !data.isDecision;
  const canUseInDecisionApi = hasFinishedOutput && !!data.isDecision && isOwner;
  const handleExportGguf = () => {
    if (!exportRunName) return;
    void navigate({ to: "/export", search: { run: exportRunName } });
  };
  const handleUseInDecisionApi = async () => {
    if (!exportRunName) {
      return;
    }
    setEnablingDecisionApi(true);
    try {
      await tryFineTuneInDecisionApi(exportRunName);
      toast.success(
        t("studio.progress.decisionApiEnabled", { name: exportRunName }),
      );
    } catch (error) {
      toast.error(t("studio.progress.decisionApiFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setEnablingDecisionApi(false);
    }
  };

  const stoppedLoss = getDisplayMetric(
    data.isTrainingRunning,
    data.currentLoss,
    data.lossHistory,
  );
  const stoppedLr = getDisplayMetric(
    data.isTrainingRunning,
    data.currentLearningRate,
    data.lrHistory,
  );
  const stoppedGradNorm = data.isTrainingRunning
    ? data.currentGradNorm
    : (lastValue(data.gradNormHistory) ?? data.currentGradNorm);

  // History shows blanks, never form values.
  const cfg = configOverride ?? (isHistorical ? undefined : config);
  const cfgEpochs = cfg?.epochs;
  const cfgBatchSize = cfg?.batchSize;
  const cfgLearningRate = cfg?.learningRate;
  const cfgMaxSteps = cfg?.maxSteps;
  const cfgContextLength = cfg?.contextLength;
  const cfgWarmupSteps = cfg?.warmupSteps;
  const cfgOptimizerType = cfg?.optimizerType;
  const cfgLoraRank = cfg?.loraRank;
  const cfgLoraAlpha = cfg?.loraAlpha;
  const cfgLoraDropout = cfg?.loraDropout;
  const cfgLoraVariant = cfg?.loraVariant;

  // On Mac the MLX backend runs CUDA optimizers as AdamW.
  const effectiveOptimizer =
    platformDeviceType === "mac" &&
    OPTIMIZER_OPTIONS.some((o) => o.value === cfgOptimizerType) &&
    !MLX_OPTIMIZER_OPTIONS.some((o) => o.value === cfgOptimizerType)
      ? "adamw"
      : cfgOptimizerType;
  const optimizerLabel =
    [...OPTIMIZER_OPTIONS, ...MLX_OPTIMIZER_OPTIONS].find(
      (o) => o.value === effectiveOptimizer,
    )?.label ?? effectiveOptimizer;

  const configItems: ConfigGroup[] = [
    {
      section: t("studio.progress.hyperparams"),
      rows: [
        configRow(t("studio.progress.epochs"), cfgEpochs),
        configRow(t("studio.progress.batchSize"), cfgBatchSize),
        configRow(t("studio.progress.learningRate"), cfgLearningRate),
        ...(data.isDecision
          ? []
          : [configRow(t("studio.progress.optimizer"), optimizerLabel)]),
        configRow(t("studio.progress.maxSteps"), cfgMaxSteps),
        ...(data.isDecision
          ? []
          : [configRow(t("studio.progress.contextLength"), cfgContextLength)]),
        configRow(t("studio.progress.warmupSteps"), cfgWarmupSteps),
      ],
    },
    ...(data.trainingMethod !== "full"
      ? [
        {
          section: "LoRA",
          rows: [
            configRow(t("studio.progress.rank"), cfgLoraRank),
            configRow(t("studio.progress.alpha"), cfgLoraAlpha),
            configRow(t("studio.progress.dropout"), cfgLoraDropout),
            ...(data.isDecision
              ? []
              : [configRow(t("studio.progress.variant"), cfgLoraVariant)]),
          ],
        },
      ]
      : []),
  ];

  return (
    <SectionCard
      icon={<HugeiconsIcon icon={ChartAverageIcon} className="size-5" />}
      title={t("studio.progress.title")}
      description={data.message || t("studio.progress.liveMetrics")}
      accent="emerald"
      className="shadow-border border border-border/60 bg-card/90 ring-0 backdrop-blur-sm"
      headerAction={
        <div className="flex items-center gap-2">
          {canExportGguf && (
            <Button
              size="sm"
              variant="outline"
              className="gap-1.5 text-xs"
              onClick={handleExportGguf}
            >
              <HugeiconsIcon icon={FolderExportIcon} className="size-3.5" />
              {t("studio.progress.exportGguf")}
            </Button>
          )}
          {canUseInDecisionApi && (
            <Button
              size="sm"
              variant="outline"
              className="gap-1.5 text-xs"
              disabled={enablingDecisionApi}
              onClick={handleUseInDecisionApi}
            >
              <HugeiconsIcon icon={TaskDone01Icon} className="size-3.5" />
              {t("studio.progress.useInDecisionApi")}
            </Button>
          )}
          {isHistorical ? (
            <ConfigPopoverButton configItems={configItems} runId={runId} />
          ) : (
            <LiveTrainingHeaderActions
              runId={runId}
              configItems={configItems}
              isTrainingRunning={data.isTrainingRunning}
              onOpenStopDialog={setStopDialogOpen}
              stopDialogOpen={stopDialogOpen}
              stopRequested={stopRequested}
              onSetStopRequested={setStopRequestedLocal}
            />
          )}
        </div>
      }
    >
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1.2fr)_minmax(18rem,0.8fr)]">
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`rounded-full border border-transparent px-2.5 py-1 text-ui-10 font-semibold ${phaseColors[data.phase]}`}
            >
              {t(phaseLabelKeys[data.phase])}
            </span>
            {data.projectName && (
              <span className="rounded-full border border-border/60 px-2.5 py-1 text-ui-10 font-medium text-foreground/80">
                {data.projectName}
              </span>
            )}
            {data.parallel && <RunParallelChip parallel={data.parallel} />}
            {!isDrafter && (
              <span className="text-ui-10 tabular-nums text-muted-foreground">
                {t("studio.progress.epoch", {
                  value: formatNumber(data.currentEpoch, 2),
                })}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-baseline justify-between">
              {isDrafter ? (
                <>
                  <span />
                  <span aria-hidden="true" className="text-sm font-semibold tabular-nums">
                    {drafterPercent !== null ? `${drafterPercent}%` : "\u00a0"}
                  </span>
                </>
              ) : (
                <>
                  <span className="text-sm font-semibold tabular-nums">
                    {t("studio.progress.stepProgress", {
                      current: data.currentStep,
                      total: data.totalSteps || "--",
                    })}
                  </span>
                  <span className="text-sm font-semibold tabular-nums">{pct}%</span>
                </>
              )}
            </div>
            <Progress
              aria-label={isDrafter ? data.message : t("studio.progress.title")}
              value={isDrafter ? drafterPercent : pct}
              indeterminate={isDrafter && drafterPercent === null}
              className={cn(
                "h-2.5 bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]",
                data.phase === "training" && "[&>div]:animate-none",
              )}
            />
          </div>

          {(!isHistorical || hasFinishedOutput) && (
            <MilestoneCallout
              showCompletedHint={showCompletedHint}
              showHalfwayHint={!isHistorical && showHalfwayHint}
              onCompareInChat={handleCompareInChat}
              exportRunName={hasFinishedOutput ? exportRunName : null}
            />
          )}

          {data.error && (
            <p className="rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-red-500 leading-relaxed">
              {data.error}
            </p>
          )}

          {data.warnings.length > 0 && (
            <div
              aria-live="polite"
              className="flex gap-2 rounded-lg border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-xs leading-relaxed text-amber-700 dark:text-amber-300"
            >
              <HugeiconsIcon
                icon={Alert02Icon}
                className="mt-0.5 size-4 shrink-0"
              />
              <ul className="min-w-0 space-y-1">
                {data.warnings.map((warning) => (
                  <li key={warning} className="break-words">
                    {warning}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div
            className={cn(
              "grid gap-x-4 gap-y-3 pt-1 sm:grid-cols-2",
              !isDrafter &&
                (metricColumns === 7
                  ? "xl:grid-cols-7"
                  : metricColumns === 6
                    ? "xl:grid-cols-6"
                    : "xl:grid-cols-5"),
            )}
          >
            {!isDrafter && (
              <>
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <div className="cursor-help min-w-0">
                      <MetricStat
                        label={t("studio.progress.loss")}
                        valueClassName="text-2xl font-bold tracking-tight"
                      >
                        {stoppedLoss != null ? stoppedLoss.toFixed(4) : "--"}
                      </MetricStat>
                    </div>
                  </TooltipTrigger>
                  <TooltipContent className="max-w-[calc(260px*var(--ui-space-scale,1))] p-3">
                    <p className="font-medium mb-1 text-xs">{t("studio.charts.trainingLoss")}</p>
                    <p className="text-xs/relaxed font-normal text-muted-foreground">
                      {t("studio.progress.trainingLossTooltip")}
                    </p>
                  </TooltipContent>
                </Tooltip>
                <MetricStat label={t("studio.progress.lr")}>{stoppedLr != null ? stoppedLr.toExponential(2) : "--"}</MetricStat>
                <MetricStat label={t("studio.progress.gradNorm")}>
                  {formatNumber(stoppedGradNorm, 3)}
                </MetricStat>
                {data.projectName && (
                  <MetricStat label={t("studio.progress.project")} valueClassName="truncate">
                    {data.projectName}
                  </MetricStat>
                )}
              </>
            )}
            <MetricStat
              label={t("studio.progress.model")}
              valueClassName="truncate"
              title={data.modelName || "--"}
            >
              {data.modelName || "--"}
            </MetricStat>
            {data.datasetName && (
              <MetricStat label={t("studio.progress.dataset")} valueClassName="truncate" title={data.datasetName}>
                {data.datasetName}
              </MetricStat>
            )}
            <MetricStat label={t("studio.progress.method")}>
              {trainingMethodLabel}
            </MetricStat>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <span className="flex items-center gap-1">
              <HugeiconsIcon icon={Clock01Icon} className="size-3" />
              {t("studio.progress.elapsed", { value: formatDuration(elapsed) })}
            </span>
            {!isDrafter && (
              <>
                {!isHistorical && (
                  <span className="flex items-center gap-1">
                    <HugeiconsIcon icon={Timer01Icon} className="size-3" />
                    {t("studio.progress.eta", { value: formatDuration(eta) })}
                  </span>
                )}
                <span className="flex items-center gap-1">
                  <HugeiconsIcon icon={GpuIcon} className="size-3" />
                  {stepsPerSecond == null
                    ? t("studio.progress.noStepsPerSecond")
                    : t("studio.progress.stepsPerSecond", {
                      value: stepsPerSecond.toFixed(2),
                    })}
                </span>
                {data.currentNumTokens != null && (
                  <span>{t("studio.progress.tokens", { value: data.currentNumTokens })}</span>
                )}
              </>
            )}
          </div>
        </div>

        {!isHistorical && (
          <LiveGpuPanel
            isTrainingRunning={data.isTrainingRunning}
            parallel={data.parallel ?? null}
          />
        )}
      </div>
    </SectionCard>
  );
}

function LiveGpuPanel({
  isTrainingRunning,
  parallel,
}: {
  isTrainingRunning: boolean;
  parallel: RunParallelInfo | null;
}): ReactElement {
  const t = useT();
  const temperatureUnit = useTemperatureUnit();
  // null: follow the run's first GPU until the user picks one.
  const [selectedGpu, setSelectedGpu] = useState<number | null>(null);
  const gpuData = useGpuUtilization(isTrainingRunning);
  const gpus: GpuUtilization[] =
    Array.isArray(gpuData?.devices) && gpuData.devices.length > 0
      ? gpuData.devices
      : gpuData && Object.keys(gpuData).length > 0
        ? [gpuData]
        : [];

  const gpuCount = gpus.length;
  const runGpu = parallel?.gpuIds.length
    ? gpus.findIndex((device) => device.index === parallel.gpuIds[0])
    : -1;
  const wanted = selectedGpu ?? Math.max(runGpu, 0);
  const selectedGpuIndex = wanted >= 0 && wanted < gpuCount ? wanted : 0;
  const currentGpu: Partial<GpuUtilization> = gpus[selectedGpuIndex] || {};

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <p className="text-xs font-medium text-muted-foreground">
            {t("studio.progress.gpuMonitor")}
          </p>
          {gpuCount > 1 && (
            <select
              value={selectedGpuIndex}
              onChange={(e) => setSelectedGpu(Number(e.target.value))}
              // At the 16px coarse-pointer floor a 24px box clips descenders, and a long
              // device name widens the row past the viewport.
              className="h-6 cursor-pointer rounded-full border border-border bg-popover px-1.5 py-0.5 text-ui-11 text-popover-foreground outline-none hover:bg-muted focus:border-ring transition-colors font-medium appearance-none pointer-coarse:h-auto pointer-coarse:min-w-0 pointer-coarse:max-w-full"
              title="Select GPU"
            >
              {gpus.map((device, index) => (
                <option
                  key={device.index ?? index}
                  value={index}
                  className="bg-popover text-popover-foreground dark:bg-zinc-900 dark:text-zinc-100"
                >
                  GPU {device.visible_ordinal ?? index} - {device.backend} ({device.vram_total_gb ? `${Math.round(device.vram_total_gb)}GiB` : "N/A"})
                </option>
              ))}
            </select>
          )}
        </div>
        <span className="flex items-center gap-1.5 text-ui-11 text-muted-foreground">
          <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
          {t("studio.progress.live")}
        </span>
      </div>
      {parallel && <RankMemoryStrip parallel={parallel} devices={gpus} />}
      <div className="grid grid-cols-2 gap-2.5">
        <GpuStat
          label={t("studio.progress.utilization")}
          icon={<HugeiconsIcon icon={DashboardSpeed01Icon} className="size-3.5" />}
          value={
            currentGpu.gpu_utilization_pct != null
              ? `${currentGpu.gpu_utilization_pct}%`
              : "--"
          }
          pct={currentGpu.gpu_utilization_pct ?? 0}
        />
        <GpuStat
          label={t("studio.progress.temperature")}
          icon={<HugeiconsIcon icon={TemperatureIcon} className="size-3.5" />}
          value={
            currentGpu.temperature_c != null
              ? formatTemperature(currentGpu.temperature_c, temperatureUnit)
              : "--"
          }
          pct={currentGpu.temperature_c ?? 0}
          max={100}
        />
        <GpuStat
          label={t("studio.progress.vram")}
          icon={<HugeiconsIcon icon={RamMemoryIcon} className="size-3.5" />}
          value={
            currentGpu.vram_used_gb != null && currentGpu.vram_total_gb != null
              ? `${currentGpu.vram_used_gb} / ${currentGpu.vram_total_gb} GiB`
              : "--"
          }
          pct={currentGpu.vram_utilization_pct ?? 0}
        />
        <GpuStat
          label={t("studio.progress.power")}
          icon={<HugeiconsIcon icon={ZapIcon} className="size-3.5" />}
          value={
            currentGpu.power_draw_w != null
              ? currentGpu.power_limit_w != null
                ? `${currentGpu.power_draw_w} / ${currentGpu.power_limit_w} W`
                : `${currentGpu.power_draw_w} W`
              : "--"
          }
          pct={currentGpu.power_utilization_pct ?? 0}
        />
      </div>
    </div>
  );
}

function LiveTrainingHeaderActions({
  runId,
  configItems,
  isTrainingRunning,
  onOpenStopDialog,
  stopDialogOpen,
  stopRequested,
  onSetStopRequested,
}: {
  runId?: string | null;
  configItems: ConfigGroup[];
  isTrainingRunning: boolean;
  onOpenStopDialog: (open: boolean) => void;
  stopDialogOpen: boolean;
  stopRequested: boolean;
  onSetStopRequested: (v: boolean) => void;
}): ReactElement {
  const { stopTrainingRun } = useTrainingActions();

  const requestStop = async (saveCheckpoint: boolean) => {
    onSetStopRequested(true);
    onOpenStopDialog(false);
    useTrainingRuntimeStore.getState().setStopRequested(true);
    try {
      const ok = await stopTrainingRun(saveCheckpoint);
      if (!ok) {
        onSetStopRequested(false);
      }
    } catch {
      onSetStopRequested(false);
    }
  };

  return (
    <TrainingHeaderActions
      runId={runId}
      configItems={configItems}
      isTrainingRunning={isTrainingRunning}
      onOpenStopDialog={onOpenStopDialog}
      onRequestStop={requestStop}
      stopDialogOpen={stopDialogOpen}
      stopRequested={stopRequested}
    />
  );
}

function ConfigPopoverButton({
  runId,
  configItems,
}: {
  runId?: string | null;
  configItems: ConfigGroup[];
}): ReactElement {
  const t = useT();
  const { duplicate, disabled } = useDuplicateTrainingRun();
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          className="rounded-full text-muted-foreground hover:bg-muted hover:text-foreground"
          aria-label={t("studio.progress.openConfig")}
        >
          <HugeiconsIcon icon={Notebook01Icon} className="size-4" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-72" align="end">
        <div className="flex flex-col gap-3">
          <p className="text-xs font-semibold">{t("studio.progress.configLabel")}</p>
          {configItems.map((group) => (
            <div key={group.section} className="flex flex-col gap-1">
              <p className="text-ui-11 font-semibold text-muted-foreground">
                {group.section}
              </p>
              {group.rows.map(([label, value]) => (
                <div key={label} className="flex justify-between text-xs">
                  <span className="text-muted-foreground">{label}</span>
                  <span className="font-medium tabular-nums">
                    {value == null || value === "" ? "--" : String(value)}
                  </span>
                </div>
              ))}
            </div>
          ))}
          {runId && (
            <Button
              variant="outline"
              size="sm"
              disabled={disabled}
              onClick={() => void duplicate(runId)}
            >
              {t("common.duplicate")}
            </Button>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

function TrainingHeaderActions({
  runId,
  configItems,
  isTrainingRunning,
  onOpenStopDialog,
  onRequestStop,
  stopDialogOpen,
  stopRequested,
}: {
  runId?: string | null;
  configItems: ConfigGroup[];
  isTrainingRunning: boolean;
  onOpenStopDialog: (open: boolean) => void;
  onRequestStop: (saveCheckpoint: boolean) => Promise<void>;
  stopDialogOpen: boolean;
  stopRequested: boolean;
}): ReactElement {
  const t = useT();
  return (
    <div className="flex items-center gap-2">
      <ConfigPopoverButton configItems={configItems} runId={runId} />
      <ChartSettingsSheet />
      <AlertDialog open={stopDialogOpen} onOpenChange={onOpenStopDialog}>
        <Button
          data-tour="studio-training-stop"
          variant="destructive"
          size="sm"
          className={cn(
            "rounded-full text-xs shadow-sm",
            stopRequested ? "cursor-not-allowed opacity-60" : "cursor-pointer",
            !isTrainingRunning && !stopRequested && "hidden",
          )}
          onClick={() => onOpenStopDialog(true)}
          disabled={!isTrainingRunning || stopRequested}
        >
          <HugeiconsIcon icon={StopIcon} className="size-3" />
          {stopRequested ? t("studio.training.stopping") : t("studio.training.stopAction")}
        </Button>
        <AlertDialogContent
          className="w-max max-w-[95vw]"
          overlayClassName="bg-background/40"
        >
          <AlertDialogHeader>
            <AlertDialogTitle>{t("studio.training.stopTitle")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("studio.training.stopDescription")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("studio.training.continueAction")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => onRequestStop(false)}
            >
              {t("studio.training.cancelAction")}
            </AlertDialogAction>
            <AlertDialogAction onClick={() => onRequestStop(true)}>
              {t("studio.training.stopAndSave")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

function MilestoneCallout({
  showCompletedHint,
  showHalfwayHint,
  onCompareInChat,
  exportRunName,
}: {
  showCompletedHint: boolean;
  showHalfwayHint: boolean;
  onCompareInChat: () => Promise<void>;
  exportRunName: string | null;
}): ReactElement | null {
  const t = useT();
  if (!(showHalfwayHint || showCompletedHint)) {
    return null;
  }

  return (
    <div className="corner-squircle rounded-lg border border-border/60 bg-muted/30 px-3 py-2.5">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          {!showCompletedHint && (
            <p className="text-ui-11 font-medium text-muted-foreground">
              {t("studio.training.milestone")}
            </p>
          )}
          <p
            className={cn(
              "text-xs text-foreground/85",
              !showCompletedHint && "mt-1",
            )}
          >
            {showCompletedHint
              ? t("studio.training.doneNextStep")
              : t("studio.training.halfwayDone")}
          </p>
        </div>
        {!showCompletedHint && (
          <span className="rounded-full border border-border/60 bg-background/80 px-2 py-0.5 text-ui-10 font-medium text-muted-foreground">
            50%+
          </span>
        )}
      </div>
      {showCompletedHint && (
        <div className="mt-2 flex flex-wrap gap-2">
          <Button size="xs" onClick={onCompareInChat}>
            {t("studio.training.compareInChat")}
          </Button>
          <Button asChild={true} size="xs" variant="outline">
            <Link
              to="/export"
              search={exportRunName ? { run: exportRunName } : {}}
            >
              {t("studio.training.exportModel")}
            </Link>
          </Button>
        </div>
      )}
    </div>
  );
}

function MetricStat({
  label,
  children,
  valueClassName,
  title,
}: {
  label: string;
  children: ReactNode;
  valueClassName?: string;
  title?: string;
}): ReactElement {
  return (
    <div className="min-w-0">
      <p className="text-ui-11 text-muted-foreground">{label}</p>
      <p
        title={title}
        className={`mt-1 text-base font-semibold tabular-nums ${valueClassName ?? ""}`}
      >
        {children}
      </p>
    </div>
  );
}

function lastValue(points: { value: number }[]): number | null {
  if (points.length === 0) return null;
  const v = points[points.length - 1]?.value;
  return v != null && Number.isFinite(v) ? v : null;
}

function getDisplayMetric(
  isTrainingRunning: boolean,
  currentValue: number | null,
  history: { value: number }[],
): number | null {
  if (isTrainingRunning) {
    return currentValue != null ? currentValue : null;
  }
  return lastValue(history) ?? (currentValue != null ? currentValue : null);
}

function GpuStat({
  label,
  icon,
  value,
  pct,
  max,
}: {
  label: string;
  icon: ReactNode;
  value: string;
  pct: number;
  max?: number;
}): ReactElement {
  const clamped = Math.max(0, Math.min(pct, max ?? 100));
  let barColor = "bg-red-500";
  if (clamped < 60) {
    barColor = "bg-control-accent";
  } else if (clamped < 95) {
    barColor = "bg-amber-500";
  }

  return (
    <div className="corner-squircle flex flex-col gap-2 rounded-lg border border-border/50 bg-background/60 p-3">
      <div className="flex items-center justify-between text-xs">
        <span className="flex items-center gap-1.5 text-muted-foreground">
          {icon}
          {label}
        </span>
        <span className="font-medium tabular-nums">{value}</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-muted/80">
        <div
          className={`h-full rounded-full ${barColor} transition-all duration-300`}
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  );
}
