// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { hfApiToken, ownerOf, useHfTokenStore } from "@/features/hub";
import {
  TRAINING_METHOD_META,
  effectiveTrainingObjective,
  isLocalTrainingModelSelection,
  useTrainingConfigStore,
  useTrainingReadiness,
  useTrainingResourceNotices,
  useTrainingTransformersUpgradeNotice,
} from "@/features/training";
import {
  PARALLEL_MODE_LABEL_KEYS,
  runGpuCount,
  showsGpuSection,
} from "@/features/training/lib/parallel-plan";
import { useTrainingParallelStore } from "@/features/training/stores/training-parallel-store";
import { useGpuInfo } from "@/hooks";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useMemo } from "react";
import { useShallow } from "zustand/react/shallow";
import { useTrainingResourceDisplayNames } from "../hooks/use-training-resource-display-names";
import { countNonDefaultAdvancedSettings } from "./advanced-settings-summary";
import type { ParamMode } from "./training-param-mode";

const LEARNING_RATE_ZERO_RE = /\.?0+e/;
const PREVIEW_COUNT_KEYS = {
  step: {
    zero: "studio.preview.stepZero",
    one: "studio.preview.step",
    two: "studio.preview.stepTwo",
    few: "studio.preview.stepFew",
    many: "studio.preview.stepMany",
    other: "studio.preview.steps",
  },
  epoch: {
    zero: "studio.preview.epochZero",
    one: "studio.preview.epoch",
    two: "studio.preview.epochTwo",
    few: "studio.preview.epochFew",
    many: "studio.preview.epochMany",
    other: "studio.preview.epochs",
  },
} as const satisfies Record<
  "step" | "epoch",
  Record<Intl.LDMLPluralRule, TranslationKey>
>;

function formatLearningRate(lr: number): string {
  if (!Number.isFinite(lr) || lr === 0) {
    return "0";
  }
  return lr.toExponential().replace(LEARNING_RATE_ZERO_RE, "e");
}

function MetaRow({
  label,
  value,
  mono,
  title,
  wrap,
}: {
  label: string;
  value: ReactNode;
  mono?: boolean;
  title?: string;
  wrap?: boolean;
}): ReactElement {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="shrink-0 text-ui-11p5 text-muted-foreground/85">
        {label}
      </span>
      <span
        className={cn(
          "min-w-0 text-ui-12p5 text-foreground/90",
          wrap ? "break-words text-right" : "truncate",
          mono && "font-mono text-ui-12",
        )}
        title={title}
      >
        {value}
      </span>
    </div>
  );
}

function ResourceNoticeRow({
  label,
  status,
  description,
}: {
  label: string;
  status: "download" | "partial";
  description: string;
}): ReactElement {
  const t = useT();
  return (
    <div className="flex items-center justify-between gap-3 text-ui-11p5">
      <span className="flex min-w-0 items-center gap-1.5 text-muted-foreground/80">
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              aria-label={label}
              className="inline-flex size-3.5 shrink-0 items-center justify-center text-muted-foreground/50 leading-none transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/45"
            >
              <HugeiconsIcon icon={InformationCircleIcon} className="size-3" />
            </button>
          </TooltipTrigger>
          <TooltipContent
            side="top"
            className="max-w-[calc(260px*var(--ui-space-scale,1))] leading-relaxed"
          >
            {description}
          </TooltipContent>
        </Tooltip>
        {label}
      </span>
      <span className="truncate text-right text-foreground/80">
        {status === "partial"
          ? t("studio.preview.continuesOnStart")
          : t("studio.preview.downloadsOnStart")}
      </span>
    </div>
  );
}

type ResourceNotice = ReturnType<typeof useTrainingResourceNotices>[number];

function resourceNoticeDescriptionKey(notice: ResourceNotice) {
  if (notice.kind === "model") {
    return notice.status === "partial"
      ? "studio.preview.noticeModelPartial"
      : "studio.preview.noticeModelDownload";
  }
  return notice.status === "partial"
    ? "studio.preview.noticeDatasetPartial"
    : "studio.preview.noticeDatasetDownload";
}

function ResourceNoticeList({
  notices,
}: {
  notices: ResourceNotice[];
}): ReactElement | null {
  const t = useT();
  if (notices.length === 0) {
    return null;
  }
  return (
    <section className="flex flex-col gap-2">
      <p className="text-ui-11 font-medium tracking-nav text-muted-foreground">
        {t("studio.preview.files")}
      </p>
      {notices.map((notice) => (
        <ResourceNoticeRow
          key={`${notice.kind}:${notice.status}:${notice.id}`}
          label={t(
            notice.kind === "model"
              ? "studio.preview.model"
              : "studio.preview.dataset",
          )}
          status={notice.status}
          description={t(resourceNoticeDescriptionKey(notice))}
        />
      ))}
    </section>
  );
}

/** The method row is what the user picked: a model routed to the latest-transformers sidecar
 * always loads 16-bit, and with custom code only one dialog path keeps 4-bit. */
function TransformersUpgradeNotice(): ReactElement | null {
  const t = useT();
  const { installVersion, fourBitUnavailable, installSwitchesTo16Bit } =
    useTrainingTransformersUpgradeNotice();
  if (!(installVersion || fourBitUnavailable || installSwitchesTo16Bit)) {
    return null;
  }
  return (
    <section className="flex flex-col gap-2 rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2.5">
      {installVersion ? (
        <p className="text-ui-10p5 leading-relaxed text-foreground/80">
          {t("studio.preview.noticeTransformersUpgrade", {
            version: installVersion,
          })}
        </p>
      ) : null}
      {fourBitUnavailable ? (
        <p className="text-ui-10p5 leading-relaxed text-foreground/80">
          {t("studio.preview.noticeSixteenBitOnly")}
        </p>
      ) : null}
      {installSwitchesTo16Bit ? (
        <p className="text-ui-10p5 leading-relaxed text-foreground/80">
          {t("studio.preview.noticeInstallSwitchesSixteenBit")}
        </p>
      ) : null}
    </section>
  );
}

function BatchPreviewValue({
  batchSize,
  gradientAccumulation,
}: {
  batchSize: number;
  gradientAccumulation: number;
}): ReactElement {
  if (gradientAccumulation <= 1) {
    return <span className="font-mono">{batchSize}</span>;
  }
  return (
    <>
      <span className="font-mono">{batchSize}</span>
      <span className="text-muted-foreground/70"> × </span>
      <span className="font-mono">{gradientAccumulation}</span>
      <span className="text-muted-foreground/70">
        {" "}
        = {batchSize * gradientAccumulation}
      </span>
    </>
  );
}

function PreviewResource({
  variant,
  owner,
  name,
  pendingLabel,
  selected,
  title,
  split,
}: {
  variant: "model" | "dataset";
  owner: string | null;
  name: string | null;
  pendingLabel: string;
  selected: boolean;
  title?: string;
  split?: string | null;
}): ReactElement {
  const isModel = variant === "model";
  return (
    <div className="flex flex-col gap-1">
      {owner && (
        <p className="font-mono text-ui-10p5 text-muted-foreground/70">
          {owner}
        </p>
      )}
      <p
        className={cn(
          isModel
            ? "break-words font-heading text-xl font-semibold leading-[1.2] tracking-[-0.018em]"
            : "truncate font-mono text-ui-12",
          selected
            ? isModel
              ? "text-foreground"
              : "text-foreground/80"
            : isModel
              ? "text-muted-foreground/60"
              : "text-muted-foreground/55",
        )}
        title={title}
      >
        {name ?? pendingLabel}
        {split && <span className="text-muted-foreground/70"> · {split}</span>}
      </p>
    </div>
  );
}

function modelPreview(
  model: string | null,
  isLocal: boolean,
  displayName: string | null,
): { name: string | null; owner: string | null } {
  if (!model) {
    return { name: null, owner: null };
  }
  return {
    name: displayName,
    owner: isLocal ? null : ownerOf(model),
  };
}

function datasetPreview({
  source,
  dataset,
  uploadedFile,
  displayName,
  s3Config,
  hasDataset,
}: {
  source: "huggingface" | "upload" | "s3";
  dataset: string | null;
  uploadedFile: string | null;
  displayName: string | null;
  s3Config: { bucket?: string; prefix?: string } | null;
  hasDataset: boolean;
}): { name: string | null; owner: string | null; title?: string } {
  if (source === "s3") {
    const name = s3Config?.bucket
      ? `s3://${s3Config.bucket}${s3Config.prefix ? `/${s3Config.prefix}` : ""}`
      : null;
    return { name, owner: null, title: name ?? undefined };
  }
  if (source === "upload") {
    return {
      name: uploadedFile ? displayName : null,
      owner: null,
      title: uploadedFile ?? undefined,
    };
  }
  return {
    name: displayName,
    owner: hasDataset && dataset ? ownerOf(dataset) : null,
    title: dataset ?? undefined,
  };
}

export function RunPreviewCard({
  paramMode,
  startCta,
}: {
  paramMode: ParamMode;
  startCta: ReactElement;
}): ReactElement {
  const t = useT();
  const locale = useLocale();
  const numberFormatter = useMemo(
    () => new Intl.NumberFormat(locale),
    [locale],
  );
  const pluralRules = useMemo(() => new Intl.PluralRules(locale), [locale]);
  const {
    selectedModel,
    modelKnownCached,
    modelLocalPath,
    modelFormat,
    trainingMethod,
    trainingObjective,
    datasetSource,
    dataset,
    uploadedFile,
    s3Config,
    datasetSplit,
    maxSteps,
    epochs,
    batchSize,
    gradientAccumulation,
    learningRate,
    contextLength,
    isDecision,
    trainingGguf,
  } = useTrainingConfigStore(
    useShallow((s) => ({
      selectedModel: s.selectedModel,
      modelKnownCached: s.modelKnownCached,
      modelLocalPath: s.modelLocalPath,
      modelFormat: s.modelFormat,
      trainingMethod: s.trainingMethod,
      trainingObjective: effectiveTrainingObjective(s),
      datasetSource: s.datasetSource,
      dataset: s.dataset,
      uploadedFile: s.uploadedFile,
      s3Config: s.s3Config,
      datasetSplit: s.datasetSplit,
      maxSteps: s.maxSteps,
      epochs: s.epochs,
      batchSize: s.batchSize,
      gradientAccumulation: s.gradientAccumulation,
      learningRate: s.learningRate,
      contextLength: s.contextLength,
      isDecision: s.modelType === "decision",
      trainingGguf: s.trainingGguf,
    })),
  );

  const hostGpuInfo = useGpuInfo();
  // Only where the GPUs section shows, so a single-GPU preview is unchanged.
  const hostGpuCount = useTrainingParallelStore(
    (s) => s.capabilities?.gpus.length ?? 1,
  );
  const parallelPlan = useTrainingParallelStore((s) =>
    s.capabilities && showsGpuSection(s.capabilities.gpus.length) && !s.plan?.error
      ? s.plan
      : null,
  );
  const hostGpus = useTrainingParallelStore((s) => s.capabilities?.gpus);
  // Only the plan's GPUs, so unticked cards do not count.
  const runGpus =
    parallelPlan && hostGpus
      ? hostGpus.filter((g) => parallelPlan.gpuIds.includes(g.index))
      : [];
  const gpu =
    runGpus.length > 0
      ? {
          ...hostGpuInfo,
          name: runGpus[0].name,
          deviceCount: runGpus.length,
          memoryTotalGb: runGpus.reduce((sum, g) => sum + (g.totalGb ?? 0), 0),
        }
      : hostGpuInfo;
  const hfToken = useHfTokenStore((s) => s.token);
  const hasToken = hfApiToken(hfToken) !== undefined;
  const { isReady, hasModel, hasDataset } = useTrainingReadiness();
  const resourceNotices = useTrainingResourceNotices();
  const nonDefaultAdvancedSettings = useTrainingConfigStore((state) =>
    countNonDefaultAdvancedSettings(state, state.advancedSettingsBaseline),
  );
  const resourceDisplayNames = useTrainingResourceDisplayNames({
    selectedModel,
    modelKnownCached,
    modelLocalPath,
    modelFormat,
    datasetSource,
    dataset,
    uploadedFile,
  });

  const modelIsLocal = isLocalTrainingModelSelection({
    model: selectedModel,
    knownCached: modelKnownCached,
    localPath: modelLocalPath,
  });
  const modelDetails = modelPreview(
    selectedModel,
    modelIsLocal,
    resourceDisplayNames.modelName,
  );
  const datasetDetails = datasetPreview({
    source: datasetSource,
    dataset,
    uploadedFile,
    displayName: resourceDisplayNames.datasetName,
    s3Config,
    hasDataset,
  });
  const methodMeta =
    TRAINING_METHOD_META[trainingMethod] ?? TRAINING_METHOD_META.qlora;
  const lengthUnit = maxSteps && maxSteps > 0 ? "step" : "epoch";
  const lengthCount = lengthUnit === "step" ? maxSteps : epochs;
  const lengthLabel = t(
    PREVIEW_COUNT_KEYS[lengthUnit][pluralRules.select(lengthCount)],
    { count: numberFormatter.format(lengthCount) },
  );

  return (
    <aside
      data-tour="studio-run-preview"
      className={cn(
        "elevated-card elevated-card-dark-border flex flex-col gap-7 bg-[color-mix(in_oklab,var(--foreground)_calc(1.2%*var(--contrast-wash-gain,1)),transparent)] p-6",
        "dark:bg-[rgb(255_255_255_/_calc(0.018*var(--contrast-wash-gain,1)))]",
      )}
    >
      <header className="flex items-center justify-between gap-3">
        <h2 className="text-ui-11 font-medium tracking-nav text-muted-foreground">
          {t("studio.preview.title")}
        </h2>
        <span
          className={cn(
            "inline-flex h-5 items-center rounded-full px-2 text-ui-10 font-medium tracking-nav",
            isReady
              ? "bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] text-foreground/90 dark:bg-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]"
              : "bg-[color-mix(in_oklab,var(--foreground)_calc(3%*var(--contrast-wash-gain,1)),transparent)] text-muted-foreground/70 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]",
          )}
        >
          {isReady ? t("studio.preview.ready") : t("studio.preview.notReady")}
        </span>
      </header>

      <section className="flex flex-col gap-4">
        <PreviewResource
          variant="model"
          owner={modelDetails.owner}
          name={modelDetails.name}
          pendingLabel={t("studio.preview.modelPending")}
          selected={hasModel}
          title={selectedModel ?? undefined}
        />
        <PreviewResource
          variant="dataset"
          owner={datasetDetails.owner}
          name={datasetDetails.name}
          pendingLabel={t("studio.preview.datasetPending")}
          selected={hasDataset}
          title={datasetDetails.title}
          split={
            hasDataset && datasetSource === "huggingface" ? datasetSplit : null
          }
        />
      </section>

      <section className="flex flex-col gap-3">
        <MetaRow
          label={t("studio.preview.method")}
          value={
            <>
              {t(methodMeta.labelKey)}
              <span className="ml-1.5 text-muted-foreground/70">
                · {t(methodMeta.noteKey)}
              </span>
            </>
          }
        />
        {modelFormat === "gguf" &&
          trainingGguf &&
          trainingGguf.model === selectedModel && (
            <MetaRow
              label={t("studio.preview.ggufQuant")}
              title={trainingGguf.file}
              value={
                <>
                  {trainingGguf.quant ?? trainingGguf.file}
                  {trainingGguf.quant && (
                    <span className="ml-1.5 text-muted-foreground/70">
                      · {trainingGguf.file.split("/").pop()}
                    </span>
                  )}
                </>
              }
            />
          )}
        {trainingObjective !== "sft" &&
          trainingMethod !== "cpt" &&
          !isDecision && (
            <MetaRow
              label={t("rl.objective.label")}
              value={t(`rl.objective.${trainingObjective}`)}
            />
          )}
        <MetaRow label={t("studio.preview.length")} value={lengthLabel} />
        <MetaRow
          label={t("studio.preview.batch")}
          value={
            <BatchPreviewValue
              batchSize={batchSize}
              gradientAccumulation={gradientAccumulation}
            />
          }
        />
        {!isDecision && (
          <MetaRow
            label={t("studio.preview.context")}
            value={numberFormatter.format(contextLength)}
            mono={true}
          />
        )}
        <MetaRow
          label={t("studio.preview.lr")}
          value={formatLearningRate(learningRate)}
          mono={true}
        />
        {paramMode === "simple" && (
          <MetaRow
            label={t("studio.preview.advancedSettings")}
            value={
              nonDefaultAdvancedSettings > 0
                ? t("studio.preview.nonDefaultAdvancedSettings", {
                    count: numberFormatter.format(nonDefaultAdvancedSettings),
                  })
                : t("studio.preview.defaultAdvancedSettings")
            }
          />
        )}
      </section>

      <section className="flex flex-col gap-3">
        <MetaRow
          label={t("studio.preview.hardware")}
          wrap
          value={
            gpu.available ? (
              <>
                {gpu.name}
                {gpu.deviceCount > 1 ? (
                  <span className="whitespace-nowrap text-muted-foreground">
                    {" "}
                    {t("onboarding.device.moreGpus", {
                      count: gpu.deviceCount - 1,
                    })}
                  </span>
                ) : null}
              </>
            ) : (
              t("studio.preview.noGpu")
            )
          }
        />
        {gpu.available && (
          // memoryTotalGb sums every visible GPU, so say so when there is more than one.
          <MetaRow
            label={t("studio.preview.vram")}
            title={`${gpu.memoryTotalGb} GiB`}
            value={
              gpu.deviceCount > 1
                ? t("studio.preview.vramTotal", {
                    size: `${Math.round(gpu.memoryTotalGb)} GiB`,
                  })
                : `${Math.round(gpu.memoryTotalGb)} GiB`
            }
          />
        )}
        <MetaRow
          label={t("studio.preview.hfToken")}
          value={
            hasToken ? t("studio.preview.saved") : t("studio.preview.notSet")
          }
        />
        {parallelPlan && (
          <MetaRow
            label={t("studio.preview.gpus")}
            value={
              runGpuCount(parallelPlan, hostGpuCount) === 1
                ? t(PARALLEL_MODE_LABEL_KEYS[parallelPlan.mode])
                : t("studio.gpus.runChip", {
                    mode: t(PARALLEL_MODE_LABEL_KEYS[parallelPlan.mode]),
                    count: numberFormatter.format(
                      runGpuCount(parallelPlan, hostGpuCount),
                    ),
                  })
            }
          />
        )}
      </section>

      <ResourceNoticeList notices={resourceNotices} />

      <TransformersUpgradeNotice />

      <div className="-mx-6 h-px bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)] dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]" />

      <div className="-mt-2">{startCta}</div>
    </aside>
  );
}
