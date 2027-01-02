// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isServedByMlx,
  useVllmAvailable,
  useVllmPlatform,
} from "@/features/model-picker";
import { useHfEndpoint, useHubName } from "@/lib/hf-endpoint";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import { useGpuInfo } from "@/hooks/use-gpu-info";
import {
  type UnslothSupport,
  classifyUnslothSupport,
} from "@/features/hub/hooks/use-hub-model-search";
import { useOnlineStatus } from "@/features/hub/hooks/use-online-status";
import {
  formatBytes,
  formatRelativeShort,
  formatShortDate,
} from "@/features/hub/lib/format";
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
import type { DownloadOffer } from "@/features/media-catalog";
import { catalogPageFor } from "@/features/model-picker/components/model-selector/model-catalog";
import { taskForMediaPick } from "@/features/model-picker/components/model-selector/audio-picker-policy";
import { familyLabel } from "@/features/model-picker/components/model-selector/family-override";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn, formatCompact } from "@/lib/utils";
import {
  Calendar03Icon,
  CalendarAdd01Icon,
  CpuIcon,
  CubeIcon,
  Database02Icon,
  Download01Icon,
  FavouriteIcon,
  InternetIcon,
  LayerIcon,
  LayersLogoIcon,
  LibrariesIcon,
  LicenseIcon,
  LinkSquare02Icon,
  HardDriveIcon,
  AiImageIcon,
  AudioWave01Icon,
  Mic01Icon,
  ScanImageIcon,
  TextIcon,
  TranslateIcon,
  Video01Icon,
} from "@hugeicons/core-free-icons";
import { BulbIcon } from "@/lib/bulb-icon";
import { Copy01Icon } from "@/lib/copy-icon";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import type { IconSvgElement } from "@hugeicons/react";
import { HugeiconsIcon } from "@hugeicons/react";
import { memo, useDeferredValue, useMemo } from "react";
import { selectActiveJob, useDownloadManagerStore } from "../download-manager";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { useDatasetSize } from "../hooks/use-dataset-size";
import { useTemplateReasoning } from "../hooks/use-template-reasoning";
import {
  type HubModelRunSelection,
  hubModelRunsOnAudioPage,
  hubSelectionRunsInChat,
  isEmbeddingOnly,
  isHubModelRunEligible,
  ownFileProblem,
} from "../lib/model-run-selection";
import {
  fp8MayRunDequantized,
  hasMlxCardTag,
  isMlxId,
  loadsOnTorchCpu,
  namedOrTaggedMlx,
} from "../lib/format-filters";
import { audioCppHubPath, isAudioCppFolderId } from "../../audio/audio-cpp-catalog";
import { useHubPageUrl } from "../lib/hub-page-url";
import { shownTaskTag } from "../lib/own-media-model";
import { routableToMediaPage } from "../lib/local-path";
import { useHeaderPage } from "../lib/sdxl-checkpoints";
import { studioPageForTask } from "../lib/unsloth-support";
import {
  formatLibrary,
  formatLocalUpdated,
  formatPipelineTag,
  parseLanguageTags,
} from "../lib/view-models";
import { confirmExternalLink } from "../stores/external-link-confirm";
import type { SelectedModelView } from "../types";
import { DatasetDownloadSection } from "./dataset-download-section";
import { DownloadSection } from "./download-section";
import { LocalDatasetCard } from "./local-dataset-card";
import { LocalOnDeviceCard } from "./local-on-device-card";
import { modelDownloadState } from "./model-download-state";
import { ModelReadme } from "./model-readme";
import { OwnerAvatar } from "./owner-avatar";
import { AccessChip, CapabilityPill } from "./shared";

export function ViewRepositoryButton({
  repoId,
  isDataset,
}: {
  repoId: string;
  isDataset: boolean;
}) {
  const online = useOnlineStatus();
  const hfEndpoint = useHfEndpoint();
  const hubName = useHubName();
  const url = useHubPageUrl(
    `${hfEndpoint}/${isDataset ? "datasets/" : ""}${audioCppHubPath(repoId) ?? repoId}`,
  );
  const baseClass =
    "inline-flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors";
  const icon = (
    <HugeiconsIcon
      icon={LinkSquare02Icon}
      strokeWidth={1.75}
      className="size-[calc(13px*var(--ui-space-scale,1))]"
    />
  );
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        {online ? (
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="View repository"
            className={cn(baseClass, "hover:bg-muted hover:text-foreground")}
            onClick={(event) => {
              event.stopPropagation();
              if (confirmExternalLink(url)) {
                event.preventDefault();
              }
            }}
          >
            {icon}
          </a>
        ) : (
          <span
            aria-label="View repository unavailable offline"
            aria-disabled="true"
            className={cn(baseClass, "cursor-not-allowed opacity-45")}
          >
            {icon}
          </span>
        )}
      </TooltipTrigger>
      <TooltipContent side="bottom" className="tooltip-compact">
        {online ? `Open on ${hubName}` : "Unavailable offline"}
      </TooltipContent>
    </Tooltip>
  );
}

export function CopyRepoButton({ repoId }: { repoId: string }) {
  const { copied, copy } = useCopyFeedback();

  const handleCopy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    await copy(repoId);
  };

  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label="Copy repository ID"
          onClick={handleCopy}
          className="inline-flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <HugeiconsIcon
            icon={copied ? Tick02Icon : Copy01Icon}
            strokeWidth={1.75}
            className="size-[calc(13px*var(--ui-space-scale,1))]"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" className="tooltip-compact">
        {repoId}
      </TooltipContent>
    </Tooltip>
  );
}

export function StatRow({
  label,
  value,
  icon,
  tooltip,
}: {
  label: string;
  value: string;
  icon: IconSvgElement;
  tooltip?: React.ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <span className="hub-tag-meta inline-flex cursor-default items-center gap-1.5 px-2.5 py-1 text-ui-11p5 text-muted-foreground transition-colors hover:text-foreground/80">
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className="size-3.5 shrink-0"
          />
          <span className="font-medium tabular-nums">{value}</span>
        </span>
      </TooltipTrigger>
      <TooltipContent className="tooltip-compact">
        {tooltip ?? label}
      </TooltipContent>
    </Tooltip>
  );
}

export function StatGrid({ hidden, children }: { hidden?: boolean; children: React.ReactNode }) {
  return hidden ? null : <div className="flex flex-wrap items-center gap-1.5">{children}</div>;
}

export function InspectorDownloadSlot({ children }: { children: React.ReactNode }) {
  return <div className="max-w-[calc(680px*var(--ui-space-scale,1))] pt-3">{children}</div>;
}

function StatusChip({
  tone,
  label,
  className,
}: {
  tone: "success" | "warning" | "danger";
  label: string;
  className?: string;
}) {
  const toneClass =
    tone === "danger"
      ? "border-red-500/35 text-red-700 dark:border-red-400/40 dark:text-red-300"
      : tone === "warning"
        ? "border-amber-500/40 text-amber-700 dark:border-amber-400/45 dark:text-amber-300"
        : "border-emerald-500/40 text-emerald-700 dark:border-emerald-400/45 dark:text-emerald-300";
  return (
    <span
      className={cn(
        "inline-flex h-5 shrink-0 items-center whitespace-nowrap rounded-full border bg-transparent px-2 text-ui-11 font-medium leading-none",
        toneClass,
        className,
      )}
    >
      {label}
    </span>
  );
}

export function BaseModelSearchChip({
  baseModel,
  searchTerm,
  onSearchHub,
}: {
  baseModel: string;
  searchTerm: string;
  onSearchHub?: (query: string) => void;
}) {
  const content = (
    <>
      <HugeiconsIcon
        icon={LayerIcon}
        strokeWidth={1.75}
        className="size-3.5 shrink-0 text-muted-foreground"
      />
      <span className="shrink-0 text-muted-foreground">Base</span>
      <span className="min-w-0 truncate font-medium text-foreground">
        {baseModel}
      </span>
    </>
  );

  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        {onSearchHub ? (
          <button
            type="button"
            onClick={() => onSearchHub(searchTerm)}
            className="inline-flex h-6 max-w-full cursor-pointer items-center gap-1.5 rounded-full bg-muted px-2.5 text-ui-11p5 transition-colors hover:bg-muted/80 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]"
          >
            {content}
          </button>
        ) : (
          <span className="inline-flex h-6 max-w-full items-center gap-1.5 rounded-full bg-muted px-2.5 text-ui-11p5 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]">
            {content}
          </span>
        )}
      </TooltipTrigger>
      <TooltipContent side="bottom" className="tooltip-compact">
        Search this base model in Hub
      </TooltipContent>
    </Tooltip>
  );
}

const TASK_ICONS: Record<string, IconSvgElement> = {
  "text-generation": TextIcon,
  "text2text-generation": TextIcon,
  conversational: TextIcon,
  "image-text-to-text": ScanImageIcon,
  "image-to-text": ScanImageIcon,
  "visual-question-answering": ScanImageIcon,
  "video-text-to-text": Video01Icon,
  "text-to-image": AiImageIcon,
  "image-to-image": AiImageIcon,
  "text-to-video": Video01Icon,
  "image-to-video": Video01Icon,
  "automatic-speech-recognition": Mic01Icon,
  "text-to-speech": AiSpeechIcon,
  "text-to-audio": AiSpeechIcon,
  "audio-to-audio": AudioWave01Icon,
  "audio-text-to-text": AudioWave01Icon,
  translation: TranslateIcon,
  "feature-extraction": Database02Icon,
  "sentence-similarity": Database02Icon,
};

type VramInfo = { est: number; status: "fits" | "tight" | "exceeds" } | null;

function ModelStatusChips({
  isDataset,
  isGguf,
  chatOnly,
  runsOnCpu,
  unslothSupport,
  vramInfo,
  fp8DequantOnly = false,
}: {
  isDataset: boolean;
  isGguf: boolean;
  chatOnly: boolean;
  runsOnCpu: boolean;
  unslothSupport: UnslothSupport;
  vramInfo: VramInfo;
  /** An FP8 checkpoint this torch build may run only by dequantizing per-channel FP8 to 16-bit. */
  fp8DequantOnly?: boolean;
}) {
  // Images/Video pages run these, so they are not unsupported even though chat cannot.
  const showUnsupported =
    !isDataset &&
    unslothSupport.status === "unsupported" &&
    !unslothSupport.supportedIn;
  const showVllm = !isDataset && unslothSupport.supportedIn === "vllm";
  const limitedHost = !isDataset && !isGguf && chatOnly && !showUnsupported && !showVllm;
  const showSlowOnCpu = limitedHost && runsOnCpu;
  const showChatOnly = limitedHost && !runsOnCpu;
  const needsPyTorch = usePlatformStore((s) => s.chatOnlyReason === "no_torch");
  const cpuRunsOthers = usePlatformStore((s) => s.isCpuTrainingHost());
  const showVram = !isDataset && vramInfo && !isGguf;
  const showFp8Dequant = !isDataset && !isGguf && fp8DequantOnly && !showUnsupported;
  if (!showUnsupported && !limitedHost && !showVram && !showVllm && !showFp8Dequant)
    return null;

  const vramTone = vramInfo
    ? vramInfo.status === "exceeds"
      ? "danger"
      : vramInfo.status === "tight"
        ? "warning"
        : "success"
    : "success";
  const vramLabel = vramInfo
    ? vramInfo.status === "exceeds"
      ? `Over VRAM budget · ~${vramInfo.est} GB`
      : vramInfo.status === "tight"
        ? `Tight fit · ~${vramInfo.est} GB`
        : `Likely fits · ~${vramInfo.est} GB`
    : "";
  const vramDetail = vramInfo
    ? vramInfo.status === "exceeds"
      ? "A 4-bit load is likely to exceed the current GPU budget. Higher-precision loads need even more."
      : vramInfo.status === "tight"
        ? "A 4-bit load should fit, with limited headroom for context and activations."
        : "A 4-bit load should fit comfortably on the current GPU."
    : "";

  return (
    <div className="mt-3 flex flex-wrap items-center gap-1.5">
      {showUnsupported && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone="danger" label="May not be supported" />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            This model may not be supported yet.
            {unslothSupport.reason && (
              <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
                {unslothSupport.reason}
              </span>
            )}
            <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
              Still downloadable to your Hugging Face cache.
            </span>
          </TooltipContent>
        </Tooltip>
      )}
      {showVllm && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone="warning" label="Requires vLLM" />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            The default engine cannot load this format. After downloading, open
            it from the chat model picker and choose vLLM as the Inference
            engine in its run settings.
            {unslothSupport.reason && (
              <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
                {unslothSupport.reason}
              </span>
            )}
          </TooltipContent>
        </Tooltip>
      )}
      {showChatOnly && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone="warning" label={needsPyTorch ? "Needs the full install" : cpuRunsOthers ? "Needs a GPU" : "GGUF-only device"} />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            {needsPyTorch
              ? "This install has no PyTorch, so it runs GGUF models. Settings > General > Install type adds it."
              : cpuRunsOthers
                ? "This device has no supported GPU, and this model needs one in this format. A GGUF version may run without it."
                : "This device has no supported GPU or usable MLX, so only GGUF models can run here."}
            <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
              Still downloadable to your Hugging Face cache.
            </span>
          </TooltipContent>
        </Tooltip>
      )}
      {showSlowOnCpu && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone="warning" label="Slow without a GPU, GGUF is the better choice" />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            This device has no supported GPU, so this model runs on the
            processor, which is slow. A GGUF version is made for that.
          </TooltipContent>
        </Tooltip>
      )}
      {showFp8Dequant && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone="warning" label="FP8 may run via dequant" />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            This torch build has no row-wise FP8 GEMM, so a per-channel FP8
            checkpoint runs via dequant to 16-bit here: it loads, without the
            FP8 speed or memory saving.
            <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
              Block-scaled FP8 checkpoints keep their own FP8 kernel.
            </span>
          </TooltipContent>
        </Tooltip>
      )}
      {showVram && vramInfo && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <span tabIndex={0} className="inline-flex outline-none">
              <StatusChip tone={vramTone} label={vramLabel} />
            </span>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact max-w-xs"
          >
            Estimated 4-bit memory load is around {vramInfo.est} GB.
            <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
              {vramDetail}
            </span>
          </TooltipContent>
        </Tooltip>
      )}
    </div>
  );
}

export type ModelInspectorRuntime = {
  isActive: boolean;
  activeGgufVariant: string | null;
  isLoadingThisModel: boolean;
  vramInfo: {
    est: number;
    status: "fits" | "tight" | "exceeds";
  } | null;
  gpuGb?: number;
  gpuCount?: number;
  audioCppCardGb?: number;
  systemRamGb?: number;
  unifiedLoadBudgetGb?: number | null;
};

export type ModelInspectorActions = {
  onInventoryChange?: () => void;
  onSearchHub?: (query: string) => void;
  onRun?: (
    selection: HubModelRunSelection,
    mediaPage: ReturnType<typeof studioPageForTask> | "audio",
  ) => void;
  onConfigure?: (selection: HubModelRunSelection) => void;
  configureIntent?: number;
  runConfigPending?: boolean;
};

export const ModelInspector = memo(function ModelInspector({
  model,
  runtime,
  actions,
  preferredGgufFile = null,

  preferredGgufFileIntent = 0,
  isDataset = false,
  metadataUnavailable = false,
  selectionHiddenByFilters = false,
}: {
  model: SelectedModelView | null;
  isDataset?: boolean;
  metadataUnavailable?: boolean;
  selectionHiddenByFilters?: boolean;
  preferredGgufFile?: string | null;
  preferredGgufFileIntent?: number;
  runtime: ModelInspectorRuntime;
  actions: ModelInspectorActions;
}) {
  const {
    isActive,
    activeGgufVariant,
    isLoadingThisModel,
    vramInfo,
    gpuGb,
    gpuCount,
    audioCppCardGb,
    systemRamGb,
    unifiedLoadBudgetGb,
  } = runtime;
  const {
    onInventoryChange,
    onSearchHub,
    onRun,
    onConfigure,
    configureIntent,
    runConfigPending = false,
  } = actions;
  const deviceType = usePlatformStore((s) => s.deviceType);
  const chatOnly = usePlatformStore((s) => s.isChatOnly());
  const checkpointQuantDequantOnly = useGpuInfo().checkpointQuantDequantOnly;
  const chatOnlyMeasured = usePlatformStore(
    (s) => s.isChatOnly() && !s.capabilitiesUnknown(),
  );
  const mlxInference = usePlatformStore((s) => s.mlxInference);
  const loadsCpuCheckpoints = usePlatformStore((s) => s.isCpuTrainingHost());
  const chatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const hfToken = useHfTokenStore((s) => s.token);
  const datasetRepoId = isDataset && model?.hubRepoId ? model.hubRepoId : null;
  const datasetSize = useDatasetSize(datasetRepoId, {
    token: hfToken || undefined,
  });
  // Inventory rows are snapshots; route active downloads through the download-aware section.
  const activeDownloadRepoId = model?.hubRepoId ?? null;
  const hasActiveHubDownload = useDownloadManagerStore((state) =>
    activeDownloadRepoId
      ? selectActiveJob(
          state,
          isDataset ? "dataset" : "model",
          activeDownloadRepoId,
        ) !== null
      : false,
  );
  const readmeRepoId = isAudioCppFolderId(model?.hubRepoId)
    ? null
    : (model?.hubRepoId ?? (isDataset ? null : (model?.baseModelHubId ?? null)));
  const readmeSubject = isDataset
    ? "dataset"
    : model?.hubRepoId
      ? "model"
      : "baseModel";
  const supportModelId =
    model?.hubRepoId ??
    model?.baseModelHubId ??
    (model?.baseModelSource === "huggingface" ? model.baseModel : null);
  const supportPipelineTag = model?.pipelineTag;
  const supportTagsKey = model?.tags?.join("\0") ?? "";
  const supportLibraryName = model?.libraryName;
  const supportQuantMethod = model?.quantMethod;
  const audioUnsupported = model?.audioUnsupported;
  const runsAudio = Boolean(model?.audioTools?.length);
  const vllmAvailable = useVllmAvailable();
  const vllmPlatform = useVllmPlatform();
  const headerPage = useHeaderPage(
    isDataset ||
      model?.isGguf ||
      Boolean(model?.pipelineTag || model?.task) ||
      runsAudio ||
      audioUnsupported
      ? null
      : model?.hubRepoId,
    model?.revision,
  );
  const tagSupport = useMemo<UnslothSupport>(() => {
    if (audioUnsupported) return { status: "unsupported", reason: audioUnsupported };
    if (runsAudio) return { status: "supported", reason: null };
    return classifyUnslothSupport({
      modelId: supportModelId,
      pipelineTag: supportPipelineTag,
      tags: supportTagsKey ? supportTagsKey.split("\0") : undefined,
      libraryName: supportLibraryName,
      deviceType,
      quantMethod: supportQuantMethod,
      vllmAvailable,
      vllmPlatform,
    });
  }, [
    audioUnsupported,
    runsAudio,
    vllmAvailable,
    vllmPlatform,
    deviceType,
    supportLibraryName,
    supportModelId,
    supportPipelineTag,
    supportQuantMethod,
    supportTagsKey,
  ]);
  const unknownToTags = tagSupport.status === "unsupported" && !tagSupport.supportedIn;
  const unslothSupport: UnslothSupport =
    unknownToTags && headerPage ? { ...tagSupport, supportedIn: headerPage } : tagSupport;

  const reasoningProbeId =
    !model || isDataset || runsAudio
      ? null
      : model.isLocal && model.localSource !== "hf_cache"
        ? model.path
        : model.hubRepoId;
  const templateReasoning = useTemplateReasoning(
    reasoningProbeId,
    isDataset ? null : (model?.baseModelHubId ?? null),
  );
  const capabilities = useMemo(() => {
    // Kept in the data for Run eligibility; every chat model converses, so it is no pill.
    const listed = (model?.capabilities ?? []).filter(
      (capability) => capability.key !== "conversational",
    );
    if (templateReasoning === undefined) return listed;
    const rest = listed.filter((capability) => capability.key !== "reasoning");
    return templateReasoning
      ? [...rest, { key: "reasoning" as const, label: "Reasoning" }]
      : rest;
  }, [model?.capabilities, templateReasoning]);

  const deferredReadmeRepoId = useDeferredValue(readmeRepoId);
  const readmeReady = deferredReadmeRepoId === readmeRepoId;

  if (!model) {
    return (
      <div className="flex min-h-[60dvh] flex-col items-center justify-center gap-3 py-16 text-center">
        <div className="inline-flex size-12 items-center justify-center rounded-lg bg-muted text-muted-foreground">
          <HugeiconsIcon icon={CubeIcon} strokeWidth={1.5} className="size-5" />
        </div>
        <div className="space-y-1">
          <p className="text-ui-15 font-semibold tracking-tight text-foreground">
            Select a {isDataset ? "dataset" : "model"}
          </p>
          <p className="max-w-sm text-ui-12p5 leading-5 text-muted-foreground">
            {isDataset
              ? "Choose a dataset from the catalog to inspect its download state and details."
              : "Choose an item from the catalog to inspect its hardware fit, download state, and model card."}
          </p>
        </div>
      </div>
    );
  }

  const downloadState = modelDownloadState(model);
  const updatedRaw = model.updatedAt
    ? formatRelativeShort(model.updatedAt)
    : formatLocalUpdated(model.localUpdatedAt);
  const updatedLabel = updatedRaw === "Unknown update" ? "N/A" : updatedRaw;
  const createdLabel = model.createdAt
    ? formatShortDate(model.createdAt)
    : null;
  const libraryLabel = isDataset ? null : formatLibrary(model.libraryName);
  const gatedAccess = model.gated !== false && model.gated !== undefined;
  const downloadsTooltip =
    model.downloadsAllTime != null ? (
      <>
        Downloads (30 days)
        <span className="mt-1 block text-ui-10p5 font-normal text-(--tooltip-muted)">
          {formatCompact(model.downloadsAllTime)} all time
        </span>
      </>
    ) : (
      "Downloads"
    );
  const taskTag = shownTaskTag(model);
  const taskLabel = formatPipelineTag(taskTag) ?? "General";
  const licenseLabel = model.license ?? "N/A";
  const baseModelSearchTerm = model.baseModelHubId ?? model.baseModel ?? null;
  const paramsLabel = model.totalParams
    ? formatCompact(model.totalParams)
    : "N/A";
  // The llama.cpp memory estimate does not describe media-runtime loads.
  const mediaTask = taskForMediaPick(model.pipelineTag, model.task);
  const tagPage =
    runsAudio || audioUnsupported
      ? undefined
      : mediaTask
        ? studioPageForTask(mediaTask)
        : model.isGguf
          ? undefined
          : catalogPageFor(model.hubRepoId);
  const mediaPage = tagPage ?? headerPage;
  const audioPage =
    mediaPage === undefined && hubModelRunsOnAudioPage(model, mediaTask);
  const runsOnMediaRuntime = mediaPage !== undefined || audioPage;
  // A precision folder downloads as it loads, so it need not be on device.
  const isMlx =
    !model.isGguf && isMlxId(model.hubRepoId ?? "", hasMlxCardTag(model));
  // A local folder has no hubRepoId: classify it as its inventory row does (inventoryRowFormat).
  const runsAsMlx =
    isMlx ||
    (!model.isGguf &&
      model.isLocal &&
      namedOrTaggedMlx({
        names: [model.path ?? "", model.title, model.displayId],
        omlx: model.localSource === "omlx",
      }));
  const mlxRunsHere =
    runsAsMlx &&
    isServedByMlx(false, deviceType, chatOnlyReason, mlxInference);
  // The chat model picker's rule (runsRecommendedFormat); Images and Video still need the GGUF there.
  const cpuRunsHere =
    loadsCpuCheckpoints &&
    !runsOnMediaRuntime &&
    !runsAsMlx &&
    !model.isGguf &&
    !isEmbeddingOnly(model) &&
    loadsOnTorchCpu({
      id: model.hubRepoId ?? model.id,
      isGguf: false,
      quantMethod: model.quantMethod,
    });
  const runEligible = isHubModelRunEligible({
    model,
    isDataset,
    mediaRuntime: runsOnMediaRuntime,
    nonGgufRuntimeAvailable:
      (!chatOnlyMeasured || mlxRunsHere || cpuRunsHere) &&
      unslothSupport.status !== "unsupported",
  });
  const runAction =
    runEligible && onRun
      ? (selection: HubModelRunSelection) =>
          onRun(
            selection,
            audioPage && !hubSelectionRunsInChat(model, selection) ? "audio" : mediaPage,
          )
      : undefined;
  // The inventory may not list a model whose weights lie in another repository; the card's plan knows.
  const mediaRunPage = audioPage ? "audio" : mediaPage;
  const plannedRunAction =
    onRun && mediaRunPage && model.hubRepoId && routableToMediaPage(model.kind, model.localSource)
      ? (offer?: DownloadOffer) =>
          onRun(
            offer?.kind === "gguf"
              ? { repoId: offer.repoId, ggufVariant: offer.quant, ggufFilename: offer.filename }
              : {},
            mediaRunPage,
          )
      : undefined;
  const precisionRunAction =
    isMlx &&
    onRun &&
    !isDataset &&
    !isEmbeddingOnly(model) &&
    !runsOnMediaRuntime &&
    (!chatOnlyMeasured || mlxRunsHere) &&
    unslothSupport.status !== "unsupported"
      ? (selection: HubModelRunSelection) => onRun(selection, mediaPage)
      : undefined;
  const configureAction =
    runAction && !runsOnMediaRuntime ? onConfigure : undefined;
  const precisionConfigureAction = precisionRunAction ? onConfigure : undefined;

  const languages = parseLanguageTags(model.tags);
  const datasetSizeBytes =
    datasetSize?.numBytesParquet ?? datasetSize?.numBytesOriginal ?? null;

  return (
    <div className="flex flex-col">
      <div className="pb-2 pt-1">
        <div className="flex items-center gap-4">
          <OwnerAvatar
            owner={model.owner}
            repoName={model.title}
            className="size-[calc(60px*var(--ui-space-scale,1))] rounded-lg text-ui-19"
          />
          <div className="min-w-0 flex-1">
            <div className="flex min-w-0 items-center gap-1.5">
              <h2 className="truncate text-ui-25 font-semibold leading-ui-31 tracking-normal text-foreground">
                {model.title}
              </h2>
              {model.hubRepoId && (
                <div className="flex shrink-0 items-center gap-0.5">
                  <CopyRepoButton repoId={model.hubRepoId} />
                  <ViewRepositoryButton
                    repoId={model.hubRepoId}
                    isDataset={isDataset}
                  />
                </div>
              )}
            </div>
            <div className="mt-0.5 flex min-w-0 items-center gap-1 text-ui-15 leading-ui-24 text-muted-foreground">
              <span className="truncate">{model.owner}</span>
              {model.owner.toLowerCase() === "unsloth" && (
                <span
                  aria-label="Verified Unsloth"
                  className="hub-verified-badge size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-verified"
                />
              )}
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-1.5">
          {isDataset && (
            <span className="inline-flex shrink-0 items-center rounded-full border border-violet-500/40 bg-transparent px-2 py-0.5 text-ui-11p5 font-medium text-violet-600 dark:text-violet-400">
              Dataset
            </span>
          )}
          {!isDataset && (
            <span className="inline-flex h-6 items-center gap-1.5 rounded-full bg-muted px-2.5 text-ui-11p5 font-medium text-foreground dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]">
              <HugeiconsIcon
                icon={TASK_ICONS[taskTag ?? ""] ?? CubeIcon}
                strokeWidth={1.75}
                className="size-3 text-muted-foreground"
              />
              {taskLabel}
            </span>
          )}
          {model.mediaFamily && (
            <span className="inline-flex h-6 items-center rounded-full bg-muted px-2.5 text-ui-11p5 font-medium text-foreground dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]">
              {familyLabel(model.mediaFamily)}
            </span>
          )}
          {model.private && <AccessChip label="Private" />}
          {gatedAccess && <AccessChip label="Gated" />}
          {capabilities.map((capability) => (
            <CapabilityPill key={capability.key} capability={capability} />
          ))}
          {templateReasoning === false && (
            <span className="inline-flex h-6 shrink-0 items-center gap-1.5 rounded-full bg-muted px-2.5 text-ui-11p5 font-medium text-muted-foreground dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]">
              <BulbIcon className="size-3 shrink-0 opacity-60" />
              No reasoning
            </span>
          )}
          {!isDataset && model.baseModel && baseModelSearchTerm && (
            <BaseModelSearchChip
              baseModel={model.baseModel}
              searchTerm={baseModelSearchTerm}
              onSearchHub={onSearchHub}
            />
          )}
        </div>
      </div>

      {isDataset &&
        model.hubRepoId &&
        (!model.isLocal || hasActiveHubDownload) && (
          <InspectorDownloadSlot>
            <DatasetDownloadSection
              repoId={model.hubRepoId}
              {...downloadState}
              cachePath={model.path}
              knownBytes={model.cachedBytes}
              onChange={onInventoryChange}
            />
          </InspectorDownloadSlot>
        )}
      {isDataset && model.isLocal && !hasActiveHubDownload && model.path && (
        <InspectorDownloadSlot>
          <LocalDatasetCard
            sourceLabel={model.sourceLabel}
            source={model.localSource ?? "custom"}
            path={model.path}
          />
        </InspectorDownloadSlot>
      )}
      {!isDataset && (
        <InspectorDownloadSlot>
          {model.isLocal && !hasActiveHubDownload ? (
            <LocalOnDeviceCard
              showMemoryBar={!runsOnMediaRuntime}
              modelId={model.id}
              inventoryId={model.inventoryId}
              displayName={model.title}
              repoId={model.hubRepoId}
              sourceLabel={model.owner === model.sourceLabel ? "" : model.sourceLabel}
              source={model.localSource ?? "custom"}
              isStrataPle={model.isStrataPle}
              path={model.path ?? model.displayId}
              sizeBytes={model.cachedBytes}
              problem={ownFileProblem(model)}
              isGguf={model.isGguf}
              requiresVariant={model.requiresVariant}
              modelFormat={model.modelFormat}
              baseModel={model.baseModel}
              baseModelSource={model.baseModelSource}
              baseModelHubId={model.baseModelHubId}
              baseModelSummary={model.baseModelSummary}
              adapterType={model.adapterType}
              trainingMethod={model.trainingMethod}
              isActive={isActive}
              activeGgufVariant={activeGgufVariant}
              isLoading={isLoadingThisModel}
              gpuGb={gpuGb}
              gpuCount={gpuCount}
              audioCppCardGb={audioCppCardGb}
              systemRamGb={systemRamGb}
              preferredFile={preferredGgufFile}
              preferredFileIntent={preferredGgufFileIntent}
              unsupportedReason={
                unslothSupport.status === "unsupported" &&
                !unslothSupport.supportedIn
                  ? (unslothSupport.reason ?? "Unsupported format")
                  : null
              }
              onRun={runAction}
              onConfigure={configureAction}
              configureIntent={configureAction ? configureIntent : undefined}
              runPending={runConfigPending}
              onChange={onInventoryChange}
            />
          ) : (
            <DownloadSection
              showMemoryBar={!runsOnMediaRuntime}
              mediaPage={mediaPage}
              assetRuntime={tagPage ?? (runsAudio || ["text-to-speech", "text-to-audio"].includes(model.pipelineTag ?? model.task ?? "") ? "audio" : undefined)}
              untagged={!tagPage && !model.pipelineTag && !model.task && !runsAudio && !audioUnsupported && (unknownToTags || !model.libraryName)}
              revision={model.revision}
              repoId={model.isLocal ? (model.hubRepoId ?? model.id) : model.id}
              isGguf={model.isGguf}
              {...downloadState}
              companionPrefetch={model.companionPrefetch === true}
              modelFormat={model.modelFormat}
              isActive={isActive}
              activeQuant={isActive ? (activeGgufVariant ?? null) : null}
              preferredGgufFile={preferredGgufFile}
              preferredGgufFileIntent={preferredGgufFileIntent}
              startQuant={model.audioStartQuant}
              startTool={model.audioStartTool}
              isLoadingThisModel={isLoadingThisModel}
              gpuGb={gpuGb}
              gpuCount={gpuCount}
              audioCppCardGb={audioCppCardGb}
              systemRamGb={systemRamGb}
              unifiedLoadBudgetGb={
                runsOnMediaRuntime ? null : unifiedLoadBudgetGb
              }
              cachePath={model.path}
              knownBytes={model.cachedBytes}
              knownTotalBytes={model.cachedTotalBytes}
              onRun={runAction ?? (model.oneFileReady && plannedRunAction ? () => plannedRunAction() : undefined)}
              onConfigure={configureAction}
              configureIntent={configureAction ? configureIntent : undefined}
              onConfigurePrecision={precisionConfigureAction}
              runPending={runConfigPending}
              onChange={onInventoryChange}
              isMlx={isMlx}
              foldersOnly={isMlx && !model.isGguf && model.requiresVariant === true}
              onRunPrecision={precisionRunAction}
              loadId={model.loadId}
              onRunPlanned={plannedRunAction}
              onRunCheckpoint={mediaPage === "images" && onRun && model.hubRepoId
                ? (checkpointFilename) => onRun({ checkpointFilename }, "images")
                : undefined}
            />
          )}
        </InspectorDownloadSlot>
      )}

      <div className="pb-5 pt-5">
        {selectionHiddenByFilters && (
          <p className="mb-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-ui-11p5 leading-snug text-muted-foreground">
            Current selection is hidden by the active filters or search.
          </p>
        )}
        {metadataUnavailable && (
          <p className="mb-3 text-ui-11p5 leading-snug text-muted-foreground">
            Couldn't load full details from Hugging Face. Some fields may be
            incomplete.
          </p>
        )}
        <StatGrid hidden={isAudioCppFolderId(model.hubRepoId)}>
          <StatRow label="Updated" value={updatedLabel} icon={Calendar03Icon} />
          {createdLabel && (
            <StatRow
              label="Created"
              value={createdLabel}
              icon={CalendarAdd01Icon}
            />
          )}
          {/* The Hub counts no download of a repository without a library name: "0" would be wrong. */}
          {model.downloads !== 0 && (
            <StatRow
              label="Downloads"
              tooltip={downloadsTooltip}
              value={
                model.downloads !== undefined
                  ? formatCompact(model.downloads)
                  : "N/A"
              }
              icon={Download01Icon}
            />
          )}
          <StatRow
            label="Likes"
            value={
              model.likes !== undefined ? formatCompact(model.likes) : "N/A"
            }
            icon={FavouriteIcon}
          />
          {!isDataset && (
            <StatRow label="Parameters" value={paramsLabel} icon={CpuIcon} />
          )}
          {libraryLabel && (
            <StatRow
              label="Library"
              value={libraryLabel}
              icon={LibrariesIcon}
            />
          )}
          {isDataset && datasetSize?.numRows != null && (
            <StatRow
              label="Rows"
              value={formatCompact(datasetSize.numRows)}
              icon={Database02Icon}
            />
          )}
          {isDataset && datasetSizeBytes != null && (
            <StatRow
              label="Size"
              value={formatBytes(datasetSizeBytes)}
              icon={HardDriveIcon}
            />
          )}
          {isDataset &&
            datasetSize?.numSplits != null &&
            datasetSize.numSplits > 0 && (
              <StatRow
                label="Splits"
                value={String(datasetSize.numSplits)}
                icon={LayersLogoIcon}
              />
            )}
          {languages.length > 0 && (
            <StatRow
              label="Languages"
              value={
                languages.length > 3
                  ? `${languages.slice(0, 3).join(", ")} +${languages.length - 3}`
                  : languages.join(", ")
              }
              icon={InternetIcon}
            />
          )}
          <StatRow label="License" value={licenseLabel} icon={LicenseIcon} />
        </StatGrid>
        <ModelStatusChips
          isDataset={isDataset}
          isGguf={model.isGguf}
          // Models of the Audio page can run on the processor too.
          chatOnly={chatOnly && !mlxRunsHere && !(loadsCpuCheckpoints && audioPage)}
          runsOnCpu={cpuRunsHere}
          unslothSupport={unslothSupport}
          vramInfo={runsOnMediaRuntime || cpuRunsHere ? null : vramInfo}
          fp8DequantOnly={
            !isDataset &&
            fp8MayRunDequantized(
              {
                id: model.hubRepoId ?? model.id,
                isGguf: model.isGguf,
                quantMethod: model.quantMethod,
              },
              checkpointQuantDequantOnly,
            )
          }
        />
      </div>

      <div className="max-w-[var(--hub-readme-measure)] space-y-4 pt-4">
        {!readmeRepoId && model.audioAbout && (
          <p className="text-ui-13 leading-6 text-foreground">{model.audioAbout}</p>
        )}
        {readmeReady && readmeRepoId && (
          <ModelReadme
            repoId={readmeRepoId}
            kind={isDataset ? "dataset" : "model"}
            subject={readmeSubject}
          />
        )}
      </div>
    </div>
  );
});
