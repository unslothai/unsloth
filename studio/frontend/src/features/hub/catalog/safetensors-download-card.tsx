// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  confirmedCheckComplete,
  confirmedSdxlCheckpoints,
  forgetSdxlCheckpoints,
  rememberedSdxlCheckpoints,
  rememberSdxlCheckpoints,
} from "../lib/sdxl-checkpoints";
import {
  formatDownloadBytes,
  sharedFilesNote,
  imageCheckpointSelection,
  type ImageCheckpointFile,
} from "../download-manager/required-assets";
import { MediaDownloadChoices } from "./media-download-choices";
import { type DownloadOffer, offerTitle } from "@/features/media-catalog";
import { useHubDownloadPlan, useHubQueue } from "../download-manager/use-hub-download-queue";
import { HubPlanProgress } from "../download-manager/hub-plan-progress";
import { useRequiredAssetsDownload, type AssetRuntime } from "./use-required-assets-download";
import { useHfEndpoint } from "@/lib/hf-endpoint";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useEffect, useMemo, useState } from "react";
import { useHttpPartialsResumable, useRepoDownload } from "../download-manager";
import { useOnlineStatus } from "../hooks/use-online-status";
import { useSharedBytes } from "../hooks/use-shared-bytes";
import { deleteCachedModel } from "../inventory";
import type { ModelInventoryFormat } from "../inventory";
import {
  artifactForRepoId,
  groupForRepoId,
  IMAGE_CATALOG,
  loadSpecFor,
  VIDEO_CATALOG,
} from "@/features/model-picker/components/model-selector/model-catalog";
import { bumpInventoryVersion } from "../stores/inventory-events";
import { fetchModelSize, type ModelSizeInfo } from "../lib/dataset-size";
import { deleteBlocker } from "../lib/delete-blocker";
import { formatBytes } from "../lib/format";
import { fingerprintToken } from "../lib/token-fingerprint";
import { useHfTokenStore } from "../stores/hf-token-store";
import { DotTag } from "./dot-tag";
import {
  CardDivider,
  DeleteConfirmDialog,
  DownloadActionButton,
  DownloadCard,
  HostNote,
  ModelRunActionButton,
  useConfigureIntent,
} from "./download-card";
import { QuantOptionsMenu } from "./gguf-download-card";
import { MlxUpdateAction, useMlxRootUpdate } from "./mlx-update-action";
import { useCardDelete } from "./use-card-delete";
import {
  DeleteImpactSummary,
  deleteConfirmGate,
  listedDependents,
  useDeleteImpact,
} from "./delete-impact";
import {
  isRepoDownloadProgress,
  useDownloadCardState,
} from "./use-download-card-state";

function formatModelLabel(modelFormat?: ModelInventoryFormat | null): string {
  if (modelFormat === "adapter") return "Adapter";
  if (modelFormat === "checkpoint") return "Checkpoint";
  if (!modelFormat || modelFormat === "safetensors") return "Safetensors";
  return "Model";
}

function formatModelTone(
  modelFormat?: ModelInventoryFormat | null,
): "checkpoint" | "adapter" {
  return modelFormat === "adapter" ? "adapter" : "checkpoint";
}

export function SafetensorsDownloadCard({
  repoId,
  isDownloaded,
  isPartial = false,
  partialTransport = null,
  partialResumable = false,
  companionPrefetch = false,
  holdsFolders = false,
  modelFormat,
  isActive,
  isLoadingThisModel,
  cachePath,
  knownBytes,
  knownTotalBytes,
  onRun,
  onConfigure,
  configureIntent,
  onRunCheckpoint,
  onRunPlanned,
  runPending = false,
  onChange,
  assetRuntime: taggedRuntime,
  untagged = false,
  revision,
  checkMlxUpdate = false,
  loadId,
}: {
  repoId: string;
  isDownloaded: boolean;
  isPartial?: boolean;
  partialTransport?: string | null;
  partialResumable?: boolean;
  companionPrefetch?: boolean;
  /** Precision folders are cached though the root is not: Delete still applies. */
  holdsFolders?: boolean;
  modelFormat?: ModelInventoryFormat | null;
  isActive: boolean;
  isLoadingThisModel: boolean;
  cachePath?: string | null;
  knownBytes?: number | null;
  knownTotalBytes?: number | null;
  onRun?: () => void;
  onConfigure?: () => void;
  configureIntent?: number;
  onRunCheckpoint?: (filename: string) => void;
  /** Run for a model whose download plan has nothing left. */
  onRunPlanned?: (offer?: DownloadOffer) => void;
  runPending?: boolean;
  onChange?: () => void;
  assetRuntime?: AssetRuntime;
  untagged?: boolean;
  revision?: string;
  /** A downloaded MLX root checkpoint: offer Update when the Hub has newer weights. */
  checkMlxUpdate?: boolean;
  loadId?: string | null;
}) {
  const hfToken = useHfTokenStore((s) => s.token);
  const online = useOnlineStatus();
  const taggedPage = taggedRuntime === "audio" ? undefined : taggedRuntime;
  const discoverCheckpoints =
    (taggedPage !== undefined || untagged) &&
    !repoId.toLowerCase().startsWith("unsloth/") &&
    !groupForRepoId(repoId, IMAGE_CATALOG) &&
    !artifactForRepoId(repoId, VIDEO_CATALOG);
  const hfEndpoint = useHfEndpoint();
  const sizeKey = `${hfEndpoint}::${repoId}::${fingerprintToken(hfToken)}`;
  const [metadata, setMetadata] = useState<{ key: string; info: ModelSizeInfo | null; choices?: ImageCheckpointFile[] }>();
  const info = metadata?.key === sizeKey ? metadata.info : undefined;
  const remembered = useMemo(
    () => (discoverCheckpoints && !online ? rememberedSdxlCheckpoints(repoId, revision) : undefined),
    [discoverCheckpoints, online, repoId, revision],
  );
  const choices = !discoverCheckpoints
    ? undefined
    : metadata?.key === sizeKey
      ? metadata.choices
      : remembered;
  const assetRuntime = taggedRuntime ?? (choices?.length ? (choices[0].page ?? "images") : undefined);
  const job = useRepoDownload({
    kind: "model",
    repoId,
    activeVariant: null,
    autoAdopt: true,
    includeScopedJobs: true,
  });

  const progress = job.progress;
  const cancelling = job.cancelling;
  const setJobExpectedBytes = job.setExpectedBytes;

  const [picked, setPicked] = useState<{ key: string; filename: string }>();
  const queuedFilename = useHubQueue((state) =>
    state.plans.find((plan) => plan.origin?.repoId === repoId && plan.origin.filename)?.origin?.filename,
  );
  const { active, selected: checkpoint } = imageCheckpointSelection(
    repoId, choices, picked?.key === sizeKey ? picked.filename : undefined,
    queuedFilename, progress?.scopedFiles,
  );
  const activeFilename = active?.filename;
  // A reopened card keeps the transferred file selected when its queue entry disappears.
  useEffect(() => {
    if (activeFilename) setPicked({ key: sizeKey, filename: activeFilename });
  }, [sizeKey, activeFilename]);
  const builtIn = loadSpecFor(repoId, VIDEO_CATALOG);
  const discovering = discoverCheckpoints && online && info === undefined;
  const assets = useRequiredAssetsDownload({
    repoId,
    filename: checkpoint?.filename,
    loadedFile: builtIn?.kind === "single_file" ? builtIn.filename : undefined,
    runtime: discovering ? undefined : assetRuntime,
    modelLabel: checkpoint?.filename,
  });
  // Image, video and audio models fetch what this computer needs, not the repository.
  const planned = assetRuntime && !discovering ? assets.plan : null;
  // The best build of the model for this PC, which can lie in another repository.
  const offer = checkpoint ? undefined : assets.offer;
  const plannedBytes = planned?.required_bytes ? planned.total_bytes : null;
  const installed = checkpoint
    ? assets.checkpointInstalled
    : isDownloaded || plannedBytes === 0;
  const partial = !checkpoint && isPartial && plannedBytes !== 0;
  const run = checkpoint ? onRunCheckpoint?.bind(null, checkpoint.filename) : onRun ?? (plannedBytes === 0 ? onRunPlanned?.bind(null, offer) : undefined);
  const modelTotalBytes =
    knownBytes && knownBytes > 0
      ? knownBytes
      : info?.weightsBytes ?? info?.totalBytes ?? null;
  const [deleteRepoOpen, setDeleteRepoOpen] = useState(false);
  // Without the preview, Delete stayed enabled for a base an installed image GGUF needs.
  const deleteImpact = useDeleteImpact(
    deleteRepoOpen && Boolean(repoId),
    repoId ?? "",
  );
  const { deleting, runDelete } = useCardDelete({
    action: () =>
      deleteCachedModel(
        repoId,
        undefined,
        hfToken || undefined,
        cachePath ?? undefined,
        false,
        listedDependents(deleteImpact),
      ),
    resourceName: "model",
    successMessage: () => `Deleted ${repoId}`,
    onSuccess: () => {
      setDeleteRepoOpen(false);
      onChange?.();
    },
  });

  useEffect(() => {
    if (knownBytes && knownBytes > 0) {
      setJobExpectedBytes(knownBytes);
      if (!discoverCheckpoints) return;
    }
    if (!online) return;
    if (!repoId) return;
    const controller = new AbortController();
    const { signal } = controller;
    void fetchModelSize(repoId, hfToken || undefined, signal, revision)
      .then(async (info) => {
        if (signal.aborted) return;
        const currentRevision = info?.revision ?? revision;
        if (currentRevision) forgetSdxlCheckpoints(repoId, currentRevision);
        const choices = discoverCheckpoints && info
          ? await confirmedSdxlCheckpoints(repoId, info, hfToken || undefined, signal, untagged || taggedPage === "video", untagged ? undefined : taggedPage)
          : undefined;
        if (signal.aborted) return;
        if (choices?.length) rememberSdxlCheckpoints(repoId, choices, currentRevision);
        else if (choices && info && confirmedCheckComplete(info)) forgetSdxlCheckpoints(repoId);
        setMetadata({ key: sizeKey, info, choices });
        const upstream = info?.weightsBytes ?? info?.totalBytes;
        if (!knownBytes && upstream) setJobExpectedBytes(upstream);
      })
      .catch((err) => {
        if (signal.aborted) return;
        if (revision) forgetSdxlCheckpoints(repoId, revision);
        setMetadata({ key: sizeKey, info: null });
        if (import.meta.env.DEV) {
          console.debug("Model size lookup failed", err);
        }
      });
    return () => {
      controller.abort();
    };
  }, [repoId, hfToken, sizeKey, setJobExpectedBytes, knownBytes, online, discoverCheckpoints, untagged, taggedPage, revision]);

  // The size of a planned model has them left out already.
  const shared = useSharedBytes(
    online && !assetRuntime && !checkpoint && !installed && !isPartial ? repoId : null,
    hfToken,
  );

  const repoDownloading = isRepoDownloadProgress(progress);
  const downloading = repoDownloading &&
    (!checkpoint || progress?.variant === null || progress?.scopedFiles?.includes(checkpoint.filename) === true);
  const repoPeerActive = job.repoPeerActive || (repoDownloading && !downloading);
  const partialsResumable = useHttpPartialsResumable();
  const downloadAction = useDownloadCardState({
    job,
    variant: downloading ? (progress?.variant ?? null) : null,
    expectedBytes: modelTotalBytes ?? 0,
    downloading,
    disabled: isLoadingThisModel || cancelling || repoPeerActive,
    isPartial,
    partialTransport,
    partialResumable,
    partialsResumable,
  });
  const hubPlan = useHubDownloadPlan(repoId, checkpoint?.filename);
  const repositoryBytes = info?.weightsBytes ?? null;
  const plannedHere = (planned?.required_bytes ?? 0) - (planned?.total_bytes ?? 0);
  const ownBytes = checkpoint
    ? checkpoint.bytes
    : assetRuntime && installed
      ? knownTotalBytes || knownBytes || plannedHere
      : modelTotalBytes;
  const unplanned = Boolean(assetRuntime) && !discovering && !installed;
  const formatOwn = assetRuntime && installed && !checkpoint ? formatDownloadBytes : formatBytes;
  const ownSize = shared
    ? formatBytes(shared.downloadBytes)
    : ownBytes && ownBytes > 0 ? formatOwn(ownBytes) : null;
  // Without a plan the size of the download is not known; the repository's would be wrong.
  const sizeLabel = unplanned && !planned
    ? planned === null ? "Size not known" : null
    : !installed && plannedBytes
      ? formatDownloadBytes(plannedBytes)
      : unplanned && !checkpoint && ownSize
        ? `Whole repository, ${ownSize}`
        : ownSize;
  const showDownloadAction = !hubPlan && (
    !installed || downloading || cancelling || downloadAction.starting);
  const showRunAction = !hubPlan &&
    Boolean(run) &&
    !discovering &&
    installed &&
    !partial &&
    !downloading &&
    !cancelling &&
    !downloadAction.starting &&
    !isLoadingThisModel;
  useConfigureIntent(
    configureIntent,
    showRunAction && !checkpoint && onConfigure ? onConfigure : null,
  );
  const mlxRootStale = useMlxRootUpdate(
    repoId,
    loadId,
    checkMlxUpdate && installed && !checkpoint && !isPartial,
  );
  const showUpdateAction =
    mlxRootStale &&
    !hubPlan &&
    !downloading &&
    !repoPeerActive &&
    !cancelling &&
    !downloadAction.starting &&
    !isActive &&
    !isLoadingThisModel &&
    !runPending;
  const deleteBlocked = deleteBlocker({
    inUse: isActive,
    loading: isLoadingThisModel || runPending,
    downloading: downloading || repoPeerActive,
  });

  return (
    <div className="flex w-full flex-col gap-2">
      <DownloadCard
        footer={
          hubPlan ? (
            <HubPlanProgress plan={hubPlan} />
          ) : assets.hostNote && !installed ? (
            <HostNote text={assets.hostNote} />
          ) : undefined
        }
        job={job}
        progress={downloading ? progress : null}
        dialogs={
          <DeleteConfirmDialog
            open={deleteRepoOpen}
            onOpenChange={(o) => {
              if (!o && !deleting) setDeleteRepoOpen(false);
            }}
            title="Delete cached model?"
            deleting={deleting}
            {...deleteConfirmGate(deleteImpact)}
            onConfirm={() => void runDelete()}
            description={
              <>
                This will remove{" "}
                <span className="font-medium text-foreground">{repoId}</span>{" "}
                and its downloaded files from disk. You can re-download it later.
                <DeleteImpactSummary impact={deleteImpact} />
              </>
            }
          />
        }
      >
        <div className="relative flex h-9 min-w-0 flex-1 items-center pl-3 pr-2">
          <span className="flex min-w-0 items-center gap-1.5 text-ui-12 text-muted-foreground">
            {checkpoint && (
              <select
                aria-label={assetRuntime === "video" ? "Video checkpoint" : "Image checkpoint"}
                className="min-w-0 truncate rounded bg-background text-foreground"
                value={checkpoint.filename}
                disabled={downloading || Boolean(hubPlan) || assets.checking}
                onChange={(event) => setPicked({ key: sizeKey, filename: event.target.value })}
              >
                {choices?.map((file) => (
                  <option key={file.filename}>{file.filename}</option>
                ))}
              </select>
            )}
            {installed && <DotTag tone="success" label="On device" />}
            {!installed && downloading && (
              <DotTag tone="downloading" label="Downloading" />
            )}
            {!installed && partial && !downloading && (
              <Tooltip>
                <TooltipTrigger asChild={true}>
                  <span className="inline-flex">
                    <DotTag tone="warning" label="Partial" />
                  </span>
                </TooltipTrigger>
                <TooltipContent side="top" sideOffset={4}>
                  {downloadAction.partialHint}
                </TooltipContent>
              </Tooltip>
            )}
            {!checkpoint && (
              <DotTag tone={formatModelTone(modelFormat)} label={offer && !isDownloaded ? offerTitle(offer) : formatModelLabel(modelFormat)} />
            )}
            {sizeLabel && (
              <span
                className="tabular-nums"
                title={(shared && sharedFilesNote([{ repoId, bytes: 0, ...shared }])) ?? undefined}
              >
                {sizeLabel}
              </span>
            )}
          </span>
          <div className="ml-auto flex items-center gap-0.5">
            {!/^([/\\~.]|[A-Za-z]:)/.test(repoId) &&
              (isDownloaded || isPartial || companionPrefetch || holdsFolders) && (
              <QuantOptionsMenu
                repoId={repoId}
                label={repoId}
                downloaded={isDownloaded}
                deleteBlocked={deleteBlocked}
                onDelete={() => setDeleteRepoOpen(true)}
                buttonClassName="ml-0.5 size-7"
                iconClassName="size-4"
              />
            )}
          </div>
        </div>
        {(showDownloadAction || showUpdateAction) && !showRunAction && <CardDivider />}
        {showUpdateAction && (
          <MlxUpdateAction
            repoId={repoId}
            variant={null}
            expectedBytes={modelTotalBytes ?? 0}
            cachePath={cachePath}
          />
        )}
        {showDownloadAction && (
          <DownloadActionButton
            downloading={downloadAction.downloading}
            cancelling={downloadAction.cancelling}
            loading={discovering || downloadAction.starting || assets.checking}
            isPartial={!checkpoint && downloadAction.isPartial}
            partialResumable={downloadAction.partialResumable}
            stopMode={downloadAction.stopMode}
            progressPercent={downloadAction.progressPercent}
            disabled={discovering || downloadAction.disabled || assets.checking}
            onClick={() => {
              if (downloading) downloadAction.onClick();
              else void assets.request(checkpoint ? bumpInventoryVersion : downloadAction.onClick);
            }}
            className={repoPeerActive ? "opacity-70" : undefined}
          />
        )}
        {assetRuntime && !checkpoint && showDownloadAction && !downloading && (
          planned === null || (plannedBytes && repositoryBytes && repositoryBytes > plannedBytes) ? (
          <MediaDownloadChoices
            repoId={repoId}
            disabled={downloadAction.disabled || assets.checking}
            needed={plannedBytes && !offer ? {
              label: "What this PC needs",
              hint: "The files the model runs with here",
              bytes: plannedBytes,
              start: () => void assets.request(downloadAction.onClick),
            } : null}
            readDense={offer || assetRuntime === "audio" || !plannedBytes ? null : async () => {
              const dense = await assets.readDensePlan();
              return dense.total_bytes > plannedBytes
                ? {
                    label: "16-bit files",
                    hint: "For the model precision Off (bf16)",
                    bytes: dense.total_bytes,
                    start: () => void assets.request(downloadAction.onClick, true),
                  }
                : null;
            }}
            repository={{
              label: "Whole repository",
              hint: "Every weight file, also those Studio does not read",
              bytes: repositoryBytes,
              start: downloadAction.onClick,
            }}
          />
          ) : (
            // Keeps Download in place while the sizes come in.
            <span aria-hidden="true" className="mr-1 size-7 shrink-0" />
          )
        )}
        {hubPlan && <span className="px-3 text-ui-12 text-muted-foreground">Downloading…</span>}
        {showRunAction && run && (
          <ModelRunActionButton
            label={`Configure and run ${checkpoint?.filename ?? repoId}`}
            onClick={run}
            loading={runPending}
            onConfigure={checkpoint ? undefined : onConfigure}
          />
        )}
      </DownloadCard>
      {assets.dialog}
    </div>
  );
}
