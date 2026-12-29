// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import {
  type SttEngine,
  cancelSttDownload,
  fetchSttStatusLight,
  loadSttModel,
  sttEngineFor,
  sttEngineStatusFor,
} from "@/features/chat/adapters/studio-model-dictation-adapter";
import {
  finishExternalJob,
  startExternalJob,
  updateExternalJob,
} from "@/features/hub/download-manager/external-jobs";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { invalidateGgufVariantsCache } from "@/features/hub/inventory/api";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import {
  type SttModel,
  getSttModelRepo,
  sttModelName,
  sttModelVariant,
  useVoiceSettingsStore,
} from "../stores/voice-settings-store";
import {
  isSameSttAttempt,
  shouldRecheckSttReplacement,
  SttDownloadTrackers,
  sttReplacementAction,
} from "./stt-download-trackers";

const POLL_MS = 750;
// A starting worker that reports nothing yet must not read as finished.
const START_GRACE_MS = 8_000;

const trackers = new SttDownloadTrackers();
const warmSelectedVoiceModelOnComplete = new Map<string, boolean>();
const trackedVariants = new Map<string, string | null>();
const trackedDownloadIds = new Map<string, string | null>();
const trackedStartedAt = new Map<string, number>();
const replacementChecks = new Map<string, string>();

interface TrackSttDownloadOptions {
  warmSelectedVoiceModelOnComplete?: boolean;
  engine?: SttEngine;
  repoId?: string;
  ggufVariant?: string | null;
  downloadId?: string | null;
}

function trackerKey(model: SttModel, engine?: SttEngine): string {
  return engine && engine !== "transformers" ? `${engine}:${model}` : model;
}

function jobKey(model: SttModel, engine?: SttEngine): string {
  return engine && engine !== "transformers"
    ? `stt:${engine}:${model}`
    : `stt:${model}`;
}

async function loadAndAnnounce(
  model: SttModel,
  engine?: SttEngine,
  ggufVariant?: string | null,
  live = false,
): Promise<boolean> {
  try {
    await loadSttModel(model, engine, undefined, undefined, ggufVariant, undefined, live);
    toast.success(
      translate("settings.voice.dictation.sttModelReady", {
        model: sttModelName(model),
      }),
    );
    return true;
  } catch (error) {
    toast.error(translate("settings.voice.dictation.sttModelFailed"), {
      description: error instanceof Error ? error.message : undefined,
    });
    return false;
  }
}

function voiceWaitsFor(model: SttModel): boolean {
  const voice = useChatRuntimeStore.getState();
  return voice.selectedSttModelId === model && voice.sttSlotDownload !== null;
}

function settle(
  model: SttModel,
  outcome: "complete" | "cancelled" | "error",
  error?: string | null,
  engine?: SttEngine,
): void {
  const key = trackerKey(model, engine);
  finishExternalJob(jobKey(model, engine), outcome, error);
  // A cached listing would still call the new quant not downloaded.
  if (outcome === "complete" && isAudioCppFolderId(model)) {
    invalidateGgufVariantsCache(model);
  }
  trackers.stop(key);
  const shouldWarmVoiceModel =
    warmSelectedVoiceModelOnComplete.get(key) ?? true;
  warmSelectedVoiceModelOnComplete.delete(key);
  const tracked = trackedVariants.get(key);
  trackedVariants.delete(key);
  trackedDownloadIds.delete(key);
  trackedStartedAt.delete(key);
  // Don't warm after a model, quant or engine switch; that would undo its unload.
  const { sttModel, sttGgufVariant, dictationEngine } =
    useVoiceSettingsStore.getState();
  const variant = sttModelVariant(model, sttGgufVariant);
  const warm =
    shouldWarmVoiceModel &&
    outcome === "complete" &&
    dictationEngine === "model" &&
    sttModel === model &&
    // An adopted download's quant is unknown, so it only matches an unpinned row.
    (tracked === undefined ? variant === null : tracked === variant);
  const voice = useChatRuntimeStore.getState();
  const waited = voiceWaitsFor(model);
  const forVoice = waited && outcome === "complete" && voice.voiceMode === "active";
  if (waited && !forVoice) voice.setSttSlotDownload(outcome === "complete" ? null : "needed");
  if (warm || forVoice) {
    void loadAndAnnounce(model, engine, forVoice ? voice.selectedSttVariant || undefined : variant, forVoice).then((loaded) => {
      if (!forVoice || !voiceWaitsFor(model)) return;
      const now = useChatRuntimeStore.getState();
      now.setSttSlotDownload(null);
      if (loaded && now.voiceMode === "active") now.setSttSlotLoaded(true);
    });
  }
}

async function poll(
  model: SttModel,
  startedAt: number,
  engine?: SttEngine,
): Promise<void> {
  const key = trackerKey(model, engine);
  const requestedDownloadId = trackedDownloadIds.get(key);
  let status: Awaited<ReturnType<typeof fetchSttStatusLight>>;
  try {
    status = await fetchSttStatusLight(
      engine === undefined || engine === "transformers" ? model : undefined,
    );
  } catch {
    return;
  }
  if (!trackers.has(key)) return;
  if (trackedDownloadIds.get(key) !== requestedDownloadId) return;

  const engineStatus = sttEngineStatusFor(status, model, engine);
  const download = engineStatus?.download;
  if (
    requestedDownloadId &&
    download?.download_id &&
    requestedDownloadId !== download.download_id
  ) {
    // Row-level downloaded_models could be an older quant; attempt history decides.
    if (download.completed_download_ids?.includes(requestedDownloadId)) {
      settle(model, "complete", undefined, engine);
      return;
    }
    const elapsed = Date.now() - (trackedStartedAt.get(key) ?? startedAt);
    if (elapsed > START_GRACE_MS) {
      settle(
        model,
        "error",
        translate("settings.voice.dictation.sttDownloadFailed"),
        engine,
      );
    }
    return;
  }

  if (download?.downloading && download.model === model) {
    updateExternalJob(jobKey(model, engine), {
      downloadedBytes: download.bytes_done ?? 0,
      expectedBytes: download.bytes_total ?? 0,
    });
    return;
  }

  // Check cancel first: another cached quant makes the row read as complete.
  if (download?.cancelled && (download.cancelled_model ?? model) === model) {
    settle(model, "cancelled", undefined, engine);
    return;
  }
  if (download?.error) {
    settle(model, "error", download.error, engine);
    return;
  }
  if (engineStatus?.downloaded_models.includes(model)) {
    settle(model, "complete", undefined, engine);
    return;
  }
  if (Date.now() - (trackedStartedAt.get(key) ?? startedAt) > START_GRACE_MS) {
    settle(
      model,
      "error",
      translate("settings.voice.dictation.sttDownloadFailed"),
      engine,
    );
  }
}

export function isTrackingSttDownload(
  model: SttModel,
  engine?: SttEngine,
  downloadId?: string | null,
): boolean {
  const key = trackerKey(model, engine ?? sttEngineFor(model));
  return isSameSttAttempt(
    trackers.has(key),
    trackedDownloadIds.get(key),
    downloadId,
  );
}

function trackSttDownloadNow(
  model: SttModel,
  options: TrackSttDownloadOptions,
): void {
  const resolvedEngine = options.engine ?? sttEngineFor(model);
  const key = trackerKey(model, resolvedEngine);
  const wasTracking = trackers.has(key);
  const previousDownloadId = trackedDownloadIds.get(key);
  const changedAttempt =
    options.downloadId !== undefined &&
    previousDownloadId !== options.downloadId;
  if (options.ggufVariant !== undefined) {
    trackedVariants.set(key, options.ggufVariant);
  }
  if (options.downloadId !== undefined) {
    if (trackedDownloadIds.get(key) !== options.downloadId) {
      trackedStartedAt.set(key, Date.now());
    }
    trackedDownloadIds.set(key, options.downloadId);
  }
  if (wasTracking && !changedAttempt) {
    if (options.warmSelectedVoiceModelOnComplete !== false)
      warmSelectedVoiceModelOnComplete.set(key, true);
    return;
  }
  warmSelectedVoiceModelOnComplete.set(
    key,
    options.warmSelectedVoiceModelOnComplete ?? true,
  );
  if (!trackedStartedAt.has(key)) trackedStartedAt.set(key, Date.now());
  startExternalJob({
    key: jobKey(model, resolvedEngine),
    repoId: options.repoId ?? getSttModelRepo(model),
    variant: isAudioCppFolderId(model)
      ? (trackedVariants.get(key) ?? null)
      : sttModelName(model),
    expectedBytes: 0,
    cancel: async () => {
      try {
        await cancelSttDownload(
          model,
          resolvedEngine,
          trackedVariants.get(key),
          trackedDownloadIds.get(key),
        );
      } catch (error) {
        toast.error(
          translate("settings.voice.dictation.sttCancelDownloadFailed"),
          { description: error instanceof Error ? error.message : undefined },
        );
        // Rethrow so the row leaves "cancelling"; progress never resets it
        throw error;
      }
    },
  });
  if (wasTracking) return;
  const startedAt = Date.now();
  const timer = window.setInterval(() => {
    void poll(model, startedAt, resolvedEngine);
  }, POLL_MS);
  trackers.start(key, () => window.clearInterval(timer));
  void poll(model, startedAt, resolvedEngine);
}

async function confirmSttDownloadReplacement(
  model: SttModel,
  options: TrackSttDownloadOptions,
  resolvedEngine: SttEngine,
  key: string,
  previousDownloadId: string,
): Promise<void> {
  const candidate = options.downloadId;
  if (!candidate || replacementChecks.get(key) === candidate) return;
  replacementChecks.set(key, candidate);
  let retry = false;
  try {
    const status = await fetchSttStatusLight(
      resolvedEngine === "transformers" ? model : undefined,
    );
    const download = sttEngineStatusFor(status, model, resolvedEngine)?.download;
    const candidateCompleted =
      download?.completed_download_ids?.includes(candidate) ?? false;
    if (download?.download_id === candidate || candidateCompleted) {
      const current = trackedDownloadIds.get(key);
      const action = sttReplacementAction(
        trackers.has(key),
        current,
        previousDownloadId,
        candidate,
        download?.download_id,
        candidateCompleted,
      );
      if (action === "track") {
        trackSttDownloadNow(model, options);
      } else if (action === "retry") {
        retry = true;
      }
    }
  } catch {
    retry = true;
  } finally {
    if (replacementChecks.get(key) === candidate) replacementChecks.delete(key);
  }
  if (retry) {
    window.setTimeout(() => {
      if (
        shouldRecheckSttReplacement(trackedDownloadIds.get(key), candidate)
      ) {
        void confirmSttDownloadReplacement(
          model,
          options,
          resolvedEngine,
          key,
          previousDownloadId,
        );
      }
    }, POLL_MS);
  }
}

export function trackSttDownload(
  model: SttModel,
  options: TrackSttDownloadOptions = {},
): void {
  const resolvedEngine = options.engine ?? sttEngineFor(model);
  const key = trackerKey(model, resolvedEngine);
  const previousDownloadId = trackedDownloadIds.get(key);
  if (voiceWaitsFor(model)) useChatRuntimeStore.getState().setSttSlotDownload("downloading");
  if (
    trackers.has(key) &&
    previousDownloadId &&
    options.downloadId &&
    previousDownloadId !== options.downloadId
  ) {
    void confirmSttDownloadReplacement(
      model,
      options,
      resolvedEngine,
      key,
      previousDownloadId,
    );
    return;
  }
  trackSttDownloadNow(model, options);
}
