// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { requestScopedLocalPromptQueueStop } from "@/features/chat/utils/prompt-queue-boundary";
import {
  dismissLoadFailureToasts,
  LOAD_FAILURE_TOAST_DURATION,
  trackLoadFailureToast,
} from "@/lib/load-failure-toasts";
import { modelErrorParts } from "@/lib/model-error-message";
import { modelErrorToast } from "@/lib/model-error-toast";
import { useCallback, useEffect, useRef, useState } from "react";
import { isAccountOwner } from "@/features/auth";
import {
  cancelPreStreamRunReservations,
  confirmStopRunningChatsIfNeeded,
  listGgufVariants,
  listLoras,
  loadModel,
  offloadCountsFrom,
  offloadWarning,
  requestLocalPromptQueueStop,
  syncKeepModelsLoaded,
  unloadModel,
  useChatRuntimeStore,
} from "@/features/chat";
import {
  fetchSttStatusLight,
  sttEngineStatusFor,
} from "@/features/chat/adapters/studio-model-dictation-adapter";
import { shouldRestorePreviousModel } from "@/features/chat/lib/restore-previous-model";
import { useSpeechModelLoadsStore } from "@/features/chat/voice/speech-model-loader";
import type { LoadModelRequest } from "@/features/chat/types/api";
import { useStagedDownload } from "@/features/hub/download-manager";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import type {
  ModelOption,
  ModelSelectorChangeMeta,
} from "@/features/model-picker/components/model-selector/types";
import { cancelNpuDownload } from "@/features/npu";
import { confirmRemoteCodeIfNeeded } from "@/features/security";
import { updateMultiModelMode } from "../../settings/api/multi-model";
import {
  evictedSlotsFrom,
  evictedToastOptions,
  resyncEvicted,
} from "@/lib/evicted-toast";
import { fetchSystemInfo } from "@/hooks/use-system";
import { toast } from "@/lib/toast";
import { audioSlotRoutingId, getAudioDownloadPlan } from "../api";
import {
  type AudioFailureContext,
  audioFailureActions,
  audioFailureOf,
} from "../audio-failure-actions";
import type { GenerateAction } from "../generate-blocker";
import {
  type AudioBusy,
  audioCppRuntimeProblem,
  audioEjectId,
  audioModelToReplace,
  audioRestoreRequest,
  canTransitionAudioMode,
  chatModelReadsAloud,
  exactGgufLoadSelector,
  expectedGgufDownloadBytes,
  isGgufTtsTarget,
  isTtsAudioType,
  macTtsPickAction,
  resolveAudioPickTask,
  selectAutoGgufVariant,
  stagedTtsLoadIsOwned,
  trainedTtsCheckpointIsLoadable,
  trainedTtsCheckpointIsRunnableOnMac,
} from "../audio-page-policy";
import {
  TTS_MAX_TOKENS,
  TTS_PROMPT_CONTEXT_RESERVE,
} from "../audio-workspace-constants";
import {
  audioModelLabel,
  type CreateMode,
  loadedAudioKind,
  type RemoteCodeApproval,
} from "../audio-workspace-utils";
import {
  audioModelRequiresRemoteCode,
  audioPageTaskFor,
  ggufSiblingFor,
  musicGenerationRequiresCuda,
  sttSidecarKeyFor,
  usesNativeAudioRuntime,
} from "../catalog";
import { useAudioTranscribeStore } from "../stores/audio-transcribe-store";
import { useAudioWorkspaceStore } from "../stores/audio-workspace-store";
import { listingForTool } from "../audio-cpp-catalog";
import { type NpuTtsModel, npuTtsModelFor } from "../npu-speech";
import { downloadNpuTts } from "../npu-tts-download";
import { toolForLoaded, toolsOf } from "../model-tools";
import { isJob, type SimpleTool, workflowOfTool } from "../simple/jobs";
import { labelOf } from "../simple/tools";
import { pauseTheStory } from "../story/story-run";
import { type AudioWorkflowId, slotForWorkflow } from "../workflows";
import type { AudioHostState } from "./audio-host-state";
import { audioCatalogNow, sttEngineOf } from "./use-audio-catalog";
import { useRunQueueStore } from "./use-run-queue";
import type { SttSidecar } from "./use-stt-sidecar";
import { useSimpleMode } from "../stores/simple-mode";

const STT_STATUS_POLL_MS = 30_000;

const waitText = (busy: AudioBusy) =>
  busy === "transcribing"
    ? "It is still writing. Stop it first, or give it a moment."
    : "A model is opening. Give it a moment.";

function hasBundledSpeechDecoder(meta: ModelSelectorChangeMeta): boolean {
  return meta.isDownloaded === true && meta.audioType === "audio_vlm";
}

async function keepBothLoaded(): Promise<void> {
  try {
    const mode = await updateMultiModelMode(
      "fit",
      "Failed to save model memory settings.",
    );
    syncKeepModelsLoaded(mode);
    toast.success("Keep multiple models loaded is now When they fit", {
      description:
        "Pick the chat model again and Unsloth keeps it beside the speech model.",
    });
  } catch (error) {
    toast.error(
      error instanceof Error
        ? error.message
        : "Failed to save model memory settings.",
    );
  }
}

export type AudioLoadFailureHandlers = Pick<
  AudioFailureContext,
  "canUpdateRuntime" | "onUpdateRuntime" | "onChooseModel"
> & { selectCpuDevice: () => void };

export function useAudioModelSlot({
  selectedSpeaker,
  toolRef,
  transcriptWaits,
  onFetchStopped,
  active,
  activeRef,
  busy,
  busyRef,
  setBusy,
  mode,
  setMode,
  modeRef,
  sttFetching,
  refreshStatus,
  audioDevice,
  isMac,
  status,
  releaseTranscribeSelection,
  ejectTranscribeModel,
  ensureSttLoaded,
  sttGgufVariants,
  sttEngines,
  sttEngineFor,
  refreshSttStatus,
  sttLoadedModel,
  selectedSttRepoRef,
  setSelectedSttRepo,
  deferredSttLoad,
  sttLoadingGeneration,
  sttLoadGeneration,
  sttLoadAbort,
  audioCppRuntime,
  selectedSttRepo,
  sttReady,
  sttStatusRefreshGeneration,
}: {
  selectedSpeaker: React.RefObject<string | null>;
  toolRef: React.RefObject<SimpleTool>;
  transcriptWaits: React.RefObject<boolean>;
  onFetchStopped: (tool: SimpleTool) => void;
} & Pick<
  AudioHostState,
  | "active"
  | "activeRef"
  | "busy"
  | "busyRef"
  | "setBusy"
  | "mode"
  | "setMode"
  | "modeRef"
  | "refreshStatus"
  | "audioDevice"
  | "isMac"
  | "status"
> &
  Pick<
    SttSidecar,
    | "releaseTranscribeSelection"
    | "ejectTranscribeModel"
    | "ensureSttLoaded"
    | "sttGgufVariants"
    | "sttEngines"
    | "sttEngineFor"
    | "refreshSttStatus"
    | "sttLoadedModel"
    | "selectedSttRepoRef"
    | "setSelectedSttRepo"
    | "deferredSttLoad"
    | "sttLoadingGeneration"
    | "sttLoadGeneration"
    | "sttLoadAbort"
    | "audioCppRuntime"
    | "selectedSttRepo"
    | "sttReady"
    | "sttStatusRefreshGeneration"
    | "sttFetching"
  >) {
  const ttsLoadInFlight = useRef(false);
  const loadFailureHandlers = useRef<AudioLoadFailureHandlers | null>(null);
  const setLoadFailureHandlers = useCallback(
    (handlers: AudioLoadFailureHandlers) => {
      loadFailureHandlers.current = handlers;
    },
    [],
  );
  const pendingRoutedTtsPick = useRef<{
    repoId: string;
    ggufFilename?: string | null;
    ggufVariant?: string | null;
    loadId?: string | null;
    audioType?: string | null;
    remoteCodeApproval?: RemoteCodeApproval;
    isGguf?: boolean | null;
    deviceOverride?: "cpu";
    tool?: SimpleTool;
  } | null>(null);
  const ttsLoadGeneration = useRef(0);
  const statusRef = useRef(status);
  useEffect(() => {
    statusRef.current = status;
  }, [status]);
  const pendingTtsLoad = useRef<{
    generation: number;
    repoId: string;
    loadTarget: string;
    loadRequestId: string;
    controller: AbortController;
    requestStarted: boolean;
  } | null>(null);

  const ttsPickGeneration = useRef(0);
  const lookup = useRef(0);
  const ttsInspectionGeneration = useRef<number | null>(null);
  const stagedTtsGeneration = useRef(0);
  const pendingStagedTtsLoad = useRef<{
    repoId: string;
    ggufFilename: string | null;
    ggufVariant?: string | null;
    loadId?: string | null;
    audioType?: string | null;
    remoteCodeApproval?: RemoteCodeApproval;
    isGguf?: boolean | null;
    generation: number;
    tool: SimpleTool;
  } | null>(null);
  const stagedTtsTool = useRef<SimpleTool | null>(null);
  const stagedTtsLoadDeferred = useRef(false);
  const [ttsNext, setTtsNext] = useState<string | null>(null);
  const [ttsOpening, setTtsOpening] = useState<string | null>(null);
  const [ttsFor, setTtsFor] = useState<SimpleTool | null>(null);
  const pickModelVariantRef = useRef<
    (id: string, quant?: string, orAny?: boolean, tool?: SimpleTool) => Promise<void>
  >(async () => {});
  // Last good load, for "Load into CPU RAM" after a generation failure.
  const lastTtsLoad = useRef<((device: "cpu") => Promise<void>) | null>(null);
  const lastTtsLoadRequest = useRef<LoadModelRequest | null>(null);
  const lastTtsLoadVariant = useRef<string | null>(null);

  const loadTtsModel = useCallback(
    async (
      repoId: string,
      ggufFilename?: string | null,
      // Non-active HF cache rows load only by snapshot path (loadId).
      loadId?: string | null,
      audioType?: string | null,
      remoteCodeApproval?: RemoteCodeApproval,
      isGguf?: boolean | null,
      // "Load into CPU RAM" from a failed load: the device choice has not re-rendered yet.
      deviceOverride?: "cpu",
      tool: SimpleTool = toolRef.current,
      ggufVariant?: string | null,
    ) => {
      const { setPick, setModel } = useSimpleMode.getState();
      setPick(tool, { id: repoId, file: ggufFilename ?? null, loadId, audioType });
      setTtsFor(tool);
      // ?model= is cleared, so replay a mid-teardown pick from finally.
      if (ttsLoadInFlight.current || busyRef.current === "generating") {
        pendingRoutedTtsPick.current = {
          repoId,
          ggufFilename,
          ggufVariant,
          loadId,
          audioType,
          remoteCodeApproval,
          isGguf,
          deviceOverride,
          tool,
        };
        setTtsNext(repoId);
        return;
      }
      // Claim load gate before awaiting confirmation so picks queue.
      ttsLoadInFlight.current = true;
      const lifecycleLease = useChatRuntimeStore.getState().beginModelLoading();
      if (lifecycleLease === null) {
        ttsLoadInFlight.current = false;
        pendingRoutedTtsPick.current = null;
        setTtsNext(null);
        toast.info("Wait for the current model to finish loading.");
        return;
      }
      const releaseLifecycle = () =>
        useChatRuntimeStore.getState().endModelLoading(lifecycleLease);
      const onNpu = npuTtsModelFor(repoId) !== null;
      const speaksOnNpu = npuTtsModelFor(statusRef.current?.active_model) !== null;
      const keepsChat = onNpu || useChatRuntimeStore.getState().keepModelsLoaded;
      const stopDecision = keepsChat
        ? {
            proceed: true,
            forceCancelActive: false,
            promptQueueThreadIds: [],
            preStreamRunTokens: [],
          }
        : await confirmStopRunningChatsIfNeeded();
      if (!stopDecision.proceed) {
        releaseLifecycle();
        ttsLoadInFlight.current = false;
        // Declining refuses swap: queued picks must not reopen dialog.
        pendingRoutedTtsPick.current = null;
        setTtsNext(null);
        return;
      }
      if (!activeRef.current) {
        releaseLifecycle();
        ttsLoadInFlight.current = false;
        pendingRoutedTtsPick.current = {
          repoId,
          ggufFilename,
          ggufVariant,
          loadId,
          audioType,
          remoteCodeApproval,
          isGguf,
          tool,
        };
        return;
      }
      const generation = ++ttsLoadGeneration.current;
      const loadAgain = (device?: "cpu", forTool?: SimpleTool) =>
        loadTtsModelRef.current(
          repoId,
          ggufFilename,
          loadId,
          audioType,
          remoteCodeApproval,
          isGguf,
          device,
          forTool,
          ggufVariant,
        );
      const controller = new AbortController();
      const loadRequestId = crypto.randomUUID();
      const pending = {
        generation,
        repoId,
        // Cancel must name what was sent, or a pinned dir's cancel is refused.
        loadTarget: loadId || repoId,
        loadRequestId,
        controller,
        requestStarted: false,
      };
      pendingTtsLoad.current = pending;
      const isCurrent = () =>
        generation === ttsLoadGeneration.current && activeRef.current;
      ttsLoadInFlight.current = true;
      busyRef.current = "loading";
      setBusy("loading");
      setTtsNext(null);
      setTtsOpening(repoId);
      const replacesChat =
        !keepsChat &&
        (speaksOnNpu || !statusRef.current?.is_audio) &&
        (statusRef.current?.serving ?? []).some((id) => !npuTtsModelFor(id));
      let restore: { label: string; request: LoadModelRequest } | null = null;
      const tellBox = (message: string, action?: GenerateAction) => {
        toast.dismiss(toastId);
        useSimpleMode.setState({
          failed: {
            tool,
            id: repoId,
            reason: modelErrorParts(message).summary,
            retry: () => loadAgain(deviceOverride, tool),
            action: action && action.onClick !== loadFailureHandlers.current?.onChooseModel ? action : null,
          },
        });
      };
      const quiet = !replacesChat;
      useSimpleMode.setState({ failed: null });
      const toastId = quiet
        ? loadRequestId
        : toast.loading(`Loading ${audioModelLabel(repoId)}…`, {
            description: replacesChat
              ? "Keep multiple models loaded is Off, so this unloads the chat model."
              : undefined,
          });
      try {
        const hfToken = hfApiToken(getHfToken()) ?? null;
        let trustRemoteCode = remoteCodeApproval?.trustRemoteCode ?? false;
        let approvedRemoteCodeFingerprint =
          remoteCodeApproval?.approvedRemoteCodeFingerprint ?? null;
        if (
          audioModelRequiresRemoteCode(repoId, audioType) &&
          !remoteCodeApproval
        ) {
          const approved = await confirmRemoteCodeIfNeeded({
            modelName: loadId || repoId,
            hfToken,
            requiresTrustRemoteCode: true,
            onApprove: (fingerprint) => {
              trustRemoteCode = true;
              approvedRemoteCodeFingerprint = fingerprint;
            },
          });
          if (!approved)
            throw new Error(
              "Custom code approval is required to load this model.",
            );
          if (controller.signal.aborted || !isCurrent()) return;
        }
        const wantsCpu = deviceOverride === "cpu" || audioDevice === "cpu";
        const isGgufLoad = isGgufTtsTarget({ repoId, ggufFilename, loadId, isGguf });
        // Unload only just before /load, so an earlier cancel keeps the old model.
        // The NPU swaps its own two; a load on the GPU leaves the NPU's in place.
        const previous = (onNpu ? !speaksOnNpu : keepsChat || speaksOnNpu)
          ? audioModelToReplace(statusRef.current, loadId || repoId, ggufVariant, ggufFilename)
          : null;
        // A refused unload stops the switch, else the old model keeps answering.
        const replacePrevious = previous
          ? () =>
              unloadModel({
                model_path: audioSlotRoutingId(previous) ?? previous,
              })
          : undefined;
        if (previous && statusRef.current)
          restore = {
            label: audioModelLabel(previous),
            request: audioRestoreRequest(
              statusRef.current,
              audioSlotRoutingId(previous) ?? previous,
              lastTtsLoadRequest.current,
              {
                hf_token: hfToken,
                max_seq_length: TTS_MAX_TOKENS + TTS_PROMPT_CONTEXT_RESERVE,
                audio_device: audioDevice === "cpu" ? "cpu" : "auto",
              },
              lastTtsLoadVariant.current,
            ),
          };
        const request: LoadModelRequest = {
          model_path: loadId || repoId,
          load_request_id: loadRequestId,
          force_cancel_active: stopDecision.forceCancelActive,
          hf_token: hfToken,
          max_seq_length: TTS_MAX_TOKENS + TTS_PROMPT_CONTEXT_RESERVE,
          load_in_4bit: false,
          is_lora: false,
          gguf_variant: ggufFilename ?? null,
          trust_remote_code: trustRemoteCode,
          approved_remote_code_fingerprint: approvedRemoteCodeFingerprint,
          alongside: true,
          audio_device: wantsCpu ? "cpu" : "auto",
          // GGUF ignores audio_device; absent speculative_type may put a drafter on GPU.
          ...(wantsCpu && isGgufLoad
            ? // biome-ignore lint/style/useNamingConvention: API schema
              {
                gpu_memory_mode: "manual" as const,
                gpu_layers: 0,
                speculative_type: "off" as const,
              }
            : {}),
        };
        await pauseTheStory();
        if (controller.signal.aborted || !isCurrent()) return;
        const res = await loadModel(request, {
          signal: controller.signal,
          runtime: "tts",
          beforeRequest: replacePrevious,
          onRequestStart: () => {
            pending.requestStarted = true;
            // Cancel queued prompts only once /load is sent: loadModel may not send it.
            if (!keepsChat) {
              cancelPreStreamRunReservations(stopDecision.preStreamRunTokens);
              requestLocalPromptQueueStop(stopDecision.promptQueueThreadIds);
            }
          },
        });
        if (!isCurrent()) return;
        if ((res.is_audio && isTtsAudioType(res.audio_type)) || chatModelReadsAloud(res)) {
          dismissLoadFailureToasts();
          const offloadNotice = offloadWarning(offloadCountsFrom(res));
          const showToast = offloadNotice ? toast.warning : toast.success;
          const evicted = evictedSlotsFrom(res);
          if (!quiet || offloadNotice || evicted.length > 0) showToast(
            `Model loaded (${loadedAudioKind(res.audio_type)})${offloadNotice?.titleSuffix ?? ""}`,
            {
              id: toastId,
              description:
                offloadNotice?.description ??
                evictedToastOptions(evicted).description,
              duration: offloadNotice || replacesChat ? 8000 : undefined,
              action:
                replacesChat && isAccountOwner()
                  ? { label: "Keep both loaded", onClick: () => void keepBothLoaded() }
                  : undefined,
            },
          );
          resyncEvicted(evicted, "audio");
          // Only on success: a failed attempt leaves the previous model resident.
          const loadedId = res.model || request.model_path;
          selectedSpeaker.current =
            res.is_audio && res.gguf_variant ? `${loadedId}:${res.gguf_variant}` : loadedId;
          lastTtsLoad.current = (device) => loadAgain(device);
          lastTtsLoadRequest.current = {
            ...request,
            gguf_variant: request.gguf_variant ?? res.gguf_variant ?? null,
          };
          lastTtsLoadVariant.current = res.gguf_variant ?? ggufVariant ?? null;
          useSpeechModelLoadsStore.getState().record(request);
          const landed = toolForLoaded(res, tool);
          const loadedWorkflow = workflowOfTool(landed);
          const workspace = useAudioWorkspaceStore.getState();
          workspace.rememberModel(loadedWorkflow, repoId);
          setModel(landed, {
            id: repoId,
            file: ggufFilename ?? null,
            loadId,
            audioType,
            as: res.model,
          });
          if (modeRef.current === "speak" && toolRef.current === tool) {
            workspace.commitWorkflow(loadedWorkflow);
            if (landed !== tool) {
              useSimpleMode.getState().setJob(isJob(landed) ? landed : null);
              toast.info(`Opened ${labelOf(landed)}`, {
                description: `This model has no ${labelOf(tool)}.`,
              });
            }
          }
          if (res.audio_device_fallback === "cpu" && !wantsCpu) {
            toast.warning(
              "No usable GPU, so the model loaded into CPU RAM. Generation will be slower.",
              { duration: 8000 },
            );
          }
          if (
            wantsCpu &&
            !isGgufLoad &&
            !usesNativeAudioRuntime(repoId, res.audio_type)
          ) {
            toast.info(
              "This model does not support CPU RAM yet, so it loaded on the GPU.",
              { duration: 6000 },
            );
          }
        } else {
          toast.error(`${repoId} opened, but it cannot speak. Choose another model.`, {
            id: toastId,
          });
        }
      } catch (error) {
        const failure = audioFailureOf(error);
        const handlers = loadFailureHandlers.current;
        if (isCurrent() && failure && handlers) {
          const [action] = audioFailureActions(failure, {
            ...handlers,
            deviceIsCpu: deviceOverride === "cpu" || audioDevice === "cpu",
            cpuUnsupported: musicGenerationRequiresCuda(repoId, audioType),
            onUseVariant: (variant) =>
              void pickModelVariantRef.current(repoId, variant, false, tool),
            onUseCpu: () => {
              handlers.selectCpuDevice();
              void loadAgain("cpu", tool);
            },
          });
          tellBox((error as Error).message, action);
        } else if (isCurrent()) {
          const message = error instanceof Error ? error.message : "Model load failed.";
          tellBox(message);
        } else {
          toast.dismiss(toastId);
        }
        if (
          restore &&
          pending.requestStarted &&
          isCurrent() &&
          shouldRestorePreviousModel(error)
        ) {
          const restoreToastId = quiet
            ? restore.request.model_path
            : toast.loading(`Reloading ${restore.label}…`);
          // Registered as pending so hiding the page cancels the rollback too.
          const rollback = {
            ...pending,
            loadTarget: restore.request.model_path,
            loadRequestId: restore.request.load_request_id ?? loadRequestId,
            controller: new AbortController(),
            requestStarted: false,
          };
          pendingTtsLoad.current = rollback;
          try {
            await loadModel(restore.request, {
              signal: rollback.controller.signal,
              runtime: "tts",
              onRequestStart: () => {
                rollback.requestStarted = true;
              },
            });
            if (isCurrent() && !quiet)
              toast.success(`${restore.label} is loaded again`, {
                id: restoreToastId,
              });
            else toast.dismiss(restoreToastId);
          } catch (restoreError) {
            if (isCurrent())
              trackLoadFailureToast(modelErrorToast(
                `Could not reload ${restore.label}: ${restoreError instanceof Error ? restoreError.message : "Model load failed."}`,
                { id: restoreToastId, duration: LOAD_FAILURE_TOAST_DURATION },
              ));
            else toast.dismiss(restoreToastId);
          }
        }
      } finally {
        if (isCurrent()) setPick(tool, null);
        if (pendingTtsLoad.current?.generation === generation)
          pendingTtsLoad.current = null;
        if (activeRef.current) await refreshStatus();
        ttsLoadInFlight.current = false;
        releaseLifecycle();
        busyRef.current = null;
        setBusy(null);
        setTtsOpening(null);
        // A hidden replay escapes the deactivation cancel and can replace Chat's model.
        if (activeRef.current) replayQueuedTtsPick();
      }
    },
    [refreshStatus, audioDevice, selectedSpeaker, toolRef],
  );

  const loadTtsModelRef = useRef(loadTtsModel);
  loadTtsModelRef.current = loadTtsModel;
  const reloadOnCpu = useCallback(() => {
    void lastTtsLoad.current?.("cpu");
    return lastTtsLoad.current !== null;
  }, []);
  /** Start a pick that lost the race with a load still settling. Visible pages only: a hidden load outlives the effect that would cancel it. */
  const replayQueuedTtsPick = useCallback(() => {
    const queued = pendingRoutedTtsPick.current;
    if (!queued) return;
    pendingRoutedTtsPick.current = null;
    void loadTtsModelRef.current(
      queued.repoId,
      queued.ggufFilename,
      queued.loadId,
      queued.audioType,
      queued.remoteCodeApproval,
      queued.isGguf,
      queued.deviceOverride,
      queued.tool,
      queued.ggufVariant,
    );
  }, []);
  const invalidatePendingStagedTts = useCallback(() => {
    stagedTtsGeneration.current += 1;
    pendingStagedTtsLoad.current = null;
    stagedTtsLoadDeferred.current = false;
    setTtsNext(null);
  }, []);
  const invalidatePendingTtsSelection = useCallback(() => {
    ttsPickGeneration.current += 1;
    pendingRoutedTtsPick.current = null;
    invalidatePendingStagedTts();
  }, [invalidatePendingStagedTts]);
  const transitionMode = useCallback(
    (nextMode: CreateMode) => {
      if (nextMode === mode) {
        if (nextMode === "transcribe") invalidatePendingTtsSelection();
        return true;
      }
      const fetching = sttFetching.current;
      if (!canTransitionAudioMode(busyRef.current) && !fetching) {
        toast.info(waitText(busyRef.current));
        return false;
      }
      if (fetching && busyRef.current !== "generating") {
        sttLoadingGeneration.current = null;
        busyRef.current = null;
        setBusy(null);
      }

      if (nextMode === "transcribe") invalidatePendingTtsSelection();
      setMode(nextMode);
      if (mode === "transcribe") {
        // False if unload failed; swallowing that lets the speech load OOM.
        const release = releaseTranscribeSelection().then(
          () => true,
          (error) => {
            toast.error(
              error instanceof Error
                ? error.message
                : "Failed to release the transcription model.",
            );
            return false;
          },
        );
        pendingTranscribeRelease.current = release;
        void release.then((released) => {
          if (pendingTranscribeRelease.current !== release) return;
          pendingTranscribeRelease.current = null;
          // Back to Transcribe so Eject can retry, unless something moved on.
          if (!released && modeRef.current === "speak") setMode("transcribe");
        });
      }
      return true;
    },
    [
      invalidatePendingTtsSelection,
      mode,
      releaseTranscribeSelection,
      sttFetching,
      sttLoadingGeneration,
      setBusy,
    ],
  );
  const transitionWorkflow = useCallback(
    (next: AudioWorkflowId) => {
      const store = useAudioWorkspaceStore.getState();
      // Speak and Music share a slot: transitionMode would allow the switch.
      if (
        next !== store.workflow &&
        mode === "speak" &&
        slotForWorkflow(next) === "speak"
      ) {
        if (!canTransitionAudioMode(busyRef.current) && busyRef.current !== "loading") {
          toast.info(waitText(busyRef.current));
          return false;
        }
        invalidatePendingTtsSelection();
      } else if (!transitionMode(slotForWorkflow(next))) {
        return false;
      }
      store.commitWorkflow(next);
      return true;
    },
    [
      transitionMode,
      mode,
      busyRef,
      invalidatePendingTtsSelection,
    ],
  );
  const forgetStagedTts = useCallback(() => {
    invalidatePendingStagedTts();
    const tool = stagedTtsTool.current;
    if (!tool) return;
    onFetchStopped(tool);
    useSimpleMode.getState().setPick(tool, null);
  }, [invalidatePendingStagedTts, onFetchStopped]);
  const loadStagedTts = () => {
    const pending = pendingStagedTtsLoad.current;
    if (
      !pending ||
      !stagedTtsLoadIsOwned(
        pending.generation,
        stagedTtsGeneration.current,
        modeRef.current,
      )
    ) {
      pendingStagedTtsLoad.current = null;
      stagedTtsLoadDeferred.current = false;
      return;
    }
    // Hidden loads would evict visible page's model; also wait out generation.
    if (
      !active ||
      busyRef.current !== null ||
      useRunQueueStore.getState().waiting.length > 0
    ) {
      stagedTtsLoadDeferred.current = true;
      setTtsNext(pending.repoId);
      return;
    }
    pendingStagedTtsLoad.current = null;
    void loadTtsModelRef.current(
      pending.repoId,
      pending.ggufFilename,
      pending.loadId,
      pending.audioType,
      pending.remoteCodeApproval,
      pending.isGguf,
      undefined,
      pending.tool,
      pending.ggufVariant,
    );
  };
  const loadStagedTtsRef = useRef(loadStagedTts);
  loadStagedTtsRef.current = loadStagedTts;
  const {
    stage: stageTtsDownload,
    cancel: cancelStagedTtsDownload,
    remaining: ttsDownloads,
  } = useStagedDownload({
    scopeId: "audio",
    onReady: loadStagedTts,
    onCancelled: forgetStagedTts,
    onReset: forgetStagedTts,
  });

  const [npuDownload, setNpuDownload] = useState<NpuTtsModel | null>(null);
  const cancelTtsDownload = useCallback(() => {
    if (npuDownload) void cancelNpuDownload(npuDownload.downloadId);
    else cancelStagedTtsDownload();
  }, [npuDownload, cancelStagedTtsDownload]);

  const clipsWaiting = useRunQueueStore(({ waiting }) => waiting.length > 0);
  useEffect(() => {
    if (!active || busy !== null || clipsWaiting || !stagedTtsLoadDeferred.current)
      return;
    stagedTtsLoadDeferred.current = false;
    const pending = pendingStagedTtsLoad.current;
    if (
      !pending ||
      !stagedTtsLoadIsOwned(
        pending.generation,
        stagedTtsGeneration.current,
        modeRef.current,
      )
    ) {
      pendingStagedTtsLoad.current = null;
      return;
    }
    pendingStagedTtsLoad.current = null;
    void loadTtsModelRef.current(
      pending.repoId,
      pending.ggufFilename,
      pending.loadId,
      pending.audioType,
      pending.remoteCodeApproval,
      pending.isGguf,
      undefined,
      pending.tool,
      pending.ggufVariant,
    );
  }, [active, busy, clipsWaiting]);

  const loadOrStageTtsModel = useCallback(
    async (
      repoId: string,
      ggufFilename: string | null,
      meta: ModelSelectorChangeMeta,
      tool: SimpleTool,
    ) => {
      const generation = ++stagedTtsGeneration.current;
      pendingStagedTtsLoad.current = null;
      stagedTtsLoadDeferred.current = false;
      stageTtsDownload([]);
      const { setPick } = useSimpleMode.getState();
      setPick(tool, {
        id: repoId,
        file: ggufFilename,
        loadId: meta.loadId,
        audioType: meta.audioType,
      });
      stagedTtsTool.current = tool;
      setTtsFor(tool);

      const npu = npuTtsModelFor(repoId);
      if (npu) {
        const here = await downloadNpuTts(npu, () => setNpuDownload(npu)).catch(() => false);
        setNpuDownload((current) => (current === npu ? null : current));
        if (generation !== stagedTtsGeneration.current) return;
        if (!here) return forgetStagedTts();
        pendingStagedTtsLoad.current = { repoId, ggufFilename: null, generation, tool };
        return loadStagedTtsRef.current();
      }

      let remoteCodeApproval: RemoteCodeApproval | undefined;
      const hfToken = hfApiToken(getHfToken()) ?? null;
      if (
        meta.source === "hub" &&
        !ggufFilename &&
        audioModelRequiresRemoteCode(repoId, meta.audioType)
      ) {
        try {
          const approved = await confirmRemoteCodeIfNeeded({
            modelName: meta.loadId || repoId,
            hfToken,
            requiresTrustRemoteCode: true,
            onApprove: (fingerprint) => {
              remoteCodeApproval = {
                trustRemoteCode: true,
                approvedRemoteCodeFingerprint: fingerprint,
              };
            },
          });
          if (generation !== stagedTtsGeneration.current) return;
          if (!approved) {
            setPick(tool, null);
            toast.error("Custom code approval is required to load this model.");
            return;
          }
        } catch (error) {
          if (generation !== stagedTtsGeneration.current) return;
          setPick(tool, null);
          toast.error(
            error instanceof Error
              ? error.message
              : `Could not verify the code for ${repoId}.`,
          );
          return;
        }
      }

      // Native models can need a second codec repo; the backend plan owns missing files.
      if (meta.source === "hub" && !ggufFilename && !hasBundledSpeechDecoder(meta)) {
        let plan;
        try {
          plan = await getAudioDownloadPlan(
            meta.loadId || repoId,
            hfToken ?? undefined,
          );
        } catch (error) {
          if (generation !== stagedTtsGeneration.current) return;
          if (meta.isDownloaded === true) {
            void loadTtsModelRef.current(
              repoId,
              ggufFilename,
              meta.loadId,
              meta.audioType,
              remoteCodeApproval,
              meta.isGguf,
              undefined,
              tool,
              meta.ggufVariant,
            );
            return;
          }
          setPick(tool, null);
          toast.error(
            error instanceof Error
              ? error.message
              : `Could not prepare the download for ${repoId}.`,
          );
          return;
        }
        if (generation !== stagedTtsGeneration.current) return;
        const plannedEntries = plan.entries;
        if (plannedEntries.length > 0) {
          pendingStagedTtsLoad.current = {
            repoId,
            ggufFilename,
            ggufVariant: meta.ggufVariant,
            loadId: meta.loadId,
            audioType: meta.audioType,
            remoteCodeApproval,
            isGguf: meta.isGguf,
            generation,
            tool,
          };
          stageTtsDownload(
            plannedEntries.map((entry) => ({
              repoId: entry.repo_id,
              files: entry.files,
              bytes: entry.bytes,
              ggufFilename: entry.gguf_filename,
              checkpoint: entry.checkpoint,
            })),
          );
          return;
        }
      }

      if (
        meta.source === "hub" &&
        meta.isDownloaded === false &&
        ggufFilename
      ) {
        pendingStagedTtsLoad.current = {
          repoId,
          ggufFilename,
          ggufVariant: meta.ggufVariant,
          loadId: meta.loadId,
          audioType: meta.audioType,
          remoteCodeApproval,
          isGguf: meta.isGguf,
          generation,
          tool,
        };
        stageTtsDownload([
          meta.ggufVariant
            ? {
                repoId,
                files: [],
                bytes: meta.expectedBytes ?? 0,
                ggufFilename,
                ggufVariant: meta.ggufVariant,
              }
            : {
                repoId,
                files: [ggufFilename],
                bytes: meta.expectedBytes ?? 0,
                ggufFilename,
              },
        ]);
        return;
      }

      void loadTtsModelRef.current(
        repoId,
        ggufFilename,
        meta.loadId,
        meta.audioType,
        remoteCodeApproval,
        meta.isGguf,
        undefined,
        tool,
        meta.ggufVariant,
      );
    },
    [stageTtsDownload, forgetStagedTts],
  );

  const giveUpTtsLoad = useCallback(() => {
    const pending = pendingTtsLoad.current;
    if (!pending) return false;
    ttsLoadGeneration.current += 1;
    pendingTtsLoad.current = null;
    pending.controller.abort();
    if (pending.requestStarted)
      void unloadModel({
        model_path: pending.loadTarget,
        cancel_load_request_id: pending.loadRequestId,
      }).catch(() => {});
    return true;
  }, []);
  const giveUpSttLoad = useCallback(() => {
    if (sttLoadingGeneration.current === null) return false;
    sttLoadGeneration.current += 1;
    sttLoadingGeneration.current = null;
    sttLoadAbort.current?.abort();
    sttLoadAbort.current = null;
    busyRef.current = null;
    setBusy(null);
    return true;
  }, [busyRef, setBusy, sttLoadGeneration, sttLoadingGeneration, sttLoadAbort]);
  const stopOpening = useCallback(() => {
    if (giveUpTtsLoad() || giveUpSttLoad()) return true;
    if (ttsInspectionGeneration.current === null) return false;
    ttsPickGeneration.current += 1;
    ttsInspectionGeneration.current = null;
    busyRef.current = null;
    setBusy(null);
    return true;
  }, [giveUpTtsLoad, giveUpSttLoad, busyRef, setBusy]);

  // A hidden page may let the shared download continue, but must not load the sidecar; returning resumes the same selection once.
  useEffect(() => {
    if (!active) {
      ttsPickGeneration.current += 1;
      giveUpTtsLoad();
      if (ttsInspectionGeneration.current !== null) {
        ttsInspectionGeneration.current = null;
        busyRef.current = null;
        setBusy(null);
      }

      if (sttLoadingGeneration.current !== null) {
        const repoId = selectedSttRepoRef.current;
        deferredSttLoad.current = repoId
          ? {
              repoId,
              sidecarKey: sttSidecarKeyFor(repoId),
              engine: sttEngineFor(repoId),
            }
          : null;
        giveUpSttLoad();
      }
      return;
    }

    // Replay a pick held back while the page was away; now visible, the attempt is cancellable.
    replayQueuedTtsPick();

    const deferred = deferredSttLoad.current;
    deferredSttLoad.current = null;
    if (
      deferred &&
      !transcriptWaits.current &&
      selectedSttRepoRef.current === deferred.repoId
    ) {
      void (async () => {
        try {
          const status = await fetchSttStatusLight(
            deferred.engine === "transformers"
              ? deferred.sidecarKey
              : undefined,
          );
          const download = sttEngineStatusFor(
            status,
            deferred.sidecarKey,
            deferred.engine,
          )?.download;
          // `model` is null once the download stops, so also match cancelled_model.
          if (
            download?.cancelled &&
            (download.model ?? download.cancelled_model) === deferred.sidecarKey
          )
            return;
        } catch {
        }
        if (activeRef.current && selectedSttRepoRef.current === deferred.repoId)
          void ensureSttLoaded(
            deferred.repoId,
            deferred.sidecarKey,
            deferred.engine,
          );
      })();
    }
  }, [active, ensureSttLoaded, transcriptWaits]);

  const pendingTranscribeRelease = useRef<Promise<boolean> | null>(null);

  const handleModelSelect = useCallback(
    async (
      id: string,
      meta: ModelSelectorChangeMeta,
      tool: SimpleTool = toolRef.current,
    ) => {
      // Without pipelineTag, community ASR repos load as TTS.
      const tools = toolsOf({ id }, audioCatalogNow());
      const task = tools?.length
        ? (tools.includes(tool) ? tool === "transcribe" : tools.every((one) => one === "transcribe"))
          ? "stt"
          : "tts"
        : resolveAudioPickTask(audioPageTaskFor(id), meta.pipelineTag);
      if (
        busyRef.current !== null &&
        !(busyRef.current === "generating" && task !== "stt")
      )
        return;
      const runtimeProblem =
        task === "stt" ? null : audioCppRuntimeProblem(id, audioCppRuntime.current);
      if (runtimeProblem) {
        toast.error(runtimeProblem, { duration: 7000 });
        return;
      }
      const cudaMusicPick =
        task !== "stt" && musicGenerationRequiresCuda(id, meta.audioType);
      const selectionGeneration = ++ttsPickGeneration.current;
      lookup.current += 1;
      if (cudaMusicPick) {
        const system = await fetchSystemInfo();
        if (selectionGeneration !== ttsPickGeneration.current) return;
        if (system?.device_backend !== "cuda") {
          toast.error(
            `${id} requires a verified NVIDIA CUDA GPU for local generation.`,
            { duration: 7000 },
          );
          return;
        }
      }
      deferredSttLoad.current = null;
      if (task === "stt") {
        if (!transitionMode("transcribe")) return;
        const sidecarKey = sttSidecarKeyFor(id);
        const engine = sttEngineOf(id, meta.isGguf);
        sttEngines.current.set(id.toLowerCase(), engine);
        if (meta.ggufVariant) {
          sttGgufVariants.current.set(id.toLowerCase(), meta.ggufVariant);
        } else {
          sttGgufVariants.current.delete(id.toLowerCase());
        }
        deferredSttLoad.current = null;
        useAudioTranscribeStore.setState({ connectionModel: null });
        selectedSttRepoRef.current = id;
        setSelectedSttRepo(id);
        void ensureSttLoaded(id, sidecarKey, engine);
        return;
      }
      if (!transitionMode("speak")) return;
      const releaseInFlight = pendingTranscribeRelease.current;
      if (releaseInFlight && !(await releaseInFlight)) {
        setMode("transcribe");
        return;
      }
      if (ttsPickGeneration.current !== selectionGeneration) return;
      const exactGguf = exactGgufLoadSelector(meta);
      const isGguf = isGgufTtsTarget({
        repoId: id,
        ggufFilename: exactGguf,
        isGguf: meta.isGguf,
      });
      const ggufSibling = isGguf ? null : ggufSiblingFor(id);
      const nativeRuntime =
        usesNativeAudioRuntime(id, meta.audioType) && !cudaMusicPick;
      const macAction = macTtsPickAction({
        isMac,
        isGguf,
        ggufSibling,
        nativeRuntime,
        mlxSpeech: hasBundledSpeechDecoder(meta),
      });
      if (macAction === "reject") {
        toast.error(
          cudaMusicPick
            ? `${id} currently requires an NVIDIA CUDA GPU and cannot run locally on this Mac.`
            : `${id} has no runnable GGUF TTS build. MLX cannot generate text-to-speech from its safetensors checkpoint on this Mac.`,
          { duration: 7000 },
        );
        return;
      }
      if (macAction === "use-gguf-sibling" && ggufSibling) {
        if (busyRef.current !== null) {
          toast.info("Wait for the clip being made, then pick it again.");
          return;
        }
        toast.info(
          `Loading the GGUF build of ${id}. The safetensors build of this model cannot generate speech on this Mac.`,
          { duration: 7000 },
        );
        ttsInspectionGeneration.current = selectionGeneration;
        busyRef.current = "loading";
        setBusy("loading");
        try {
          const listing = listingForTool(
            await listGgufVariants(ggufSibling, hfApiToken(getHfToken())),
            tool,
          );
          if (selectionGeneration !== ttsPickGeneration.current) return;
          const variant = selectAutoGgufVariant(
            listing.variants,
            listing.default_variant,
          );
          if (!variant) {
            toast.error(
              `${ggufSibling} does not publish a runnable GGUF file.`,
            );
            return;
          }
          if (ttsInspectionGeneration.current === selectionGeneration) {
            ttsInspectionGeneration.current = null;
            busyRef.current = null;
            setBusy(null);
          }
          await loadOrStageTtsModel(ggufSibling, variant.filename, {
            ...meta,
            source: "hub",
            isGguf: true,
            ggufFilename: variant.filename,
            ggufVariant: variant.quant,
            isDownloaded: variant.downloaded === true && !variant.partial,
            expectedBytes: expectedGgufDownloadBytes(variant),
          }, tool);
        } catch (error) {
          if (selectionGeneration !== ttsPickGeneration.current) return;
          toast.error(
            error instanceof Error
              ? error.message
              : `Could not inspect ${ggufSibling}.`,
          );
        } finally {
          if (ttsInspectionGeneration.current === selectionGeneration) {
            ttsInspectionGeneration.current = null;
            busyRef.current = null;
            setBusy(null);
          }
        }
        return;
      }
      await loadOrStageTtsModel(id, exactGguf, meta, tool);
    },
    [
      ensureSttLoaded,
      isMac,
      loadOrStageTtsModel,
      transitionMode,
      toolRef,
    ],
  );

  // The sidecar silently unloads when idle, so poll.
  useEffect(() => {
    if (!active || mode !== "transcribe" || busy !== null || !sttLoadedModel)
      return;
    const refresh = () => {
      if (!document.hidden) void refreshSttStatus();
    };
    const interval = window.setInterval(refresh, STT_STATUS_POLL_MS);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [active, busy, mode, refreshSttStatus, sttLoadedModel]);

  const handleEject = useCallback(() => {
    if (busy !== null) {
      toast.info("Stop the active audio task before ejecting its model.");
      return;
    }

    if (mode === "transcribe") {
      if (!selectedSttRepo) return;
      if (!sttReady) {
        sttStatusRefreshGeneration.current += 1;
        void releaseTranscribeSelection();
        return;
      }

      setBusy("unloading");
      const toastId = toast.loading("Unloading transcription model…");
      void (async () => {
        try {
          const outcome = await ejectTranscribeModel();
          if (outcome === "unloaded") {
            toast.success("Transcription model unloaded", {
              id: toastId,
              duration: 1200,
            });
          } else if (outcome === "kept") {
            toast.info(
              "A different transcription model is loaded, so nothing was unloaded.",
              { id: toastId },
            );
          } else {
            toast.dismiss(toastId);
          }
        } catch (error) {
          toast.error(
            error instanceof Error
              ? error.message
              : "Failed to unload transcription model.",
            { id: toastId },
          );
        } finally {
          setBusy(null);
        }
      })();
      return;
    }

    const activeModel = status?.active_model;
    if (!activeModel) return;

    const lifecycleLease = useChatRuntimeStore.getState().beginModelLoading();
    if (lifecycleLease === null) {
      toast.info("Wait for the current model to finish loading.");
      return;
    }

    setBusy("unloading");
    void (async () => {
      try {
        const slotModel = audioSlotRoutingId(activeModel);
        const shown = statusRef.current;
        const target = slotModel ?? (shown && audioEjectId(shown)) ?? activeModel;
        const slotEject =
          slotModel !== null || (statusRef.current?.serving?.length ?? 0) > 1;
        const stopDecision = slotEject
          ? await confirmStopRunningChatsIfNeeded(
              "Unloading this model", "unloadOne", target,
            )
          : await confirmStopRunningChatsIfNeeded("Unloading the model", "unload");
        if (!stopDecision.proceed) {
          setBusy(null);
          return;
        }

        // An old managed completion must not replace the model the user just ejected.
        invalidatePendingStagedTts();
        stageTtsDownload([]);

        const toastId = toast.loading("Unloading model…");
        try {
          if (slotEject) {
            requestScopedLocalPromptQueueStop(stopDecision.promptQueueThreadIds);
          } else {
            cancelPreStreamRunReservations(stopDecision.preStreamRunTokens);
            requestLocalPromptQueueStop(stopDecision.promptQueueThreadIds);
          }
          await unloadModel({
            model_path: target,
            force_cancel_active: stopDecision.forceCancelActive,
          });
          if (!slotEject) requestLocalPromptQueueStop();
          selectedSpeaker.current = null;
          await refreshStatus();
          toast.success("Model unloaded", { id: toastId, duration: 1200 });
        } catch (error) {
          toast.error(
            error instanceof Error ? error.message : "Failed to unload model.",
            { id: toastId },
          );
        } finally {
          setBusy(null);
        }
      } finally {
        useChatRuntimeStore.getState().endModelLoading(lifecycleLease);
      }
    })();
  }, [
    busy,
    ejectTranscribeModel,
    mode,
    refreshStatus,
    releaseTranscribeSelection,
    selectedSttRepo,
    invalidatePendingStagedTts,
    selectedSpeaker,
    stageTtsDownload,
    status?.active_model,
    sttReady,
  ]);

  // Scan rows carry no modality yet; without this trained checkpoints are unreachable.
  const [trainedTtsModels, setTrainedTtsModels] = useState<ModelOption[]>([]);
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    listLoras()
      .then((res) => {
        if (cancelled) return;
        setTrainedTtsModels(
          res.loras
            .filter(
              (lora) =>
                !isMac ||
                trainedTtsCheckpointIsRunnableOnMac(
                  lora.audio_type,
                  lora.export_type,
                ),
            )
            // GGUF_TTS_AUDIO_TYPES omits csm: llama.cpp has no CSM decoder.
            .filter((lora) =>
              isTtsAudioType(lora.audio_type, lora.export_type === "gguf"),
            )
            .filter((lora) =>
              trainedTtsCheckpointIsLoadable(lora.audio_type, lora.export_type),
            )
            .map((lora) => ({
              id: lora.adapter_path,
              name: audioModelLabel(lora.adapter_path),
              description:
                lora.export_type === "merged"
                  ? `Fine-tuned - ${lora.base_model || "unknown base"}`
                  : `LoRA - ${lora.base_model || "unknown base"}`,
              audioType: lora.audio_type ?? null,
            })),
        );
      })
      .catch(() => {
        if (!cancelled) setTrainedTtsModels([]);
      });
    return () => {
      cancelled = true;
    };
  }, [active, isMac]);

  const pickModelVariant = useCallback(
    async (
      id: string,
      quant?: string,
      orAny = false,
      tool: SimpleTool = toolRef.current,
    ) => {
      if (busyRef.current !== null && busyRef.current !== "generating") return;
      if (npuTtsModelFor(id))
        return handleModelSelect(id, { source: "hub", isLora: false, isGguf: false }, tool);
      ttsPickGeneration.current += 1;
      const pick = ++lookup.current;
      try {
        const all = await listGgufVariants(id, hfApiToken(getHfToken()));
        const listing = listingForTool(all, tool);
        if (
          pick !== lookup.current ||
          slotForWorkflow(workflowOfTool(tool)) !== modeRef.current
        )
          return;
        const wanted = quant?.toLowerCase();
        const exact = wanted
          ? all.variants.find(
              (v) => v.quant.toLowerCase() === wanted || v.filename.toLowerCase() === wanted,
            )
          : undefined;
        const variant =
          wanted && (exact?.downloaded || !orAny)
            ? exact
            : selectAutoGgufVariant(listing.variants, listing.default_variant);
        if (!variant) {
          toast.error(`${id} does not publish a ${quant ? `${quant} file` : "runnable GGUF file"}.`);
          return;
        }
        await handleModelSelect(id, {
          source: "hub",
          isLora: false,
          isGguf: true,
          ggufFilename: variant.filename,
          ggufVariant: variant.quant,
          isDownloaded: variant.downloaded === true && !variant.partial,
          expectedBytes: expectedGgufDownloadBytes(variant),
        }, tool);
      } catch (error) {
        toast.error(
          error instanceof Error ? error.message : `Could not inspect ${id}.`,
        );
      }
    },
    [busyRef, handleModelSelect, toolRef],
  );
  useEffect(() => {
    pickModelVariantRef.current = pickModelVariant;
  }, [pickModelVariant]);
  const keepOpenModel = useCallback(() => {
    lookup.current += 1;
    invalidatePendingTtsSelection();
    stageTtsDownload([]);
  }, [invalidatePendingTtsSelection, stageTtsDownload]);
  const pickRecommendedModel = useCallback(
    (id: string) => pickModelVariant(id),
    [pickModelVariant],
  );

  const ttsDownload = ttsDownloads?.[0]?.repoId ?? npuDownload?.id ?? null;

  return {
    replayQueuedTtsPick,
    transitionMode,
    transitionWorkflow,
    pendingTranscribeRelease,
    handleModelSelect,
    pickRecommendedModel,
    pickModelVariant,
    ttsNext,
    ttsOpening,
    ttsFor,
    stopOpening,
    keepOpenModel,
    ttsDownload,
    cancelTtsDownload,
    reloadOnCpu,
    setLoadFailureHandlers,
    handleEject,
    invalidatePendingTtsSelection,
    trainedTtsModels,
  };
}

export type AudioModelSlot = ReturnType<typeof useAudioModelSlot>;
