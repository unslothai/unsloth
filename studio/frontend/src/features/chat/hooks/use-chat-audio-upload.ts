// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  getAuthSessionEpoch,
} from "@/features/auth";
import {
  applyDictationDictionary,
  recordRecentDictation,
  requestSttDownload,
  resolveModelDictationLanguage,
  sttModelVariant,
  useSettingsDialogStore,
  useVoiceSettingsStore,
  withSttVariant,
} from "@/features/settings";
import { useT } from "@/i18n";
import { accountTransitionPending } from "@/lib/account-transition";
import { toast } from "@/lib/toast";
import { classifiedAttachmentFile, isVideoFile } from "@/lib/video-utils";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  type SttEngine,
  SttModelNotDownloadedError,
  fetchSttStatus,
  sttEngineFor,
  sttEngineStatusFor,
  sttQuantDownloaded,
  transcribeAudioBlob,
} from "../adapters/studio-model-dictation-adapter";
import { resolveDictationChatId } from "../adapters/studio-web-speech-dictation-adapter";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  ChatAudioReadinessRefreshQueue,
  type ChatAudioUploadFence,
  MAX_AUDIO_SIZE_LABEL,
  appendChatAudioTranscript,
  chatAudioUploadFenceMatches,
  chatAudioUploadFileError,
  completeChatAudioUpload,
} from "../utils/chat-audio-upload";
import {
  type RecordingProgress,
  recordingProgress,
  transcriptFileName,
} from "../utils/recording-transcript";

export interface UseChatAudioUploadOptions {
  owner: string;
  chatId?: string | null;
  disabled?: boolean;
  preserveUpload?: boolean;
  readDraft: () => string;
  writeDraft: (value: string) => void;
  focusDraft?: () => void;
  attachTranscript?: (file: File) => Promise<unknown>;
  /** The transcription ended without a transcript to attach. */
  onRecordingLost?: () => void;
}

export type ChatAudioUploadReadiness =
  | { state: "idle" | "checking" | "error" | "unavailable"; model: string }
  | { state: "ready" | "missing"; model: string }
  | { state: "downloading"; model: string; progress: number | null };

interface ChatAudioUploadSnapshot extends ChatAudioUploadFence {
  model: string;
  engine: SttEngine;
  /** quant of a package folder model, pinned with it */
  ggufVariant: string | null;
  language: string;
  device: "auto" | "cpu";
  chatId: string | undefined;
}

interface RetainedRecording {
  file: File;
  snapshot: ChatAudioUploadSnapshot;
  error: string;
}

function readinessProgress(
  done: number | null,
  total: number | null,
): number | null {
  if (done === null || total === null || total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round((done / total) * 100)));
}

export function useChatAudioUpload({
  owner,
  chatId,
  disabled = false,
  preserveUpload = false,
  readDraft,
  writeDraft,
  focusDraft,
  attachTranscript,
  onRecordingLost,
}: UseChatAudioUploadOptions) {
  const t = useT();
  const model = useVoiceSettingsStore((state) => state.sttModel);
  const ggufVariant = useVoiceSettingsStore((state) => state.sttGgufVariant);
  const language = useVoiceSettingsStore((state) => state.dictationLanguage);
  const device = useVoiceSettingsStore((state) => state.sttDevice);
  const [dialogOpen, setDialogOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [retained, setRetained] = useState<RetainedRecording | null>(null);
  const [recording, setRecording] = useState<{
    file: File;
    error: string | null;
  } | null>(null);
  const [progress, setProgress] = useState<RecordingProgress | null>(null);
  const [readiness, setReadiness] = useState<ChatAudioUploadReadiness>({
    state: "idle",
    model,
  });
  const generationRef = useRef(0);
  const readinessRefreshQueueRef = useRef(new ChatAudioReadinessRefreshQueue());
  const ownerRef = useRef(owner);
  const controllerRef = useRef<AbortController | null>(null);
  const activeFenceRef = useRef<ChatAudioUploadFence | null>(null);
  const pickerSnapshotRef = useRef<ChatAudioUploadSnapshot | null>(null);
  const retainedRef = useRef<RetainedRecording | null>(null);
  const readDraftRef = useRef(readDraft);
  const writeDraftRef = useRef(writeDraft);
  const focusDraftRef = useRef(focusDraft);
  const attachTranscriptRef = useRef(attachTranscript);
  const onRecordingLostRef = useRef(onRecordingLost);
  // A long recording survives `disabled` and a sent message; a dictation does not.
  const recordingRunRef = useRef(false);

  const invalidateRefs = useCallback(() => {
    generationRef.current += 1;
    readinessRefreshQueueRef.current.invalidate();
    pickerSnapshotRef.current = null;
    activeFenceRef.current = null;
    controllerRef.current?.abort();
    controllerRef.current = null;
    recordingRunRef.current = false;
  }, []);

  const clearOperation = useCallback(() => {
    if (recordingRunRef.current) onRecordingLostRef.current?.();
    invalidateRefs();
    retainedRef.current = null;
    setRetained(null);
    setRecording(null);
    setProgress(null);
    setDialogOpen(false);
    setBusy(false);
  }, [invalidateRefs]);

  useLayoutEffect(() => {
    const ownerChanged = ownerRef.current !== owner;
    ownerRef.current = owner;
    readDraftRef.current = readDraft;
    writeDraftRef.current = writeDraft;
    focusDraftRef.current = focusDraft;
    attachTranscriptRef.current = attachTranscript;
    onRecordingLostRef.current = onRecordingLost;
    if (ownerChanged && recordingRunRef.current) {
      toast.info(t("settings.voice.dictation.recordingStopped"));
    }
    if (ownerChanged) clearOperation();
  }, [attachTranscript, clearOperation, focusDraft, onRecordingLost, owner, readDraft, t, writeDraft]);

  useLayoutEffect(() => {
    if (!disabled || preserveUpload || recordingRunRef.current) return;
    invalidateRefs();
    const invalidatedGeneration = generationRef.current;
    queueMicrotask(() => {
      if (generationRef.current !== invalidatedGeneration) return;
      retainedRef.current = null;
      setRetained(null);
      setRecording(null);
      setDialogOpen(false);
      setBusy(false);
    });
  }, [disabled, preserveUpload, invalidateRefs]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clearOperation);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, clearOperation);
    return () => {
      window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, clearOperation);
      window.removeEventListener(AUTH_SESSION_STORED_EVENT, clearOperation);
    };
  }, [clearOperation]);

  useEffect(() => clearOperation, [clearOperation]);

  const targetSettings = useCallback(() => {
    const retry = retainedRef.current;
    return retry
      ? {
          model: retry.snapshot.model,
          ggufVariant: retry.snapshot.ggufVariant,
          language: retry.snapshot.language,
          device: retry.snapshot.device,
          engine: retry.snapshot.engine,
        }
      : {
          model: model.trim(),
          ggufVariant: sttModelVariant(model.trim(), ggufVariant),
          language,
          device,
          engine: sttEngineFor(model.trim()),
        };
  }, [device, ggufVariant, language, model]);

  const refreshReadiness = useCallback(
    async (silent = false) => {
      const queue = readinessRefreshQueueRef.current;
      const target = targetSettings();
      const targetModel = target.model;
      if (!silent) {
        setReadiness({
          state: targetModel ? "checking" : "error",
          model: targetModel,
        });
      }
      await queue.run(silent, async (attempt, signal) => {
        const ownerAtStart = ownerRef.current;
        const authAtStart = getAuthSessionEpoch();
        if (!targetModel) {
          setReadiness({ state: "error", model: targetModel });
          return;
        }
        try {
          const status = await fetchSttStatus(undefined, targetModel, signal);
          // status tracks rows; a pinned quant is ready only when its own files are
          const quantDownloaded = await sttQuantDownloaded(
            targetModel,
            target.ggufVariant,
            signal,
          );
          if (
            !queue.isCurrent(attempt) ||
            ownerRef.current !== ownerAtStart ||
            getAuthSessionEpoch() !== authAtStart ||
            accountTransitionPending()
          ) {
            return;
          }
          const engineStatus = sttEngineStatusFor(
            status,
            targetModel,
            target.engine,
          );
          if (!engineStatus?.available) {
            setReadiness({ state: "unavailable", model: targetModel });
            return;
          }
          if (
            engineStatus.download.downloading &&
            engineStatus.download.model === targetModel
          ) {
            setReadiness({
              state: "downloading",
              model: targetModel,
              progress: readinessProgress(
                engineStatus.download.bytes_done,
                engineStatus.download.bytes_total,
              ),
            });
            return;
          }
          setReadiness({
            state:
              engineStatus.downloaded_models.includes(targetModel) &&
              quantDownloaded
                ? "ready"
                : "missing",
            model: targetModel,
          });
        } catch {
          if (
            queue.isCurrent(attempt) &&
            ownerRef.current === ownerAtStart &&
            getAuthSessionEpoch() === authAtStart
          ) {
            setReadiness({ state: "error", model: targetModel });
          }
        }
      });
    },
    [targetSettings],
  );

  useEffect(() => {
    if (!dialogOpen || disabled) return;
    queueMicrotask(() => void refreshReadiness());
  }, [dialogOpen, disabled, refreshReadiness]);

  useEffect(() => {
    if (
      !dialogOpen ||
      (readiness.state !== "missing" && readiness.state !== "downloading")
    ) {
      return;
    }
    const timer = window.setInterval(() => void refreshReadiness(true), 1500);
    return () => window.clearInterval(timer);
  }, [dialogOpen, readiness.state, refreshReadiness]);

  const openDialog = useCallback(() => {
    if (disabled || busy) return;
    setDialogOpen(true);
  }, [busy, disabled]);

  const closeDialog = useCallback(() => clearOperation(), [clearOperation]);

  const snapshotForPicker = useCallback((): ChatAudioUploadSnapshot | null => {
    if (disabled || busy || accountTransitionPending()) return null;
    const target = targetSettings();
    if (!target.model) {
      toast.error(t("settings.voice.dictation.audioUploadChooseModel"), {
        action: {
          label: t("settings.voice.dictation.sttOpenVoiceSettings"),
          onClick: () => useSettingsDialogStore.getState().openDialog("voice"),
        },
      });
      return null;
    }
    if (readiness.model !== target.model || readiness.state !== "ready") {
      if (readiness.model === target.model && readiness.state === "missing") {
        requestSttDownload(target.model, {
          ggufVariant: target.ggufVariant,
        });
      } else if (readiness.state === "error") {
        void refreshReadiness();
      }
      return null;
    }
    const generation = generationRef.current + 1;
    generationRef.current = generation;
    const snapshot: ChatAudioUploadSnapshot = {
      generation,
      owner: ownerRef.current,
      authSessionEpoch: getAuthSessionEpoch(),
      model: target.model,
      engine: target.engine,
      ggufVariant: target.ggufVariant,
      language: target.language,
      device: target.device,
      chatId: resolveDictationChatId(chatId),
    };
    pickerSnapshotRef.current = snapshot;
    return snapshot;
  }, [busy, chatId, disabled, readiness, refreshReadiness, t, targetSettings]);

  const pickerCancelled = useCallback(() => {
    pickerSnapshotRef.current = null;
  }, []);

  const runTranscription = useCallback(
    async (file: File, source: ChatAudioUploadSnapshot) => {
      if (disabled || controllerRef.current || accountTransitionPending())
        return;
      if (
        !chatAudioUploadFenceMatches(source, {
          generation: generationRef.current,
          owner: ownerRef.current,
          authSessionEpoch: getAuthSessionEpoch(),
        })
      ) {
        clearOperation();
        return;
      }
      const controller = new AbortController();
      controllerRef.current = controller;
      activeFenceRef.current = source;
      setDialogOpen(false);
      setBusy(true);
      let failure: string | null = null;
      try {
        const completion = await completeChatAudioUpload({
          started: source,
          current: () => ({
            generation: generationRef.current,
            owner: ownerRef.current,
            authSessionEpoch: getAuthSessionEpoch(),
          }),
          signal: controller.signal,
          blocked: accountTransitionPending,
          transcribe: () =>
            transcribeAudioBlob(file, {
              model: source.model,
              engine: source.engine,
              ggufVariant: source.ggufVariant,
              language: source.language,
              device: source.device,
              vocabulary: useVoiceSettingsStore.getState().dictionary,
              signal: controller.signal,
            }),
          commit: (transcript) => {
            const corrected = applyDictationDictionary(transcript).trim();
            if (!corrected) return;
            writeDraftRef.current(
              appendChatAudioTranscript(readDraftRef.current(), corrected),
            );
            recordRecentDictation(corrected, source.chatId);
          },
        });
        if (completion === "committed") {
          retainedRef.current = null;
          setRetained(null);
          if (focusDraftRef.current) requestAnimationFrame(() => focusDraftRef.current?.());
        } else if (completion === "empty") {
          failure = t("settings.voice.dictation.audioUploadNoSpeech");
        } else {
          clearOperation();
        }
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof SttModelNotDownloadedError) {
          setReadiness({ state: "missing", model: source.model });
          requestSttDownload(source.model, {
            ggufVariant: source.ggufVariant,
          });
        }
        failure =
          error instanceof Error && error.message
            ? error.message
            : t("settings.voice.dictation.audioUploadFailed");
      } finally {
        if (activeFenceRef.current === source) {
          activeFenceRef.current = null;
          controllerRef.current = null;
          setBusy(false);
          if (failure) {
            const next = { file, snapshot: source, error: failure };
            retainedRef.current = next;
            setRetained(next);
            setDialogOpen(true);
          }
        }
      }
    },
    [clearOperation, disabled, t],
  );

  const openRecording = useCallback(
    (file: File) => {
      if (disabled || busy) return;
      retainedRef.current = null;
      setRetained(null);
      setRecording({ file, error: null });
      setDialogOpen(true);
    },
    [busy, disabled],
  );

  const startRecording = useCallback(async () => {
    if (!recording || controllerRef.current) return;
    const source = snapshotForPicker();
    pickerSnapshotRef.current = null;
    if (!source) return;
    const { file } = recording;
    const controller = new AbortController();
    controllerRef.current = controller;
    recordingRunRef.current = true;
    setDialogOpen(false);
    setProgress(null);
    setBusy(true);
    const current = () =>
      controllerRef.current === controller && !controller.signal.aborted;
    let error: string | null = null;
    let attached = false;
    try {
      const { transcribeRecording } = await import(
        "@/features/audio/transcribe-recording"
      );
      let startedAt: number | null = null;
      const transcript = applyDictationDictionary(
        await transcribeRecording(
          file,
          {
            model:
              source.engine === "audiocpp" && source.ggufVariant
                ? withSttVariant(source.model, source.ggufVariant)
                : source.model,
            engine: source.engine,
            device: source.device,
            language: resolveModelDictationLanguage(
              source.model,
              source.language,
            ),
            // The transcript goes into the chat itself, so saving the chat still keeps it.
            persist: !useChatRuntimeStore.getState().incognito,
            signal: controller.signal,
          },
          (update) => {
            if (!current()) return;
            if (update.processed_seconds !== undefined) startedAt ??= Date.now();
            setProgress(
              recordingProgress(update, Date.now() - (startedAt ?? Date.now())),
            );
          },
        ),
      ).trim();
      if (!current() || accountTransitionPending()) return;
      if (transcript) {
        await attachTranscriptRef.current?.(
          new File([transcript], transcriptFileName(file.name), {
            type: "text/plain",
          }),
        );
        attached = true;
      } else {
        error = t("settings.voice.dictation.audioUploadNoSpeech");
      }
    } catch (failure) {
      error =
        failure instanceof Error && failure.message
          ? failure.message
          : t("settings.voice.dictation.audioUploadFailed");
    } finally {
      if (current()) {
        if (!attached) onRecordingLostRef.current?.();
        controllerRef.current = null;
        recordingRunRef.current = false;
        setBusy(false);
        setProgress(null);
        setRecording(error ? { file, error } : null);
        setDialogOpen(error !== null);
      }
    }
  }, [recording, snapshotForPicker, t]);

  const cancelForSend = useCallback(() => {
    if (!recordingRunRef.current) clearOperation();
  }, [clearOperation]);

  const selectFile = useCallback(
    async (file: File) => {
      const snapshot = pickerSnapshotRef.current;
      pickerSnapshotRef.current = null;
      if (!snapshot) return;
      const validationError = chatAudioUploadFileError(file);
      if (validationError) {
        toast.error(
          validationError === "empty"
            ? t("settings.voice.dictation.audioUploadEmpty")
            : t("settings.voice.dictation.audioUploadTooLarge", {
                size: MAX_AUDIO_SIZE_LABEL,
              }),
        );
        return;
      }
      const classifiedFile = await classifiedAttachmentFile(file);
      if (
        !chatAudioUploadFenceMatches(snapshot, {
          generation: generationRef.current,
          owner: ownerRef.current,
          authSessionEpoch: getAuthSessionEpoch(),
        }) ||
        accountTransitionPending()
      ) {
        return;
      }
      if (isVideoFile(classifiedFile)) {
        toast.error(t("settings.voice.dictation.audioUploadVideoUnsupported"));
        return;
      }
      retainedRef.current = null;
      setRetained(null);
      void runTranscription(classifiedFile, snapshot);
    },
    [runTranscription, t],
  );

  const retry = useCallback(() => {
    const failed = retainedRef.current;
    if (!failed || disabled || busy || accountTransitionPending()) return;
    if (
      failed.snapshot.owner !== ownerRef.current ||
      failed.snapshot.authSessionEpoch !== getAuthSessionEpoch()
    ) {
      clearOperation();
      return;
    }
    if (
      readiness.model !== failed.snapshot.model ||
      readiness.state !== "ready"
    ) {
      if (
        readiness.model === failed.snapshot.model &&
        readiness.state === "missing"
      ) {
        requestSttDownload(failed.snapshot.model, {
          ggufVariant: failed.snapshot.ggufVariant,
        });
      } else {
        void refreshReadiness();
      }
      return;
    }
    const generation = generationRef.current + 1;
    generationRef.current = generation;
    const snapshot = { ...failed.snapshot, generation };
    retainedRef.current = null;
    setRetained(null);
    void runTranscription(failed.file, snapshot);
  }, [
    busy,
    clearOperation,
    disabled,
    readiness,
    refreshReadiness,
    runTranscription,
  ]);

  const display = retained?.snapshot ?? {
    model: model.trim(),
    language,
    device,
  };

  return {
    model: display.model,
    language: display.language,
    device: display.device,
    busy,
    transcribingRecording: busy && recording !== null,
    progress,
    dialogOpen: dialogOpen && !disabled,
    readiness,
    recordingName: recording?.file.name ?? null,
    failedFileName: retained?.file.name ?? recording?.file.name ?? null,
    failureMessage: retained?.error ?? recording?.error ?? null,
    openRecording,
    startRecording,
    cancelForSend,
    openDialog,
    closeDialog,
    snapshotForPicker,
    pickerCancelled,
    selectFile,
    retry,
    refreshReadiness,
    cancel: clearOperation,
  };
}
