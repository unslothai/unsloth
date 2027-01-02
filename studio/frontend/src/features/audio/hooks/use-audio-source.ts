// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ensureAuthSessionMark, getAuthSessionMark } from "@/features/auth";
import {
  type SegmentRecorder,
  createAudioRecorder,
} from "@/features/chat/adapters/pcm-recorder";
import {
  isMissingDeviceError,
  onMicrophoneLost,
} from "@/features/chat/adapters/studio-web-speech-dictation-adapter";
import { ensureMicrophonePermission } from "@/features/microphone";
import { pausePlayback } from "@/features/library/audio-playback";
import { loadUploadLimitSettings } from "@/features/settings";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { isTauri } from "@/lib/api-base";
import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { audioFileAlive, uploadAudioInput } from "../api";
import {
  AUDIO_INPUT_MAX_BYTES,
  type AudioSourceSelection,
  selectionExpired,
  sourceFileUrl,
} from "../audio-run-request";
import { microphoneOpened } from "../microphone";
import {
  INITIAL_AUDIO_SOURCE_STATE,
  audioFileProblem,
  audioSourceReducer,
  micAudioConstraints,
  micErrorMessage,
} from "./audio-source-state";

// A long reference take is still usable: the server keeps its first 30 s.
const DEFAULT_RECORD_MAX_SECONDS = 5 * 60;
const RECORDING_CHUNK_MS = 1000;

function errorText(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

async function openMicrophone(deviceId: string): Promise<MediaStream> {
  // The desktop app answers WebView2 from its own consent dialog; without this
  // the native gate would refuse a first recording that never asked.
  if (!(await ensureMicrophonePermission("audio"))) {
    throw new DOMException(
      "Microphone access was not granted.",
      "NotAllowedError",
    );
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: micAudioConstraints(deviceId),
    });
  } catch (error) {
    // Saved mic may be unplugged; fall back to the default.
    if (deviceId === "default" || !isMissingDeviceError(error)) throw error;
    return navigator.mediaDevices.getUserMedia({
      audio: micAudioConstraints(null),
    });
  }
}

export function recordingSupported(): boolean {
  return (
    typeof navigator !== "undefined" &&
    typeof navigator.mediaDevices?.getUserMedia === "function"
  );
}

const awaited = new Map<string, AbortController>();

export function useAudioSource({
  value,
  onChange,
  maxRecordSeconds = DEFAULT_RECORD_MAX_SECONDS,
  active = true,
  keep = false,
  box,
}: {
  value: AudioSourceSelection | null;
  onChange: (next: AudioSourceSelection | null) => void;
  maxRecordSeconds?: number;
  active?: boolean;
  keep?: boolean;
  box?: string;
}) {
  const [state, dispatch] = useReducer(
    audioSourceReducer,
    INITIAL_AUDIO_SOURCE_STATE,
  );
  const [elapsed, setElapsed] = useState(0);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  const uploadAbort = useRef<AbortController | null>(null);
  const loadAbort = useRef<AbortController | null>(null);
  const recorderRef = useRef<SegmentRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const discardRecording = useRef(false);
  const activeRef = useRef(active);
  const acquiring = useRef(false);
  const acquisition = useRef(0);

  const valueKey = value ? `${value.kind}:${value.id}` : null;
  const checkedKey = state.key;
  const phase = state.status.phase;
  useEffect(() => {
    if (!(box && valueKey)) return;
    awaited.get(box)?.abort();
    awaited.delete(box);
  }, [box, valueKey]);
  // A new pick clears an earlier pick's error or expiry.
  const seenKey = useRef(valueKey);
  useEffect(() => {
    if (seenKey.current === valueKey) return;
    seenKey.current = valueKey;
    if (valueKey && (phase === "error" || phase === "expired")) {
      dispatch({ type: "reset" });
    }
  }, [valueKey, phase]);
  useEffect(() => {
    if (!(value && valueKey)) return;
    if (
      checkedKey === valueKey ||
      phase === "uploading" ||
      phase === "recording" ||
      phase === "expired" ||
      phase === "error"
    )
      return;
    if (selectionExpired(value, Date.now())) {
      dispatch({ type: "expire" });
      return;
    }
    loadAbort.current?.abort();
    const controller = new AbortController();
    loadAbort.current = controller;
    // Don't abort in this cleanup: load-start changes deps.
    dispatch({ type: "load-start", key: valueKey });
    void audioFileAlive(sourceFileUrl(value), controller.signal).then((alive) => {
      if (controller.signal.aborted) return;
      if (alive) dispatch({ type: "load-done" });
      else if (value.kind === "input") dispatch({ type: "expire" });
      else
        dispatch({
          type: "fail",
          gone: true,
          message:
            value.kind === "voice"
              ? "This saved voice was deleted. Pick another one."
              : "This clip was deleted. Pick another one.",
        });
    });
  }, [value, valueKey, checkedKey, phase]);
  useEffect(() => () => loadAbort.current?.abort(), [valueKey]);

  useEffect(() => {
    if (
      value ||
      phase === "recording" ||
      phase === "error" ||
      phase === "uploading"
    )
      return;
    if (phase !== "idle" || checkedKey !== null) dispatch({ type: "reset" });
  }, [value, phase, checkedKey]);

  const pickFile = useCallback(
    async (file: File | Blob, name?: string) => {
      if (recorderRef.current) {
        discardRecording.current = true;
        recorderRef.current.stop();
      }
      const fileName =
        name ?? ("name" in file && file.name ? file.name : "Recording");
      const session = ensureAuthSessionMark();
      // AUDIO_INPUT_MAX_BYTES is only a fallback for the server's configurable cap.
      const maxBytes = await loadUploadLimitSettings().then(
        (settings) =>
          settings.audioInputMaxBytes === undefined
            ? AUDIO_INPUT_MAX_BYTES
            : settings.audioInputMaxBytes,
        () => AUDIO_INPUT_MAX_BYTES,
      );
      if (getAuthSessionMark() !== session) return;
      const problem = audioFileProblem(
        { size: file.size, type: file.type, name: fileName },
        maxBytes,
      );
      if (problem) {
        dispatch({ type: "fail", message: problem });
        return;
      }
      uploadAbort.current?.abort();
      loadAbort.current?.abort();
      const controller = new AbortController();
      uploadAbort.current = controller;
      if (box) {
        awaited.get(box)?.abort();
        awaited.set(box, controller);
      }
      dispatch({ type: "upload-start", name: fileName });
      // A run must not quietly use the replaced file.
      onChangeRef.current(null);
      try {
        const record = await uploadAudioInput(file, fileName, {
          signal: controller.signal,
          onProgress: (progress) =>
            dispatch({ type: "upload-progress", progress }),
        });
        if (controller.signal.aborted || getAuthSessionMark() !== session) return;
        dispatch({ type: "upload-done", key: `input:${record.id}` });
        onChangeRef.current({
          kind: "input",
          id: record.id,
          name: record.name || fileName,
          durationS: record.duration_s,
          expiresAt: record.expires_at,
          transcript: null,
          language: null,
        });
      } catch (error) {
        if (controller.signal.aborted) return;
        dispatch({
          type: "fail",
          message: errorText(error, "The upload failed. Try another file."),
        });
      } finally {
        if (box && awaited.get(box) === controller) awaited.delete(box);
        if (uploadAbort.current === controller) uploadAbort.current = null;
      }
    },
    [box],
  );

  const stopStream = useCallback(() => {
    for (const track of streamRef.current?.getTracks() ?? []) track.stop();
    streamRef.current = null;
  }, []);

  const startRecording = useCallback(async () => {
    if (recorderRef.current || acquiring.current) return;
    acquiring.current = true;
    const ticket = ++acquisition.current;
    let stream: MediaStream;
    try {
      stream = await openMicrophone(
        useVoiceSettingsStore.getState().micDeviceId,
      );
    } catch (error) {
      acquiring.current = false;
      if (ticket !== acquisition.current) return;
      dispatch({ type: "fail", message: micErrorMessage(error, isTauri) });
      return;
    }
    acquiring.current = false;
    // Release the mic if cleared, unmounted or hidden during the prompt.
    if (ticket !== acquisition.current || !activeRef.current) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    streamRef.current = stream;
    microphoneOpened(stream);
    pausePlayback();
    let recorder: SegmentRecorder;
    try {
      recorder = createAudioRecorder(stream);
    } catch {
      stopStream();
      dispatch({
        type: "fail",
        message:
          "This browser cannot record audio here. Upload a file instead.",
      });
      return;
    }
    const chunks: Blob[] = [];
    const limit = window.setTimeout(() => {
      if (recorder.state !== "inactive") recorder.stop();
    }, maxRecordSeconds * 1000);
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      window.clearTimeout(limit);
      recorderRef.current = null;
      stopStream();
      dispatch({ type: "record-stop" });
      if (discardRecording.current) {
        discardRecording.current = false;
        return;
      }
      const type = recorder.mimeType || "audio/webm";
      const blob = new Blob(chunks, { type });
      const extension = type.includes("wav")
        ? "wav"
        : type.includes("mp4")
          ? "m4a"
          : type.includes("ogg")
            ? "ogg"
            : "webm";
      if (blob.size > 0) void pickFile(blob, `Recording.${extension}`);
    });
    recorderRef.current = recorder;
    discardRecording.current = false;
    uploadAbort.current?.abort();
    onMicrophoneLost(stream, () => {
      if (recorder.state !== "inactive") recorder.stop();
    });
    recorder.start(RECORDING_CHUNK_MS);
    dispatch({ type: "record-start", now: Date.now() });
  }, [pickFile, stopStream, maxRecordSeconds]);

  const stopRecording = useCallback(() => {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }, []);

  useEffect(() => {
    activeRef.current = active;
    if (!active) stopRecording();
  }, [active, stopRecording]);

  const recordingStartedAt =
    state.status.phase === "recording" ? state.status.startedAt : null;
  useEffect(() => {
    if (recordingStartedAt === null) {
      setElapsed(0);
      return;
    }
    const timer = window.setInterval(
      () => setElapsed(Math.floor((Date.now() - recordingStartedAt) / 1000)),
      250,
    );
    return () => window.clearInterval(timer);
  }, [recordingStartedAt]);

  const abortAll = useCallback(() => {
    acquisition.current += 1;
    uploadAbort.current?.abort();
    loadAbort.current?.abort();
    if (recorderRef.current) {
      discardRecording.current = true;
      recorderRef.current.stop();
    }
  }, []);

  const dismissError = useCallback(() => dispatch({ type: "reset" }), []);

  const clear = useCallback(() => {
    abortAll();
    dismissError();
    onChangeRef.current(null);
  }, [abortAll, dismissError]);

  useEffect(
    () => () => {
      if (keep) {
        acquisition.current += 1;
        loadAbort.current?.abort();
        if (recorderRef.current) return recorderRef.current.stop();
      } else abortAll();
      for (const track of streamRef.current?.getTracks() ?? []) track.stop();
    },
    [abortAll, keep],
  );

  const fail = useCallback(
    (message: string) => dispatch({ type: "fail", message }),
    [],
  );

  const expire = useCallback(() => dispatch({ type: "expire" }), []);

  return {
    status: state.status,
    elapsed,
    expire,
    pickFile,
    startRecording,
    stopRecording,
    clear,
    dismissError,
    fail,
  };
}
