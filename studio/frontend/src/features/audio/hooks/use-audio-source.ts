// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { AudioApiError, fetchAudioPeaks, uploadAudioInput } from "../api";
import { AudioPlaybackLinks } from "../audio-playback-links";
import {
  AUDIO_INPUT_MAX_BYTES,
  type AudioSourceSelection,
  selectionExpired,
} from "../audio-run-request";
import { type DecodedAudio, decodePeaks } from "../components/waveform-decode";
import { microphoneOpened } from "../microphone";
import { openSourceAudio, renewSourceLink } from "../source-audio";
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
  const pickCount = useRef(0);
  const acquiring = useRef(false);
  const acquisition = useRef(0);
  const objectUrl = useRef<string | null>(null);
  const links = useRef(new AudioPlaybackLinks());
  const setObjectUrl = useCallback((url: string | null) => {
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = url;
  }, []);

  const draw = useCallback(
    async (key: string, url: string, decode: () => Promise<DecodedAudio>) => {
      setObjectUrl(url);
      dispatch({ type: "preview", key, peaks: null, durationS: null, url });
      dispatch({ type: "preview", key, ...(await decode()), url: null });
    },
    [setObjectUrl],
  );

  const valueKey = value ? `${value.kind}:${value.id}` : null;
  const previewKey = state.preview.key;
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
      previewKey === valueKey ||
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
    openSourceAudio(value, links.current, controller.signal)
      .then(async ({ url, decode }) => {
        if (controller.signal.aborted) {
          URL.revokeObjectURL(url);
          return;
        }
        dispatch({ type: "load-done" });
        await draw(valueKey, url, decode);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        if (error instanceof AudioApiError && error.status === 404) {
          if (value.kind === "input") {
            dispatch({ type: "expire" });
          } else {
            dispatch({
              type: "fail",
              message:
                value.kind === "voice"
                  ? "This saved voice was deleted. Pick another one."
                  : "This clip was deleted. Pick another one.",
            });
          }
          return;
        }
        // The server still has the audio, so the run can go ahead.
        dispatch({ type: "load-done" });
      });
  }, [value, valueKey, previewKey, phase, draw]);
  useEffect(() => () => loadAbort.current?.abort(), [valueKey]);

  const previewUrl = state.preview.url;
  const renewLink = useCallback(() => {
    if (!(value && valueKey && previewUrl)) return;
    const renewed = renewSourceLink(value, links.current, previewUrl);
    if (!renewed) return;
    // Unmount first: a link signed in the same second is the same URL, which would not reload.
    dispatch({ type: "link", key: valueKey, url: null });
    renewed.then(
      (url) => dispatch({ type: "link", key: valueKey, url }),
      (error: unknown) => {
        const gone = error instanceof AudioApiError && error.status === 404;
        if (gone && value.kind === "input" && seenKey.current === valueKey)
          dispatch({ type: "expire" });
        else dispatch({ type: "link", key: valueKey, url: previewUrl });
      },
    );
  }, [value, valueKey, previewUrl]);

  useEffect(() => {
    if (
      value ||
      phase === "recording" ||
      phase === "error" ||
      phase === "uploading"
    )
      return;
    if (phase !== "idle" || previewKey !== null) {
      setObjectUrl(null);
      dispatch({ type: "reset" });
    }
  }, [value, phase, previewKey, setObjectUrl]);

  const pickFile = useCallback(
    async (file: File | Blob, name?: string) => {
      if (recorderRef.current) {
        discardRecording.current = true;
        recorderRef.current.stop();
      }
      const fileName =
        name ?? ("name" in file && file.name ? file.name : "Recording");
      // AUDIO_INPUT_MAX_BYTES is only a fallback for the server's configurable cap.
      const maxBytes = await loadUploadLimitSettings().then(
        (settings) =>
          settings.audioInputMaxBytes === undefined
            ? AUDIO_INPUT_MAX_BYTES
            : settings.audioInputMaxBytes,
        () => AUDIO_INPUT_MAX_BYTES,
      );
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
      // Per-pick key: a slow decode of an earlier file cannot land on this one.
      const localKey = `local:${++pickCount.current}`;
      dispatch({ type: "upload-start", name: fileName, key: localKey });
      // A run must not quietly use the replaced file.
      onChangeRef.current(null);
      const upload = uploadAudioInput(file, fileName, {
        signal: controller.signal,
        onProgress: (progress) =>
          dispatch({ type: "upload-progress", progress }),
      });
      void draw(localKey, URL.createObjectURL(file), () =>
        decodePeaks(file, async () => fetchAudioPeaks((await upload).url)),
      );
      try {
        const record = await upload;
        if (controller.signal.aborted) return;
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
        if (uploadAbort.current === controller) uploadAbort.current = null;
      }
    },
    [draw, box],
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

  const dismissError = useCallback(() => {
    setObjectUrl(null);
    dispatch({ type: "reset" });
  }, [setObjectUrl]);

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
      if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    },
    [abortAll, keep],
  );

  const fail = useCallback(
    (message: string) => dispatch({ type: "fail", message }),
    [],
  );

  const expire = useCallback(() => dispatch({ type: "expire" }), []);

  return {
    renewLink,
    status: state.status,
    preview: state.preview,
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
