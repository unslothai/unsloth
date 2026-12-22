// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  applyDictationDictionary,
  recordRecentDictation,
  resolveDictationLanguage,
  useVoiceSettingsStore,
} from "@/features/settings/stores/voice-settings-store";
import { translate } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import type { DictationAdapter } from "@assistant-ui/react";
import { toast } from "sonner";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { startDictationLevelMeter } from "./dictation-level";
import {
  beginDictationSession,
  focusDictationOutcome,
  markDictationFailed,
  markDictationTranscript,
} from "./dictation-outcome";
import { type DictationProgress, createDictationProgress } from "./dictation-progress";

export function activeDictationChatId(): string | undefined {
  return useChatRuntimeStore.getState().activeThreadId ?? undefined;
}

/** undefined falls back to the active chat; null (e.g. Compare) means none. */
export function resolveDictationChatId(
  chatId: string | null | undefined,
): string | undefined {
  if (chatId === undefined) return activeDictationChatId();
  return chatId ?? undefined;
}

// Reused id so repeated network failures replace, not stack, the same toast.
const NETWORK_TOAST_ID = "dictation-network-offline";

// If the browser does not finalize in time, promote the interim text instead of stalling.
const STOP_FINALIZATION_GRACE_MS = 350;

/** onEnd lets non-runtime callers reset when the session ends by itself. */
export type StudioDictationSession = DictationAdapter.Session & {
  onEnd?: (callback: () => void) => () => void;
  progress?: DictationProgress;
  retry?: () => void;
  pause?: () => void;
  resume?: () => void;
};

export async function openDictationMicrophone(
  wanted: () => boolean,
): Promise<MediaStream> {
  const { micDeviceId } = useVoiceSettingsStore.getState();
  const audio: MediaTrackConstraints = {
    echoCancellation: true,
    noiseSuppression: true,
  };
  if (!micDeviceId || micDeviceId === "default") {
    return navigator.mediaDevices.getUserMedia({ audio });
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { ...audio, deviceId: { exact: micDeviceId } },
    });
  } catch (error) {
    // Saved mic may be gone; Firefox/WebKit OverconstrainedError is not a DOMException, so match name.
    if (!isMissingDeviceError(error) || !wanted()) throw error;
    return navigator.mediaDevices.getUserMedia({ audio });
  }
}

/** Fires when the device goes away; our own track.stop() does not. */
export function onMicrophoneLost(stream: MediaStream, lost: () => void): void {
  for (const track of stream.getTracks()) {
    track.addEventListener?.("ended", lost, { once: true });
  }
}

const getSpeechRecognitionAPI = ():
  | SpeechRecognitionConstructor
  | undefined => {
  if (typeof window === "undefined") return undefined;
  return window.SpeechRecognition ?? window.webkitSpeechRecognition;
};

const stopStream = (stream: MediaStream | null) => {
  for (const track of stream?.getTracks() ?? []) {
    track.stop();
  }
};

const mediaErrorName = (error: unknown): unknown =>
  error && typeof error === "object" && "name" in error
    ? (error as { name?: unknown }).name
    : undefined;

export const isMissingDeviceError = (error: unknown): boolean => {
  const name = mediaErrorName(error);
  return name === "OverconstrainedError" || name === "NotFoundError";
};

export const describeMediaError = (error: unknown): string => {
  const name = mediaErrorName(error);
  if (name === "NotAllowedError" || name === "SecurityError") {
    // The desktop WebView has no site-permission UI, so Settings is the only way back.
    return isTauri
      ? "Microphone access is blocked. Open Settings > Voice and click Allow microphone."
      : "Microphone access is blocked. Allow microphone access for this Unsloth page, then try again.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No microphone was found for dictation.";
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return "The microphone is already in use or unavailable.";
  }
  return error instanceof Error && error.message
    ? error.message
    : "Dictation could not access the microphone.";
};

export const describeSpeechError = (
  error: string,
  message?: string,
): string => {
  if (error === "not-allowed") {
    return "Speech recognition was blocked by the browser. Check microphone permissions for this Unsloth page.";
  }
  if (error === "service-not-allowed") {
    return "Speech recognition is blocked by the browser speech service.";
  }
  if (error === "network") {
    return "Speech recognition could not reach the browser speech service.";
  }
  if (error === "language-not-supported") {
    return "Speech recognition does not support the current language.";
  }
  return message || `Speech recognition failed: ${error}`;
};

export class StudioWebSpeechDictationAdapter implements DictationAdapter {
  private readonly language: string | undefined;
  private readonly continuous: boolean;
  private readonly interimResults: boolean;
  private readonly chatId: string | null | undefined;

  constructor(
    options: {
      language?: string;
      continuous?: boolean;
      interimResults?: boolean;
      chatId?: string | null;
    } = {},
  ) {
    this.language = options.language;
    this.continuous = options.continuous ?? true;
    this.interimResults = options.interimResults ?? true;
    this.chatId = options.chatId;
  }

  static isSupported(): boolean {
    return (
      typeof window !== "undefined" &&
      // WKWebView exposes the API but Apple refuses it; WebView2 and webkit2gtk have no engine.
      !isTauri &&
      window.isSecureContext &&
      getSpeechRecognitionAPI() !== undefined &&
      navigator.mediaDevices?.getUserMedia !== undefined
    );
  }

  listen(): StudioDictationSession {
    const SpeechRecognitionAPI = getSpeechRecognitionAPI();
    if (!SpeechRecognitionAPI || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Speech recognition is not supported in this browser.");
    }

    const outcome = beginDictationSession();
    const progress = createDictationProgress();
    const recognition = new SpeechRecognitionAPI();
    recognition.lang = this.language ?? resolveDictationLanguage();
    recognition.continuous = this.continuous;
    recognition.interimResults = this.interimResults;
    // Pin now so a thread switch during finalization cannot relink the transcript.
    const sessionChatId = resolveDictationChatId(this.chatId);

    const speechStartCallbacks = new Set<() => void>();
    const speechEndCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();
    const speechCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();
    const endCallbacks = new Set<() => void>();

    let stream: MediaStream | null = null;
    let finalTranscript = "";
    let ended = false;
    let started = false;
    let stopping = false;
    let paused = false;
    // The recognizer can only start again after its "end" event.
    let listening = false;
    let restarting = false;
    let opening = 0;
    let stopRequestedAt = 0;
    let stopFallbackTimer = 0;
    let stopLevelMeter = () => {
      // Replaced after microphone access succeeds.
    };
    const interimParts = new Map<number, string>();
    let resolveEnded: (() => void) | null = null;
    const endedPromise = new Promise<void>((resolve) => {
      resolveEnded = resolve;
    });

    const session: StudioDictationSession = {
      status: { type: "starting" },
      progress,

      stop: async () => {
        if (!ended && started) {
          stopping = true;
          opening += 1;
          progress.setPhase("transcribing");
          stopRequestedAt = performance.now();
          recognition.stop();
          // Ending the track gives the browser an endpoint to finalize and frees the mic immediately.
          stopLevelMeter();
          stopStream(stream);
          stream = null;
          scheduleStopFallback();
        } else if (!ended) {
          finish("stopped");
        }
        await endedPromise;
      },

      pause: () => {
        if (ended || stopping || paused) return;
        paused = true;
        restarting = false;
        opening += 1;
        progress.setPhase("paused");
        stopLevelMeter();
        if (listening) recognition.stop();
        stopStream(stream);
        stream = null;
      },

      resume: () => {
        if (ended || !paused) return;
        paused = false;
        focusDictationOutcome(outcome);
        progress.resume();
        if (listening) restarting = true;
        else void begin();
      },

      cancel: () => {
        if (ended) return;
        if (started) recognition.abort();
        finish("cancelled");
      },

      onSpeechStart: (callback) => {
        speechStartCallbacks.add(callback);
        return () => {
          speechStartCallbacks.delete(callback);
        };
      },

      onSpeechEnd: (callback) => {
        speechEndCallbacks.add(callback);
        return () => {
          speechEndCallbacks.delete(callback);
        };
      },

      onSpeech: (callback) => {
        speechCallbacks.add(callback);
        return () => {
          speechCallbacks.delete(callback);
        };
      },

      // Not part of DictationAdapter: fires when the session ends on its own, not only via stop().
      onEnd: (callback: () => void) => {
        endCallbacks.add(callback);
        return () => {
          endCallbacks.delete(callback);
        };
      },
    };

    const currentInterimTranscript = () =>
      [...interimParts.entries()]
        .sort(([a], [b]) => a - b)
        .map(([, transcript]) => transcript.trim())
        .filter(Boolean)
        .join(" ");

    const promoteInterim = () => {
      const interim = currentInterimTranscript();
      interimParts.clear();
      if (!interim) return false;
      const corrected = applyDictationDictionary(interim).trim();
      if (!corrected) return false;
      finalTranscript = finalTranscript
        ? `${finalTranscript} ${corrected}`
        : corrected;
      return true;
    };

    function scheduleStopFallback(): void {
      if (!stopping || ended || stopFallbackTimer) return;
      const elapsed = performance.now() - stopRequestedAt;
      const delay = Math.max(0, STOP_FINALIZATION_GRACE_MS - elapsed);
      stopFallbackTimer = window.setTimeout(() => {
        stopFallbackTimer = 0;
        if (!ended) {
          promoteInterim();
          finish("stopped");
          recognition.abort();
        }
      }, delay);
    }

    const finish = (reason: "stopped" | "cancelled" | "error") => {
      if (ended) return;
      ended = true;
      stopping = false;
      if (stopFallbackTimer) window.clearTimeout(stopFallbackTimer);
      stopFallbackTimer = 0;
      session.status = { type: "ended", reason };
      progress.setPhase("ended");
      stopLevelMeter();
      stopStream(stream);
      stream = null;
      const transcript = reason === "cancelled" ? "" : finalTranscript;
      if (!transcript && reason === "stopped" && started) {
        toast.info(translate("settings.voice.dictation.noSpeech"));
      }
      if (transcript) {
        markDictationTranscript(outcome);
        for (const callback of speechCallbacks) {
          callback({ transcript, isFinal: true });
        }
        recordRecentDictation(transcript, sessionChatId);
      }
      // assistant-ui uses this callback to leave dictation mode; required even for silence and cancelled recordings.
      for (const callback of speechEndCallbacks) {
        callback({ transcript });
      }
      finalTranscript = "";
      interimParts.clear();
      for (const callback of endCallbacks) callback();
      resolveEnded?.();
    };

    recognition.addEventListener("start", () => {
      session.status = { type: "running" };
    });

    recognition.addEventListener("speechstart", () => {
      for (const callback of speechStartCallbacks) callback();
    });

    recognition.addEventListener("result", (event) => {
      if (ended) return;
      const speechEvent = event as SpeechRecognitionEvent;
      // Chrome can merge split interim results into one, shrinking the list.
      for (const index of interimParts.keys()) {
        if (index >= speechEvent.results.length) interimParts.delete(index);
      }
      for (
        let i = speechEvent.resultIndex;
        i < speechEvent.results.length;
        i++
      ) {
        const result = speechEvent.results[i];
        if (!result) continue;
        const transcript = result[0]?.transcript ?? "";
        if (result.isFinal) {
          interimParts.delete(i);
          const corrected = applyDictationDictionary(transcript);
          // Join with a space since some browsers omit leading whitespace.
          const trimmed = corrected.trim();
          if (trimmed) {
            finalTranscript = finalTranscript
              ? `${finalTranscript} ${trimmed}`
              : trimmed;
          }
        } else {
          interimParts.set(i, transcript);
        }
      }
      const interim = currentInterimTranscript();
      if (interim) {
        scheduleStopFallback();
      }
    });

    recognition.addEventListener("end", () => {
      listening = false;
      if (ended) {
        return;
      }
      if ((paused || restarting) && !stopping) {
        promoteInterim();
        if (restarting) void begin();
        restarting = false;
        return;
      }
      promoteInterim();
      finish("stopped");
    });

    recognition.addEventListener("error", (event) => {
      if (ended) return;
      const errorEvent = event as SpeechRecognitionErrorEvent;
      if (
        (paused || restarting) &&
        !stopping &&
        (errorEvent.error === "aborted" || errorEvent.error === "no-speech")
      ) {
        return;
      }
      if (errorEvent.error === "aborted") {
        if (stopping) {
          promoteInterim();
          finish("stopped");
        } else {
          finish("cancelled");
        }
        return;
      }
      if (errorEvent.error === "no-speech") {
        promoteInterim();
        finish("stopped");
        return;
      }
      const description = describeSpeechError(
        errorEvent.error,
        errorEvent.message,
      );
      console.error("Dictation error:", errorEvent.error, errorEvent.message);
      if (errorEvent.error === "network") {
        toast.error("No internet connection", {
          id: NETWORK_TOAST_ID,
          description:
            "Browser dictation needs the online speech service. Switch to Local in Voice settings and pick a local STT model to dictate offline.",
          action: {
            label: "Open Voice settings",
            onClick: () =>
              useSettingsDialogStore.getState().openDialog("voice"),
          },
        });
      } else {
        toast.error(description);
      }
      // Any finalized chunks stay in the composer, but must not send alone.
      markDictationFailed(outcome);
      finish("error");
    });

    const begin = async () => {
      opening += 1;
      const attempt = opening;
      try {
        const opened = await openDictationMicrophone(
          () => !ended && attempt === opening,
        );
        if (ended || attempt !== opening) {
          stopStream(opened);
          return;
        }
        stream = opened;
        const audioTrack = stream.getAudioTracks()[0];
        if (!audioTrack || audioTrack.readyState !== "live") {
          throw new DOMException(
            "No live microphone track is available.",
            "NotFoundError",
          );
        }
        onMicrophoneLost(stream, () => {
          if (ended || stopping) return;
          toast.warning(translate("settings.voice.dictation.micDisconnected"));
          void session.stop();
        });
        stopLevelMeter = startDictationLevelMeter(stream);
        try {
          recognition.start(audioTrack);
        } catch (error) {
          // Older engines lack the track overload and use the default device, so release our stream.
          console.debug(
            "Dictation start(audioTrack) failed; retrying start().",
            error,
          );
          stopLevelMeter();
          stopStream(stream);
          stream = null;
          recognition.start();
        }
        started = true;
        listening = true;
        progress.start();
      } catch (error) {
        if (ended || attempt !== opening) return;
        const description = describeMediaError(error);
        console.error("Dictation microphone error:", error);
        toast.error(description);
        finish(finalTranscript ? "stopped" : "error");
      }
    };
    void begin();

    return session;
  }
}
