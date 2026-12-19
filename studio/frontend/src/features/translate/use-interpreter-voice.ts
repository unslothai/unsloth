// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  dictationFailed,
  StudioDictationAdapter,
  StudioSpeechSynthesisAdapter,
  isStudioDictationAvailable,
  notifyStudioDictationUnavailable,
} from "@/features/chat";
import { useVoiceSettingsStore } from "@/features/settings";
import { useCallback, useEffect, useRef, useState } from "react";
import { useReadAloud } from "./use-translate-voice";

type Recording = ReturnType<StudioDictationAdapter["listen"]>;

export function useInterpreterVoice({
  language,
  onTranscript,
  onCaptureEnded,
}: {
  language?: string;
  onTranscript: (text: string, handsFree: boolean) => void;
  onCaptureEnded?: (transcript: string | null) => void;
}) {
  const [mic, setMic] = useState<"idle" | "recording" | "finalizing">("idle");
  const session = useRef<Recording | null>(null);
  const finishing = useRef(false);
  const microphoneDetectsLanguage = useVoiceSettingsStore(
    (settings) => settings.dictationEngine !== "browser",
  );
  const { speaking, speak: readAloud, stop: stopPlayback } = useReadAloud();

  const clear = useCallback(() => {
    session.current = null;
    finishing.current = false;
    setMic("idle");
  }, []);

  const start = useCallback(
    ({ handsFree = false }: { handsFree?: boolean } = {}) => {
      if (session.current) return false;
      if (
        handsFree &&
        useVoiceSettingsStore.getState().dictationEngine === "browser"
      ) {
        return false;
      }
      if (!isStudioDictationAvailable()) {
        notifyStudioDictationUnavailable();
        return false;
      }
      stopPlayback();
      let recording: Recording;
      try {
        recording = new StudioDictationAdapter({
          chatId: null,
          language,
          detectLanguage: !language,
          stopOnSilence: handsFree,
          onFinalizing: handsFree
            ? () => {
                if (session.current !== recording) return;
                finishing.current = true;
                setMic("finalizing");
              }
            : undefined,
        }).listen();
      } catch {
        notifyStudioDictationUnavailable();
        return false;
      }
      session.current = recording;
      setMic("recording");
      recording.onSpeechEnd(({ transcript }) => {
        if (session.current !== recording) return;
        const complete =
          recording.status.type === "ended" &&
          recording.status.reason === "stopped" &&
          !dictationFailed();
        clear();
        const text = complete ? transcript?.trim() || null : null;
        if (text) onTranscript(text, handsFree);
        onCaptureEnded?.(text);
      });
      return true;
    },
    [clear, language, onCaptureEnded, onTranscript, stopPlayback],
  );

  const finish = useCallback(() => {
    const recording = session.current;
    if (!recording || finishing.current) return;
    finishing.current = true;
    setMic("finalizing");
    void recording.stop().catch(() => {
      if (session.current !== recording) return;
      clear();
      recording.cancel();
      onCaptureEnded?.(null);
    });
  }, [clear, onCaptureEnded]);

  const stop = useCallback(() => {
    const recording = session.current;
    clear();
    recording?.cancel();
    stopPlayback();
  }, [clear, stopPlayback]);

  const speak = useCallback(
    (text: string, lang?: string) => {
      if (
        session.current ||
        !StudioSpeechSynthesisAdapter.isSupported() ||
        !useVoiceSettingsStore.getState().ttsEnabled
      ) {
        return;
      }
      readAloud(text, lang);
    },
    [readAloud],
  );

  useEffect(
    () => () => {
      const recording = session.current;
      session.current = null;
      recording?.cancel();
    },
    [],
  );

  return {
    dictating: mic === "recording",
    finalizing: mic === "finalizing",
    microphoneDetectsLanguage,
    speaking,
    start,
    finish,
    stop,
    speak,
  };
}
