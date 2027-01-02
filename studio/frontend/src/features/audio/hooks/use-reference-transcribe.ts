// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sttEngineFor } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { useVoiceSettingsStore, withSttVariant } from "@/features/settings";
import { sttContextBody } from "@/features/settings/stores/stt-context";
import { useCallback, useEffect, useRef, useState } from "react";
import { type AudioTranscriptionPurpose, transcribeAudioInput } from "../api";
import { type AudioSourceSelection, sourceRefOf } from "../audio-run-request";
import { sttSidecarKeyFor } from "../catalog";
import { sttEngineOf } from "./use-audio-catalog";

export function useReferenceTranscribe({
  sttRepo,
  onText,
  purpose = "reference",
}: {
  sttRepo: string | null;
  onText: (text: string, reference: AudioSourceSelection) => void;
  /** Convert has a longer cap. Edit releases the transcriber it starts. */
  purpose?: AudioTranscriptionPurpose;
}) {
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const onTextRef = useRef(onText);
  onTextRef.current = onText;

  const transcribe = useCallback(
    async (reference: AudioSourceSelection | null) => {
      if (!reference) return;
      abort.current?.abort();
      const controller = new AbortController();
      abort.current = controller;
      setTranscribing(true);
      setError(null);
      try {
        const voice = useVoiceSettingsStore.getState();
        const model = sttRepo ? sttSidecarKeyFor(sttRepo) : voice.sttModel;
        const engine = sttRepo ? sttEngineOf(sttRepo) : sttEngineFor(model);
        const result = await transcribeAudioInput(
          sourceRefOf(reference),
          {
            // The Settings model needs its saved quant; a Transcribe pick is already loaded.
            model: sttRepo
              ? model
              : withSttVariant(model, voice.sttGgufVariant),
            engine,
            device: voice.sttDevice,
            purpose,
            ...sttContextBody(model, engine, voice.sttContextLength),
          },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        const text = result.text.trim();
        if (text) {
          onTextRef.current(text, reference);
        } else {
          setError(
            "No speech was heard in the clip. Type what's said instead.",
          );
        }
      } catch (reason) {
        if (controller.signal.aborted) return;
        setError(
          reason instanceof Error && reason.message
            ? reason.message
            : "Could not transcribe the clip.",
        );
      } finally {
        if (abort.current === controller) {
          abort.current = null;
          setTranscribing(false);
        }
      }
    },
    [sttRepo, purpose],
  );

  const cancel = useCallback(() => {
    abort.current?.abort();
    abort.current = null;
    setTranscribing(false);
    setError(null);
  }, []);

  useEffect(() => () => abort.current?.abort(), []);

  return { transcribe, cancel, transcribing, error };
}
