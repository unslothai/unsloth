// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioApiError, runAudio } from "../api";
import {
  type AudioOptionValues,
  audioOptionSpecsFor,
  audioOptionsForRequest,
} from "../audio-options";
import {
  type AudioSourceSelection,
  selectionExpired,
  sourceRefOf,
} from "../audio-run-request";
import {
  cloneBlocker,
  referenceTextField,
  shouldAutoTranscribeReference,
} from "../clone-policy";
import type { AudioSourceInputHandle } from "../components/audio-source-input";
import type { GenerateBlocker } from "../pages/tts-workspace";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { audioToolPanelsFor } from "../tools/registry";
import {
  audioModelContextFor,
  claimedOptionNames,
  collectToolRequest,
  readsRequestInput,
  toolValueKey,
} from "../tools/select";
import type { AudioHostState } from "./audio-host-state";
import type { AudioSourceStatus } from "./audio-source-state";
import { REFERENCE_EXPIRED_MESSAGE } from "./audio-source-state";
import type { RunGeneration } from "./use-generation-run";
import { useReferenceTranscribe } from "./use-reference-transcribe";

export const CLONE_TEXT_FIELD_ID = "clone-text";
export const CLONE_REFERENCE_TEXT_FIELD_ID = "clone-reference-text";

export function useCloneGeneration({
  status,
  busy,
  busyRef,
  setBusy,
  runGeneration,
  audioOptionValues,
  sttRepo,
  sttReady,
  onClonePage,
}: Pick<AudioHostState, "status" | "busy" | "busyRef" | "setBusy"> & {
  runGeneration: RunGeneration;
  audioOptionValues: AudioOptionValues;
  sttRepo: string | null;
  /** The STT model is on disk, so transcribing never starts a download. */
  sttReady: boolean;
  /** Audio is the visible tab and Clone its page: auto-transcribe runs only then. */
  onClonePage: boolean;
}) {
  const reference = useAudioCloneStore((state) => state.reference);
  const referenceText = useAudioCloneStore((state) => state.referenceText);
  const text = useAudioCloneStore((state) => state.text);
  const language = useAudioCloneStore((state) => state.language);
  const storedToolValues = useAudioCloneStore((state) => state.toolValues);
  const model = status?.active_model ?? null;
  const audioOptionSpecs = useMemo(
    () => audioOptionSpecsFor(status, "clone"),
    [status],
  );
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [referenceStatus, setReferenceStatus] = useState<AudioSourceStatus>({
    phase: "idle",
  });
  const referenceHandle = useRef<AudioSourceInputHandle | null>(null);
  const [expiredReferenceId, setExpiredReferenceId] = useState<string | null>(
    null,
  );

  const referenceTranscriber = useReferenceTranscribe({
    sttRepo,
    onText: (next, source) =>
      useAudioCloneStore.getState().applyTranscript(source, next),
  });
  // Holds the page busy like the Transcribe page does, so Generate and model swaps wait for the STT run.
  const transcribeReference = useCallback(
    async (source: AudioSourceSelection | null) => {
      if (!source || busyRef.current) return;
      busyRef.current = "transcribing";
      setBusy("transcribing");
      try {
        await referenceTranscriber.transcribe(source);
      } finally {
        if (busyRef.current === "transcribing") {
          busyRef.current = null;
          setBusy(null);
        }
      }
    },
    [busyRef, setBusy, referenceTranscriber.transcribe],
  );
  const transcriber = {
    ...referenceTranscriber,
    transcribe: transcribeReference,
  };

  const toolContext = useMemo(
    () =>
      audioModelContextFor(status, {
        musicGeneration: false,
        cudaMusicGeneration: false,
        musicNeedsDescription: false,
      }),
    [status],
  );
  const toolPanels = useMemo(
    () => audioToolPanelsFor("clone", toolContext),
    [toolContext],
  );
  const toolValues = useMemo(() => {
    const values: Record<string, unknown> = {};
    for (const panel of toolPanels) {
      values[panel.id] =
        storedToolValues[toolValueKey(model, "clone", panel.id)];
    }
    return values;
  }, [toolPanels, storedToolValues, model]);
  const handleToolValueChange = useCallback(
    (panelId: string, value: unknown) =>
      useAudioCloneStore
        .getState()
        .setToolValue(toolValueKey(model, "clone", panelId), value),
    [model],
  );
  const toolRequest = useMemo(
    () =>
      collectToolRequest(
        toolPanels,
        toolValues,
        { text, referenceText, hasReference: reference !== null },
        toolContext,
        audioOptionSpecs,
      ),
    [
      toolPanels,
      toolValues,
      text,
      referenceText,
      reference,
      toolContext,
      audioOptionSpecs,
    ],
  );
  const claimedOptions = useMemo(
    () => claimedOptionNames(toolPanels),
    [toolPanels],
  );
  const advancedOptionSpecs = useMemo(
    () => audioOptionSpecs.filter((spec) => !claimedOptions.has(spec.name)),
    [audioOptionSpecs, claimedOptions],
  );
  const transcriptField = referenceTextField(toolContext, toolRequest.patch);
  // Strict models that read no language (F5, CosyVoice3) get none.
  const languageShown = readsRequestInput(toolContext, "language");

  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (reference?.kind !== "input" || !reference.expiresAt) return;
    const timer = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(timer);
  }, [reference]);
  const referenceExpired =
    referenceStatus.phase === "expired" ||
    selectionExpired(reference, now) ||
    (reference !== null && reference.id === expiredReferenceId);

  const referenceBusy =
    referenceStatus.phase === "uploading" ||
    referenceStatus.phase === "recording";
  // A model that needs the clip's words transcribes each new reference once by itself.
  const autoTranscribed = useRef<string | null>(null);
  const transcribeOnce = transcriber.transcribe;
  useEffect(() => {
    if (
      !onClonePage ||
      !reference ||
      // A busy page would refuse the run; try again once it settles.
      busy !== null ||
      !shouldAutoTranscribeReference({
        mode: transcriptField,
        referenceText,
        referenceId: reference.id,
        referenceBusy,
        referenceExpired,
        sttReady,
        doneFor: autoTranscribed.current,
      })
    )
      return;
    autoTranscribed.current = reference.id;
    void transcribeOnce(reference);
  }, [
    onClonePage,
    reference,
    busy,
    transcriptField,
    referenceText,
    referenceBusy,
    referenceExpired,
    sttReady,
    transcribeOnce,
  ]);

  const inputBlocker = cloneBlocker({
    reference,
    referenceBusy,
    referenceExpired,
    referenceError:
      referenceStatus.phase === "error" ? referenceStatus.message : null,
    referenceText,
    referenceTextField: transcriptField,
    text,
    panelError: toolRequest.error,
  });
  const focusField = (id: string) => () => document.getElementById(id)?.focus();
  const addReference = {
    label: "Add reference audio",
    onClick: () => referenceHandle.current?.focus(),
  };
  // Model blockers (none loaded, cannot clone) are the host's and come first.
  const blockerActions: Record<string, GenerateBlocker["actions"]> = {
    reference: [addReference],
    "reference-error": [addReference],
    "reference-expired": [
      {
        label: "Add it again",
        onClick: () => {
          useAudioCloneStore.getState().adoptReference(null);
          referenceHandle.current?.browse();
        },
      },
    ],
    "reference-text": [
      {
        label: "Transcribe it",
        onClick: () => void transcriber.transcribe(reference),
      },
      { label: "type it", onClick: focusField(CLONE_REFERENCE_TEXT_FIELD_ID) },
    ],
    text: [{ label: "Write it", onClick: focusField(CLONE_TEXT_FIELD_ID) }],
  };
  const blocker: GenerateBlocker | null = inputBlocker
    ? {
        reason: inputBlocker.reason,
        actions: blockerActions[inputBlocker.kind],
      }
    : null;

  const handleGenerate = useCallback(async () => {
    const state = useAudioCloneStore.getState();
    const draftText = state.text.trim();
    const spoken = state.reference;
    if (!(draftText && spoken) || inputBlocker) return;
    const patch = toolRequest.patch;
    await runGeneration({
      requiredOptions: {
        specs: advancedOptionSpecs,
        values: audioOptionValues,
        before: "generating",
      },
      run: async ({ signal, finishing, show }) => {
        const response = await runAudio(
          {
            workflow: "clone",
            text: draftText,
            language: languageShown ? state.language || null : null,
            instructions: patch.instructions ?? null,
            inputs: {
              reference: sourceRefOf(spoken),
              reference_text:
                transcriptField === "hidden" ? null : state.referenceText,
              emotion: patch.inputs?.emotion ?? null,
            },
            options: {
              ...audioOptionsForRequest(advancedOptionSpecs, audioOptionValues),
              ...patch.options,
            },
            speed: patch.speed ?? null,
          },
          signal,
        );
        finishing();
        await show({ response, text: draftText, workflow: "clone" });
      },
      // The run can restart audio.cpp under another task (Chatterbox: clon after vc), also when stopped.
      refreshAfter: ["success", "stop"],
      failed: "Voice cloning failed.",
      expired: (error) => {
        const gone =
          error instanceof AudioApiError &&
          error.status === 404 &&
          spoken.kind === "input" &&
          // With an emotion clip too, the 404 may be that clip's: keep the server's message.
          !patch.inputs?.emotion;
        if (!gone) return null;
        setExpiredReferenceId(spoken.id);
        referenceHandle.current?.markExpired();
        return REFERENCE_EXPIRED_MESSAGE;
      },
      setError: setGenerationError,
    });
  }, [
    inputBlocker,
    runGeneration,
    advancedOptionSpecs,
    audioOptionValues,
    toolRequest,
    transcriptField,
    languageShown,
  ]);

  useEffect(() => {
    if (reference) setGenerationError(null);
  }, [reference]);

  return {
    reference,
    referenceText,
    text,
    language,
    referenceHandle,
    referenceStatus,
    setReferenceStatus,
    referenceExpired,
    transcriptField,
    languageShown,
    transcriber,
    toolContext,
    toolPanels,
    toolValues,
    handleToolValueChange,
    claimedOptions,
    audioOptionSpecs,
    advancedOptionSpecs,
    blocker,
    inputsReady: inputBlocker === null,
    handleGenerate,
    generationError,
    setGenerationError,
  };
}

export type CloneGeneration = ReturnType<typeof useCloneGeneration>;
