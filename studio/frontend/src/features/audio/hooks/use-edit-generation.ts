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
import type { AudioSourceInputHandle } from "../simple/source-context";
import { buildEditRun, editAdapterFor, editPhaseLabel } from "../edit-adapters";
import { type EditBlockerActionId, editBlocker } from "../edit-policy";
import type { GenerateBlocker } from "../generate-blocker";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioEditStore } from "../stores/audio-edit-store";
import { audioToolPanelsFor } from "../tools/registry";
import {
  audioModelContextFor,
  claimedOptionNames,
  collectToolRequest,
  toolValueKey,
} from "../tools/select";
import type { EditCoreInputs } from "../tools/types";
import type { AudioHostState } from "./audio-host-state";
import type { AudioSourceStatus } from "./audio-source-state";
import { RECORDING_GONE } from "./audio-source-state";
import type { RunGeneration } from "./use-generation-run";
import { useReferenceTranscribe } from "./use-reference-transcribe";

export const EDIT_TRANSCRIPT_FIELD_ID = "edit-transcript";
export const EDIT_CHANGES_FIELD_ID = "edit-changes";

/** A new recording restarts ① from its own text (a history clip's), or clears it for STT. */
export function adoptEditSource(next: AudioSourceSelection | null) {
  const store = useAudioEditStore.getState();
  const same =
    next?.id === store.source?.id && next?.kind === store.source?.kind;
  store.setSource(next);
  if (same || !next) return;
  useAudioEditStore.setState({ editedTouched: false });
  store.setTranscript(
    next.transcript?.trim() ?? "",
    next.transcript ? next.id : null,
  );
}

export function useEditGeneration({
  status,
  runGeneration,
  audioOptionValues,
  sttRepo,
  sttReady,
}: Pick<AudioHostState, "status"> & {
  runGeneration: RunGeneration;
  audioOptionValues: AudioOptionValues;
  sttRepo: string | null;
  /** The model that listens is here, so this never starts a download. */
  sttReady: boolean;
}) {
  const source = useAudioEditStore((state) => state.source);
  const transcript = useAudioEditStore((state) => state.transcript);
  const transcriptFor = useAudioEditStore((state) => state.transcriptFor);
  const edited = useAudioEditStore((state) => state.edited);
  const editMode = useAudioEditStore((state) => state.mode);
  const delivery = useAudioEditStore((state) => state.delivery);
  const storedToolValues = useAudioCloneStore((state) => state.toolValues);
  const model = status?.active_model ?? null;
  const audioOptionSpecs = useMemo(
    () => audioOptionSpecsFor(status, "edit"),
    [status],
  );
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [phaseLabel, setPhaseLabel] = useState<string | null>(null);
  const [sourceStatus, setSourceStatus] = useState<AudioSourceStatus>({
    phase: "idle",
  });
  const sourceHandle = useRef<AudioSourceInputHandle | null>(null);
  const changesRef = useRef<HTMLTextAreaElement | null>(null);
  const [expiredSourceId, setExpiredSourceId] = useState<string | null>(null);

  const transcriber = useReferenceTranscribe({
    sttRepo,
    onText: (next, from) => {
      const store = useAudioEditStore.getState();
      // The recording may have changed while this one was transcribed.
      if (store.source?.id === from.id) store.setTranscript(next, from.id);
    },
  });

  const toolContext = useMemo(
    () =>
      audioModelContextFor(status, {
        musicGeneration: false,
        cudaMusicGeneration: false,
        musicNeedsDescription: false,
      }),
    [status],
  );
  const adapter = useMemo(() => editAdapterFor(toolContext), [toolContext]);
  const mode =
    editMode === "delivery" && adapter?.delivery ? "delivery" : "words";
  const toolPanels = useMemo(
    () => audioToolPanelsFor("edit", toolContext),
    [toolContext],
  );
  const toolValues = useMemo(() => {
    const values: Record<string, unknown> = {};
    for (const panel of toolPanels) {
      values[panel.id] =
        storedToolValues[toolValueKey(model, "edit", panel.id)];
    }
    return values;
  }, [toolPanels, storedToolValues, model]);
  const handleToolValueChange = useCallback(
    (panelId: string, value: unknown) =>
      useAudioCloneStore
        .getState()
        .setToolValue(toolValueKey(model, "edit", panelId), value),
    [model],
  );
  const claimedOptions = useMemo(
    () => claimedOptionNames(toolPanels),
    [toolPanels],
  );
  const advancedOptionSpecs = useMemo(
    () => audioOptionSpecs.filter((spec) => !claimedOptions.has(spec.name)),
    [audioOptionSpecs, claimedOptions],
  );
  const advancedRequest = useMemo(
    () => audioOptionsForRequest(advancedOptionSpecs, audioOptionValues),
    [advancedOptionSpecs, audioOptionValues],
  );
  const core: EditCoreInputs = useMemo(
    () => ({
      transcript,
      edited,
      mode,
      speed: delivery.speed,
      pitchSteps: delivery.pitchSteps,
    }),
    [transcript, edited, mode, delivery],
  );
  const toolRequest = useMemo(
    () =>
      collectToolRequest(
        toolPanels,
        toolValues,
        { text: edited, edit: core },
        toolContext,
        audioOptionSpecs,
      ),
    [toolPanels, toolValues, edited, core, toolContext, audioOptionSpecs],
  );

  // An upload can pass its keep-until time while the page sits open.
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (source?.kind !== "input" || !source.expiresAt) return;
    const timer = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(timer);
  }, [source]);
  const sourceExpired =
    sourceStatus.phase === "expired" ||
    selectionExpired(source, now) ||
    (source !== null && source.id === expiredSourceId);
  const sourceBusy =
    sourceStatus.phase === "uploading" || sourceStatus.phase === "recording";

  const cancelTranscribe = transcriber.cancel;
  const sourceId = source?.id ?? null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: the recording id is the trigger.
  useEffect(() => cancelTranscribe, [sourceId, cancelTranscribe]);

  // ① transcribes itself once per recording.
  const autoTranscribed = useRef<string | null>(null);
  const transcribe = transcriber.transcribe;
  useEffect(() => {
    if (!sttReady || !source || sourceBusy || sourceExpired) return;
    if (transcriptFor === source.id || transcript.trim()) return;
    if (autoTranscribed.current === source.id) return;
    autoTranscribed.current = source.id;
    void transcribe(source);
  }, [
    sttReady,
    source,
    sourceBusy,
    sourceExpired,
    transcriptFor,
    transcript,
    transcribe,
  ]);

  const inputBlocker = editBlocker({
    source,
    sourceBusy,
    sourceExpired,
    sourceError: sourceStatus.phase === "error" ? sourceStatus.message : null,
    sourceDurationS: source?.durationS ?? null,
    transcribing: transcriber.transcribing,
    transcript,
    edited,
    mode,
    delivery,
    panelError: toolRequest.error,
  });
  const runAction = useCallback(
    (id: EditBlockerActionId) => {
      switch (id) {
        case "add-recording":
          if (sourceExpired) useAudioEditStore.getState().setSource(null);
          sourceHandle.current?.browse();
          return;
        case "choose-recording":
          useAudioEditStore.getState().setSource(null);
          sourceHandle.current?.browse();
          return;
        case "transcribe":
          void transcribe(useAudioEditStore.getState().source);
          return;
        case "type-transcript":
          document.getElementById(EDIT_TRANSCRIPT_FIELD_ID)?.focus();
          return;
        case "focus-changes":
          changesRef.current?.focus();
          return;
      }
    },
    [sourceExpired, transcribe],
  );
  const blocker: GenerateBlocker | null = inputBlocker
    ? {
        reason: inputBlocker.reason,
        actions: inputBlocker.actions.length
          ? inputBlocker.actions.map((action) => ({
              label: action.label,
              onClick: () => runAction(action.id),
            }))
          : undefined,
      }
    : null;

  const handleGenerate = useCallback(async () => {
    const state = useAudioEditStore.getState();
    const recording = state.source;
    if (!(recording && adapter) || inputBlocker) return;
    await runGeneration({
      title: state.edited,
      workflow: "edit",
      model,
      requiredOptions: {
        specs: advancedOptionSpecs,
        values: audioOptionValues,
        before: "generating",
      },
      run: async ({ signal, finishing, show }) => {
        const run = buildEditRun(adapter, {
          source: sourceRefOf(recording),
          transcript: state.transcript,
          edited: state.edited,
          mode,
          delivery: state.delivery,
          advanced: { ...advancedRequest, ...toolRequest.patch.options },
          sourceName: recording.name,
        });
        setPhaseLabel(editPhaseLabel(adapter, run));
        const response = await runAudio(run, signal);
        finishing();
        await show({ response, text: run.text ?? "", workflow: "edit" });
      },
      failed: "Editing the recording failed.",
      expired: (error) => {
        const gone =
          error instanceof AudioApiError &&
          error.status === 404 &&
          recording.kind === "input";
        if (!gone) return null;
        setExpiredSourceId(recording.id);
        sourceHandle.current?.markExpired();
        return RECORDING_GONE;
      },
      setError: setGenerationError,
      onEnd: () => setPhaseLabel(null),
    });
  }, [
    adapter,
    model,
    inputBlocker,
    runGeneration,
    advancedOptionSpecs,
    audioOptionValues,
    mode,
    advancedRequest,
    toolRequest,
  ]);

  useEffect(() => {
    if (source) setGenerationError(null);
  }, [source]);

  return {
    source,
    transcript,
    edited,
    mode,
    delivery,
    adapter,
    sourceHandle,
    changesRef,
    sourceStatus,
    setSourceStatus,
    sourceExpired,
    transcriber,
    toolContext,
    toolPanels,
    toolValues,
    handleToolValueChange,
    claimedOptions,
    audioOptionSpecs,
    advancedOptionSpecs,
    core,
    blocker,
    inputsReady: inputBlocker === null,
    handleGenerate,
    generationError,
    setGenerationError,
    phaseLabel,
  };
}

export type EditGeneration = ReturnType<typeof useEditGeneration>;
