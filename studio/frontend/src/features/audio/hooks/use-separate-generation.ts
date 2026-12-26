// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioApiError, runAudio } from "../api";
import {
  type AudioOptionValues,
  audioOptionSpecsFor,
  audioOptionsForRequest,
} from "../audio-options";
import type { SeparationGoal } from "../audio-cpp-catalog";
import { selectionExpired, sourceRefOf } from "../audio-run-request";
import type { AudioSourceInputHandle } from "../components/audio-source-input";
import type { GenerateBlocker } from "../pages/tts-workspace";
import {
  type OverlapValue,
  SEPARATE_EXPIRED_MESSAGE,
  type SeparateBlockerKind,
  estimateSeparateSeconds,
  overlapReloads,
  separateBlocker,
  separateCpuWarning,
  separateRunOptions,
} from "../separate-policy";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioSeparateStore } from "../stores/audio-separate-store";
import { audioToolPanelsFor } from "../tools/registry";
import {
  audioModelContextFor,
  collectToolRequest,
  panelValue,
  toolValueKey,
} from "../tools/select";
import type { AudioHostState } from "./audio-host-state";
import type { AudioSourceStatus } from "./audio-source-state";
import type { RunGeneration } from "./use-generation-run";

export const SEPARATE_TRACK_EXPIRED_MESSAGE = SEPARATE_EXPIRED_MESSAGE;

export function useSeparateGeneration({
  status,
  runGeneration,
  audioDevice,
  audioOptionValues,
}: Pick<AudioHostState, "status" | "audioDevice"> & {
  runGeneration: RunGeneration;
  audioOptionValues: AudioOptionValues;
}) {
  const source = useAudioSeparateStore((state) => state.source);
  const lastOverlapByModel = useAudioSeparateStore(
    (state) => state.lastOverlapByModel,
  );
  const storedToolValues = useAudioCloneStore((state) => state.toolValues);
  const model = status?.active_model ?? null;
  const family = status?.audio_family ?? null;
  const separation = status?.audio_separation ?? null;
  const audioOptionSpecs = useMemo(
    () =>
      status?.audio_server_task === "s2s"
        ? audioOptionSpecsFor(status, "separate")
        : [],
    [status],
  );
  const specOptions = useMemo(
    () => audioOptionsForRequest(audioOptionSpecs, audioOptionValues),
    [audioOptionSpecs, audioOptionValues],
  );
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [sourceStatus, setSourceStatus] = useState<AudioSourceStatus>({
    phase: "idle",
  });
  const sourceHandle = useRef<AudioSourceInputHandle | null>(null);
  const [expiredSourceId, setExpiredSourceId] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<{
    groupId: string | null;
    stems: number;
  } | null>(null);
  const [reloading, setReloading] = useState(false);
  const [pendingRun, setPendingRun] = useState<{
    title: string;
    model: string | null;
    goal: SeparationGoal | null;
  } | null>(null);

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
    () => audioToolPanelsFor("separate", toolContext),
    [toolContext],
  );
  const toolValues = useMemo(() => {
    const values: Record<string, unknown> = {};
    for (const panel of toolPanels) {
      values[panel.id] =
        storedToolValues[toolValueKey(model, "separate", panel.id)];
    }
    return values;
  }, [toolPanels, storedToolValues, model]);
  const handleToolValueChange = useCallback(
    (panelId: string, value: unknown) =>
      useAudioCloneStore
        .getState()
        .setToolValue(toolValueKey(model, "separate", panelId), value),
    [model],
  );
  const toolRequest = useMemo(
    () => collectToolRequest(toolPanels, toolValues, { text: "" }, toolContext),
    [toolPanels, toolValues, toolContext],
  );
  const overlapPanel = toolPanels.find(
    (panel) => panel.id === "roformer-overlap",
  );
  const overlap = overlapPanel
    ? panelValue<OverlapValue>(overlapPanel, toolValues, []).overlap
    : true;
  const willReload =
    overlapPanel !== undefined &&
    model !== null &&
    overlapReloads(lastOverlapByModel[model], overlap);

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

  const inputBlocker = separateBlocker({
    source,
    sourceBusy:
      sourceStatus.phase === "uploading" || sourceStatus.phase === "recording",
    sourceExpired,
    sourceError: sourceStatus.phase === "error" ? sourceStatus.message : null,
  });
  const addTrack = {
    label: "Add a recording",
    onClick: () => sourceHandle.current?.focus(),
  };
  const blockerActions: Partial<
    Record<SeparateBlockerKind, GenerateBlocker["actions"]>
  > = {
    source: [addTrack],
    "source-error": [addTrack],
    "source-expired": [
      {
        label: "Add it again",
        onClick: () => {
          useAudioSeparateStore.getState().setSource(null);
          sourceHandle.current?.browse();
        },
      },
    ],
    "too-long": [
      {
        label: "Pick a shorter recording",
        onClick: () => sourceHandle.current?.browse(),
      },
    ],
  };
  const blocker: GenerateBlocker | null = inputBlocker
    ? {
        reason: inputBlocker.reason,
        actions: blockerActions[inputBlocker.kind],
      }
    : null;

  const estimateSeconds = estimateSeparateSeconds(
    family,
    source?.durationS,
    overlap,
  );
  const cpuWarning = separateCpuWarning(family, audioDevice);

  const handleGenerate = useCallback(async () => {
    const track = useAudioSeparateStore.getState().source;
    if (!track || inputBlocker) return;
    const runModel = model;
    await runGeneration({
      onStart: () => setLastResult(null),
      run: async ({ signal, finishing, show }) => {
        setReloading(willReload);
        setPendingRun({
          title: track.name,
          model: runModel,
          goal: separation?.goal ?? null,
        });
        const response = await runAudio(
          {
            workflow: "separate",
            inputs: { source: sourceRefOf(track) },
            options: separateRunOptions(toolRequest.patch.options, specOptions),
          },
          signal,
        );
        if (runModel && overlapPanel) {
          useAudioSeparateStore.getState().setLastOverlap(runModel, overlap);
        }
        finishing();
        await show({ response, text: track.name, workflow: "separate" });
        setLastResult({
          groupId: response.group_id,
          stems: response.clips.length,
        });
      },
      failed: "Separation failed.",
      expired: (error) => {
        const gone =
          error instanceof AudioApiError &&
          error.status === 404 &&
          track.kind === "input";
        if (!gone) return null;
        setExpiredSourceId(track.id);
        sourceHandle.current?.markExpired();
        return SEPARATE_TRACK_EXPIRED_MESSAGE;
      },
      setError: setGenerationError,
      onEnd: () => {
        setReloading(false);
        setPendingRun(null);
      },
    });
  }, [
    inputBlocker,
    runGeneration,
    model,
    willReload,
    toolRequest,
    specOptions,
    separation,
    overlapPanel,
    overlap,
  ]);

  useEffect(() => {
    if (source) setGenerationError(null);
  }, [source]);

  return {
    source,
    sourceHandle,
    sourceStatus,
    setSourceStatus,
    sourceExpired,
    toolContext,
    toolPanels,
    toolValues,
    handleToolValueChange,
    family,
    goal: separation?.goal ?? null,
    output: separation?.output ?? null,
    audioOptionSpecs,
    overlap,
    willReload,
    reloading,
    pendingRun,
    estimateSeconds,
    cpuWarning,
    blocker,
    handleGenerate,
    generationError,
    setGenerationError,
    lastResult,
    clearLastResult: () => setLastResult(null),
  };
}

export type SeparateGeneration = ReturnType<typeof useSeparateGeneration>;
