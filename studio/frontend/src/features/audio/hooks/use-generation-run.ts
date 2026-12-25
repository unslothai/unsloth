// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { useCallback, useEffect } from "react";
import { type AudioRunResponse, fetchAudioBlob } from "../api";
import { reportAudioFailure } from "../audio-failure-actions";
import {
  type AudioOptionSpec,
  type AudioOptionValues,
  audioOptionLabel,
  ignoredOptionsWarning,
  missingRequiredAudioOptions,
} from "../audio-options";
import { persistedClipForGeneration } from "../audio-page-policy";
import { audioModelLabel } from "../audio-workspace-utils";
import type { AudioHostState } from "./audio-host-state";
import { type AudioGallery, galleryCache } from "./use-audio-gallery";
import type { AudioModelSlot } from "./use-audio-model-slot";

export function warnIgnoredOptions(
  names: readonly string[] | undefined,
  model: string | null | undefined,
): void {
  const message = ignoredOptionsWarning(
    names ?? [],
    model ? audioModelLabel(model) : "This model",
  );
  if (message) toast.warning(message);
}

interface RunResult {
  response: AudioRunResponse;
  text: string;
  workflow: "speak" | "clone" | "edit" | "convert" | "music" | "separate";
}

type ResultGallery = Pick<
  AudioGallery,
  "refreshGallery" | "selectClip" | "setFallbackClip" | "setSelectedId"
>;

export async function showRunResult({
  response,
  text,
  workflow,
  refreshGallery,
  selectClip,
  setFallbackClip,
  setSelectedId,
}: RunResult & ResultGallery): Promise<void> {
  warnIgnoredOptions(response.ignored_options, response.model);
  // An edit whose output was not saved returns only its source clip: play the inline audio.
  // Other runs name their clips by role (variation, edit, a stem): the first one is the result.
  const clip =
    response.clips.find((item) => item.role === "output") ??
    (workflow === "edit" ? undefined : response.clips[0]);
  const refreshed = await refreshGallery();
  if (clip) {
    const listed = persistedClipForGeneration(clip.id, refreshed);
    if (listed) {
      setFallbackClip(null);
      selectClip(listed.id);
      return;
    }
    // Saved, but this refresh missed it: play the saved file until a later refresh lists it.
    try {
      const blob = await fetchAudioBlob(clip.url);
      setFallbackClip({
        url: URL.createObjectURL(blob),
        blob,
        prompt: text,
        model: response.model,
        saved: true,
        workflow,
      });
    } catch {}
    selectClip(clip.id, true);
    return;
  }
  if (response.audio) {
    galleryCache.selectedId = null;
    setSelectedId(null);
    setFallbackClip({
      url: `data:audio/${response.audio.format || "wav"};base64,${response.audio.data}`,
      prompt: text,
      model: response.model,
      saved: false,
      workflow,
    });
  }
}

export interface GenerationJob {
  /** The press was accepted; runs before any wait. */
  onStart?: () => void;
  /** Checks to make once Transcribe's model is out of the way; false sends nothing. */
  ready?: () => boolean;
  requiredOptions?: {
    specs: readonly AudioOptionSpec[];
    values: AudioOptionValues;
    before: "generating" | "converting";
  };
  /** "switching" when the run first restarts audio.cpp under another task. */
  phase?: "generating" | "switching";
  /** Calls `finishing` once the audio is made, then shows it. */
  run: (tools: {
    signal: AbortSignal;
    finishing: () => void;
    show: (result: RunResult) => Promise<void>;
  }) => Promise<void>;
  /** When to read the model status again although nothing failed: the run may restart audio.cpp. */
  refreshAfter?: readonly ("success" | "stop")[];
  /** Shown when the failure carries no message of its own. */
  failed: string;
  /** For an upload the server no longer has: marks its card and returns the message, else null. */
  expired?: (error: unknown) => string | null;
  /** Kept under Generate so the reason outlives the toast. */
  setError: (message: string) => void;
  onEnd?: () => void;
}

export type RunGeneration = (job: GenerationJob) => Promise<void>;

/** One Generate press for every Audio page, so the busy claim, Stop, phases and errors behave the same. */
export function useGenerationRun({
  busyRef,
  setBusy,
  updateGenerationPhase,
  generateAbort,
  setMode,
  setAdvancedOpen,
  refreshStatus,
  activeRef,
  modeRef,
  refreshGallery,
  selectClip,
  setFallbackClip,
  setSelectedId,
  pendingTranscribeRelease,
  replayQueuedTtsPick,
}: Pick<
  AudioHostState,
  | "busyRef"
  | "setBusy"
  | "updateGenerationPhase"
  | "generateAbort"
  | "setMode"
  | "setAdvancedOpen"
  | "refreshStatus"
  | "activeRef"
  | "modeRef"
> &
  ResultGallery &
  Pick<
    AudioModelSlot,
    "pendingTranscribeRelease" | "replayQueuedTtsPick"
  >): RunGeneration {
  // Only unmount aborts: RootLayout keeps this page mounted so leaving the tab does not cancel synthesis.
  useEffect(() => () => generateAbort.current?.abort(), [generateAbort]);

  return useCallback(
    async (job) => {
      // Same sidecar gate as the TTS load path, claimed before the await: generating beside a dictation model OOMs.
      if (busyRef.current) return;
      busyRef.current = "generating";
      setBusy("generating");
      job.onStart?.();
      updateGenerationPhase("preparing");
      const release = () => {
        updateGenerationPhase(null);
        busyRef.current = null;
        setBusy(null);
      };
      const releaseInFlight = pendingTranscribeRelease.current;
      if (releaseInFlight && !(await releaseInFlight)) {
        release();
        setMode("transcribe");
        return;
      }
      if (job.ready && !job.ready()) {
        release();
        return;
      }
      const required = job.requiredOptions;
      const missing = required
        ? missingRequiredAudioOptions(required.specs, required.values)
        : [];
      if (required && missing.length > 0) {
        release();
        setAdvancedOpen(true);
        toast.error(
          `Set ${missing.map((spec) => audioOptionLabel(spec.name)).join(", ")} in Advanced before ${required.before}.`,
        );
        return;
      }
      const controller = new AbortController();
      generateAbort.current = controller;
      updateGenerationPhase(job.phase ?? "generating");
      try {
        await job.run({
          signal: controller.signal,
          finishing: () => updateGenerationPhase("finishing"),
          show: (result) =>
            showRunResult({
              ...result,
              refreshGallery,
              selectClip,
              setFallbackClip,
              setSelectedId,
            }),
        });
        if (job.refreshAfter?.includes("success")) await refreshStatus();
      } catch (error) {
        if (!controller.signal.aborted) {
          updateGenerationPhase("finishing");
          reportAudioFailure(error);
          const expired = job.expired?.(error) ?? null;
          const message =
            expired ?? (error instanceof Error ? error.message : job.failed);
          job.setError(message);
          // Expiry is already on the card.
          if (expired === null) toast.error(message);
          await refreshStatus();
        } else if (job.refreshAfter?.includes("stop")) {
          await refreshStatus();
        }
      } finally {
        generateAbort.current = null;
        job.onEnd?.();
        release();
        if (activeRef.current && modeRef.current === "speak")
          replayQueuedTtsPick();
      }
    },
    [
      busyRef,
      setBusy,
      updateGenerationPhase,
      generateAbort,
      setMode,
      setAdvancedOpen,
      refreshStatus,
      activeRef,
      modeRef,
      refreshGallery,
      selectClip,
      setFallbackClip,
      setSelectedId,
      pendingTranscribeRelease,
      replayQueuedTtsPick,
    ],
  );
}
