// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useRef, useState } from "react";
import {
  cancelSttDownload,
  fetchSttStatusLight,
  loadSttModel,
  startSttDownload,
  sttEngineStatusFor,
  SttModelNotDownloadedError,
  unloadSttModel,
} from "@/features/chat/adapters/studio-model-dictation-adapter";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import {
  trackSttDownload,
} from "@/features/settings/lib/stt-download-mirror";
import { usePersistedChoice } from "@/hooks/use-persisted-choice";
import { toast } from "@/lib/toast";
import type { AudioCppRuntimeStatus } from "../audio-cpp-catalog";
import {
  reconcileSttSelection,
  resolveSttResidency,
  type SttDownloadedArtifact,
  sttDownloadedArtifacts,
  sttEjectSucceeded,
  sttSelectionReady,
} from "../audio-page-policy";
import {
  type AudioSttEngine,
  sttEngineForRepoId,
  sttRepoIdForSidecarKey,
  sttSidecarKeyFor,
} from "../catalog";
import { isAudioSttEngine } from "../stt-artifacts";
import type { AudioHostState } from "./audio-host-state";
import { useSimpleMode } from "../stores/simple-mode";

/** Progress reads that may fail in a row before the download is given up for lost. */
const MISSED_READS = 5;

export function useSttSidecar({
  setBusy,
  activeRef,
  onFetchStopped,
}: Pick<AudioHostState, "setBusy" | "activeRef"> & {
  /** The download was stopped anywhere, so nothing waits for it. */
  onFetchStopped: React.RefObject<() => void>;
}) {
  const [lastSttRepo, setLastSttRepoChoice] = usePersistedChoice("unsloth:audio:last-stt-model", "");
  const [lastSttVariant, setLastSttVariant] = usePersistedChoice("unsloth:audio:last-stt-variant", "");
  const [lastSttEngine, setLastSttEngine] = usePersistedChoice("unsloth:audio:last-stt-engine", "");
  const [selectedSttRepo, setSelectedSttRepo] = useState<string | null>(null);
  const [sttLoadedModel, setSttLoadedModel] = useState<string | null>(null);
  const [sttLoadedEngine, setSttLoadedEngine] = useState<
    AudioSttEngine | null
  >(null);
  const [downloadedSttArtifacts, setDownloadedSttArtifacts] = useState<
    SttDownloadedArtifact[]
  >([]);
  const [sttFetch, setSttFetch] = useState<{
    repoId: string;
    since: number;
  } | null>(null);
  const sttFetching = useRef(false);
  const stopFetch = useRef<(() => void) | null>(null);
  const stopSttFetch = useCallback(() => stopFetch.current?.(), []);
  sttFetching.current = sttFetch !== null;
  const selectedSttRepoRef = useRef<string | null>(selectedSttRepo);
  selectedSttRepoRef.current = selectedSttRepo;
  const sttStatusRefreshGeneration = useRef(0);
  const audioCppRuntime = useRef<AudioCppRuntimeStatus | null>(null);
  const sttLoadGeneration = useRef(0);
  const sttGgufVariants = useRef(
    new Map<string, string>(
      lastSttRepo && lastSttVariant ? [[lastSttRepo.toLowerCase(), lastSttVariant]] : [],
    ),
  );
  // Keep the picked engine; the repo id alone can resolve to Transformers.
  const sttEngines = useRef(
    new Map<string, AudioSttEngine>(
      lastSttRepo && isAudioSttEngine(lastSttEngine)
        ? [[lastSttRepo.toLowerCase(), lastSttEngine]]
        : [],
    ),
  );
  const sttEngineFor = useCallback(
    (repo: string): AudioSttEngine =>
      sttEngines.current.get(repo.toLowerCase()) ?? sttEngineForRepoId(repo),
    [],
  );
  const setLastSttRepo = useCallback(
    (repo: string) => {
      setLastSttRepoChoice(repo);
      setLastSttVariant(sttGgufVariants.current.get(repo.toLowerCase()) ?? "");
      setLastSttEngine(sttEngines.current.get(repo.toLowerCase()) ?? "");
      useSimpleMode.getState().setPick("transcribe", null);
    },
    [setLastSttRepoChoice, setLastSttVariant, setLastSttEngine],
  );
  const sttLoadingGeneration = useRef<number | null>(null);
  // Residency is not ownership: other surfaces can swap the sidecar.
  const sttLoadedByThisPage = useRef<string | null>(null);
  const sttLoadAbort = useRef<AbortController | null>(null);
  const deferredSttLoad = useRef<{
    repoId: string;
    sidecarKey: string;
    engine: AudioSttEngine;
  } | null>(null);

  const refreshSttStatus = useCallback(async () => {
    const generation = ++sttStatusRefreshGeneration.current;
    try {
      const selectedRepo = selectedSttRepoRef.current;
      const selectedKey = selectedRepo ? sttSidecarKeyFor(selectedRepo) : null;
      const selectedEngine = selectedRepo ? sttEngineFor(selectedRepo) : null;
      const stt = await fetchSttStatusLight(
        selectedEngine === "transformers"
          ? (selectedKey ?? undefined)
          : undefined,
      );
      if (generation !== sttStatusRefreshGeneration.current) return;
      audioCppRuntime.current = stt.audio_cpp_runtime ?? null;
      const nextDownloadedArtifacts = sttDownloadedArtifacts(
        stt,
        sttRepoIdForSidecarKey,
      );
      setDownloadedSttArtifacts((current) =>
        current.length === nextDownloadedArtifacts.length &&
        current.every(
          (artifact, index) =>
            artifact.repoId === nextDownloadedArtifacts[index].repoId &&
            artifact.sidecarKey === nextDownloadedArtifacts[index].sidecarKey &&
            artifact.engine === nextDownloadedArtifacts[index].engine,
        )
          ? current
          : nextDownloadedArtifacts,
      );
      const selectedBlock = selectedKey
        ? (sttEngineStatusFor(stt, selectedKey, selectedEngine ?? undefined) ??
          (selectedEngine === "transformers" ? stt : undefined))
        : undefined;
      const preservePending = Boolean(
        selectedBlock?.loading ||
          sttLoadingGeneration.current !== null ||
          deferredSttLoad.current !== null,
      );
      const residency = resolveSttResidency(
        stt,
        selectedEngine,
        preservePending,
      );
      const loadedModel = residency?.model ?? null;
      setSttLoadedModel(loadedModel);
      setSttLoadedEngine(residency?.engine ?? null);
      const reconciled = reconcileSttSelection({
        selectedRepo,
        loadedModel,
        loadedEngine: residency?.engine,
        preservePending,
        sidecarKeyFor: sttSidecarKeyFor,
        repoIdForSidecarKey: sttRepoIdForSidecarKey,
        engineForRepo: sttEngineFor,
      });
      // A pick made during this read, or still on its way, owns the selection.
      if (
        selectedSttRepoRef.current !== selectedRepo ||
        (selectedRepo !== null &&
          useSimpleMode.getState().picks.transcribe?.id === selectedRepo)
      )
        return;
      if (reconciled && residency) {
        sttEngines.current.set(reconciled.toLowerCase(), residency.engine);
      }
      selectedSttRepoRef.current = reconciled;
      setSelectedSttRepo(reconciled);
    } catch {
      if (generation !== sttStatusRefreshGeneration.current) return;
      setSttLoadedModel(null);
      setSttLoadedEngine(null);
    }
  }, [sttEngineFor]);

  const sttSelected = selectedSttRepo !== null;
  const sttReady = sttSelectionReady(
    selectedSttRepo,
    sttLoadedModel,
    sttSidecarKeyFor,
    selectedSttRepo ? sttEngineFor(selectedSttRepo) : null,
    sttLoadedEngine,
    sttRepoIdForSidecarKey,
  );

  const forgetSttSelection = useCallback(() => {
    const picked = useSimpleMode.getState().picks.transcribe?.id ?? null;
    deferredSttLoad.current = null;
    selectedSttRepoRef.current = picked;
    sttLoadGeneration.current += 1;
    sttLoadedByThisPage.current = null;
    setSelectedSttRepo(picked);
  }, []);

  const releaseTranscribeSelection = useCallback(async () => {
    const selected = selectedSttRepoRef.current;
    const claim = sttLoadedByThisPage.current;
    const owned =
      sttReady &&
      selected !== null &&
      claim !== null &&
      claim === sttLoadedModel;
    if (!owned) {
      forgetSttSelection();
      return;
    }
    // Forget only after release, else a failed unload leaves the model in VRAM with no Eject.
    await unloadSttModel(sttEngineFor(selected), claim);
    forgetSttSelection();
    await refreshSttStatus();
  }, [forgetSttSelection, refreshSttStatus, sttEngineFor, sttReady, sttLoadedModel]);

  /** Explicit Eject releases the resident model, whoever loaded it; the backend guard keeps a newer one. */
  const ejectTranscribeModel = useCallback(async (): Promise<
    "unloaded" | "kept" | "none"
  > => {
    if (!sttLoadedModel) {
      forgetSttSelection();
      await refreshSttStatus();
      return "none";
    }
    const { released } = await unloadSttModel(
      sttLoadedEngine ?? undefined,
      sttLoadedModel,
    );
    forgetSttSelection();
    await refreshSttStatus();
    return sttEjectSucceeded(released) ? "unloaded" : "kept";
  }, [forgetSttSelection, refreshSttStatus, sttLoadedEngine, sttLoadedModel]);

  const readSttResidency = useCallback(async (engine: AudioSttEngine) => {
    const stt = await fetchSttStatusLight();
    return resolveSttResidency(stt, engine, false);
  }, []);

  const ensureRef = useRef<
    (repoId: string, sidecarKey: string, engine: AudioSttEngine) => Promise<unknown>
  >(async () => undefined);
  const ensureSttLoaded = useCallback(
    async (
      repoId: string,
      sidecarKey: string,
      engine: AudioSttEngine,
    ) => {
      const generation = ++sttLoadGeneration.current;
      const controller = new AbortController();
      sttLoadingGeneration.current = generation;
      sttLoadAbort.current = controller;
      const isCurrent = () =>
        generation === sttLoadGeneration.current &&
        activeRef.current &&
        selectedSttRepoRef.current === repoId;

      setBusy("loading");
      // Claim ownership only once resident, or a cancelled download could unload another surface's model.
      useSimpleMode.setState({ failed: null });
      const ggufVariant =
        engine === "audiocpp"
          ? (sttGgufVariants.current.get(repoId.toLowerCase()) ?? null)
          : null;
      const { setPick } = useSimpleMode.getState();
      setPick("transcribe", { id: repoId, file: ggufVariant });
      let fetching = false;
      const stillPicked = () =>
        useSimpleMode.getState().picks.transcribe?.id === repoId;
      selectedSttRepoRef.current = repoId;
      setSelectedSttRepo(repoId);
      try {
        try {
          await loadSttModel(
            sidecarKey,
            engine,
            controller.signal,
            undefined,
            ggufVariant,
          );
          sttLoadedByThisPage.current = sidecarKey;
        } catch (error) {
          if (!(error instanceof SttModelNotDownloadedError)) throw error;
          if (!isCurrent()) return;
          const download = await startSttDownload(
            sidecarKey,
            hfApiToken(getHfToken()),
            engine,
            ggufVariant,
          );
          trackSttDownload(sidecarKey, {
            warmSelectedVoiceModelOnComplete: false,
            engine,
            repoId,
            ggufVariant,
            downloadId: download.download_id,
          });
          stopFetch.current = () =>
            void cancelSttDownload(
              sidecarKey,
              engine,
              ggufVariant,
              download.download_id,
            ).catch(() => toast.error("Could not stop the download."));
          fetching = true;
          setSttFetch({ repoId, since: Date.now() });
          setBusy(null);
          let missed = 0;
          // Re-check ownership around every await: an old pick could replace a newer one.
          for (;;) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            const stt = await fetchSttStatusLight(
              engine === "transformers" ? sidecarKey : undefined,
            ).catch((error) => {
              if (++missed > MISSED_READS) throw error;
              return null;
            });
            if (!stt) continue;
            missed = 0;
            const block = sttEngineStatusFor(stt, sidecarKey, engine);
            const download = block?.download;
            // Never load a partial checkpoint.
            if (download?.cancelled) {
              // The next one is refused until this one has let go.
              if (download.downloading) continue;
              if (stillPicked()) {
                setPick("transcribe", null);
                onFetchStopped.current();
              }
              return;
            }
            if (download?.error) throw new Error(download.error);
            if (!download?.downloading) break;
          }
          fetching = false;
          if (!isCurrent()) {
            // Still on its way until the list has it, or one that is here takes its place.
            await refreshSttStatus();
            return;
          }
          setSttFetch(null);
          setBusy("loading");
          await loadSttModel(
            sidecarKey,
            engine,
            controller.signal,
            undefined,
            ggufVariant,
          );
          sttLoadedByThisPage.current = sidecarKey;
        }
        if (isCurrent()) {
          setLastSttRepo(repoId);
          return true;
        }
        return false;
      } catch (error) {
        const message = error instanceof Error ? error.message : "Transcription model failed.";
        // Left for another tool it is said on the way back.
        if (stillPicked() && (fetching || !controller.signal.aborted)) {
          setPick("transcribe", null);
          useSimpleMode.setState({
            failed: {
              tool: "transcribe",
              id: repoId,
              reason: message,
              retry: () => ensureRef.current(repoId, sidecarKey, engine),
              action: null,
            },
          });
        }
      } finally {
        if (generation === sttLoadGeneration.current || !isCurrent())
          setSttFetch((now) => (now?.repoId === repoId ? null : now));
        if (sttLoadingGeneration.current === generation) {
          sttLoadingGeneration.current = null;
          await refreshSttStatus();
          if (
            generation === sttLoadGeneration.current &&
            sttLoadingGeneration.current === null
          ) {
            setBusy(null);
          }
        } else if (!stillPicked()) void refreshSttStatus();
        if (sttLoadAbort.current === controller) sttLoadAbort.current = null;
      }
    },
    [refreshSttStatus, setLastSttRepo],
  );
  ensureRef.current = ensureSttLoaded;

  return {
    lastSttRepo,
    selectedSttRepo,
    setSelectedSttRepo,
    sttLoadedModel,
    sttLoadedEngine,
    downloadedSttArtifacts,
    selectedSttRepoRef,
    sttStatusRefreshGeneration,
    audioCppRuntime,
    sttLoadGeneration,
    sttGgufVariants,
    sttEngines,
    sttEngineFor,
    setLastSttRepo,
    sttLoadingGeneration,
    sttLoadedByThisPage,
    sttLoadAbort,
    deferredSttLoad,
    refreshSttStatus,
    sttSelected,
    sttReady,
    releaseTranscribeSelection,
    ejectTranscribeModel,
    readSttResidency,
    ensureSttLoaded,
    sttFetch,
    sttFetching,
    stopSttFetch,
  };
}

export type SttSidecar = ReturnType<typeof useSttSidecar>;
