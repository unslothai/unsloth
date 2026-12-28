// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import { AUTH_SESSION_ENDING_EVENT } from "@/features/auth";
import { useVoiceSettingsStore } from "@/features/settings";
import { isTauri } from "@/lib/api-base";
import { copyToClipboard, copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { AudioApiError } from "../api";
import { type AudioSourceSelection, sourceRefOf } from "../audio-run-request";
import { useAudioTranscribeStore } from "../stores/audio-transcribe-store";
import { sttSameModel } from "../audio-page-policy";
import { sttRepoIdForSidecarKey, sttSidecarKeyFor } from "../catalog";
import {
  getTranscript,
  renameTranscriptSpeakers,
  saveTranscriptContent,
  transcribeSourceWithProgress,
} from "../transcribe-api";
import { downloadTranscript } from "../transcript-download";
import {
  type TranscriptExportFormat,
  needsSavedTimings,
  toTxt,
  transcriptExportFromRecord,
} from "../transcript-export";
import {
  readTranscriptDraft,
  transcriptDraftKey,
  writeTranscriptDraft,
} from "../transcript-draft";
import {
  EMPTY_TRANSCRIPT_DETAILS,
  type TranscriptDetails,
  detailsFrom,
} from "../transcript-model";
import type {
  TranscriptProgress,
  TranscriptRecord,
} from "../transcript-stream";
import {
  type Spoken,
  type TranscriptContent,
  fixWord as withWordFixed,
} from "../transcript/spoken-words";
import { transcriptTitle } from "../transcript/transcript-document";
import { useLiveTranscript } from "../transcript/use-live-transcript";
import type { AudioHostState } from "./audio-host-state";
import type { SttSidecar } from "./use-stt-sidecar";

function withName(
  names: Record<string, string>,
  id: string,
  name: string | undefined,
): Record<string, string> {
  const next = { ...names };
  if (name) next[id] = name;
  else delete next[id];
  return next;
}

export interface TranscribeRunOptions {
  language: string;
  timestamps: boolean;
  speakers: boolean;
  speakerAccent?: string;
  takesWords?: boolean;
  translate?: boolean;
  connection?: { providerId: string; modelId: string } | null;
  held?: boolean;
}

const wordsToHear = () =>
  useAudioTranscribeStore.getState().vocabulary.replace(/\s+/g, " ").trim();

function toastFailure(what: string, error: unknown) {
  toast.error(
    error instanceof Error && error.message
      ? `${what}: ${error.message}`
      : `${what}.`,
  );
}

export function useTranscription({
  activeRef,
  busyRef,
  setBusy,
  lastSttRepo,
  selectedSttRepoRef,
  setSelectedSttRepo,
  sttLoadedModel,
  sttLoadedEngine,
  ensureSttLoaded,
  setLastSttRepo,
  refreshSttStatus,
  sttEngineFor,
  readSttResidency,
  sttLoadGeneration,
}: Pick<AudioHostState, "activeRef" | "busyRef" | "setBusy"> &
  Pick<
    SttSidecar,
    | "lastSttRepo"
    | "selectedSttRepoRef"
    | "setSelectedSttRepo"
    | "sttLoadedModel"
    | "sttLoadedEngine"
    | "ensureSttLoaded"
    | "setLastSttRepo"
    | "refreshSttStatus"
    | "sttEngineFor"
    | "readSttResidency"
    | "sttLoadGeneration"
  >) {
  const [draftKey] = useState(transcriptDraftKey);
  const [recoveredTranscript] = useState(() => readTranscriptDraft(draftKey));
  const [transcript, setTranscript] = useState(recoveredTranscript?.text ?? "");
  const [transcribedName, setTranscribedName] = useState<string | null>(recoveredTranscript?.title ?? null);
  const [transcriptModel, setTranscriptModel] = useState(recoveredTranscript?.model ?? "");
  const [transcriptDetails, setTranscriptDetails] = useState<TranscriptDetails>(
    () => recoveredTranscript?.details ?? EMPTY_TRANSCRIPT_DETAILS,
  );
  const [speakerNames, setSpeakerNames] = useState<Record<string, string>>(
    () => recoveredTranscript?.speakerNames ?? {},
  );
  const [transcriptRecord, setTranscriptRecord] = useState<TranscriptRecord | null>(null);
  const [transcriptExported, setTranscriptExported] = useState(false);
  const transcriptVersion = useRef(0);
  const [transcriptionStartedAt, setTranscriptionStartedAt] = useState<number | null>(null);
  const [transcriptionFinishedAt, setTranscriptionFinishedAt] = useState<number | null>(null);
  const [transcriptionStopping, setTranscriptionStopping] = useState(false);
  const [transcriptionProgress, setTranscriptionProgress] = useState<TranscriptProgress | null>(null);
  const [transcriptError, setTranscriptError] = useState<string | null>(null);
  const transcriptionAbort = useRef<AbortController | null>(null);
  const [undoable, setUndoable] = useState<TranscriptContent[]>([]);
  const saving = useRef<Promise<void>>(Promise.resolve());
  /** What the server holds while changes are on their way to it, and the newest of them. */
  const held = useRef<TranscriptContent | null>(null);
  const newest = useRef<TranscriptContent | null>(null);
  const writtenDown = useRef<string | null>(null);

  const clearTranscript = useCallback(() => {
    setUndoable([]);
    held.current = null;
    transcriptVersion.current += 1;
    setTranscript("");
    setTranscribedName(null);
    setTranscriptError(null);
    setTranscriptModel("");
    setTranscriptRecord(null);
    setTranscriptExported(false);
    setTranscriptDetails(EMPTY_TRANSCRIPT_DETAILS);
    setSpeakerNames({});
  }, []);

  /** A clip sent here by another tool takes the page, unless words nobody saved are on it. */
  const takeSource = useCallback(
    (source: AudioSourceSelection) => {
      if (!transcript || transcriptRecord !== null || transcriptExported) {
        clearTranscript();
        setTranscriptionStartedAt(null);
      }
      useAudioTranscribeStore.setState({ source });
    },
    [transcript, transcriptRecord, transcriptExported, clearTranscript],
  );

  const confirmTranscriptReplacement = useCallback(() => {
    if (busyRef.current !== null && busyRef.current !== "generating") return false;
    return (
      !transcript ||
      transcriptRecord !== null ||
      transcriptExported ||
      window.confirm(
        "This transcript could not be saved. Download it before continuing, or continue and discard it?",
      )
    );
  }, [transcript, transcriptRecord, transcriptExported]);

  useEffect(() => {
    const unsaved = Boolean(
      transcript && transcriptRecord === null && !transcriptExported,
    );
    if (!writeTranscriptDraft(
      draftKey,
      unsaved ? {
        text: transcript,
        title: transcribedName ?? "Transcript",
        model: transcriptModel,
        details: transcriptDetails,
        speakerNames,
      } : null,
    )) {
      toast.error("Could not update transcript recovery. Download unsaved text before leaving.");
    }
    if (isTauri) {
      void import("@tauri-apps/api/core")
        .then(({ invoke }) =>
          invoke("set_renderer_activity", {
            kind: "unsaved_transcript",
            active: unsaved,
          }),
        )
        .catch(() =>
          toast.error("Could not update transcript close protection."),
        );
    }
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    const confirmLogout = (event: Event) => {
      if (
        !window.confirm(
          "This transcript could not be saved. Download it before logging out, or log out and discard it?",
        )
      ) {
        event.preventDefault();
      } else if (!writeTranscriptDraft(draftKey, null)) {
        event.preventDefault();
        toast.error("Could not discard the transcript recovery copy. Try again.");
      }
    };
    window.addEventListener("beforeunload", warn);
    window.addEventListener(AUTH_SESSION_ENDING_EVENT, confirmLogout);
    return () => {
      window.removeEventListener("beforeunload", warn);
      window.removeEventListener(AUTH_SESSION_ENDING_EVENT, confirmLogout);
    };
  }, [draftKey, transcript, transcribedName, transcriptModel, transcriptRecord, transcriptExported, transcriptDetails, speakerNames]);

  const prepareTranscriptionModel = useCallback(async () => {
    const repo = selectedSttRepoRef.current ?? lastSttRepo;
    if (!repo) {
      toast.info("Pick a speech-to-text model first.");
      return null;
    }
    selectedSttRepoRef.current = repo;
    setSelectedSttRepo(repo);
    const model = sttSidecarKeyFor(repo);
    const engine = sttEngineFor(repo);
    // An Eject or another pick during the read below bumps this.
    const generation = sttLoadGeneration.current;
    // Page state lags an idle unload; transcribing against it skipped the load and hit a 409.
    const resident = await readSttResidency(engine).catch(() =>
      sttLoadedModel && sttLoadedEngine
        ? { model: sttLoadedModel, engine: sttLoadedEngine }
        : null,
    );
    // An Eject, pick or page leave during the status read wins; a refresh clearing the selection does not.
    if (sttLoadGeneration.current !== generation || !activeRef.current) return null;
    const current = selectedSttRepoRef.current;
    if (current !== null && current !== repo) return null;
    if (current === null) {
      selectedSttRepoRef.current = repo;
      setSelectedSttRepo(repo);
    }
    if (
      !resident ||
      resident.engine !== engine ||
      !sttSameModel(
        repo,
        resident.model,
        sttSidecarKeyFor,
        engine,
        sttRepoIdForSidecarKey,
      )
    ) {
      if (!(await ensureSttLoaded(repo, model, engine))) return null;
    }
    setLastSttRepo(repo);
    return { model, engine };
  }, [
    lastSttRepo,
    sttLoadedModel,
    sttLoadedEngine,
    sttEngineFor,
    readSttResidency,
    ensureSttLoaded,
    setLastSttRepo,
  ]);

  const runTranscription = useCallback(
    async (
      source: AudioSourceSelection,
      { connection, held, takesWords, ...options }: TranscribeRunOptions,
      onSourceExpired?: () => void,
      confirmedVersion?: number,
    ): Promise<boolean | null> => {
      if (
        transcriptionAbort.current ||
        (busyRef.current !== null && !held) ||
        (confirmedVersion !== transcriptVersion.current &&
          !confirmTranscriptReplacement())
      ) return false;
      let started = false;
      const controller = new AbortController();
      transcriptionAbort.current = controller;
      try {
        const target = connection
          ? { model: connection.modelId, engine: "" }
          : await prepareTranscriptionModel();
        if (!target || controller.signal.aborted || !activeRef.current) return false;
        setBusy("transcribing");
        clearTranscript();
        setTranscribedName(source.name);
        setTranscriptModel(target.model);
        started = true;
        setTranscriptionStartedAt(Date.now());
        setTranscriptionFinishedAt(null);
        setTranscriptionStopping(false);
        setTranscriptionProgress(null);
        const result = await transcribeSourceWithProgress(
          sourceRefOf(source),
          source.name,
          {
            ...target,
            device: connection ? "" : useVoiceSettingsStore.getState().sttDevice,
            providerId: connection?.providerId,
            ...options,
            vocabulary: takesWords ? wordsToHear() : "",
            signal: controller.signal,
          },
          (progress) => {
            if (!controller.signal.aborted) setTranscriptionProgress(progress);
          },
        );
        if (controller.signal.aborted) return null;
        setTranscript(result.text);
        setTranscriptModel(result.model);
        setTranscriptRecord(result.record);
        if (result.record && !options.translate) writtenDown.current = source.id;
        // The server keeps a saved transcript's recording for as long as the transcript.
        const waiting = useAudioTranscribeStore.getState().source;
        if (result.record && waiting?.id === source.id)
          useAudioTranscribeStore.setState({ source: { ...waiting, expiresAt: null } });
        setTranscriptDetails(detailsFrom(result));
        if (result.text && !result.record)
          toast.error(
            "Transcript could not be saved. Download a copy to keep it.",
          );
        return Boolean(result.text);
      } catch (error) {
        if (controller.signal.aborted) {
          clearTranscript();
          return null;
        }
        if (
          error instanceof AudioApiError &&
          error.status === 404 &&
          source.kind === "input"
        ) {
          clearTranscript();
          onSourceExpired?.();
          return false;
        }
        const message =
          error instanceof Error ? error.message : "Transcription failed.";
        setTranscriptError(message);
        const seen = activeRef.current && !options.translate;
        if (!seen) toast.error(message);
        return false;
      } finally {
        if (transcriptionAbort.current === controller) {
          transcriptionAbort.current = null;
          if (started) setTranscriptionFinishedAt(Date.now());
          setBusy(null);
          if (activeRef.current) void refreshSttStatus();
        }
      }
    },
    [
      clearTranscript,
      confirmTranscriptReplacement,
      prepareTranscriptionModel,
      refreshSttStatus,
    ],
  );

  useEffect(() => () => transcriptionAbort.current?.abort(), []);

  const selectRecord = useCallback((record: TranscriptRecord) => {
    const version = ++transcriptVersion.current;
    setUndoable([]);
    held.current = null;
    setTranscript(record.text);
    setTranscribedName(record.title);
    setTranscriptModel(record.model);
    setTranscriptRecord(record);
    setTranscriptError(null);
    setTranscriptExported(false);
    setTranscriptionStartedAt(null);
    setTranscriptDetails(detailsFrom(record));
    setSpeakerNames(record.speaker_names ?? {});
    if (!(record.segment_count || record.has_words)) return;
    getTranscript(record.id)
      .then((full) => {
        if (transcriptVersion.current !== version) return;
        setTranscriptDetails(detailsFrom(full));
        setSpeakerNames(full.speaker_names ?? {});
      })
      .catch((error: unknown) => {
        if (transcriptVersion.current === version)
          toastFailure("Could not load this transcript's timing", error);
      });
  }, []);

  // A listed row has no times yet: saving it would lose them.
  const timesPending = Boolean(
    transcriptRecord &&
      (transcriptRecord.segment_count || transcriptRecord.has_words) &&
      !transcriptDetails.segments.length &&
      !transcriptDetails.words.length,
  );

  const writeContent = useCallback(
    (next: TranscriptContent, before: TranscriptContent) => {
      const show = (content: TranscriptContent) => {
        setTranscript(content.text);
        setTranscriptDetails((details) => ({
          ...details,
          segments: content.segments,
          words: content.words,
        }));
      };
      show(next);
      setTranscriptExported(false);
      if (!transcriptRecord) return;
      const version = transcriptVersion.current;
      const { id } = transcriptRecord;
      held.current ??= before;
      newest.current = next;
      saving.current = saving.current.then(() =>
        saveTranscriptContent(id, next).then(
          (row) => {
            if (transcriptVersion.current !== version) return;
            held.current = newest.current === next ? null : next;
            setTranscriptRecord(row);
          },
          (error: unknown) => {
            toastFailure("Could not save the change", error);
            // A later change carries this one, and its own save decides.
            if (transcriptVersion.current !== version || newest.current !== next) return;
            const kept = held.current ?? before;
            held.current = null;
            show(kept);
            setUndoable((stack) => {
              const at = stack.map(({ text }) => text).lastIndexOf(kept.text);
              return at < 0 ? stack : stack.slice(0, at);
            });
          },
        ),
      );
    },
    [transcriptRecord],
  );

  const fixWord = useCallback(
    (spoken: Spoken, index: number, typed: string) => {
      const before: TranscriptContent = {
        text: transcript,
        segments: transcriptDetails.segments,
        words: transcriptDetails.words,
      };
      const next = withWordFixed(before, spoken, index, typed);
      if (timesPending || next === before) return;
      setUndoable((stack) => [...stack.slice(-49), before]);
      writeContent(next, before);
    },
    [transcript, transcriptDetails, timesPending, writeContent],
  );

  const undoFix = useCallback(() => {
    const last = undoable[undoable.length - 1];
    if (!last) return;
    setUndoable((stack) => stack.slice(0, -1));
    writeContent(last, {
      text: transcript,
      segments: transcriptDetails.segments,
      words: transcriptDetails.words,
    });
  }, [undoable, transcript, transcriptDetails, writeContent]);

  const translateTranscript = useCallback(
    async (options: Pick<TranscribeRunOptions, "language" | "timestamps">) => {
      const { source, duration } = transcriptDetails;
      if (!source) return;
      const before = transcriptRecord;
      const done = await runTranscription(
        {
          ...source,
          name: `${transcriptTitle(transcribedName ?? source.name)} in English`,
          durationS: duration,
        },
        { ...options, speakers: false, translate: true },
        () => toast.error("The recording for this transcript is gone, so it can't be translated."),
      );
      if (!done && before) selectRecord(before);
    },
    [transcriptDetails, transcriptRecord, transcribedName, runTranscription, selectRecord],
  );

  const [heardLive, setHeardLive] = useState("");
  const liveRun = useRef<{ options: TranscribeRunOptions; model: string } | null>(null);
  const live = useLiveTranscript({
    activeRef,
    prepare: useCallback(async () => {
      const target = await prepareTranscriptionModel();
      if (liveRun.current) {
        if (target) liveRun.current.model = target.model;
        setBusy("transcribing");
      }
      return target;
    }, [prepareTranscriptionModel, setBusy]),
    onOver: () => {
      liveRun.current = null;
      if (busyRef.current === "transcribing") setBusy(null);
    },
    onRecorded: (source, heard, name) => {
      const run = liveRun.current;
      liveRun.current = null;
      const keepHeard = () => {
        if (!heard) return;
        clearTranscript();
        setTranscript(heard);
        setTranscribedName(name);
        setTranscriptModel(run?.model ?? "");
        setTranscriptDetails(detailsFrom({ source, duration: source?.durationS }));
      };
      if (source) useAudioTranscribeStore.setState({ source });
      if (!run) return;
      if (!source) {
        setBusy(null);
        keepHeard();
        return;
      }
      setHeardLive(heard);
      void runTranscription(
        source,
        { ...run.options, held: true },
        undefined,
        transcriptVersion.current,
      ).then((done) => {
        setHeardLive("");
        if (done) return;
        keepHeard();
        if (heard && done === false)
          toast.error("Could not write down the whole recording. These are the words heard live.", {
            description: "Close them to try the recording again.",
          });
      });
    },
  });
  const { start: startLive } = live;

  const listenLive = useCallback(
    (options: TranscribeRunOptions) => {
      if (
        transcriptionAbort.current ||
        busyRef.current !== null ||
        !confirmTranscriptReplacement()
      )
        return;
      clearTranscript();
      setTranscriptionStartedAt(null);
      liveRun.current = { options, model: options.connection?.modelId ?? "" };
      if (options.connection) setBusy("transcribing");
      void startLive({
        words: true,
        language: options.language,
        vocabulary: options.takesWords ? wordsToHear() : "",
        connection: options.connection ?? null,
      });
    },
    [confirmTranscriptReplacement, clearTranscript, startLive, setBusy],
  );

  const record = useCallback(() => {
    if (!confirmTranscriptReplacement()) return;
    clearTranscript();
    setTranscriptionStartedAt(null);
    void startLive({ words: false, language: "", vocabulary: "", connection: null });
  }, [confirmTranscriptReplacement, clearTranscript, startLive]);

  const renameSpeaker = useCallback(
    (id: string, name: string) => {
      const previous = speakerNames[id];
      setSpeakerNames((current) => withName(current, id, name));
      if (!transcriptRecord) return;
      const version = transcriptVersion.current;
      renameTranscriptSpeakers(transcriptRecord.id, {
        [id]: name || null,
      }).catch((error: unknown) => {
        // Only this speaker, unless renamed since: a whole-map rollback erased saved renames.
        if (transcriptVersion.current !== version) return;
        setSpeakerNames((current) =>
          (current[id] ?? "") === name ? withName(current, id, previous) : current,
        );
        toastFailure("Could not rename the speaker", error);
      });
    },
    [speakerNames, transcriptRecord],
  );

  const timesAway =
    transcriptRecord !== null &&
    !transcriptDetails.segments.length &&
    needsSavedTimings("txt", transcriptRecord);
  const readTranscript = useCallback(
    async () =>
      timesAway && transcriptRecord
        ? toTxt(transcriptExportFromRecord(await getTranscript(transcriptRecord.id)))
        : toTxt({
            title: transcribedName ?? "transcript",
            text: transcript,
            model: transcriptModel,
            details: transcriptDetails,
            names: speakerNames,
          }),
    [timesAway, speakerNames, transcript, transcriptDetails, transcriptModel, transcriptRecord, transcribedName],
  );
  const handleCopyTranscript = useCallback(async () => {
    const ok = timesAway
      ? await copyToClipboardFrom(readTranscript)
      : await copyToClipboard(await readTranscript());
    if (ok) toast.success("Transcript copied");
    else toast.error("Could not copy the transcript.");
  }, [timesAway, readTranscript]);

  const handleDownloadTranscript = useCallback(
    async (format: TranscriptExportFormat) => {
      const version = transcriptVersion.current;
      let details = transcriptDetails;
      let names = speakerNames;
      if (
        transcriptRecord &&
        !details.segments.length &&
        !details.words.length &&
        needsSavedTimings(format, transcriptRecord)
      ) {
        try {
          // A listed row can predate a rename; nothing is renamed here before timings load.
          const full = await getTranscript(transcriptRecord.id);
          details = detailsFrom(full);
          names = full.speaker_names ?? {};
        } catch (error) {
          toastFailure("Could not load this transcript's timing", error);
          return;
        }
      }
      if (
        (await downloadTranscript(format, {
          title: transcribedName ?? "transcript",
          text: transcript,
          model: transcriptModel,
          details,
          names,
        })) &&
        transcriptVersion.current === version
      )
        setTranscriptExported(true);
    },
    [transcript, transcribedName, transcriptModel, transcriptDetails, transcriptRecord, speakerNames],
  );

  return {
    transcript,
    setTranscript,
    transcribedName,
    setTranscribedName,
    transcriptModel,
    setTranscriptModel,
    transcriptRecord,
    setTranscriptRecord,
    transcriptExported,
    setTranscriptExported,
    transcriptVersion,
    transcriptionStartedAt,
    setTranscriptionStartedAt,
    transcriptionFinishedAt,
    transcriptionStopping,
    setTranscriptionStopping,
    transcriptionProgress,
    transcriptError,
    setTranscriptError,
    transcriptDetails,
    speakerNames,
    transcriptionAbort,
    clearTranscript,
    confirmTranscriptReplacement,
    readTranscript,
    runTranscription,
    selectRecord,
    renameSpeaker,
    fixWord,
    undoFix,
    canUndoFix: undoable.length > 0,
    canFixWords: !timesPending,
    translateTranscript,
    writtenDown,
    takeSource,
    live,
    heardLive,
    listenLive,
    record,
    handleCopyTranscript,
    handleDownloadTranscript,
  };
}

export type Transcription = ReturnType<typeof useTranscription>;
