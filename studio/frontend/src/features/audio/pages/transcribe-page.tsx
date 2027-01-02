// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  nativeAttachmentIntentToFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
} from "@/features/native-intents";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { ClosedCaptionIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type DragEvent,
  type ReactNode,
  type Ref,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import type { AudioGalleryClip } from "../api";
import {
  AUDIO_ACCEPT,
  type AudioSourceInputHandle,
} from "../simple/source-context";
import type { AudioHostState } from "../hooks/audio-host-state";
import { type AudioSourceStatus, sourceLost } from "../hooks/audio-source-state";
import { recordingSupported, useAudioSource } from "../hooks/use-audio-source";
import type { Transcription } from "../hooks/use-transcription";
import { STARTERS } from "../records/starter-models";
import { useAudioTranscribeStore } from "../stores/audio-transcribe-store";
import { AUDIO_CPP_REPO, audioCppModelFor } from "../audio-cpp-catalog";
import { useTranscribeCapabilities } from "../hooks/use-transcribe-capabilities";
import {
  SPEAKERS_MODEL_NAME,
  type TranscribeSwitches,
  transcribeSwitches,
} from "../transcribe-capabilities";
import { transcribeLanguageFor, transcribeLanguagesFor } from "../transcribe-languages";
import { TranscriptGallery, type TranscriptSendHandlers } from "../transcript-gallery";
import { transcriptProgressPercent } from "../transcript-stream";
import { chatAboutTranscript } from "../transcript/chat-about-transcript";
import { TranscribeOptions } from "../transcript/transcribe-options";
import { isEnglish, transcriptTitle } from "../transcript/transcript-document";
import { UnsentRecordings } from "../transcript/unsent-recordings";
import { stopSourceSound } from "../transcript/use-source-sound";
import { Box, type BoxFrame } from "../simple/box";
import { PanelGroup } from "@/features/create";
import { InSettings } from "../components/settings-slot";
import { VERBS } from "../simple/tools";
import { bringIntoView } from "../simple/clip-details";
import { SOFT } from "../simple/look";
import { AddHere, Adding, Chosen, PickSound } from "../simple/source-box";
import { AddButton, RecordButton } from "../simple/row-buttons";
import { BARE } from "../simple/tool-boxes";
import { TranscribeListening } from "../simple/transcribe";
import { TranscriptDetails } from "../simple/transcript-details";
import type { GenerateBlocker } from "../generate-blocker";

const SOURCE_CARD = "transcribe-source";
const SPEAKERS_MODEL = `${AUDIO_CPP_REPO}/${SPEAKERS_MODEL_NAME}-GGUF`;
const NOT_AUDIO = "This is not an audio file. Pick a WAV, MP3, FLAC, OGG or M4A file.";
const AUDIO_FILE = /\.(wav|mp3|flac|ogg|oga|opus|m4a|aac|webm|mp4)$/i;
const SHOWN_WORDS = 70;

type Stage =
  | "start"
  | "ready"
  | "uploading"
  | "recording"
  | "live"
  | "closing"
  | "working"
  | "nothing"
  | "error";

function RunningWords({ text, quiet }: { text: string; quiet: string }) {
  const words = text.split(/\s+/).filter(Boolean);
  const from = Math.max(0, words.length - SHOWN_WORDS);
  return (
    <p className="transcript-heard text-pretty font-heading text-[clamp(1.25rem,1.9vw,1.7rem)] font-medium leading-[1.38] tracking-[-0.014em]">
      {words.length === 0 ? (
        <span className="text-muted-foreground">{quiet}</span>
      ) : (
        words.slice(from).map((word, i) => <span key={from + i}>{word} </span>)
      )}
    </p>
  );
}

export interface TranscribePageProps {
  transcription: Transcription;
  busy: AudioHostState["busy"];
  active: boolean;
  historyClips: readonly AudioGalleryClip[];
  sourceHandle: Ref<AudioSourceInputHandle>;
  onSourceStatusChange: (status: AudioSourceStatus) => void;
  switches: TranscribeSwitches;
  languages: readonly { code: string; name: string }[];
  repo: string | null;
  connection: { providerId: string; modelId: string } | null;
  modelName: string;
  onPickModel: (repo: string) => void;
  blocker: GenerateBlocker | null;
  shortcutLabel: string;
  sendHandlersFor: TranscriptSendHandlers;
  frame: BoxFrame;
  ready: boolean;
  note: string | null;
  onRun: () => void;
}

export function TranscribePage({
  transcription,
  busy,
  active,
  historyClips,
  sourceHandle,
  onSourceStatusChange,
  switches,
  languages,
  repo,
  connection,
  modelName,
  onPickModel,
  blocker,
  shortcutLabel,
  sendHandlersFor,
  frame,
  ready,
  note,
  onRun,
}: TranscribePageProps) {
  const {
    transcript,
    transcribedName,
    transcriptRecord,
    transcriptExported,
    transcriptDetails,
    transcriptError,
    transcriptionStartedAt,
    transcriptionFinishedAt,
    transcriptionStopping,
    transcriptionProgress,
    speakerNames,
    live,
    heardLive,
    clearTranscript,
    confirmTranscriptReplacement,
  } = transcription;
  const navigate = useNavigate();
  const source = useAudioTranscribeStore((state) => state.source);
  const savedLanguage = useAudioTranscribeStore((state) => state.language);
  const language = transcribeLanguageFor(savedLanguage, languages);
  const upload = useAudioSource({
    value: source,
    onChange: (next) => {
      if (next && useAudioTranscribeStore.getState().source) return;
      useAudioTranscribeStore.setState({ source: next });
    },
    active,
    keep: true,
    box: "transcribe",
  });
  const { status, dismissError } = upload;
  const lost = sourceLost(status);
  const fileInput = useRef<HTMLInputElement>(null);
  const desk = useRef<HTMLElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const hasModel = repo !== null || connection !== null;
  const locked = (busy !== null && busy !== "generating") || live.phase !== "off";

  const stage: Stage =
    live.phase === "closing"
      ? "closing"
      : live.phase !== "off"
        ? live.writing
          ? "live"
          : "recording"
        : transcriptionStartedAt !== null && transcriptionFinishedAt === null
          ? "working"
          : status.phase === "uploading"
            ? "uploading"
            : transcriptError
              ? "error"
              : transcribedName && !transcript && transcriptionFinishedAt !== null
                ? "nothing"
                : source
                  ? "ready"
                  : "start";
  // The pick survives a refused file; a run clears the refusal.
  const refused = source && !lost && status.phase === "error" ? status.message : null;
  useEffect(() => {
    if (stage === "working" && refused) dismissError();
  }, [stage, refused, dismissError]);
  const opened = Boolean(transcript) && active && stage !== "live" && stage !== "recording" && stage !== "closing";

  const statusChange = useRef(onSourceStatusChange);
  statusChange.current = onSourceStatusChange;
  useEffect(() => statusChange.current(status), [status]);

  const browse = () => fileInput.current?.click();
  useImperativeHandle(sourceHandle, () => ({
    focus: () => desk.current?.focus(),
    browse,
    pick: (next) => useAudioTranscribeStore.setState({ source: next }),
    markExpired: upload.expire,
    record: transcription.record,
    stop: () => void live.stop(),
  }));

  const { pickFile, fail } = upload;
  const add = (file: File) => {
    if (locked || !confirmTranscriptReplacement()) return;
    stopSourceSound(source);
    startOver();
    void pickFile(file);
  };
  const startOver = () => {
    clearTranscript();
    live.clearError();
    transcription.setTranscriptionStartedAt(null);
  };
  const letGo = () => {
    startOver();
    upload.clear();
  };
  const throwAway = () => {
    stopSourceSound(source);
    letGo();
  };

  const { stop: stopLive } = live;
  useEffect(() => () => void stopLive(), [stopLive]);

  const nativeDrop = useNativeDropTarget({
    enabled: active && !locked,
    onDragOver: setDragging,
    onDrop: (paths) => {
      setDragging(false);
      const path = paths[0];
      if (!path) return;
      if (!AUDIO_FILE.test(path)) return fail(NOT_AUDIO);
      void registerNativeAttachmentPath(path)
        .then(nativeAttachmentIntentToFile)
        .then(add)
        .catch(() => fail("Could not read the dropped file."));
    },
  });

  const stop = () => {
    transcription.setTranscriptionStopping(true);
    transcription.transcriptionAbort.current?.abort();
  };
  const listen = () => {
    if (!hasModel) {
      toast.info("Pick a model first, it does the listening.", { id: "transcribe-live" });
      return;
    }
    transcription.listenLive({ language, ...switches.request, connection });
  };

  const sent = sendHandlersFor({
    text: transcript,
    source: transcriptDetails.source ?? transcriptRecord?.source,
    duration: transcriptDetails.duration ?? transcriptRecord?.duration ?? null,
  });
  const spokenLanguage = transcriptDetails.language ?? transcriptRecord?.language ?? null;
  const viewDetails = useMemo(
    () => ({
      ...transcriptDetails,
      language: spokenLanguage,
      duration: transcriptDetails.duration ?? transcriptRecord?.duration ?? null,
    }),
    [transcriptDetails, spokenLanguage, transcriptRecord?.duration],
  );

  const problem =
    status.phase === "error"
      ? status.message
      : status.phase === "expired"
        ? "That recording is no longer kept here. Add it again."
        : live.error;
  function workingTitle(): string {
    if (transcriptionStopping) return "Stopping";
    if (transcriptionProgress?.phase === "loading") return `Waking up ${modelName || "the model"}`;
    if (transcriptionProgress?.phase === "downloading_aligner") return "Getting ready to time the words";
    return heardLive ? "Checking it once more" : "Writing it down";
  }

  const share = transcriptProgressPercent(transcriptionProgress);
  const dropHere = {
    onDragOver: (event: DragEvent<HTMLElement>) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      // Also while locked, or the browser opens the file.
      event.preventDefault();
      if (locked) event.dataTransfer.dropEffect = "none";
      else setDragging(true);
    },
    onDragLeave: (event: DragEvent<HTMLElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
    },
    onDrop: (event: DragEvent<HTMLElement>) => {
      setDragging(false);
      if (event.dataTransfer.types.includes("Files")) event.preventDefault();
      if (locked) return;
      const file = event.dataTransfer.files?.[0];
      if (file) add(file);
    },
  };
  const picker = (
    <input
      ref={fileInput}
      id={`${SOURCE_CARD}-file`}
      type="file"
      accept={AUDIO_ACCEPT}
      aria-label="Audio to transcribe"
      tabIndex={-1}
      className="hidden"
      onChange={(event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (file) add(file);
      }}
    />
  );
  const gallery = (
    <TranscriptGallery
      active={active}
      listed={stage === "start" || stage === "ready" || stage === "nothing" || stage === "error"}
      currentId={transcriptRecord?.id ?? null}
      latest={transcriptRecord}
      canSelect={confirmTranscriptReplacement}
      onSelect={transcription.selectRecord}
      onFocusCurrent={() => {
        const card = document.getElementById("transcribe-result");
        card?.focus({ preventScroll: true });
        bringIntoView(card);
      }}
      sendHandlersFor={sendHandlersFor}
      onDelete={(ids) => {
        if (
          transcriptRecord &&
          (ids === null ? !transcriptRecord.archived : ids.includes(transcriptRecord.id))
        ) {
          stopSourceSound(transcriptRecord.source);
          clearTranscript();
        }
      }}
      top={(menu) =>
        opened ? (
          <TranscriptDetails
            key={transcriptRecord?.id ?? "unsaved"}
            seed={transcriptRecord?.id ?? "unsaved"}
            title={transcribedName ?? "Transcript"}
            text={transcript}
            details={viewDetails}
            names={speakerNames}
            saved={transcriptRecord !== null || transcriptExported}
            model={transcription.transcriptModel}
            busy={busy === "loading"}
            menu={menu}
            canFix={transcription.canFixWords}
            canUndo={transcription.canUndoFix}
            onRename={transcription.renameSpeaker}
            onFix={transcription.fixWord}
            onUndo={transcription.undoFix}
            onSave={(format) => void transcription.handleDownloadTranscript(format)}
            onCopy={() => void transcription.handleCopyTranscript()}
            onReadAloud={sent.speak}
            onTranslate={
              switches.translate && transcriptDetails.source && !isEnglish(spokenLanguage)
                ? () => void transcription.translateTranscript({ language: spokenLanguage ?? "", timestamps: switches.request.timestamps })
                : undefined
            }
            onChat={() =>
              void transcription
                .readTranscript()
                .then(
                  (words) => chatAboutTranscript(transcriptTitle(transcribedName ?? ""), words, navigate),
                  () => toast.error("Could not open the transcript in a chat."),
                )
            }
            onClose={() => {
              if (!confirmTranscriptReplacement()) return;
              if (transcriptRecord && source?.id === transcription.writtenDown.current) letGo();
              else startOver();
              requestAnimationFrame(() => desk.current?.focus({ preventScroll: true }));
            }}
          />
        ) : null
      }
    />
  );

  const talking = stage === "recording" || stage === "live" || stage === "closing";
  const waits = !talking && stage !== "uploading" && !(source && !lost);
  const heard = stage === "working" ? transcriptionProgress?.text || heardLive : "";
  return (
    <section
      ref={(element) => {
        desk.current = element;
        nativeDrop(element);
      }}
      id="transcribe-source"
      // biome-ignore lint/a11y/noNoninteractiveTabindex: takes focus when a note sends the reader back to it
      tabIndex={-1}
      aria-label="Transcribe"
      data-reload-snapshot-sensitive={transcript || transcribedName ? "" : undefined}
      {...dropHere}
      className="grid min-w-0 gap-7 outline-none"
    >
      {picker}
      <InSettings>
        <PanelGroup title="Listening">
          {hasModel ? (
            <TranscribeOptions
              switches={switches}
              languages={languages}
              disabled={locked}
              onUseSpeakersModel={() => onPickModel(SPEAKERS_MODEL)}
            />
          ) : (
            <TranscribeAhead onUseSpeakersModel={() => onPickModel(SPEAKERS_MODEL)} />
          )}
        </PanelGroup>
      </InSettings>
      <Box
        {...frame}
        run={{
          verb: VERBS.transcribe,
          shortcut: shortcutLabel,
          ready: ready && !locked && stage !== "uploading",
          why: blocker?.reason ?? null,
          onRun,
          making:
            stage === "working"
              ? {
                  status: workingTitle(),
                  percent: share,
                  onStop: transcriptionStopping ? null : stop,
                }
              : null,
        }}
        error={
          stage === "error"
            ? { reason: transcriptError ?? "" }
            : stage === "nothing"
              ? {
                  reason:
                    "No words in that one. A louder or closer recording can help, and so can picking the language.",
                }
              : null
        }
        note={note}
        left={
          talking || stage === "uploading" || stage === "working" ? null : (
            <>
              <AddButton
                label={waits ? "Add a file" : "Use another file"}
                disabled={locked}
                onClick={browse}
              />
              {waits && (
                <PickSound
                  clips={historyClips}
                  voices={false}
                  disabled={locked}
                  className={BARE.narrow}
                  onPick={(next) => useAudioTranscribeStore.setState({ source: next })}
                />
              )}
              {waits && hasModel && busy === null && recordingSupported() && (
                <button
                  type="button"
                  aria-label="Listen live"
                  title="The words appear while you talk"
                  disabled={locked}
                  onClick={listen}
                  className={cn(SOFT, BARE.narrow)}
                >
                  <HugeiconsIcon icon={ClosedCaptionIcon} strokeWidth={1.75} />
                  <span>Listen live</span>
                </button>
              )}
            </>
          )
        }
        mic={
          (waits || talking) && (
            <RecordButton
              recording={talking}
              disabled={talking ? live.phase !== "on" : locked}
              onStart={transcription.record}
              onStop={() => void live.stop()}
            />
          )
        }
      >
        {talking ? (
          <TranscribeListening
            live={live}
            words={
              live.text ? (
                <Tail text={live.text}>
                  <RunningWords text={live.text} quiet="" />
                </Tail>
              ) : null
            }
          />
        ) : stage === "uploading" ? (
          <Adding
            name={status.phase === "uploading" ? transcriptTitle(status.name) : ""}
            progress={status.phase === "uploading" ? status.progress : null}
            onCancel={throwAway}
          />
        ) : source && !lost ? (
          <>
            <Chosen
              value={source}
              problem={refused}
              onClear={
                locked
                  ? null
                  : () => {
                      if (confirmTranscriptReplacement()) throwAway();
                    }
              }
            />
            {heard && (
              <div className="px-1.5">
                <Tail text={heard}>
                  <RunningWords text={heard} quiet="" />
                </Tail>
              </div>
            )}
          </>
        ) : (
          <AddHere
            title="Drop a recording here"
            line={`${switches.sourceHint.split(".")[0]}.`}
            problem={problem}
            dragging={dragging}
            disabled={locked}
            onPress={browse}
          />
        )}
        <UnsentRecordings live={live} disabled={locked} />
      </Box>
      {gallery}
    </section>
  );
}

function TranscribeAhead({ onUseSpeakersModel }: { onUseSpeakersModel: () => void }) {
  const [{ id }] = STARTERS.transcribe;
  const { caps, loading } = useTranscribeCapabilities(id);
  const prefs = useAudioTranscribeStore();
  return (
    <TranscribeOptions
      switches={transcribeSwitches(caps, prefs, { loading, hasModel: true })}
      languages={transcribeLanguagesFor(audioCppModelFor(id)?.languages)}
      disabled={false}
      onUseSpeakersModel={onUseSpeakersModel}
    />
  );
}

function Tail({ text, children }: { text: string; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const [over, setOver] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: new words are the trigger
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    setOver(element.scrollHeight > element.clientHeight);
    element.scrollTop = element.scrollHeight;
  }, [text]);
  return (
    <div
      ref={box}
      className={cn(
        "max-h-[42vh] overflow-hidden",
        over && "[mask-image:linear-gradient(transparent,black_4rem)]",
      )}
    >
      {children}
    </div>
  );
}
