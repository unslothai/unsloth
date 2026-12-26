// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  COMPOSER_RUN,
  ComposerChip,
  ComposerSelect,
  ComposerToggle,
} from "@/features/create";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  AiTranslateIcon,
  Clock01Icon,
  Download01Icon,
  UserCircleIcon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, type Ref, useEffect, useState } from "react";
import type { AudioGalleryClip } from "../api";
import { RECORDING_MAX_SECONDS } from "../audio-workspace-constants";
import { formatClipDuration } from "../audio-workspace-utils";
import { CLIPS_TOP_ROW } from "../components/clips-card";
import {
  AudioHistoryProvider,
  AudioSourceInput,
  type AudioSourceInputHandle,
} from "../components/audio-source-input";
import { SendToItems } from "../components/clip-card";
import { ComposerChips } from "../components/composer-parts";
import { Field } from "../components/field";
import { TranscriptView } from "../components/transcript-view";
import {
  TranscriptExportItems,
  TranscriptGallery,
  type TranscriptSendHandlers,
} from "../transcript-gallery";
import { TranscriptionProgress } from "../transcription-progress";
import type { AudioHostState } from "../hooks/audio-host-state";
import type { AudioSourceStatus } from "../hooks/audio-source-state";
import type { Transcription } from "../hooks/use-transcription";
import { useAudioTranscribeStore } from "../stores/audio-transcribe-store";
import {
  SPEAKERS_MODEL_NAME,
  type TranscribeSwitch,
  type TranscribeSwitches,
} from "../transcribe-capabilities";
import { transcribeLanguageFor } from "../transcribe-languages";
import type { TranscriptExportFormat } from "../transcript-export";
import { formatTimestamp } from "../transcript-model";
import {
  transcriptProgressPercent,
  type TranscriptProgress,
} from "../transcript-stream";
import {
  AUDIO_NOTE_SLOT,
  BlockerNote,
  type GenerateBlocker,
  RunButton,
} from "./tts-workspace";
import { ArrowUpIcon } from "lucide-react";

// Radix Select cannot hold an empty value, so "detect" travels as this.
const AUTO = "__auto__";

function SwitchChip({
  name,
  value,
  disabled,
  onUseSpeakersModel,
}: {
  name: "timestamps" | "speakers";
  value: TranscribeSwitch;
  disabled: boolean;
  onUseSpeakersModel?: () => void;
}) {
  return (
    <ComposerToggle
      id={`transcribe-${name}`}
      icon={
        <HugeiconsIcon
          icon={name === "timestamps" ? Clock01Icon : UserGroupIcon}
          strokeWidth={1.75}
          className="size-4"
        />
      }
      label={name === "timestamps" ? "Timestamps" : "Speakers"}
      title={value.always ? `Always on. ${value.hint}` : value.hint}
      on={value.checked || value.always === true}
      disabled={disabled}
      onChange={(checked) => {
        if (value.disabled || value.always) {
          toast.info(value.hint, {
            id: "transcribe-option",
            action:
              value.suggestSpeakersModel && onUseSpeakersModel
                ? {
                    label: `Use ${SPEAKERS_MODEL_NAME}`,
                    onClick: onUseSpeakersModel,
                  }
                : undefined,
          });
          return;
        }
        useAudioTranscribeStore.setState({ [name]: checked });
      }}
    />
  );
}

export function TranscribeRail({
  historyClips,
  disabled,
  sourceHandle,
  onSourceStatusChange,
  switches,
  languages,
  onUseSpeakersModel,
}: {
  historyClips: readonly AudioGalleryClip[];
  disabled: boolean;
  sourceHandle: Ref<AudioSourceInputHandle>;
  onSourceStatusChange: (status: AudioSourceStatus) => void;
  switches: TranscribeSwitches;
  languages: readonly { code: string; name: string }[];
  onUseSpeakersModel?: () => void;
}) {
  const source = useAudioTranscribeStore((state) => state.source);
  const language = useAudioTranscribeStore((state) => state.language);
  const speakerAccent = useAudioTranscribeStore((state) => state.speakerAccent);
  // A saved language the model no longer lists falls back to Auto rather than vanishing.
  const languageValue = transcribeLanguageFor(language, languages) || AUTO;
  return (
    <AudioHistoryProvider value={historyClips}>
      <div data-tour="audio-record">
        <AudioSourceInput
          id="transcribe-source"
          label="Audio to transcribe"
          hint={switches.sourceHint}
          value={source}
          onChange={(next) => useAudioTranscribeStore.setState({ source: next })}
          disabled={disabled}
          handleRef={sourceHandle}
          onStatusChange={onSourceStatusChange}
          maxRecordSeconds={RECORDING_MAX_SECONDS}
          expiredMessage="This upload expired. Add it again."
          usesFirstSeconds={null}
          recordHint="Record up to 30 minutes, then transcribe it."
        />
      </div>

      <ComposerChips>
        {languages.length > 1 ? (
          <ComposerSelect
            id="transcribe-language"
            icon={
              <HugeiconsIcon
                icon={AiTranslateIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            }
            label="Spoken language. Picking it helps with short or noisy clips."
            value={languageValue}
            onChange={(next) =>
              useAudioTranscribeStore.setState({
                language: next === AUTO ? "" : next,
              })
            }
            disabled={disabled}
            options={languages.map((entry) => ({
              value: entry.code || AUTO,
              label: entry.code ? entry.name : "Any language",
            }))}
          />
        ) : null}
        {(["timestamps", "speakers"] as const).map((name) => (
          <SwitchChip
            key={name}
            name={name}
            value={switches[name]}
            disabled={disabled}
            onUseSpeakersModel={onUseSpeakersModel}
          />
        ))}
        {switches.accent.disabled ? null : (
          <ComposerChip
            label="Speaker accent"
            icon={
              <HugeiconsIcon
                icon={UserCircleIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            }
            popover={
              <Field
                label="Speaker accent"
                optional
                htmlFor="transcribe-accent"
                hint={switches.accent.hint}
              >
                <Input
                  id="transcribe-accent"
                  value={speakerAccent}
                  onChange={(event) =>
                    useAudioTranscribeStore.setState({
                      speakerAccent: event.target.value,
                    })
                  }
                  placeholder="For example, Chinese-accented English"
                  maxLength={200}
                  autoComplete="off"
                  spellCheck={false}
                  disabled={disabled}
                />
              </Field>
            }
          >
            {speakerAccent.trim() || "Accent"}
          </ComposerChip>
        )}
      </ComposerChips>
    </AudioHistoryProvider>
  );
}

const FORMAT_LABELS: Record<TranscriptExportFormat, string> = {
  txt: "Text (.txt)",
  srt: "Subtitles (.srt)",
  vtt: "Web subtitles (.vtt)",
  json: "JSON with timings (.json)",
};

export function TranscribeOutput({
  transcriptionStartedAt,
  transcriptionFinishedAt,
  transcriptionStopping,
  transcriptionProgress,
  setTranscriptionStopping,
  transcriptionAbort,
  transcript,
  handleCopyTranscript,
  handleDownloadTranscript,
  transcribedName,
  transcriptModel,
  transcriptRecord,
  transcriptExported,
  transcriptError,
  busy,
  active,
  mode,
  confirmTranscriptReplacement,
  clearTranscript,
  transcriptDetails,
  speakerNames,
  renameSpeaker,
  selectRecord,
  sendHandlersFor,
}: Pick<
  Transcription,
  | "transcriptionStartedAt"
  | "transcriptionFinishedAt"
  | "transcriptionStopping"
  | "transcriptionProgress"
  | "setTranscriptionStopping"
  | "transcriptionAbort"
  | "transcript"
  | "handleCopyTranscript"
  | "handleDownloadTranscript"
  | "transcribedName"
  | "transcriptModel"
  | "transcriptRecord"
  | "transcriptExported"
  | "transcriptError"
  | "confirmTranscriptReplacement"
  | "clearTranscript"
  | "transcriptDetails"
  | "speakerNames"
  | "renameSpeaker"
  | "selectRecord"
> &
  Pick<AudioHostState, "busy" | "active" | "mode"> & {
    sendHandlersFor: TranscriptSendHandlers;
  }) {
  const language = transcriptDetails.language ?? transcriptRecord?.language;
  const duration = transcriptDetails.duration ?? transcriptRecord?.duration;
  const sendHandlers = sendHandlersFor({
    text: transcript,
    source: transcriptDetails.source ?? transcriptRecord?.source,
    duration: duration ?? null,
  });
  const iconAction =
    "size-[calc(32px*var(--ui-space-scale,1))] shrink-0 rounded-full text-muted-foreground hover:text-foreground";
  // A finished run that failed shows its error, not a stopped progress row.
  const top = (currentMenu: ReactNode) =>
    transcriptionStartedAt !== null &&
    !transcript &&
    (transcriptionFinishedAt === null || !transcriptError) ? (
      <div className={CLIPS_TOP_ROW}>
        <TranscriptionProgress
          startedAt={transcriptionStartedAt}
          finishedAt={transcriptionFinishedAt}
          stopping={transcriptionStopping}
          progress={transcriptionProgress}
          onCancel={() => {
            setTranscriptionStopping(true);
            transcriptionAbort.current?.abort();
          }}
        />
      </div>
    ) : transcript ? (
      <section
        id="transcribe-result"
        tabIndex={-1}
        aria-label="Transcript"
        aria-busy={busy === "loading" ? true : undefined}
        className={cn(
          CLIPS_TOP_ROW,
          "gap-3 transition-opacity duration-150 focus-visible:outline-none motion-reduce:transition-none",
          busy === "loading" && "opacity-50",
        )}
      >
        <TranscriptView
          text={transcript}
          details={transcriptDetails}
          names={speakerNames}
          onRename={renameSpeaker}
          durationS={duration ?? null}
          title={transcribedName}
          meta={
            <>
              <span title={transcriptModel}>
                {transcriptModel.split("/").pop() || transcriptModel}
              </span>
              {language ? ` · ${language}` : ""}
              {duration ? (
                <>
                  {" · "}
                  <span className="font-mono tabular-nums">
                    {formatTimestamp(duration)}
                  </span>
                </>
              ) : null}
              {!transcriptRecord && !transcriptExported ? " · Not saved" : ""}
            </>
          }
          actions={
            <div className="flex shrink-0 items-center">
              <Button
                variant="ghost"
                size="icon"
                className={iconAction}
                aria-label="Copy transcript"
                title="Copy"
                onClick={handleCopyTranscript}
              >
                <HugeiconsIcon icon={Copy01Icon} className="size-4" />
              </Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild={true}>
                  <Button
                    variant="ghost"
                    size="icon"
                    className={iconAction}
                    aria-label="Download transcript"
                    title="Download"
                  >
                    <HugeiconsIcon icon={Download01Icon} className="size-4" />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="create-menu">
                  <TranscriptExportItems
                    timed={transcriptDetails.segments.length > 0}
                    label={(format) => <span>{FORMAT_LABELS[format]}</span>}
                    onExport={(format) => void handleDownloadTranscript(format)}
                  />
                </DropdownMenuContent>
              </DropdownMenu>
              {Object.keys(sendHandlers).length > 0 ? (
                <DropdownMenu>
                  <DropdownMenuTrigger asChild={true}>
                    <Button
                      variant="ghost"
                      size="icon"
                      className={iconAction}
                      aria-label="Send transcript to"
                      title="Send to"
                    >
                      <ArrowUpIcon className="size-4" />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end" className="create-menu">
                    <SendToItems handlers={sendHandlers} />
                  </DropdownMenuContent>
                </DropdownMenu>
              ) : null}
              {currentMenu}
            </div>
          }
        />
      </section>
    ) : transcriptError ? (
      <div className={cn(CLIPS_TOP_ROW, "gap-1 ps-4")} role="alert">
        <p className="text-ui-13 font-medium text-destructive">
          Could not transcribe {transcribedName ?? "that audio"}.
        </p>
        <p className="text-ui-13 text-muted-foreground">{transcriptError}</p>
      </div>
    ) : null;
  return (
    <>
        <TranscriptGallery
          top={top}
          emptyText="Record or add audio, and it becomes text you can search, export and speak again."
          autoSelect={!transcript && !transcribedName && busy === null}
          active={active && mode === "transcribe"}
          currentId={transcriptRecord?.id ?? null}
          latest={transcriptRecord}
          canSelect={confirmTranscriptReplacement}
          onSelect={selectRecord}
          sendHandlersFor={sendHandlersFor}
          onDelete={(ids) => {
            if (
              transcriptRecord &&
              (ids === null
                ? !transcriptRecord.archived
                : ids.includes(transcriptRecord.id))
            )
              clearTranscript();
          }}
        />
    </>
  );
}

export function TranscribeFooter({
  busy,
  blocker,
  notice,
  shortcutLabel,
  stopping,
  onTranscribe,
  onStop,
  modelName,
  progress,
}: Pick<AudioHostState, "busy"> & {
  blocker: GenerateBlocker | null;
  notice: string | null;
  shortcutLabel: string;
  stopping: boolean;
  onTranscribe: () => void;
  onStop: () => void;
  modelName: string;
  progress: TranscriptProgress | null;
}) {
  const running = busy === "transcribing";
  const working = running || busy === "loading";
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!working) {
      setStartedAt(null);
      return;
    }
    setStartedAt((value) => value ?? Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [working]);
  const elapsed =
    startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000));
  const status =
    busy === "loading" || progress?.phase === "loading"
      ? `Loading ${modelName || "the model"}…`
      : progress?.phase === "downloading_aligner"
        ? "Downloading the timing aligner…"
        : stopping
          ? "Stopping…"
          : "Transcribing…";
  // Progress from the previous run survives until a reload finishes.
  const progressPercent = running ? transcriptProgressPercent(progress) : null;
  return (
    <>
      <div className={AUDIO_NOTE_SLOT}>
        {working ? (
          <output aria-live="polite" aria-atomic="true">
            {status}
            {progressPercent !== null && ` · ${progressPercent}%`}
            <span className="ml-1.5 tabular-nums">
              {formatClipDuration(elapsed)}
            </span>
          </output>
        ) : blocker ? (
          <BlockerNote id="transcribe-blocker" blocker={blocker} />
        ) : notice ? (
          <p id="transcribe-notice">{notice}</p>
        ) : null}
      </div>
      <div className={cn(COMPOSER_RUN, "order-3")}>
        <RunButton
          label="Transcribe"
          shortcutLabel={shortcutLabel}
          blocker={working ? null : blocker}
          describedBy={
            blocker
              ? "transcribe-blocker"
              : notice
                ? "transcribe-notice"
                : undefined
          }
          onRun={onTranscribe}
          disabled={busy !== null || blocker !== null}
          running={
            running
              ? {
                  label: stopping ? "Stopping…" : "Stop",
                  progress:
                    progressPercent === null ? null : progressPercent / 100,
                  onStop: stopping ? null : onStop,
                }
              : busy === "loading"
                ? { label: "Loading model…", progress: null, onStop: null }
                : null
          }
        />
      </div>
    </>
  );
}
