// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Popover, PopoverTrigger } from "@/components/ui/popover";
import { Progress } from "@/components/ui/progress";
import { ComposerPopover } from "@/features/create";
import {
  nativeAttachmentIntentToFile,
  registerNativeAttachmentPath,
  useNativeDropTarget,
} from "@/features/native-intents";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { StopIcon } from "@/lib/media-control-icons";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";
import {
  Alert02Icon,
  Cancel01Icon,
  Clock01Icon,
  PlusSignIcon,
  Upload01Icon,
  UserCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  type Ref,
  createContext,
  useContext,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import type { AudioGalleryClip } from "../api";
import {
  type AudioSourceSelection,
  REFERENCE_MAX_SECONDS,
  clipReference,
} from "../audio-run-request";
import { referenceLengthHint } from "../clone-policy";
import {
  type AudioSourceStatus,
  REFERENCE_EXPIRED_MESSAGE,
} from "../hooks/audio-source-state";
import { recordingSupported, useAudioSource } from "../hooks/use-audio-source";
import { clipWorkflow } from "../workflows";
import { useAddedRecording } from "../stores/added-recording";
import { VoicePicker } from "./voice-picker";
import { Waveform } from "./waveform";
import { formatSeconds } from "./waveform-peaks";

const AudioHistoryContext = createContext<readonly AudioGalleryClip[]>([]);
export const AudioHistoryProvider = AudioHistoryContext.Provider;
// False while the persistently mounted Audio page is hidden, so no card keeps the mic.
const AudioActiveContext = createContext(true);
export const AudioActiveProvider = AudioActiveContext.Provider;

const AUDIO_EXTS = "wav mp3 flac ogg oga opus m4a aac webm mp4".split(" ");
export const AUDIO_ACCEPT = `audio/*,${AUDIO_EXTS.map((ext) => `.${ext}`).join(",")}`;

const SOURCE_LABEL: Record<AudioSourceSelection["kind"], string> = {
  input: "Upload",
  clip: "From history",
  voice: "Saved voice",
};

export interface AudioSourcePreviewView {
  peaks: number[] | null;
  durationS: number | null;
  src: string | null;
  label: string;
  onError: () => void;
}

export interface AudioSourceInputHandle {
  focus: () => void;
  browse: () => void;
  markExpired: () => void;
}

const TILE =
  "@container/source grid gap-2.5 rounded-[18px] bg-wash-5 p-2.5 transition-[background-color,box-shadow]";
const ROUND =
  "grid size-[calc(40px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full bg-wash-8 text-muted-foreground";
const WAY_IN =
  "h-[calc(32px*var(--ui-space-scale,1))] shrink-0 gap-1.5 rounded-full border-0 bg-wash-8 px-3 text-ui-12p5 @max-[30rem]/source:px-2 font-medium text-foreground/85 hover:bg-wash-10 hover:text-foreground aria-expanded:bg-wash-10 dark:hover:bg-wash-10 [&_svg]:size-3.5";

const WAY_IN_LABEL = "@max-[30rem]/source:sr-only";

function SourceList({
  icon,
  label,
  disabled,
  children,
}: {
  icon: ReactNode;
  label: string;
  disabled: boolean;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          ref={button}
          type="button"
          variant="ghost"
          disabled={disabled}
          aria-label={label}
          title={label}
          className={WAY_IN}
        >
          {icon}
          <span className={WAY_IN_LABEL}>{label}</span>
        </Button>
      </PopoverTrigger>
      <ComposerPopover button={button} align="end" className="p-3">
        {children(() => setOpen(false))}
      </ComposerPopover>
    </Popover>
  );
}

function AlertLine({ children }: { children: ReactNode }) {
  return (
    <p
      role="alert"
      className="flex items-start gap-1.5 text-ui-12 leading-snug text-foreground"
    >
      <HugeiconsIcon
        icon={Alert02Icon}
        className="mt-0.5 size-3.5 shrink-0 text-destructive"
      />
      {children}
    </p>
  );
}

export function AudioSourceInput({
  id,
  label,
  hint,
  value,
  onChange,
  disabled = false,
  allowHistory = true,
  allowSavedVoice = true,
  handleRef,
  onStatusChange,
  renderWaveform,
  maxRecordSeconds,
  expiredMessage = REFERENCE_EXPIRED_MESSAGE,
  usesFirstSeconds = REFERENCE_MAX_SECONDS,
  recordHint = "Read a sentence or two in a quiet room.",
  idealSeconds,
  headerAction,
}: {
  id: string;
  label: string;
  hint?: string;
  value: AudioSourceSelection | null;
  onChange: (next: AudioSourceSelection | null) => void;
  disabled?: boolean;
  allowHistory?: boolean;
  allowSavedVoice?: boolean;
  handleRef?: Ref<AudioSourceInputHandle>;
  onStatusChange?: (status: AudioSourceStatus) => void;
  renderWaveform?: (preview: AudioSourcePreviewView) => ReactNode;
  maxRecordSeconds?: number;
  expiredMessage?: string;
  usesFirstSeconds?: number | null;
  recordHint?: string;
  /** Seconds that work best, e.g. a clone reference's 5 to 15 s; adds a length hint. */
  idealSeconds?: readonly [number, number];
  headerAction?: ReactNode;
}) {
  const active = useContext(AudioActiveContext);
  const source = useAudioSource({ value, onChange, maxRecordSeconds, active });
  const history = useContext(AudioHistoryContext);
  const [dragging, setDragging] = useState(false);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const { status, preview } = source;
  const recording = status.phase === "recording";
  const uploading = status.phase === "uploading";
  const showSelected = value !== null || uploading;

  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;
  useEffect(() => {
    onStatusChangeRef.current?.(status);
  }, [status]);

  useImperativeHandle(handleRef, () => ({
    focus: () => cardRef.current?.focus(),
    browse: () => fileRef.current?.click(),
    markExpired: source.expire,
  }));

  const added = useAddedRecording((s) => s.pending);
  useEffect(() => {
    if (!active || disabled || added?.card !== id) return;
    useAddedRecording.setState({ pending: null });
    void source.pickFile(added.file);
  }, [active, disabled, added, id, source.pickFile]);

  // Tauri hands drops over as paths.
  const nativeDropRef = useNativeDropTarget({
    enabled: !disabled,
    onDragOver: setDragging,
    onDrop: (paths) => {
      setDragging(false);
      const path = paths[0];
      if (!path) return;
      const extension = path.split(".").pop()?.toLowerCase() ?? "";
      if (!AUDIO_EXTS.includes(extension)) {
        source.fail(
          "This is not an audio file. Pick a WAV, MP3, FLAC, OGG or M4A file.",
        );
        return;
      }
      void registerNativeAttachmentPath(path)
        .then(nativeAttachmentIntentToFile)
        .then((file) => source.pickFile(file))
        .catch(() => source.fail("Could not read the dropped file."));
    },
  });

  const durationS = preview.durationS ?? value?.durationS ?? null;
  const lengthHint = idealSeconds
    ? referenceLengthHint(durationS, idealSeconds)
    : null;
  const name = status.phase === "uploading" ? status.name : (value?.name ?? "");

  return (
    // biome-ignore lint/a11y/noNoninteractiveTabindex: the card takes focus so "Add reference audio" can bring the user to it.
    <section
      ref={(element) => {
        cardRef.current = element as HTMLDivElement | null;
        nativeDropRef(element);
      }}
      tabIndex={-1}
      aria-labelledby={`${id}-label`}
      aria-busy={uploading || status.phase === "loading"}
      onDragOver={(event) => {
        if (disabled || !event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null))
          setDragging(false);
      }}
      onDrop={(event) => {
        if (disabled) return;
        event.preventDefault();
        setDragging(false);
        const file = event.dataTransfer.files?.[0];
        if (file) void source.pickFile(file);
      }}
      className={cn(
        TILE,
        "outline-none focus:shadow-[inset_0_0_0_2px_var(--control-accent)]",
        dragging && "bg-wash-10 shadow-[inset_0_0_0_2px_var(--control-accent)]",
      )}
    >
      <input
        ref={fileRef}
        id={`${id}-file`}
        type="file"
        accept={AUDIO_ACCEPT}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void source.pickFile(file);
        }}
      />
      {status.phase === "expired" ? (
        <div className="flex flex-wrap items-center justify-between gap-2 px-1 py-1.5">
          <span id={`${id}-label`} className="sr-only">
            {label}
          </span>
          <AlertLine>{expiredMessage}</AlertLine>
          <Button
            type="button"
            variant="ghost"
            className={WAY_IN}
            onClick={() => {
              source.clear();
              fileRef.current?.click();
            }}
          >
            <HugeiconsIcon icon={PlusSignIcon} />
            Add it again
          </Button>
        </div>
      ) : showSelected && status.phase !== "error" ? (
        <div className="create-rise grid gap-1.5 px-0.5">
          <div className="flex min-w-0 items-center gap-2 text-ui-12">
            <span
              id={`${id}-label`}
              className="shrink-0 font-medium text-foreground"
            >
              {label}
            </span>
            <span
              className="min-w-0 flex-1 truncate leading-normal text-muted-foreground"
              title={name}
            >
              {name}
              {value ? ` · ${SOURCE_LABEL[value.kind]}` : ""}
            </span>
            {headerAction}
            <button
              type="button"
              aria-label={`Remove ${label.toLowerCase()}`}
              title="Remove"
              disabled={disabled}
              onClick={source.clear}
              className="grid size-6 shrink-0 place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={2}
                className="size-3.5"
              />
            </button>
          </div>
          {renderWaveform ? (
            renderWaveform({
              peaks: preview.peaks,
              durationS,
              src: preview.url,
              label: name || label,
              onError: source.renewLink,
            })
          ) : (
            <Waveform
              peaks={preview.peaks}
              durationS={durationS}
              src={preview.url}
              label={name || label}
              timeAlign="single"
              className="pr-1.5 [&_[data-slot=button]]:bg-wash-8"
              onError={source.renewLink}
            />
          )}
          {status.phase === "uploading" ? (
            <div className="grid gap-1">
              <Progress
                value={
                  status.progress === null ? undefined : status.progress * 100
                }
                indeterminate={status.progress === null}
                aria-label="Upload progress"
                className="h-1"
              />
              <output
                aria-live="polite"
                className="text-ui-11p5 text-muted-foreground"
              >
                {status.progress === null
                  ? "Uploading…"
                  : `Uploading ${Math.round(status.progress * 100)} %`}
              </output>
            </div>
          ) : status.phase === "loading" ? (
            <output className="text-ui-11p5 text-muted-foreground">
              Loading the clip…
            </output>
          ) : usesFirstSeconds !== null &&
            durationS !== null &&
            durationS > usesFirstSeconds ? (
            <p className="text-ui-12 leading-normal text-muted-foreground">
              {usesFirstSeconds % 60 === 0 && usesFirstSeconds >= 60
                ? `Uses the first ${usesFirstSeconds / 60} min.`
                : `Uses the first ${usesFirstSeconds} s.`}
            </p>
          ) : lengthHint ? (
            <p className="text-ui-12 leading-normal text-muted-foreground">
              {lengthHint}
            </p>
          ) : null}
        </div>
      ) : (
        <>
          <div className="flex min-h-[calc(40px*var(--ui-space-scale,1))] flex-wrap items-center gap-x-3 gap-y-2.5">
            {recording ? (
              <span className={cn(ROUND, "bg-destructive/15 text-destructive")}>
                <span className="size-2.5 animate-pulse rounded-full bg-current motion-reduce:animate-none" />
              </span>
            ) : (
              <span className={ROUND}>
                <HugeiconsIcon
                  icon={AiSpeechIcon}
                  strokeWidth={1.75}
                  className="size-4.5"
                />
              </span>
            )}
            <span className="min-w-0 flex-1 basis-36">
              <span className="flex items-center gap-1">
                <span
                  id={`${id}-label`}
                  className="truncate text-ui-14 font-medium text-foreground"
                >
                  {recording ? "Recording" : label}
                </span>
                {recording ? (
                  <span className="text-ui-14 tabular-nums text-muted-foreground">
                    {formatSeconds(source.elapsed)}
                  </span>
                ) : hint ? (
                  <InfoHint>{hint}</InfoHint>
                ) : null}
              </span>
              <span
                id={`${id}-record-status`}
                className="block text-pretty text-ui-12 leading-snug text-muted-foreground"
              >
                {recording
                  ? recordHint
                  : dragging
                    ? "Drop it here"
                    : "Drop a file here"}
              </span>
            </span>
            <output aria-live="polite" className="sr-only">
              {recording ? "Recording" : ""}
            </output>
            {recording ? (
              <Button
                type="button"
                variant="ghost"
                aria-label="Stop recording"
                aria-describedby={`${id}-record-status`}
                className={cn(
                  WAY_IN,
                  "bg-foreground text-background hover:bg-foreground hover:text-background hover:opacity-90 dark:hover:bg-foreground",
                )}
                onClick={() => source.stopRecording()}
              >
                <HugeiconsIcon icon={StopIcon} />
                Done
              </Button>
            ) : (
              <span className="flex flex-wrap gap-1.5">
                <Button
                  type="button"
                  variant="ghost"
                  disabled={disabled}
                  className={WAY_IN}
                  title="Upload"
                  onClick={() => fileRef.current?.click()}
                >
                  <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} />
                  <span className={WAY_IN_LABEL}>Upload</span>
                </Button>
                {recordingSupported() ? (
                  <Button
                    type="button"
                    variant="ghost"
                    disabled={disabled}
                    className={WAY_IN}
                    aria-label="Start recording"
                    title={recordHint}
                    onClick={() => void source.startRecording()}
                  >
                    <MicIcon />
                    <span className={WAY_IN_LABEL}>Record</span>
                  </Button>
                ) : null}
                {allowHistory ? (
                  <SourceList
                    label="History"
                    disabled={disabled}
                    icon={
                      <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} />
                    }
                  >
                    {(close) =>
                      history.length === 0 ? (
                        <p className="px-1 text-ui-13 leading-snug text-muted-foreground">
                          No clips yet. Audio you generate, such as speech or
                          music, shows up here.
                        </p>
                      ) : (
                        <ul className="hover-scrollbar grid min-w-0 max-h-[calc(260px*var(--ui-space-scale,1))] grid-cols-[minmax(0,1fr)] gap-0.5 overflow-y-auto">
                          {history.map((clip) => (
                            <li key={clip.id} className="min-w-0">
                              <button
                                type="button"
                                disabled={disabled}
                                onClick={() => {
                                  close();
                                  onChange(
                                    clipReference({
                                      ...clip,
                                      workflow: clipWorkflow(clip),
                                    }),
                                  );
                                }}
                                className="flex w-full min-w-0 items-center gap-2 rounded-full px-3 py-1.5 text-left text-ui-13 transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                              >
                                <span
                                  className="min-w-0 flex-1 truncate"
                                  title={clip.prompt}
                                >
                                  {clip.prompt}
                                </span>
                                <span className="shrink-0 font-mono text-ui-11p5 tabular-nums text-muted-foreground">
                                  {formatSeconds(clip.duration_s)}
                                </span>
                              </button>
                            </li>
                          ))}
                        </ul>
                      )
                    }
                  </SourceList>
                ) : null}
                {allowSavedVoice ? (
                  <SourceList
                    label="Saved voices"
                    disabled={disabled}
                    icon={
                      <HugeiconsIcon icon={UserCircleIcon} strokeWidth={1.75} />
                    }
                  >
                    {(close) => (
                      <VoicePicker
                        disabled={disabled}
                        onSelect={(voice) => {
                          close();
                          onChange({
                            kind: "voice",
                            id: voice.id,
                            name: voice.name,
                            durationS: voice.duration_s,
                            transcript: voice.transcript,
                            language: voice.language,
                          });
                        }}
                      />
                    )}
                  </SourceList>
                ) : null}
              </span>
            )}
          </div>
          {status.phase === "error" ? (
            <div className="flex flex-wrap items-center justify-between gap-2 px-1">
              <AlertLine>{status.message}</AlertLine>
              <span className="flex gap-1.5">
                <Button
                  type="button"
                  variant="ghost"
                  className={WAY_IN}
                  onClick={() => {
                    source.dismissError();
                    fileRef.current?.click();
                  }}
                >
                  Choose a file
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  className={cn(WAY_IN, "bg-transparent")}
                  onClick={source.dismissError}
                >
                  Dismiss
                </Button>
              </span>
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}
