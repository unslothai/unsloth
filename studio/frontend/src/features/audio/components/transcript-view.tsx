// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ClosedCaptionIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { PlayIcon } from "@/lib/play-icon";
import { Button } from "@/components/ui/button";
import { PauseIcon } from "@/lib/media-control-icons";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import { prefersReducedMotion } from "@/features/settings";
import { cn } from "@/lib/utils";
import {
  type ReactNode,
  type Ref,
  type RefObject,
  memo,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { AudioApiError } from "../api";
import { AudioPlaybackLinks } from "../audio-playback-links";
import { openSourceAudio, renewSourceLink } from "../source-audio";
import {
  type TranscriptView as TranscriptViewMode,
  useAudioTranscribeStore,
} from "../stores/audio-transcribe-store";
import {
  SPEAKER_NAME_MAX_LENGTH,
  type TranscriptDetails,
  type TranscriptSegment,
  type TranscriptSource,
  activeSegmentIndex,
  formatTimestamp,
  hasSpeakers,
  paragraphs,
  sanitizeSpeakerName,
  speakerLabel,
} from "../transcript-model";
import {
  CLIP_ICON_COLUMN,
  CLIP_PLAY_BUTTON,
  CLIPS_TITLE_INSET,
  ClipsIconTile,
} from "./clips-card";
import { FieldLabel } from "./field";
import { Waveform, type WaveformControl } from "./waveform";

const VIEW_TABS = [
  { value: "text", label: "Text" },
  { value: "segments", label: "Segments" },
];

const SPEAKER_COLORS = 5;

type SourceAudio = {
  status: "idle" | "loading" | "missing" | "ready";
  /** Null while a link is renewed. */
  url: string | null;
  peaks: number[] | null;
  durationS: number | null;
};

const NO_AUDIO = { url: null, peaks: null, durationS: null };

function useSourceAudio(source: TranscriptSource | null) {
  const [state, setState] = useState<SourceAudio>({
    status: "idle",
    ...NO_AUDIO,
  });
  const kind = source?.kind ?? null;
  const id = source?.id ?? null;
  const links = useRef(new AudioPlaybackLinks());
  const current = useRef<AbortSignal | null>(null);
  useEffect(() => {
    if (!(kind && id)) {
      setState({ status: "idle", ...NO_AUDIO });
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    current.current = signal;
    // Revoking a signed link instead of an object URL does nothing.
    let url: string | null = null;
    setState({ status: "loading", ...NO_AUDIO });
    openSourceAudio({ kind, id }, links.current, signal)
      .then(async (audio) => {
        url = audio.url;
        if (signal.aborted) {
          URL.revokeObjectURL(url);
          return;
        }
        setState({ status: "ready", ...NO_AUDIO, url });
        const decoded = await audio.decode();
        if (!signal.aborted) setState((prev) => ({ ...prev, ...decoded }));
      })
      .catch(() => {
        if (!signal.aborted) setState({ status: "missing", ...NO_AUDIO });
      });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [kind, id]);

  const { url } = state;
  /** True when the audio failed because its link ran out, and a new one is on its way. */
  const renew = useCallback((): boolean => {
    if (!(kind && id && url)) return false;
    const signal = current.current;
    const renewed = renewSourceLink({ kind, id }, links.current, url);
    if (!renewed) return false;
    const show = (next: Partial<SourceAudio>) => {
      if (!signal?.aborted) setState((prev) => ({ ...prev, ...next }));
    };
    // Unmount first: a link signed in the same second is the same URL, which would not reload.
    show({ url: null });
    renewed.then(
      (next) => show({ url: next }),
      (error: unknown) =>
        show(
          error instanceof AudioApiError && error.status === 404
            ? { status: "missing" }
            : { url },
        ),
    );
    return true;
  }, [kind, id, url]);
  return { ...state, renew };
}

function SpeakerChip({
  id,
  speakers,
  names,
  onRename,
}: Pick<TranscriptDetails, "speakers"> & {
  id: string;
  names: Readonly<Record<string, string>>;
  onRename: (id: string, name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const inputId = useId();
  const label = speakerLabel(id, speakers, names);
  const index = speakers.findIndex((speaker) => speaker.id === id);
  const color = (Math.max(0, index) % SPEAKER_COLORS) + 1;
  const save = () => {
    onRename(id, sanitizeSpeakerName(draft));
    setOpen(false);
  };
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (next) setDraft(names[id] ?? "");
        setOpen(next);
      }}
    >
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          title="Rename speaker"
          aria-label={`Rename ${label}`}
          className="inline-flex max-w-full shrink-0 items-center gap-1.5 rounded-full bg-muted px-2 py-0.5 text-ui-11p5 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <span
            aria-hidden="true"
            className="size-[calc(8px*var(--ui-space-scale,1))] shrink-0 rounded-full"
            style={{ backgroundColor: `var(--chart-${color})` }}
          />
          <span className="min-w-0 truncate">{label}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-64 gap-2 p-3">
        <FieldLabel htmlFor={inputId} className="text-ui-13 font-medium">
          Name
        </FieldLabel>
        <Input
          id={inputId}
          value={draft}
          placeholder={speakers[index]?.label ?? id}
          maxLength={SPEAKER_NAME_MAX_LENGTH}
          autoFocus={true}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              save();
            }
          }}
        />
        <p className="text-ui-12 leading-normal text-muted-foreground">
          Renames every line by this speaker.
        </p>
        <div className="flex justify-end gap-2">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => setOpen(false)}
          >
            Cancel
          </Button>
          <Button type="button" variant="secondary" size="sm" onClick={save}>
            Save
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
}

// An hour has about 1,000 rows, and playback moves the active one every few seconds.
const SegmentRow = memo(function SegmentRow({
  segment,
  rowRef,
  stampClass,
  speakersOn,
  speakers,
  names,
  onRename,
  player,
}: Pick<TranscriptDetails, "speakers"> & {
  segment: TranscriptSegment;
  /** Set on the row being played. */
  rowRef?: Ref<HTMLLIElement>;
  stampClass: string;
  speakersOn: boolean;
  names: Readonly<Record<string, string>>;
  onRename: (id: string, name: string) => void;
  player: RefObject<WaveformControl | null> | null;
}) {
  const current = rowRef !== undefined;
  const stamp = formatTimestamp(segment.start);
  return (
    <li
      ref={rowRef}
      aria-current={current ? "true" : undefined}
      className={cn(
        // No side bar: on a rounded row it reads as a stray edge.
        "flex items-start gap-2 rounded-md px-2 py-1 transition-colors duration-150 motion-reduce:transition-none",
        current && "bg-muted",
      )}
    >
      {player ? (
        <button
          type="button"
          title={`Play from ${stamp}`}
          aria-label={`Play from ${stamp}`}
          onClick={() => player.current?.seek(segment.start, true)}
          className={cn(
            stampClass,
            "rounded-sm text-left underline-offset-2 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
          )}
        >
          {stamp}
        </button>
      ) : (
        <span className={stampClass}>{stamp}</span>
      )}
      <div className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 gap-y-1">
        {speakersOn && segment.speaker ? (
          <SpeakerChip
            id={segment.speaker}
            speakers={speakers}
            names={names}
            onRename={onRename}
          />
        ) : null}
        <p className="min-w-0 flex-1 basis-[calc(160px*var(--ui-space-scale,1))] text-sm leading-relaxed text-foreground">
          {segment.text}
        </p>
      </div>
    </li>
  );
});

export function TranscriptView({
  text,
  details,
  names,
  onRename,
  durationS,
  title,
  meta,
  actions,
}: {
  text: string;
  details: TranscriptDetails;
  names: Readonly<Record<string, string>>;
  onRename: (id: string, name: string) => void;
  durationS: number | null;
  title: ReactNode;
  meta: ReactNode;
  actions: ReactNode;
}) {
  const { segments, speakers, source } = details;
  const view = useAudioTranscribeStore((state) => state.view);
  const audio = useSourceAudio(source);
  const control = useRef<WaveformControl | null>(null);
  const player = audio.status === "ready" ? control : null;
  const position = useRef(0);
  const [active, setActive] = useState(-1);
  const [playing, setPlaying] = useState(false);
  // State only for the row: the position itself changes about four times a second.
  const handlePosition = useCallback(
    (seconds: number, isPlaying: boolean) => {
      position.current = seconds;
      setPlaying(isPlaying);
      setActive(
        isPlaying || seconds > 0 ? activeSegmentIndex(seconds, segments) : -1,
      );
    },
    [segments],
  );
  // A link lasts an hour, so it can run out inside a long recording: play on from there.
  const resume = useRef<{ at: number; play: boolean } | null>(null);
  const handleError = () => {
    const at = position.current;
    if (audio.renew()) resume.current = { at, play: playing };
  };
  useEffect(
    () => () => {
      resume.current = null;
    },
    [source?.id],
  );
  useEffect(() => {
    if (!(audio.url && resume.current)) return;
    const { at, play } = resume.current;
    resume.current = null;
    control.current?.seek(at, play);
  }, [audio.url]);
  const hasSegments = segments.length > 0;
  const speakersOn = hasSpeakers(details);
  const shown = hasSegments ? view : "text";
  // A fixed width in ch keeps rows aligned at any UI size; h:mm:ss needs 7.
  const stampWidth =
    hasSegments && segments[segments.length - 1].start >= 3600
      ? "min-w-[7ch]"
      : "min-w-[5ch]";
  const stampClass = cn(
    "shrink-0 px-1 font-mono text-ui-11p5 tabular-nums text-muted-foreground",
    stampWidth,
  );
  // Without segments the tabs explain themselves on hover, so the note doesn't sit between them and the text.
  const noSegmentsHint =
    "No timestamps in this transcript. Turn on Timestamps with a model that supports them and transcribe again.";
  const tabsHint =
    hasSegments && shown === "segments" && player
      ? "Select a time to play from there."
      : null;
  const activeRow = useRef<HTMLLIElement | null>(null);

  // Only while playing, so reading ahead while paused is never yanked back.
  useEffect(() => {
    if (!playing || active < 0 || shown !== "segments") return;
    activeRow.current?.scrollIntoView({
      block: "nearest",
      behavior: prefersReducedMotion() ? "auto" : "smooth",
    });
  }, [active, playing, shown]);

  const chip = (id: string) => (
    <SpeakerChip
      id={id}
      speakers={speakers}
      names={names}
      onRename={onRename}
    />
  );

  const playable = Boolean(source) && audio.status !== "missing";
  return (
    <>
      <div className="flex items-center gap-3">
        {playable ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={cn(CLIP_PLAY_BUTTON, CLIP_ICON_COLUMN)}
            title={playing ? "Pause" : "Play"}
            aria-label={playing ? "Pause the audio" : "Play the audio"}
            disabled={!audio.url}
            onClick={() => control.current?.toggle()}
          >
            {playing ? (
              <HugeiconsIcon icon={PauseIcon} className="size-4" />
            ) : (
              <PlayIcon className="size-4" />
            )}
          </Button>
        ) : (
          <ClipsIconTile icon={ClosedCaptionIcon} />
        )}
        <div className="grid min-h-[calc(40px*var(--ui-space-scale,1))] min-w-0 flex-1 content-between">
          <p className="truncate text-ui-15 font-medium leading-snug text-foreground">
            {title}
          </p>
          <div className="truncate text-ui-12 text-muted-foreground">{meta}</div>
        </div>
        {actions}
      </div>
      <div className={cn("flex flex-col gap-3", CLIPS_TITLE_INSET)}>
      {!source ? null : audio.status === "missing" ? (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          The audio for this transcript is no longer available. Timestamps still
          export.
        </p>
      ) : (
        <Waveform
          peaks={audio.peaks}
          durationS={audio.durationS ?? durationS}
          src={audio.url}
          onError={handleError}
          label={source.name || "Transcript audio"}
          size="lg"
          hidePlay={true}
          controlRef={control}
          onPositionChange={handlePosition}
        />
      )}
      <div className="flex flex-col gap-3">
        <div className="flex flex-col gap-1.5">
          <span
            className="self-start"
            title={hasSegments ? undefined : noSegmentsHint}
          >
          <PillTabs
            ariaLabel="Transcript view"
            tabs={VIEW_TABS}
            value={shown}
            onValueChange={(next) =>
              useAudioTranscribeStore.setState({
                view: next as TranscriptViewMode,
              })
            }
            disabled={!hasSegments}
            compact={true}
            fit={true}
            className="[&>button]:px-3"
          />
          </span>
          {tabsHint ? (
            <p className="text-ui-12 leading-normal text-muted-foreground">
              {tabsHint}
            </p>
          ) : null}
        </div>
        {shown === "segments" ? (
          <ol className="flex flex-col gap-0.5">
            {segments.map((segment, index) => (
              <SegmentRow
                // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional and never reorder.
                key={index}
                segment={segment}
                rowRef={index === active ? activeRow : undefined}
                stampClass={stampClass}
                speakersOn={speakersOn}
                speakers={speakers}
                names={names}
                onRename={onRename}
                player={player}
              />
            ))}
          </ol>
        ) : speakersOn ? (
          <div className="flex flex-col gap-3">
            {paragraphs(segments).map((paragraph, index) => (
              <div
                // biome-ignore lint/suspicious/noArrayIndexKey: paragraphs are positional and never reorder.
                key={index}
                className="flex flex-col items-start gap-1"
              >
                {paragraph.speaker ? chip(paragraph.speaker) : null}
                <p className="text-sm leading-relaxed text-foreground">
                  {paragraph.text}
                </p>
              </div>
            ))}
          </div>
        ) : (
          <p className="whitespace-pre-wrap text-sm leading-relaxed text-foreground">
            {text}
          </p>
        )}
      </div>
      </div>
    </>
  );
}
