// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  PlusSignIcon,
  LibrariesIcon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactNode,
  type Ref,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import type { LibraryItem } from "@/features/library/api";
import { stopLibraryAudio } from "@/features/library/audio-playback";
import { useLibraryStore } from "@/features/library/store";
import { useNativeFileDrop } from "@/features/native-intents";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip } from "../api";
import { type AudioSourceSelection, clipReference } from "../audio-run-request";
import { formatSeconds } from "../components/waveform-peaks";
import type { AudioSourceStatus } from "../hooks/audio-source-state";
import { recordingSupported, useAudioSource } from "../hooks/use-audio-source";
import { nameOfSource } from "../records/record-name";
import { useElapsed } from "../records/clock";
import { recordKind, recordTitle } from "../records/use-record";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import { useSourceSound } from "../transcript/use-source-sound";
import { clipWorkflow } from "../workflows";
import { ClipArt } from "./clip-list";
import {
  CHOICE,
  FindField,
  LIFTED,
  POPUP,
  POPUP_ROOM,
  PlayDot,
  SOFT,
  STRONG,
  SmallButton,
  Voice,
} from "./look";
import {
  AUDIO_ACCEPT,
  type AudioSourceInputHandle,
  useSourceRecording,
} from "./source-context";
import { PICK, PopupList, popupFocus, popupKeys } from "./popup-list";
import { Wave } from "./wave";

export interface SourceAsk {
  /** Names the box, where another tool can be opened while it is being filled. */
  box?: string;
  title: string;
  line: string;
  file: string;
  first: "file" | "record";
  voice?: boolean;
  read?: string;
}

export function SourceBox({
  ask,
  value,
  onChange,
  onStatus,
  handle,
  clips,
  active,
  seconds,
  problem,
  note,
  compact = false,
  wave = !compact,
  inRow = false,
}: {
  ask: SourceAsk;
  value: AudioSourceSelection | null;
  onChange: (source: AudioSourceSelection | null) => void;
  onStatus: (status: AudioSourceStatus) => void;
  handle: Ref<AudioSourceInputHandle>;
  clips: readonly AudioGalleryClip[];
  active: boolean;
  seconds: number;
  problem?: string | null;
  note?: (seconds: number | null) => string | null;
  compact?: boolean;
  wave?: boolean;
  inRow?: boolean;
}) {
  const source = useAudioSource({
    value,
    onChange,
    maxRecordSeconds: seconds,
    active,
    keep: true,
    box: ask.box,
  });
  const { status } = source;
  const statusChange = useRef(onStatus);
  statusChange.current = onStatus;
  useEffect(() => statusChange.current(status), [status]);
  const input = useRef<HTMLInputElement>(null);
  const card = useRef<HTMLDivElement | null>(null);
  const record = () => {
    stopLibraryAudio();
    void source.startRecording();
  };
  const browse = () => input.current?.click();
  const pick = (next: AudioSourceSelection) => {
    source.dismissError();
    onChange(next);
  };
  const recording = status.phase === "recording";
  useEffect(() => {
    if (!(inRow && recording)) return;
    useSourceRecording.setState({ on: true });
    return () => useSourceRecording.setState({ on: false });
  }, [inRow, recording]);
  useImperativeHandle(handle, () => ({
    focus: () => card.current?.querySelector("button")?.focus(),
    browse,
    pick,
    markExpired: source.expire,
    record,
    stop: source.stopRecording,
  }));
  const { ref, dragging, dragHandlers } = useNativeFileDrop({
    onFiles: ([file]) => file && void source.pickFile(file),
    accept: AUDIO_ACCEPT,
    multiple: false,
    disabled: !active || status.phase === "recording",
  });
  const gone = status.phase === "error" || status.phase === "expired";
  const ways = [
    <button
      key="file"
      type="button"
      onClick={browse}
      className={ask.first === "file" ? STRONG : SOFT}
    >
      <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} />
      {ask.file}
    </button>,
    recordingSupported() && (
      <button
        key="mic"
        type="button"
        onClick={record}
        className={ask.first === "record" ? STRONG : SOFT}
      >
        <MicIcon />
        Record
      </button>
    ),
  ];
  return (
    <div
      ref={(element) => {
        card.current = element;
        ref(element);
      }}
      {...dragHandlers}
      className="relative"
    >
      <input
        ref={input}
        type="file"
        accept={AUDIO_ACCEPT}
        aria-label={ask.title}
        tabIndex={-1}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void source.pickFile(file);
        }}
      />
      {status.phase === "recording" ? (
        <Recording
          since={status.startedAt}
          read={ask.read}
          onStop={source.stopRecording}
          onDrop={source.clear}
        />
      ) : status.phase === "uploading" ? (
        <Adding
          name={nameOfSource({ kind: "input", name: status.name })}
          progress={status.progress}
          onCancel={source.clear}
        />
      ) : value && !gone ? (
        <Chosen
          value={value}
          problem={problem ?? null}
          note={note}
          onClear={source.clear}
          wave={wave}
        />
      ) : (
        <AddHere
          title={ask.title}
          line={ask.line}
          problem={
            status.phase === "error"
              ? status.message
              : status.phase === "expired"
                ? "That recording is no longer kept here. Add it again."
                : null
          }
          dragging={dragging}
          slim={compact}
          onPress={inRow ? browse : undefined}
        >
          {!inRow && (
            <>
              {ask.first === "file" ? ways : ways.reverse()}
              <PickSound
                clips={clips}
                voices={ask.voice === true}
                onPick={pick}
              />
            </>
          )}
        </AddHere>
      )}
    </div>
  );
}

const WAY = cn(SOFT, LIFTED);

export function AddHere({
  title,
  line,
  problem,
  dragging,
  slim = false,
  disabled = false,
  onPress,
  children,
}: {
  title: string;
  line: string;
  problem: string | null;
  dragging: boolean;
  slim?: boolean;
  disabled?: boolean;
  onPress?: () => void;
  children?: ReactNode;
}) {
  return (
    <div
      className={cn(
        "@container/add relative grid justify-items-center gap-4 rounded-[20px] border-[1.5px] border-dashed px-3 text-center transition-colors",
        slim ? "py-5" : "py-9",
        dragging
          ? "border-primary bg-primary/8"
          : cn("border-muted-foreground/35", onPress && !disabled && "hover:border-muted-foreground/60 hover:bg-wash-3"),
      )}
    >
      {onPress && (
        <button
          type="button"
          aria-label={addTitle(title)}
          disabled={disabled}
          onClick={onPress}
          className="absolute inset-0 cursor-pointer rounded-[19px] outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default"
        />
      )}
      <div className="pointer-events-none grid gap-1">
        <p className={cn("font-heading font-medium", slim ? "text-ui-16" : "text-ui-18")}>
          {dragging ? (
            "Drop it here"
          ) : (
            <>
              <span className="pointer-coarse:hidden">{title}</span>
              <span className="hidden pointer-coarse:inline">{addTitle(title)}</span>
            </>
          )}
        </p>
        <p
          role={problem ? "alert" : undefined}
          className={cn(
            "max-w-[46ch] text-balance text-ui-14",
            problem ? "text-destructive" : "text-muted-foreground",
          )}
        >
          {problem ?? line}
        </p>
      </div>
      {children && (
        <div className="flex w-full flex-wrap justify-center gap-2">{children}</div>
      )}
    </div>
  );
}

export function Adding({
  name,
  progress,
  onCancel,
}: { name: string; progress: number | null; onCancel: () => void }) {
  return (
    <div className="flex items-center gap-3.5 rounded-[20px] bg-wash-4 p-3">
      <span
        aria-hidden={true}
        className="simple-shimmer size-11 shrink-0 rounded-[15px]"
      />
      <span className="grid min-w-0 flex-1 gap-0.5">
        <span className="truncate text-ui-15 font-medium">{name}</span>
        <span className="truncate text-ui-13 tabular-nums text-muted-foreground">
          {progress === null
            ? "Adding it"
            : `Adding it, ${Math.round(progress * 100)}%`}
        </span>
      </span>
      <SmallButton icon={Cancel01Icon} label="Cancel" onClick={onCancel} />
    </div>
  );
}

const PRECIOUS_MS = 20_000;

export function ThrowAway({
  since,
  onDrop,
  ...button
}: Pick<ComponentProps<"button">, "className" | "disabled"> & {
  since: number | null;
  onDrop: () => void;
}) {
  const [asked, setAsked] = useState(false);
  useEffect(() => {
    if (!asked) return;
    const timer = setTimeout(() => setAsked(false), 4000);
    return () => clearTimeout(timer);
  }, [asked]);
  return (
    <button
      type="button"
      aria-live="polite"
      onClick={() => {
        if (asked || (since !== null && Date.now() - since < PRECIOUS_MS)) onDrop();
        else setAsked(true);
      }}
      {...button}
    >
      {asked ? "Sure? Press again" : "Throw it away"}
    </button>
  );
}

function Recording({
  since,
  read,
  onStop,
  onDrop,
}: {
  since: number;
  read?: string;
  onStop: () => void;
  onDrop: () => void;
}) {
  return (
    <div className="grid justify-items-center gap-4 rounded-[20px] bg-wash-4 px-5 py-8 text-center">
      <p className="flex items-center gap-2.5 font-heading text-ui-20 font-medium tabular-nums">
        <span
          aria-hidden={true}
          className="size-2.5 animate-pulse rounded-full bg-destructive"
        />
        {formatSeconds(useElapsed(since))}
      </p>
      <p className="max-w-[46ch] text-balance text-ui-15 leading-snug text-muted-foreground">
        {read ? (
          <>
            Read this out loud:{" "}
            <q className="text-foreground">{read}</q>
          </>
        ) : (
          "Listening. Press Done when you are finished."
        )}
      </p>
      <div className="flex gap-2">
        <button
          type="button"
          // biome-ignore lint/a11y/noAutofocus: the button that began it is gone
          autoFocus={true}
          onClick={onStop}
          className={STRONG}
        >
          Done
        </button>
        <ThrowAway since={since} onDrop={onDrop} className={WAY} />
      </div>
    </div>
  );
}

export function Chosen({
  value,
  problem = null,
  note,
  onClear,
  wave = true,
}: {
  value: AudioSourceSelection;
  problem?: string | null;
  note?: (seconds: number | null) => string | null;
  onClear: (() => void) | null;
  wave?: boolean;
}) {
  const audio = useSourceSound(value, value.durationS ?? null);
  const name = nameOfSource(value);
  const said = problem ?? note?.(audio.length) ?? null;
  return (
    <div className="grid gap-2">
      <div className="flex items-center gap-3.5 rounded-[20px] bg-wash-4 p-3">
        <PlayDot
          playing={audio.playing}
          name={name}
          size={44}
          disabled={!audio.toggle}
          onClick={audio.toggle ?? undefined}
        />
        <span
          className={cn(
            "grid min-w-0 gap-0.5",
            wave ? "w-[38%] shrink-0 max-sm:flex-1" : "flex-1",
          )}
        >
          <span className="truncate text-ui-15 font-medium">{name}</span>
          <span className="truncate text-ui-13 tabular-nums text-muted-foreground">
            {formatSeconds(audio.length)}
          </span>
        </span>
        {wave && (
          <Wave
            sound={audio.sound}
            length={audio.length}
            loaded={audio.loaded}
            playing={audio.playing}
            height={36}
            name={name}
            onSeek={audio.toggle ? audio.jump : undefined}
            className="flex-1 max-sm:hidden"
          />
        )}
        {onClear && (
          <SmallButton
            icon={Cancel01Icon}
            label="Use something else"
            onClick={onClear}
          />
        )}
      </div>
      {said && (
        <p
          role={problem ? "alert" : undefined}
          className={cn(
            "px-1.5 text-pretty text-ui-13",
            problem ? "text-destructive" : "text-muted-foreground",
          )}
        >
          {said}
        </p>
      )}
    </div>
  );
}

/** What a press does, and all there is on a touch screen: "Add a song". */
export const addTitle = (title: string) =>
  title.replace(/^Drop (.+) here$/, "Add $1");

const MANY = 6;
/** Older ones are found by name. */
const MOST = 200;

export function PickSound({
  clips,
  voices: voiceFirst,
  label = voiceFirst ? "A voice you have" : "Add from library",
  disabled = false,
  className,
  onPick,
}: {
  clips: readonly AudioGalleryClip[];
  voices: boolean;
  label?: string;
  disabled?: boolean;
  className?: string;
  onPick: (source: AudioSourceSelection) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const voices = useAudioVoicesStore((state) => state.voices);
  const refresh = useAudioVoicesStore((state) => state.refresh);
  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);
  const items = useLibraryStore((state) => state.items);
  const byId = useMemo(
    () => new Map(items.map((item) => [item.id, item])),
    [items],
  );
  const words = query.trim().toLowerCase();
  const rows = (open ? clips : [])
    .map((clip) => ({ clip, item: byId.get(`audio:${clip.id}`) }))
    .filter((row): row is { clip: AudioGalleryClip; item: LibraryItem } =>
      Boolean(row.item),
    )
    .map(({ clip, item }) => ({
      clip,
      item,
      title: recordTitle(item),
      line: `${recordKind(item, [item])} · ${formatSeconds(clip.duration_s)}`,
    }))
    .filter(({ title, line }) =>
      `${title} ${line}`.toLowerCase().includes(words),
    )
    .slice(0, MOST);
  const kept = voiceFirst
    ? voices.filter(({ name }) => name.toLowerCase().includes(words))
    : [];
  const pick = (source: AudioSourceSelection) => {
    setOpen(false);
    onPick(source);
  };
  if (clips.length === 0 && (!voiceFirst || voices.length === 0)) return null;
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          title={label}
          disabled={disabled}
          className={cn(SOFT, className)}
        >
          <HugeiconsIcon
            icon={voiceFirst ? UserMultipleIcon : LibrariesIcon}
            strokeWidth={1.75}
          />
          <span>{label}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="center"
        sideOffset={8}
        collisionPadding={POPUP_ROOM}
        onOpenAutoFocus={popupFocus}
        onKeyDown={popupKeys}
        className={cn(
          POPUP,
          "max-h-[min(26rem,var(--radix-popover-content-available-height))] w-[min(22rem,calc(100vw-2rem))]",
        )}
      >
        {clips.length + (voiceFirst ? voices.length : 0) > MANY && (
          <FindField label="Search" value={query} onChange={setQuery} />
        )}
        <PopupList role="list" aria-label={label}>
          {kept.map((voice) => (
            <div role="listitem" key={voice.id}>
              <button
                type="button"
                {...PICK}
                className={CHOICE}
                onClick={() =>
                  pick({
                    kind: "voice",
                    id: voice.id,
                    name: voice.name,
                    durationS: voice.duration_s,
                    transcript: voice.transcript,
                    language: voice.language,
                  })
                }
              >
                <Voice name={voice.name} size={36} />
                <Names title={voice.name} line={voice.description || "Your voice"} />
              </button>
            </div>
          ))}
          {rows.map(({ clip, item, title, line }) => (
            <div role="listitem" key={clip.id}>
              <button
                type="button"
                {...PICK}
                className={CHOICE}
                onClick={() =>
                  pick(clipReference({ ...clip, workflow: clipWorkflow(clip) }))
                }
              >
                <ClipArt item={item} size={36} />
                <Names title={title} line={line} />
              </button>
            </div>
          ))}
          {rows.length + kept.length === 0 && (
            <div className="px-3 py-4 text-ui-14 text-muted-foreground">
              Nothing by that name.
            </div>
          )}
        </PopupList>
      </PopoverContent>
    </Popover>
  );
}

function Names({ title, line }: { title: string; line: string }) {
  return (
    <span className="grid min-w-0 flex-1">
      <span className="truncate text-ui-14 font-medium">{title}</span>
      <span className="truncate text-ui-13 text-muted-foreground">{line}</span>
    </span>
  );
}

