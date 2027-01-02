// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock01Icon,
  EarIcon,
  QuoteUpIcon,
  SmileIcon,
  TextAlignLeft01Icon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  type RefObject,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { PanelSlider } from "@/features/create";
import { readLastPrompt, saveLastPrompt } from "@/lib/last-prompt";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip } from "../api";
import {
  type AudioSourceSelection,
  EDIT_SOURCE_MAX_SECONDS,
  referenceLengthNote,
  sourceLengthNote,
} from "../audio-run-request";
import { countChanges, diffSegments } from "../edit-diff";
import {
  CLONE_REFERENCE_TEXT_FIELD_ID,
  type CloneGeneration,
} from "../hooks/use-clone-generation";
import {
  CONVERT_SOURCE_TEXT_FIELD_ID,
  type ConvertGeneration,
} from "../hooks/use-convert-generation";
import type { EditGeneration } from "../hooks/use-edit-generation";
import type { MusicGeneration } from "../hooks/use-music-generation";
import type { SeparateGeneration } from "../hooks/use-separate-generation";
import { LengthField } from "../components/length-field";
import { LyricsEditor } from "../components/lyrics-editor";
import type { MarkMenu } from "../components/mark-menu";
import { USUAL_SECONDS } from "../music/length";
import {
  exampleLyrics,
  wantedDuration,
} from "../music/music-policy";
import type { MusicEditDraft } from "../music/music-types";
import {
  EDIT_CHANGES_FIELD_ID,
  EDIT_TRANSCRIPT_FIELD_ID,
  adoptEditSource,
} from "../hooks/use-edit-generation";
import { SEPARATE_MAX_SECONDS } from "../separate-policy";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioConvertStore } from "../stores/audio-convert-store";
import { replaceEditDraft, useAudioEditStore } from "../stores/audio-edit-store";
import { useAudioMusicStore } from "../stores/audio-music-store";
import { useAudioSeparateStore } from "../stores/audio-separate-store";
import { formatSeconds } from "../components/waveform-peaks";
import { Chip, WriteField } from "./box";
import { LINK, Pick, SOFT, Voice } from "./look";
import { SongChange } from "./song-change";
import { type SourceAsk, SourceBox } from "./source-box";

const LYRICS_FIELD = "music-lyrics";
const PUT_AWAY = "audio:music:put-away";
const READ_ALOUD =
  "The tide was out and the boats lay on their sides, waiting for someone to bring the water back.";

const ASKS = {
  clone: {
    box: "clone",
    title: "Whose voice?",
    line: "Ten seconds of clear speech is enough. Only copy a voice you may use.",
    file: "Choose a file",
    first: "record",
    voice: true,
    read: READ_ALOUD,
  },
  convert: {
    box: "convert",
    title: "Drop a recording here",
    line: "Someone talking or singing, up to five minutes.",
    file: "Choose a file",
    first: "file",
  },
  target: {
    box: "target",
    title: "And the new voice?",
    line: "A few seconds is enough.",
    file: "Choose a file",
    first: "record",
    voice: true,
    read: READ_ALOUD,
  },
  edit: {
    box: "edit",
    title: "Drop a recording here",
    line: `One person talking, up to ${EDIT_SOURCE_MAX_SECONDS} seconds.`,
    file: "Choose a file",
    first: "file",
  },
  separate: {
    box: "separate",
    title: "Drop a song here",
    line: "Up to ten minutes.",
    file: "Choose a song",
    first: "file",
  },
  clean: {
    box: "separate",
    title: "Drop a noisy recording here",
    line: "Up to ten minutes.",
    file: "Choose a file",
    first: "file",
  },
} as const satisfies Record<string, SourceAsk>;

export interface SimpleVoice {
  name: string | null;
  list: ReactNode;
}

interface Shared {
  clips: readonly AudioGalleryClip[];
  active: boolean;
}

export interface Listener {
  ready: boolean;
  arriving: boolean;
  onGet: () => void;
}

type Transcriber = EditGeneration["transcriber"];

function useListening({
  transcriber: { transcribe },
  source,
  listener: { ready, onGet },
  empty,
}: {
  transcriber: Transcriber;
  source: AudioSourceSelection;
  listener: Listener;
  empty: boolean;
}) {
  const wanted = useRef(false);
  useEffect(() => {
    if (!(ready && wanted.current)) return;
    wanted.current = false;
    if (empty) void transcribe(source);
  }, [ready, empty, source, transcribe]);
  return () => {
    if (ready) return void transcribe(source);
    wanted.current = true;
    onGet();
  };
}

function ListenForMe({
  transcriber,
  source,
  listener,
  empty,
}: {
  transcriber: Transcriber;
  source: AudioSourceSelection;
  listener: Listener;
  empty: boolean;
}) {
  const { ready, arriving } = listener;
  const start = useListening({ transcriber, source, listener, empty });
  if (transcriber.transcribing) return null;
  if (!ready && arriving)
    return (
      <span role="status">Getting a model that listens.</span>
    );
  if (!ready)
    return (
      <span>
        Or{" "}
        <button
          type="button"
          onClick={start}
          className={LINK}
        >
          get a model that listens
        </button>{" "}
        and types it for you.
      </span>
    );
  return (
    <span>
      {transcriber.error && `${transcriber.error} `}
      <button type="button" onClick={start} className={LINK}>
        {empty ? "Listen and type it for me" : "Listen again"}
      </button>
    </span>
  );
}

function WordsAsked({
  id,
  value,
  onChange,
  placeholder,
  transcriber,
  source,
  listener,
}: {
  id: string;
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  transcriber: Transcriber;
  source: AudioSourceSelection;
  listener: Listener;
}) {
  return (
    <div className="grid gap-1 rounded-[20px] bg-wash-4 p-3">
      <WriteField
        id={id}
        label="What the recording says"
        value={value}
        onChange={onChange}
        rows={1}
        placeholder={placeholder}
      />
      <p className="px-1.5 text-ui-13 text-muted-foreground">
        {transcriber.transcribing ? (
          "Listening to what it says"
        ) : (
          <ListenForMe
            transcriber={transcriber}
            source={source}
            listener={listener}
            empty={value.trim() === ""}
          />
        )}
      </p>
    </div>
  );
}

export function SpeechBox({
  text,
  onText,
  box,
  marks,
}: {
  text: string;
  onText: (text: string) => void;
  box: RefObject<HTMLTextAreaElement | null>;
  marks: MarkMenu;
}) {
  return (
    <>
      <WriteField
        label="Text"
        value={text}
        onChange={onText}
        placeholder="Type or paste what to say"
        handle={box}
        field={marks.field}
      />
      {marks.menu}
    </>
  );
}

export function CloneBox({
  clone,
  text,
  onText,
  listener,
  clips,
  active,
}: Shared & {
  clone: CloneGeneration;
  listener: Listener;
  text: string;
  onText: (text: string) => void;
}) {
  return (
    <>
      <SourceBox
        inRow={true}
        ask={ASKS.clone}
        value={clone.reference}
        onChange={useAudioCloneStore.getState().adoptReference}
        onStatus={clone.setReferenceStatus}
        handle={clone.referenceHandle}
        clips={clips}
        active={active}
        seconds={300}
        note={referenceLengthNote}
      />
      {clone.reference && (
        <WriteField
          label="Text"
          value={text}
          onChange={onText}
          rows={2}
          placeholder="Type what this voice should say"
        />
      )}
      {clone.reference && clone.transcriptField === "required" && (
        <WordsAsked
          id={CLONE_REFERENCE_TEXT_FIELD_ID}
          value={clone.referenceText}
          onChange={useAudioCloneStore.getState().setReferenceText}
          placeholder="This model also wants the words in the recording"
          transcriber={clone.transcriber}
          source={clone.reference}
          listener={listener}
        />
      )}
    </>
  );
}

export function DesignBox({
  text,
  onText,
}: { text: string; onText: (text: string) => void }) {
  return (
    <WriteField
      label="How the voice sounds"
      value={text}
      onChange={onText}
      placeholder="Who is talking? Their age, their mood, where they are from"
    />
  );
}

export function EditBox({
  edit,
  listener,
  fixing,
  onFixing: setFixing,
  clips,
  active,
}: Shared & {
  edit: EditGeneration;
  listener: Listener;
  fixing: boolean;
  onFixing: (fixing: boolean) => void;
}) {
  const { transcript, edited, transcriber, source, adapter, mode, delivery } = edit;
  const store = useAudioEditStore.getState();
  const replacedSource = useRef<AudioSourceSelection | null>(null);
  useEffect(() => {
    if (source) replacedSource.current = null;
  }, [source]);
  const captureReplacement = () => {
    const draft = useAudioEditStore.getState();
    // Source is already cleared after X, a retry or a second pick.
    const last = draft.source ?? replacedSource.current;
    const previous = last && (!draft.transcriptFor || draft.transcriptFor === last.id) ? last : null;
    return (next: AudioSourceSelection) => {
      replacedSource.current = null;
      const same = previous?.kind === next.kind && previous.id === next.id;
      if (same && !useAudioEditStore.getState().source) {
        draft.setSource(next);
        return;
      }
      replaceEditDraft(() => adoptEditSource(next), { ...draft, source: previous });
    };
  };
  const segments = useMemo(
    () => diffSegments(transcript, edited),
    [transcript, edited],
  );
  const changes = countChanges(transcript, edited);
  const listening = transcriber.transcribing;
  const asking = !listening && (fixing || transcript.trim() === "");
  const range = adapter?.delivery ?? null;
  return (
    <>
      <SourceBox
        inRow={true}
        ask={ASKS.edit}
        value={source}
        onChange={(next) => {
          if (next) captureReplacement()(next);
          else {
            replacedSource.current = useAudioEditStore.getState().source ?? replacedSource.current;
            adoptEditSource(null);
          }
        }}
        onUploadStart={captureReplacement}
        onStatus={edit.setSourceStatus}
        handle={edit.sourceHandle}
        clips={clips}
        active={active}
        seconds={EDIT_SOURCE_MAX_SECONDS}
      />
      {source && range && (
        <div role="group" aria-label="What to change" className="flex flex-wrap gap-1.5">
          {(["words", "delivery"] as const).map((one) => (
            <Pick key={one} on={mode === one} onClick={() => store.setMode(one)}>
              {one === "words" ? "What is said" : "How it is said"}
            </Pick>
          ))}
        </div>
      )}
      {source &&
        (range && mode === "delivery" ? (
          <div className="grid gap-4 rounded-[20px] bg-wash-4 p-4">
            <PanelSlider
              label="Speed"
              value={delivery.speed}
              min={range.speed[0]}
              max={range.speed[1]}
              step={range.speed[2]}
              initial={1}
              onChange={(speed) => store.setDelivery({ speed })}
            />
            <PanelSlider
              label="Higher voice"
              hint="This model can make a voice higher, not lower."
              value={delivery.pitchSteps}
              min={0}
              max={range.pitchSteps[1]}
              step={1}
              initial={0}
              onChange={(pitchSteps) => store.setDelivery({ pitchSteps })}
            />
          </div>
        ) : listening ? (
          <p
            role="status"
            className="simple-shimmer mx-1.5 w-max rounded-full px-3 py-1 text-ui-14"
          >
            Listening to what it says
          </p>
        ) : asking ? (
          <div className="grid gap-2">
            <WriteField
              id={EDIT_TRANSCRIPT_FIELD_ID}
              label="What it says now"
              value={transcript}
              onChange={(next) => {
                setFixing(true);
                store.setTranscript(next, source.id, "manual");
              }}
              rows={2}
              placeholder="Type what the recording says now, word for word"
            />
            {(transcriber.error || listener.arriving) && (
              <p role="status" className="px-1.5 text-pretty text-ui-13 text-muted-foreground">
                {transcriber.error || "Getting a model that listens."}
              </p>
            )}
          </div>
        ) : (
          <div className="grid gap-2">
            <WriteField
              id={EDIT_CHANGES_FIELD_ID}
              label="What it should say"
              value={edited}
              onChange={store.setEdited}
              rows={2}
              handle={edit.changesRef}
              placeholder="Type what it should say"
            />
            {changes !== null && changes > 0 && segments && (
              <p className="px-1.5 text-pretty text-ui-14 leading-relaxed text-muted-foreground">
                {segments.map((segment, i) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: rebuilt on every change
                  <span key={i}>
                    {i > 0 && " "}
                    {segment.kind === "insert" ? (
                      <ins className="rounded-md bg-primary/20 px-1 text-foreground no-underline">
                        {segment.text}
                      </ins>
                    ) : segment.kind === "delete" ? (
                      <del>{segment.text}</del>
                    ) : (
                      segment.text
                    )}
                  </span>
                ))}
              </p>
            )}
          </div>
        ))}
    </>
  );
}

const intoField = (id: string) =>
  requestAnimationFrame(() => document.getElementById(id)?.focus());

export function EditChips({
  edit: { source, transcript, transcriber },
  listener,
  fixing,
  onFixing,
}: {
  edit: EditGeneration;
  listener: Listener;
  fixing: boolean;
  onFixing: (fixing: boolean) => void;
}) {
  const empty = transcript.trim() === "";
  if (!source || transcriber.transcribing) return null;
  if (!(empty || fixing))
    return (
      <button
        type="button"
        aria-label="It heard this wrong"
        title="Put right what the recording says now"
        onClick={() => {
          onFixing(true);
          intoField(EDIT_TRANSCRIPT_FIELD_ID);
        }}
        className={cn(SOFT, BARE.narrow)}
      >
        <HugeiconsIcon icon={EarIcon} strokeWidth={1.75} />
        <span>It heard this wrong</span>
      </button>
    );
  return (
    <>
      {!empty && (
        <button
          type="button"
          aria-label="The words are right"
          title="Go on and change them"
          onClick={() => {
            onFixing(false);
            intoField(EDIT_CHANGES_FIELD_ID);
          }}
          className={cn(SOFT, BARE.narrow)}
        >
          <HugeiconsIcon icon={Tick02Icon} />
          <span>The words are right</span>
        </button>
      )}
      <ListenChip
        transcriber={transcriber}
        source={source}
        listener={listener}
        empty={empty}
        onStart={() => onFixing(false)}
      />
    </>
  );
}

function ListenChip({
  transcriber,
  source,
  listener,
  empty,
  onStart,
}: {
  transcriber: Transcriber;
  source: AudioSourceSelection;
  listener: Listener;
  empty: boolean;
  onStart: () => void;
}) {
  const start = useListening({ transcriber, source, listener, empty });
  const says = empty ? "Type it for me" : "Listen again";
  return (
    <button
      type="button"
      aria-label={says}
      title={
        listener.ready
          ? "Listens to the recording and writes it down"
          : "Gets a model that listens first"
      }
      disabled={!listener.ready && listener.arriving}
      onClick={() => {
        if (listener.ready) onStart();
        start();
      }}
      className={cn(SOFT, BARE.narrow)}
    >
      <HugeiconsIcon icon={EarIcon} strokeWidth={1.75} />
      <span>{says}</span>
    </button>
  );
}

export function ConvertBox({
  convert,
  listener,
  clips,
  active,
}: Shared & { convert: ConvertGeneration; listener: Listener }) {
  const store = useAudioConvertStore.getState();
  const { caps, source, target, builtinVoice } = convert;
  const sourceSeconds = caps?.source_max_seconds ?? 300;
  return (
    <>
      <SourceBox
        inRow={true}
        ask={ASKS.convert}
        value={source}
        onChange={store.setSource}
        onStatus={convert.setSourceStatus}
        handle={convert.sourceHandle}
        clips={clips}
        active={active}
        seconds={sourceSeconds}
        note={sourceLengthNote(sourceSeconds)}
      />
      {source &&
        (caps?.target === "builtin" ? (
          <div className="flex items-center gap-3 rounded-[20px] bg-wash-4 p-3">
            <span className="flex-1 pl-1.5 font-heading text-ui-16 font-medium">
              And the new voice?
            </span>
            <Select value={builtinVoice} onValueChange={store.setBuiltinVoice}>
              <SelectTrigger aria-label="The new voice" className="w-52 rounded-full">
                <SelectValue placeholder="Choose a voice" />
              </SelectTrigger>
              <SelectContent className="create-menu">
                {caps.builtin_voices.map(({ id, label }) => (
                  <SelectItem key={id} value={id}>
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        ) : (
          <SourceBox
            inRow={true}
            ask={ASKS.target}
            value={target}
            onChange={store.setTarget}
            onStatus={convert.setTargetStatus}
            handle={convert.targetHandle}
            clips={clips}
            active={active}
            seconds={30}
            note={referenceLengthNote}
            compact={true}
          />
        ))}
      {source && convert.style === "target" && (
        <WordsAsked
          id={CONVERT_SOURCE_TEXT_FIELD_ID}
          value={convert.sourceText}
          onChange={store.setSourceText}
          placeholder="To speak in the new voice's manner, it wants the words too"
          transcriber={convert.transcriber}
          source={source}
          listener={listener}
        />
      )}
    </>
  );
}

export function SeparateBox({
  separate,
  clean,
  clips,
  active,
}: Shared & { separate: SeparateGeneration; clean: boolean }) {
  const { source } = separate;
  const long =
    source?.durationS != null && source.durationS > SEPARATE_MAX_SECONDS + 0.5;
  return (
    <>
      <SourceBox
        inRow={true}
        ask={clean ? ASKS.clean : ASKS.separate}
        value={source}
        onChange={useAudioSeparateStore.getState().setSource}
        onStatus={separate.setSourceStatus}
        handle={separate.sourceHandle}
        clips={clips}
        active={active}
        seconds={SEPARATE_MAX_SECONDS}
        problem={
          long
            ? `This one is ${formatSeconds(source.durationS)} long. Ten minutes is the most it takes.`
            : null
        }
      />
      {source && !long && separate.cpuWarning && (
        <p className="px-1.5 text-pretty text-ui-13 text-muted-foreground">
          {separate.cpuWarning}
        </p>
      )}
    </>
  );
}

type Lyrics = ReturnType<typeof useLyrics>;

export function useLyrics({
  rule,
  lyrics,
  onLyrics,
}: {
  rule: MusicGeneration["rule"];
  lyrics: string;
  onLyrics: (lyrics: string) => void;
}) {
  const [writing, setWriting] = useState(false);
  const typed = useRef(false);
  useEffect(() => {
    if (!typed.current && lyrics === "") setWriting(false);
    typed.current = false;
  }, [lyrics]);
  const needed = rule?.lyrics === "required";
  const shown = writing || needed || lyrics.trim() !== "";
  const write = (next: string) => {
    typed.current = next !== lyrics;
    setWriting(true);
    onLyrics(next);
  };
  return {
    text: lyrics,
    shown,
    needed,
    write,
    toggle: () => {
      if (shown) {
        saveLastPrompt(PUT_AWAY, lyrics);
        setWriting(false);
        onLyrics("");
        return;
      }
      write(readLastPrompt(PUT_AWAY));
      setTimeout(() => document.getElementById(LYRICS_FIELD)?.focus());
    },
  };
}

const patchChange = (patch: Partial<MusicEditDraft>) =>
  useAudioMusicStore.getState().patchDraft("edit", patch);

export function MusicBox({
  music,
  text,
  onText,
  lyrics,
  clips,
  active,
}: Shared & {
  music: MusicGeneration;
  text: string;
  onText: (text: string) => void;
  lyrics: Lyrics | null;
}) {
  const { rule } = music;
  if (rule?.id === "edit")
    return (
      <SongChange
        rule={rule}
        draft={music.edit}
        onChange={patchChange}
        onStatus={music.setSourceStatus}
        handle={music.sourceHandle}
        clips={clips}
        active={active}
      />
    );
  return (
    <>
      <WriteField
        label={lyrics ? "The music" : "The sound"}
        value={text}
        onChange={onText}
        rows={lyrics?.shown ? 2 : 3}
        placeholder={
          lyrics === null
            ? "Describe the sound, and where it is heard"
            : lyrics.shown
              ? "Describe the song: its mood, its instruments, who sings"
              : "Describe the music: its mood and its instruments"
        }
      />
      {lyrics?.shown && (
        <LyricsEditor
          id={LYRICS_FIELD}
          value={lyrics.text}
          onChange={lyrics.write}
          sectionCase={rule?.section_case ?? "lower"}
          placeholder={exampleLyrics(
            rule?.section_case ?? "lower",
            "Morning light through the pines…\n\n…",
          )}
        />
      )}
    </>
  );
}

export const BARE = {
  wide:
    "@max-[48rem]/composer:w-9 @max-[48rem]/composer:px-0 @max-[48rem]/composer:[&>:last-child]:hidden",
  middle:
    "@max-[41rem]/composer:w-9 @max-[41rem]/composer:px-0 @max-[41rem]/composer:[&>:last-child]:hidden",
  narrow:
    "@max-[34rem]/composer:w-9 @max-[34rem]/composer:px-0 @max-[34rem]/composer:[&>:last-child]:hidden",
  phone:
    "@max-[25rem]/composer:w-9 @max-[25rem]/composer:px-0 @max-[25rem]/composer:[&>:last-child]:hidden",
  small:
    "@max-[19rem]/composer:w-9 @max-[19rem]/composer:px-0 @max-[19rem]/composer:[&>:last-child]:hidden",
} as const;

export function LyricsChip({ lyrics }: { lyrics: Lyrics }) {
  if (lyrics.needed) return null;
  return (
    <Pick
      on={lyrics.shown}
      aria-label="Lyrics"
      title={lyrics.shown ? "Leave the lyrics out" : "Write the lyrics"}
      onClick={lyrics.toggle}
      className={BARE.middle}
    >
      <HugeiconsIcon icon={TextAlignLeft01Icon} strokeWidth={1.75} />
      <span>Lyrics</span>
    </Pick>
  );
}

export interface SpeechHint {
  label: string;
  title: string;
  voice: string | null;
  run: () => void;
}

export function SpeechHintBanner({ hint }: { hint: SpeechHint | null }) {
  if (!hint) return null;
  const voice = hint.voice?.trim() || null;
  return (
    <div className="simple-in flex min-w-0 items-center justify-between gap-2.5 rounded-[14px] bg-wash-4 py-2 ps-3 pe-2.5 text-ui-13p5 text-foreground @max-[27rem]/composer:flex-wrap">
      <span className="flex min-w-0 flex-1 items-center gap-2 @max-[27rem]/composer:basis-full">
        {voice ? (
          <Voice name={voice} size={24} />
        ) : (
          <HugeiconsIcon
            icon={UserMultipleIcon}
            strokeWidth={1.8}
            className="size-4 shrink-0 text-muted-foreground"
          />
        )}
        <span role="status" dir="auto" title={hint.title} className="truncate">
          {hint.title}
        </span>
      </span>
      <button
        type="button"
        title={hint.label}
        onClick={hint.run}
        className="inline-flex min-h-[calc(30px*var(--ui-space-scale,1))] max-w-[45%] min-w-0 shrink-0 cursor-pointer items-center justify-center rounded-full bg-foreground px-3 py-1 text-ui-12p5 font-medium text-background outline-none transition-opacity [-webkit-tap-highlight-color:transparent] hover:opacity-88 focus-visible:ring-2 focus-visible:ring-ring @max-[27rem]/composer:max-w-full"
      >
        <span dir="auto" className="truncate">
          {hint.label}
        </span>
      </button>
    </div>
  );
}

export function MannerChip({ says, onClear }: { says: string; onClear: () => void }) {
  return (
    <Chip
      label={`Style, ${says}`}
      className={BARE.narrow}
      content={
        <div className="grid max-w-72 justify-items-start gap-3 p-1">
          <p className="min-w-0 max-w-full text-pretty text-ui-14 leading-snug [overflow-wrap:anywhere]">“{says}”</p>
          <button type="button" onClick={onClear} className={cn(SOFT, "h-8 text-ui-13")}>
            Remove
          </button>
        </div>
      }
    >
      <HugeiconsIcon icon={QuoteUpIcon} strokeWidth={1.75} />
      <span>Style</span>
    </Chip>
  );
}

export function MoodsChip({ onPress }: { onPress: () => void }) {
  return (
    <button
      type="button"
      aria-label="Moods"
      title="Laugh, whisper, sigh. Or type [ anywhere in the text"
      onPointerDown={(event) => event.preventDefault()}
      onClick={onPress}
      className={cn(SOFT, BARE.narrow)}
    >
      <HugeiconsIcon icon={SmileIcon} strokeWidth={1.75} />
      <span>Moods</span>
    </button>
  );
}

export function LengthChip({
  music,
  disabled,
}: { music: MusicGeneration; disabled: boolean }) {
  const { rule } = music;
  if (!rule || rule.id === "edit" || !rule.duration) return null;
  const mode = rule.id;
  const seconds = wantedDuration(rule, music[mode].durationS);
  return (
    <Chip
      label={`Length, ${formatSeconds(seconds)}`}
      content={
        <div className="w-64 max-w-full p-1">
          <LengthField
            value={seconds}
            usual={USUAL_SECONDS[mode]}
            note={music.lengthNote}
            disabled={disabled}
            onChange={(durationS) =>
              useAudioMusicStore.getState().patchDraft(mode, { durationS })
            }
          />
        </div>
      }
    >
      <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="@max-[34rem]/composer:hidden" />
      {formatSeconds(seconds)}
    </Chip>
  );
}

export function VoiceChip({
  voice,
  tight,
}: {
  voice: SimpleVoice;
  tight: boolean;
}) {
  return (
    <Chip
      label={`Voice, ${voice.name ?? "its own"}`}
      content={voice.list}
      className={cn("shrink-[999] pl-1.5 @min-[41rem]/composer:shrink-0", tight || !voice.name ? BARE.phone : BARE.small)}
    >
      <Voice name={voice.name} size={26} />
      <span dir="auto" className="min-w-0 max-w-40 truncate @max-[25rem]/composer:max-w-18">
        {voice.name ?? "Its own voice"}
      </span>
    </Chip>
  );
}
