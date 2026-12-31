// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  BookOpen02Icon,
  PodcastIcon,
  Cancel01Icon,
  Edit03Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, type RefObject, useContext, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { type Track, toggleTrack, usePlayback } from "@/features/library/audio-playback";
import { useNativeFileDrop } from "@/features/native-intents/use-native-file-drop";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { type AudioGalleryClip, type AudioVoice, fetchGalleryAudioSignedUrl, uploadAudioInput } from "../api";
import { useClip } from "../components/with-clip";
import { formatSeconds } from "../components/waveform-peaks";
import { clipTitle } from "../records/record-name";
import { type Pronunciation, readPronunciations, savePronunciations } from "../records/sound-tools-api";
import { useElapsed } from "../records/clock";
import type { VoiceCard } from "../records/voice-cards";
import { languageOf } from "../text-language";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import type { GettingReady } from "../records/getting-ready";
import { RunArrow, useCreateView } from "@/features/create";
import { Getting } from "../simple/box";
import {
  LIFTED,
  PAGE_TITLE,
  SmallButton,
  SOFT as SOFT_BUTTON,
  colourAt,
} from "../simple/look";
import { answerTo, speakerFor, waitingIn, withLine, withSpeaker } from "./story-add";
import { AddVoice, CastMember, type VoiceList } from "./story-cast";
import { STORY_FILES, readStoryFile } from "./story-document";
import { type Hear, StoryPane, useHear } from "./story-hear";
import { guessSeconds, splitLong, spokenText, storyParts } from "./story-lines";
import { castColours } from "./story-look";
import { PICK, PopupList, popupKeys } from "../simple/popup-list";
import { useEdgeFade } from "../simple/use-edge-fade";
import {
  type StoryJob,
  backToStory,
  deskFor,
  finishWithout,
  keepVoices,
  onStoryMade,
  readTheStory,
  sameStory,
  startOver,
  stopTheStory,
  timeLeft,
  tryAgain,
  useStoryDesk,
  useStoryRun,
} from "./story-run";
import { type PickedWord, SpeakerMenu, StorySheet } from "./story-sheet";
import { NARRATOR, type Story, type StoryCharacter, changePodcastSpeaker, readStory } from "./story-text";
import { OWN_VOICE, castVoices, recordedVoices } from "./story-voices";
import { suggestSaying, wordSense } from "./story-words";
import { AddButton } from "../simple/row-buttons";
import { BARE } from "../simple/tool-boxes";
import "../simple/simple.css";
import "./story.css";

export interface StoryHost {
  model: string | null;
  voiceOption: string | null;
  clones: boolean;
  ready: readonly VoiceCard[];
  busy: boolean;
  onGetVoices: () => void;
  picker: ReactNode;
  getting: GettingReady | null;
  get: string;
}

const PILL = cn(SOFT_BUTTON, "px-4");
const FILLED = "bg-primary text-primary-foreground hover:bg-primary/88";
const CHIP = cn(SOFT_BUTTON, BARE.narrow);
const SMALL = cn(SOFT_BUTTON, "bg-transparent text-ui-13");

const EXAMPLE = `The Lamp

The lighthouse keeper had one rule: never let the lamp go out before the boats come home.

“Morning, Walter,” said Iris. “Is the ferry running today?”

“Tide’s at half six,” Walter grumbled. “Have your lines ready and mind the wet steps.”

By noon the harbour at Porthcawl had vanished in the fog. Iris rang the bell twice and counted the sails. One was missing.

“Whose is it?” she asked.

“Mine,” said Walter. He was already pulling on his boots.`;

export type StoryWay = "story" | "podcast";

const TALK = `Sam: Welcome back to the show. Today, why do cats purr?
Mina: The short answer is that nobody is completely sure.
Sam: That is not the answer I was hoping for.
Mina: Here is a better one. They purr when they are happy, and sometimes when they are hurt.
Sam: So it could be a way to calm down?
Mina: Exactly. Think of it as humming to yourself.
Sam: I do that at the dentist.`;

const WAYS: Record<
  StoryWay,
  {
    name: string;
    title: string;
    line: string;
    hint: string;
    example: string;
    try: string;
  }
> = {
  story: {
    name: "Story",
    title: "Cast a story",
    line: "Everyone who speaks in it gets a voice of their own. Text, Markdown, Word, EPUB and PDF files open here too.",
    hint: "Paste or type a story, a script or a chapter",
    example: EXAMPLE,
    try: "A short story to try",
  },
  podcast: {
    name: "Podcast",
    title: "Make a podcast",
    line: "Add a voice for everyone who talks, or start each line with a name.",
    hint: "Sam: Welcome back to the show.\nMina: Good to be here.",
    example: TALK,
    try: "A short conversation to try",
  },
};

const COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
const inWords = (count: number) => COUNT[count] ?? String(count);
const first = (words: string) => words.charAt(0).toUpperCase() + words.slice(1);
const listed = (names: readonly string[]) =>
  names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;

const savedCard = (voice: AudioVoice): VoiceCard => ({
  id: voice.id,
  name: voice.name,
  line: voice.description || voice.language || "Your voice",
  tags: [...(voice.tags ?? []), ...(voice.language ? [voice.language] : [])],
  saved: voice,
  option: null,
});

const PREVIEW_LETTERS = 160;
/** Up to here a text is read at every letter, a longer one at a pause in the typing. */
const LONG_TEXT = 20_000;
const PAUSE_MS = 300;

function firstLines(story: Story): Map<string, string> {
  const lines = new Map<string, string>();
  for (const { paragraphs } of story.chapters)
    for (const { kind, spans } of paragraphs)
      for (const { speaker, text } of spans) {
        if (kind !== "text" || speaker === null || lines.has(speaker)) continue;
        const [line] = splitLong(spokenText(text), PREVIEW_LETTERS);
        if (line && /\p{L}/u.test(line)) lines.set(speaker, line);
      }
  return lines;
}

export function StoryStage({
  episode,
  keptSwaps,
  host,
  way,
  text,
  intent,
  onText,
  onClose,
  onMade,
}: {
  episode?: AudioGalleryClip | null;
  keptSwaps?: { current: Record<string, string> | null };
  host: StoryHost;
  way: StoryWay;
  text: string;
  intent?: ReactNode;
  onText: (text: string) => void;
  onClose: () => void;
  onMade: (clipId: string) => void;
}) {
  const says = WAYS[way];
  const readButton = useRef<HTMLButtonElement>(null);
  const run = useStoryRun();
  const choices = useStoryDesk((state) => state.choices);
  const preferences = useStoryDesk((state) => state.picks);
  const [swaps, setSwaps] = useState<Record<string, string> | null>(
    episode ? (keptSwaps ? keptSwaps.current : {}) : null,
  );
  useEffect(() => {
    if (episode && keptSwaps) keptSwaps.current = swaps;
  }, [episode, keptSwaps, swaps]);
  const clip = useClip(episode && swaps ? `audio:${episode.id}` : null, episode ? [episode] : []);
  const skipped = useStoryDesk((state) => state.skipped);
  const added = useStoryDesk((state) => state.added);
  const kept = useStoryDesk((state) => state.voices);
  const running = run.phase === "making" || run.phase === "joining";
  const page = running && run.job ? run.job.text : text;
  const empty = page.trim() === "";
  const [editing, setEditing] = useState(false);
  const writing = !running && (editing || empty);
  const [before, setBefore] = useState<string | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: every letter starts the pause again
  useEffect(() => {
    if (before === null) return;
    const timer = setTimeout(() => setBefore(null), PAUSE_MS);
    return () => clearTimeout(timer);
  }, [before, text]);
  const read = useDeferredValue(writing && before !== null ? before : page);
  useEffect(() => deskFor(read), [read]);
  const story = useMemo(() => readStory(read, choices, added), [read, choices, added]);
  const sense = useMemo(() => wordSense(read), [read]);
  const [atEnd, setAtEnd] = useState(0);
  const [word, setWord] = useState<PickedWord | null>(null);
  const [sayings, setSayings] = useState<readonly Pronunciation[]>([]);
  const [opening, setOpening] = useState<string | null>(null);
  const [pane, setPane] = useState<HTMLElement | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const returnFocusRef = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (!pane) return;
    if (returnFocusRef.current === null) {
      const active = document.activeElement as HTMLElement | null;
      if (!pane.contains(active)) returnFocusRef.current = active;
    }
    const measure = () => setSize({ width: pane.clientWidth, height: pane.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(pane);
    return () => observer.disconnect();
  }, [pane]);
  useEffect(() => {
    if (!pane) return;
    const from = returnFocusRef.current;
    if (!pane.contains(document.activeElement)) pane.focus({ preventScroll: true });
    return () => {
      requestAnimationFrame(() => document.activeElement === document.body && from?.focus({ preventScroll: true }));
    };
  }, [pane]);

  const voices = useAudioVoicesStore((state) => state.voices);
  const voicesKnown = useAudioVoicesStore((state) => state.loaded && state.error === null);
  useEffect(() => {
    void useAudioVoicesStore.getState().refresh();
    void readPronunciations().then(setSayings, () => undefined);
  }, []);
  useEffect(() => {
    onStoryMade(onMade);
    return () => onStoryMade(null);
  }, [onMade]);

  const saved = useMemo(() => (host.clones ? voices.map(savedCard) : []), [host.clones, voices]);
  const language = useMemo(() => languageOf(read.slice(0, 4000)), [read]);
  const everyone = useMemo(() => [...story.cast, ...waitingIn(story)], [story]);
  // History can list a long episode before its full lines or the saved voices arrive.
  const recorded = useMemo(
    () => recordedVoices(clip?.settings?.lines, saved, host.ready),
    [clip, saved, host.ready],
  );
  const revising = !!clip && clip.model === host.model && (!host.clones || voicesKnown);
  const checkCast = clip && host.model && !running && (
    !revising || !recorded.size || everyone.some(({ id, name }) => recorded.get(name) === null && !swaps?.[id])
  );
  const picks = useMemo(() => {
    if (!revising) return preferences;
    const initial = { ...preferences };
    for (const { id, name } of everyone) {
      const voice = recorded.get(name);
      if (voice) initial[id] = voice;
    }
    return { ...initial, ...swaps };
  }, [revising, preferences, everyone, recorded, swaps]);
  useEffect(() => {
    if (episode && swaps && (!text.trim() || !sameStory(episode.prompt, text))) setSwaps(null);
  }, [episode, swaps, text]);
  const cast = useMemo(
    () => castVoices(everyone, saved, host.ready, picks, language, kept),
    [everyone, saved, host.ready, picks, language, kept],
  );
  const reading = useMemo(
    () => new Map([...cast.voices].filter(([id]) => story.cast.some((one) => one.id === id))),
    [cast, story],
  );
  const colours = useMemo(() => castColours(everyone), [everyone]);
  const lines = useMemo(() => firstLines(story), [story]);
  const title = useMemo(() => story.title ?? (clipTitle(read) || says.name), [story, read, says]);
  const many = story.chapters.length > 1;
  const out = useMemo(
    () => new Set(many ? chapterKeys(story).flatMap((key, i) => (skipped.includes(key) ? [i] : [])) : []),
    [story, skipped, many],
  );
  const job = useMemo<StoryJob>(
    () => ({
      text: read,
      model: host.model,
      voiceOption: host.voiceOption,
      sayings,
      ...storyParts(story, reading, title, (chapter) => !out.has(chapter)),
    }),
    [read, host.model, host.voiceOption, sayings, story, reading, title, out],
  );
  const asked = useRef(false);
  useEffect(() => {
    if (!asked.current || read !== page) return;
    asked.current = false;
    readTheStory(job);
  }, [read, page, job]);

  const hear = useHear(host.model, host.voiceOption, sayings, host.onGetVoices);
  const list: VoiceList = {
    voices: [...saved, ...(host.ready.length > 0 ? host.ready : [OWN_VOICE])],
    onAdd: host.clones
      ? (one) => {
          adding.current = one;
          recording.current?.click();
        }
      : null,
    onGetVoices: host.onGetVoices,
  };
  const recording = useRef<HTMLInputElement>(null);
  const adding = useRef<StoryCharacter | null>(null);
  const wants = cast.sharing[0] ?? story.cast.find(({ id }) => id !== NARRATOR) ?? null;
  const pick = (one: StoryCharacter, id: string) => {
    setSwaps((had) => had && { ...had, [one.id]: id });
    useStoryDesk.setState(({ picks: had }) => ({ picks: { ...had, [one.id]: id } }));
  };
  const addVoice = async (file: File | undefined) => {
    const one = adding.current;
    if (!file) return;
    const name = one?.name ?? file.name.replace(/\.[^.]+$/, "");
    try {
      const input = await uploadAudioInput(file, file.name);
      const voice = await useAudioVoicesStore.getState().save({ source: { input_id: input.id }, name });
      if (one) pick(one, voice.id);
      toast.success(`Saved the voice ${voice.name}`);
    } catch (error) {
      toast.error("Could not add this voice", { description: error instanceof Error ? error.message : undefined });
    }
  };

  const toTop = () =>
    requestAnimationFrame(() =>
      pane?.querySelector(".story-sheet [data-paper]")?.scrollTo({ top: 0 }),
    );
  const change = (next: string, name: string, desk: ReturnType<typeof useStoryDesk.getState>, note?: string) => {
    const before = text;
    setSwaps(null);
    onText(next);
    setEditing(false);
    setWord(null);
    toTop();
    if (before.trim())
      toast(`Opened ${name}`, {
        description: note,
        action: {
          label: "Undo",
          onClick: () => {
            setSwaps(swaps);
            deskFor(before);
            useStoryDesk.setState({ ...desk, text: before });
            onText(before);
          },
        },
      });
    else if (note) toast(note);
  };
  const unfinished =
    run.job !== null &&
    (run.phase === "stopped" || run.phase === "trouble") &&
    run.job.text !== text &&
    (text.trim() === "" || run.desk !== null)
      ? (run.job.parts[0]?.title ?? says.name)
      : null;
  const chooser = useRef<HTMLInputElement>(null);
  const open = async (file: File | undefined) => {
    if (!file || running) return;
    setOpening(file.name);
    try {
      const { text: next, note } = await readStoryFile(file);
      change(next, file.name, useStoryDesk.getState(), note ?? undefined);
    } catch (error) {
      toast.error(`Could not open ${file.name}`, { description: error instanceof Error ? error.message : undefined });
    } finally {
      setOpening(null);
    }
  };
  const {
    ref: dropRef,
    dragging,
    dragHandlers,
  } = useNativeFileDrop({
    onFiles: (files) => void open(files[0]),
    accept: STORY_FILES,
    disabled: running || opening !== null,
  });

  const onSide = size.height < 480 && size.width >= 600;
  const narrow = size.width < 720 && !onSide;
  const tight = size.width < 1100;
  useEffect(() => {
    if (read !== page || useStoryDesk.getState().voices !== kept || host.model === null || !voicesKnown) return;
    if (!writing && !swaps) keepVoices(cast.voices);
  }, [cast, kept, writing, host.model, voicesKnown, read, page, swaps]);
  const ours = run.job?.text === page;
  const now = ours && run.now ? run.now.line : null;
  const failed = useMemo(() => {
    if (!ours || !run.job) return new Set<string>();
    return new Set(run.job.parts.flatMap((part) => part.lines.filter(({ id }) => run.failed[id]).flatMap(({ spans }) => spans)));
  }, [ours, run.job, run.failed]);
  const people = everyone.filter(({ id }) => id !== NARRATOR);
  const addSpeaker = (voice: VoiceCard | null) => {
    const before = cast.voices.get(NARRATOR) ?? null;
    const alone = way === "podcast" && !empty && !story.script && people.length === 0;
    const one = alone ? speakerFor(host.model === null ? null : before, []) : null;
    const next = speakerFor(voice, one ? [one] : everyone);
    onText(withSpeaker(text, one?.name ?? null, next.name));
    useStoryDesk.setState(({ picks: had, added: names }) => ({
      added: [...names, ...(one ? [one.name] : []), next.name],
      picks: { ...had, ...(one && before && { [one.id]: before.id }), ...(voice && { [next.id]: voice.id }) },
    }));
    setWord(null);
    setEditing(true);
    setAtEnd((times) => times + 1);
  };
  const note = !empty && host.model !== null && cast.sharing.length > 0 && !running;
  const say = async (next: string | null) => {
    if (!word) return;
    try {
      const others = (await readPronunciations()).filter(
        (one) => one.word.toLowerCase() !== word.word.toLowerCase(),
      );
      setSayings(await savePronunciations(next ? [...others, { word: word.word, say: next }] : others));
      setWord(null);
    } catch (error) {
      toast.error(`Could not save how to say ${word.word}`, { description: error instanceof Error ? error.message : undefined });
    }
  };

  const pieces = (
    <>
      <header className="grid gap-1.5">
        <h2 className={PAGE_TITLE}>
          {empty
            ? says.title
            : `${first(inWords(everyone.length))} ${everyone.length === 1 ? "voice" : "voices"}`}
        </h2>
        <p className="max-w-[38ch] text-pretty text-ui-15 leading-snug text-[var(--quiet)]">
          {empty
            ? says.line
            : running
              ? "Everyone reads their own lines."
              : host.model === null
                ? "Once there are voices to choose from, everyone here gets one."
                : everyone.length === 1
                  ? way === "podcast"
                    ? "Add another to make it a conversation."
                    : "Add one for anybody else who speaks."
                  : "Hear their own lines, or swap a voice."}
        </p>
      </header>
      {!(empty && running) && (
        <ul
          aria-label="Voices"
          className={cn(
            narrow
              ? "-mx-5 flex gap-4 overflow-x-auto px-4 pb-1 [scrollbar-width:none]"
              : "-mx-2.5 grid content-start gap-0.5",
          )}
        >
          {everyone.map((one) => (
            <CastMember
              key={one.id}
              one={one}
              colour={colours.get(one.id) ?? 0}
              voice={host.model === null ? null : (cast.voices.get(one.id) ?? null)}
              line={lines.get(one.id) ?? one.name}
              narrow={narrow}
              making={now?.speaker === one.name}
              locked={running}
              hear={hear}
              list={list}
              onPick={(voice) => pick(one, voice.id)}
            />
          ))}
          {!running && (
            <AddVoice narrow={narrow} hear={hear} list={list} choose={host.model !== null} onPick={addSpeaker} />
          )}
        </ul>
      )}
      {checkCast && (
        <p role="status" className="text-ui-14">Some voices could not be restored. Check the cast before reading.</p>
      )}
      {note && (
        <div className="grid grid-cols-1 justify-items-start gap-3 rounded-[20px] bg-wash-4 p-4">
          <p className="text-pretty text-ui-14 leading-snug text-[var(--quiet)] [overflow-wrap:anywhere]">
            {list.voices.length === 1
              ? "This model has one voice, so it reads every part."
              : `There are only ${inWords(list.voices.length)} voices to choose from, so ${listed(cast.sharing.slice(0, 4).map(({ name }) => name))}${cast.sharing.length > 4 ? " and others" : ""} ${cast.sharing.length === 1 ? "shares" : "share"} one with somebody else.`}
          </p>
          <div className="flex max-w-full flex-wrap gap-1.5">
            {list.onAdd && wants && (
              <button
                type="button"
                title={`Add a voice for ${wants.name}`}
                onClick={() => list.onAdd?.(wants)}
                className={cn(SOFT_BUTTON, LIFTED, "max-w-full")}
              >
                <span className="truncate">Add a voice for {wants.name}</span>
              </button>
            )}
            <button type="button" onClick={host.onGetVoices} className={cn(SOFT_BUTTON, LIFTED)}>
              Get more voices
            </button>
          </div>
        </div>
      )}
    </>
  );
  const chips = running ? null : (
    <>
      <AddButton
        label="Add a file"
        disabled={opening !== null}
        onClick={() => chooser.current?.click()}
      />
      {!empty && (
        <button
          type="button"
          onClick={() => setEditing(!editing)}
          aria-label={editing ? "Done editing" : "Edit text"}
          title={editing ? "See who says what" : "Edit the text"}
          className={cn(CHIP, editing && "bg-foreground text-background hover:bg-foreground hover:opacity-88")}
        >
          <HugeiconsIcon icon={editing ? Tick02Icon : Edit03Icon} strokeWidth={1.75} />
          <span>{editing ? "Done" : "Edit"}</span>
        </button>
      )}
      {empty && (
        <button
          type="button"
          disabled={opening !== null}
          onClick={() => onText(says.example)}
          aria-label="Try a short one"
          title={says.try}
          className={CHIP}
        >
          <HugeiconsIcon icon={way === "podcast" ? PodcastIcon : BookOpen02Icon} strokeWidth={1.75} />
          <span>Try a short one</span>
        </button>
      )}
      {many && !tight && <Chapters story={story} out={out} />}
    </>
  );

  return (
    <section
      ref={(element) => {
        setPane(element);
        dropRef(element);
      }}
      {...dragHandlers}
      tabIndex={-1}
      aria-label={says.title}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || event.defaultPrevented || event.nativeEvent.isComposing) return;
        if (editing && !empty) setEditing(false);
        else if (word) setWord(null);
        else onClose();
      }}
      className={cn(
        "story-page relative flex min-h-0 min-w-0 flex-1 flex-col outline-none",
        narrow ? "story-scroll overflow-y-auto" : "overflow-hidden",
      )}
    >
      <StoryPane.Provider value={pane}>
        <input
          ref={chooser}
          type="file"
          accept={STORY_FILES}
          hidden={true}
          onChange={(event) => {
            void open(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
        <input
          ref={recording}
          type="file"
          accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg"
          hidden={true}
          onChange={(event) => {
            void addVoice(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
        {size.width > 0 && (
          <>
            {(narrow || !intent) && (
              <div
                className={cn(
                  "flex shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2",
                  narrow ? "sticky top-0 z-10 bg-[var(--ground)] py-2.5 ps-5 pe-3" : "py-3 ps-8 pe-6 low:py-1 low:ps-6",
                )}
              >
                <p className="font-heading text-ui-21 font-medium">{says.name}</p>
                <SmallButton icon={Cancel01Icon} label="Close" onClick={onClose} className="size-10 [&_svg]:size-5" />
                {intent && narrow && (
                  <div className="@container/list w-full min-w-0 pe-2">{intent}</div>
                )}
              </div>
            )}
            <div
              className={cn(
                narrow
                  ? "flex flex-auto flex-col"
                  : cn(
                      "mx-auto grid min-h-0 w-full max-w-[calc(76rem*var(--ui-space-scale,1))] flex-1 grid-cols-[minmax(15rem,20rem)_minmax(0,1fr)] low:grid-cols-[minmax(12rem,15rem)_minmax(0,1fr)] low:px-6 low:pb-4 low:pt-0 grid-rows-[minmax(0,1fr)] gap-[clamp(1.5rem,3.5vw,3.5rem)] px-8 pb-8",
                      intent ? "pt-[clamp(1.25rem,5vh,3.25rem)]" : "pt-[clamp(0.25rem,3vh,2rem)]",
                    ),
              )}
            >
            <section aria-label="Who speaks" className="min-h-0 shrink-0">
              <Paper
                content={story}
                className={cn(
                  "grid grid-cols-1 content-start gap-5",
                  narrow ? "px-5 pb-6 pt-2" : "hover-scrollbar -mx-3 max-h-full overflow-y-auto px-3 pb-4 pt-1",
                )}
              >
                {pieces}
              </Paper>
            </section>
            <section
              aria-label={title}
              className={cn(
                "relative flex min-h-0 flex-col",
                narrow ? "flex-auto" : "gap-3.5",
              )}
            >
              <div className={cn("relative flex min-h-0 flex-col", narrow ? "flex-auto" : "flex-[0_1_auto]")}>
            <div
              className={cn(
                "story-sheet @container/composer relative flex min-h-0 flex-col",
                narrow ? "min-h-[60dvh] flex-auto rounded-t-[28px]" : "rounded-[28px]",
              )}
            >
              <Paper
                className={cn(
                  "px-[clamp(1.25rem,2.4vw,2rem)]",
                  narrow ? "flex-auto" : "story-scroll min-h-40 low:min-h-24 flex-[0_1_auto] overflow-y-auto",
                )}
                content={writing || story}
              >
                {writing ? (
                  <Writing
                    onRead={() => {
                      if (!useCreateView.getState().dictating) readButton.current?.click();
                    }}
                    text={text}
                    label={`The ${way}`}
                    hint={says.hint}
                    autoFocus={editing}
                    atEnd={atEnd}
                    onText={(next, pasted) => {
                      if (empty && !pasted) setEditing(true);
                      setBefore((had) => (pasted || next.length <= LONG_TEXT ? null : (had ?? page)));
                      onText(next);
                      if (empty && pasted) toTop();
                    }}
                  />
                ) : (
                  <div className="pb-6 pt-[clamp(1.25rem,2.2vw,1.75rem)]">
                    <StorySheet
                      story={story}
                      colours={colours}
                      sense={sense}
                      sayings={sayings}
                      word={word?.word ?? null}
                      locked={running}
                      now={now?.spans ?? []}
                      failed={failed}
                      out={out}
                      onWord={setWord}
                      onChoose={(key, name) => {
                        const changed = way === "podcast" && story.script && read === text
                          ? changePodcastSpeaker(text, story, key, name, choices, added)
                          : null;
                        if (!changed) {
                          useStoryDesk.setState(({ choices }) => ({ choices: { ...choices, [key]: name } }));
                          return;
                        }
                        useStoryDesk.setState({ choices: changed.choices, added: changed.added });
                        onText(changed.text);
                      }}
                    />
                    {story.script && !running && (
                      <AddLine story={story} cast={everyone} colours={colours} onAdd={(name, line) => {
                        useStoryDesk.setState(({ added: names }) => (names.includes(name) ? {} : { added: [...names, name] }));
                        onText(withLine(text, `${name}: ${line}`));
                      }} />
                    )}
                  </div>
                )}
              </Paper>
              <footer
                className={cn(
                  "grid grid-cols-1 gap-3 p-3.5",
                  narrow &&
                    "sticky bottom-0 bg-[var(--sheet)] before:pointer-events-none before:absolute before:inset-x-0 before:bottom-full before:h-7 before:bg-linear-to-t before:from-[var(--sheet)] before:to-transparent pb-[max(0.875rem,env(safe-area-inset-bottom))]",
                )}
              >
                {word && !writing && (
                  <SayBar
                    key={word.word}
                    word={word}
                    saved={sayings.find((one) => one.word.toLowerCase() === word.word.toLowerCase())?.say ?? null}
                    voice={cast.voices.get(word.speaker) ?? null}
                    hear={hear}
                    onSave={say}
                    onClose={() => setWord(null)}
                  />
                )}
                {unfinished !== null && (
                  <div className="bg-wash-5 flex flex-wrap items-center gap-x-3 rounded-2xl py-1.5 pl-4 pr-1.5">
                    <p title={unfinished} className="flex min-w-0 flex-1 basis-56 py-1.5 pr-2.5 text-ui-14">
                      <span dir="auto" className="truncate">{unfinished}</span>
                      <span className="shrink-0 whitespace-pre"> is not finished.</span>
                    </p>
                    <button
                      type="button"
                      onClick={() => {
                        const desk = useStoryDesk.getState();
                        const next = backToStory();
                        if (next !== null) change(next, unfinished, desk);
                      }}
                      className={cn(SMALL, "ms-auto shrink-0")}
                    >
                      Go back to it
                    </button>
                  </div>
                )}
                <Progress
                  readButton={readButton}
                  job={job}
                  ours={ours}
                  empty={empty}
                  noModel={host.model === null}
                  busy={host.busy}
                  host={host}
                  left={chips}
                  over={tight && many && !running && <Chapters story={story} out={out} />}
                  onGetVoices={host.onGetVoices}
                  onRead={() => {
                    setEditing(false);
                    setWord(null);
                    if (read === page) readTheStory(job);
                    else asked.current = true;
                  }}
                />
              </footer>
            </div>
            </div>
            {intent && !narrow && (
              <div className="@container/list shrink-0">{intent}</div>
            )}
            </section>
            </div>
          </>
        )}
        {(dragging || opening) && (
          <div className="pointer-events-none absolute inset-3 z-20 grid place-items-center rounded-[28px] bg-[color-mix(in_srgb,var(--ground)_88%,transparent)] shadow-[inset_0_0_0_2px_var(--primary)]">
            <p role="status" className="font-heading text-ui-21 font-medium">
              {opening ? `Reading ${opening}` : "Drop it to read it"}
            </p>
          </div>
        )}
      </StoryPane.Provider>
    </section>
  );
}

function Paper({
  className,
  content,
  children,
}: { className: string; content: unknown; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const fade = useEdgeFade(box, content);
  return (
    <div ref={box} data-paper="" className={className} style={fade}>
      {children}
    </div>
  );
}

function Writing({
  onRead,
  text,
  label,
  hint,
  autoFocus,
  atEnd,
  onText,
}: {
  text: string;
  label: string;
  hint: string;
  autoFocus: boolean;
  onRead: () => void;
  atEnd: number;
  onText: (text: string, pasted: boolean) => void;
}) {
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (autoFocus) box.current?.focus({ preventScroll: true });
  }, [autoFocus]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: every time it goes up
  useEffect(() => {
    const field = box.current;
    if (!field || atEnd === 0) return;
    field.focus({ preventScroll: true });
    field.setSelectionRange(field.value.length, field.value.length);
    field.closest("[data-paper]")?.scrollTo({ top: field.scrollHeight });
  }, [atEnd]);
  return (
    <textarea
      ref={box}
      value={text}
      onKeyDown={(event) => {
        if (event.key !== "Enter" || event.nativeEvent.isComposing) return;
        if (event.metaKey || event.ctrlKey) {
          event.preventDefault();
          if (!event.repeat) onRead();
          return;
        }
        if (event.shiftKey) return;
        const { value, selectionStart, selectionEnd } = event.currentTarget;
        const answer = selectionStart === selectionEnd ? answerTo(value, selectionStart) : null;
        if (answer && document.execCommand("insertText", false, answer)) event.preventDefault();
      }}
      onChange={(event) => onText(event.target.value, (event.nativeEvent as InputEvent).inputType === "insertFromPaste")}
      aria-label={label}
      placeholder={hint}
      dir="auto"
      spellCheck={false}
      className="story-write block w-full resize-none overflow-hidden bg-transparent pb-6 pt-[clamp(1.25rem,2.2vw,1.75rem)] text-[clamp(1.1rem,1.55vw,1.42rem)] font-heading font-medium leading-[1.6] tracking-[-0.008em] outline-none placeholder:text-[var(--quiet)] placeholder:opacity-80"
    />
  );
}

function SayBar({
  word,
  saved,
  voice,
  hear,
  onSave,
  onClose,
}: {
  word: PickedWord;
  saved: string | null;
  voice: VoiceCard | null;
  hear: Hear;
  onSave: (say: string | null) => Promise<void>;
  onClose: () => void;
}) {
  const [say, setSay] = useState(saved ?? suggestSaying(word.word));
  const [busy, setBusy] = useState(false);
  const line = say.trim();
  const save = (next: string | null) => {
    setBusy(true);
    void onSave(next).finally(() => setBusy(false));
  };
  return (
    <form
      aria-label={`How to say ${word.word}`}
      onSubmit={(event) => {
        event.preventDefault();
        if (line) save(line);
      }}
      className="bg-wash-5 create-rise flex min-h-15 flex-wrap items-center gap-x-2 gap-y-2 rounded-[30px] py-2 pl-6 pr-2 text-ui-15"
    >
      <p className="min-w-0">
        <b className="font-heading font-semibold [overflow-wrap:anywhere]">{word.word}</b>{" "}
        <span className="text-[var(--quiet)]">{saved ? "is said like" : "may be read wrong. Say it like"}</span>
      </p>
      <input
        value={say}
        maxLength={200}
        onChange={(event) => setSay(event.target.value)}
        aria-label={`Say ${word.word} like`}
        spellCheck={false}
        className="h-10 min-w-28 flex-1 rounded-full bg-[var(--sheet)] px-4 font-heading font-semibold outline-none focus-visible:ring-2 focus-visible:ring-[var(--ink)]"
      />
      <div className="ml-auto flex items-center gap-1">
        <button
          type="button"
          disabled={!line}
          onClick={() => voice && void hear.toggle(voice, line)}
          className={cn(SMALL, "h-10", voice && hear.waiting(voice, line) && "story-waiting")}
        >
          {voice && hear.playing(voice, line) ? "Pause" : "Listen"}
        </button>
        {saved && (
          <button type="button" disabled={busy} onClick={() => save(null)} className={cn(SMALL, "h-10")}>
            Forget
          </button>
        )}
        <button type="submit" disabled={busy || !line || line === saved} className={cn(PILL, FILLED, "h-10 px-5 text-ui-14")}>
          Save
        </button>
        <button type="button" onClick={onClose} aria-label="Close" className={cn(SMALL, "size-10 justify-center px-0")}>
          <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-4.5" />
        </button>
      </div>
    </form>
  );
}

const aboutLong = (seconds: number) => {
  if (seconds < 55) return `${Math.max(5, Math.round(seconds / 5) * 5)} seconds`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return minutes === 1 ? "a minute" : `${minutes} minutes`;
  const hours = Math.round(seconds / 1800) / 2;
  return hours === 1 ? "an hour" : `${String(hours).replace(".5", "½").replace(/^0½/, "½")} hours`;
};

function Progress({
  readButton,
  job,
  ours,
  empty,
  noModel,
  busy,
  host,
  left,
  over,
  onGetVoices,
  onRead,
}: {
  readButton: RefObject<HTMLButtonElement | null>;
  job: StoryJob;
  ours: boolean;
  empty: boolean;
  noModel: boolean;
  busy: boolean;
  host: StoryHost;
  onGetVoices: () => void;
  onRead: () => void;
  left: ReactNode;
  over: ReactNode;
}) {
  const run = useStoryRun();
  const phase = ours ? run.phase : "idle";
  const seconds = useMemo(() => guessSeconds(job.parts), [job]);
  const row = "flex min-w-0 items-center gap-1.5";
  if (phase === "making" || phase === "joining")
    return (
      <div className="grid gap-3.5">
        <div
          role="progressbar"
          aria-label={job.kind === "talk" ? "Reading the podcast" : "Reading the story"}
          aria-valuemin={0}
          aria-valuemax={run.total}
          aria-valuenow={run.ready}
          className="story-bar h-1.5 overflow-hidden rounded-full bg-[color-mix(in_srgb,var(--ink)_12%,transparent)]"
        >
          <span
            className="block h-full rounded-full bg-[var(--ink)]"
            style={{ width: `${(100 * run.ready) / Math.max(1, run.total)}%` }}
          />
        </div>
        <div className="flex items-center justify-between gap-4 pl-1.5">
          <Clock />
          <button type="button" disabled={phase === "joining"} onClick={stopTheStory} className={PILL}>
            Stop
          </button>
        </div>
      </div>
    );
  if (phase === "trouble") {
    const next = noModel && run.job ? run.job : job;
    const bad = (run.job?.parts ?? []).flatMap(({ lines }) => lines.filter(({ id }) => run.failed[id]));
    return (
      <div className="grid grid-cols-1 gap-3.5">
        <p role="alert" className="px-1.5 text-ui-15 font-medium">
          {bad.length === 1 ? "One line could not be read." : `${bad.length} lines could not be read.`} The rest is ready.
        </p>
        <ul className="story-scroll grid max-h-40 grid-cols-1 gap-2 overflow-y-auto">
          {bad.map((line) => (
            <li key={line.id} className="bg-wash-5 flex items-center gap-3 rounded-lg py-1.5 pl-4 pr-1.5">
              <p className="min-w-0 flex-1 text-ui-14">
                <span className="block truncate font-medium">{line.text}</span>
                <span className="line-clamp-2 text-ui-13 text-[var(--quiet)] [overflow-wrap:anywhere]">{run.failed[line.id]}</span>
              </p>
              <button type="button" onClick={() => tryAgain(next, line.id)} className={cn(SMALL, "shrink-0")}>
                Try again
              </button>
            </li>
          ))}
        </ul>
        <div className="flex flex-wrap justify-end gap-1.5">
          <button type="button" onClick={startOver} className={PILL}>
            Start over
          </button>
          <button type="button" onClick={finishWithout} className={PILL}>
            Finish without {bad.length === 1 ? "it" : "them"}
          </button>
          <button type="button" onClick={() => tryAgain(next)} className={cn(PILL, FILLED)}>
            {bad.length === 1 ? "Try again" : "Try them all again"}
          </button>
        </div>
      </div>
    );
  }
  const coming = host.getting?.downloading === true;
  if (host.getting && !coming) return <Getting getting={host.getting} waits={false} />;
  const nothing = job.parts.length === 0;
  const stopped = phase === "stopped";
  const done = phase === "done";
  const says = empty
    ? null
    : noModel
      ? `The voices ${coming ? "are downloading" : "come with a model"}. What you wrote is kept.`
      : stopped
        ? run.ready > 0
          ? `${run.ready} of ${run.total} lines are ready.`
          : null
        : nothing
          ? "Choose a chapter to read."
          : done
            ? run.clips.length === 1
              ? `Saved to your clips, ${formatSeconds(run.clips[0].seconds)}.`
              : `${run.clips.length} clips saved.`
            : busy
              ? "Something else is being made. This can start after it."
              : null;
  return (
    <div className="grid grid-cols-1 gap-2.5">
      {stopped && run.error && (
        <p role="alert" className="px-1.5 text-pretty text-ui-14 text-destructive [overflow-wrap:anywhere]">
          It stopped: {run.error}
        </p>
      )}
      {says && (
        <p role={done ? "status" : undefined} className="px-1.5 text-pretty text-ui-13 text-[var(--quiet)]">
          {says}
        </p>
      )}
      {over && <div className="flex">{over}</div>}
      <div className={row}>
        {left}
        <span className="min-w-0 flex-1 truncate px-1.5 text-right text-ui-13 text-[var(--quiet)]">
          {!(says || empty) && (
            <span className={job.parts.length > 1 ? "@max-[50rem]/composer:hidden" : "@max-[40rem]/composer:hidden"}>
              {`About ${aboutLong(seconds)}${job.parts.length > 1 ? `, ${job.parts.length} clips` : ""}`}
            </span>
          )}
        </span>
        <span className={cn("flex min-w-0", (done || stopped) && "@max-[34rem]/composer:hidden")}>{host.picker}</span>
        {!empty && noModel ? (
          <button type="button" disabled={coming} onClick={onGetVoices} className={cn(PILL, FILLED)}>
            {host.get}
          </button>
        ) : (
          <>
            {stopped && run.ready > 0 && (
              <button type="button" onClick={startOver} className={PILL}>
                Start over
              </button>
            )}
            {done ? (
              <button ref={readButton} type="button" disabled={busy || nothing} onClick={onRead} className={PILL}>
                Read it again
              </button>
            ) : (
              <RunArrow
                ref={readButton}
                label={
                  stopped
                    ? run.ready > 0
                      ? "Go on"
                      : "Try again"
                    : job.kind === "talk"
                      ? "Read the podcast"
                      : job.kind === "long" || empty
                        ? "Read it"
                        : "Read the story"
                }
                disabled={busy || nothing || empty}
                onClick={onRead}
              />
            )}
            {done && run.clips.length > 0 && <PlayClips clips={run.clips} />}
          </>
        )}
      </div>
    </div>
  );
}

function PlayClips({
  clips,
}: {
  clips: readonly { id: string; title: string; seconds: number }[];
}) {
  const playback = usePlayback();
  const [first] = clips;
  const track: Track = {
    id: `audio:${first.id}`,
    name: first.title,
    seconds: first.seconds,
    url: () => fetchGalleryAudioSignedUrl(first.id),
  };
  const playing = playback.playing && playback.track?.id === track.id;
  return (
    <button type="button" onClick={() => void toggleTrack(track)} className={cn(PILL, FILLED)}>
      {playing ? "Pause" : clips.length > 1 ? "Play the first" : "Play"}
    </button>
  );
}

function Clock() {
  const run = useStoryRun();
  const elapsed = useElapsed((run.since ?? 0) - run.spent);
  const left = timeLeft(run);
  const joining = run.phase === "joining";
  return (
    <p className="text-ui-14 tabular-nums" role="status">
      <span className="font-semibold">
        {joining
          ? "Putting it together"
          : `Line ${Math.min(run.total, run.ready + Object.keys(run.failed).length + 1)} of ${run.total}`}
      </span>
      <span className="text-[var(--quiet)]" aria-hidden="true">
        {"  "}
        {formatSeconds(elapsed)}
        {!joining && left !== null && left > 4000 && `, about ${aboutLong(left / 1000)} left`}
      </span>
      <span className="block text-ui-13 text-[var(--quiet)]">You can use other pages. It goes on while Unsloth is open.</span>
    </p>
  );
}

const chapterKeys = ({ chapters }: Story) => {
  const seen = new Map<string, number>();
  return chapters.map(({ title }) => {
    const name = title ?? "";
    const times = seen.get(name) ?? 0;
    seen.set(name, times + 1);
    return `${name}#${times}`;
  });
};

function Chapters({ story, out }: { story: Story; out: ReadonlySet<number> }) {
  const keys = chapterKeys(story);
  const chapters = story.chapters.map(({ title }, i) => ({
    key: keys[i],
    title: title ?? `Part ${i + 1}`,
    on: !out.has(i),
  }));
  const on = chapters.filter((chapter) => chapter.on).length;
  const leave = (skipped: readonly string[]) => useStoryDesk.setState({ skipped });
  const pane = useContext(StoryPane);
  const row =
    "flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 py-2 text-left text-ui-14 font-medium outline-none hover:bg-wash-6 focus-visible:ring-2 focus-visible:ring-ring";
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <button type="button" className={cn(SOFT_BUTTON, "min-w-0 max-w-48 shrink")}>
          <span className="truncate">
            {on === chapters.length
              ? `All ${chapters.length} chapters`
              : on === 1
                ? chapters.find((chapter) => chapter.on)?.title
                : `${on} of ${chapters.length} chapters`}
          </span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        container={pane}
        collisionPadding={12}
        onKeyDown={popupKeys}
        align="end"
        side="top"
        sideOffset={8}
        aria-label="Chapters to read"
        className="create-menu w-80 gap-0 overflow-hidden! p-2.5!"
      >
        <button
          type="button"
          className={row}
          onClick={() => leave(on === chapters.length ? keys : [])}
        >
          {on === chapters.length ? "Choose none" : "Choose all"}
        </button>
        <PopupList between={false} role="list" aria-label="Chapters" className="mt-1 max-h-72">
          {chapters.map(({ key, title, on: checked }, i) => (
            <div role="listitem" key={key}>
              <button
                type="button"
                role="checkbox"
                aria-checked={checked}
                title={title}
                {...PICK}
                className={row}
                onClick={() =>
                  leave(chapters.filter((chapter, at) => (at === i ? checked : !chapter.on)).map((chapter) => chapter.key))
                }
              >
                <span className="grid size-5 shrink-0 place-items-center">
                  {checked && <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.4} className="size-4.5" />}
                </span>
                <span className={cn("truncate", !checked && "opacity-60")}>{title}</span>
              </button>
            </div>
          ))}
        </PopupList>
      </PopoverContent>
    </Popover>
  );
}

function AddLine({
  story,
  cast,
  colours,
  onAdd,
}: {
  story: Story;
  cast: readonly StoryCharacter[];
  colours: ReadonlyMap<string, number>;
  onAdd: (name: string, line: string) => void;
}) {
  const turns = useMemo(
    () =>
      story.chapters.flatMap(({ paragraphs }) =>
        paragraphs.flatMap(({ spans }) => spans.flatMap(({ said, speaker }) => (said && speaker ? [speaker] : []))),
      ),
    [story],
  );
  const next =
    cast.find(({ lines }) => lines === 0)?.id ??
    [...turns].reverse().find((id) => id !== turns.at(-1)) ??
    turns.at(-1) ??
    NARRATOR;
  const [chosen, setChosen] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [choosing, setChoosing] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const name = chosen ?? cast.find(({ id }) => id === next)?.name ?? "Narrator";
  const id = cast.find((one) => one.name === name)?.id ?? name.toLowerCase();
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (!text.trim()) return;
        onAdd(first(name), text.trim().replace(/\s+/g, " "));
        setText("");
        setChosen(null);
      }}
      className="bg-wash-5 mt-7 flex flex-wrap items-center gap-2 rounded-[28px] p-2"
    >
      <button
        ref={button}
        type="button"
        onClick={() => setChoosing(true)}
        aria-label={`${name} says it. Change who`}
        className={cn(SMALL, "h-10 max-w-44 gap-2 bg-[var(--sheet)]")}
      >
        <span
          aria-hidden="true"
          className="size-3 shrink-0 rounded-full"
          style={{ background: colourAt(colours.get(id) ?? 0) }}
        />
        <span className="truncate">{name}</span>
      </button>
      <SpeakerMenu
        open={choosing}
        anchor={button}
        cast={cast}
        colours={colours}
        speaker={id}
        onClose={() => setChoosing(false)}
        onChoose={(who) => {
          setChosen(who);
          setChoosing(false);
        }}
      />
      <input
        value={text}
        onChange={(event) => setText(event.target.value)}
        aria-label="The next line"
        placeholder="Type the next line"
        dir="auto"
        className="h-10 min-w-40 flex-1 bg-transparent px-2 text-ui-15 outline-none placeholder:text-[var(--quiet)] focus-visible:underline"
      />
      <button type="submit" disabled={!text.trim()} className={cn(PILL, FILLED, "h-10 px-5 text-ui-14")}>
        Add a line
      </button>
    </form>
  );
}
