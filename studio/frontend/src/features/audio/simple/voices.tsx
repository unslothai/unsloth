// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  Download01Icon,
  Mic01Icon,
  MoreHorizontalIcon,
  QuillWrite01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useState } from "react";

import { CardGlow } from "@/components/card-glow";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import type { Track } from "@/features/library/audio-playback";
import { useCreateView } from "@/features/create/create-store";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip, AudioVoice } from "../api";
import { type AudioSourceSelection, referenceLengthNote } from "../audio-run-request";
import { SaveVoiceDialog, SaveVoiceForm } from "../components/save-voice-dialog";
import { useTrackPlay } from "../records/record-page";
import type { GettingReady } from "../records/getting-ready";
import { clipTitle, nameOfSource } from "../records/record-name";
import { useBlobSound } from "../records/record-sound";
import { sizeText } from "../records/starter-models";
import {
  type VoiceCard,
  type VoiceSpeaker,
  savedCard,
  useVoicePlay,
} from "../records/voice-cards";
import {
  GENDERS,
  genderOf,
  spokenIn,
  voiceFits,
  withGender,
  withLead,
} from "../records/voice-gender";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import { useSimpleMode } from "../stores/simple-mode";
import { useVoicesPage } from "../stores/voices-page";
import { Getting } from "./box";
import { useSimpleFilter } from "./filter";
import { ANY_WAY, CARD, DIALOG, LoadFailed, ON_ROW, Pick, PlayDot, PlayMark, ROW, SOFT, STRONG, SmallButton, Voice } from "./look";
import { SourceBox } from "./source-box";

const MOST_FILTERS = 7;

export interface SimpleVoicesProps extends VoiceSpeaker {
  ready: readonly VoiceCard[];
  clips: readonly AudioGalleryClip[];
  line: string;
  onLine: (line: string) => void;
  onUse: (voice: VoiceCard) => void;
  onDescribe: () => void;
  onGetReadyMade: () => void;
  readyMade: { bytes: number; here: boolean } | null;
  getting: GettingReady | null;
  picker: ReactNode;
}

export function SimpleVoices({
  ready,
  clips,
  line,
  onLine,
  onUse,
  onDescribe,
  onGetReadyMade,
  readyMade,
  getting,
  picker,
  ...speaker
}: SimpleVoicesProps) {
  const voices = useAudioVoicesStore((state) => state.voices);
  const refresh = useAudioVoicesStore((state) => state.refresh);
  const failed = useAudioVoicesStore((state) => state.error !== null && state.voices.length === 0);
  const loading = useAudioVoicesStore((state) => state.loading);
  useEffect(() => void refresh(), [refresh]);
  const adding = useVoicesPage((state) => state.adding);
  const chosen = useSimpleFilter((state) => state.voices);
  const wanted = useSimpleFilter((state) => state.spoken);
  const [editing, setEditing] = useState<AudioVoice | null>(null);
  const [deleting, setDeleting] = useState<AudioVoice | null>(null);
  const play = useVoicePlay(speaker, line.trim());
  const all = useMemo(
    () => [...voices.map(savedCard), ...ready],
    [voices, ready],
  );
  const languages = useMemo(
    () => [...new Set(all.flatMap(({ language }) => language || []))].sort(),
    [all],
  );
  const spoken = spokenIn(languages, wanted);
  const filters = useMemo(() => {
    const counts = new Map<string, number>();
    for (const { tags } of all)
      for (const tag of tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
    const useful = [...counts]
      .filter(([, count]) => count > 1 && count < all.length)
      .sort((a, b) => b[1] - a[1])
      .map(([tag]) => tag);
    return [
      "All",
      ...(voices.length > 0 && ready.length > 0 ? ["Yours"] : []),
      ...(all.length > 0 ? GENDERS : []),
      ...useful.filter(
        (tag) => !languages.includes(tag) && !GENDERS.some((gender) => gender === tag),
      ),
    ].slice(0, MOST_FILTERS + 1);
  }, [all, languages, voices.length, ready.length]);
  const filter = filters.includes(chosen) ? chosen : "All";
  useEffect(
    () => useSimpleFilter.setState({ voiceNames: filters, languages }),
    [filters, languages],
  );
  const query = useCreateView((state) => state.query);
  const words = query.trim().toLowerCase();
  const shown = all.filter(
    (voice) =>
      (filter === "All" ||
        (filter === "Yours"
          ? voice.saved !== null
          : voice.tags.includes(filter))) &&
      (!spoken || voice.language?.includes(spoken)) &&
      voiceFits(voice, words),
  );
  const missing =
    !words && shown.length === 0
      ? (GENDERS.find((gender) => gender === filter) ?? null)
      : null;
  return (
    <div className="grid grid-cols-1 gap-9">
      <div className="grid gap-3 @min-[26rem]/list:grid-cols-2">
        <Way
          icon={Mic01Icon}
          title="Copy a voice"
          line="Ten seconds of someone talking is enough."
          colours={["#ffb36b", "#ff5c93"]}
          onClick={() => useVoicesPage.setState({ adding: true })}
        />
        <Way
          icon={QuillWrite01Icon}
          title="Describe a voice"
          line="Say who is talking, and it is made for you."
          colours={["#6fb7ff", "#8d6bff"]}
          onClick={onDescribe}
        />
      </div>
      <section id="simple-list" aria-label="Your voices" className="@container/composer grid scroll-mt-8 grid-cols-1 gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex h-11 min-w-0 flex-1 basis-full items-center gap-2.5 rounded-full bg-wash-5 pl-4 pr-1.5">
            <span className="shrink-0 text-ui-14 text-muted-foreground">
              Hear them say
            </span>
            <input
              value={line}
              maxLength={200}
              onChange={(event) => onLine(event.target.value)}
              placeholder="hello"
              aria-label="What the voices say"
              className="h-full min-w-0 flex-1 bg-transparent text-ui-14 outline-none placeholder:text-muted-foreground/60"
            />
            <span className="flex max-w-1/2 min-w-0">{picker}</span>
          </div>
          {filters.length > 1 && (
            <div role="group" aria-label="Show" className="flex flex-wrap gap-1.5 max-sm:[&>button]:px-3">
              {filters.map((name) => (
                <Pick
                  key={name}
                  on={filter === name}
                  onClick={() => useSimpleFilter.setState({ voices: name })}
                >
                  {name}
                </Pick>
              ))}
              {languages.length > 1 && (
                <DropdownMenu>
                  <DropdownMenuTrigger className={spoken ? STRONG : SOFT}>
                    {spoken || "Any language"}
                    <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} />
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start" className="create-menu create-menu-long w-56 max-h-[min(--spacing(80),var(--radix-dropdown-menu-content-available-height))]">
                    <DropdownMenuRadioGroup
                      value={spoken}
                      onValueChange={(next) => useSimpleFilter.setState({ spoken: next })}
                    >
                      <DropdownMenuRadioItem value="">Any language</DropdownMenuRadioItem>
                      {languages.map((language) => (
                        <DropdownMenuRadioItem key={language} value={language}>
                          {language}
                        </DropdownMenuRadioItem>
                      ))}
                    </DropdownMenuRadioGroup>
                  </DropdownMenuContent>
                </DropdownMenu>
              )}
            </div>
          )}
        </div>
        {failed && (
          <LoadFailed busy={loading} onRetry={() => void refresh()}>
            Could not load your voices.
          </LoadFailed>
        )}
        {shown.length > 0 && (
          <ul className="grid grid-cols-1 gap-x-4 gap-y-0.5 @min-[34rem]/list:grid-cols-2">
            {shown.map((voice) => {
              const playing = play.playing(voice);
              return (
                <li
                  key={voice.id}
                  className={cn(ROW, playing && "bg-wash-5")}
                >
                  <button
                    type="button"
                    onClick={() => void play.toggle(voice)}
                    aria-label={`${playing ? "Pause" : "Hear"} ${voice.name}`}
                    className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  />
                  <span
                    className={cn(
                      "pointer-events-none relative grid place-items-center",
                      play.waiting === voice.id && "animate-pulse",
                    )}
                  >
                    <Voice name={voice.name} size={44} />
                    <PlayMark
                      playing={playing}
                      className={cn(
                        "group-hover/row:opacity-100 pointer-coarse:opacity-100",
                        playing ? "opacity-100" : "opacity-0",
                      )}
                    />
                  </span>
                  <span className="pointer-events-none grid min-w-0 flex-1 gap-0.5">
                    <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-15 font-medium")}>
                      {voice.name}
                    </span>
                    <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-13 text-muted-foreground")}>
                      {voice.line}
                    </span>
                  </span>
                  <span
                    className={cn(
                      ON_ROW,
                      "relative flex shrink-0 items-center",
                      "pointer-fine:not-group-hover/row:not-group-focus-within/row:not-has-[[data-state=open]]:-ml-3.5 pointer-fine:not-group-hover/row:not-group-focus-within/row:not-has-[[data-state=open]]:max-w-0 pointer-fine:not-group-hover/row:not-group-focus-within/row:not-has-[[data-state=open]]:overflow-hidden",
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => onUse(voice)}
                      className={cn(SOFT, "h-8 text-ui-13")}
                    >
                      Use it
                    </button>
                    {voice.saved && (
                      <DropdownMenu>
                        <DropdownMenuTrigger asChild={true}>
                          <SmallButton
                            icon={MoreHorizontalIcon}
                            label={`More for ${voice.name}`}
                          />
                        </DropdownMenuTrigger>
                        <DropdownMenuContent align="end" className="create-menu w-44">
                          <DropdownMenuItem
                            onSelect={() =>
                              setTimeout(() => setEditing(voice.saved))
                            }
                          >
                            Name and describe
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            variant="destructive"
                            onSelect={() =>
                              setTimeout(() => setDeleting(voice.saved))
                            }
                          >
                            Delete voice
                          </DropdownMenuItem>
                        </DropdownMenuContent>
                      </DropdownMenu>
                    )}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
        {missing && (
          <div className="flex flex-wrap items-center gap-3 rounded-[20px] bg-wash-4 p-4">
            <p className="min-w-0 flex-1 basis-60 text-pretty text-ui-14 text-muted-foreground">
              No {missing.toLowerCase()} voices{spoken && ` in ${spoken}`} yet. Describe
              one, or edit one of yours to mark it {missing.toLowerCase()}.
            </p>
            <button
              type="button"
              onClick={() => {
                const { voice, setVoice } = useSimpleMode.getState();
                setVoice(withLead(voice, missing));
                onDescribe();
              }}
              className={SOFT}
            >
              Describe one
            </button>
          </div>
        )}
        {!words && !missing && shown.length === 0 && spoken && (
          <p className="px-2.5 py-4 text-ui-14 text-muted-foreground">
            None of these voices speak {spoken}.
          </p>
        )}
        {words && shown.length === 0 && all.length > 0 && (
          <p className="px-2.5 py-4 text-ui-14 text-muted-foreground [overflow-wrap:anywhere]">
            No voice matches “{query.trim()}”.
          </p>
        )}
        {getting ? (
          <Getting getting={getting} waits={false} />
        ) : ready.length === 0 && (
          <div className="flex flex-wrap items-center gap-3 rounded-[20px] bg-wash-4 p-4">
            <p className="min-w-0 flex-1 basis-60 text-pretty text-ui-14 text-muted-foreground">
              26 ready-made voices, women and men, come with PocketTTS.
            </p>
            <button type="button" onClick={onGetReadyMade} className={SOFT}>
              {readyMade?.here
                ? "Show them"
                : readyMade
                  ? `Get them, ${sizeText(readyMade.bytes)}`
                  : "Get them"}
            </button>
          </div>
        )}
      </section>
      <AddVoice
        open={adding}
        clips={clips}
        onClose={() => useVoicesPage.setState({ adding: false })}
        onAdded={(voice) => {
          toast.success(`${voice.name} is ready to speak`);
          onUse(savedCard(voice));
        }}
      />
      {editing && (
        <SaveVoiceDialog
          open={true}
          onOpenChange={(next) => !next && setEditing(null)}
          mode="edit"
          voiceId={editing.id}
          initial={{
            name: editing.name,
            transcript: editing.transcript ?? "",
            language: editing.language ?? "",
            description: editing.description ?? "",
            gender: genderOf(editing.tags),
          }}
          onSubmit={(details) =>
            useAudioVoicesStore.getState().rename(editing.id, {
              name: details.name,
              transcript: details.transcript || null,
              language: details.language || null,
              description: details.description || null,
              tags: withGender(editing.tags ?? [], details.gender ?? null),
            })
          }
        />
      )}
      <AlertDialog
        open={deleting !== null}
        onOpenChange={(next) => !next && setDeleting(null)}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle className="[overflow-wrap:anywhere]">Delete {deleting?.name}?</AlertDialogTitle>
            <AlertDialogDescription>
              The voice is gone for good. Clips it already spoke are kept.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Keep it</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                if (!deleting) return;
                void useAudioVoicesStore
                  .getState()
                  .remove(deleting.id)
                  .then(
                    () => toast.success(`${deleting.name} is deleted`),
                    (error) =>
                      toast.error(
                        error instanceof Error
                          ? error.message
                          : "Could not delete the voice",
                      ),
                  );
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

function Way({
  icon,
  title,
  line,
  colours,
  onClick,
}: {
  icon: IconSvgElement;
  title: string;
  line: string;
  colours: readonly [string, string];
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="group/way relative flex min-h-36 cursor-pointer flex-col justify-end gap-1 overflow-hidden rounded-[26px] bg-card p-5 text-left shadow-[var(--composer-shadow)] outline-none transition-transform hover:-translate-y-0.5 focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none"
    >
      <CardGlow
        colours={colours}
        className="opacity-45 transition-opacity duration-300 group-hover/way:opacity-70"
      />
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.6}
        className="absolute right-5 top-5 size-7"
      />
      <span className="relative font-heading text-ui-20 font-medium tracking-[-0.01em]">
        {title}
      </span>
      <span className="relative text-pretty text-ui-14 text-muted-foreground">
        {line}
      </span>
    </button>
  );
}

export function AddVoice({
  open,
  clips,
  onClose,
  onAdded,
}: {
  open: boolean;
  clips: readonly AudioGalleryClip[];
  onClose: () => void;
  onAdded: (voice: AudioVoice) => void;
}) {
  const [value, setValue] = useState<AudioSourceSelection | null>(null);
  const [coming, setComing] = useState(false);
  useEffect(() => {
    if (!open) setValue(null);
  }, [open]);
  const keep = (event: Event) => {
    if (value || coming) event.preventDefault();
  };
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        onInteractOutside={keep}
        onEscapeKeyDown={keep}
        className={cn(DIALOG, "max-h-[92dvh] overflow-y-auto sm:max-w-lg")}
      >
        <DialogTitle className="text-ui-21">Copy a voice</DialogTitle>
        <SourceBox
          ask={{
            title: "Whose voice?",
            line: "Ten seconds of clear speech is enough. Only copy a voice you may use.",
            file: "Choose a file",
            first: "record",
            read: "The tide was out and the boats lay on their sides, waiting for someone to bring the water back.",
          }}
          value={value}
          onChange={setValue}
          onStatus={({ phase }) =>
            setComing(phase === "recording" || phase === "uploading")
          }
          handle={null}
          clips={clips}
          active={open}
          seconds={300}
          note={referenceLengthNote}
          compact={true}
        />
        {value && value.kind !== "voice" && (
          <SaveVoiceForm
            key={value.id}
            bare={true}
            mode="create"
            initial={{
              name:
                value.kind === "clip" || /^recording/i.test(value.name)
                  ? ""
                  : nameOfSource(value),
              transcript: value.transcript ?? "",
              language: "",
            }}
            onCancel={onClose}
            onSubmit={(details) =>
              useAudioVoicesStore.getState().save({
                source:
                  value.kind === "input"
                    ? { input_id: value.id }
                    : { clip_id: value.id },
                name: details.name,
                transcript: details.transcript || null,
                language: details.language || null,
                description: details.description || null,
                tags: withGender([], details.gender ?? null),
              })
            }
            onSaved={(voice) => {
              onClose();
              onAdded(voice);
            }}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

export function UnsavedClip({
  url,
  prompt,
  onDownload,
  onDismiss,
}: {
  url: string;
  prompt: string;
  onDownload: () => void;
  onDismiss: () => void;
}) {
  const title = clipTitle(prompt) || "New clip";
  const sound = useBlobSound(url);
  const track = useMemo<Track>(
    () => ({ id: `unsaved:${url.slice(-64)}`, name: title, url: async () => url }),
    [url, title],
  );
  const play = useTrackPlay(track, sound?.seconds ?? null);
  return (
    <div
      role="status"
      className={cn(CARD, "simple-in flex flex-wrap items-center gap-3 p-3")}
    >
      <PlayDot playing={play.playing} name={title} size={40} onClick={play.toggle} />
      <span className="grid min-w-0 flex-1 basis-40">
        <span className="truncate text-ui-15 font-medium">{title}</span>
        <span className="text-pretty text-ui-13 text-muted-foreground">
          This one could not be saved. Download it to keep it.
        </span>
      </span>
      <button type="button" onClick={onDownload} className={SOFT}>
        <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
        Download
      </button>
      <SmallButton icon={Cancel01Icon} label="Dismiss" onClick={onDismiss} />
    </div>
  );
}
