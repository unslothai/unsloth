// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AiTranslateIcon,
  BubbleChatIcon,
  Cancel01Icon,
  ClosedCaptionIcon,
  Download01Icon,
  Edit03Icon,
  Undo02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ComponentProps, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import { Copy01Icon } from "@/lib/copy-icon";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { formatSeconds } from "../components/waveform-peaks";
import { speakerColour } from "../records/colours";
import { modelLabel } from "../records/getting-ready";
import { TranscriptExportItems } from "../transcript-gallery";
import type { TranscriptExportFormat } from "../transcript-export";
import {
  type TranscriptDetails as Details,
  hasSpeakers,
  speakerLabel,
} from "../transcript-model";
import { nameHints } from "../transcript/name-hints";
import { SpeakerName } from "../transcript/speaker-name";
import { type Spoken, spokenOf } from "../transcript/spoken-words";
import {
  languageName,
  transcriptTitle,
} from "../transcript/transcript-document";
import { TranscriptWords } from "../transcript/transcript-words";
import { useSourceSound } from "../transcript/use-source-sound";
import "../transcript/transcript.css";
import { bringIntoView } from "./clip-details";
import { CARD, CARD_TITLE, IconTile, PlayDot, SOFT, SmallButton } from "./look";
import { useKeepsFocus } from "./use-keeps-focus";
import { Wave } from "./wave";

const NO_PAUSES: readonly (readonly [number, number])[] = [];

export function TranscriptDetails({
  seed,
  title,
  text,
  details,
  names,
  model,
  saved,
  busy,
  menu,
  canFix,
  canUndo,
  onRename,
  onFix,
  onUndo,
  onSave,
  onCopy,
  onReadAloud,
  onTranslate,
  onChat,
  onClose,
}: {
  seed: string;
  title: string;
  text: string;
  details: Details;
  names: Readonly<Record<string, string>>;
  model: string;
  saved: boolean;
  busy: boolean;
  menu: ReactNode;
  canFix: boolean;
  canUndo: boolean;
  onRename: (id: string, name: string) => void;
  onFix: (spoken: Spoken, index: number, typed: string) => void;
  onUndo: () => void;
  onSave: (format: TranscriptExportFormat) => void;
  onCopy: () => void;
  onReadAloud?: () => void;
  onTranslate?: () => void;
  onChat: () => void;
  onClose: () => void;
}) {
  const { segments, speakers, source, duration, language } = details;
  const audio = useSourceSound(source, duration);
  const { sound, length, playing, loaded, toggle, jump } = audio;
  const [fixing, setFixing] = useState(false);
  const [ignored, setIgnored] = useState<readonly string[]>([]);
  const timed = segments.length > 0;
  const pauses = sound?.pauses.length ? sound.pauses : NO_PAUSES;
  // The sound knows the length better, and only words without times need it.
  const guessed = timed ? duration : length;
  const spoken = useMemo(
    () => spokenOf(text, { ...details, duration: guessed }, pauses),
    [text, details, guessed, pauses],
  );
  const named = hasSpeakers(details);
  const colorOf = useMemo(() => {
    const order = speakers.map(({ id }) => id);
    return (id: string | undefined) => {
      const place = id === undefined ? -1 : order.indexOf(id);
      return named && place >= 0
        ? speakerColour(place)
        : "var(--primary)";
    };
  }, [speakers, named]);
  const hints = useMemo(
    () =>
      (named ? nameHints(segments, speakers, names) : []).filter(
        ({ speaker, name }) => !ignored.includes(`${speaker}:${name}`),
      ),
    [named, segments, speakers, names, ignored],
  );
  const { rename } = useSteadyActions({ rename: onRename });
  const nameOf = useCallback(
    (id: string) => (
      <SpeakerName
        label={speakerLabel(id, speakers, names)}
        name={names[id] ?? ""}
        standIn={speakerLabel(id, speakers, {})}
        color={colorOf(id)}
        onRename={(name) => rename(id, name)}
      />
    ),
    [speakers, names, colorOf, rename],
  );
  const heading = transcriptTitle(title);
  const box = useRef<HTMLElement>(null);
  useKeepsFocus(box);
  useEffect(() => {
    box.current?.focus({ preventScroll: true });
    const timer = setTimeout(() => bringIntoView(box.current), 160);
    return () => clearTimeout(timer);
  }, []);
  useEffect(() => {
    if (!canFix) setFixing(false);
  }, [canFix]);
  return (
    <section
      ref={box}
      id="transcribe-result"
      // biome-ignore lint/a11y/noNoninteractiveTabindex: opening it moves the focus here
      tabIndex={-1}
      aria-label={heading}
      aria-busy={busy || undefined}
      onKeyDown={(event) => {
        if ((event.target as Element).closest("input,textarea,[role=menu]")) return;
        if (
          fixing &&
          event.key.toLowerCase() === "z" &&
          (event.metaKey || event.ctrlKey)
        ) {
          event.preventDefault();
          onUndo();
        } else if (event.key === "Escape" && !event.defaultPrevented) {
          event.stopPropagation();
          if (fixing) setFixing(false);
          else onClose();
        }
      }}
      className={cn(
        CARD,
        "simple-in grid min-w-0 scroll-my-5 gap-5 p-5 outline-none",
        busy && "pointer-events-none opacity-60",
      )}
    >
      <header className="flex min-w-0 items-center gap-3.5">
        <IconTile icon={ClosedCaptionIcon} seed={seed} size={48} />
        <div className="grid min-w-0 flex-1 gap-0.5">
          <h2
            className={CARD_TITLE}
            title={heading}
          >
            {heading}
          </h2>
          <p className="truncate text-ui-14 text-muted-foreground">
            {[
              length ? formatSeconds(length) : "",
              languageName(language).replace(/^./, (first) => first.toUpperCase()),
              modelLabel(model),
            ]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>
        <div className="flex items-center">
          <span className={cn("contents", menu && "max-sm:hidden")}>
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <SmallButton icon={Download01Icon} label="Save as" />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="create-menu w-64">
                <TranscriptExportItems timed={timed} onExport={onSave} />
              </DropdownMenuContent>
            </DropdownMenu>
            <SmallButton icon={Copy01Icon} label="Copy the text" onClick={onCopy} />
          </span>
          {menu}
          <SmallButton icon={Cancel01Icon} label="Close" onClick={onClose} />
        </div>
      </header>
      {(audio.missing || !saved) && (
        <p className="text-pretty text-ui-14 text-muted-foreground">
          {audio.missing && "The recording itself is gone, the words are safe. "}
          {!saved && "Not saved yet. Save a copy to keep it."}
        </p>
      )}
      {toggle && (
        <div className="flex items-center gap-4">
          <PlayDot playing={playing} name={heading} size={48} onClick={toggle} />
          <Wave
            sound={sound}
            length={length}
            loaded={loaded}
            playing={playing}
            height={60}
            name={heading}
            onSeek={jump}
            className="flex-1"
          />
          <span className="w-10 shrink-0 text-right text-ui-13 tabular-nums text-muted-foreground">
            {formatSeconds(length)}
          </span>
        </div>
      )}
      {hints.length > 0 && (
        <div role="group" aria-label="Names heard" className="flex flex-wrap gap-2">
          {hints.map(({ speaker, name, said }) => (
            <span key={speaker} className="flex items-center rounded-full bg-wash-6 pr-1">
              <button
                type="button"
                title={`Heard “${said}”`}
                onClick={() => onRename(speaker, name)}
                className={cn(SOFT, "bg-transparent")}
              >
                <HugeiconsIcon icon={Tick02Icon} />
                {speakerLabel(speaker, speakers, names)} is {name}
              </button>
              <SmallButton
                icon={Cancel01Icon}
                label={`${speakerLabel(speaker, speakers, names)} is not ${name}`}
                onClick={() => setIgnored((list) => [...list, `${speaker}:${name}`])}
                className="size-7 pointer-coarse:size-9"
              />
            </span>
          ))}
        </div>
      )}
      <div className="@container/said flex max-h-[min(30rem,56dvh)] min-h-0 flex-col">
        <TranscriptWords
          spoken={spoken}
          plainText={!timed}
          playing={playing}
          loaded={loaded}
          fixing={fixing}
          canPlay={toggle !== null}
          colorOf={colorOf}
          nameOf={named ? nameOf : null}
          onJump={jump}
          onFix={(index, typed) => onFix(spoken, index, typed)}
        />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {fixing ? (
          <>
            <Step icon={Tick02Icon} label="Done" onClick={() => setFixing(false)} />
            <Step icon={Undo02Icon} label="Undo" disabled={!canUndo} onClick={onUndo} />
            <span className="px-1 text-ui-14 text-muted-foreground">
              Click a word and type. Enter keeps it, Tab goes on.
            </span>
          </>
        ) : (
          <>
            <Step
              icon={Download01Icon}
              label={timed ? "Save as subtitles" : "Save as text"}
              onClick={() => onSave(timed ? "srt" : "txt")}
            />
            {onReadAloud && (
              <Step icon={AiSpeechIcon} label="Read it aloud" onClick={onReadAloud} />
            )}
            <Step
              icon={Edit03Icon}
              label="Fix a word"
              disabled={!canFix}
              onClick={() => setFixing(true)}
            />
            {onTranslate && (
              <Step icon={AiTranslateIcon} label="Translate to English" onClick={onTranslate} />
            )}
            <Step icon={BubbleChatIcon} label="Chat about this" onClick={onChat} />
          </>
        )}
      </div>
    </section>
  );
}

function Step({
  icon,
  label,
  ...button
}: ComponentProps<"button"> & { icon: IconSvgElement; label: string }) {
  return (
    <button type="button" className={SOFT} {...button}>
      <HugeiconsIcon icon={icon} strokeWidth={1.75} />
      {label}
    </button>
  );
}
