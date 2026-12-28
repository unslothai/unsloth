// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useContext, useRef, useState } from "react";

import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import type { VoiceCard } from "../records/voice-cards";
import { type Hear, StoryPane } from "./story-hear";
import type { StoryCharacter } from "./story-text";
import { POPUP, PlayMark, ROW, SOFT, Voice } from "../simple/look";
import { PopupList, popupKeys } from "../simple/popup-list";
import { VoiceOption } from "../simple/voice-option";

export interface VoiceList {
  voices: readonly VoiceCard[];
  onAdd: ((one: StoryCharacter) => void) | null;
  onGetVoices: () => void;
}

export function CastMember({
  one,
  colour,
  voice,
  line,
  narrow,
  making,
  locked,
  hear,
  list,
  onPick,
}: {
  one: StoryCharacter;
  colour: number;
  voice: VoiceCard | null;
  line: string;
  narrow: boolean;
  making: boolean;
  locked: boolean;
  hear: Hear;
  list: VoiceList;
  onPick: (voice: VoiceCard) => void;
}) {
  const [open, setOpen] = useState(false);
  const pane = useContext(StoryPane);
  const playing = voice !== null && hear.playing(voice, line);
  const play = () => (voice ? void hear.toggle(voice, line) : list.onGetVoices());
  const size = narrow ? 60 : 52;
  return (
    <li
      className={cn(
        narrow
          ? "flex w-17 min-w-0 shrink-0 flex-col items-center gap-2 text-center"
          : cn(ROW, making && "bg-wash-4"),
      )}
    >
      <button
        type="button"
        onClick={play}
        aria-label={`${playing ? "Pause" : "Hear"} ${voice ? `${one.name} in the voice ${voice.name}` : one.name}`}
        className={cn(
          "relative shrink-0 cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          (making || (voice && hear.waiting(voice, line))) && "animate-pulse",
        )}
        style={{ borderRadius: size * 0.34 }}
      >
        <Voice name={one.name} colour={colour} letter={locked && !voice} size={size} />
        {!(locked && !voice) && <PlayMark playing={playing} />}
      </button>
      <div className={cn("grid min-w-0", narrow ? "w-full justify-items-center gap-1" : "flex-1")}>
        <h2 className={cn("w-full truncate font-heading font-medium", narrow ? "text-ui-14" : "text-ui-16")}>
          {one.name}
        </h2>
        {!narrow && (
          <p className="w-full truncate text-ui-13 text-[var(--quiet)]">{voice ? voiceLine(voice, one.name) : "No voice yet"}</p>
        )}
      </div>
        {voice && (
          <Popover open={open} onOpenChange={setOpen}>
            <PopoverTrigger asChild={true}>
              <button
                type="button"
                disabled={locked}
                aria-label={`Swap ${one.name}'s voice`}
                title="Choose another voice"
                className={cn(SOFT, "h-8 px-3 text-ui-13 disabled:opacity-0")}
              >
                Swap
              </button>
            </PopoverTrigger>
            <PopoverContent
              container={pane}
              collisionPadding={12}
              align={narrow ? "center" : "end"}
              sideOffset={10}
              className={cn(POPUP, "w-80 max-w-[calc(100vw-1.5rem)]")}
              aria-label={`Voices for ${one.name}`}
            >
              <VoiceChoices
                list={list}
                one={one}
                chosen={voice?.id ?? null}
                line={line}
                hear={hear}
                onPick={(next) => {
                  setOpen(false);
                  onPick(next);
                }}
                onLeave={() => setOpen(false)}
              />
            </PopoverContent>
          </Popover>
        )}
    </li>
  );
}

export function AddVoice({
  narrow,
  hear,
  list,
  choose,
  onPick,
}: {
  narrow: boolean;
  hear: Hear;
  list: VoiceList;
  choose: boolean;
  onPick: (voice: VoiceCard | null) => void;
}) {
  const [open, setOpen] = useState(false);
  const pane = useContext(StoryPane);
  const picked = useRef(false);
  const size = narrow ? 60 : 52;
  return (
    <li className={cn(narrow && "w-17 shrink-0")}>
      <Popover open={open} onOpenChange={(next) => (choose ? setOpen(next) : onPick(null))}>
        <PopoverTrigger asChild={true}>
          <button
            type="button"
            className={cn(
              "group/add cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-ring",
              narrow
                ? "flex w-full flex-col items-center gap-2 rounded-[20px] text-center text-ui-14"
                : cn(ROW, "w-full text-left text-ui-16 aria-expanded:bg-wash-4"),
            )}
          >
            <span
              aria-hidden="true"
              className="grid shrink-0 place-items-center bg-wash-6 transition-colors group-hover/add:bg-wash-10"
              style={{ width: size, height: size, borderRadius: size * 0.34 }}
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-5.5" />
            </span>
            <span className="whitespace-nowrap font-heading font-medium">{narrow ? "Add" : "Add a voice"}</span>
          </button>
        </PopoverTrigger>
        <PopoverContent
          container={pane}
          collisionPadding={12}
          align={narrow ? "center" : "start"}
          sideOffset={6}
          className={cn(POPUP, "w-80 max-w-[calc(100vw-1.5rem)]")}
          aria-label="Voices to add"
          onCloseAutoFocus={(event) => {
            if (picked.current) event.preventDefault();
            picked.current = false;
          }}
        >
          <VoiceChoices
            list={{ ...list, onAdd: null }}
            one={null}
            chosen={null}
            line="Hello, and welcome to the show."
            hear={hear}
            onPick={(next) => {
              picked.current = true;
              setOpen(false);
              onPick(next);
            }}
            onLeave={() => setOpen(false)}
          />
        </PopoverContent>
      </Popover>
    </li>
  );
}

const voiceLine = ({ id, name, line }: VoiceCard, whose: string) =>
  id === "own" || name.toLowerCase() === whose.toLowerCase()
    ? line
    : `${name}, ${line.charAt(0).toLowerCase() === "y" ? "your voice" : line}`;

function VoiceChoices({
  list,
  one,
  chosen,
  line,
  hear,
  onPick,
  onLeave,
}: {
  list: VoiceList;
  one: StoryCharacter | null;
  chosen: string | null;
  line: string;
  hear: Hear;
  onPick: (voice: VoiceCard) => void;
  onLeave: () => void;
}) {
  const { voices, onAdd, onGetVoices } = list;
  return (
    <div onKeyDown={popupKeys} className="flex min-h-0 flex-col gap-2">
      <PopupList
        role="radiogroup"
        aria-label="Voices"
        className="max-h-84"
      >
        {voices.map((voice) => (
          <VoiceOption
            key={voice.id}
            voice={voice}
            chosen={voice.id === chosen}
            playing={hear.playing(voice, line)}
            waiting={hear.waiting(voice, line)}
            onPick={() => onPick(voice)}
            onPlay={() => void hear.toggle(voice, line)}
          />
        ))}
      </PopupList>
      <div className="flex shrink-0 flex-wrap gap-1.5">
        {[
          { label: "Get more voices", act: onGetVoices },
          ...(onAdd && one ? [{ label: "Add your own", act: () => onAdd(one) }] : []),
        ].map(({ label, act }) => (
          <button
            key={label}
            type="button"
            onClick={() => {
              onLeave();
              act();
            }}
            className={cn(SOFT, "text-ui-13")}
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}
