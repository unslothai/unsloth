// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useContext, useEffect, useState } from "react";

import { cn } from "@/lib/utils";
import { FindField, SOFT } from "../simple/look";
import { ClosePopup, PopupList, popupKeys } from "../simple/popup-list";
import { VoiceOption } from "../simple/voice-option";
import {
  type VoiceCard,
  type VoiceSpeaker,
  savedCard,
  useVoicePlay,
} from "../records/voice-cards";
import { voiceFits } from "../records/voice-gender";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import { addOwnVoice, showVoices } from "../stores/voices-page";

const MANY = 10;

export function VoiceList({
  speaker,
  ready,
  picked,
  disabled,
  onPick,
  onVoicesPage,
}: {
  speaker: VoiceSpeaker;
  ready: readonly VoiceCard[];
  picked: string | null;
  disabled: boolean;
  onPick: (voice: VoiceCard | null) => void;
  /** Outside Audio: called after the Voices page flag is set, to go there. */
  onVoicesPage?: () => void;
}) {
  const voices = useAudioVoicesStore((state) => state.voices);
  const refresh = useAudioVoicesStore((state) => state.refresh);
  useEffect(() => void refresh(), [refresh]);
  const close = useContext(ClosePopup);
  const [query, setQuery] = useState("");
  const play = useVoicePlay(speaker, "");
  const yours = speaker.clones ? voices.map(savedCard) : [];
  const words = query.trim().toLowerCase();
  const fits = (voice: VoiceCard) => voiceFits(voice, words);
  const groups = [
    { title: "Yours", voices: yours.filter(fits) },
    { title: "Ready-made", voices: ready.filter(fits) },
  ].filter((group) => group.voices.length > 0);
  const row = (voice: VoiceCard | null) => (
    <VoiceOption
      key={voice?.id ?? "own"}
      voice={voice}
      chosen={(voice?.id ?? null) === picked}
      playing={voice !== null && play.playing(voice)}
      waiting={voice !== null && play.waiting === voice.id}
      disabled={disabled}
      onPick={() => {
        onPick(voice);
        close();
      }}
      onPlay={() => voice && void play.toggle(voice)}
    />
  );
  return (
    <div
      onKeyDown={popupKeys}
      className="flex min-h-0 w-[calc(296px*var(--ui-space-scale,1))] max-w-full flex-col gap-2 max-sm:w-full"
    >
      {yours.length + ready.length > MANY && (
        <FindField label="Find a voice" value={query} onChange={setQuery} />
      )}
      <PopupList
        role="radiogroup"
        aria-label="Voice"
        className="max-h-[calc(320px*var(--ui-space-scale,1))]"
      >
        {ready.length === 0 && !words && row(null)}
        {groups.map(({ title, voices: some }) => (
          <div key={title} role="presentation" className="grid gap-0.5">
            {groups.length > 1 && (
              <span className="px-1.5 pb-0.5 pt-1.5 text-ui-13 text-muted-foreground">
                {title}
              </span>
            )}
            {some.map(row)}
          </div>
        ))}
        {words && groups.length === 0 && (
          <p className="px-2 py-3 text-ui-13 text-muted-foreground">
            No voice by that name.
          </p>
        )}
      </PopupList>
      <div className="flex shrink-0 flex-wrap gap-1.5 [@media(max-height:40rem)]:hidden">
        <button type="button" onClick={() => {
            showVoices();
            onVoicesPage?.();
          }} className={cn(SOFT, "text-ui-13 [&_svg]:size-4")}>
          All voices
        </button>
        {speaker.clones && (
          <button type="button" onClick={() => {
            addOwnVoice();
            onVoicesPage?.();
          }} className={cn(SOFT, "text-ui-13 [&_svg]:size-4")}>
            <HugeiconsIcon
              icon={PlusSignIcon}
              strokeWidth={1.75}
            />
            Add your own
          </button>
        )}
      </div>
    </div>
  );
}
