// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";

import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import type { VoiceCard } from "../records/voice-cards";
import { ANY_WAY, ON_ROW, PlayMark, Voice } from "./look";
import { PICK } from "./popup-list";

export function VoiceOption({
  voice,
  chosen,
  playing,
  waiting,
  disabled = false,
  onPick,
  onPlay,
}: {
  voice: VoiceCard | null;
  chosen: boolean;
  playing: boolean;
  waiting: boolean;
  disabled?: boolean;
  onPick: () => void;
  onPlay: () => void;
}) {
  return (
    <div
      data-row=""
      className="group/row relative flex items-center gap-3 rounded-[16px] p-1.5 pr-3 transition-colors hover:bg-wash-6"
    >
      {voice ? (
        <button
          type="button"
          disabled={disabled}
          aria-label={`${playing ? "Pause" : "Hear"} ${voice.name}`}
          title={playing ? "Pause" : "Hear it"}
          onClick={onPlay}
          className={cn(
            "relative z-10 shrink-0 cursor-pointer rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default",
            waiting && "animate-pulse",
          )}
        >
          <Voice name={voice.name} size={36} />
          <PlayMark playing={playing} className={playing || waiting ? undefined : ON_ROW} />
        </button>
      ) : (
        <Voice name={null} size={36} />
      )}
      <button
        type="button"
        // biome-ignore lint/a11y/useSemanticElements: a row that also holds its play button
        role="radio"
        aria-checked={chosen}
        disabled={disabled}
        onClick={onPick}
        {...PICK}
        className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 text-left outline-none after:absolute after:inset-0 after:rounded-[16px] focus-visible:after:ring-2 focus-visible:after:ring-inset focus-visible:after:ring-ring disabled:cursor-default disabled:opacity-50"
      >
        <span className="grid min-w-0 flex-1">
          <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-14 font-medium")}>
            {voice?.name ?? "Its own voice"}
          </span>
          <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-13 text-muted-foreground")}>
            {voice?.line ?? "Whatever the model chooses"}
          </span>
        </span>
        {chosen && (
          <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-4.5 shrink-0" />
        )}
      </button>
    </div>
  );
}
