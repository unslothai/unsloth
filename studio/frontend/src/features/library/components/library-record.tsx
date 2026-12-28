// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";

import { ClipArt } from "@/features/audio/simple/clip-list";
import { itemTitle } from "@/features/audio/records/use-record";
import { PlayMark, TAKES_PLACE, usePlainArt } from "@/features/audio/simple/look";
import { useT } from "@/i18n";
import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { cn } from "@/lib/utils";
import type { LibraryItem } from "../api";
import { libraryTrack, toggleTrack, usePlayback } from "../audio-playback";

function usePlayButton(item: LibraryItem) {
  const t = useT();
  const { track, playing: sounding } = usePlayback();
  const playing = sounding && track?.id === item.id;
  const name = itemTitle(item);
  return {
    playing,
    button: {
      type: "button",
      "aria-label": t(playing ? "library.audio.pause" : "library.audio.play", { name }),
      "data-playing": playing || undefined,
      onClick: () => void toggleTrack({ ...libraryTrack(item), name }),
    } as const,
  };
}

export function LibraryRecord({
  item,
  className,
}: { item: LibraryItem; className?: string }) {
  const { playing, button } = usePlayButton(item);
  return (
    <button
      {...button}
      className={cn(
        "grid cursor-pointer place-items-center rounded-[15px] outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
        className,
      )}
    >
      <ClipArt item={item} size={44} />
      <PlayMark
        playing={playing}
        className={cn(
          "group-hover/library-card:opacity-100 group-focus-within/library-card:opacity-100 pointer-coarse:opacity-100",
          playing ? "opacity-100" : "opacity-0",
        )}
      />
    </button>
  );
}

export function LibraryRecordPlay({
  item,
  tabIndex,
  className,
}: { item: LibraryItem; tabIndex?: number; className?: string }) {
  const { playing, button } = usePlayButton(item);
  const plain = usePlainArt();
  return (
    <button
      {...button}
      tabIndex={tabIndex}
      className={cn(
        plain && TAKES_PLACE,
        "grid cursor-pointer place-items-center rounded-full bg-foreground text-background outline-none transition-[transform,opacity] hover:scale-106 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background motion-reduce:transition-none",
        className,
      )}
    >
      {playing ? (
        <HugeiconsIcon
          icon={PauseIcon}
          className="size-[42%] [&_path]:fill-current"
        />
      ) : (
        <PlayIcon className="ml-[6%] size-[42%] [&_path]:fill-current" />
      )}
    </button>
  );
}
