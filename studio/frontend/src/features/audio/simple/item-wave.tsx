// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";

import type { LibraryItem } from "@/features/library/api";
import { usePlayback } from "@/features/library/audio-playback";
import { cn } from "@/lib/utils";
import { useItemOutline } from "../records/record-sound";
import { Wave } from "./wave";

export function useSeenSound(item: LibraryItem) {
  const box = useRef<HTMLSpanElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (seen || !box.current) return;
    const watch = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) setSeen(true);
    });
    watch.observe(box.current);
    return () => watch.disconnect();
  }, [seen]);
  return [box, useItemOutline(seen ? item : null)] as const;
}

export function ItemWave({
  item,
  height,
  className,
}: { item: LibraryItem; height: number; className?: string }) {
  const [box, sound] = useSeenSound(item);
  const { track, playing, ended } = usePlayback();
  const loaded = track?.id === item.id && !ended;
  return (
    <span ref={box} aria-hidden={true} className={cn("block", className)}>
      <Wave
        sound={sound}
        length={item.audio?.durationS ?? item.media?.durationS ?? null}
        loaded={loaded}
        playing={loaded && playing}
        height={height}
        name={item.name}
      />
    </span>
  );
}
