// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useEffect, useRef } from "react";

import { cn } from "@/lib/utils";
import { formatSeconds } from "../components/waveform-peaks";
import { useElapsed } from "../records/clock";
import type { LiveTranscript } from "../transcript/use-live-transcript";
import { LIFTED, SOFT, STRONG } from "./look";
import { ThrowAway } from "./source-box";

const WAY = cn(SOFT, LIFTED);

export function TranscribeListening({
  live,
  words,
}: { live: LiveTranscript; words: ReactNode }) {
  const on = live.phase === "on";
  return (
    <div className="grid justify-items-center gap-4 rounded-[20px] bg-wash-4 px-5 py-8 text-center">
      <p className="flex items-center gap-3.5 font-heading text-ui-20 font-medium tabular-nums">
        <Level read={on ? live.level : null} />
        {on ? (
          <Since at={live.startedAt} />
        ) : live.phase === "closing" ? (
          "Keeping your recording"
        ) : (
          "Opening the microphone"
        )}
      </p>
      {words ?? (
        <p className="text-ui-15 text-muted-foreground">
          Up to 30 minutes. Read it once you are done.
        </p>
      )}
      {live.note && (
        <output className="text-pretty text-ui-14 text-muted-foreground">
          {live.note}
        </output>
      )}
      {live.phase !== "closing" && (
        <div className="flex gap-2">
          <button
            type="button"
            disabled={!on}
            onClick={() => void live.stop()}
            className={STRONG}
          >
            Done
          </button>
          <ThrowAway
            since={live.startedAt ?? Date.now()}
            onDrop={live.discard}
            className={WAY}
          />
        </div>
      )}
    </div>
  );
}

function Level({ read }: { read: (() => number) | null }) {
  const dot = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!read) return;
    let frame = 0;
    const draw = () => {
      if (dot.current)
        dot.current.style.transform = `scale(${1 + Math.min(0.9, read() * 1.8)})`;
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [read]);
  return (
    <span
      ref={dot}
      aria-hidden={true}
      className="size-2.5 rounded-full bg-destructive transition-transform duration-100"
    />
  );
}

function Since({ at }: { at: number | null }) {
  return <>{formatSeconds(useElapsed(at ?? Date.now()))}</>;
}
