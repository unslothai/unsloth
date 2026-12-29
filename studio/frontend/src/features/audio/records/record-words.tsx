// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Fragment,
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { playbackSeconds } from "@/features/library/audio-playback";
import { prefersReducedMotion } from "@/features/settings";
import { cn } from "@/lib/utils";
import { lyricLines } from "./record-name";
import { speakerColour } from "./colours";
import { useEdgeFade } from "../simple/use-edge-fade";
import type { RecordSound } from "./sound-shape";
import { type TimedWord, timeWords, wordAt } from "./word-timing";

export interface SpokenLine {
  text: string;
  speaker?: string | null;
  start_s: number;
  end_s: number;
}

export function useWordAt(
  words: readonly TimedWord[],
  live: boolean,
  loaded: boolean,
): number {
  const [at, setAt] = useState(-1);
  useEffect(() => {
    const read = () => setAt(loaded ? wordAt(words, playbackSeconds()) : -1);
    read();
    if (!live) return;
    let frame = 0;
    const tick = () => {
      read();
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [words, live, loaded]);
  return at;
}

const HANDS_OFF_MS = 4000;

function useFollow(at: number, live: boolean) {
  const box = useRef<HTMLDivElement>(null);
  const touched = useRef(0);
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const hold = () => {
      touched.current = Date.now();
    };
    element.addEventListener("wheel", hold, { passive: true });
    element.addEventListener("touchmove", hold, { passive: true });
    return () => {
      element.removeEventListener("wheel", hold);
      element.removeEventListener("touchmove", hold);
    };
  }, []);
  useEffect(() => {
    const element = box.current;
    if (
      !(element && live) ||
      at < 0 ||
      Date.now() - touched.current < HANDS_OFF_MS
    )
      return;
    const word = element.querySelector<HTMLElement>("[data-now]");
    if (!word) return;
    const frame = element.getBoundingClientRect();
    const spot = word.getBoundingClientRect();
    const off = spot.top - frame.top - frame.height * 0.4;
    if (spot.top < frame.top + 40 || spot.bottom > frame.bottom - 90)
      element.scrollBy({
        top: off,
        behavior: prefersReducedMotion() ? "auto" : "smooth",
      });
  }, [at, live]);
  return box;
}

const Words = memo(function Words({
  words,
  at,
  from,
  loaded,
  onJump,
}: {
  words: readonly TimedWord[];
  at: number;
  from: number;
  loaded: boolean;
  onJump: (seconds: number) => void;
}) {
  return words.map((word, i) => {
    const place = from + i;
    return (
      // biome-ignore lint/suspicious/noArrayIndexKey: words repeat
      <Fragment key={i}>
        <span
          data-now={place === at || undefined}
          onClick={() => onJump(word.start)}
          className={cn(
            "record-word cursor-pointer rounded-[0.22em]",
            loaded && place > at && "opacity-45",
          )}
        >
          {word.text}
        </span>{" "}
      </Fragment>
    );
  });
});

export function RecordWords({
  text,
  lines,
  sung,
  sound,
  seconds,
  loaded,
  playing,
  onJump,
}: {
  text: string;
  lines?: readonly SpokenLine[];
  sung: boolean;
  sound: RecordSound | null;
  seconds: number | null;
  loaded: boolean;
  playing: boolean;
  onJump: (seconds: number) => void;
}) {
  const groups = useMemo(() => {
    if (sung) return null;
    if (lines?.length)
      return lines.map((line) => ({
        speaker: line.speaker ?? null,
        words: timeWords(line.text, line.end_s - line.start_s, []).map(
          (word) => ({
            text: word.text,
            start: word.start + line.start_s,
            end: word.end + line.start_s,
          }),
        ),
      }));
    if (!(sound && seconds)) return null;
    const all = timeWords(text, seconds, sound.pauses);
    let from = 0;
    return text
      .split(/\n+/)
      .map((part) => part.split(/\s+/).filter(Boolean).length)
      .filter(Boolean)
      .map((count) => {
        const words = all.slice(from, from + count);
        from += count;
        return { speaker: null as string | null, words };
      });
  }, [text, lines, sung, sound, seconds]);
  const words = useMemo(
    () => groups?.flatMap((group) => group.words) ?? [],
    [groups],
  );
  const at = useWordAt(words, playing, loaded);
  const box = useFollow(at, playing);
  const fade = useEdgeFade(box, groups ?? text);
  const speakers = useMemo(
    () => [...new Set(groups?.map(({ speaker }) => speaker).filter(Boolean))],
    [groups],
  );
  const verses = useMemo(() => (sung ? lyricLines(text) : []), [sung, text]);
  let from = 0;
  return (
    <div
      ref={box}
      // biome-ignore lint/a11y/noNoninteractiveTabindex: scrolls by keyboard
      tabIndex={0}
      aria-label={sung ? "Lyrics" : "What it says"}
      role="group"
      className="hover-scrollbar -mx-2 max-h-[min(22rem,46dvh)] overflow-y-auto rounded-lg px-2 outline-none focus-visible:ring-2 focus-visible:ring-ring"
      style={fade}
    >
      {sung ? (
        <div
          className="grid gap-0.5 text-ui-16 leading-relaxed"
        >
          {verses.map((line, i) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: lines repeat
            <p
              key={i}
              dir="auto"
              className={cn("text-pretty", line.section && i > 0 && "pt-6")}
            >
              {line.section && (
                <span className="mb-1 block text-ui-13 font-medium text-muted-foreground">
                  {line.section}
                </span>
              )}
              {line.text}
            </p>
          ))}
        </div>
      ) : (
        <div
          className="grid gap-[0.7em] text-pretty text-ui-17 leading-relaxed"
        >
          {groups
            ? groups.map((group, i) => {
                const start = from;
                from += group.words.length;
                const who = group.speaker;
                return (
                  // biome-ignore lint/suspicious/noArrayIndexKey: lines repeat
                  <p
                    key={i}
                    className={cn(
                      who &&
                        "grid grid-cols-[7rem_minmax(0,1fr)] items-baseline gap-x-4 max-sm:grid-cols-1",
                    )}
                  >
                    {who && (
                      <span
                        className="truncate text-ui-14 font-medium"
                        style={{
                          color: speakerColour(speakers.indexOf(who)),
                        }}
                      >
                        {groups[i - 1]?.speaker === who ? "" : who}
                      </span>
                    )}
                    <span dir="auto">
                      <Words
                        words={group.words}
                        // Kept within the paragraph, so that only the one being read is drawn for each word.
                        at={Math.min(
                          Math.max(at, start - 1),
                          start + group.words.length,
                        )}
                        from={start}
                        loaded={loaded}
                        onJump={onJump}
                      />
                    </span>
                  </p>
                );
              })
            : text.split(/\n+/).map((part, i) => (
                // biome-ignore lint/suspicious/noArrayIndexKey: paragraphs repeat
                <p key={i} dir="auto">{part}</p>
              ))}
        </div>
      )}
    </div>
  );
}
