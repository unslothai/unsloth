// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { playbackSeconds } from "@/features/library/audio-playback";
import { prefersReducedMotion } from "@/features/settings";
import { cn } from "@/lib/utils";
import { useEdgeFade } from "../simple/use-edge-fade";
import {
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { formatTimestamp } from "../transcript-model";
import {
  type Spoken,
  type SpokenWord,
  type Turn,
  tokensOf,
  turnsOf,
  wordAt,
} from "./spoken-words";

const HANDS_OFF_MS = 4000;
const UNSURE = 0.6;

function useSpokenAt(
  spoken: Spoken,
  playing: boolean,
  loaded: boolean,
): number | null {
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    const read = () =>
      setAt(
        loaded && spoken.timing !== "none"
          ? wordAt(spoken, playbackSeconds())
          : null,
      );
    read();
    if (!playing) return;
    let frame = requestAnimationFrame(function tick() {
      read();
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [spoken, playing, loaded]);
  return at;
}

function WordField({
  text,
  onDone,
}: {
  text: string;
  onDone: (typed: string | null, step: -1 | 0 | 1) => void;
}) {
  const [draft, setDraft] = useState(text);
  const done = useRef(false);
  const finish = (typed: string | null, step: -1 | 0 | 1) => {
    if (done.current) return;
    done.current = true;
    onDone(typed, step);
  };
  return (
    <input
      // biome-ignore lint/a11y/noAutofocus: opened by choosing this word
      autoFocus={true}
      aria-label={`Fix “${text}”`}
      value={draft}
      autoComplete="off"
      onChange={(event) => setDraft(event.target.value)}
      onFocus={(event) => event.target.select()}
      onBlur={() => finish(draft, 0)}
      onKeyDown={(event) => {
        event.stopPropagation();
        if (event.nativeEvent.isComposing) return;
        const step = event.key === "Tab" ? (event.shiftKey ? -1 : 1) : 0;
        if (event.key !== "Enter" && event.key !== "Escape" && !step) return;
        event.preventDefault();
        finish(event.key === "Escape" ? null : draft, step);
      }}
      style={
        {
          "--typed": `${Math.max(2, [...draft].length + 1)}ch`,
        } as CSSProperties
      }
      className="transcript-field"
    />
  );
}

const TurnText = memo(function TurnText({
  words,
  turn,
  at,
  started,
  lit,
  stop,
  plays,
  fixing,
  editing,
  onDone,
}: {
  words: readonly SpokenWord[];
  turn: Turn;
  at: number;
  started: boolean;
  lit: boolean;
  stop: number;
  plays: boolean;
  fixing: boolean;
  editing: number | null;
  onDone: (index: number, typed: string | null, step: -1 | 0 | 1) => void;
}) {
  return words.slice(turn.from, turn.to).map((word, i) => {
    const index = turn.from + i;
    const now = lit && started && index === at;
    const unsure = word.confidence !== undefined && word.confidence < UNSURE;
    return (
      // biome-ignore lint/suspicious/noArrayIndexKey: words repeat and are placed by number
      <span key={index}>
        {i > 0 && word.space ? " " : ""}
        {editing === index ? (
          <WordField
            text={word.text}
            onDone={(typed, step) => onDone(index, typed, step)}
          />
        ) : (
          <span
            data-word={index}
            data-now={now || undefined}
            role={fixing || plays ? "button" : undefined}
            // biome-ignore lint/a11y/noNoninteractiveTabindex: arrow keys walk the words, Enter plays or fixes one
            tabIndex={index === stop ? 0 : -1}
            title={unsure ? "The model wasn't sure about this word" : undefined}
            className={cn(
              "transcript-word",
              started && index > at && "opacity-60",
              unsure &&
                "underline decoration-dotted decoration-2 underline-offset-[0.18em]",
              fixing && "transcript-word-open",
            )}
          >
            {word.text}
          </span>
        )}
      </span>
    );
  });
});

export function TranscriptWords({
  spoken,
  plainText,
  playing,
  loaded,
  fixing,
  canPlay,
  colorOf,
  nameOf,
  onJump,
  onFix,
}: {
  spoken: Spoken;
  plainText: boolean;
  playing: boolean;
  loaded: boolean;
  fixing: boolean;
  canPlay: boolean;
  colorOf: (speaker: string | undefined) => string;
  nameOf: ((speaker: string) => ReactNode) | null;
  onJump: (seconds: number) => void;
  onFix: (index: number, typed: string) => void;
}) {
  const { words, timing } = spoken;
  const turns = useMemo(() => turnsOf(spoken, plainText), [spoken, plainText]);
  const now = useSpokenAt(spoken, playing, loaded);
  const [editing, setEditing] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const fade = useEdgeFade(box, turns);
  const touched = useRef(0);
  const focusNext = useRef<number | null>(null);
  const started = now !== null && !fixing;
  const at = started ? now : -1;
  const stop = Math.min(Math.max(at, 0), words.length - 1);

  useEffect(() => {
    if (!fixing) setEditing(null);
  }, [fixing]);

  const wordNode = useCallback(
    (index: number) =>
      box.current?.querySelector<HTMLElement>(`[data-word="${index}"]`),
    [],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: runs once the field gave its place back to the word
  useEffect(() => {
    if (focusNext.current === null) return;
    wordNode(Math.min(focusNext.current, words.length - 1))?.focus();
    focusNext.current = null;
  }, [editing, words, wordNode]);

  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const hold = () => {
      touched.current = Date.now();
    };
    for (const event of ["wheel", "touchmove"] as const)
      element.addEventListener(event, hold, { passive: true });
    return () => {
      for (const event of ["wheel", "touchmove"] as const)
        element.removeEventListener(event, hold);
    };
  }, []);
  useEffect(() => {
    const element = box.current;
    if (
      !(element && playing) ||
      at < 0 ||
      Date.now() - touched.current < HANDS_OFF_MS
    )
      return;
    const spot = wordNode(at)?.getBoundingClientRect();
    if (!spot) return;
    const frame = element.getBoundingClientRect();
    if (
      spot.top >= frame.top + 24 &&
      spot.bottom <= frame.bottom - frame.height * 0.28
    )
      return;
    element.scrollBy({
      top: spot.top - frame.top - frame.height * 0.3,
      behavior: prefersReducedMotion() ? "auto" : "smooth",
    });
  }, [at, playing, wordNode]);

  const fixRef = useRef(onFix);
  fixRef.current = onFix;
  const lastRef = useRef(words.length - 1);
  lastRef.current = words.length - 1;
  const finish = useCallback(
    (index: number, typed: string | null, step: -1 | 0 | 1) => {
      const made = typed === null ? 1 : tokensOf(typed).length;
      if (typed !== null) fixRef.current(index, typed);
      const next = step === 1 ? index + made : index + step;
      if (step !== 0 && next >= 0 && next <= lastRef.current + made - 1)
        setEditing(next);
      else {
        setEditing(null);
        focusNext.current = index;
      }
    },
    [],
  );

  const choose = (index: number) => {
    if (fixing) setEditing(index);
    else if (canPlay && timing !== "none") {
      touched.current = 0;
      onJump(words[index].start);
    }
  };
  const indexOf = (target: EventTarget) => {
    const word = (target as Element).closest?.<HTMLElement>("[data-word]");
    return word ? Number(word.dataset.word) : null;
  };
  const walk = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = indexOf(event.target);
    if (index === null) return;
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (event.key === "Enter" || (fixing && event.key === " ")) choose(index);
    else if (step) {
      const next = wordNode(index + step);
      next?.focus();
    } else return;
    event.preventDefault();
    event.stopPropagation();
  };

  return (
    <div
      ref={box}
      role="group"
      aria-label={fixing ? "Words you can fix" : "What was said"}
      onClick={(event) => {
        const index = indexOf(event.target);
        if (index !== null && (fixing || getSelection()?.isCollapsed !== false))
          choose(index);
      }}
      onKeyDown={walk}
      style={fade}
      className={cn(
        "hover-scrollbar -mx-2 grid min-h-0 flex-1 content-start gap-[0.9em] overflow-y-auto px-2 text-pretty text-ui-17 leading-relaxed outline-none",
        (canPlay && timing !== "none") || fixing
          ? "[&_[data-word]]:cursor-pointer"
          : "",
      )}
    >
      {turns.map((turn, i) => {
        const first = words[turn.from];
        const again = turns[i - 1]?.speaker === turn.speaker;
        const time = formatTimestamp(first.start);
        const stamp =
          timing !== "words" && timing !== "lines" ? null : canPlay ? (
            <button
              type="button"
              aria-label={`Play from ${time}`}
              onClick={() => onJump(first.start)}
              className={cn(
                "cursor-pointer rounded-full text-ui-12 tabular-nums text-muted-foreground outline-none transition-opacity focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-current hover:opacity-100!",
                nameOf
                  ? "shrink-0 opacity-0 group-hover/turn:opacity-100 pointer-coarse:opacity-100"
                  : "min-w-[7ch] text-left",
              )}
            >
              {time}
            </button>
          ) : (
            <span
              className={cn(
                "shrink-0 text-ui-12 tabular-nums text-muted-foreground",
                !nameOf && "min-w-[7ch]",
              )}
            >
              {time}
            </span>
          );
        return (
          <div
            key={turn.from}
            className={cn(
              "group/turn transcript-turn",
              nameOf
                ? cn(
                    "grid items-baseline gap-x-4 @max-[34rem]/said:grid-cols-1",
                    canPlay
                      ? "grid-cols-[7rem_minmax(0,1fr)]"
                      : "grid-cols-[9rem_minmax(0,1fr)]",
                  )
                : stamp && "grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-3",
            )}
            style={{ "--said": colorOf(turn.speaker) } as CSSProperties}
          >
            {nameOf && (
              <div className="flex min-w-0 items-baseline gap-1.5 text-ui-14">
                {turn.speaker && !again ? nameOf(turn.speaker) : null}
                {stamp}
              </div>
            )}
            {!nameOf && stamp}
            <p dir="auto" className="min-w-0 break-words">
              <TurnText
                words={words}
                turn={turn}
                at={at < turn.from ? -1 : Math.min(at, turn.to)}
                started={started}
                lit={timing !== "guess"}
                stop={stop >= turn.from && stop < turn.to ? stop : -1}
                plays={canPlay && timing !== "none"}
                fixing={fixing}
                editing={
                  editing !== null && editing >= turn.from && editing < turn.to
                    ? editing
                    : null
                }
                onDone={finish}
              />
            </p>
          </div>
        );
      })}
    </div>
  );
}
