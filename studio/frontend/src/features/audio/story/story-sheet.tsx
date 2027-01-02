// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent,
  type MouseEvent,
  memo,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { colourAt } from "../simple/look";
import { PICK, PopupList, popupKeys } from "../simple/popup-list";
import { StoryPane } from "./story-hear";
import { NARRATOR, type Story, type StoryCharacter, type StoryParagraph } from "./story-text";
import { type Saying, type WordSense, wordPieces } from "./story-words";

const SHOWN = 120;
const MORE = 240;

export interface PickedWord {
  word: string;
  speaker: string;
}

export function StorySheet({
  story,
  colours,
  sense,
  sayings,
  word,
  locked,
  now,
  failed,
  out,
  onWord,
  onChoose,
}: {
  story: Story;
  colours: ReadonlyMap<string, number>;
  sense: WordSense;
  sayings: readonly Saying[];
  word: string | null;
  locked: boolean;
  now: readonly string[];
  failed: ReadonlySet<string>;
  out: ReadonlySet<number>;
  onWord: (word: PickedWord) => void;
  onChoose: (key: string, name: string) => void;
}) {
  const all = useMemo(
    () => story.chapters.flatMap(({ paragraphs }, chapter) => paragraphs.map((paragraph) => ({ paragraph, chapter }))),
    [story],
  );
  const [shown, setShown] = useState(SHOWN);
  const at = now.length > 0 ? all.findIndex(({ paragraph }) => now[0].startsWith(`${paragraph.id}:`)) : -1;
  const count = Math.max(shown, at + SHOWN);
  const end = useRef<HTMLDivElement>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the mark is there only while more is to come
  useEffect(() => {
    const mark = end.current;
    if (!mark) return;
    const watch = new IntersectionObserver(([entry]) => entry.isIntersecting && setShown((n) => n + MORE), {
      rootMargin: "800px",
    });
    watch.observe(mark);
    return () => watch.disconnect();
  }, [count < all.length]);

  const sheet = useRef<HTMLDivElement>(null);
  const [changing, setChanging] = useState<{ key: string; speaker: string } | null>(null);
  const anchor = useRef<HTMLElement | null>(null);
  const act = (target: HTMLElement) => {
    if (locked) return false;
    const odd = target.closest<HTMLElement>("[data-word]");
    if (odd) {
      onWord({ word: odd.dataset.word ?? "", speaker: odd.dataset.by ?? NARRATOR });
      return true;
    }
    const said = target.closest<HTMLElement>("[data-key]");
    if (!said) return false;
    anchor.current = said;
    setChanging({ key: said.dataset.key ?? "", speaker: said.dataset.by ?? NARRATOR });
    return true;
  };
  const click = (event: MouseEvent) => {
    if (!window.getSelection()?.isCollapsed) return;
    act(event.target as HTMLElement);
  };
  const press = (event: KeyboardEvent) => {
    const target = event.target as HTMLElement;
    if (!target.matches("[data-stop]")) return;
    if (event.key === "Enter" || event.key === " ") {
      if (act(target)) event.preventDefault();
      return;
    }
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const stops = [...(sheet.current?.querySelectorAll<HTMLElement>("[data-stop]") ?? [])];
    stops[stops.indexOf(target) + step]?.focus();
  };
  const stopAt = useMemo(() => {
    for (const { paragraph } of all.slice(0, SHOWN))
      for (const { id, said, text, speaker } of paragraph.spans)
        if (speaker !== null && (said || wordPieces(text, sense, sayings).some(({ odd, known }) => odd || known))) return id;
    return null;
  }, [all, sense, sayings]);

  return (
    <>
      <div
        ref={sheet}
        onClick={click}
        onKeyDown={press}
        className="grid gap-[0.95em] text-[clamp(1.1rem,1.55vw,1.42rem)] font-heading font-medium leading-[1.6] tracking-[-0.008em]"
      >
        {all.slice(0, count).map(({ paragraph, chapter }, i) => (
          <Paragraph
            key={paragraph.id}
            paragraph={paragraph}
            first={i === 0}
            colours={colours}
            sense={sense}
            sayings={sayings}
            word={word}
            locked={locked}
            stop={stopAt?.startsWith(`${paragraph.id}:`) ? stopAt : null}
            now={i === at ? now.join() : ""}
            bad={
              failed.size > 0
                ? paragraph.spans
                    .filter(({ id }) => failed.has(id))
                    .map(({ id }) => id)
                    .join()
                : ""
            }
            ahead={at >= 0 && i > at}
            out={out.has(chapter)}
          />
        ))}
        {count < all.length && <div ref={end} aria-hidden="true" className="h-10" />}
      </div>
      <SpeakerMenu
        open={changing !== null}
        anchor={anchor}
        cast={story.cast}
        colours={colours}
        speaker={changing?.speaker ?? NARRATOR}
        onClose={() => setChanging(null)}
        onChoose={(name) => {
          if (changing) onChoose(changing.key, name);
          setChanging(null);
        }}
      />
    </>
  );
}

const Paragraph = memo(function Paragraph({
  paragraph,
  first,
  colours,
  sense,
  sayings,
  word,
  locked,
  stop,
  now,
  bad,
  ahead,
  out,
}: {
  paragraph: StoryParagraph;
  first: boolean;
  colours: ReadonlyMap<string, number>;
  sense: WordSense;
  sayings: readonly Saying[];
  word: string | null;
  locked: boolean;
  stop: string | null;
  now: string;
  bad: string;
  ahead: boolean;
  out: boolean;
}) {
  const box = useRef<HTMLElement>(null);
  const making = now !== "";
  useEffect(() => {
    if (!making) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.current?.scrollIntoView({ block: "nearest", behavior: still ? "auto" : "smooth" });
  }, [making]);
  const heading = paragraph.kind === "heading";
  const Tag = heading ? "h3" : "p";
  if (paragraph.kind === "break") return <hr className="mx-auto my-2 w-16 border-t-2 border-current opacity-25" />;
  return (
    <Tag
      ref={box as never}
      dir="auto"
      data-ahead={ahead || undefined}
      data-out={out || undefined}
      className={cn(
        "story-para scroll-my-10 text-pretty [overflow-wrap:anywhere]",
        paragraph.kind === "heading" &&
          (first
            ? "font-heading text-[1.5em] font-semibold !leading-[1.15] tracking-[-0.025em]"
            : "mt-[0.6em] font-heading text-[1.2em] font-semibold !leading-[1.2] tracking-[-0.02em]"),
      )}
    >
      {paragraph.spans.map((span) => {
        if (span.speaker === null)
          return (
            <span key={span.id} className="font-heading text-[0.82em] font-semibold opacity-60">
              {span.text}
            </span>
          );
        const speaker = span.speaker;
        const making = now.split(",").includes(span.id);
        const failed = bad.split(",").includes(span.id);
        const pieces = heading ? [{ text: span.text, odd: false, known: false }] : wordPieces(span.text, sense, sayings);
        const acts = (piece: (typeof pieces)[number]) => !locked && !heading && (span.said || piece.odd || piece.known);
        const first = pieces.findIndex(acts);
        const words = pieces.map((piece, i) =>
          !locked && (piece.odd || piece.known) ? (
            // A button cannot break across lines.
            <span
              key={i}
              role="button"
              tabIndex={span.id === stop && i === first ? 0 : -1}
              data-stop=""
              data-word={piece.text}
              data-by={speaker}
              data-on={word === piece.text ? "" : undefined}
              aria-label={`${piece.text}: change how it is said`}
              className={cn("story-odd outline-none", /^\d/.test(piece.text) && "whitespace-nowrap")}
            >
              {piece.text}
            </span>
          ) : span.said && !locked ? (
            <span
              key={i}
              role="button"
              tabIndex={span.id === stop && i === first ? 0 : -1}
              data-stop=""
              title="Change who says this"
              className="outline-none"
            >
              {piece.text}
            </span>
          ) : (
            piece.text
          ),
        );
        if (!span.said)
          return (
            <span key={span.id} className={cn(heading && "font-semibold", making && "story-now", failed && "story-bad")}>
              {words}
            </span>
          );
        return (
          <span
            key={span.id}
            data-key={span.key}
            data-by={speaker}
            data-plain={speaker === NARRATOR ? "" : undefined}
            className={cn("story-said", making && "story-now", failed && "story-bad", locked && "!cursor-default")}
            style={speaker === NARRATOR ? undefined : ({ "--tint": colourAt(colours.get(speaker) ?? 0) } as CSSProperties)}
          >
            {words}
          </span>
        );
      })}
    </Tag>
  );
});

export function SpeakerMenu({
  open,
  anchor,
  cast,
  colours,
  speaker,
  onClose,
  onChoose,
}: {
  open: boolean;
  anchor: { current: HTMLElement | null };
  cast: readonly StoryCharacter[];
  colours: ReadonlyMap<string, number>;
  speaker: string;
  onClose: () => void;
  onChoose: (name: string) => void;
}) {
  const pane = useContext(StoryPane);
  const everyone = [...cast.filter(({ id }) => id !== NARRATOR), { id: NARRATOR, name: "Narrator" }];
  return (
    <Popover open={open} onOpenChange={(next) => !next && onClose()}>
      <PopoverAnchor virtualRef={anchor as { current: HTMLElement }} />
      <PopoverContent
        container={pane}
        collisionPadding={12}
        onKeyDown={popupKeys}
        align="start"
        sideOffset={8}
        aria-label="Who says this"
        className="create-menu w-60 gap-0 overflow-hidden! p-2.5!"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          anchor.current?.querySelector<HTMLElement>("[data-stop]")?.focus();
        }}
      >
        <p className="px-3 pb-1.5 pt-1 text-ui-12p5 text-muted-foreground">Who says this?</p>
        <PopupList between={false} role="list" aria-label="People" className="max-h-64">
          {everyone.map((one) => (
            <div role="listitem" key={one.id}>
              <button
                type="button"
                {...PICK}
                aria-pressed={one.id === speaker}
                onClick={() => onChoose(one.name)}
                className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 py-2 text-left text-ui-14 font-medium outline-none hover:bg-wash-6 focus-visible:ring-2 focus-visible:ring-ring aria-pressed:bg-wash-6"
              >
                <span
                  aria-hidden="true"
                  className="size-3 shrink-0 rounded-full"
                  style={{ background: colourAt(colours.get(one.id) ?? 0) }}
                />
                <span className="line-clamp-2 [overflow-wrap:anywhere]">{one.name}</span>
              </button>
            </div>
          ))}
        </PopupList>
        <SomebodyElse onChoose={onChoose} />
      </PopoverContent>
    </Popover>
  );
}

function SomebodyElse({ onChoose }: { onChoose: (name: string) => void }) {
  const [name, setName] = useState("");
  const add = (event: FormEvent) => {
    event.preventDefault();
    event.stopPropagation();
    const who = name.trim();
    if (who) onChoose(who.charAt(0).toUpperCase() + who.slice(1));
  };
  return (
    <form onSubmit={add} className="mt-1 flex items-center gap-1 border-t border-border/60 pt-1.5">
      <input
        value={name}
        maxLength={40}
        onChange={(event) => setName(event.target.value)}
        placeholder="Somebody else"
        aria-label="Somebody else's name"
        className="h-9 min-w-0 flex-1 rounded-xl bg-transparent px-3 text-ui-14 outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring"
      />
      <button
        type="submit"
        disabled={!name.trim()}
        className="h-8 cursor-pointer rounded-full bg-foreground px-3 text-ui-13 font-semibold text-background outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-30"
      >
        Add
      </button>
    </form>
  );
}
