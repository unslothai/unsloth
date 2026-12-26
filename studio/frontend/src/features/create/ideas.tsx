// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock04Icon,
  ScanImageIcon,
  TextIndentMoreIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Popover, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import type { LibraryItem } from "@/features/library";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { BulbIcon } from "@/lib/bulb-icon";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { COMPOSER_CHIP, ComposerPopover } from "./composer";
import { PictureGrid, useNearThumbnail } from "./picture-thumbs";
import {
  type IdeaKind,
  PART_GROUPS,
  hasPart,
  takesParts,
  togglePart,
} from "./prompt-parts";
import {
  type PromptSource,
  type PromptWriter,
  listPromptWriters,
  writePrompt,
} from "./prompt-writer-api";
import { pastPromptItems, wallPrompt } from "./wall-items";

const DESCRIBE_IMAGE_SIDE = 1024;

type View = "home" | "picture" | "words" | "again";

interface Written {
  /** Null once an earlier prompt was put back, which nothing has to write. */
  source: PromptSource | null;
  /** What the prompt said before, for Undo. */
  before: string;
  writing: boolean;
}

const canWrite = (writers: readonly PromptWriter[], source: PromptSource) =>
  "picture" in source ? writers.filter(({ sees }) => sees) : writers;

/** Everything Ideas puts into the prompt box, and the way back out of it. */
export function usePromptIdeas({
  kind,
  active,
  generating,
  prompt,
  setPrompt,
}: {
  kind: IdeaKind;
  active: boolean;
  generating: boolean;
  prompt: string;
  setPrompt: (prompt: string) => void;
}) {
  const [view, setView] = useState<View | null>(null);
  const [writers, setWriters] = useState<PromptWriter[] | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [written, setWritten] = useState<Written | null>(null);
  const run = useRef<AbortController | null>(null);
  // Everything put in the box here: streamed text can render after more has been sent.
  const mine = useRef(new Set([prompt]));

  const open = active && view !== null;
  useEffect(() => {
    if (!open) return;
    const request = new AbortController();
    void listPromptWriters(request.signal).then((found) => {
      if (!request.signal.aborted) setWriters(found);
    });
    return () => request.abort();
  }, [open]);
  useEffect(() => () => run.current?.abort(), []);
  // Typing, clearing or reusing another prompt ends the writing instead of being written over.
  useEffect(() => {
    if (mine.current.has(prompt)) return;
    mine.current = new Set([prompt]);
    run.current?.abort();
    setWritten(null);
  }, [prompt]);
  // Once used, it is the prompt like any other.
  useEffect(() => {
    if (generating) setWritten(null);
  }, [generating]);
  const put = (text: string) => {
    mine.current.add(text);
    setPrompt(text);
  };
  const choose = (from: readonly PromptWriter[], source: PromptSource) => {
    const able = canWrite(from, source);
    return able.find(({ id }) => id === picked) ?? able[0];
  };

  const write = async (source: PromptSource, before = prompt) => {
    run.current?.abort();
    const request = new AbortController();
    run.current = request;
    mine.current = new Set([prompt]);
    // A dropped picture gets here without the list having been opened.
    const found = writers ?? (await listPromptWriters(request.signal));
    if (request.signal.aborted) return;
    setWriters(found);
    const writer = choose(found, source);
    if (!writer) {
      setView("picture" in source ? "picture" : "words");
      return;
    }
    setView(null);
    setWritten({ source, before, writing: true });
    try {
      const ready =
        "picture" in source
          ? {
              picture: await fitImageDataUrl(
                source.picture,
                DESCRIBE_IMAGE_SIDE,
              ),
            }
          : source;
      put(
        await writePrompt(
          writer.id,
          ready,
          kind === "video" ? "video" : "image",
          request.signal,
          put,
        ),
      );
      setWritten({ source, before, writing: false });
    } catch (error) {
      if (request.signal.aborted) return;
      put(before);
      setWritten(null);
      toast.error("Could not write the prompt", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
  };
  const reuse = (text: string) => {
    mine.current = new Set([prompt]);
    put(text);
    setWritten(
      prompt.trim() && prompt !== text
        ? { source: null, before: prompt, writing: false }
        : null,
    );
    setView(null);
  };
  const undo = () => {
    run.current?.abort();
    if (written) put(written.before);
    setWritten(null);
  };
  const stop = () => {
    if (prompt === written?.before) return undo();
    run.current?.abort();
    setWritten((now) => now && { ...now, writing: false });
  };
  return {
    kind,
    prompt,
    setPrompt,
    view: active ? view : null,
    setView,
    writers,
    choose,
    pickWriter: setPicked,
    written,
    writing: written?.writing ?? false,
    write,
    reuse,
    stop,
    undo,
  };
}

type Ideas = ReturnType<typeof usePromptIdeas>;

function StartCard({
  icon,
  title,
  note,
  disabled,
  alone,
  onClick,
}: {
  icon: IconSvgElement;
  title: string;
  note: string;
  disabled?: boolean;
  /** The only card, lying across the row. */
  alone?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "group/idea flex min-w-0 gap-2.5 rounded-2xl bg-wash-5 p-3 text-left outline-none transition-colors hover:bg-wash-10 focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none max-sm:flex-row max-sm:items-center",
        alone ? "items-center" : "flex-col items-start",
      )}
    >
      <span className="grid size-9 shrink-0 place-items-center rounded-full bg-control-accent/15 text-control-accent transition-transform duration-200 group-hover/idea:scale-105 group-disabled/idea:bg-wash-8 group-disabled/idea:text-muted-foreground motion-reduce:transition-none">
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
      </span>
      <span className="min-w-0">
        <span className="block text-ui-13 font-medium group-disabled/idea:text-muted-foreground">
          {title}
        </span>
        <span className="block text-ui-12 leading-snug text-muted-foreground">
          {note}
        </span>
      </span>
    </button>
  );
}

/** Chips that add words to the prompt under them, and take them out again. */
function PromptParts({ ideas }: { ideas: Ideas }) {
  const { prompt, setPrompt } = ideas;
  return PART_GROUPS[ideas.kind].map((group) => (
    <fieldset key={group.label} className="min-w-0">
      <legend className="mb-2 flex items-center gap-1.5 px-1 text-ui-13 text-muted-foreground">
        <HugeiconsIcon
          icon={group.icon}
          strokeWidth={1.75}
          className="size-3.5"
        />
        {group.label}
      </legend>
      <div className="flex flex-wrap gap-1.5">
        {group.parts.map((part) => (
          <button
            key={part.label}
            type="button"
            aria-pressed={hasPart(prompt, part)}
            onClick={() => setPrompt(togglePart(prompt, part, group))}
            className="h-8 rounded-full bg-wash-5 px-3 text-ui-13 text-foreground/85 outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-pressed:bg-control-accent/15 aria-pressed:text-foreground aria-pressed:ring-1 aria-pressed:ring-inset aria-pressed:ring-control-accent/60"
          >
            {part.label}
          </button>
        ))}
      </div>
    </fieldset>
  ));
}

function WriterSelect({
  ideas,
  source,
}: { ideas: Ideas; source: PromptSource }) {
  const writers = canWrite(ideas.writers ?? [], source);
  const writer = ideas.choose(writers, source);
  if (!writer) return null;
  return (
    <div className="px-1">
      <div className="flex items-center gap-2 text-ui-13 text-muted-foreground">
        <span className="shrink-0">Written by</span>
        <Select value={writer.id} onValueChange={ideas.pickWriter}>
          <SelectTrigger
            aria-label="Model that writes the prompt"
            className="min-w-0 flex-1"
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="create-menu">
            {writers.map((entry) => (
              <SelectItem key={entry.id} value={entry.id}>
                {`${entry.name} (${entry.provider ?? "this computer"})`}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {writer.provider && (
        <p className="pt-2 text-ui-12 text-muted-foreground">
          {"picture" in source ? "The picture is" : "Your words are"} sent to{" "}
          {writer.provider}.
        </p>
      )}
    </div>
  );
}

function NoWriter({ ideas, sees }: { ideas: Ideas; sees: boolean }) {
  const navigate = useNavigate();
  return (
    <>
      <p className="px-1 text-ui-13 text-muted-foreground">
        {sees
          ? "This needs a chat model that can see pictures."
          : "This needs a chat model."}{" "}
        Load one in Chat, or connect a provider such as OpenAI, Anthropic or
        Google Gemini.
      </p>
      <div className="flex gap-2">
        <Button
          type="button"
          variant="secondary"
          className="flex-1 rounded-full"
          onClick={() => {
            ideas.setView(null);
            void navigate({ to: "/chat" });
          }}
        >
          Open Chat
        </Button>
        <Button
          type="button"
          variant="secondary"
          className="flex-1 rounded-full"
          onClick={() => {
            ideas.setView(null);
            useSettingsDialogStore.getState().openDialog("connections");
          }}
        >
          Connect a provider
        </Button>
      </div>
    </>
  );
}

function PastPrompt({
  item,
  onPick,
}: { item: LibraryItem; onPick: (prompt: string) => void }) {
  const { ref, url } = useNearThumbnail<HTMLButtonElement>(item);
  const prompt = wallPrompt(item).trim();
  return (
    <button
      ref={ref}
      type="button"
      title={prompt}
      onClick={() => onPick(prompt)}
      className="flex w-full items-center gap-3 rounded-xl p-1.5 text-left outline-none transition-colors hover:bg-wash-8 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
    >
      <span className="size-11 shrink-0 overflow-hidden rounded-lg bg-muted">
        {url && (
          <img
            src={url}
            alt=""
            draggable={false}
            className="size-full object-cover"
          />
        )}
      </span>
      <span className="line-clamp-2 min-w-0 text-ui-13 leading-snug">
        {prompt}
      </span>
    </button>
  );
}

const PAGE = 20;

function PastPrompts({
  items,
  onPick,
}: { items: readonly LibraryItem[]; onPick: (prompt: string) => void }) {
  const [shown, setShown] = useState(PAGE);
  return (
    <div
      className="hover-scrollbar -mx-1.5 max-h-80 overflow-y-auto"
      onScroll={({ currentTarget: el }) =>
        el.scrollHeight - el.scrollTop - el.clientHeight < 200 &&
        shown < items.length &&
        setShown(shown + PAGE)
      }
    >
      {items.slice(0, shown).map((item) => (
        <PastPrompt key={item.id} item={item} onPick={onPick} />
      ))}
    </div>
  );
}

const TITLES: Record<View, string> = {
  home: "Ideas",
  picture: "From a picture",
  words: "Add detail",
  again: "Use again",
};

export function IdeasButton({
  ideas,
  onFile,
  onItem,
}: {
  ideas: Ideas;
  /** Off where a picture has nothing to say, as for a change to one. */
  onFile?: (file: File) => void;
  onItem?: (item: LibraryItem) => void;
}) {
  const button = useRef<HTMLButtonElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const items = useLibraryStore((s) => s.items);
  const { view, setView, writers, prompt, kind } = ideas;
  const past = useMemo(
    () =>
      view === null
        ? []
        : pastPromptItems(items, kind === "video" ? "video" : "image").filter(
            (item) =>
              kind === "video" ||
              Boolean(item.media?.edited) === (kind === "edit"),
          ),
    [view, items, kind],
  );
  // The card just clicked is gone, and focus with it.
  useEffect(() => {
    if (view !== null && view !== "home") back.current?.focus();
  }, [view]);

  const typed = prompt.trim() !== "" && takesParts(prompt);
  const words: PromptSource = { words: prompt.trim() };
  const able = (source: PromptSource) =>
    writers !== null && ideas.choose(writers, source) !== undefined;
  const parts = takesParts(prompt);

  const views: Record<View, () => ReactNode> = {
    home: () => (
      <>
        <div
          className={cn(
            "grid gap-2",
            onFile ? "grid-cols-3 max-sm:grid-cols-1" : "grid-cols-1",
          )}
        >
          {onFile && (
            <>
              <StartCard
                icon={ScanImageIcon}
                title="From a picture"
                note="Get a prompt that recreates it"
                onClick={() => setView("picture")}
              />
              <StartCard
                icon={TextIndentMoreIcon}
                title="Add detail"
                note={
                  typed ? "Fill out what you wrote" : "Type a few words first"
                }
                disabled={!typed || writers === null}
                onClick={() =>
                  able(words)
                    ? void ideas.write(words, prompt)
                    : setView("words")
                }
              />
            </>
          )}
          <StartCard
            icon={Clock04Icon}
            title="Use again"
            note={
              past.length > 0
                ? "Bring back an earlier prompt"
                : "Your prompts collect here"
            }
            alone={!onFile}
            disabled={past.length === 0}
            onClick={() => setView("again")}
          />
        </div>
        {parts && <PromptParts ideas={ideas} />}
        {onFile && typed && <WriterSelect ideas={ideas} source={words} />}
      </>
    ),
    picture: () =>
      writers === null ? (
        <Spinner className="mx-auto my-6 size-5" />
      ) : able({ picture: "" }) ? (
        <>
          <PictureGrid
            active={view === "picture"}
            kind="image"
            onFile={onFile}
            onPick={(item) => onItem?.(item)}
          />
          <WriterSelect ideas={ideas} source={{ picture: "" }} />
        </>
      ) : (
        <NoWriter ideas={ideas} sees={true} />
      ),
    words: () => <NoWriter ideas={ideas} sees={false} />,
    again: () => <PastPrompts items={past} onPick={ideas.reuse} />,
  };

  return (
    <Popover
      open={view !== null}
      onOpenChange={(open) => setView(open ? "home" : null)}
    >
      <PopoverTrigger asChild={true}>
        <Button
          ref={button}
          type="button"
          variant="ghost"
          disabled={ideas.writing}
          className={COMPOSER_CHIP}
        >
          <BulbIcon className="size-4" />
          Ideas
        </Button>
      </PopoverTrigger>
      <ComposerPopover
        button={button}
        aria-label={TITLES[view ?? "home"]}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          focusPrompt(button.current);
        }}
        className="hover-scrollbar max-h-(--radix-popover-content-available-height) w-120 overflow-y-auto outline-none"
      >
        <div className="-mb-1 flex items-center gap-1.5 px-1">
          {view !== "home" && (
            <button
              ref={back}
              type="button"
              aria-label="Back to Ideas"
              onClick={() => setView("home")}
              className="-my-1 -ml-1.5 grid size-8 shrink-0 place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon
                icon={ChevronLeftStandardIcon}
                className="size-4"
              />
            </button>
          )}
          <p className="text-ui-14 font-medium">{TITLES[view ?? "home"]}</p>
        </div>
        <div key={view} className="create-rise flex min-w-0 flex-col gap-4">
          {views[view ?? "home"]()}
        </div>
      </ComposerPopover>
    </Popover>
  );
}

const LINE_BUTTON = "h-8 rounded-full px-3 text-ui-13 font-medium";

const focusPrompt = (from: HTMLElement | null) =>
  from?.closest("form")?.querySelector("textarea")?.focus();

/** Over the prompt while it is written, then until it is undone, typed into or used. */
export function IdeasLine({ ideas }: { ideas: Ideas }) {
  const { written } = ideas;
  if (!written) return null;
  const { source, writing, before } = written;
  const picture = source && "picture" in source ? source.picture : null;
  return (
    <div
      data-testid="prompt-ideas-line"
      className="create-rise flex min-w-0 items-center gap-2 p-1 text-ui-13"
    >
      {picture ? (
        <img
          src={picture}
          alt=""
          className="size-9 shrink-0 rounded-[10px] object-cover"
        />
      ) : (
        <span className="ml-1.5 grid size-8 shrink-0 place-items-center rounded-full bg-control-accent/15 text-control-accent">
          <HugeiconsIcon
            icon={source ? TextIndentMoreIcon : Clock04Icon}
            strokeWidth={1.75}
            className="size-4"
          />
        </span>
      )}
      <output
        aria-live="polite"
        className="flex min-w-0 flex-1 items-center gap-2 text-muted-foreground"
      >
        {writing && <Spinner className="size-3.5 shrink-0" />}
        <span className="truncate">
          {picture
            ? writing
              ? "Writing a prompt from this picture…"
              : "Written from this picture"
            : source
              ? writing
                ? "Adding detail…"
                : "Detail added"
              : "Earlier prompt brought back"}
        </span>
      </output>
      {writing ? (
        <Button
          type="button"
          variant="ghost"
          className={LINE_BUTTON}
          onClick={(event) => {
            focusPrompt(event.currentTarget);
            ideas.stop();
          }}
        >
          Stop
        </Button>
      ) : (
        <>
          {source && (
            <Button
              type="button"
              variant="ghost"
              className={LINE_BUTTON}
              onClick={() => void ideas.write(source, before)}
            >
              {picture ? "Rewrite" : "Try again"}
            </Button>
          )}
          <Button
            type="button"
            variant="ghost"
            className={LINE_BUTTON}
            onClick={(event) => {
              focusPrompt(event.currentTarget);
              ideas.undo();
            }}
          >
            Undo
          </Button>
        </>
      )}
    </div>
  );
}
