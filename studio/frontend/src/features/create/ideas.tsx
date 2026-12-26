// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock04Icon,
  DiceFaces05Icon,
  ScanImageIcon,
  TextIndentMoreIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";

import { SegmentedControl } from "@/components/segmented-control";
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
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";

import { COMPOSER_CHIP, ComposerPopover } from "./composer";
import tiles from "./idea-tiles.webp";
import { PictureGrid, useNearThumbnail } from "./picture-thumbs";
import {
  type IdeaKind,
  PART_GROUPS,
  type PromptPart,
  hasPart,
  shuffleParts,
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
  onClick,
}: {
  icon: IconSvgElement;
  title: string;
  note: string;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className="group/idea flex min-w-0 items-center gap-2.5 rounded-2xl bg-wash-5 px-3 py-2.5 text-left max-sm:flex-col max-sm:items-start max-sm:gap-1.5 outline-none transition-colors hover:bg-wash-10 focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none"
    >
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        className="size-5 shrink-0 text-control-accent group-disabled/idea:text-muted-foreground/60"
      />
      <span className="min-w-0 max-w-full">
        <span className="block truncate text-ui-13 font-medium max-sm:text-ui-12 group-disabled/idea:text-muted-foreground">
          {title}
        </span>
        <span className="block truncate text-ui-12 text-muted-foreground max-sm:hidden">
          {note}
        </span>
      </span>
    </button>
  );
}

// The picture every tile is cut from, in cells.
const SHEET = { columns: 8, rows: 4 };

function PartTile({
  part,
  on,
  onClick,
}: { part: PromptPart; on: boolean; onClick: () => void }) {
  const [column, row] = part.tile;
  return (
    <button
      type="button"
      aria-pressed={on}
      title={part.words}
      onClick={onClick}
      className="group/part min-w-0 rounded-2xl text-center outline-none"
    >
      <span
        className={cn(
          "relative block aspect-[4/3] overflow-hidden rounded-2xl bg-muted transition-shadow group-focus-visible/part:ring-2 group-focus-visible/part:ring-ring",
          on &&
            "ring-2 ring-control-accent ring-offset-2 ring-offset-popover group-focus-visible/part:ring-control-accent",
        )}
      >
        <span
          data-move={part.move}
          className="idea-tile absolute inset-0 transition-transform duration-300 ease-out group-hover/part:scale-105 motion-reduce:transition-none"
          style={{
            backgroundImage: `url(${tiles})`,
            backgroundSize: `${SHEET.columns * 100}% ${SHEET.rows * 100}%`,
            backgroundPosition: `${(column / (SHEET.columns - 1)) * 100}% ${(row / (SHEET.rows - 1)) * 100}%`,
            filter: part.tint,
          }}
        />
        {part.icon && (
          <span className="absolute inset-0 grid place-items-center">
            <span className="grid size-8 place-items-center rounded-full bg-black/45 text-white backdrop-blur-sm">
              <HugeiconsIcon
                icon={part.icon}
                strokeWidth={1.75}
                className="size-4"
              />
            </span>
          </span>
        )}
        {on && (
          <span className="create-pop absolute right-1.5 top-1.5 grid size-5 place-items-center rounded-full bg-control-accent text-control-accent-foreground">
            <HugeiconsIcon
              icon={Tick02Icon}
              strokeWidth={2.5}
              className="size-3"
            />
          </span>
        )}
      </span>
      <span
        className={cn(
          "block truncate pt-1.5 text-ui-12 transition-colors group-hover/part:text-foreground",
          on ? "font-medium text-foreground" : "text-muted-foreground",
        )}
      >
        {part.label}
      </span>
    </button>
  );
}

/** Pictures that add words to the prompt under them, and take them out again. */
function PromptParts({ ideas }: { ideas: Ideas }) {
  const { prompt, setPrompt } = ideas;
  const groups = PART_GROUPS[ideas.kind];
  const [shown, setShown] = useState(groups[0].label);
  const group = groups.find(({ label }) => label === shown) ?? groups[0];
  const tabs = groups.map(({ label, parts }) => ({
    value: label,
    label: (
      <span className="flex items-center gap-1.5">
        {label}
        {parts.some((part) => hasPart(prompt, part)) && (
          <span className="size-1.5 rounded-full bg-control-accent" />
        )}
      </span>
    ),
  }));
  return (
    <div className="grid min-w-0 gap-3">
      <div className="flex min-h-8 items-center justify-between gap-2">
        {tabs.length > 1 ? (
          <SegmentedControl
            ariaLabel="What to add"
            value={group.label}
            options={tabs as [(typeof tabs)[number], (typeof tabs)[number]]}
            onValueChange={setShown}
          />
        ) : (
          <p className="px-1 text-ui-13 text-muted-foreground">{group.label}</p>
        )}
        {!group.many && (
          <Button
            type="button"
            variant="ghost"
            className="h-8 gap-1.5 rounded-full px-3 text-ui-13 font-medium text-muted-foreground hover:text-foreground"
            title="Pick one of each"
            onClick={() => setPrompt(shuffleParts(prompt, groups))}
          >
            <HugeiconsIcon
              icon={DiceFaces05Icon}
              strokeWidth={1.75}
              className="size-4"
            />
            Surprise me
          </Button>
        )}
      </div>
      <div className="grid grid-cols-4 gap-x-2 gap-y-2.5">
        {group.parts.map((part) => (
          <PartTile
            key={part.label}
            part={part}
            on={hasPart(prompt, part)}
            onClick={() => setPrompt(togglePart(prompt, part, group))}
          />
        ))}
      </div>
    </div>
  );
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
        <div className={cn("grid gap-2", onFile && "grid-cols-3")}>
          {onFile && (
            <>
              <StartCard
                icon={ScanImageIcon}
                title="From a picture"
                note="Recreate its look"
                onClick={() => setView("picture")}
              />
              <StartCard
                icon={TextIndentMoreIcon}
                title="Add detail"
                note={typed ? "Fill it out" : "Type a bit first"}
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
            note={past.length > 0 ? "Earlier prompts" : "None yet"}
            disabled={past.length === 0}
            onClick={() => setView("again")}
          />
        </div>
        {parts && <PromptParts ideas={ideas} />}
        {/* Nothing to say while one model on this computer does it. */}
        {onFile &&
          typed &&
          (writers ?? []).some(({ provider }) => provider !== null) && (
            <WriterSelect ideas={ideas} source={words} />
          )}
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
