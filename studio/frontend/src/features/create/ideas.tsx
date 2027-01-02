// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock04Icon,
  DiceFaces05Icon,
  Edit03Icon,
  ScanImageIcon,
  Search01Icon,
  TextIndentMoreIcon,
  ImageIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactNode,
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { insertSavedPromptAtCaret } from "@/features/chat";
import type { PromptEntry, PromptKind } from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { fullPrompt } from "@/features/library/api";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { BulbIcon } from "@/lib/bulb-icon";
import { BookmarkIcon } from "@/lib/hugeicons-derived";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";

import { COMPOSER_CHIP, ComposerPopover, promptBox } from "./composer";
import tiles from "./idea-tiles.webp";
import { PictureGrid, useNearThumbnail } from "./picture-thumbs";
import {
  CHANGES,
  type IdeaKind,
  PART_GROUPS,
  type PartGroup,
  type PromptPart,
  hasPart,
  madeUp,
  shuffleParts,
  surprise,
  takesParts,
  togglePart,
} from "./prompt-parts";
import {
  type PromptSource,
  type PromptWriter,
  listPromptWriters,
  writePrompt,
} from "./prompt-writer-api";
import { SavePromptButton } from "./save-prompt";
import { nameFor, pictureOf, savedFor } from "./saved-prompt-list";
import { useSavedPrompt, useSavedPrompts } from "./saved-prompts";
import { pastPromptItems, wallPrompt } from "./wall-items";

const DESCRIBE_IMAGE_SIDE = 1024;

type View = "home" | "picture" | "words" | "again" | "saved";

interface Written {
  source: PromptSource | null;
  saved?: boolean;
  note?: string;
  before: string;
  writing: boolean;
}

const canWrite = (writers: readonly PromptWriter[], source: PromptSource) =>
  "picture" in source ? writers.filter(({ sees }) => sees) : writers;

export function usePromptIdeas({
  kind,
  active,
  generating,
  tool = kind,
  subject = false,
  prompt,
  setPrompt,
}: {
  kind: IdeaKind | "audio" | "music";
  active: boolean;
  generating: boolean;
  tool?: string;
  subject?: boolean;
  prompt: string;
  setPrompt: (prompt: string) => void;
}) {
  const [view, setView] = useState<View | null>(null);
  const [writers, setWriters] = useState<PromptWriter[] | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [written, setWritten] = useState<Written | null>(null);
  const [offered, setOffered] = useState<string | null>(null);
  const run = useRef<AbortController | null>(null);
  const mine = useRef(new Set([prompt]));

  const open = active && view !== null;
  const sound = kind === "audio" || kind === "music";
  useEffect(() => {
    if (!open || sound) return;
    const request = new AbortController();
    void listPromptWriters(request.signal).then((found) => {
      if (!request.signal.aborted) setWriters(found);
    });
    return () => request.abort();
  }, [open, sound]);
  useEffect(() => () => run.current?.abort(), []);
  useEffect(() => {
    if (view !== "picture") setOffered(null);
  }, [view]);
  const leave = useRef<(() => void) | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only the tool; the prompt is the new tool's by then
  useEffect(() => {
    mine.current = new Set([prompt]);
    setWritten(null);
    return () => leave.current?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tool]);
  useEffect(() => {
    if (mine.current.has(prompt)) return;
    mine.current = new Set([prompt]);
    run.current?.abort();
    setWritten(null);
  }, [prompt]);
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
    leave.current = () => request.abort();
    mine.current = new Set([prompt]);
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
    leave.current = () => {
      request.abort();
      setPrompt(before);
    };
    try {
      const ready =
        "picture" in source
          ? {
              picture: await fitImageDataUrl(
                source.picture,
                DESCRIBE_IMAGE_SIDE,
                true,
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
    } finally {
      if (run.current === request) leave.current = null;
    }
  };
  const offer = async (picture: string) => {
    const found = writers ?? (await listPromptWriters());
    setWriters(found);
    const writer = choose(found, { picture });
    if (!writer?.provider) return write({ picture });
    setOffered(picture);
    setView("picture");
  };
  const reuse = (text: string, saved = false, note?: string) => {
    // A native Undo back to the draft should clear the Undo offer too.
    mine.current = new Set([text]);
    setPrompt(text);
    setWritten(
      prompt.trim() && prompt !== text
        ? { source: null, saved, note, before: prompt, writing: false }
        : null,
    );
    setView(null);
  };
  const undo = () => {
    run.current?.abort();
    leave.current = null;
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
    subject,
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
    offered,
    offer,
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
      className="group/idea flex min-w-0 items-center gap-2.5 rounded-md bg-wash-5 px-3 py-2.5 text-left outline-none transition-colors hover:bg-wash-10 focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none"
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

const SHEET = { columns: 8, rows: 4 };

function PartTile({
  part,
  on,
  title,
  onClick,
}: { part: PromptPart; on: boolean; title?: string; onClick: () => void }) {
  const [column, row] = part.tile;
  return (
    <button
      type="button"
      aria-pressed={on}
      aria-description={part.words}
      title={title}
      onClick={onClick}
      className="group/part min-w-0 rounded-md text-center outline-none"
    >
      <span
        className={cn(
          "relative block aspect-[4/3] overflow-hidden rounded-md bg-muted transition-shadow group-focus-visible/part:ring-2 group-focus-visible/part:ring-ring",
          on &&
            "ring-2 ring-control-accent ring-offset-2 ring-offset-popover group-focus-visible/part:ring-control-accent",
        )}
      >
        <span
          data-move={part.move}
          className="idea-tile absolute -inset-[3%]"
          style={{
            backgroundImage: `url(${tiles})`,
            backgroundSize: `${SHEET.columns * 100}% ${SHEET.rows * 100}%`,
            backgroundPosition: `${(column / (SHEET.columns - 1)) * 100}% ${(row / (SHEET.rows - 1)) * 100}%`,
            filter: part.tint,
          }}
        />
        <span className="absolute inset-0 bg-black opacity-0 transition-opacity group-hover/part:opacity-25" />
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

const HEAD_BUTTON =
  "-my-1.5 h-8 gap-1.5 rounded-full px-3 text-ui-13 font-medium text-muted-foreground hover:text-foreground";

function SurpriseButton({
  ideas: { prompt, setPrompt, subject },
  groups,
}: { ideas: Ideas; groups: readonly PartGroup[] }) {
  const whole = subject && madeUp(prompt, groups);
  return (
    <Button
      type="button"
      variant="ghost"
      className={HEAD_BUTTON}
      title={whole ? "Make up a whole prompt" : "Pick one of each"}
      onClick={() =>
        setPrompt(
          whole ? surprise(prompt, groups) : shuffleParts(prompt, groups),
        )
      }
    >
      <HugeiconsIcon
        icon={DiceFaces05Icon}
        strokeWidth={1.75}
        className="size-4"
      />
      Surprise me
    </Button>
  );
}

const OPENS_EDIT = "Opens Edit";

function PromptParts({
  ideas,
  groups,
  onChange,
}: {
  ideas: Ideas;
  groups: readonly PartGroup[];
  onChange?: (words: string) => void;
}) {
  const { prompt, setPrompt } = ideas;
  const [shown, setShown] = useState(groups[0].label);
  const offered = onChange ? [...groups, CHANGES] : groups;
  const group = offered.find(({ label }) => label === shown) ?? groups[0];
  const leaves = onChange && group === CHANGES;
  const tabs = offered.map(({ label, parts }) => ({
    value: label,
    label: (
      <span
        title={label === CHANGES.label ? OPENS_EDIT : undefined}
        className="flex items-center gap-1.5"
      >
        {label === CHANGES.label && (
          <HugeiconsIcon
            icon={Edit03Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
        )}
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
          <p className="px-1 text-ui-13 text-muted-foreground">
            Common changes
          </p>
        )}
      </div>
      <div className="grid grid-cols-4 gap-x-2 gap-y-2.5">
        {group.parts.map((part) => (
          <PartTile
            key={part.label}
            part={part}
            on={!leaves && hasPart(prompt, part)}
            title={leaves ? OPENS_EDIT : undefined}
            onClick={() =>
              leaves
                ? onChange(part.words)
                : setPrompt(togglePart(prompt, part, group))
            }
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

function PromptPicture({ item }: { item: LibraryItem }) {
  const { ref, url } = useNearThumbnail<HTMLSpanElement>(item);
  return (
    <span
      ref={ref}
      className="size-11 shrink-0 overflow-hidden rounded-sm bg-muted"
    >
      {url && (
        <img
          src={url}
          alt=""
          draggable={false}
          className="size-full object-cover"
        />
      )}
    </span>
  );
}

function PromptRow({
  text,
  name,
  item,
  past,
  savedEntry,
  kind,
  onPick,
}: {
  text: string;
  name?: string;
  item?: LibraryItem;
  past?: boolean;
  savedEntry?: PromptEntry;
  kind: PromptKind;
  onPick: (text: string) => void;
}) {
  const picture =
    item && !item.id.startsWith("audio:") ? (
      <PromptPicture item={item} />
    ) : kind === "image" || kind === "video" ? (
      <span className="grid size-11 shrink-0 place-items-center rounded-sm bg-wash-5 text-muted-foreground">
        <HugeiconsIcon
          icon={BookmarkIcon}
          strokeWidth={1.75}
          className="size-4"
        />
      </span>
    ) : null;
  return (
    <div className="flex items-center gap-1 rounded-md pr-1.5 transition-colors hover:bg-wash-8">
      <button
        type="button"
        title={text}
        onClick={() => onPick(text)}
        className="flex min-w-0 flex-1 items-center gap-3 rounded-md p-1.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      >
        {picture}
        <span
          className={cn(
            "min-w-0 text-ui-13 leading-snug",
            !picture && "px-1.5 py-1",
          )}
        >
          {name && <span className="block truncate font-medium">{name}</span>}
          <span
            className={cn(
              "text-pretty",
              name ? "line-clamp-1 text-muted-foreground" : "line-clamp-2",
            )}
          >
            {text}
          </span>
        </span>
      </button>
      <SavePromptButton
        text={text}
        kind={kind}
        item={past ? item : undefined}
        savedEntry={savedEntry}
      />
    </div>
  );
}

const PAGE = 20;
const SEARCHABLE = 6;

function PromptSearch({
  value,
  onChange,
}: { value: string; onChange: (value: string) => void }) {
  return (
    <div className="relative">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="-translate-y-1/2 pointer-events-none absolute top-1/2 left-3.5 size-4 text-muted-foreground"
      />
      <Input
        type="search"
        aria-label="Search prompts"
        placeholder="Search prompts"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="rounded-full pl-10"
      />
    </div>
  );
}

function PromptScroll({
  onEnd,
  children,
}: { onEnd?: () => void; children: ReactNode }) {
  return (
    <div
      className="hover-scrollbar -mx-1.5 max-h-80 overflow-y-auto"
      onScroll={({ currentTarget: el }) =>
        el.scrollHeight - el.scrollTop - el.clientHeight < 200 && onEnd?.()
      }
    >
      {children}
    </div>
  );
}

const NONE = (
  <p className="px-1 py-6 text-center text-ui-13 text-muted-foreground">
    No prompts match.
  </p>
);

function PastPrompts({
  items,
  kind,
  onPick,
}: {
  items: readonly LibraryItem[];
  kind: PromptKind;
  onPick: (item: LibraryItem) => void;
}) {
  const [shown, setShown] = useState(PAGE);
  const [query, setQuery] = useState("");
  const found = useMemo(() => {
    const terms = searchTerms(query);
    return items.filter((item) => matchesSearch(terms, wallPrompt(item)));
  }, [items, query]);
  return (
    <>
      {items.length > SEARCHABLE && (
        <PromptSearch value={query} onChange={setQuery} />
      )}
      {found.length === 0 && NONE}
      <PromptScroll
        onEnd={() => shown < found.length && setShown(shown + PAGE)}
      >
        {found.slice(0, shown).map((item) => (
          <PromptRow
            key={item.id}
            text={wallPrompt(item).trim()}
            past
            item={item}
            kind={kind}
            onPick={() => onPick(item)}
          />
        ))}
      </PromptScroll>
    </>
  );
}

function SavedPrompts({
  kind,
  onPick,
  onManage,
}: {
  kind: PromptKind;
  onPick: (prompt: string) => void;
  onManage: () => void;
}) {
  const entries = useSavedPrompts((s) => s.entries);
  const loaded = useSavedPrompts((s) => s.loaded);
  const items = useLibraryStore((s) => s.items);
  const [query, setQuery] = useState("");
  const { own, others } = useMemo(
    () => savedFor(entries, kind, query),
    [entries, kind, query],
  );
  const row = (entry: PromptEntry) => (
    <PromptRow
      key={entry.id}
      savedEntry={entry}
      text={entry.text}
      name={entry.name === nameFor(entry.text) ? undefined : entry.name}
      item={pictureOf(entry, items)}
      kind={entry.kind ?? kind}
      onPick={onPick}
    />
  );
  if (entries.length === 0)
    return loaded ? (
      <p className="px-6 py-6 text-center text-pretty text-ui-13 text-muted-foreground">
        Nothing saved yet. Type a prompt, then pick Save prompt in Ideas.
      </p>
    ) : (
      <Spinner className="mx-auto my-6 size-5" />
    );
  return (
    <>
      {entries.length > SEARCHABLE && (
        <PromptSearch value={query} onChange={setQuery} />
      )}
      {own.length + others.length === 0 && NONE}
      <PromptScroll>
        {own.map(row)}
        {others.length > 0 && (
          <>
            <p className="px-2.5 pt-3 pb-1 text-ui-12 text-muted-foreground first:pt-0">
              From Chat and other pages
            </p>
            {others.map(row)}
          </>
        )}
      </PromptScroll>
      <Button
        type="button"
        variant="ghost"
        className="-mt-2 h-8 self-start rounded-full px-3 text-ui-13 font-medium text-muted-foreground hover:text-foreground"
        onClick={onManage}
      >
        Edit saved prompts
      </Button>
    </>
  );
}

function SaveThisPrompt({ text, kind }: { text: string; kind: PromptKind }) {
  const { saved, toggle } = useSavedPrompt(text);
  return (
    <Button
      type="button"
      variant="ghost"
      className={HEAD_BUTTON}
      title={saved ? "Remove from saved prompts" : "Keep it under Saved"}
      aria-pressed={saved}
      onClick={() => void toggle(kind)}
    >
      <HugeiconsIcon
        icon={BookmarkIcon}
        strokeWidth={1.75}
        className={cn(
          "size-4",
          saved && "text-control-accent [&_path]:fill-current",
        )}
      />
      {saved ? "Prompt saved" : "Save prompt"}
    </Button>
  );
}

const PromptManager = lazy(() =>
  import("@/features/chat/prompt-storage/prompt-storage-dialog").then(
    ({ PromptStorageDialog }) => ({ default: PromptStorageDialog }),
  ),
);

const TITLES: Record<View, string> = {
  home: "Ideas",
  picture: "From a picture",
  words: "Add detail",
  again: "Use again",
  saved: "Saved",
};

export function IdeasButton({
  ideas,
  onFile,
  onItem,
  again,
  onChange,
}: {
  ideas: Ideas;
  onChange?: (words: string) => void;
  onFile?: (file: File) => void;
  onItem?: (item: LibraryItem) => void;
  again?: false | ((item: LibraryItem) => boolean);
}) {
  const button = useRef<HTMLButtonElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const items = useLibraryStore((s) => s.items);
  const { view, setView, writers, prompt, kind } = ideas;
  const saveAs = kind === "edit" ? "image" : kind;
  const pickSaved = (text: string) => {
    if (saveAs !== "image") {
      return ideas.reuse(text, true);
    }
    const input = promptBox(button.current);
    if (!input) {
      return ideas.reuse(prompt ? `${prompt}\n\n${text}` : text, true);
    }
    const draft = input.value;
    setView(null);
    // Let the picker release focus before editing the selection.
    requestAnimationFrame(() => {
      if (!input.isConnected || input.value !== draft) {
        return;
      }
      const fallback = insertSavedPromptAtCaret(input, text);
      ideas.reuse(fallback ?? input.value, true);
    });
  };
  const past = useMemo(
    () =>
      view === null || again === false || saveAs === "music"
        ? []
        : pastPromptItems(items, saveAs).filter((item) =>
            again
              ? again(item)
              : saveAs !== "image" ||
                Boolean(item.media?.edited) === (kind === "edit"),
          ),
    [view, items, kind, saveAs, again],
  );
  const saved = useSavedPrompts((s) => s.entries.length);
  const loadSaved = useSavedPrompts((s) => s.load);
  // Mount on first use and keep unsaved edits when the dialog closes.
  const [managing, setManaging] = useState<boolean | null>(null);
  const open = view !== null;
  useEffect(() => {
    if (open && !managing) void loadSaved();
  }, [open, managing, loadSaved]);
  useEffect(() => {
    if (view !== null && view !== "home") back.current?.focus();
  }, [view]);

  const typed = prompt.trim() !== "" && takesParts(prompt);
  const words: PromptSource = { words: prompt.trim() };
  const able = (source: PromptSource) =>
    writers !== null && ideas.choose(writers, source) !== undefined;
  const groups =
    kind !== "audio" && kind !== "music" && takesParts(prompt)
      ? PART_GROUPS[kind]
      : null;

  const views: Record<View, () => ReactNode> = {
    home: () => (
      <>
        <div className={cn("grid gap-2", again !== false && "grid-cols-2")}>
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
          {again !== false && (
            <StartCard
              icon={Clock04Icon}
              title="Use again"
              note={past.length > 0 ? "Earlier prompts" : "None yet"}
              disabled={past.length === 0}
              onClick={() => setView("again")}
            />
          )}
          <StartCard
            icon={BookmarkIcon}
            title="Saved"
            note={saved > 0 ? "Prompts you kept" : "None yet"}
            onClick={() => setView("saved")}
          />
        </div>
        {groups && (
          <PromptParts
            ideas={ideas}
            groups={groups}
            onChange={
              onChange &&
              ((words) => {
                setView(null);
                onChange(words);
              })
            }
          />
        )}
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
          {ideas.offered ? (
            <img
              src={ideas.offered}
              alt="The picture to write a prompt from"
              className="mx-auto max-h-48 max-w-full rounded-md object-contain"
            />
          ) : (
            <PictureGrid
              active={view === "picture"}
              kind="image"
              onFile={onFile}
              onPick={(item) => onItem?.(item)}
            />
          )}
          <WriterSelect ideas={ideas} source={{ picture: "" }} />
          {ideas.offered && (
            <Button
              type="button"
              className="rounded-full"
              onClick={() =>
                ideas.offered && void ideas.write({ picture: ideas.offered })
              }
            >
              Write prompt
            </Button>
          )}
        </>
      ) : (
        <NoWriter ideas={ideas} sees={true} />
      ),
    words: () => <NoWriter ideas={ideas} sees={false} />,
    again: () => (
      <PastPrompts
        items={past}
        kind={saveAs}
        onPick={(item) =>
          void fullPrompt(item).then(
            (text) => ideas.reuse(text),
            () => toast.error("Could not read the whole prompt"),
          )
        }
      />
    ),
    saved: () => (
      <SavedPrompts
        kind={saveAs}
        onPick={pickSaved}
        onManage={() => {
          setView(null);
          setManaging(true);
        }}
      />
    ),
  };

  return (
    <>
      {managing !== null && (
        <Suspense>
          <PromptManager
            open={managing}
            onOpenChange={setManaging}
            onUse={pickSaved}
            kind={saveAs}
          />
        </Suspense>
      )}
      <Popover
        open={open}
        onOpenChange={(open) => setView(open ? "home" : null)}
      >
        <PopoverTrigger asChild={true}>
          <Button
            ref={button}
            type="button"
            variant="ghost"
            aria-label="Ideas"
            disabled={ideas.writing}
            className={cn(COMPOSER_CHIP, "create-ideas")}
          >
            <BulbIcon className="size-4" />
            <span data-chip-name={true}>Ideas</span>
          </Button>
        </PopoverTrigger>
        <ComposerPopover
          button={button}
          aria-label={TITLES[view ?? "home"]}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            promptBox(button.current)?.focus();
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
            {view === "home" && (
              <div className="ml-auto flex items-center">
                {prompt.trim() && (
                  <SaveThisPrompt text={prompt} kind={saveAs} />
                )}
                {groups && kind !== "edit" && (
                  <SurpriseButton ideas={ideas} groups={groups} />
                )}
              </div>
            )}
          </div>
          <div key={view} className="create-rise flex min-w-0 flex-col gap-4">
            {views[view ?? "home"]()}
          </div>
        </ComposerPopover>
      </Popover>
    </>
  );
}

const LINE_BUTTON = "h-8 rounded-full px-3 text-ui-13 font-medium";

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
            icon={
              source
                ? TextIndentMoreIcon
                : written.saved
                  ? BookmarkIcon
                  : written.note
                    ? ImageIcon
                    : Clock04Icon
            }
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
              : written.note
                ? written.note
                : written.saved
                  ? "Saved prompt added"
                  : "Earlier prompt brought back"}
        </span>
      </output>
      {writing ? (
        <Button
          type="button"
          variant="ghost"
          className={LINE_BUTTON}
          onClick={(event) => {
            promptBox(event.currentTarget)?.focus();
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
              promptBox(event.currentTarget)?.focus();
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
