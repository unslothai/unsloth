// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useEffect, useMemo } from "react";

import type { LibraryItem } from "@/features/library/api";
import { runSiblings } from "@/features/library/audio-items";
import { useCreateView } from "@/features/create/create-store";
import { inOrder, sizeOf } from "@/features/create/wall-sort";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { prefersReducedMotion } from "@/features/settings";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip } from "../api";
import { useClip } from "../components/with-clip";
import type { RecordPage, RecordStep } from "../records/record-page";
import { recordTitle } from "../records/use-record";
import { ClipDetails } from "./clip-details";
import { ClipList, type Waiting, clipsFound, members } from "./clip-list";
import { Examples, useExamples } from "./examples";
import { SelectedClips, resetSimpleFilter, useSimpleFilter } from "./filter";
import { toolOf } from "./jobs";
import { LINK, PAGE_TITLE, SOFT } from "./look";
import { Player } from "./player";
import { type PageTool, pairOf, tabOf } from "./tools";
import "./simple.css";

const HEADS: Record<
  PageTool | "change",
  { title: string; line: string; list: string }
> = {
  speak: {
    title: "Text to speech",
    line: "Turn any text into a natural voice.",
    list: "your clips",
  },
  clone: {
    title: "Text to speech",
    line: "Say anything in the voice from your recording.",
    list: "your clips",
  },
  design: {
    title: "Create a voice",
    line: "Describe it, hear it, and keep it if you like it.",
    list: "the voices you made",
  },
  edit: {
    title: "Edit a recording",
    line: "Change the words. The voice stays the same.",
    list: "your edits",
  },
  convert: {
    title: "Change a voice",
    line: "Keep the words and give them a new voice.",
    list: "your new voices",
  },
  music: {
    title: "Create music",
    line: "Describe any song or tune.",
    list: "your music",
  },
  change: {
    title: "Change a song",
    line: "Add a song and say what should be different.",
    list: "your music",
  },
  sounds: {
    title: "Create sounds",
    line: "Describe any sound: rain, a door, a crowd.",
    list: "your sounds",
  },
  separate: {
    title: "Split a song",
    line: "Get the voice, drums, bass and the rest on their own.",
    list: "your recordings",
  },
  clean: {
    title: "Clean up audio",
    line: "Take the noise away and keep the voice.",
    list: "your recordings",
  },
  transcribe: {
    title: "Transcribe audio",
    line: "Turn a recording, or what you say, into text.",
    list: "your transcripts",
  },
  voices: {
    title: "Voices",
    line: "Hear a voice, use it, or make your own.",
    list: "your voices",
  },
};

const GUTTER = "[scrollbar-gutter:stable_both-edges]";
const GUTTER_ROOMY = "@min-[56rem]/simple:[scrollbar-gutter:stable]";

export function SimplePage({
  tool,
  favorite = false,
  tools,
  box,
  below,
  items,
  clips,
  waiting,
  page,
  steps,
  viewing,
  onView,
  onUse,
  changing = false,
  link,
}: {
  tool: PageTool;
  favorite?: boolean;
  tools: ReactNode;
  box: ReactNode;
  below?: ReactNode;
  items: readonly LibraryItem[];
  clips: readonly AudioGalleryClip[];
  waiting: readonly Waiting[];
  page: RecordPage;
  steps: (item: LibraryItem) => readonly RecordStep[];
  viewing: string | null;
  onView: (id: string | null) => void;
  onUse: (text: string) => void;
  changing?: boolean;
  link?: { label: string; onClick: () => void } | null;
}) {
  const { title, line, list } = HEADS[changing ? "change" : tool];
  const all = useLibraryStore((state) => state.items);
  const status = useLibraryStore((state) => state.status);
  const place = pairOf(tool) ? tabOf(tool) : tool;
  const listed = tool !== "voices" && tool !== "transcribe";
  const every = useSimpleFilter((state) => state.every) || favorite;
  const sort = useCreateView((state) => state.sorts.audio);
  const settingsOpen = useCreateView((state) => state.panelOpen);
  const gutter = cn(GUTTER, !settingsOpen && GUTTER_ROOMY);
  const starred = useCreateView((state) => state.starred) || favorite;
  const picking = useCreateView((state) => state.picked.on);
  const favorites = useLibraryFavoritesStore((state) => state.ids);
  const made = useMemo(() => {
    if (!listed) return [];
    if (every) return items;
    const listOf = (by: PageTool) => (by === "design" ? by : tabOf(by));
    return items.filter((item) => {
      const by = toolOf(item);
      return by !== null && listOf(by) === listOf(tool);
    });
  }, [items, tool, listed, every]);
  const mine = useMemo(() => {
    const kept = starred
      ? made.filter((item) => members(item, all).some(({ id }) => favorites.has(id)))
      : made;
    return inOrder(kept, sort, (item) => recordTitle(item), (item) => sizeOf(members(item, all)));
  }, [made, starred, sort, favorites, all]);
  const query = useCreateView((state) => state.query);
  const found = useMemo(() => clipsFound(mine, query), [mine, query]);
  const lent = useExamples(
    tool,
    listed && status === "ready" && made.length === 0 && waiting.length === 0,
  );
  const anyClips = mine.length > 0 || lent.examples.length > 0;
  useEffect(() => useSimpleFilter.setState({ anyClips }), [anyClips]);
  const open =
    viewing && !picking
      ? (all.find(({ id, archived }) => id === viewing && !archived) ?? null)
      : null;
  const clip = useClip(open?.id ?? null, clips);
  const rowOf = useMemo(() => {
    if (!open) return null;
    const run = new Set([open.id, ...runSiblings(all, open).map(({ id }) => id)]);
    return mine.find(({ id }) => run.has(id))?.id ?? null;
  }, [open, mine, all]);
  const details = open && (
    <ClipDetails
      item={open}
      clip={clip}
      page={page}
      onClose={() => {
        const row = rowOf ?? open.id;
        onView(null);
        requestAnimationFrame(() =>
          document
            .querySelector<HTMLElement>(`[data-open="${CSS.escape(row)}"]`)
            ?.focus({ preventScroll: true }),
        );
      }}
      onOpenItem={onView}
    />
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: another tool starts at the top
  useEffect(() => {
    document.getElementById("simple-scroll")?.scrollTo({ top: 0 });
  }, [tool]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: another list, another filter
  useEffect(resetSimpleFilter, [place]);
  const searching = query.trim() !== "";
  useEffect(() => {
    if (searching)
      document
        .getElementById("simple-list")
        ?.scrollIntoView({
          block: "start",
          behavior: prefersReducedMotion() ? "auto" : "smooth",
        });
  }, [searching]);
  return (
    <div className="simple-page @container/simple relative mt-(--create-top) flex min-h-0 min-w-0 flex-1 flex-col">
      <div className="flex shrink-0 justify-center px-4 empty:hidden">{tools}</div>
      <div
        id="simple-scroll"
        className={cn(
          "hover-scrollbar min-h-0 flex-1 overflow-y-auto overflow-x-hidden pl-[var(--rail-end,0px)]",
          gutter,
        )}
      >
        <div
          key={changing ? "change" : place}
          className={cn(
            "simple-in @container/list mx-auto grid w-full max-w-[calc(47rem*var(--ui-space-scale,1))] content-start gap-7 px-5 pb-36 md:max-w-[calc(48.5rem*var(--ui-space-scale,1))] md:px-8 pt-[clamp(1.25rem,5.5vh,3.75rem)]",
          )}
        >
          <header className="grid gap-1 text-center">
            <h2 className={PAGE_TITLE}>{title}</h2>
            <p className="text-pretty text-ui-15 text-muted-foreground">
              {line}
              {link && (
                <>
                  {" "}
                  <button type="button" onClick={link.onClick} className={LINK}>
                    {link.label}
                  </button>
                </>
              )}
            </p>
          </header>
          {box}
          {below}
          {open && !rowOf && details}
          {listed && (
            <div id="simple-list" data-tour="audio-output" className="min-w-0 scroll-mt-8">
              <ClipList
                items={mine}
                found={found}
                waiting={waiting}
                name={every ? "every clip" : list}
                steps={steps}
                openId={rowOf}
                details={details}
                onOpen={(item) => onView(item.id)}
                empty={
                  made.length > 0 ? (
                    <div className="flex flex-wrap items-center gap-3 rounded-[20px] bg-wash-4 p-4">
                      <p className="flex-1 text-ui-14 text-muted-foreground">
                        No favorites here yet. The star is in a clip's menu.
                      </p>
                      <button
                        type="button"
                        onClick={() => useCreateView.setState({ starred: false, favorites: false })}
                        className={SOFT}
                      >
                        Show all
                      </button>
                    </div>
                  ) : status === "ready" ? (
                    <Examples {...lent} onUse={onUse} />
                  ) : status === "error" ? (
                    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-[20px] bg-wash-4 p-4">
                      <p className="flex-1 text-ui-14 text-muted-foreground">
                        Could not load your clips.
                      </p>
                      <button
                        type="button"
                        onClick={() => void useLibraryStore.getState().refresh()}
                        className={SOFT}
                      >
                        Try again
                      </button>
                    </div>
                  ) : null
                }
              />
            </div>
          )}
        </div>
      </div>
      <div
        className={cn(
          "pointer-events-none absolute inset-0 z-20 flex flex-col justify-end overflow-hidden pl-[var(--rail-end,0px)]",
          gutter,
        )}
      >
        <div className="@container/list flex flex-col items-center gap-3 px-4 pb-4">
          {listed && <SelectedClips shown={found} examples={lent.examples} />}
          <Player onOpen={(item) => onView(item.id)} />
        </div>
      </div>
    </div>
  );
}
