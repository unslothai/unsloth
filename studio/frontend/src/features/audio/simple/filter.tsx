// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArchiveIcon,
  ClosedCaptionIcon,
  LayerIcon,
  MusicNoteSquare02Icon,
  Tag01Icon,
  UserMultipleIcon,
} from "@hugeicons/core-free-icons";
import { useEffect, useMemo } from "react";
import { create } from "zustand";

import {
  StripMenu,
  StripSelectionBar,
} from "@/components/gallery-strip-parts";
import { ToolMenuChoice } from "@/features/create/create-layout";
import { useCreateView } from "@/features/create/create-store";
import { SortByMenu } from "@/features/create/sort-by";
import { archiveFromWall, deleteFromWall } from "@/features/create/wall-actions";
import { isNewestFirst } from "@/features/create/wall-sort";
import { downloadLibraryItems } from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import {
  setFavorites,
  useLibraryFavoritesStore,
} from "@/features/library/favorites-store";
import { useLibrarySettingsStore } from "@/features/library/settings-store";
import { useLibraryStore } from "@/features/library/store";
import { useSettingsDialogStore } from "@/features/settings";
import { StarPointedIcon } from "@/lib/hugeicons-derived";
import { NO_SELECTION } from "@/lib/strip-selection";
import { spokenIn } from "../records/voice-gender";
import { members } from "./clip-list";
import {
  type Example,
  deleteExamples,
  downloadExamples,
  exampleKey,
  exampleKeys,
} from "./examples";
import { usePlainArt } from "./look";
import type { PageTool } from "./tools";

interface SimpleFilter {
  every: boolean;
  archived: boolean;
  voices: string;
  spoken: string;
}

const NOTHING: SimpleFilter = {
  every: false,
  archived: false,
  voices: "All",
  spoken: "",
};

export const useSimpleFilter = create<
  SimpleFilter & {
    voiceNames: readonly string[];
    languages: readonly string[];
    anyClips: boolean;
  }
>(() => ({ ...NOTHING, voiceNames: ["All"], languages: [], anyClips: false }));

export const resetSimpleFilter = () => {
  useSimpleFilter.setState(NOTHING);
  useCreateView.setState({ starred: false, query: "", picked: NO_SELECTION });
};

const setFilter = (next: Partial<SimpleFilter>) => useSimpleFilter.setState(next);

export function SimpleFilterMenu({
  tool,
  className,
}: { tool: PageTool; className: string }) {
  const { every, archived, voices, spoken, voiceNames, languages, anyClips } =
    useSimpleFilter();
  const resorted = useCreateView((state) => !isNewestFirst(state.sorts.audio));
  const starred = useCreateView((state) => state.starred);
  const setStarred = useCreateView((state) => state.setStarred);
  const showMetadata = useCreateView((state) => state.showMetadata);
  const setShowMetadata = useCreateView((state) => state.setShowMetadata);
  const setPicked = useCreateView((state) => state.setPicked);
  const plain = {
    label: "Simple icons",
    icon: MusicNoteSquare02Icon,
    checked: usePlainArt(),
    onChange: (on: boolean) =>
      useLibrarySettingsStore.getState().set({ plainAudioArt: on }),
  };
  if (tool === "voices")
    return (
      <StripMenu
        active={true}
        noun="voices"
        narrowed={voices !== "All" || spokenIn(languages, spoken) !== ""}
        shelf=""
        filter={voices}
        filters={voiceNames.map((name) => ({
          value: name,
          label: name === "All" ? "All voices" : name,
          icon: UserMultipleIcon,
        }))}
        onFilter={(name) => setFilter({ voices: name })}
        toggles={[plain]}
        buttonClassName={className}
      >
        <ToolMenuChoice menuKey="audioToolMenu" />
      </StripMenu>
    );
  if (tool === "transcribe")
    return (
      <StripMenu
        active={true}
        noun="transcripts"
        narrowed={archived || resorted}
        sort={<SortByMenu kind="audio" size="Length" />}
        shelf=""
        filter={archived ? "archived" : "all"}
        filters={[
          { value: "all", label: "Your transcripts", icon: ClosedCaptionIcon },
          { value: "archived", label: "Archived", icon: ArchiveIcon },
        ]}
        onFilter={(value) => setFilter({ archived: value === "archived" })}
        toggles={[plain]}
        buttonClassName={className}
      >
        <ToolMenuChoice menuKey="audioToolMenu" />
      </StripMenu>
    );
  return (
    <StripMenu
      active={true}
      noun="audio"
      narrowed={starred || every || resorted}
      sort={<SortByMenu kind="audio" />}
      shelf="audio"
      filter=""
      filters={[]}
      onFilter={() => undefined}
      toggles={[
        {
          label: "Favorites only",
          icon: StarPointedIcon,
          checked: starred,
          onChange: setStarred,
        },
        {
          label: "Clips from every tool",
          icon: LayerIcon,
          checked: every,
          onChange: (on) => setFilter({ every: on }),
        },
        {
          label: "Show metadata",
          icon: Tag01Icon,
          checked: showMetadata,
          onChange: setShowMetadata,
        },
        plain,
      ]}
      onSelect={
        anyClips ? () => setPicked({ ...NO_SELECTION, on: true }) : undefined
      }
      onOpenArchive={() =>
        useSettingsDialogStore.getState().openArchivedMedia("audio")
      }
      buttonClassName={className}
    >
      <ToolMenuChoice menuKey="audioToolMenu" />
    </StripMenu>
  );
}

export function SelectedClips({
  shown,
  examples,
}: { shown: readonly LibraryItem[]; examples: readonly Example[] }) {
  const picked = useCreateView((state) => state.picked);
  const setPicked = useCreateView((state) => state.setPicked);
  const items = useLibraryStore((state) => state.items);
  const favorites = useLibraryFavoritesStore((state) => state.ids);
  const ticked = useMemo(
    () =>
      shown
        .filter(({ id }) => picked.ids.has(id))
        .flatMap((item) => [...members(item, items)]),
    [shown, picked.ids, items],
  );
  const lent = examples.filter((one) => picked.ids.has(exampleKey(one)));
  const count = shown.filter(({ id }) => picked.ids.has(id)).length + lent.length;
  const allFavorite = ticked.length > 0 && ticked.every(({ id }) => favorites.has(id));
  const { on } = picked;
  useEffect(() => {
    if (!on) return;
    const leave = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) setPicked(NO_SELECTION);
    };
    window.addEventListener("keydown", leave);
    return () => window.removeEventListener("keydown", leave);
  }, [on, setPicked]);
  if (!on) return null;
  const done = () => setPicked(NO_SELECTION);
  return (
    <StripSelectionBar
      place="w-full"
      count={count}
      allSelected={count > 0 && count === shown.length + examples.length}
      allFavorite={allFavorite}
      busy={false}
      selecting={false}
      onSelectAll={() =>
        setPicked({
          on: true,
          ids: new Set([...shown.map(({ id }) => id), ...exampleKeys(examples)]),
          anchor: null,
        })
      }
      onSelectNone={() => setPicked({ ...NO_SELECTION, on: true })}
      onFavorite={
        ticked.length > 0
          ? () =>
              void setFavorites(
                ticked.map(({ id }) => id),
                !allFavorite,
              )
          : null
      }
      onDownload={() => {
        if (ticked.length > 0) void downloadLibraryItems(ticked);
        void downloadExamples(lent);
      }}
      onArchive={
        ticked.length > 0
          ? () => {
              void archiveFromWall(
                ticked,
                useSettingsDialogStore.getState().openArchivedMedia,
              );
              done();
            }
          : null
      }
      onDelete={() => {
        if (ticked.length > 0) void deleteFromWall(ticked);
        deleteExamples(lent);
        done();
      }}
      onClose={done}
    />
  );
}
