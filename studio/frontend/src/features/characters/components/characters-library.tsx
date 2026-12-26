// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { AssistantIcon } from "@/lib/hugeicons-derived";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { useNativeFileDrop } from "@/features/native-intents";
import { SortRadio, ToolbarTip } from "@/features/library";
import { useSettingsDialogStore } from "@/features/settings";
import { useDragScroll } from "@/hooks/use-drag-scroll";
import { useT } from "@/i18n";
import { SortIcon } from "@/lib/sort-icon";
import { cn } from "@/lib/utils";
import {
  DashboardSquare01Icon,
  MaskTheater02Icon,
  PlusSignIcon,
  Search01Icon,
  Settings01Icon,
  StarIcon,
  Upload01Icon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { CARD_EXTENSIONS, deleteCharacters, importCards, pickCardFiles, toggleFavorite, useOpenCharacterChat } from "../actions";
import {
  filterCharacters,
  groupTags,
  liveSelection,
  readSort,
  subscribeSort,
  sortCharacters,
  writeSort,
  type SortKey,
} from "../library-filters";
import { useCharacterPreferences } from "../preferences-store";
import { useCharactersStore } from "../store";
import type { Character } from "../types";
import { AssistantTemplatesDialog } from "./assistant-templates-dialog";
import { CharacterCard } from "./character-card";
import { CharactersPageHeader } from "./characters-page-header";
import { LoadFailed } from "./load-failed";
import { GroupSelectBar } from "./group-select-bar";

const TAG_CHIPS = 10;
const SORTS: SortKey[] = ["recent", "name", "newest"];

export function CharactersLibrary({ kind }: { kind: "character" | "assistant" }) {
  const t = useT();
  const assistants = kind === "assistant";
  const [browsing, setBrowsing] = useState(false);
  const navigate = useNavigate();
  const status = useCharactersStore((s) => s.status);
  const characters = useCharactersStore((s) => s.characters);
  const order = useCharactersStore((s) => s.order);
  const refresh = useCharactersStore((s) => s.refresh);
  const [query, setQuery] = useState("");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [tag, setTag] = useState<string | null>(null);
  const [sort, setSort] = useState<SortKey>(readSort);
  useEffect(() => subscribeSort(setSort), []);
  const square = useCharacterPreferences((s) => s.cardShape === "square") || assistants;
  const gridCols = assistants
    ? "grid-cols-[repeat(auto-fill,minmax(190px,1fr))] 4xl:grid-cols-[repeat(auto-fill,minmax(240px,1fr))]"
    : "grid-cols-[repeat(auto-fill,minmax(168px,1fr))] 4xl:grid-cols-[repeat(auto-fill,minmax(220px,1fr))]";
  const tagStrip = useDragScroll<HTMLDivElement>();
  const [selectMode, setSelectMode] = useState(false);
  const [picked, setPicked] = useState<string[]>([]);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    void refresh().catch(() => undefined);
  }, [refresh]);

  const list = useMemo(
    () => order.map((id) => characters[id]).filter((c) => c && Boolean(c.assistant) === assistants),
    [order, characters, assistants],
  );
  const tagChips = useMemo(() => groupTags(list).slice(0, TAG_CHIPS), [list]);
  const shown = useMemo(
    () => sortCharacters(filterCharacters(list, { query, favoritesOnly, tag }), sort),
    [list, query, favoritesOnly, tag, sort],
  );
  const selected = useMemo(() => liveSelection(picked, characters), [picked, characters]);
  const selecting = selectMode || selected.length > 0;
  const selectedCharacters = selected.map((id) => characters[id]).filter((c): c is Character => Boolean(c));
  const clearSelection = () => {
    setSelectMode(false);
    setPicked([]);
  };

  // useNativeFileDrop also catches drops in Unsloth Desktop.
  const drop = useNativeFileDrop({
    onFiles: (files) => void importCards(files, t),
    accept: CARD_EXTENSIONS,
    multiple: true,
  });

  const { open: startChat, starting } = useOpenCharacterChat();

  const newCharacter = () =>
    void navigate({
      to: "/characters/$characterId/edit",
      params: { characterId: "new" },
      search: assistants ? { assistant: true } : {},
    });
  const loading = status === "idle" || status === "loading";

  return (
    <div className="relative min-h-[60vh]" ref={drop.ref} {...drop.dragHandlers}>
      <CharactersPageHeader
        tab={assistants ? "assistants" : "characters"}
        description={assistants ? t("characters.assistants.description") : t("characters.description")}
        actions={
          <div className="flex min-w-0 items-center justify-end gap-2 max-sm:contents sm:min-w-96 sm:flex-1">
            <div className="relative min-w-0 flex-1 max-sm:order-2 max-sm:basis-full lg:max-w-xs">
              <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted-foreground">
                <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className="size-4" />
              </span>
              <Input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={assistants ? t("characters.assistants.search") : t("characters.search")}
                aria-label={assistants ? t("characters.assistants.search") : t("characters.search")}
                className="h-control w-full rounded-full border-none bg-muted pl-10 pr-4 shadow-none dark:bg-card"
              />
            </div>
            {assistants ? (
              <Button variant="outline" className="phone-icon-action" onClick={() => setBrowsing(true)}>
                <HugeiconsIcon icon={DashboardSquare01Icon} strokeWidth={1.75} className="size-icon" />
                {t("characters.assistants.templates")}
              </Button>
            ) : (
              <Button variant="outline" className="phone-icon-action" onClick={() => pickCardFiles(t)} title={t("characters.importHint")}>
                <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className="size-icon" />
                {t("characters.import")}
              </Button>
            )}
            <Button variant="dark" className="phone-icon-action" onClick={newCharacter}>
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
              {assistants ? t("characters.assistants.new") : t("characters.newCharacter")}
            </Button>
          </div>
        }
      />

      {list.length > 0 ? (
        <div className="mt-6 flex items-center gap-2 max-sm:mt-4">
          <div
            ref={tagStrip}
            className="-ml-1 mr-3 flex min-w-0 flex-1 select-none items-center gap-2 overflow-x-auto py-0.5 pl-1 pr-20 [mask-image:linear-gradient(to_right,black_calc(100%-12rem),transparent)] max-sm:mr-0 max-sm:pr-6 max-sm:[mask-image:linear-gradient(to_right,black_calc(100%-2.5rem),transparent)] [scrollbar-width:none]! data-[at-end]:[mask-image:none] [&::-webkit-scrollbar]:hidden!"
          >
            <FilterChip
              active={!favoritesOnly && !tag}
              onClick={() => {
                setFavoritesOnly(false);
                setTag(null);
              }}
            >
              {t("characters.allTags")}
            </FilterChip>
            <FilterChip active={favoritesOnly} onClick={() => setFavoritesOnly((value) => !value)}>
              <HugeiconsIcon icon={StarIcon} strokeWidth={1.8} className={cn("size-3.5", favoritesOnly && "fill-current")} />
              {t("characters.favorites")}
            </FilterChip>
            {tagChips.map(({ key, label }) => (
              <FilterChip key={key} active={tag === key} onClick={() => setTag(tag === key ? null : key)}>
                {label}
              </FilterChip>
            ))}
          </div>
          <div className="flex shrink-0 items-center gap-2 max-sm:gap-1">
            <Button
              variant={selecting ? "muted" : "ghost"}
              size="sm"
              className="rounded-full"
              onClick={() => (selecting ? clearSelection() : setSelectMode(true))}
            >
              <HugeiconsIcon icon={UserGroupIcon} strokeWidth={1.75} className="size-icon" />
              {selecting ? t("common.cancel") : <span className="max-sm:sr-only">{t("characters.select")}</span>}
            </Button>
            <DropdownMenu>
              <ToolbarTip label={t("characters.sort.label")}>
                <DropdownMenuTrigger asChild={true}>
                  <button
                    type="button"
                    aria-label={`${t("characters.sort.label")}: ${t(`characters.sort.${sort}`)}`}
                    className="flex size-8 shrink-0 items-center justify-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring data-open:bg-muted data-open:text-foreground dark:text-foreground/70"
                  >
                    <HugeiconsIcon icon={SortIcon} strokeWidth={1.75} className="size-[calc(16px*var(--ui-space-scale,1))]" />
                  </button>
                </DropdownMenuTrigger>
              </ToolbarTip>
              <DropdownMenuContent align="end" sideOffset={4} className="library-menu w-max min-w-36">
                {SORTS.map((key) => (
                  <SortRadio
                    key={key}
                    label={t(`characters.sort.${key}`)}
                    checked={sort === key}
                    onSelect={() => {
                      setSort(key);
                      writeSort(key);
                    }}
                  />
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
            <Button
              variant="ghost"
              size="icon-sm"
              className="rounded-full text-muted-foreground hover:text-foreground"
              aria-label={t(assistants ? "characters.assistantSettings" : "characters.settings")}
              title={t(assistants ? "characters.assistantSettings" : "characters.settings")}
              onClick={() => useSettingsDialogStore.getState().openDialog(assistants ? "assistants" : "characters")}
            >
              <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-[calc(var(--icon-size)*1.15)]" />
            </Button>
          </div>
        </div>
      ) : null}

      {loading && list.length === 0 ? (
        <div className={`mt-6 grid gap-4 ${gridCols} max-sm:grid-cols-2 max-sm:gap-3`}>
          {Array.from({ length: 6 }).map((_, index) => (
            <Skeleton key={index} className={cn("w-full rounded-[22px]", square ? "aspect-square" : "aspect-[2/3]")} />
          ))}
        </div>
      ) : status === "error" && list.length === 0 ? (
        <LoadFailed onRetry={() => void refresh().catch(() => undefined)} />
      ) : list.length === 0 ? (
        assistants ? (
          <EmptyAssistants onBrowse={() => setBrowsing(true)} onCreate={newCharacter} />
        ) : (
          <EmptyLibrary onImport={() => pickCardFiles(t)} onCreate={newCharacter} />
        )
      ) : shown.length === 0 ? (
        <p className="mt-16 text-center text-ui-15 text-muted-foreground">{t("characters.noMatches")}</p>
      ) : (
        <div className={`mt-5 grid gap-4 ${gridCols} max-sm:grid-cols-2 max-sm:gap-3`} data-testid="character-grid">
          {shown.map((character) => (
            <CharacterCard
              key={character.id}
              character={character}
              selecting={selecting}
              selected={selected.includes(character.id)}
              onOpen={() => void navigate({ to: "/characters/$characterId", params: { characterId: character.id } })}
              onChat={() => void startChat([character.id])}
              onTemporaryChat={() => void startChat([character.id], { temporary: true })}
              onToggleSelect={() =>
                setPicked((current) =>
                  current.includes(character.id)
                    ? current.filter((id) => id !== character.id)
                    : [...current, character.id],
                )
              }
              onFavorite={() => void toggleFavorite(character)}
              onEdit={() => void navigate({ to: "/characters/$characterId/edit", params: { characterId: character.id } })}
            />
          ))}
        </div>
      )}

      {selecting ? (
        <GroupSelectBar
          selected={selectedCharacters}
          starting={starting}
          deleting={deleting}
          onStart={() => void startChat(selected)}
          onDelete={() => setConfirmingDelete(true)}
          onClear={clearSelection}
        />
      ) : null}

      <ConfirmDestructiveDialog
        open={confirmingDelete}
        title={
          selectedCharacters.length === 1
            ? t("characters.deleteTitle", { name: selectedCharacters[0].name })
            : t("characters.deleteManyTitle", { count: selectedCharacters.length })
        }
        description={
          selectedCharacters.length === 1
            ? t("characters.deleteBody", { name: selectedCharacters[0].name })
            : t("characters.deleteManyBody")
        }
        confirmLabel={t("common.delete")}
        onOpenChange={setConfirmingDelete}
        onConfirm={() => {
          setConfirmingDelete(false);
          setDeleting(true);
          void deleteCharacters(selectedCharacters, t).then((gone) => {
            setDeleting(false);
            setPicked((current) => current.filter((id) => !gone.includes(id)));
            if (gone.length === selectedCharacters.length) setSelectMode(false);
          });
        }}
      />

      {assistants ? <AssistantTemplatesDialog open={browsing} onClose={() => setBrowsing(false)} /> : null}

      {drop.dragging ? (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-background/70 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-3xl border-2 border-dashed border-primary/60 bg-popover px-14 py-10 text-center shadow-xl">
            <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.6} className="size-8 text-primary" />
            <p className="text-ui-17 font-semibold text-foreground">{t("characters.dropToImport")}</p>
            <p className="text-ui-13 text-muted-foreground">{t("characters.importHint")}</p>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function FilterChip({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn(
        "inline-flex h-8 shrink-0 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 text-ui-13 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        active ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground dark:bg-card",
      )}
    >
      {children}
    </button>
  );
}

function EmptyAssistants({ onBrowse, onCreate }: { onBrowse: () => void; onCreate: () => void }) {
  const t = useT();
  return (
    <div className="mt-14 flex flex-col items-center gap-4 rounded-[28px] bg-muted/60 px-6 py-16 text-center dark:bg-card">
      <span className="flex size-16 items-center justify-center rounded-2xl bg-background text-foreground shadow-sm">
        <HugeiconsIcon icon={AssistantIcon} strokeWidth={1.5} className="size-8" />
      </span>
      <div className="flex flex-col gap-1.5">
        <h2 className="text-ui-20 font-semibold text-foreground">{t("characters.assistants.emptyTitle")}</h2>
        <p className="max-w-md text-ui-15 text-muted-foreground">{t("characters.assistants.emptyBody")}</p>
      </div>
      <div className="flex flex-wrap justify-center gap-2">
        <Button variant="outline" onClick={onBrowse}>
          <HugeiconsIcon icon={DashboardSquare01Icon} strokeWidth={1.75} className="size-icon" />
          {t("characters.assistants.templates")}
        </Button>
        <Button variant="dark" onClick={onCreate}>
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          {t("characters.assistants.new")}
        </Button>
      </div>
    </div>
  );
}

function EmptyLibrary({ onImport, onCreate }: { onImport: () => void; onCreate: () => void }) {
  const t = useT();
  return (
    <div className="mt-14 flex flex-col items-center gap-4 rounded-[28px] bg-muted/60 px-6 py-16 text-center dark:bg-card">
      <span className="flex size-16 items-center justify-center rounded-2xl bg-background text-foreground shadow-sm">
        <HugeiconsIcon icon={MaskTheater02Icon} strokeWidth={1.5} className="size-8" />
      </span>
      <div className="flex flex-col gap-1.5">
        <h2 className="text-ui-20 font-semibold text-foreground">{t("characters.emptyTitle")}</h2>
        <p className="max-w-md text-ui-15 text-muted-foreground">{t("characters.emptyBody")}</p>
      </div>
      <div className="flex flex-wrap justify-center gap-2">
        <Button variant="outline" onClick={onImport}>
          <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className="size-icon" />
          {t("characters.import")}
        </Button>
        <Button variant="dark" onClick={onCreate}>
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          {t("characters.newCharacter")}
        </Button>
      </div>
    </div>
  );
}
