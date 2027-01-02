// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isImeKey } from "@/lib/ime-key";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { onceOnDoubleClick } from "@/lib/repeated-click";
import { useState } from "react";
import { useVoiceSettingsStore } from "../stores/voice-settings-store";

const VISIBLE_LIMIT = 100;

// Compact dictionary editor over the persisted collections, with Add above the list.
export function DictationDictionaryView({ onBack }: { onBack: () => void }) {
  const t = useT();
  const collections = useVoiceSettingsStore((s) => s.collections);
  const activeCollectionId = useVoiceSettingsStore((s) => s.activeCollectionId);
  const setActiveCollectionId = useVoiceSettingsStore(
    (s) => s.setActiveCollectionId,
  );
  const addCollection = useVoiceSettingsStore((s) => s.addCollection);
  const removeCollection = useVoiceSettingsStore((s) => s.removeCollection);
  const addWordToCollection = useVoiceSettingsStore(
    (s) => s.addWordToCollection,
  );
  const updateWordInCollection = useVoiceSettingsStore(
    (s) => s.updateWordInCollection,
  );
  const commitWordInCollection = useVoiceSettingsStore(
    (s) => s.commitWordInCollection,
  );
  const removeWordFromCollection = useVoiceSettingsStore(
    (s) => s.removeWordFromCollection,
  );
  const [newEntry, setNewEntry] = useState("");
  const [newList, setNewList] = useState("");
  const [showNewList, setShowNewList] = useState(false);
  const [search, setSearch] = useState("");
  const [showAll, setShowAll] = useState(false);

  const active =
    collections.find((c) => c.id === activeCollectionId) ?? collections[0];
  const collectionId = active?.id ?? "custom";
  const words = active?.words ?? [];
  const filtered = search.trim()
    ? words.filter((word) =>
        word.toLowerCase().includes(search.trim().toLowerCase()),
      )
    : words;
  const visible = showAll ? filtered : filtered.slice(0, VISIBLE_LIMIT);

  const handleAddEntry = () => {
    const trimmed = newEntry.trim();
    if (!trimmed) return;
    addWordToCollection(collectionId, trimmed);
    setNewEntry("");
  };
  const handleCreateList = () => {
    const trimmed = newList.trim();
    if (!trimmed) return;
    addCollection(trimmed);
    setNewList("");
    setShowNewList(false);
  };

  return (
    <div className="settings-page max-w-2xl">
      <header className="flex items-center gap-2">
        <button
          type="button"
          onClick={onBack}
          aria-label={t("settings.voice.dictionary.backToVoice")}
          className="settings-back-button inline-flex size-7 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon icon={ChevronLeftStandardIcon} className="size-4 rtl:rotate-180" />
        </button>
        <h1 className="font-heading text-xl font-semibold">
          {t("settings.voice.title")}
        </h1>
      </header>

      <div className="flex flex-col gap-1">
        <h2 className="settings-heading text-sm font-semibold">
          {t("settings.voice.dictionary.sectionTitle")}
        </h2>
        <p className="text-xs text-muted-foreground">
          {t("settings.voice.dictionary.sectionDescription")}
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        {collections.map((collection) => (
          <button
            key={collection.id}
            type="button"
            onClick={() => {
              setActiveCollectionId(collection.id);
              setShowAll(false);
            }}
            aria-label={t("settings.voice.dictionary.listLabel")}
            className={cn(
              "rounded-full px-3 py-1 text-xs font-medium transition-colors",
              collection.id === collectionId
                ? "bg-primary text-primary-foreground"
                : "bg-muted text-muted-foreground hover:text-foreground",
            )}
          >
            {collection.name}
          </button>
        ))}
        {showNewList ? (
          <div className="flex items-center gap-1.5">
            <Input
              value={newList}
              onChange={(e) => setNewList(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleCreateList();
                }
              }}
              placeholder={t("settings.voice.dictionary.newListPlaceholder")}
              aria-label={t("settings.voice.dictionary.newList")}
              className="h-7 w-36 text-xs"
            />
            <Button
              variant="outline"
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={handleCreateList}
              disabled={!newList.trim()}
            >
              {t("settings.voice.dictionary.create")}
            </Button>
          </div>
        ) : (
          <Button
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-xs text-muted-foreground"
            onClick={() => setShowNewList(true)}
          >
            <HugeiconsIcon icon={PlusSignIcon} className="mr-1 size-3" />
            {t("settings.voice.dictionary.newList")}
          </Button>
        )}
        {active && !active.isDefault ? (
          <Button
            variant="ghost"
            size="icon"
            className="size-7 text-muted-foreground hover:text-destructive"
            aria-label={t("settings.voice.dictionary.deleteList")}
            onMouseDown={(e) => e.preventDefault()}
            onClick={onceOnDoubleClick(() => removeCollection(active.id))}
          >
            <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
          </Button>
        ) : null}
      </div>

      <div className="flex items-center gap-2">
        <Input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder={t("settings.voice.dictionary.searchPlaceholder")}
          aria-label={t("settings.voice.dictionary.searchPlaceholder")}
          className="h-8 flex-1 text-sm"
        />
        <span className="shrink-0 text-ui-11 tabular-nums text-muted-foreground">
          {t("settings.voice.dictionary.wordCount", { count: words.length })}
        </span>
      </div>

      <div className="flex items-center gap-2">
        <Input
          value={newEntry}
          onChange={(e) => setNewEntry(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !isImeKey(e.nativeEvent)) {
              e.preventDefault();
              handleAddEntry();
            }
          }}
          placeholder={t("settings.voice.dictionary.entryPlaceholder")}
          className="h-8 flex-1 text-sm"
          aria-label={t("settings.voice.dictionary.newEntryAria")}
        />
        <Button
          variant="outline"
          size="sm"
          className="shrink-0"
          onClick={handleAddEntry}
          disabled={!newEntry.trim()}
        >
          <HugeiconsIcon icon={PlusSignIcon} className="mr-1.5 size-3.5" />
          {t("settings.voice.dictionary.addEntry")}
        </Button>
      </div>

      <div className="flex flex-col">
        {visible.map((entry, index) => (
          <div key={index} className="flex items-center gap-2 py-1">
            <Input
              value={entry}
              onChange={(e) =>
                updateWordInCollection(collectionId, index, e.target.value)
              }
              // Tabbing to remove must not commit-splice first, which deletes the wrong entry.
              onBlur={(e) => {
                if (
                  e.relatedTarget instanceof HTMLElement &&
                  e.relatedTarget.dataset.removeIndex === String(index)
                ) {
                  return;
                }
                commitWordInCollection(collectionId, index);
              }}
              className="h-8 flex-1 text-sm"
              aria-label={t("settings.voice.dictionary.entryAria", {
                index: index + 1,
              })}
            />
            <Button
              variant="ghost"
              size="icon"
              className="size-8 shrink-0 text-muted-foreground hover:text-destructive"
              data-remove-index={index}
              // Prevent blur on an empty input, which would splice this row and delete the next.
              onMouseDown={(e) => e.preventDefault()}
              onClick={onceOnDoubleClick(() =>
                removeWordFromCollection(collectionId, index),
              )}
              aria-label={t("settings.voice.dictionary.removeEntryAria", {
                index: index + 1,
              })}
            >
              <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
            </Button>
          </div>
        ))}
        {filtered.length === 0 ? (
          <p className="py-3 text-xs text-muted-foreground">
            {search.trim()
              ? t("settings.voice.dictionary.noMatches")
              : t("settings.voice.dictionary.empty")}
          </p>
        ) : null}
        {!showAll && filtered.length > VISIBLE_LIMIT ? (
          <Button
            variant="ghost"
            size="sm"
            className="mt-1 self-start text-xs text-muted-foreground"
            onClick={() => setShowAll(true)}
          >
            {t("settings.voice.dictionary.showMore", {
              count: filtered.length - VISIBLE_LIMIT,
            })}
          </Button>
        ) : null}
      </div>
    </div>
  );
}
