// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import {
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Command,
  CommandEmpty,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Spinner } from "@/components/ui/spinner";
import { getAuthSessionEpoch } from "@/features/auth";
import {
  createLibraryComposerAttachment,
  fileKind,
  getLibrary,
  libraryItemFile,
  LibraryAttachmentTargetContext,
  LibraryFileTooLarge,
  type LibraryItem,
} from "@/features/library";
import { MAX_AUDIO_SIZE } from "@/lib/audio-utils";
import { MAX_VIDEO_SIZE } from "@/lib/video-utils";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { GridViewIcon, LeftToRightListBulletIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/ui/button";
import { CardSelectionProvider } from "@/features/library/components/card-selection";
import { LibraryActionsProvider, type LibraryActions } from "@/features/library/actions-context";
import { ItemCard, ItemTile } from "@/features/library/components/library-cards";
import {
  getPlayback,
  stopLibraryAudio,
  stopLibraryAudioUnlessShown,
} from "@/features/library/audio-playback";
import {
  createHaystackCache,
  haystackHasTerms,
  searchTerms,
} from "@/lib/search-match";
import { searchNames } from "@/features/library/shown-name";
import { ListScrollbar } from "@/components/assistant-ui/composer-model-picker/list-scrollbar";
import "./library-attachment-picker.css";

function fileTime(ts: number, locale: string): string {
  if (!Number.isFinite(ts)) return "";
  const date = new Date(ts);
  const day = new Intl.DateTimeFormat(locale, {
    month: "short",
    day: "numeric",
    year: date.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
  }).format(date);
  const time = new Intl.DateTimeFormat(locale, { hour: "numeric", minute: "2-digit" }).format(date);
  return `${day}, ${time}`;
}

const VIEW_KEY = "unsloth_library_picker_view";
type PickerView = "grid" | "list";

function readView(): PickerView {
  try {
    return localStorage.getItem(VIEW_KEY) === "list" ? "list" : "grid";
  } catch {
    return "grid";
  }
}

const noop = () => {};

function attachmentLimit(item: LibraryItem): number {
  const kind = fileKind(item);
  if (kind === "audio") return MAX_AUDIO_SIZE;
  if (kind === "video") return MAX_VIDEO_SIZE;
  return kind === "image" ||
    kind === "code" ||
    kind === "web" ||
    item.textOnly ||
    item.contentType.startsWith("text/")
    ? 20 * 1024 * 1024
    : 50 * 1024 * 1024;
}

const NO_FOLDERS: LibraryActions["folders"] = [];
const MAX_RESULTS = 200;
const itemHaystack = createHaystackCache<LibraryItem>((item) =>
  item.fileName && item.fileName !== item.name
    ? [...searchNames(item), item.fileName]
    : searchNames(item),
);

export function LibraryAttachmentPicker({ onClose }: { onClose: () => void }) {
  const t = useT();
  const locale = useLocale();
  const aui = useAui();
  const target = useContext(LibraryAttachmentTargetContext);
  const currentTarget = useRef(target);
  useLayoutEffect(() => {
    currentTarget.current = target;
  }, [target]);
  const [origin] = useState(() => ({ target, session: getAuthSessionEpoch() }));
  const mounted = useRef(true);
  const [items, setItems] = useState<LibraryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<PickerView>(readView);
  const list = useRef<HTMLDivElement>(null);
  const toggleView = () => {
    const next = view === "grid" ? "list" : "grid";
    setView(next);
    try {
      localStorage.setItem(VIEW_KEY, next);
    } catch {
      // Storage blocked: the choice lasts until the picker closes.
    }
  };
  const valid = useCallback(
    () =>
      mounted.current &&
      currentTarget.current === origin.target &&
      getAuthSessionEpoch() === origin.session,
    [origin],
  );

  useEffect(() => {
    mounted.current = true;
    let cancelled = false;
    void getLibrary()
      .then((library) => {
        if (!cancelled && getAuthSessionEpoch() === origin.session)
          setItems(
            library.items
              .filter((item) => !item.model)
              .sort((a, b) => b.updatedAt - a.updatedAt),
          );
      })
      .catch((cause: unknown) => {
        if (!cancelled)
          setError(cause instanceof Error ? cause.message : String(cause));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      mounted.current = false;
    };
  }, [origin.session]);

  useEffect(() => {
    if (target === null || target !== origin.target) onClose();
  }, [target, origin.target, onClose]);

  const attach = useRef<((item: LibraryItem) => Promise<boolean>) | null>(null);
  useEffect(() => {
    attach.current = createLibraryComposerAttachment<LibraryItem>({
      getTarget: () => currentTarget.current,
      getSession: getAuthSessionEpoch,
      isEditing: () => valid() && aui.composer().getState().isEditing,
      read: (item) => libraryItemFile(item, attachmentLimit(item)),
      add: (file) => aui.composer().addAttachment(file),
    });
  }, [aui, valid]);

  const results = useMemo(() => {
    const terms = searchTerms(query);
    if (terms.length === 0) {
      return items.slice(0, MAX_RESULTS);
    }
    const matched: LibraryItem[] = [];
    for (const item of items) {
      if (!haystackHasTerms(itemHaystack(item), terms)) {
        continue;
      }
      matched.push(item);
      if (matched.length === MAX_RESULTS) {
        break;
      }
    }
    return matched;
  }, [items, query]);

  const [before] = useState(() => getPlayback().track?.id);
  const startedHere = useCallback(() => getPlayback().track?.id !== before, [before]);
  useEffect(() => () => void (startedHere() && stopLibraryAudio()), [startedHere]);
  useEffect(() => {
    if (!startedHere()) return;
    if (view !== "grid") stopLibraryAudio();
    else stopLibraryAudioUnlessShown(new Set(results.map((item) => item.id)));
  }, [view, results, startedHere]);

  const [chosen, setChosen] = useState<string[]>([]);
  const chosenSet = useMemo(() => new Set(chosen), [chosen]);
  // Frozen while attaching: the batch uses the selection it started with.
  const toggle = (id: string) => {
    if (pending) return;
    setChosen((current) =>
      current.includes(id) ? current.filter((key) => key !== id) : [...current, id],
    );
  };

  const attachChosen = async () => {
    const byId = new Map(items.map((item) => [item.id, item]));
    const picked = chosen.flatMap((id) => byId.get(id) ?? []);
    if (pending || !valid() || picked.length === 0) return;
    setPending(true);
    setError(null);
    let current: LibraryItem | null = null;
    try {
      // Sizes first, so a too-large file stops the batch before any is added.
      for (const item of picked) {
        current = item;
        if (item.sizeBytes !== null && item.sizeBytes > attachmentLimit(item))
          throw new LibraryFileTooLarge(item.name);
      }
      for (const item of picked) {
        current = item;
        if (!(await attach.current?.(item)) || !valid()) return;
        // Deselect once attached, so a retry cannot add it twice.
        setChosen((ids) => ids.filter((id) => id !== item.id));
      }
      onClose();
    } catch (cause) {
      if (valid())
        setError(
          cause instanceof LibraryFileTooLarge
            ? t("library.toast.tooLargeOne", { name: current?.name ?? "" })
            : cause instanceof Error
              ? cause.message
              : String(cause),
        );
    } finally {
      if (mounted.current) setPending(false);
    }
  };
  const cardSelection = {
    selection: new Set(chosen.map((id) => `item:${id}`)),
    toggle: (key: string) => toggle(key.replace(/^item:/, "")),
  };

  const pickActions: LibraryActions = {
    folders: NO_FOLDERS,
    openItem: (item) => toggle(item.id),
    openFolder: noop,
    chatAbout: noop,
    editImage: noop,
    makeVideo: noop,
    toggleFavorite: noop,
    download: noop,
    rename: noop,
    moveTo: noop,
    moveToNewFolder: noop,
    remove: noop,
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent className="library-pick flex max-h-[min(85dvh,46rem)] flex-col gap-5 rounded-[calc(24px*var(--ui-space-scale,1))] pr-[calc(24px*var(--ui-space-scale,1))] pl-[calc(30px*var(--ui-space-scale,1))] pt-7 pb-0 sm:max-w-[calc(47rem*var(--ui-space-scale,1))]">
        <DialogHeader>
          <DialogTitle className="text-[calc(20px*var(--ui-space-scale,1))] font-semibold">Add from Library</DialogTitle>
          <DialogDescription className="sr-only">
            Choose a saved file to attach to this message.
          </DialogDescription>
        </DialogHeader>
        <Command
          shouldFilter={false}
          className="flex min-h-0 flex-1 flex-col overflow-visible bg-transparent [&_[data-slot=command-input-wrapper]]:pb-5 [&_[data-slot=input-group]]:h-10 [&_[data-slot=input-group]]:rounded-full [&_[data-slot=input-group]]:border [&_[data-slot=input-group]]:border-border [&_[data-slot=input-group]]:bg-transparent [&_[data-slot=input-group]]:px-1.5 [&_[data-slot=command-input]]:text-[calc(15px*var(--ui-space-scale,1))]"
        >
          <div className="flex items-start gap-2">
            <div className="min-w-0 flex-1">
              <CommandInput
                placeholder="Search Library"
                value={query}
                onValueChange={setQuery}
                disabled={pending}
              />
            </div>
            <button
              type="button"
              onClick={toggleView}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.stopPropagation();
              }}
              aria-label={view === "grid" ? t("library.toolbar.listView") : t("library.toolbar.gridView")}
              title={view === "grid" ? t("library.toolbar.list") : t("library.toolbar.grid")}
              className="flex size-10 shrink-0 items-center justify-center rounded-full text-foreground/75 transition-colors hover:bg-muted hover:text-foreground"
            >
              <HugeiconsIcon
                icon={view === "grid" ? LeftToRightListBulletIcon : GridViewIcon}
                strokeWidth={1.75}
                className="size-6"
              />
            </button>
          </div>
          <div className="library-pick-scroll relative flex min-h-0 flex-1 flex-col">
          <CommandList ref={list} aria-label="Library files" className="library-pick-list max-h-none min-h-0 flex-1 scroll-py-2">
            {loading || pending ? (
              <Spinner
                className="mx-auto my-6 size-5"
                label={pending ? "Attaching file" : "Loading Library"}
              />
            ) : null}
            {/* Not cmdk's empty state: grid cards are not cmdk items. */}
            {!loading && !pending && results.length === 0 ? (
              <CommandEmpty className="py-10 text-center text-ui-14 text-muted-foreground">
                {query.trim() ? `No results for "${query.trim()}"` : "Files you save or generate show up here."}
              </CommandEmpty>
            ) : null}
            {view === "grid" ? (
              <LibraryActionsProvider value={pickActions}>
                <CardSelectionProvider value={cardSelection}>
                {/* cmdk cancels Enter at its root; stop propagation so plain card buttons keep it. */}
                <div
                  className="grid grid-cols-2 gap-[calc(15px*var(--ui-space-scale,1))] p-px sm:grid-cols-3"
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.stopPropagation();
                  }}
                >
                  {results.map((item) => (
                    <ItemCard key={item.id} item={item} menu={false} square />
                  ))}
                </div>
                </CardSelectionProvider>
              </LibraryActionsProvider>
            ) : (
              results.map((item) => (
                <CommandItem
                  key={item.id}
                  value={item.id}
                  disabled={pending}
                  onSelect={() => toggle(item.id)}
                  aria-selected={chosenSet.has(item.id)}
                  className="group/pick-row relative cursor-pointer gap-3.5 rounded-xl px-3 py-2.5 after:pointer-events-none after:absolute after:inset-x-3 after:bottom-0 after:h-px after:bg-border/60 last:after:hidden data-selected:after:hidden"
                >
                  <ItemTile item={item} />
                  <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="truncate text-ui-15 text-foreground">{item.name}</span>
                    <span className="truncate text-ui-13 text-muted-foreground">
                      {fileTime(item.updatedAt, locale)}
                      {item.source === "generated" ? ` · ${t("library.toolbar.generated")}` : null}
                    </span>
                  </span>
                  <span
                    aria-hidden="true"
                    className={cn(
                      "flex size-[calc(19px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full transition-opacity",
                      chosenSet.has(item.id)
                        ? "bg-foreground text-background"
                        : "border-[1.5px] border-muted-foreground/60 opacity-0 group-hover/pick-row:opacity-100 group-data-selected/pick-row:opacity-100",
                    )}
                  >
                    {chosenSet.has(item.id) ? (
                      <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.5} className="size-[calc(12px*var(--ui-space-scale,1))]" />
                    ) : null}
                  </span>
                </CommandItem>
              ))
            )}
          </CommandList>
          {/* After the list, so they paint over its positioned cards. */}
          <div className="library-pick-fade" data-edge="top" aria-hidden="true" />
          <div className="library-pick-fade" data-edge="bottom" aria-hidden="true" />
          {/* Custom-drawn because a macOS overlay bar ignores ::-webkit-scrollbar. */}
          <ListScrollbar target={list} thumbClassName="library-pick-thumb" />
          </div>
        </Command>
        <div className="library-pick-footer flex items-center gap-3">
          <span className="flex-1 text-ui-15 text-muted-foreground">
            {chosen.length > 0 ? `${chosen.length} selected` : "Select files to add"}
          </span>
          <Button type="button" variant="ghost" className="h-auto px-[calc(16px*var(--ui-space-scale,1))] py-[calc(9px*var(--ui-space-scale,1))] text-ui-15" onClick={onClose}>
            Cancel
          </Button>
          <Button
            data-add-chosen=""
            type="button"
            variant="dark"
            className="h-auto px-[calc(16px*var(--ui-space-scale,1))] py-[calc(9px*var(--ui-space-scale,1))] text-ui-15"
            disabled={pending || chosen.length === 0}
            onClick={() => {
              void attachChosen();
            }}
          >
            Add to chat
          </Button>
        </div>
        {error ? (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
