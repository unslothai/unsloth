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
  KIND_ICON_CLASS,
  KIND_ICONS,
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

/** "Dec 13, 7:33 AM"; the year only when it is not this one. */
function fileTime(ts: number, locale: string): string {
  if (!Number.isFinite(ts)) return "";
  const date = new Date(ts);
  return new Intl.DateTimeFormat(locale, {
    month: "short",
    day: "numeric",
    year: date.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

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
          setItems(library.items.filter((item) => !item.model));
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
    const search = query.trim().toLocaleLowerCase();
    return items
      .filter((item) =>
        `${item.name} ${item.fileName ?? ""}`
          .toLocaleLowerCase()
          .includes(search),
      )
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, 200);
  }, [items, query]);

  const select = async (item: LibraryItem) => {
    if (pending || !valid()) return;
    setPending(true);
    setError(null);
    try {
      if (item.sizeBytes !== null && item.sizeBytes > attachmentLimit(item))
        throw new LibraryFileTooLarge(item.name);
      if ((await attach.current?.(item)) && valid()) onClose();
    } catch (cause) {
      if (valid())
        setError(
          cause instanceof LibraryFileTooLarge
            ? t("library.toast.tooLargeOne", { name: item.name })
            : cause instanceof Error
              ? cause.message
              : String(cause),
        );
    } finally {
      if (mounted.current) setPending(false);
    }
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      {/* An outlined search, then roomy rows: the file's type, name and date. */}
      <DialogContent className="flex max-h-[min(85dvh,46rem)] flex-col gap-5 sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>Add from Library</DialogTitle>
          <DialogDescription className="sr-only">
            Choose a saved file to attach to this message.
          </DialogDescription>
        </DialogHeader>
        <Command
          shouldFilter={false}
          className="flex min-h-0 flex-1 flex-col bg-transparent [&_[data-slot=command-input-wrapper]]:pb-3 [&_[data-slot=input-group]]:h-11 [&_[data-slot=input-group]]:rounded-full [&_[data-slot=input-group]]:border [&_[data-slot=input-group]]:border-border [&_[data-slot=input-group]]:bg-transparent [&_[data-slot=input-group]]:px-1.5 [&_[data-slot=command-input]]:text-ui-15"
        >
          <CommandInput
            placeholder="Search Library"
            value={query}
            onValueChange={setQuery}
            disabled={pending}
          />
          <CommandList aria-label="Library files" className="max-h-none min-h-0 flex-1 scroll-py-2">
            {loading || pending ? (
              <Spinner
                className="mx-auto my-6 size-5"
                label={pending ? "Attaching file" : "Loading Library"}
              />
            ) : null}
            {!loading && !pending ? (
              <CommandEmpty className="py-10 text-center text-ui-14 text-muted-foreground">
                {query.trim() ? `No results for "${query.trim()}"` : "Files you save or generate show up here."}
              </CommandEmpty>
            ) : null}
            {results.map((item) => {
              const kind = fileKind(item);
              return (
                <CommandItem
                  key={item.id}
                  value={item.id}
                  disabled={pending}
                  onSelect={() => {
                    void select(item);
                  }}
                  // A hairline between rows, hidden around the highlighted one.
                  className="relative gap-3.5 rounded-xl px-3 py-2.5 after:pointer-events-none after:absolute after:inset-x-3 after:bottom-0 after:h-px after:bg-border/60 last:after:hidden data-selected:after:hidden"
                >
                  <span className="flex size-10 shrink-0 items-center justify-center rounded-lg border border-border/80">
                    <HugeiconsIcon
                      icon={KIND_ICONS[kind]}
                      strokeWidth={1.75}
                      className={cn("size-[calc(18px*var(--ui-space-scale,1))]", KIND_ICON_CLASS[kind])}
                    />
                  </span>
                  <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="truncate text-ui-15 text-foreground">{item.name}</span>
                    <span className="truncate text-ui-13 text-muted-foreground">
                      {fileTime(item.updatedAt, locale)}
                      {item.source === "generated" ? ` · ${t("library.toolbar.generated")}` : null}
                    </span>
                  </span>
                </CommandItem>
              );
            })}
          </CommandList>
        </Command>
        {error ? (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
