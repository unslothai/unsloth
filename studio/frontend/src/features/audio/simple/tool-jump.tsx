// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  GridViewIcon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useRef, useState } from "react";

import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { ALL_AUDIO_TOOLS, type AudioIntentId } from "./tools";

const IS_MAC =
  typeof navigator !== "undefined" &&
  /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent);

export function ToolJump({
  active,
  current,
  onPick,
}: {
  active: boolean;
  current: AudioIntentId;
  onPick: (id: AudioIntentId) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const keyboardNavRef = useRef(false);

  if (!active && open) {
    setOpen(false);
  }

  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.isComposing ||
        event.key === "Process" ||
        event.keyCode === 229 ||
        event.repeat
      ) {
        return;
      }
      if (event.altKey || event.shiftKey) return;
      const mod = IS_MAC
        ? event.metaKey && !event.ctrlKey
        : event.ctrlKey && !event.metaKey;
      if (!mod) return;
      const isK = /^[a-z]$/i.test(event.key)
        ? event.key.toLowerCase() === "k"
        : event.code === "KeyK";
      if (!isK) return;
      if (!open && typeof document !== "undefined") {
        if (
          typeof document.querySelector === "function" &&
          document.querySelector(
            '[role="dialog"], [role="alertdialog"], [data-slot="dialog-content"], [data-slot="alert-dialog-content"]',
          )
        ) {
          return;
        }
        const focused = document.activeElement as HTMLElement | null;
        if (focused && typeof focused.tagName === "string") {
          const inTextField =
            focused.tagName === "INPUT" ||
            focused.tagName === "TEXTAREA" ||
            focused.tagName === "SELECT" ||
            Boolean(focused.isContentEditable);
          if (
            inTextField &&
            (typeof focused.closest !== "function" ||
              !focused.closest('[data-testid="audio-composer"]'))
          ) {
            return;
          }
        }
      }
      event.preventDefault();
      event.stopPropagation();
      setOpen((was) => {
        if (!was) {
          setQuery("");
          setCursor(0);
        }
        return !was;
      });
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [active, open]);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return ALL_AUDIO_TOOLS;
    return ALL_AUDIO_TOOLS.filter((tool) =>
      [tool.name, tool.label, tool.description, tool.keywords ?? ""]
        .join(" ")
        .toLowerCase()
        .includes(q),
    );
  }, [query]);

  const safeCursor =
    matches.length === 0 ? -1 : Math.min(cursor, matches.length - 1);

  useEffect(() => {
    if (!open || !keyboardNavRef.current || safeCursor < 0) return;
    keyboardNavRef.current = false;
    const items = listRef.current?.querySelectorAll<HTMLButtonElement>(
      '[data-tool-jump-item="true"]',
    );
    items?.[safeCursor]?.scrollIntoView({ block: "nearest" });
  }, [open, safeCursor, cursor]);

  const choose = (id: AudioIntentId) => {
    setOpen(false);
    setQuery("");
    onPick(id);
  };

  const trimmedQuery = query.trim();

  return (
    <>
      <button
        type="button"
        onClick={() => {
          setQuery("");
          setCursor(0);
          setOpen(true);
        }}
        aria-label="All audio tools"
        title={`All audio tools (${IS_MAC ? "⌘K" : "Ctrl+K"})`}
        className="inline-flex min-h-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-wash-5 py-1 ps-3 pe-2.5 text-ui-13 font-medium text-muted-foreground outline-none transition-colors [-webkit-tap-highlight-color:transparent] hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring @max-[30rem]/header:size-[calc(34px*var(--ui-space-scale,1))] @max-[30rem]/header:justify-center @max-[30rem]/header:px-0"
      >
        <HugeiconsIcon
          icon={GridViewIcon}
          strokeWidth={1.8}
          className="size-3.5 shrink-0"
        />
        <span className="@max-[30rem]/header:hidden">All tools</span>
        <kbd className="rounded-md border border-transparent bg-card px-1.5 py-0.5 font-sans text-ui-11 leading-none text-muted-foreground shadow-[0_0_0_1px_oklch(0_0_0/0.06),0_1px_2px_oklch(0_0_0/0.05)] dark:shadow-[0_0_0_1px_oklch(1_0_0/0.08)] @max-[36rem]/header:hidden">
          {IS_MAC ? "⌘K" : "Ctrl+K"}
        </kbd>
      </button>

      <Dialog open={active && open} onOpenChange={setOpen}>
        <DialogContent
          showCloseButton={false}
          aria-describedby={undefined}
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            inputRef.current?.focus();
          }}
          className="grid-cols-1 grid-rows-[auto_minmax(0,1fr)] content-start gap-0 overflow-hidden sm:rounded-[24px] border border-transparent bg-popover p-0 shadow-[var(--popup-shadow)] sm:max-w-[min(calc(30rem*var(--ui-space-scale,1)),calc(100%-2rem))]"
        >
          <DialogTitle className="sr-only">Jump to an audio tool</DialogTitle>
          <div className="flex min-w-0 items-center gap-2.5 border-b border-border ps-4 pe-2.5 py-2.5">
            <HugeiconsIcon
              icon={Search01Icon}
              strokeWidth={1.8}
              className="size-4 shrink-0 text-muted-foreground"
            />
            <input
              ref={inputRef}
              type="search"
              maxLength={200}
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                setCursor(0);
              }}
              onKeyDown={(event) => {
                if (
                  event.nativeEvent.isComposing ||
                  event.key === "Process" ||
                  event.keyCode === 229
                ) {
                  return;
                }
                if (event.key === "ArrowDown" && matches.length > 0) {
                  event.preventDefault();
                  keyboardNavRef.current = true;
                  setCursor((prev) => (prev + 1) % matches.length);
                } else if (event.key === "ArrowUp" && matches.length > 0) {
                  event.preventDefault();
                  keyboardNavRef.current = true;
                  setCursor(
                    (prev) => (prev - 1 + matches.length) % matches.length,
                  );
                } else if (event.key === "Enter" && safeCursor >= 0) {
                  event.preventDefault();
                  choose(matches[safeCursor].id);
                }
              }}
              placeholder="Jump to any audio tool (podcast, story, stems, clone…)"
              aria-label="Filter audio tools"
              className="min-w-0 flex-1 bg-transparent text-ui-15 text-foreground outline-none placeholder:text-muted-foreground [&::-webkit-search-cancel-button]:hidden"
            />
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close"
              className="grid size-8 shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.9} className="size-4" />
            </button>
          </div>
          <div
            ref={listRef}
            className="grid max-h-[min(24rem,60dvh)] grid-cols-1 content-start gap-0.5 overflow-x-hidden overflow-y-auto overscroll-contain p-2 max-sm:max-h-none"
          >
            {matches.length === 0 ? (
              <p className="px-3 py-6 text-center text-ui-14 text-muted-foreground [overflow-wrap:anywhere]">
                {trimmedQuery
                  ? `No audio tools match “${trimmedQuery}”.`
                  : "No audio tools available."}
              </p>
            ) : (
              matches.map((tool, index) => {
                const selected = tool.id === current;
                const highlighted = index === safeCursor;
                const description = tool.description.trim();
                return (
                  <button
                    key={tool.id}
                    type="button"
                    data-tool-jump-item="true"
                    aria-current={selected ? "page" : undefined}
                    onMouseEnter={() => setCursor(index)}
                    onClick={() => choose(tool.id)}
                    className={cn(
                      "flex w-full min-w-0 cursor-pointer items-center gap-3 rounded-[16px] px-3 py-2 text-start outline-none transition-colors [-webkit-tap-highlight-color:transparent] focus-visible:ring-2 focus-visible:ring-ring",
                      highlighted
                        ? "bg-wash-8 text-foreground"
                        : selected
                          ? "bg-wash-6 text-foreground"
                          : "text-foreground hover:bg-wash-6",
                    )}
                  >
                    <HugeiconsIcon
                      icon={tool.icon}
                      strokeWidth={1.8}
                      className="size-4.5 shrink-0 text-foreground"
                    />
                    <span className="min-w-0 flex-1">
                      <span
                        dir="auto"
                        title={tool.name}
                        className="block truncate text-ui-14 font-medium"
                      >
                        {tool.name}
                      </span>
                      {description && (
                        <span
                          dir="auto"
                          title={description}
                          className="block truncate text-ui-12p5 text-muted-foreground"
                        >
                          {description}
                        </span>
                      )}
                    </span>
                    {selected && (
                      <span className="shrink-0 whitespace-nowrap rounded-full bg-wash-8 px-2 py-0.5 text-ui-11 font-medium text-muted-foreground">
                        Open
                      </span>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
