// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Search01Icon } from "@hugeicons/core-free-icons";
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

  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOpen((was) => {
          if (!was) {
            setQuery("");
            setCursor(0);
          }
          return !was;
        });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [active]);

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

  const safeCursor = matches.length === 0 ? -1 : Math.min(cursor, matches.length - 1);

  const choose = (id: AudioIntentId) => {
    setOpen(false);
    setQuery("");
    onPick(id);
  };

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
        className="inline-flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-wash-5 ps-3 pe-2.5 text-ui-13 font-medium text-muted-foreground outline-none transition-colors [-webkit-tap-highlight-color:transparent] hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      >
        <HugeiconsIcon icon={Search01Icon} strokeWidth={1.8} className="size-3.5 shrink-0" />
        <span className="@max-[30rem]/header:hidden">All tools</span>
        <kbd className="rounded-md border border-transparent bg-card px-1.5 py-0.5 font-sans text-ui-11 leading-none text-muted-foreground shadow-[0_0_0_1px_oklch(0_0_0/0.06),0_1px_2px_oklch(0_0_0/0.05)] dark:shadow-[0_0_0_1px_oklch(1_0_0/0.08)] @max-[36rem]/header:hidden">
          {IS_MAC ? "⌘K" : "Ctrl+K"}
        </kbd>
      </button>

      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          aria-describedby={undefined}
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            inputRef.current?.focus();
          }}
          className="gap-0 overflow-hidden rounded-[24px]! border border-transparent bg-popover p-0 shadow-[var(--popup-shadow)] sm:max-w-[30rem]"
        >
          <DialogTitle className="sr-only">Jump to an audio tool</DialogTitle>
          <div className="flex items-center gap-2.5 border-b border-border px-4 py-3 pr-12">
            <HugeiconsIcon
              icon={Search01Icon}
              strokeWidth={1.8}
              className="size-4 shrink-0 text-muted-foreground"
            />
            <input
              ref={inputRef}
              type="search"
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                setCursor(0);
              }}
              onKeyDown={(event) => {
                if (event.key === "ArrowDown" && matches.length > 0) {
                  event.preventDefault();
                  setCursor((prev) => (prev + 1) % matches.length);
                } else if (event.key === "ArrowUp" && matches.length > 0) {
                  event.preventDefault();
                  setCursor((prev) => (prev - 1 + matches.length) % matches.length);
                } else if (event.key === "Enter" && safeCursor >= 0) {
                  event.preventDefault();
                  choose(matches[safeCursor].id);
                }
              }}
              placeholder="Jump to any audio tool (podcast, story, stems, clone…)"
              aria-label="Filter audio tools"
              className="w-full bg-transparent text-ui-15 text-foreground outline-none placeholder:text-muted-foreground"
            />
          </div>
          <div className="grid max-h-[min(24rem,60dvh)] gap-0.5 overflow-y-auto overscroll-contain p-2">
            {matches.length === 0 ? (
              <p className="px-3 py-6 text-center text-ui-14 text-muted-foreground">
                No audio tools match “{query.trim()}”.
              </p>
            ) : (
              matches.map((tool, index) => {
                const selected = tool.id === current;
                const highlighted = index === safeCursor;
                return (
                  <button
                    key={tool.id}
                    type="button"
                    aria-current={selected ? "page" : undefined}
                    onMouseEnter={() => setCursor(index)}
                    onClick={() => choose(tool.id)}
                    className={cn(
                      "flex w-full cursor-pointer items-center gap-3 rounded-[16px] px-3 py-2 text-left outline-none transition-colors [-webkit-tap-highlight-color:transparent] focus-visible:ring-2 focus-visible:ring-ring",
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
                      <span className="block truncate text-ui-14 font-medium">
                        {tool.name}
                      </span>
                      <span className="block truncate text-ui-12p5 text-muted-foreground">
                        {tool.description}
                      </span>
                    </span>
                    {selected && (
                      <span className="shrink-0 rounded-full bg-wash-8 px-2 py-0.5 text-ui-11 font-medium text-muted-foreground">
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
