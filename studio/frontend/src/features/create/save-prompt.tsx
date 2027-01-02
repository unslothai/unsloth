// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect } from "react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { PromptEntry, PromptKind } from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { BookmarkIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

import {
  promptKindOf,
  savePromptOf,
  useSavedPrompt,
  useSavedPrompts,
} from "./saved-prompts";

export function SavePromptButton({
  text,
  kind,
  item,
  savedEntry,
  className,
}: {
  text: string;
  kind: PromptKind;
  item?: LibraryItem;
  savedEntry?: PromptEntry;
  className?: string;
}) {
  const { saved, toggle } = useSavedPrompt(text, item, savedEntry);
  const loaded = useSavedPrompts((s) => s.loaded);
  useEffect(() => {
    if (!loaded) void useSavedPrompts.getState().load();
  }, [loaded]);
  const label = saved ? "Remove from saved prompts" : "Save prompt";
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          data-saved={saved || undefined}
          onClick={() => void toggle(kind)}
          className={cn(
            "grid size-8 shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring data-saved:text-control-accent",
            className,
          )}
        >
          <HugeiconsIcon
            icon={BookmarkIcon}
            strokeWidth={1.75}
            className={cn("size-icon", saved && "[&_path]:fill-current")}
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

export function SavePromptMenuItem({ item }: { item: LibraryItem }) {
  if (promptKindOf(item) === null) return null;
  return (
    <DropdownMenuItem onClick={() => void savePromptOf(item)}>
      <HugeiconsIcon
        icon={BookmarkIcon}
        strokeWidth={1.75}
        className="size-icon"
      />
      Save prompt
    </DropdownMenuItem>
  );
}
