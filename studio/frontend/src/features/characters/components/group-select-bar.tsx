// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { Cancel01Icon, UserGroupIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { Character } from "../types";
import { Portrait } from "./portrait";

export function GroupSelectBar({
  selected,
  starting,
  deleting,
  onStart,
  onDelete,
  onClear,
}: {
  selected: Character[];
  starting: boolean;
  deleting: boolean;
  onStart: () => void;
  onDelete: () => void;
  onClear: () => void;
}) {
  const t = useT();
  return (
    <div
      data-floating-bar={true}
      className="pointer-events-none sticky bottom-6 z-20 mt-8 flex justify-center"
    >
      <div className="glass-card pointer-events-auto flex w-max max-w-full items-center gap-2 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden [&>*]:shrink-0 rounded-full bg-sidebar py-2 pl-6 pr-2 text-sidebar-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] dark:shadow-[0_8px_28px_-6px_var(--background)]">
        <span
          className="mr-1 whitespace-nowrap text-sm font-medium"
          aria-live="polite"
        >
          {selected.length === 0
            ? t("characters.groupNeedsTwo")
            : t("characters.selectedCount", { count: selected.length })}
        </span>
        <div className="mr-1 flex -space-x-2 max-sm:hidden">
          {selected.slice(0, 5).map((character) => (
            <Portrait
              key={character.id}
              subject={character}
              className="size-7 rounded-full text-[0.8rem] ring-2 ring-sidebar"
            />
          ))}
        </div>
        <Button
          variant="dark"
          className="rounded-full"
          disabled={selected.length < 2 || starting}
          title={
            selected.length < 2 ? t("characters.groupNeedsTwo") : undefined
          }
          onClick={onStart}
        >
          <HugeiconsIcon
            icon={UserGroupIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
          {t("characters.startGroupChat")}
        </Button>
        <button
          type="button"
          disabled={selected.length === 0 || deleting}
          onClick={onDelete}
          className="flex items-center gap-2 whitespace-nowrap rounded-full bg-destructive/10 px-3 py-2 text-sm font-medium text-destructive outline-none transition-colors hover:bg-destructive/15 focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
        >
          <HugeiconsIcon
            icon={TrashIcon}
            strokeWidth={1.75}
            className="size-4"
          />
          {t("common.delete")}
        </button>
        <button
          type="button"
          aria-label={t("characters.clearSelection")}
          title={t("characters.clearSelection")}
          onClick={onClear}
          className="flex size-9 items-center justify-center rounded-full outline-none transition-colors hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon
            icon={Cancel01Icon}
            strokeWidth={1.75}
            className="size-5"
          />
        </button>
      </div>
    </div>
  );
}
