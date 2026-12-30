// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FilmRoll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import type { LibraryItem } from "@/features/library/api";
import { useLibraryStore } from "@/features/library/store";
import { joinWithPrevious } from "./join-clips";

export function JoinBeforeMenuItem({ item, label }: { item: LibraryItem; label: string }) {
  const before = item.media?.continuedFrom;
  const there = useLibraryStore((s) => Boolean(before) && s.items.some(({ id }) => id === `video:${before}`));
  return there ? (
    <DropdownMenuItem onClick={() => joinWithPrevious(item)}>
      <HugeiconsIcon icon={FilmRoll01Icon} strokeWidth={1.75} className="size-icon" />
      {label}
    </DropdownMenuItem>
  ) : null;
}
