// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { UserGroupIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { Character } from "../types";
import { Portrait } from "./portrait";

export function GroupSelectBar({
  selected,
  starting,
  onStart,
}: {
  selected: Character[];
  starting: boolean;
  onStart: () => void;
}) {
  const t = useT();
  return (
    <div data-floating-bar={true} className="pointer-events-none sticky bottom-6 z-20 mt-8 flex justify-center">
      <div className="glass-card pointer-events-auto flex w-max max-w-full items-center gap-3 rounded-full bg-sidebar py-2 pl-6 pr-2 text-sidebar-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] dark:shadow-[0_8px_28px_-6px_var(--background)]">
        <span className="whitespace-nowrap text-sm font-medium">
          {selected.length < 2
            ? t("characters.groupNeedsTwo")
            : t("characters.selectedCount", { count: selected.length })}
        </span>
        <div className="flex -space-x-2">
          {selected.slice(0, 5).map((character) => (
            <Portrait
              key={character.id}
              subject={character}
              className="size-7 rounded-full text-[0.8rem] ring-2 ring-sidebar"
            />
          ))}
        </div>
        <Button variant="dark" className="rounded-full" disabled={selected.length < 2 || starting} onClick={onStart}>
          <HugeiconsIcon icon={UserGroupIcon} strokeWidth={1.75} className="size-icon" />
          {t("characters.startGroupChat")}
        </Button>
      </div>
    </div>
  );
}
