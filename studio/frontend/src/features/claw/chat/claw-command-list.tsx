// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type { ReactElement } from "react";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { ClawCommand } from "../commands";

/** "/run NAME": a command as it is typed, its argument word in the reader's language. */
function commandUsage(item: ClawCommand, t: ReturnType<typeof useT>): string {
  if (!item.arg) return item.command;
  const arg = "key" in item.arg ? t(`claw.commands.${item.arg.key}` as TranslationKey) : item.arg.text;
  return `${item.command} ${arg}`;
}

/** The claw's commands with what each does; a row fills the composer when `onPick` is given. */
export function ClawCommandList({
  commands,
  onPick,
}: {
  commands: readonly ClawCommand[];
  onPick?: (item: ClawCommand) => void;
}): ReactElement {
  const t = useT();
  return (
    <ul className="flex flex-col" data-claw-commands="">
      {commands.map((item) => {
        const body = (
          <>
            <code className="shrink-0 font-mono text-ui-13 text-foreground sm:w-40">{commandUsage(item, t)}</code>
            <span className="min-w-0 flex-1 text-ui-13 text-muted-foreground">
              {t(`claw.commands.${item.key}` as TranslationKey)}
            </span>
          </>
        );
        return (
          <li key={item.command}>
            {onPick ? (
              <button
                type="button"
                // Keeps the composer focused, so the caret stays where the command was written.
                onMouseDown={(event) => event.preventDefault()}
                onClick={() => onPick(item)}
                className={cn(
                  "flex w-full cursor-pointer flex-col gap-0.5 rounded-md px-2 py-1.5 sm:rounded-full sm:px-3 text-left transition-colors hover:bg-accent hover:text-accent-foreground sm:flex-row sm:items-baseline sm:gap-3",
                )}
              >
                {body}
              </button>
            ) : (
              <div className="flex flex-col gap-0.5 px-2 py-0.5 sm:flex-row sm:items-baseline sm:gap-3">{body}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}
