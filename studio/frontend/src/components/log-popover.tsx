// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A live log behind a button. It floats at a fixed size, so new lines never move the page.

import { LogPane } from "@/components/log-pane";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";

export function LogPopover({
  text,
  showLabel,
  hideLabel,
}: {
  /** The whole log as one string; lines joined with "\n". */
  text: string;
  showLabel: string;
  hideLabel: string;
}): ReactElement {
  const [open, setOpen] = useState(false);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          variant="ghost"
          size="sm"
          className="h-7 rounded-full px-2.5 text-ui-11 text-muted-foreground"
        >
          {open ? hideLabel : showLabel}
          <HugeiconsIcon
            icon={ArrowDown01Icon}
            strokeWidth={1.75}
            className={cn("size-3.5 transition-transform", open && "rotate-180")}
          />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        // The button sits in the left column: opening rightwards keeps the sidebar clear.
        align="start"
        sideOffset={8}
        collisionPadding={16}
        // Focus the panel, not its first button, whose tooltip would pop up.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
        className="w-[min(44rem,calc(100vw-2rem))] p-2"
      >
        <LogPane text={text} className="h-[min(20rem,45vh)]" />
      </PopoverContent>
    </Popover>
  );
}
