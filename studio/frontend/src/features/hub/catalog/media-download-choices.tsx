// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { formatDownloadBytes } from "../download-manager/required-assets";

export interface MediaDownloadChoice {
  label: string;
  hint: string;
  /** Null when Hugging Face did not tell it. */
  bytes: number | null;
  start: () => void;
}

/** The larger downloads of a repository whose Download button fetches only what this computer needs. */
export function MediaDownloadChoices({
  repoId,
  needed,
  repository,
  readDense,
  disabled,
}: {
  repoId: string;
  /** Null while Studio cannot tell what this computer needs. */
  needed: MediaDownloadChoice | null;
  repository: MediaDownloadChoice;
  /** The 16-bit files, asked when the menu opens; null when they are no other download. */
  readDense: (() => Promise<MediaDownloadChoice | null>) | null;
  disabled: boolean;
}) {
  const [dense, setDense] = useState<MediaDownloadChoice | null>(null);
  const choices = [...(needed ? [needed] : []), ...(dense ? [dense] : []), repository];
  return (
    <DropdownMenu
      onOpenChange={(open) => {
        if (open) void readDense?.().then(setDense, () => setDense(null));
      }}
    >
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          disabled={disabled}
          aria-label={`Other downloads of ${repoId}`}
          className="mr-1 inline-flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground data-[state=open]:bg-muted"
        >
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="size-3.5" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent side="bottom" align="end" className="unsloth-plus-menu w-72">
        {choices.map((choice) => (
          <DropdownMenuItem key={choice.label} onSelect={choice.start}>
            <span className="flex min-w-0 flex-1 flex-col">
              <span>{choice.label}</span>
              <span className="text-xs text-muted-foreground">{choice.hint}</span>
            </span>
            <span className="ml-3 shrink-0 self-start tabular-nums text-muted-foreground">
              {choice.bytes ? formatDownloadBytes(choice.bytes) : "Size not known"}
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
