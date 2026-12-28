// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";
import { FieldLabel } from "./field";
import { insertSectionTag, sectionTags } from "../music/music-policy";
import type { MusicModeRule } from "../music/music-types";
import { WriteField } from "../simple/box";
import { SOFT } from "../simple/look";

export function LyricsEditor({
  id,
  value,
  onChange,
  sectionCase,
  placeholder,
}: {
  id: string;
  value: string;
  onChange: (next: string) => void;
  sectionCase: MusicModeRule["section_case"];
  placeholder: string;
}) {
  const field = useRef<HTMLTextAreaElement>(null);
  const inserted = useRef(false);
  const insert = (tag: string) => {
    const cursor = field.current?.selectionStart ?? value.length;
    const next = insertSectionTag(value, cursor, tag);
    inserted.current = true;
    onChange(next.text);
    // Move the caret once React has written the value.
    requestAnimationFrame(() => {
      field.current?.focus();
      field.current?.setSelectionRange(next.cursor, next.cursor);
    });
  };
  return (
    <div className="simple-in grid gap-1.5 rounded-[20px] bg-wash-4 p-3">
      <div className="flex items-center justify-between gap-3 pl-1.5">
        <FieldLabel htmlFor={id} className="text-ui-13 text-muted-foreground">
          Lyrics
        </FieldLabel>
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              title="Tags such as [verse] and [chorus] shape the song"
              className={cn(SOFT, "h-8 text-ui-13 [&_svg]:size-4")}
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} />
              Section
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="end"
            className="create-menu w-auto min-w-44"
            onCloseAutoFocus={(event) => {
              if (inserted.current) event.preventDefault();
              inserted.current = false;
            }}
          >
            {sectionTags(sectionCase).map((section) => (
              <DropdownMenuItem
                key={section.tag}
                onSelect={() => insert(section.tag)}
              >
                {section.name}
                <span className="ms-auto text-muted-foreground">
                  {section.tag}
                </span>
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
      <WriteField
        id={id}
        label="Lyrics"
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        handle={field}
        className="text-ui-16"
      />
    </div>
  );
}
