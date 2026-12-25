// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";
import { insertSectionTag, sectionTags } from "../music/music-policy";
import type { MusicModeRule } from "../music/music-types";
import {
  COMPOSER_FIELD_ACTION,
  COMPOSER_FIELD_INPUT,
  ComposerField,
} from "./composer-parts";

export function LyricsEditor({
  id,
  label,
  optional = false,
  value,
  onChange,
  sectionCase,
  disabled,
  placeholder,
  onExample,
}: {
  id: string;
  label: string;
  optional?: boolean;
  value: string;
  onChange: (next: string) => void;
  sectionCase: MusicModeRule["section_case"];
  disabled: boolean;
  placeholder?: string;
  onExample?: () => void;
}) {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const inserted = useRef(false);
  const tags = sectionTags(sectionCase);
  const insert = (tag: string) => {
    const textarea = textareaRef.current;
    const cursor = textarea ? textarea.selectionStart : value.length;
    const next = insertSectionTag(value, cursor, tag);
    inserted.current = true;
    onChange(next.text);
    // Move the caret once React has written the value.
    requestAnimationFrame(() => {
      const current = textareaRef.current;
      if (!current) return;
      current.focus();
      current.setSelectionRange(next.cursor, next.cursor);
    });
  };
  return (
    <ComposerField
      htmlFor={id}
      label={label}
      tag={optional ? "Optional" : undefined}
      hint="Section tags such as [verse] and [chorus] shape the song."
      action={
        <span className="flex shrink-0 items-center gap-3">
          {onExample ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={disabled}
              className={COMPOSER_FIELD_ACTION}
              onClick={onExample}
            >
              Try an example
            </Button>
          ) : null}
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={disabled}
                className={COMPOSER_FIELD_ACTION}
              >
                <HugeiconsIcon icon={PlusSignIcon} />
                Add section
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="end"
              className="w-auto min-w-40"
              onCloseAutoFocus={(event) => {
                // After a pick the caret goes back into the lyrics, not to this button.
                if (inserted.current) event.preventDefault();
                inserted.current = false;
              }}
            >
              {tags.map((section) => (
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
        </span>
      }
    >
      <Textarea
        ref={textareaRef}
        id={id}
        rows={4}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        className={cn(COMPOSER_FIELD_INPUT, "font-normal")}
      />
    </ComposerField>
  );
}
