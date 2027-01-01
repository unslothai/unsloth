// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useId, useState } from "react";
import { FieldLabel } from "../components/field";
import {
  SPEAKER_NAME_MAX_LENGTH,
  sanitizeSpeakerName,
} from "../transcript-model";
import { isImeKey } from "@/lib/ime-key";

export function SpeakerName({
  label,
  name,
  standIn,
  color,
  onRename,
}: {
  label: string;
  name: string;
  standIn: string;
  color: string;
  onRename: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const id = useId();
  const save = () => {
    onRename(sanitizeSpeakerName(draft));
    setOpen(false);
  };
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (next) setDraft(name);
        setOpen(next);
      }}
    >
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          title={`${label}. Click to change the name`}
          aria-label={`Rename ${label}`}
          className="-mx-1.5 min-w-0 cursor-pointer truncate rounded-full px-1.5 text-left font-medium outline-none transition-colors hover:bg-[color-mix(in_srgb,currentColor_12%,transparent)] focus-visible:ring-2 focus-visible:ring-current"
          style={{ color }}
        >
          {label}
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-64 gap-2 p-3">
        <FieldLabel htmlFor={id} className="text-ui-13 font-medium">
          Name
        </FieldLabel>
        <Input
          id={id}
          value={draft}
          placeholder={standIn}
          maxLength={SPEAKER_NAME_MAX_LENGTH}
          autoFocus={true}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            event.stopPropagation();
            if (event.key !== "Enter" || isImeKey(event.nativeEvent)) return;
            event.preventDefault();
            save();
          }}
        />
        <p className="text-ui-12 leading-normal text-muted-foreground">
          Changes every line they say.
        </p>
        <div className="flex justify-end gap-2">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => setOpen(false)}
          >
            Cancel
          </Button>
          <Button type="button" variant="secondary" size="sm" onClick={save}>
            Save
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
}
