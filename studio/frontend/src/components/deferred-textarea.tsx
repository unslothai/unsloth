// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Textarea } from "@/components/ui/textarea";
import { type ComponentProps, startTransition, useState } from "react";

type DeferredTextareaProps = Omit<
  ComponentProps<typeof Textarea>,
  "value" | "onChange"
> & {
  value: string;
  onValueChange: (value: string) => void;
};

export function DeferredTextarea({
  value,
  onValueChange,
  onBlur,
  ...props
}: DeferredTextareaProps) {
  const [draft, setDraft] = useState(value);
  const [seen, setSeen] = useState(value);
  if (value !== seen) {
    setSeen(value);
    if (value !== draft) {
      setDraft(value);
    }
  }
  return (
    <Textarea
      {...props}
      value={draft}
      onChange={(e) => {
        const next = e.target.value;
        setDraft(next);
        startTransition(() => onValueChange(next));
      }}
      onBlur={(e) => {
        // Flush so Generate sees the draft.
        if (draft !== value) {
          onValueChange(draft);
        }
        onBlur?.(e);
      }}
    />
  );
}
