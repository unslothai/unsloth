// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { cn } from "@/lib/utils";

import { typedName } from "./typed-name";

/** What is open, by name. Double-click to change it; Enter or leaving the box saves, Escape does not. */
export function MediaTitle({
  title,
  editing,
  onEditing,
  onRename,
  className,
}: {
  title: string;
  editing: boolean;
  onEditing: (editing: boolean) => void;
  onRename?: (name: string) => void;
  className?: string;
}) {
  const t = useT();
  const input = useRef<HTMLInputElement>(null);
  // Taking the box away blurs it, which must not save a second time.
  const done = useRef(false);
  useEffect(() => {
    if (!editing) return;
    done.current = false;
    input.current?.focus({ preventScroll: true });
    const dot = title.lastIndexOf(".");
    input.current?.setSelectionRange(0, dot > 0 ? dot : title.length);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editing]);
  const finish = (value: string | null) => {
    if (done.current) return;
    done.current = true;
    const name = value === null ? null : typedName(value, title);
    if (name !== null) onRename?.(name);
    onEditing(false);
  };
  if (!(editing && onRename))
    return (
      <DialogTitle
        className={cn("truncate", onRename && "cursor-text", className)}
        onDoubleClick={onRename && (() => onEditing(true))}
      >
        {title}
      </DialogTitle>
    );
  return (
    <>
      <DialogTitle className="sr-only">{title}</DialogTitle>
      <input
        ref={input}
        aria-label={t("common.rename")}
        defaultValue={title}
        maxLength={255}
        spellCheck={false}
        onBlur={(event) => finish(event.currentTarget.value)}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return;
          if (event.key === "Enter") finish(event.currentTarget.value);
          else if (event.key === "Escape") finish(null);
          else return;
          event.preventDefault();
          event.stopPropagation();
        }}
        className={cn(
          "field-sizing-content w-72 min-w-32 max-w-full rounded-md bg-transparent outline-none selection:bg-control-accent/30",
          className,
        )}
      />
    </>
  );
}
