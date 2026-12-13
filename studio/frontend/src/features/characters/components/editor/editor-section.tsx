// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { rememberedSectionOpen, rememberSectionOpen, type SectionScope } from "../../section-memory";
import { cn } from "@/lib/utils";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useState, type ReactNode } from "react";

export function EditorCard({ children }: { children: ReactNode }) {
  return <section className="flex flex-col gap-4 rounded-[24px] bg-muted/45 p-5 dark:bg-card">{children}</section>;
}

export function EditorField({
  label,
  hint,
  htmlFor,
  error,
  hideLabel = false,
  children,
}: {
  label: string;
  hint?: string;
  htmlFor?: string;
  error?: string;
  /** For a field that is its section's only one, so the section title already names it. */
  hideLabel?: boolean;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={htmlFor} className={cn("text-ui-14 font-semibold text-foreground", hideLabel && "sr-only")}>
        {label}
      </label>
      {hint ? <p className="-mt-0.5 text-ui-13 text-muted-foreground">{hint}</p> : null}
      {children}
      {error ? <p className="text-ui-13 text-destructive">{error}</p> : null}
    </div>
  );
}

export function EditorSection({
  title,
  icon,
  badge,
  defaultOpen = false,
  memory,
  children,
}: {
  title: string;
  icon: IconSvgElement;
  badge?: string;
  defaultOpen?: boolean;
  /** Opens as the user last left this section in this editor; defaultOpen until they toggle it. */
  memory?: { scope: SectionScope; id: string };
  children: ReactNode;
}) {
  const [open, setOpen] = useState(() => (memory && rememberedSectionOpen(memory.scope, memory.id)) ?? defaultOpen);
  return (
    <section className="rounded-[24px] bg-muted/45 dark:bg-card">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => {
          const next = !open;
          setOpen(next);
          if (memory) rememberSectionOpen(memory.scope, memory.id, next);
        }}
        className="flex w-full cursor-pointer items-center gap-3 px-5 py-4 text-left"
      >
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon shrink-0 text-muted-foreground" />
        <span className="min-w-0 flex-1 text-ui-15 font-semibold text-foreground">{title}</span>
        {badge ? <span className="text-ui-12 text-muted-foreground">{badge}</span> : null}
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          strokeWidth={1.75}
          className={cn("size-4 shrink-0 text-muted-foreground transition-transform", !open && "-rotate-90 rtl:rotate-90")}
        />
      </button>
      {open ? <div className="flex flex-col gap-4 px-5 pb-5">{children}</div> : null}
    </section>
  );
}
