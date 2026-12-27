// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */

import { Button } from "@/components/ui/button";
import { DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon, ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, type ReactNode, createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

type Slots = Record<"back" | "title" | "about" | "foot", HTMLElement | null>;

const FlowSlots = createContext<Slots | null>(null);

/** Focusing a field on a touch screen opens a keyboard over the step it belongs to. */
export const focusesFields = (): boolean => window.matchMedia("(pointer: fine)").matches;

let flowsOpen = 0;

function FlowOpened({ onOpen }: { onOpen: (from: Element | null) => void }) {
  // Read while rendering: a field that takes focus as it mounts would already have moved it.
  const [from] = useState(() => document.activeElement);
  useEffect(() => onOpen(from), [from, onOpen]);
  // Update notices float above dialogs, right over a step's own buttons: they wait until it is done.
  useEffect(() => {
    flowsOpen += 1;
    document.documentElement.toggleAttribute("data-flow-open", true);
    return () => {
      flowsOpen -= 1;
      document.documentElement.toggleAttribute("data-flow-open", flowsOpen > 0);
    };
  }, []);
  return null;
}

/** Every step of a guided flow has this one size, so moving between steps never jumps. */
export function FlowContent({ children, className, ...props }: ComponentProps<typeof DialogContent>) {
  const [back, setBack] = useState<HTMLElement | null>(null);
  const [title, setTitle] = useState<HTMLElement | null>(null);
  const [about, setAbout] = useState<HTMLElement | null>(null);
  const [foot, setFoot] = useState<HTMLElement | null>(null);
  const opener = useRef<Element | null>(null);
  const noteOpener = useCallback((from: Element | null) => { opener.current = from; }, []);
  return (
    <DialogContent
      className={cn(
        "flex flex-col gap-0 overflow-hidden p-0 !outline-none sm:h-[min(41rem,calc(100dvh-4rem))] sm:max-w-2xl",
        className,
      )}
      onOpenAutoFocus={(event) => {
        if (!focusesFields()) event.preventDefault();
      }}
      onCloseAutoFocus={(event) => {
        // A menu that opened the flow is gone by now; its button is the closest thing to where they were.
        const from = opener.current;
        const target = from?.isConnected && from !== document.body ? from : document.querySelector("[data-add-menu]");
        if (!(target instanceof HTMLElement)) return;
        event.preventDefault();
        target.focus({ preventScroll: true });
      }}
      {...props}
    >
      <FlowOpened onOpen={noteOpener} />
      <DialogHeader className="shrink-0 gap-1 px-7 pt-6">
        <div className="flex min-h-8 items-center gap-1 pe-8">
          <span ref={setBack} className="-ms-2 empty:hidden" />
          <DialogTitle ref={setTitle} className="min-w-0 truncate" />
        </div>
        <DialogDescription ref={setAbout} className="text-pretty" />
      </DialogHeader>
      <div className="hover-scrollbar flex min-h-0 flex-1 flex-col overflow-y-auto px-7 py-4" data-flow-body="">
        <FlowSlots.Provider value={{ back, title, about, foot }}>{children}</FlowSlots.Provider>
      </div>
      <div ref={setFoot} className="shrink-0 border-t border-border/60 px-7 py-4 empty:hidden" data-flow-foot="" />
    </DialogContent>
  );
}

export function FlowHead({ title, description, onBack, quiet }: {
  title: string;
  description?: string;
  onBack?: () => void;
  /** The step's own hero names it, so the title is only read out. */
  quiet?: boolean;
}) {
  const t = useT();
  const slots = useContext(FlowSlots);
  const hidden = quiet ? "sr-only" : undefined;
  return (
    <>
      {onBack && slots?.back && createPortal(
        <Button type="button" size="icon-sm" variant="ghost" className="text-muted-foreground" onClick={onBack} aria-label={t("tour.back")} data-flow-back="">
          <HugeiconsIcon icon={ChevronLeftStandardIcon} className="size-4.5 rtl:rotate-180" />
        </Button>,
        slots.back,
      )}
      {slots?.title && createPortal(<span className={hidden}>{title}</span>, slots.title)}
      {slots?.about && description && createPortal(<span className={hidden}>{description}</span>, slots.about)}
    </>
  );
}

export function FlowActions({ start, children }: { start?: ReactNode; children?: ReactNode }) {
  const slots = useContext(FlowSlots);
  const row = (
    <div className="flex flex-wrap items-center justify-end gap-2">
      {start && <div className="me-auto flex min-w-0 flex-wrap items-center gap-x-1 gap-y-2">{start}</div>}
      {children}
    </div>
  );
  if (!slots) return row;
  return slots.foot && createPortal(row, slots.foot);
}

export const useInFlow = () => useContext(FlowSlots) !== null;

export function FlowStep({ children, className, ...props }: ComponentProps<"div">) {
  return (
    <div
      className={cn(
        "mx-auto my-auto flex w-full max-w-md min-w-0 flex-col gap-6 motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:duration-300",
        className,
      )}
      {...props}
    >
      {children}
    </div>
  );
}

export function FlowHero({ icon, title, detail, done }: { icon: ReactNode; title: string; detail?: string; done?: boolean }) {
  return (
    <div className="flex min-w-0 flex-col items-center gap-3.5 text-center" role={done ? "status" : undefined}>
      <span className="relative">
        {icon}
        {done && (
          <span className="absolute -end-2 -bottom-2 rounded-full bg-background p-0.5 motion-safe:animate-in motion-safe:zoom-in-50 motion-safe:duration-300">
            <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={2} className="size-5.5 text-primary" />
          </span>
        )}
      </span>
      <div className="flex max-w-full min-w-0 flex-col gap-1">
        <p className="font-heading text-xl leading-tight font-medium text-balance [overflow-wrap:anywhere]">{title}</p>
        {detail && <p className="text-sm text-pretty text-muted-foreground">{detail}</p>}
      </div>
    </div>
  );
}

export function FlowDetails({ label, children, ...props }: { label: string; children: ReactNode } & ComponentProps<"details">) {
  return (
    <details className="group/details min-w-0" {...props}>
      <summary className="-mx-2 inline-flex cursor-pointer list-none items-center gap-1 rounded-full px-2 py-1 text-xs font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring [&::-webkit-details-marker]:hidden">
        {label}
        <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 transition-transform group-open/details:rotate-180" />
      </summary>
      <div className="flex min-w-0 flex-col gap-3 pt-2">{children}</div>
    </details>
  );
}
