// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { LinkSquare02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useRef, useState } from "react";

import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

const COLLAPSIBLE_STATE_KEY = "unsloth_chat_collapsible_state";

function loadCollapsibleState(): Record<string, boolean> {
  if (!canUseStorage()) return {};
  try {
    const raw = localStorage.getItem(COLLAPSIBLE_STATE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed)
    ) {
      return {};
    }
    return Object.fromEntries(
      Object.entries(parsed).filter(
        (entry): entry is [string, boolean] => typeof entry[1] === "boolean",
      ),
    );
  } catch (error) {
    console.warn("Failed to load collapsible state from localStorage:", error);
    return {};
  }
}

function saveCollapsibleOpen(label: string, open: boolean) {
  if (!canUseStorage()) return;
  try {
    const state = loadCollapsibleState();
    state[label] = open;
    localStorage.setItem(COLLAPSIBLE_STATE_KEY, JSON.stringify(state));
  } catch {
    // ignore
  }
}

/** The hairline over a section. */
export const SECTION_LINE =
  "border-t border-[rgb(0_0_0_/_calc(0.13*var(--contrast-edge-gain,1)))] dark:border-[rgb(255_255_255_/_calc(0.09*var(--contrast-edge-gain,1)))]";

/** A titled block of a settings panel, under a hairline. Chat's run settings and the media pages share it. */
export function CollapsibleSection({
  label,
  stateKey = label,
  labelHref,
  headerAction,
  onLabelClick,
  children,
  defaultOpen = false,
  first = false,
  reveal = false,
  onRevealed,
  keepMounted = false,
  bodyClassName,
  open: heldOpen,
  onOpenChange,
}: {
  label: string;
  /** Saved open state is filed under this, so it survives a language change. */
  stateKey?: string;
  /** Makes the label an external link; link and chevron are siblings, not <a> in <button>. */
  labelHref?: string;
  headerAction?: ReactNode;
  onLabelClick?: () => void;
  children?: ReactNode;
  defaultOpen?: boolean;
  first?: boolean;
  /** Opens the section and scrolls it into view, whatever was saved; onRevealed then clears it. */
  reveal?: boolean;
  onRevealed?: () => void;
  /** Keeps half-typed fields while closed, and drops the whole section while its content is empty. */
  keepMounted?: boolean;
  bodyClassName?: string;
  /** Held elsewhere instead of remembered here. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}) {
  const t = useT();
  const [ownOpen, setOpen] = useState(() => {
    const saved = loadCollapsibleState();
    return Object.hasOwn(saved, stateKey) ? saved[stateKey] : defaultOpen;
  });
  const open = heldOpen ?? ownOpen;
  if (reveal && !open) setOpen(true);
  const sectionRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!reveal) return;
    sectionRef.current?.scrollIntoView({ block: "nearest" });
    onRevealed?.();
  }, [reveal, onRevealed]);

  const toggle = () => {
    const next = !open;
    if (onOpenChange) {
      onOpenChange(next);
      return;
    }
    setOpen(next);
    saveCollapsibleOpen(stateKey, next);
  };

  const headerClasses = cn(
    "flex w-full items-center justify-between text-ui-12 font-medium normal-case tracking-[0.04em] text-nav-fg-muted transition-colors focus-visible:outline-none focus-visible:ring-0",
    // pt-2 centers the first label on the sidebar's New chat row.
    first ? "pt-2 pb-5" : "py-5",
  );

  return (
    <div
      ref={sectionRef}
      className={cn(
        "min-w-0",
        keepMounted && "has-[>[data-section-body]:empty]:hidden",
        !first && SECTION_LINE,
      )}
    >
      {labelHref ? (
        <div className={headerClasses}>
          <a
            href={labelHref}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex cursor-pointer items-center gap-1 leading-none transition-colors hover:text-nav-fg"
          >
            <span>{label}</span>
            <HugeiconsIcon icon={LinkSquare02Icon} className="size-3" />
          </a>
          <button
            type="button"
            onClick={toggle}
            aria-label={
              open
                ? t("runSettings.collapseSection", { label })
                : t("runSettings.expandSection", { label })
            }
            className="flex shrink-0 cursor-pointer items-center leading-none transition-colors hover:text-nav-fg"
          >
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
            />
          </button>
        </div>
      ) : headerAction ? (
        <div className={headerClasses}>
          <button
            type="button"
            onClick={onLabelClick ?? toggle}
            className="flex min-w-0 flex-1 cursor-pointer items-center text-left leading-none transition-colors hover:text-nav-fg"
          >
            <span className="leading-none">{label}</span>
          </button>
          <span className="flex shrink-0 items-center gap-1">
            {headerAction}
            <button
              type="button"
              onClick={toggle}
              aria-label={
                open
                  ? t("runSettings.collapseSection", { label })
                  : t("runSettings.expandSection", { label })
              }
              className="flex shrink-0 cursor-pointer items-center leading-none transition-colors hover:text-nav-fg"
            >
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
              />
            </button>
          </span>
        </div>
      ) : (
        <button
          type="button"
          onClick={toggle}
          className={cn("cursor-pointer hover:text-nav-fg", headerClasses)}
        >
          <span className="leading-none">{label}</span>
          <span className="flex shrink-0 items-center leading-none">
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
            />
          </span>
        </button>
      )}
      {(open || keepMounted) && (
        <div
          data-section-body=""
          hidden={!open}
          className={cn("pb-5", bodyClassName)}
        >
          {children}
        </div>
      )}
    </div>
  );
}
