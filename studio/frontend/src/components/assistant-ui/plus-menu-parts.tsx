// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenuItem,
  DropdownMenuLabel,
} from "@/components/ui/dropdown-menu";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import type { PlusMenuItemId } from "@/features/chat/stores/plus-menu-prefs-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  type RefObject,
  useLayoutEffect,
  useState,
} from "react";

/** Label with ChatGPT's muted inline description after it. */
export function PlusItemText({
  label,
  description,
}: {
  label: ReactNode;
  description?: ReactNode;
}) {
  return (
    <span className="plus-item-text">
      <span className="plus-item-label">{label}</span>
      {description ? <span className="plus-item-desc">{description}</span> : null}
    </span>
  );
}

export function PlusMenuSection({ children }: { children: ReactNode }) {
  return <DropdownMenuLabel className="plus-menu-section">{children}</DropdownMenuLabel>;
}

export const PLUS_ITEM_LABELS: Record<PlusMenuItemId, string> = {
  deepResearch: "Deep research",
  chatWithFiles: "Chat with files",
  browserUse: "Browser use",
  computerUse: "Computer use",
  mcp: "MCP",
  skills: "Skills",
  memory: "Memory",
  enhancePrompt: "Enhance prompt",
  savedPrompts: "Saved prompts",
  compareChat: "Compare chat",
  exportChat: "Export chat",
  projects: "Projects",
  characters: "Characters",
};

export const PLUS_ITEM_DESCRIPTIONS = {
  addFiles: "Upload from your computer",
  uploadAudio: "Transcribe or ask about a clip",
  library: "Files already in Studio",
  webSearch: "Find real-time news and info",
  tools: "Run code and call tools",
  images: "Generate and edit images",
  deepResearch: "Get a detailed, cited report",
  chatWithFiles: "Ask questions about your documents",
  browserUse: "Let the model drive a browser",
  computerUse: "Let the model use your desktop",
  mcp: "Use your connected MCP servers",
  skills: "Load agent skills when relevant",
  memory: "Remember things across chats",
  enhancePrompt: "Rewrite your message before sending",
  savedPrompts: "Insert a saved prompt or run a list",
  compareChat: "Two models side by side",
  exportChat: "JSONL, CSV, Markdown, HTML or PDF",
  projects: "Start a chat in a project",
  characters: "One persona or a whole group",
  permissions: "Sandbox and approval mode",
} as const;

/** What sits under More, so the row says what it hides. */
export function plusMoreDescription(labels: readonly string[]): string {
  if (labels.length === 0) return "Library, settings and more";
  return labels.length > 3 ? `${labels.slice(0, 3).join(", ")} and more` : labels.join(", ");
}

const COMPOSER_SURFACE = ".unsloth-composer-surface";
const PANEL_GAP = 8;

export interface PlusMenuPlacement {
  width: number;
  sideOffset: number;
  alignOffset: number;
}

function measurePlacement(
  anchor: HTMLElement | null,
  side: "top" | "bottom",
): PlusMenuPlacement | null {
  const surface = anchor?.closest<HTMLElement>(COMPOSER_SURFACE);
  if (!anchor || !surface) return null;
  const a = anchor.getBoundingClientRect();
  const s = surface.getBoundingClientRect();
  return {
    width: Math.round(s.width),
    alignOffset: Math.round(s.left - a.left),
    sideOffset: Math.round(
      (side === "top" ? a.top - s.top : s.bottom - a.bottom) + PANEL_GAP,
    ),
  };
}

/** Spans the whole composer and clears it, anchored on the + it opens from. */
export function usePlusMenuPlacement(
  anchorRef: RefObject<HTMLElement | null>,
  side: "top" | "bottom",
  open: boolean,
): PlusMenuPlacement | null {
  const [placement, setPlacement] = useState<PlusMenuPlacement | null>(null);
  useLayoutEffect(() => {
    if (!open) return;
    const update = () => {
      const next = measurePlacement(anchorRef.current, side);
      setPlacement((prev) =>
        prev &&
        next &&
        prev.width === next.width &&
        prev.sideOffset === next.sideOffset &&
        prev.alignOffset === next.alignOffset
          ? prev
          : next,
      );
    };
    update();
    const surface = anchorRef.current?.closest(COMPOSER_SURFACE);
    const observer = surface ? new ResizeObserver(update) : null;
    if (surface) observer?.observe(surface);
    window.addEventListener("resize", update);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", update);
    };
  }, [anchorRef, side, open]);
  return open ? placement : null;
}

/** Composer settings on the left, key hints on the right. */
export function PlusMenuFooter() {
  const t = useT();
  return (
    <div className="plus-menu-footer">
      <DropdownMenuItem
        className="plus-menu-footer-item"
        onSelect={() =>
          useSettingsDialogStore.getState().openDialog("chat", {
            scrollTarget: "chat-menu",
          })
        }
      >
        <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} />
        {t("composerSettings.settings")}
      </DropdownMenuItem>
      <span className="plus-menu-hints" aria-hidden="true">
        <span>
          <ShortcutKbd>↑↓</ShortcutKbd> Select
        </span>
        <span>
          <ShortcutKbd>↵</ShortcutKbd> Confirm
        </span>
        <span>
          <ShortcutKbd>Esc</ShortcutKbd> Close
        </span>
      </span>
    </div>
  );
}
