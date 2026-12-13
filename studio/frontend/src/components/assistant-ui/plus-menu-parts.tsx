// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSubContent,
} from "@/components/ui/dropdown-menu";
import type { PlusMenuItemId } from "@/features/chat/stores/plus-menu-prefs-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  createContext,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useCallback,
  useContext,
  useState,
} from "react";
import { flushSync } from "react-dom";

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

/** A submenu that opens just past its trigger's chevron, over the panel, rather than past the
 *  panel's far edge. Radix offsets from the trigger's right edge, so the offset is measured. */
export function PlusSubContent({ style, ...props }: ComponentProps<typeof DropdownMenuSubContent>) {
  const [offset, setOffset] = useState<number | null>(null);
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element?.id) return;
    const trigger = document.querySelector<HTMLElement>(`[aria-controls="${CSS.escape(element.id)}"]`);
    const chevron = trigger?.querySelector(":scope > svg:last-child");
    const next =
      trigger && chevron
        ? Math.round(chevron.getBoundingClientRect().right - trigger.getBoundingClientRect().right + 6)
        : 0;
    setOffset((prev) => (prev === next ? prev : next));
  }, []);
  return (
    <DropdownMenuSubContent
      ref={ref}
      sideOffset={offset ?? 0}
      // Unseen for the one frame before the offset lands.
      style={offset === null ? { ...style, opacity: 0 } : style}
      {...props}
    />
  );
}

export function PlusMenuNoResults({ query }: { query: string }) {
  return <div className="plus-menu-empty">No features match "{query}"</div>;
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

/** An on toggle's description: what picking it now does, as ChatGPT's rows say. */
export function plusOffText(label: string): string {
  return `Turn ${/^[A-Z]{2,}/.test(label) ? label : label.toLowerCase()} off`;
}

const SEARCH_LABELS: Record<string, string> = {
  ...PLUS_ITEM_LABELS,
  addFiles: "Add photos & files",
  uploadAudio: "Upload audio",
  library: "Attach from Library",
  webSearch: "Web search",
  tools: "Tools",
  images: "Images",
  characters: "Chat with a character",
  permissions: "Tool permissions",
};

const SEARCH_KEYWORDS: Record<string, string> = {
  addFiles: "attach upload image photo pdf document file",
  uploadAudio: "voice sound mp3 wav transcribe",
  library: "attach saved generated",
  webSearch: "internet browse google online",
  tools: "code python terminal run execute",
  images: "picture image generate draw art",
  deepResearch: "research report sources",
  chatWithFiles: "rag documents pdf knowledge",
  browserUse: "browser web agent click",
  computerUse: "desktop screen mouse agent",
  mcp: "servers connectors integrations",
  skills: "agent skills",
  memory: "remember",
  enhancePrompt: "rewrite improve rephrase",
  savedPrompts: "prompt library template list",
  compareChat: "side by side two models",
  exportChat: "download jsonl csv markdown html pdf sharegpt",
  projects: "folder workspace",
  characters: "persona roleplay character",
  permissions: "sandbox approve access",
};

/** Whether a row's label or keywords contain every typed word. Descriptions are left out: their
 *  incidental words ("Upload from your computer") pulled unrelated rows into short queries. */
export function matchesPlusQuery(key: string, query: string, label?: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return true;
  const hay = [label, SEARCH_LABELS[key], SEARCH_KEYWORDS[key]]
    .join(" ")
    .toLowerCase();
  return words.every((word) => hay.includes(word));
}

/** The panel's live query, so a toggle picked from a search turns on rather than flipping off. */
export const PlusMenuQueryContext = createContext("");

/** A toggle's next state: a search pick means "use this", so it only ever switches on. */
export function usePlusToggle(): (on: boolean) => boolean {
  const searching = useContext(PlusMenuQueryContext) !== "";
  return (on) => searching || !on;
}

const ITEM_SELECT = "menu.itemSelect";
const FIRST_RESULT =
  '[role="menuitem"]:not([data-disabled]):not(.plus-customize-btn)';

/** Typing with the panel open searches it, the query showing in the composer as ChatGPT's does.
 *  Picking a result takes the query back out; closing without one leaves it there as typed. */
export function usePlusMenuSearch(
  open: boolean,
  getText: () => string,
  setText: (text: string) => void,
) {
  const [query, setQuery] = useState("");
  const base = useRef<string | null>(null);
  const contentRef = useRef<HTMLDivElement>(null);

  const write = (next: string) => {
    if (base.current === null) base.current = getText();
    const before = base.current;
    const gap = before && next && !/\s$/.test(before) ? " " : "";
    setText(`${before}${gap}${next}`);
    setQuery(next);
  };

  const reset = () => {
    base.current = null;
    setQuery("");
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.nativeEvent.isComposing) return;
    // Keys inside a submenu or a field there (Enhance prompt) are theirs.
    if (!contentRef.current?.contains(event.target as Node)) return;
    if ((event.target as HTMLElement).closest("input, textarea")) return;
    if (event.key === "Backspace") {
      if (!query) return;
      event.preventDefault();
      write(query.slice(0, -1));
      return;
    }
    // Space with nothing typed still picks the highlighted row.
    if (event.key.length !== 1 || (event.key === " " && !query)) return;
    // Default prevented also skips Radix's typeahead, which would jump rows instead.
    event.preventDefault();
    write(query + event.key);
  };

  // Item selection is a bubbling custom event, from this panel or any submenu it opened. Capture runs
  // before the item's own onSelect, so a saved prompt inserts into the draft without the query in it.
  const setTextRef = useRef(setText);
  setTextRef.current = setText;
  useEffect(() => {
    if (!open) return;
    const onPick = () => {
      const before = base.current;
      if (before === null) return;
      base.current = null;
      // The query stays until close: clearing it now would unmount the row mid-select.
      flushSync(() => setTextRef.current(before));
    };
    document.addEventListener(ITEM_SELECT, onPick, true);
    return () => document.removeEventListener(ITEM_SELECT, onPick, true);
  }, [open]);

  // Highlight the best match, so Enter takes it.
  useLayoutEffect(() => {
    if (!query) return;
    const content = contentRef.current;
    const first = content?.querySelector<HTMLElement>(FIRST_RESULT);
    (first ?? content)?.focus();
  }, [query]);

  // Fade the bottom edge while rows sit below it, as ChatGPT's panel does.
  useEffect(() => {
    if (!open) return;
    let detach: (() => void) | undefined;
    let frame = 0;
    // The portaled content mounts a frame after `open`, so wait for it.
    const attach = () => {
      const content = contentRef.current;
      const viewport = content?.querySelector<HTMLElement>('[data-slot="dropdown-menu-viewport"]');
      if (!content || !viewport) {
        frame = requestAnimationFrame(attach);
        return;
      }
      const update = () => {
        const below = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight > 1;
        content.toggleAttribute("data-more-below", below);
        // A heading is stuck once rows have scrolled under it; only then does it cast a fade.
        const top = viewport.getBoundingClientRect().top;
        for (const heading of viewport.querySelectorAll<HTMLElement>(".plus-menu-section")) {
          heading.toggleAttribute(
            "data-stuck",
            viewport.scrollTop > 0 && heading.getBoundingClientRect().top <= top + 1,
          );
        }
      };
      update();
      viewport.addEventListener("scroll", update, { passive: true });
      const observer = new ResizeObserver(update);
      observer.observe(viewport);
      detach = () => {
        viewport.removeEventListener("scroll", update);
        observer.disconnect();
      };
    };
    attach();
    return () => {
      cancelAnimationFrame(frame);
      detach?.();
    };
  }, [open, query]);

  return { query, onKeyDown, reset, contentRef };
}

const TOOL_ITEMS = new Set<PlusMenuItemId>([
  "deepResearch",
  "chatWithFiles",
  "browserUse",
  "computerUse",
  "mcp",
  "skills",
  "memory",
]);

const ADD_ITEMS = new Set<PlusMenuItemId>(["projects"]);

/** Every item, in the Add, Tools or Chat section by kind, in the Settings order. Nothing hides
 *  under More any more, so the Settings switches no longer move items. */
export function sectionPlusItems(order: readonly PlusMenuItemId[]): {
  add: PlusMenuItemId[];
  tools: PlusMenuItemId[];
  chat: PlusMenuItemId[];
} {
  return {
    add: order.filter((id) => ADD_ITEMS.has(id)),
    tools: order.filter((id) => TOOL_ITEMS.has(id)),
    chat: order.filter((id) => !TOOL_ITEMS.has(id) && !ADD_ITEMS.has(id)),
  };
}

const COMPOSER_SURFACE = ".unsloth-composer-surface";
const PANEL_GAP = 5;

export interface PlusMenuPlacement {
  width: number;
  /** The composer's own corner, so the two read as one family. */
  radius: string;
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
    radius: getComputedStyle(surface).borderTopLeftRadius,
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
        prev.radius === next.radius &&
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
/** ChatGPT's quiet hint line ending the list, then the dock pinned to the panel's bottom edge:
 *  the more-below fade and a small Customize button in the corner. */
export function PlusMenuFooter() {
  const t = useT();
  const label = t("composerSettings.settings");
  return (
    <>
      <div className="plus-menu-footer" aria-hidden="true">
        Type to search features
      </div>
      <div className="plus-menu-dock">
        <DropdownMenuItem
          className="plus-customize-btn"
          aria-label={label}
          title={label}
          onSelect={() =>
            useSettingsDialogStore.getState().openDialog("chat", {
              scrollTarget: "chat-menu",
            })
          }
        >
          <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} />
        </DropdownMenuItem>
      </div>
    </>
  );
}
