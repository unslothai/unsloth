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
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";

/** Label with a muted inline description after it. */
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
      {description ? (
        <span className="plus-item-desc">{description}</span>
      ) : null}
    </span>
  );
}

export function PlusMenuSection({ children }: { children: ReactNode }) {
  return (
    <DropdownMenuLabel className="plus-menu-section">
      {children}
    </DropdownMenuLabel>
  );
}

let afterClose: (() => void) | null = null;

/** Opens a dialog from a panel row once the panel has gone. Opened at once, it loses focus: the
    closing panel takes it back when the dialog lands under the pointer (Radix onItemLeave). */
export function afterPlusPanelCloses(open: () => void): void {
  afterClose = open;
}

/** The panel hosts' onCloseAutoFocus: the panel has unmounted, so a queued dialog can open. */
export function runAfterPlusPanelCloses(): void {
  const open = afterClose;
  afterClose = null;
  open?.();
}

const PLUS_SUB_CLASS =
  "unsloth-plus-menu sidebar-row-menu sidebar-menu plus-sub";
const InPlusSub = createContext(false);

/** Classes a submenu nested in a panel submenu needs to match it (its portal drops the parent's). */
export function usePlusNestedSubClass(): string {
  return useContext(InPlusSub) ? PLUS_SUB_CLASS : "";
}

/** A submenu that opens just past its trigger's chevron, over the panel, rather than past the
 *  panel's far edge. Radix offsets from the trigger's right edge, so the offset is measured. */
const PLUS_SUB_PANEL_GAP = 6;
const PLUS_SUB_CHEVRON_GAP = 56;
const PLUS_SUB_ROW_END = 40;
// The scrollbar thumb sits this far in from the panel's edge.
const PLUS_SUB_EDGE_OVERLAP = 10;
const PLUS_SUB_WORDS_GAP = 24;

export function PlusSubContent({
  style,
  className,
  children,
  ...props
}: ComponentProps<typeof DropdownMenuSubContent>) {
  const [offset, setOffset] = useState<number | null>(null);
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element?.id) return;
    const trigger = document.querySelector<HTMLElement>(
      `[aria-controls="${CSS.escape(element.id)}"]`,
    );
    const chevron = trigger?.querySelector(":scope > svg:last-child");
    let next = 0;
    if (trigger && chevron) {
      // The drawn glyph, not its padded box: the gap past it matches the gap from the text before it.
      // A path's box leaves out its stroke, half of which is drawn on each side.
      const glyph = (chevron.querySelector("path") ?? chevron).getBoundingClientRect();
      const box = chevron.getBoundingClientRect();
      const viewBox = (chevron as SVGSVGElement).viewBox?.baseVal?.width || box.width;
      const halfStroke =
        ((Number.parseFloat(chevron.getAttribute("stroke-width") ?? "0") || 0) * box.width) / viewBox / 2;
      const text = trigger.querySelector(".plus-item-text");
      const range = document.createRange();
      if (text) range.selectNodeContents(text);
      const before = text ? glyph.left - halfStroke - range.getBoundingClientRect().right : 16;
      const rowRight = trigger.getBoundingClientRect().right;
      const tight = glyph.right + halfStroke + before - rowRight;
      next = tight;
      // From the panel's own rows it opens in the room to the right of the words it sits level with,
      // short of the row's rounded end; when they leave no room there (smaller panels) it overlaps
      // only the panel's outer edge. Never past the composer's right edge; nested submenus stay tight.
      const panel = trigger.closest<HTMLElement>('[role="menu"]');
      if (panel?.classList.contains("composer-plus-menu")) {
        const scale = Number.parseFloat(getComputedStyle(trigger).getPropertyValue("--ui-space-scale")) || 1;
        const textRight = (el: Element) => {
          const span = document.createRange();
          span.selectNodeContents(el);
          // A truncated description only shows up to its box.
          return Math.min(span.getBoundingClientRect().right, el.getBoundingClientRect().right);
        };
        const row = trigger.getBoundingClientRect();
        const middle = (row.top + row.bottom) / 2;
        const top = middle - element.offsetHeight / 2;
        const bottom = middle + element.offsetHeight / 2;
        const own = text ? textRight(text) : row.left;
        const reach = (selector: string) =>
          Math.max(
            own,
            ...Array.from(panel.querySelectorAll(selector))
              .filter((el) => {
                const box = el.getBoundingClientRect();
                return box.height > 0 && box.bottom > top && box.top < bottom;
              })
              .map(textRight),
          );
        const inside = rowRight - PLUS_SUB_ROW_END * scale;
        const chevronSpot = glyph.right + halfStroke + PLUS_SUB_CHEVRON_GAP * scale;
        const spot = (words: number) => Math.max(words + PLUS_SUB_WORDS_GAP * scale, Math.min(chevronSpot, inside));
        let wanted = spot(reach(".plus-item-text"));
        if (wanted > inside) {
          // Over the panel's outer edge only, like a context submenu: up to the scrollbar, which stays.
          wanted = panel.getBoundingClientRect().right - PLUS_SUB_EDGE_OVERLAP * scale;
        }
        const opener = document.getElementById(panel.getAttribute("aria-labelledby") ?? "");
        const limit =
          opener?.closest(COMPOSER_SURFACE)?.getBoundingClientRect().right ??
          window.innerWidth - PLUS_SUB_PANEL_GAP;
        const width = element.offsetWidth;
        // No room outside either: back inside, short of the row's end, as far right as fits.
        if (wanted + width > limit && wanted > inside) {
          wanted = Math.min(inside, limit - width);
        }
        next = Math.max(tight, Math.min(wanted, limit - width) - rowRight);
      }
    }
    setOffset((prev) => (prev === next ? prev : next));
  }, []);
  return (
    <DropdownMenuSubContent
      ref={ref}
      // Styled like the chat list's right-click menu; callers pass only a width.
      className={cn(PLUS_SUB_CLASS, className)}
      sideOffset={offset ?? 0}
      alignCenter
      // Unseen for the one frame before the offset lands.
      style={offset === null ? { ...style, opacity: 0 } : style}
      {...props}
    >
      <InPlusSub.Provider value={true}>{children}</InPlusSub.Provider>
    </DropdownMenuSubContent>
  );
}

export function PlusMenuNoResults({ query }: { query: string }) {
  return <div className="plus-menu-empty">No results for "{query}"</div>;
}

export const PLUS_ITEM_LABELS: Record<PlusMenuItemId, string> = {
  addFiles: "Add photos & files",
  library: "Add Library files",
  webSearch: "Web search",
  tools: "Tools",
  createImage: "Create image",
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
  assistants: "Assistants",
};

export const PLUS_ITEM_DESCRIPTIONS = {
  uploadAudio: "Transcribe or ask about a clip",
  library: "Browse and search your files",
  webSearch: "Find real-time news, info and sources",
  tools: "Run code and call tools",
  images: "Generate and edit images",
  createImage: "Visualize anything",
  deepResearch: "Get a detailed, cited report",
  chatWithFiles: "Ask questions about your docs",
  browserUse: "Let the model drive a browser",
  computerUse: "Let the model use your desktop",
  mcp: "Connect servers and plugins",
  skills: "Load agent skills when relevant",
  memory: "Remember things across chats",
  enhancePrompt: "Rewrite your message before sending",
  savedPrompts: "Insert a saved prompt or run a list",
  compareChat: "Two models side by side",
  exportChat: "JSONL, CSV, Markdown, HTML or PDF",
  projects: "Start a chat in a project",
  characters: "One persona or a whole group",
  assistants: "Chat with a task helper",
  permissions: "Sandbox and approval mode",
} as const;

/** An on toggle's description: what picking it now does. */
export function plusOffText(label: string): string {
  return `Turn ${/^[A-Z]{2,}/.test(label) ? label : label.toLowerCase()} off`;
}

const SEARCH_LABELS: Record<string, string> = {
  ...PLUS_ITEM_LABELS,
  uploadAudio: "Upload audio",
  images: "Images",
  characters: "Chat with a character",
  assistants: "Assistant chat",
  permissions: "Tool permissions",
};

const SEARCH_KEYWORDS: Record<string, string> = {
  addFiles: "attach upload image photo pdf document file",
  uploadAudio: "voice sound mp3 wav transcribe",
  library: "attach saved generated",
  webSearch: "internet browse google online",
  tools: "code python terminal run execute",
  images: "picture image generate draw art",
  createImage: "picture image generate draw art visualize mcp",
  deepResearch: "research report sources",
  chatWithFiles: "rag documents pdf knowledge",
  browserUse: "browser web agent click",
  computerUse: "desktop screen mouse agent",
  mcp: "servers plugins connectors integrations",
  skills: "agent skills",
  memory: "remember",
  enhancePrompt: "rewrite improve rephrase",
  savedPrompts: "prompt library template list",
  compareChat: "side by side two models",
  exportChat: "download jsonl csv markdown html pdf sharegpt",
  projects: "folder workspace",
  characters: "persona roleplay character",
  assistants: "assistant helper template task",
  permissions: "sandbox approve access",
};

/** Whether a row's label or keywords contain every typed word. Descriptions are left out: their
 *  incidental words ("Upload from your computer") pulled unrelated rows into short queries. */
export function matchesPlusQuery(
  key: string,
  query: string,
  label?: string,
): boolean {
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
const RESULT_ROWS =
  '[role="menuitem"]:not([data-disabled]):not(.plus-customize-btn)';
const COMPOSER_SURFACE_SELECTOR = ".unsloth-composer-surface";

/** Typing with the panel open searches it: the caret stays in the composer and the
 *  query is whatever was typed there since the panel opened. Up/Down move a highlight, Enter (or
 *  Right on a submenu row) picks it. Picking takes the query back out of the draft; closing without
 *  a pick leaves it there as typed. */
export function usePlusMenuSearch(
  open: boolean,
  text: string,
  setText: (text: string) => void,
  inputRef: RefObject<HTMLTextAreaElement | null>,
  onClose: () => void,
) {
  const base = useRef<string | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const contentRef = useRef<HTMLDivElement>(null);
  if (!open) base.current = null;
  else if (base.current === null || !text.startsWith(base.current))
    base.current = text;
  const query = open ? text.slice(base.current?.length ?? 0).trim() : "";

  const textRef = useRef(text);
  textRef.current = text;
  const setTextRef = useRef(setText);
  setTextRef.current = setText;

  const focusInput = useCallback(() => {
    const input = inputRef.current;
    if (!input) return;
    input.focus();
    const end = input.value.length;
    input.setSelectionRange(end, end);
  }, [inputRef]);

  const rows = useCallback(
    () => [
      ...(contentRef.current?.querySelectorAll<HTMLElement>(RESULT_ROWS) ?? []),
    ],
    [],
  );
  const setActive = useCallback((row: HTMLElement | null) => {
    for (const el of contentRef.current?.querySelectorAll(
      "[data-plus-active]",
    ) ?? []) {
      el.removeAttribute("data-plus-active");
    }
    if (!row) return;
    row.setAttribute("data-plus-active", "");
    row.scrollIntoView({ block: "nearest" });
  }, []);
  const active = useCallback(
    () =>
      contentRef.current?.querySelector<HTMLElement>("[data-plus-active]") ??
      null,
    [],
  );

  const reset = () => {
    base.current = null;
  };

  // Radix would move focus into the panel; the caret belongs in the composer.
  const contentProps = {
    onOpenAutoFocus: (event: Event) => {
      event.preventDefault();
      requestAnimationFrame(focusInput);
    },
    // The panel is not modal, so a click or focus back in the composer must not dismiss it.
    onInteractOutside: (event: Event) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest?.(COMPOSER_SURFACE_SELECTOR)) event.preventDefault();
    },
  };

  // After hovering a row, focus sits in the panel: letters and Backspace still go to the composer.
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (
      event.metaKey ||
      event.ctrlKey ||
      event.altKey ||
      event.nativeEvent.isComposing
    )
      return;
    if (!contentRef.current?.contains(event.target as Node)) return;
    if ((event.target as HTMLElement).closest("input, textarea")) return;
    const current = textRef.current;
    if (event.key === "Backspace") {
      if (!query) return;
      event.preventDefault();
      setTextRef.current(current.slice(0, -1));
    } else if (event.key.length === 1 && !(event.key === " " && !query)) {
      // Default prevented also skips Radix's typeahead, which would jump rows instead.
      event.preventDefault();
      setTextRef.current(current + event.key);
    } else {
      return;
    }
    requestAnimationFrame(focusInput);
  };

  // Keys typed in the composer drive the panel. A window capture listener runs before the
  // composer's own handlers, so Enter picks a row instead of sending.
  useEffect(() => {
    if (!open) return;
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.target !== inputRef.current || event.isComposing) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const list = rows();
      const current = active();
      const index = current ? list.indexOf(current) : -1;
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        if (list.length === 0) return;
        const step = event.key === "ArrowDown" ? 1 : -1;
        const next =
          index < 0
            ? step > 0
              ? 0
              : list.length - 1
            : (index + step + list.length) % list.length;
        setActive(list[next]);
      } else if (event.key === "Enter" && !event.shiftKey) {
        (current ?? (query ? list[0] : undefined))?.click();
      } else if (
        event.key === "ArrowRight" &&
        current?.getAttribute("data-slot") === "dropdown-menu-sub-trigger"
      ) {
        current.click();
      } else if (event.key === "Escape") {
        // The composer has its own Escape handling, which would otherwise keep the panel up.
        onCloseRef.current();
      } else {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, query, inputRef, rows, active, setActive]);

  // Item selection is a bubbling custom event, from this panel or any submenu it opened. Capture runs
  // before the item's own onSelect, so a saved prompt inserts into the draft without the query in it.
  useEffect(() => {
    if (!open) return;
    const onPick = () => {
      const before = base.current;
      if (before === null || textRef.current === before) return;
      // The query stays until close: clearing it now would unmount the row mid-select.
      flushSync(() => setTextRef.current(before));
    };
    document.addEventListener(ITEM_SELECT, onPick, true);
    return () => document.removeEventListener(ITEM_SELECT, onPick, true);
  }, [open]);

  // The best match is highlighted as you type, so Enter takes it. Rows remounting as the list
  // refilters can take focus; typing means the caret belongs in the composer, so it goes back.
  useLayoutEffect(() => {
    if (!open) return;
    setActive(query ? (rows()[0] ?? null) : null);
    const reclaim = () => {
      const focused = document.activeElement;
      if (
        focused &&
        contentRef.current?.contains(focused) &&
        !focused.closest("input, textarea")
      ) {
        focusInput();
      }
    };
    reclaim();
    // Radix can move focus to a row a frame later, once the list has settled.
    const frame = requestAnimationFrame(reclaim);
    return () => cancelAnimationFrame(frame);
  }, [open, query, rows, setActive, focusInput]);

  // Fade the bottom edge while rows sit below it.
  useEffect(() => {
    if (!open) return;
    let detach: (() => void) | undefined;
    let frame = 0;
    // The portaled content mounts a frame after `open`, so wait for it.
    const attach = () => {
      const content = contentRef.current;
      const viewport = content?.querySelector<HTMLElement>(
        '[data-slot="dropdown-menu-viewport"]',
      );
      if (!content || !viewport) {
        frame = requestAnimationFrame(attach);
        return;
      }
      const update = () => {
        const below =
          viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight >
          1;
        content.toggleAttribute("data-more-below", below);
        // Only an overflowing list draws the scrollbar, so only then do rows make room for it.
        content.toggleAttribute(
          "data-scrollable",
          viewport.scrollHeight > viewport.clientHeight + 1,
        );
        // A heading is stuck once rows have scrolled under it; only then does it cast a fade.
        const top = viewport.getBoundingClientRect().top;
        for (const heading of viewport.querySelectorAll<HTMLElement>(
          ".plus-menu-section",
        )) {
          heading.toggleAttribute(
            "data-stuck",
            viewport.scrollTop > 0 &&
              heading.getBoundingClientRect().top <= top + 1,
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

  return { query, onKeyDown, reset, contentRef, contentProps };
}

export { plusHeadingLabel, plusMenuGroups } from "@/features/chat/stores/plus-menu-prefs-store";

const COMPOSER_SURFACE = ".unsloth-composer-surface";
const PANEL_GAP = 5;

export interface PlusMenuPlacement {
  width: number;
  /** The composer's own corner, so the two read as one family. */
  radius: string;
  sideOffset: number;
  alignOffset: number;
  /** The side it opens on: below the composer flips above when only a sliver is left there. */
  side: "top" | "bottom";
}

// Below this much room beside the composer, the panel moves to where there is more.
const PANEL_MIN_BELOW = 300;
// Under this much on the side it opens to, the panel covers the composer instead.
const PANEL_MIN_OUTSIDE = 180;

function measurePlacement(
  anchor: HTMLElement | null,
  side: "top" | "bottom",
): PlusMenuPlacement | null {
  const surface = anchor?.closest<HTMLElement>(COMPOSER_SURFACE);
  if (!anchor || !surface) return null;
  const a = anchor.getBoundingClientRect();
  const s = surface.getBoundingClientRect();
  const below = window.innerHeight - s.bottom;
  if (side === "bottom" && below < PANEL_MIN_BELOW && s.top > below) {
    side = "top";
  }
  // No room on either side (an expanded composer): it opens up from the + over the composer.
  const room = side === "top" ? s.top : below;
  const overlay = room < PANEL_MIN_OUTSIDE && a.top > room;
  if (overlay) {
    side = "top";
  }
  return {
    side,
    width: Math.round(s.width),
    radius: getComputedStyle(surface).borderTopLeftRadius,
    alignOffset: Math.round(s.left - a.left),
    sideOffset: Math.round(
      (overlay ? 0 : side === "top" ? a.top - s.top : s.bottom - a.bottom) + PANEL_GAP,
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
        prev.alignOffset === next.alignOffset &&
        prev.side === next.side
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
/** A quiet hint line ending the list, then the dock pinned to the panel's bottom edge:
 *  the more-below fade and a small Customize button in the corner. */
export function PlusMenuFooter() {
  const t = useT();
  const label = t("composerSettings.settings");
  return (
    <>
      <div className="plus-menu-footer" aria-hidden="true">
        Type to search features
      </div>
      <div className="plus-menu-dock" />
      <DropdownMenuItem
        className="plus-customize-btn"
        aria-label={label}
        title={label}
        onSelect={() =>
          afterPlusPanelCloses(() =>
            useSettingsDialogStore.getState().openDialog("chat", {
              scrollTarget: "chat-menu",
            }),
          )
        }
      >
        <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} />
      </DropdownMenuItem>
    </>
  );
}
