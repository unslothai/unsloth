// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSubContent,
} from "@/components/ui/dropdown-menu";
import type { PlusMenuItemId } from "@/features/chat/stores/plus-menu-prefs-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { type TranslationKey, useT } from "@/i18n";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { isSubmenuClosing } from "@/lib/submenu-placement";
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
import { plusSearchMatches } from "./plus-search-match";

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

/** Opened at once, a dialog loses focus to the closing panel (Radix onItemLeave). */
export function afterPlusPanelCloses(open: () => void): void {
  afterClose = open;
}

export function runAfterPlusPanelCloses(): void {
  const open = afterClose;
  afterClose = null;
  open?.();
}

const PLUS_SUB_CLASS =
  "unsloth-plus-menu sidebar-row-menu sidebar-menu plus-sub";
const InPlusSub = createContext(false);

// A nested submenu's portal drops the parent's classes.
export function usePlusNestedSubClass(): string {
  return useContext(InPlusSub) ? PLUS_SUB_CLASS : "";
}

const PLUS_SUB_PANEL_GAP = 6;
const PLUS_SUB_CHEVRON_GAP = 56;
const PLUS_SUB_ROW_END = 40;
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
    if (isSubmenuClosing(element, trigger)) return;
    const chevron = trigger?.querySelector(":scope > svg:last-child");
    let next = 0;
    if (trigger && chevron) {
      // Measured from the drawn glyph plus half its stroke, not the padded box.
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
      // Clear of level rows' words, short of the row's rounded end; else over the panel's outer edge.
      const panel = trigger.closest<HTMLElement>('[role="menu"]');
      if (panel?.classList.contains("composer-plus-menu")) {
        const scale = Number.parseFloat(getComputedStyle(trigger).getPropertyValue("--ui-space-scale")) || 1;
        const textRight = (el: Element) => {
          const span = document.createRange();
          span.selectNodeContents(el);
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
          wanted = panel.getBoundingClientRect().right - PLUS_SUB_EDGE_OVERLAP * scale;
        }
        const opener = document.getElementById(panel.getAttribute("aria-labelledby") ?? "");
        const limit =
          opener?.closest(COMPOSER_SURFACE)?.getBoundingClientRect().right ??
          window.innerWidth - PLUS_SUB_PANEL_GAP;
        const width = element.offsetWidth;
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
      className={cn(PLUS_SUB_CLASS, className)}
      sideOffset={offset ?? 0}
      alignCenter
      style={offset === null ? { ...style, opacity: 0 } : style}
      {...props}
    >
      <InPlusSub.Provider value={true}>{children}</InPlusSub.Provider>
    </DropdownMenuSubContent>
  );
}

export function PlusMenuGroup({ children }: { children: ReactNode }) {
  return (
    <DropdownMenuGroup className="plus-menu-group">{children}</DropdownMenuGroup>
  );
}

export function usePlusCloseOnNoResults(noResults: boolean, close: () => void) {
  const closeRef = useRef(close);
  closeRef.current = close;
  useLayoutEffect(() => {
    if (noResults) closeRef.current();
  }, [noResults]);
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
  connectedApps: "Connected apps",
  skillList: "Skill list",
};

export const PLUS_ITEM_DESCRIPTIONS = {
  uploadAudio: "Transcribe or ask about a clip",
  library: "Browse and search your files",
  webSearch: "Search the live web",
  tools: "Run code and call tools",
  createImage: "Visualize anything",
  deepResearch: "Get a detailed, cited report",
  chatWithFiles: "Ask questions about your docs",
  browserUse: "Control the in-app browser",
  computerUse: "Control your desktop",
  mcp: "Connect servers and plugins",
  skills: "Load agent skills when relevant",
  memory: "Remember things across chats",
  enhancePrompt: "Polish your message",
  savedPrompts: "Reuse prompts and lists",
  compareChat: "Two models side by side",
  exportChat: "JSONL, CSV, Markdown, HTML or PDF",
  projects: "Start a chat in a project",
  characters: "One persona or a whole group",
  assistants: "Chat with a task helper",
  permissions: "Sandbox and approval mode",
} as const;

export function plusOffText(label: string): string {
  return `Turn ${/^[A-Z]{2,}/.test(label) ? label : label.toLowerCase()} off`;
}

const SEARCH_LABELS: Record<string, string> = {
  ...PLUS_ITEM_LABELS,
  uploadAudio: "Upload audio",
  characters: "Chat with a character",
  assistants: "Assistant chat",
  permissions: "Tool permissions",
  addConnectors: "Connect apps",
  addSkill: "Add skill",
};

const SEARCH_KEYWORDS: Record<string, string> = {
  addFiles: "attach upload image photo pdf document file",
  uploadAudio: "voice sound mp3 wav transcribe",
  library: "attach saved generated",
  webSearch: "internet browse google online",
  tools: "code python terminal run execute",
  createImage: "picture image generate draw art visualize mcp",
  deepResearch: "research report sources",
  chatWithFiles: "rag documents pdf knowledge",
  browserUse: "browser web agent click",
  computerUse: "desktop screen mouse agent",
  mcp: "servers plugins connectors connected apps integrations",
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
  addConnectors: "mcp plugins integrations apps",
  addSkill: "new create skill",
};

/** Descriptions are left out: their incidental words matched unrelated rows. */
export function matchesPlusQuery(
  key: string,
  query: string,
  label?: string,
): boolean {
  const hay = [label, SEARCH_LABELS[key], SEARCH_KEYWORDS[key]].join(" ");
  return plusSearchMatches(hay, query, [label, SEARCH_LABELS[key]].join(" "));
}

// Rows shown under their Settings > Chat menu name, so a translated label is searchable too.
const MENU_LABEL_KEYS = new Set([
  "addFiles", "library", "webSearch", "tools", "deepResearch", "browserUse", "computerUse",
  "chatWithFiles", "mcp", "skills", "memory", "enhancePrompt", "savedPrompts", "compareChat",
  "exportChat", "createImage",
]);

/** The row's label in the UI language, matched alongside the English names and keywords. */
export function usePlusSearchLabel(): (key: string) => string | undefined {
  const t = useT();
  return (key) => {
    if (key === "projects") return t("chatComposer.projects");
    if (key === "characters") return t("characters.plusMenu");
    if (key === "assistants") return t("characters.plusMenuAssistant");
    return MENU_LABEL_KEYS.has(key)
      ? t(`settings.chat.menu.${key}` as TranslationKey)
      : undefined;
  };
}

export const PlusMenuQueryContext = createContext("");

/** A search pick means "use this", so it only switches on. */
export function usePlusToggle(): (on: boolean) => boolean {
  const searching = useContext(PlusMenuQueryContext) !== "";
  return (on) => searching || !on;
}

const ITEM_SELECT = "menu.itemSelect";
const RESULT_ROWS =
  '[role="menuitem"]:not([data-disabled]):not(.plus-customize-btn)';
const COMPOSER_SURFACE_SELECTOR = ".unsloth-composer-surface";

/** Typing in the composer searches the open panel; a pick takes the query back out. */
const PASTE_SKILL = /(?:^|\s)(:[a-z]{2})$/;
const COMMAND = /^\/(skills|context|compact|rewind)\s*$/i;

export function usePlusMenuSearch(
  open: boolean,
  text: string,
  setText: (text: string) => void,
  inputRef: RefObject<HTMLTextAreaElement | null>,
  onClose: () => void,
  onOpenFromAt?: () => void,
  triggers = "@",
) {
  const base = useRef<string | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const openFromAtRef = useRef(onOpenFromAt);
  openFromAtRef.current = onOpenFromAt;
  const contentRef = useRef<HTMLDivElement>(null);
  // Held from a pick until the text moves again, so the picked row's onSelect still sees the search.
  const picked = useRef<string | null>(null);
  const atBase = useRef<string | null>(null);
  const atSeen = useRef(false);
  const trigger = useRef("@");
  if (!open) {
    base.current = null;
    picked.current = null;
    atSeen.current = false;
  } else if (atBase.current !== null) base.current = atBase.current;
  else if (base.current === null || !text.startsWith(base.current))
    base.current = text;
  if (text !== base.current) picked.current = null;
  const typed = open ? text.slice(base.current?.length ?? 0) : "";
  const viaAt = open && atBase.current !== null;
  const untriggered = typed.startsWith(trigger.current) ? typed.slice(1) : typed;
  if (viaAt && typed.startsWith(trigger.current)) atSeen.current = true;
  const atGone =
    viaAt &&
    atSeen.current &&
    picked.current === null &&
    (!text.startsWith(atBase.current ?? "") || !typed.startsWith(trigger.current));
  const query = open
    ? (picked.current ?? (viaAt ? untriggered : typed).trim())
    : "";
  useLayoutEffect(() => {
    if (atGone) onCloseRef.current();
  }, [atGone]);

  // On the document: dictation remounts the textarea.
  useEffect(() => {
    if (open) return;
    const onInput = (event: Event) => {
      const input = inputRef.current;
      if (!input || event.target !== input) return;
      const { inputType, data, isComposing } = event as InputEvent;
      if (inputType !== "insertText" || isComposing) return;
      const { value, selectionStart, selectionEnd } = input;
      if (!openFromAtRef.current || selectionStart !== value.length || selectionEnd !== value.length) return;
      // The Agent opens on / at any word, and has no skill to paste.
      const slashAnywhere = triggers.includes("/");
      const paste = slashAnywhere ? null : PASTE_SKILL.exec(value);
      if (paste) {
        trigger.current = ":";
        atBase.current = value.slice(0, -paste[1].length);
        openFromAtRef.current();
        return;
      }
      if (data !== "@" && data !== "/") return;
      const before = value.slice(0, -1);
      if (before && ((data === "/" && !slashAnywhere) || !/\s$/.test(before))) return;
      trigger.current = data;
      atBase.current = before;
      openFromAtRef.current();
    };
    document.addEventListener("input", onInput, true);
    return () => document.removeEventListener("input", onInput, true);
  }, [open, inputRef, triggers]);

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
  const best = useCallback(
    () => {
      const list = rows();
      const wanted = query.toLowerCase();
      const text = (row: HTMLElement) => row.textContent?.trim().toLowerCase() ?? "";
      return list.find((row) => text(row).startsWith(wanted)) ?? list.find((row) => text(row).includes(wanted)) ?? list[0] ?? null;
    },
    [query, rows],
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
  const moved = useRef(false);
  const highlightFirst = useCallback(() => {
    if (query && !moved.current) setActive(best());
  }, [query, best, setActive]);
  const active = useCallback(
    () =>
      contentRef.current?.querySelector<HTMLElement>("[data-plus-active]") ??
      null,
    [],
  );

  const reset = () => {
    base.current = null;
    picked.current = null;
    atBase.current = null;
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

  // Capture phase: before the composer's handlers, so Enter picks instead of sending.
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
        moved.current = true;
        setActive(list[next]);
      } else if (event.key === "Enter" && !event.shiftKey) {
        if (COMMAND.test(textRef.current)) return onCloseRef.current();
        (current ?? (query ? list[0] : undefined))?.click();
      } else if (event.key === "Tab" && !event.shiftKey && (current || query)) {
        (current ?? list[0])?.click();
      } else if (
        event.key === "ArrowRight" &&
        current?.getAttribute("data-slot") === "dropdown-menu-sub-trigger"
      ) {
        current.click();
      } else if (event.key === "Escape") {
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

  // The query stays until close: clearing it now would unmount the row mid-select.
  const restoreDraft = useCallback(() => {
    const before = base.current;
    if (before === null || textRef.current === before) return;
    const typed = textRef.current.slice(before.length);
    const opened = atBase.current !== null && typed.startsWith(trigger.current);
    picked.current = (opened ? typed.slice(1) : typed).trim();
    flushSync(() => setTextRef.current(before));
  }, []);

  // Capture runs before the item's onSelect, so the draft is restored first.
  useEffect(() => {
    if (!open) return;
    const onPick = restoreDraft;
    document.addEventListener(ITEM_SELECT, onPick, true);
    return () => document.removeEventListener(ITEM_SELECT, onPick, true);
  }, [open, restoreDraft]);

  // Rows remounting as the list refilters can take focus; it goes back to the composer.
  useLayoutEffect(() => {
    if (!open) return;
    moved.current = false;
    setActive(query ? best() : null);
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
    const frame = requestAnimationFrame(reclaim);
    return () => cancelAnimationFrame(frame);
  }, [open, query, best, setActive, focusInput]);

  useEffect(() => {
    if (!open) return;
    let detach: (() => void) | undefined;
    let frame = 0;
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
        content.toggleAttribute("data-more-above", viewport.scrollTop > 1);
        content.toggleAttribute(
          "data-scrollable",
          viewport.scrollHeight > viewport.clientHeight + 1,
        );
        content.toggleAttribute(
          "data-scrollbar-space",
          viewport.offsetWidth > viewport.clientWidth,
        );
        const top = viewport.getBoundingClientRect().top;
        let pinned: HTMLElement | undefined;
        const headings = viewport.querySelectorAll<HTMLElement>(
          ".plus-menu-section",
        );
        let sticky = false;
        let next: HTMLElement | undefined;
        for (const heading of headings) {
          const stuck =
            viewport.scrollTop > 0 &&
            heading.getBoundingClientRect().top <= top + 1;
          heading.toggleAttribute("data-stuck", stuck);
          // The image picker's static labels scroll away, so they are never copied.
          if (getComputedStyle(heading).position !== "sticky") continue;
          sticky = true;
          if (stuck) {
            pinned = heading;
            next = undefined;
          } else next ??= heading;
        }
        content.toggleAttribute("data-plus-sections", sticky);
        let push = 0;
        if (pinned && next) {
          const band =
            pinned.offsetHeight +
            (Number.parseFloat(getComputedStyle(pinned).top) || 0);
          push = Math.max(0, band - (next.getBoundingClientRect().top - top));
        }
        content.style.setProperty("--plus-push", `${push}px`);
        const label = pinned?.textContent ?? undefined;
        if (content.dataset.plusHeading !== label) {
          if (label) content.dataset.plusHeading = label;
          else delete content.dataset.plusHeading;
        }
      };
      update();
      // WebKit without `overflow: clip`: the viewport bleeds past the foot.
      const pin = () => {
        if (content.scrollTop) content.scrollTop = 0;
      };
      content.addEventListener("scroll", pin, { passive: true });
      viewport.addEventListener("scroll", update, { passive: true });
      // Rows can grow after open (late fonts) without resizing the viewport.
      const observer = new ResizeObserver(update);
      const watch = () => {
        observer.disconnect();
        observer.observe(viewport);
        for (const child of viewport.children) observer.observe(child);
      };
      watch();
      // Swapping in the image picker keeps the viewport's size and scroll, so no other update runs.
      const swapped = new MutationObserver(() => {
        watch();
        update();
      });
      swapped.observe(viewport, { childList: true });
      detach = () => {
        content.removeEventListener("scroll", pin);
        viewport.removeEventListener("scroll", update);
        observer.disconnect();
        swapped.disconnect();
      };
    };
    attach();
    return () => {
      cancelAnimationFrame(frame);
      detach?.();
    };
  }, [open, query]);

  return { query, trigger: viaAt ? trigger.current : null, viaAt, pasting: viaAt && trigger.current === ":", highlightFirst, onKeyDown, reset, restoreDraft, contentRef, contentProps };
}

export { PLUS_MENU_SECTIONS, plusHeadingLabel, plusMenuGroups, plusRowSegments } from "@/features/chat/stores/plus-menu-prefs-store";

const COMPOSER_SURFACE = ".unsloth-composer-surface";
const PANEL_GAP = 6;

export interface PlusMenuPlacement {
  width: number;
  radius: string;
  sideOffset: number;
  alignOffset: number;
  side: "top" | "bottom";
}

const PANEL_MIN_BELOW = 300;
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
  // Expanded composer: opens up from the + over it.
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
  // Kept while closed, or the exit animation runs at the default side and width.
  return placement;
}

export function PlusMenuFooter() {
  return (
    <>
      <div className="plus-menu-footer" aria-hidden="true">
        Type to search features
      </div>
      <div className="plus-menu-dock" />
    </>
  );
}

/** Goes in the panel's `outside` slot: inside the scrolling viewport, WebKitGTK's compositor stops drawing it once the list scrolls. */
export function PlusMenuSettingsButton({ onOpen }: { onOpen?: () => void }) {
  const t = useT();
  const label = t("composerSettings.settings");
  return (
    <DropdownMenuItem
      className="plus-customize-btn"
      aria-label={label}
      title={label}
      onSelect={() =>
        afterPlusPanelCloses(
          onOpen ??
            (() =>
              useSettingsDialogStore.getState().openDialog("chat", {
                scrollTarget: "chat-menu",
              })),
        )
      }
    >
      <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} />
    </DropdownMenuItem>
  );
}
