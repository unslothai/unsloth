// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const EDGE_OFFSET = 12;
const MOBILE_EDGE_OFFSET = 16;
const HEADER_TOP_OFFSET = 52;
const DESKTOP_TITLEBAR_HEIGHT = 34;

export const CHAT_SETTINGS_INSET_VAR = "--studio-chat-settings-inset";
export const BROWSER_PAGE_INSET_VAR = "--studio-browser-page-inset";
// Only the widest card scales with --ui-space-scale.
const CORNER_CARD_MAX_WIDTH = 448;
const DOWNLOAD_PANEL_WIDTH = 400;
const CORNER_CARD_GUTTERS = 44;

export function chatSettingsInsetMinColumn(uiSpaceScale = 1): number {
  return (
    Math.max(CORNER_CARD_MAX_WIDTH * uiSpaceScale, DOWNLOAD_PANEL_WIDTH) +
    CORNER_CARD_GUTTERS
  );
}

const HEADER_ROUTES = new Set(["/chat", "/images", "/video", "/audio"]);

export type ToastOffset = {
  top: number;
  right: number;
};

export type ToastOffsets = {
  default: ToastOffset;
  mobile: ToastOffset;
};

export function getToastOffsets(
  pathname: string,
  isDesktopApp: boolean,
  usesCustomTitlebar: boolean,
  uiSpaceScale = 1,
): ToastOffsets {
  const hasPageHeader =
    HEADER_ROUTES.has(pathname) || pathname.startsWith("/chat/");
  const titlebarOffset =
    isDesktopApp && (!hasPageHeader || usesCustomTitlebar)
      ? DESKTOP_TITLEBAR_HEIGHT
      : 0;
  const headerTopOffset = Math.round(HEADER_TOP_OFFSET * uiSpaceScale);
  const defaultTopOffset = hasPageHeader ? headerTopOffset : EDGE_OFFSET;
  const mobileTopOffset = hasPageHeader ? headerTopOffset : MOBILE_EDGE_OFFSET;

  return {
    default: {
      top: defaultTopOffset + titlebarOffset,
      right: EDGE_OFFSET,
    },
    mobile: {
      top: mobileTopOffset + titlebarOffset,
      right: MOBILE_EDGE_OFFSET,
    },
  };
}

export function insetPastChatSettings(offset: ToastOffset): {
  top: number;
  right: string;
} {
  return {
    top: offset.top,
    right: `calc(${offset.right}px + max(var(${CHAT_SETTINGS_INSET_VAR}, 0px), var(${BROWSER_PAGE_INSET_VAR}, 0px)))`,
  };
}

type InsetStyle = Pick<
  CSSStyleDeclaration,
  "setProperty" | "removeProperty" | "getPropertyValue"
>;

const insetScopes = new Set<HTMLElement>();
const insetValues = new Map<string, string>();
const insetListeners = new Set<() => void>();

function notifyInsetChange(): void {
  for (const listener of insetListeners) listener();
}

function removeCornerInset(name: string): string {
  const previous = insetValues.get(name) ?? "";
  insetValues.delete(name);
  for (const scope of insetScopes) scope.style.removeProperty(name);
  if (previous) notifyInsetChange();
  return previous;
}

function setCornerInset(name: string, value: string | null): void {
  if (!value) {
    removeCornerInset(name);
    return;
  }
  const changed = insetValues.get(name) !== value;
  insetValues.set(name, value);
  for (const scope of insetScopes) scope.style.setProperty(name, value);
  if (changed) notifyInsetChange();
}

/** Rail cards move without resizing, so ResizeObserver misses it. */
export function subscribeCornerInsets(listener: () => void): () => void {
  insetListeners.add(listener);
  return () => {
    insetListeners.delete(listener);
  };
}

export const cornerInsets: { style: InsetStyle } = {
  style: {
    setProperty: setCornerInset,
    removeProperty: removeCornerInset,
    getPropertyValue: (name: string) => insetValues.get(name) ?? "",
  },
};

export function cornerInsetScope(
  element: HTMLElement | null,
): (() => void) | undefined {
  if (!element) return undefined;
  insetScopes.add(element);
  for (const [name, value] of insetValues) {
    element.style.setProperty(name, value);
  }
  notifyInsetChange();
  return () => {
    insetScopes.delete(element);
  };
}

export const COMPOSER_CLEARANCE_VAR = "--studio-composer-clearance";
const CORNER_RAIL_INSET = 16;
const CORNER_RAIL_GAP = 16;
const composerClearances = new Map<object, number>();
const crowded = new Set<object>();

function applyComposerClearance(): void {
  const lift = Math.max(0, ...composerClearances.values());
  cornerInsets.style.setProperty(COMPOSER_CLEARANCE_VAR, lift > 0 ? `${lift}px` : "");
}

const cornerRails = () =>
  [...insetScopes].filter((scope) => scope.dataset.overlayRail !== undefined);

function hideCrowdedCards(): void {
  for (const rail of cornerRails())
    rail.style.visibility = crowded.size > 0 ? "hidden" : "";
}

/** Where the cards of a rail would sit without a lift; offsets, as rects move with entry animations. */
function cardStack(rail: HTMLElement): { left: number; right: number; height: number } | null {
  const cards = ([...rail.children] as HTMLElement[]).filter(
    (card) =>
      card.offsetWidth > 0 &&
      card.offsetHeight > 0 &&
      // A card the user dragged away has left the stack.
      getComputedStyle(card).position !== "fixed",
  );
  if (cards.length === 0) return null;
  const origin = rail.getBoundingClientRect().left;
  const top = Math.min(...cards.map((card) => card.offsetTop));
  const bottom = Math.max(...cards.map((card) => card.offsetTop + card.offsetHeight));
  return {
    left: origin + Math.min(...cards.map((card) => card.offsetLeft)),
    right: origin + Math.max(...cards.map((card) => card.offsetLeft + card.offsetWidth)),
    height: bottom - top,
  };
}

/** Lifts the corner cards above the composer whenever they would lie over it. An open `menu` counts at any height,
 *  as the cards may already stand above the composer, and cards that find no room between it and the page's header
 *  wait until it is gone. */
export function watchComposerClearance(
  composer: HTMLElement,
  uiSpaceScale = 1,
  menu = false,
): () => void {
  const key = {};
  let watching = true;
  const observer = new ResizeObserver(() => {
    apply();
    if (menu) requestAnimationFrame(() => watching && apply());
  });
  const observed = new Set<Element>();
  const observe = (element: Element) => {
    if (observed.has(element)) return;
    observed.add(element);
    observer.observe(element);
  };
  const apply = () => {
    const rails = cornerRails();
    // Cards come and go, and the desktop app mounts its rail again after an update.
    rails.forEach(observe);
    const stacks = rails.map(cardStack).filter((stack) => stack !== null);
    const rect = composer.getBoundingClientRect();
    const gap = CORNER_RAIL_GAP * uiSpaceScale;
    const intrudes =
      rect.height > 0 &&
      stacks.some(
        (stack) =>
          stack.left - gap < rect.right &&
          stack.right + gap > rect.left &&
          (menu ||
            window.innerHeight - CORNER_RAIL_INSET - stack.height - gap < rect.bottom),
      );
    // Subtracting 8 leaves 8px beside the composer, given the rail's 16px gutter.
    const lift = intrudes ? Math.round(window.innerHeight - rect.top - 8) : 0;
    if (lift > 0) composerClearances.set(key, lift);
    else composerClearances.delete(key);
    if (menu) {
      const header = HEADER_TOP_OFFSET * uiSpaceScale;
      if (lift > 0 && stacks.some((stack) => rect.top - 8 - stack.height < header)) crowded.add(key);
      else crowded.delete(key);
      hideCrowdedCards();
    }
    applyComposerClearance();
  };
  // Its column moves it without resizing it when the sidebar or a side panel opens.
  for (let box: Element | null = composer; box; box = box.parentElement) observe(box);
  apply();
  const unsubscribe = subscribeCornerInsets(apply);
  window.addEventListener("resize", apply);
  // A popover that is still growing in reads lower than it will be.
  if (menu) composer.addEventListener("animationend", apply);
  return () => {
    watching = false;
    if (menu) composer.removeEventListener("animationend", apply);
    observer.disconnect();
    unsubscribe();
    window.removeEventListener("resize", apply);
    composerClearances.delete(key);
    crowded.delete(key);
    hideCrowdedCards();
    applyComposerClearance();
  };
}

type InsetPanel = {
  offsetWidth: number;
  parentElement: { clientWidth: number } | null;
};
type InsetObserver = new (
  callback: () => void,
) => {
  observe(target: object): void;
  disconnect(): void;
};

// Live width: a drag paints the panel before it commits.
export function watchChatSettingsInset(
  root: { style: Pick<CSSStyleDeclaration, "setProperty" | "removeProperty"> },
  panel: InsetPanel | null,
  fallbackWidth: number,
  uiSpaceScale = 1,
  Observer: InsetObserver = ResizeObserver,
): () => void {
  const row = panel?.parentElement ?? null;
  const minColumn = chatSettingsInsetMinColumn(uiSpaceScale);
  let applied: string | null = null;
  const apply = () => {
    const width = panel?.offsetWidth || fallbackWidth;
    const fits = !row || row.clientWidth - width >= minColumn;
    const next = fits ? `${width}px` : null;
    if (next === applied) return;
    applied = next;
    if (next) root.style.setProperty(CHAT_SETTINGS_INSET_VAR, next);
    else root.style.removeProperty(CHAT_SETTINGS_INSET_VAR);
  };
  apply();
  const observer = panel ? new Observer(apply) : null;
  if (row) observer?.observe(row);
  if (panel) observer?.observe(panel);
  return () => {
    observer?.disconnect();
    root.style.removeProperty(CHAT_SETTINGS_INSET_VAR);
  };
}
