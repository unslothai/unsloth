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
const scopeListeners = new Set<() => void>();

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
  for (const listener of scopeListeners) listener();
  return () => {
    insetScopes.delete(element);
  };
}

export const COMPOSER_CLEARANCE_VAR = "--studio-composer-clearance";
// 16px inset + 44px button + 16px gap
const CORNER_RAIL_COLUMN = 76;
const CORNER_CARD_AIR = 32;
const composerClearances = new Map<object, number>();
const crowded = new Set<object>();

function applyComposerClearance(): void {
  const lift = Math.max(0, ...composerClearances.values());
  cornerInsets.style.setProperty(COMPOSER_CLEARANCE_VAR, lift > 0 ? `${lift}px` : "");
}

const cornerRails = () =>
  [...insetScopes].filter((scope) => scope.dataset.overlayRail !== undefined);

function widestRailCard(): number {
  const widths = cornerRails().flatMap((rail) =>
    [...rail.children].map((card) => (card as HTMLElement).offsetWidth),
  );
  return Math.max(0, ...widths) + CORNER_CARD_AIR;
}

function cardStackHeight(): number {
  const heights = cornerRails().map((rail) =>
    [...rail.children].reduce(
      (sum, card) => sum + (card as HTMLElement).offsetHeight,
      0,
    ),
  );
  return Math.max(0, ...heights);
}

function hideCrowdedCards(): void {
  for (const rail of cornerRails())
    rail.style.visibility = crowded.size > 0 ? "hidden" : "";
}

/** Lifts the rail while `composer` reaches its column (#14146); `clearCards` measures that by the widest card up,
 *  and with "or-hide" cards that find no room above it wait until it is gone. */
export function watchComposerClearance(
  composer: HTMLElement,
  uiSpaceScale = 1,
  clearCards: boolean | "or-hide" = false,
): () => void {
  const key = {};
  const apply = () => {
    const rect = composer.getBoundingClientRect();
    const intrudes =
      rect.height > 0 &&
      window.innerWidth - rect.right <
        Math.max(
          CORNER_RAIL_COLUMN * uiSpaceScale,
          clearCards ? widestRailCard() : 0,
        );
    const lift = intrudes ? Math.round(window.innerHeight - rect.top - 8) : 0;
    if (lift > 0) composerClearances.set(key, lift);
    else composerClearances.delete(key);
    if (clearCards === "or-hide") {
      if (lift > 0 && rect.top - 8 < cardStackHeight()) crowded.add(key);
      else crowded.delete(key);
      hideCrowdedCards();
    }
    applyComposerClearance();
  };
  apply();
  const observer = new ResizeObserver(() => {
    apply();
    if (clearCards) requestAnimationFrame(() => observed && apply());
  });
  let observed = true;
  observer.observe(composer);
  const observeRails = () => {
    for (const rail of cornerRails()) observer.observe(rail);
  };
  if (clearCards) {
    observeRails();
    scopeListeners.add(observeRails);
  }
  window.addEventListener("resize", apply);
  // A popover that is still growing in reads lower than it will be.
  composer.addEventListener("animationend", apply);
  return () => {
    observed = false;
    composer.removeEventListener("animationend", apply);
    observer.disconnect();
    scopeListeners.delete(observeRails);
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
