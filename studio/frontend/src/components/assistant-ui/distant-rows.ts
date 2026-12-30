// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// index.css skips marked rows.
export const ROW_DISTANT_ATTRIBUTE = "data-row-distant";
export const ROW_REACH_PX = 1500;
const GATE_ATTRIBUTE = "data-message-row-containment";
const ROW_SELECTOR = "[data-role][data-message-id]";
const NUMBERED_EQUATION = ".eqn-num, .mml-eqn-num";

/** Must exceed content-visibility margins. */
export const rowReachPx = (windowHeight: number): number =>
  Math.max(ROW_REACH_PX, Math.ceil(2 * (Number.isFinite(windowHeight) ? windowHeight : 0)));

type Adjust = (deltaPx: number) => unknown;
type Watch = { observer: IntersectionObserver; reach: number; rows: Set<Element> };

const watches = new Map<Element, Watch>();
const adjusters = new WeakMap<Element, Adjust>();

function firstVisibleRow(viewport: Element): { anchor: Element; before: number } | null {
  const rows = viewport.querySelectorAll(ROW_SELECTOR);
  const fold = viewport.getBoundingClientRect().top;
  let lo = 0;
  let hi = rows.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].getBoundingClientRect().bottom > fold) {
      found = mid;
      hi = mid - 1;
    } else lo = mid + 1;
  }
  if (found < 0) return null;
  return { anchor: rows[found], before: rows[found].getBoundingClientRect().top };
}

function toggleRows(viewport: Element, changes: Array<[Element, boolean]>) {
  const known = changes.length > 0 ? firstVisibleRow(viewport) : null;
  for (const [row, on] of changes) row.toggleAttribute(ROW_DISTANT_ATTRIBUTE, on);
  if (!known || !known.anchor.isConnected) return;
  const delta = known.anchor.getBoundingClientRect().top - known.before;
  if (Math.abs(delta) < 0.5) return;
  const owner = adjusters.get(viewport);
  if (owner) owner(delta);
  else viewport.scrollTo({ top: viewport.scrollTop + delta, behavior: "instant" });
}

const wanted = new WeakMap<Element, boolean>();
const settling = new WeakMap<Element, Set<Element>>();

/** Two frames let the engine record the row's size before skipping. */
function settleLater(viewport: Element, rows: Element[]) {
  let pending = settling.get(viewport);
  const scheduled = pending !== undefined;
  if (!pending) {
    pending = new Set();
    settling.set(viewport, pending);
  }
  for (const row of rows) pending.add(row);
  if (scheduled) return;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const due = settling.get(viewport);
    settling.delete(viewport);
    if (!due) return;
    const changes: Array<[Element, boolean]> = [];
    for (const row of due) {
      if (row.isConnected && wanted.get(row) && !row.hasAttribute(ROW_DISTANT_ATTRIBUTE)) changes.push([row, true]);
    }
    toggleRows(viewport, changes);
  }));
}

function createObserver(viewport: Element, reach: number): IntersectionObserver {
  return new IntersectionObserver((entries) => {
    // Skipping wide rows loses horizontal scroll; numbered equations would renumber.
    const distant = entries.map(({ target, boundingClientRect, rootBounds }) =>
      rootBounds !== null &&
      (boundingClientRect.bottom < rootBounds.top || boundingClientRect.top > rootBounds.bottom) &&
      target.scrollWidth <= target.clientWidth &&
      target.querySelector(NUMBERED_EQUATION) === null
    );
    const release: Array<[Element, boolean]> = [];
    const skip: Element[] = [];
    entries.forEach(({ target }, i) => {
      wanted.set(target, distant[i]);
      if (!distant[i] && target.hasAttribute(ROW_DISTANT_ATTRIBUTE)) release.push([target, false]);
      else if (distant[i] && !target.hasAttribute(ROW_DISTANT_ATTRIBUTE)) skip.push(target);
    });
    toggleRows(viewport, release);
    if (skip.length > 0) settleLater(viewport, skip);
  }, { root: viewport, rootMargin: `${reach}px 0px` });
}

const windowHeight = (): number => (typeof window === "undefined" ? 0 : window.innerHeight);

function refreshReach() {
  const reach = rowReachPx(windowHeight());
  for (const [viewport, watch] of watches) {
    if (watch.reach === reach) continue;
    watch.observer.disconnect();
    watch.reach = reach;
    watch.observer = createObserver(viewport, reach);
    for (const row of watch.rows) watch.observer.observe(row);
  }
}

/** Call before Select All, or WebKit makes the reader jump. */
export function releaseAllRows() {
  for (const [viewport, watch] of watches) {
    const changes: Array<[Element, boolean]> = [];
    for (const row of watch.rows) if (row.hasAttribute(ROW_DISTANT_ATTRIBUTE)) changes.push([row, false]);
    toggleRows(viewport, changes);
  }
}

function onKeyDown(event: KeyboardEvent) {
  if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "a") return;
  const target = event.target as Element | null;
  if (target?.closest?.("input, textarea, [contenteditable=true]")) return;
  releaseAllRows();
}

let resizeHooked = false;

export function observeDistantRow(row: HTMLElement, adjust?: Adjust) {
  if (typeof document === "undefined" || !document.documentElement.hasAttribute(GATE_ATTRIBUTE)) return;
  const viewport = row.closest(".aui-thread-viewport");
  if (!viewport || typeof IntersectionObserver === "undefined") return;
  if (adjust) adjusters.set(viewport, adjust);
  if (!resizeHooked && typeof window !== "undefined") {
    resizeHooked = true;
    window.addEventListener("resize", refreshReach, { passive: true });
    document.addEventListener("keydown", onKeyDown, true);
  }

  let watch = watches.get(viewport);
  if (!watch) {
    const reach = rowReachPx(windowHeight());
    watch = { observer: createObserver(viewport, reach), reach, rows: new Set() };
    watches.set(viewport, watch);
  }
  watch.rows.add(row);
  watch.observer.observe(row);
  const own = watch;
  return () => {
    own.observer.unobserve(row);
    own.rows.delete(row);
    if (own.rows.size === 0) {
      own.observer.disconnect();
      if (watches.get(viewport) === own) watches.delete(viewport);
    }
    wanted.delete(row);
    row.removeAttribute(ROW_DISTANT_ATTRIBUTE);
  };
}
