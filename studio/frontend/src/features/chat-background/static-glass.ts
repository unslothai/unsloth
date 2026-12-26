// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/*
 * Chromium recomputes a backdrop-filter on every frame that draws anything over it, so a spinner in the sidebar
 * re-blurred the whole sidebar at the display rate (#24446). Behind the sidebar there is only the wallpaper and the
 * page colour, so while those hold still the sidebar paints a copy of them blurred once, under its own fill, and
 * drops its backdrop-filter. The copy mirrors the backdrop at the sidebar's edges as Chromium's backdrop-filter
 * does, so the two match to within rounding. Anything that moves or changes switches back to the live blur first.
 */

import { visibleInterval } from "../../lib/visible-interval.ts";
import { GLASS_MOVING_ATTR, STATIC_GLASS_ATTR, resumeStandingGlass } from "./glass-motion.ts";
import { softwareCompositing } from "./software-compositing.ts";

export { STATIC_GLASS_ATTR };
const HOST = '[data-slot="sidebar-inner"]';
// Pinned under the Desktop title bar (Windows, Linux) the glass is the frame's 100vw ::before, masked to the column and strip.
const FRAME = '[data-slot="sidebar-container"][data-windows-glass-frame]';
const MASK_PROPS = ["image", "size", "position", "repeat", "origin", "clip", "composite", "mode"].flatMap((p) => [
  `mask-${p}`,
  `-webkit-mask-${p}`,
]);
const POLL_MS = 300;
/** A layout must hold this long before the copy replaces the live blur. */
export const STABLE_MS = 400;
const UNPAINTED_ATTRS = new Set(["aria-hidden", "data-aria-hidden", "data-modal-lock-region", "inert"]);
const OFF_KEY = "unsloth_static_glass";

const TRANSPARENT = new Set(["rgba(0, 0, 0, 0)", "transparent"]);

export function chromiumEngine(ua = typeof navigator === "undefined" ? "" : navigator.userAgent): boolean {
  return /(?:Chrome|Chromium|Edg)\//.test(ua) && !/(?:Firefox|FxiOS)\//.test(ua);
}

/** How far past an edge a blur reaches: three standard deviations, plus a pixel of rounding. */
export function blurReach(filter: string): number {
  let reach = 0;
  for (const m of filter.matchAll(/blur\(\s*([\d.]+)px\s*\)/g)) reach = Math.max(reach, Number(m[1]));
  return reach ? Math.ceil(reach * 3) + 1 : 0;
}

export interface Tile {
  /** Where the tile sits, in the host's coordinates. */
  x: number;
  y: number;
  w: number;
  h: number;
  /** The host-coordinate origin of the backdrop the tile shows before it is flipped. */
  sx: number;
  sy: number;
  flipX: boolean;
  flipY: boolean;
}

/** The host's backdrop and its mirror images in a band `r` wide around it, as Chromium extends a backdrop. */
export function mirrorTiles(w: number, h: number, r: number): Tile[] {
  const spans = (size: number) =>
    r > 0
      ? ([
          [-r, r, true],
          [0, size, false],
          [size, r, true],
        ] as const)
      : ([[0, size, false]] as const);
  const tiles: Tile[] = [];
  for (const [x, tw, flipX] of spans(w)) {
    for (const [y, th, flipY] of spans(h)) {
      const edgeX = x < 0 ? 0 : w;
      const edgeY = y < 0 ? 0 : h;
      tiles.push({
        x,
        y,
        w: tw,
        h: th,
        sx: flipX ? 2 * edgeX - x - tw : x,
        sy: flipY ? 2 * edgeY - y - th : y,
        flipX,
        flipY,
      });
    }
  }
  return tiles;
}

function disabledByUser(): boolean {
  try {
    return globalThis.localStorage?.getItem(OFF_KEY) === "0";
  } catch {
    return false;
  }
}

const fillOf = (style: CSSStyleDeclaration): string | null => {
  if (style.backgroundImage !== "none") return null;
  return TRANSPARENT.has(style.backgroundColor) ? "" : style.backgroundColor;
};

/** Backgrounds painted under and over the wallpaper under the glass, bottom first; null if any is an image. */
function columnFills(from: HTMLElement | null, wallpaper: HTMLElement): { under: string[]; over: string[] } | null {
  const workspace = wallpaper.parentElement;
  if (!workspace) return null;
  const over: string[] = [];
  let node = from;
  for (; node && node !== workspace; node = node.parentElement) {
    const fill = fillOf(getComputedStyle(node));
    if (fill === null) return null;
    if (fill) over.unshift(fill);
  }
  if (node !== workspace) return null;
  const under: string[] = [];
  for (let n: HTMLElement | null = workspace; n; n = n.parentElement) {
    const fill = fillOf(getComputedStyle(n));
    if (fill === null) return null;
    if (fill) under.unshift(fill);
  }
  // The canvas takes the root's background, or <body>'s when the root has none: either way it is opaque.
  if (!under.length) return null;
  return { under, over };
}

// Rules keyed on the wallpaper's place in the page (`> .chat-wallpaper::after` on pages) miss the copies, so each
// copy takes the wallpaper's own pseudo-elements on or off.
const PSEUDOS = ["::before", "::after"] as const;
export const NO_PSEUDO_ATTR = { "::before": "data-static-no-before", "::after": "data-static-no-after" } as const;
const pseudoOff = (el: HTMLElement) => PSEUDOS.filter((p) => getComputedStyle(el, p).content === "none");

const layers = (fills: string[]) => fills.map((c) => `linear-gradient(${c}, ${c})`).reverse().join(", ");

/** The style drawing a surface's glass, and its filter. Under a still copy the computed filter is none: read the attribute. */
export function glassLayer(el: HTMLElement): { style: CSSStyleDeclaration; filter: string } | null {
  const still = el.getAttribute(STATIC_GLASS_ATTR);
  if (still) return { style: getComputedStyle(el, el.matches(FRAME) ? "::before" : null), filter: still };
  for (const pseudo of [null, "::before"]) {
    const style = getComputedStyle(el, pseudo);
    const filter = style.backdropFilter || style.getPropertyValue("-webkit-backdrop-filter");
    if (filter && filter !== "none") return { style, filter };
  }
  return null;
}

/** The element whose glass the copy replaces: the frame (glass on its ::before) or the sidebar itself. */
interface Target {
  host: HTMLElement;
  frame: boolean;
}

function findTarget(): Target | null {
  const frame = document.querySelector<HTMLElement>(FRAME);
  if (frame) return { host: frame, frame: true };
  const host = document.querySelector<HTMLElement>(HOST);
  return host ? { host, frame: false } : null;
}

const glassStyle = (t: Target) => getComputedStyle(t.host, t.frame ? "::before" : null);

/** The glass's box in viewport pixels: the frame's ::before resolves to pixels as an absolutely placed box. */
function glassRect(t: Target): { left: number; top: number; width: number; height: number } {
  const r = t.host.getBoundingClientRect();
  if (!t.frame) return { left: r.left, top: r.top, width: r.width, height: r.height };
  const cs = glassStyle(t);
  return {
    left: r.left + (parseFloat(cs.left) || 0),
    top: r.top + (parseFloat(cs.top) || 0),
    width: parseFloat(cs.width) || 0,
    height: parseFloat(cs.height) || 0,
  };
}

const maskOf = (t: Target) => (t.frame ? MASK_PROPS.map((p) => glassStyle(t).getPropertyValue(p)).join(";") : "");

function blocked(t: Target, wallpaper: HTMLElement): boolean {
  const host = t.host;
  return (
    !wallpaper.isConnected ||
    !wallpaper.parentElement?.contains(host) ||
    (t.frame
      ? glassStyle(t).content === "none" ||
        // The docked Run settings panel sits under the frame's column on the right: its text is in the backdrop.
        parseFloat(getComputedStyle(host).getPropertyValue("--studio-chat-settings-docked-width")) > 0
      : host.closest('[data-windows-glass-frame]') !== null) ||
    host.closest('[data-mobile="true"]') !== null ||
    // An unpinned Desktop sidebar slides out over the chat, whose text is then in the backdrop.
    host.closest('[data-collapsible="zero"]') !== null ||
    host.closest('[data-slot="sidebar"]')?.getAttribute("data-variant") !== "sidebar" ||
    document.querySelector('[data-slot="page-wallpaper-blur"]') !== null ||
    wallpaper.querySelector("video, canvas, iframe, [data-entering], [data-departing]") !== null
  );
}

/** Paint the sidebar's glass from a still copy of its backdrop while that backdrop is still; returns stop(). */
export function startStaticGlass(wallpaper: HTMLElement): () => void {
  if (!chromiumEngine() || disabledByUser()) return () => undefined;
  let engaged: { host: HTMLElement; layer: HTMLElement; key: string; filter: string } | null = null;
  let pending: { key: string; since: number } | null = null;
  let version = 0;
  let live: { host: HTMLElement; filter: string } | null = null;

  const disengage = () => {
    if (!engaged) return;
    engaged.host.removeAttribute(STATIC_GLASS_ATTR);
    engaged.layer.remove();
    engaged = null;
    resumeStandingGlass();
  };

  // glass-motion.ts holds the blur off while things move; the backdrop is still, so the copy uses the last blur seen.
  const liveFilter = (t: Target): string => {
    const style = glassStyle(t);
    const filter = style.backdropFilter || style.getPropertyValue("-webkit-backdrop-filter");
    if (filter && filter !== "none") live = { host: t.host, filter };
    else if (t.host.hasAttribute(GLASS_MOVING_ATTR) && live?.host === t.host) return live.filter;
    return filter;
  };

  const build = (t: Target, filter: string, fills: { under: string[]; over: string[] }) => {
    const container = (t.frame ? t.host : t.host.parentElement) as HTMLElement;
    const c = container.getBoundingClientRect();
    const hr = glassRect(t);
    const wr = wallpaper.getBoundingClientRect();
    const opacity = getComputedStyle(wallpaper).opacity;
    const off = pseudoOff(wallpaper);
    const r = blurReach(filter);
    const layer = document.createElement("div");
    layer.className = "glass-static";
    layer.setAttribute("aria-hidden", "true");
    Object.assign(layer.style, {
      left: `${hr.left - c.left}px`,
      top: `${hr.top - c.top}px`,
      width: `${hr.width}px`,
      height: `${hr.height}px`,
    });
    if (t.frame) {
      // Under the frame's ::before (z-index 1), which keeps its fill and sheen, and cut to the same shape.
      layer.style.zIndex = "0";
      const cs = glassStyle(t);
      for (const p of MASK_PROPS) layer.style.setProperty(p, cs.getPropertyValue(p));
    }
    const group = document.createElement("div");
    group.className = "glass-static-copy";
    Object.assign(group.style, {
      left: `${-r}px`,
      top: `${-r}px`,
      width: `${hr.width + 2 * r}px`,
      height: `${hr.height + 2 * r}px`,
      filter,
    });
    for (const t of mirrorTiles(hr.width, hr.height, r)) {
      const tile = document.createElement("div");
      tile.className = "glass-static-tile";
      Object.assign(tile.style, {
        left: `${t.x + r}px`,
        top: `${t.y + r}px`,
        width: `${t.w}px`,
        height: `${t.h}px`,
        backgroundImage: layers(fills.under),
        transform: t.flipX || t.flipY ? `scale(${t.flipX ? -1 : 1}, ${t.flipY ? -1 : 1})` : "",
      });
      const copy = wallpaper.cloneNode(true) as HTMLElement;
      for (const p of off) copy.setAttribute(NO_PSEUDO_ATTR[p], "");
      Object.assign(copy.style, {
        position: "absolute",
        inset: "auto",
        left: `${wr.left - hr.left - t.sx}px`,
        top: `${wr.top - hr.top - t.sy}px`,
        width: `${wr.width}px`,
        height: `${wr.height}px`,
        opacity,
      });
      tile.append(copy);
      if (fills.over.length) {
        const over = document.createElement("div");
        over.className = "glass-static-over";
        over.style.backgroundImage = layers(fills.over);
        tile.append(over);
      }
      group.append(tile);
    }
    layer.append(group);
    return layer;
  };

  const sync = () => {
    // In a scaled window only Chromium's software compositor samples the backdrop's edges by another rule.
    const t = window.devicePixelRatio === 1 || !softwareCompositing() ? findTarget() : null;
    const host = t?.host;
    if (engaged && engaged.host !== host) disengage();
    if (!t || !host?.parentElement || blocked(t, wallpaper)) {
      disengage();
      pending = null;
      return;
    }
    const filter = engaged ? engaged.filter : liveFilter(t);
    const fills = filter && filter !== "none" ? columnFills(t.frame ? host : host.parentElement, wallpaper) : null;
    if (!fills) {
      disengage();
      pending = null;
      return;
    }
    const hr = glassRect(t);
    const wr = wallpaper.getBoundingClientRect();
    const key = [
      t.frame, maskOf(t), hr.left, hr.top, hr.width, hr.height,
      wr.left, wr.top, wr.width, wr.height,
      getComputedStyle(wallpaper).opacity, pseudoOff(wallpaper).join(), filter, fills.under.join(), fills.over.join(), version,
    ].join("|");
    if (engaged) {
      if (engaged.key === key) return;
      disengage();
    }
    if (hr.width < 8 || hr.height < 8) {
      pending = null;
      return;
    }
    const now = performance.now();
    if (pending?.key !== key) {
      pending = { key, since: now };
      return;
    }
    if (now - pending.since < STABLE_MS) return;
    pending = null;
    // Copy and switch in one task, so no frame shows both blurs or neither.
    const layer = build(t, filter, fills);
    const container = t.frame ? host : host.parentElement;
    container.insertBefore(layer, container.firstChild);
    host.setAttribute(STATIC_GLASS_ATTR, filter);
    engaged = { host, layer, key, filter };
  };

  // Something changed what the copy shows: the live blur takes over at once and the copy is rebuilt once it settles.
  let settle: ReturnType<typeof setTimeout> | undefined;
  const changed = () => {
    version++;
    live = null;
    disengage();
    sync();
    clearTimeout(settle);
    settle = setTimeout(sync, STABLE_MS + 1);
  };
  const moving = (event: Event) => {
    const target = event.target;
    if (engaged && target instanceof Node && target.contains(engaged.host)) changed();
  };

  const wallpaperObserver = new MutationObserver((records) => {
    const unpainted = (r: MutationRecord) => r.target === wallpaper && UNPAINTED_ATTRS.has(r.attributeName ?? "");
    if (!records.every(unpainted)) changed();
  });
  wallpaperObserver.observe(wallpaper, { childList: true, subtree: true, attributes: true, characterData: true });
  const rootObserver = new MutationObserver(changed);
  rootObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style", "data-glass", "data-palette", "data-theme"] });
  const resize = new ResizeObserver(changed);
  resize.observe(wallpaper);
  const opts = { capture: true, passive: true } as const;
  document.addEventListener("transitionrun", moving, opts);
  document.addEventListener("animationstart", moving, opts);
  window.addEventListener("resize", changed);
  const stopPoll = visibleInterval(sync, POLL_MS);
  sync();

  return () => {
    stopPoll();
    clearTimeout(settle);
    wallpaperObserver.disconnect();
    rootObserver.disconnect();
    resize.disconnect();
    document.removeEventListener("transitionrun", moving, opts);
    document.removeEventListener("animationstart", moving, opts);
    window.removeEventListener("resize", changed);
    disengage();
    pending = null;
  };
}
