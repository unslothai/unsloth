// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { visibleInterval } from "@/lib/visible-interval";
import { useAppliedMaterial, useGlassStrength, useMaterialStore } from "./material";
import { GLASS_MOVING_ATTR, GLASS_SETTLING_ATTR } from "./glass-motion";
import { LENS_CLEAR_HOSTS, LENS_HOSTS, LENS_SCALE, lensDrawn } from "./model";
import { STATIC_GLASS_ATTR, glassLayer } from "./static-glass";

const HOST_FLAG = "data-glass-lens-host";

// React rewrites a text-only element via textContent, deleting a portaled lens.
const textOnly = (el: HTMLElement) =>
  [...el.childNodes].every((n) => n.nodeType === Node.TEXT_NODE || (n as Element).classList?.contains("glass-lens"));

const STRIP_PANEL =
  'html[data-glass][data-sidebar-glass-frame][data-chat-wallpaper-workspace-ready]:not(.webkit-legacy-compositor) aside[data-chat-settings-layout="docked"]';
const glassSource = (host: HTMLElement): HTMLElement =>
  (host.matches(STRIP_PANEL) &&
    document.querySelector<HTMLElement>('[data-slot="sidebar-container"][data-windows-glass-frame]')) ||
  host;

function drawsGlass(el: HTMLElement): boolean {
  const { width, height } = el.getBoundingClientRect();
  if (width < 8 || height < 8 || textOnly(el)) return false;
  if (el.matches(STRIP_PANEL)) return true;
  return el.matches(LENS_CLEAR_HOSTS) || el.hasAttribute(GLASS_MOVING_ATTR) || glassLayer(el) !== null;
}

const painted = (s: CSSStyleDeclaration) =>
  (s.backgroundColor !== "rgba(0, 0, 0, 0)" && s.backgroundColor !== "transparent") || s.backgroundImage !== "none";

// One sidebar lens: legacy WebKitGTK keeps the inner one, others the frame's. Test compositor, not motion flag.
const FRAME_SIDEBAR = '[data-windows-glass-frame] > [data-slot="sidebar-inner"]';
function oneSidebarLens(found: HTMLElement[]): HTMLElement[] {
  const inner = found.filter((h) => h.matches(FRAME_SIDEBAR) && found.includes(h.parentElement as HTMLElement));
  if (!inner.length) return found;
  const drop = new Set<Element | null>(
    document.documentElement.classList.contains("webkit-legacy-compositor") ? inner.map((h) => h.parentElement) : inner,
  );
  return found.filter((h) => !drop.has(h));
}

const PREVIEW_HOSTS = ".wallpaper-preview-composer";

// Keyed by host: index keys would remount later lenses.
const hostKeys = new WeakMap<HTMLElement, number>();
let nextHostKey = 0;
function hostKey(host: HTMLElement): number {
  let key = hostKeys.get(host);
  if (key === undefined) hostKeys.set(host, (key = ++nextHostKey));
  return key;
}

export function GlassLenses({
  wallpaper,
  preview = false,
}: {
  wallpaper: HTMLElement | null;
  preview?: boolean;
}) {
  const material = useAppliedMaterial();
  const lens = useMaterialStore((s) => s.lens);
  const menus = useMaterialStore((s) => s.menus);
  const clear = useGlassStrength() === 0;
  const [hosts, setHosts] = useState<HTMLElement[]>([]);
  const workspace = wallpaper?.parentElement ?? null;
  const on = Boolean(workspace) && lensDrawn(material, lens);
  useEffect(() => {
    if (!workspace || !on) return;
    let frame = 0;
    const scan = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const found = oneSidebarLens([
          ...(preview ? workspace : document).querySelectorAll<HTMLElement>(preview ? PREVIEW_HOSTS : LENS_HOSTS),
        ].filter((h) => drawsGlass(h) && (!clear || h.matches(LENS_CLEAR_HOSTS))));
        setHosts((prev) =>
          prev.length === found.length && prev.every((h, i) => h === found[i])
            ? prev
            : found,
        );
      });
    };
    const observer = new MutationObserver(scan);
    observer.observe(preview ? workspace : document.body, { childList: true, subtree: true });
    const motion = new MutationObserver(scan);
    motion.observe(preview ? workspace : document.body, { attributes: true, subtree: true, attributeFilter: [GLASS_MOVING_ATTR] });
    document.addEventListener("transitionend", scan, true);
    document.addEventListener("animationend", scan, true);
    scan();
    return () => {
      observer.disconnect();
      motion.disconnect();
      document.removeEventListener("transitionend", scan, true);
      document.removeEventListener("animationend", scan, true);
      cancelAnimationFrame(frame);
      setHosts([]);
    };
  }, [workspace, on, material, menus, preview, clear]);
  if (!wallpaper || !on) return null;
  return hosts.map((host) =>
    createPortal(
      <Lens host={host} wallpaper={wallpaper} />,
      host,
      `glass-lens-${hostKey(host)}`,
    ),
  );
}

function Lens({
  host,
  wallpaper,
}: {
  host: HTMLElement;
  wallpaper: HTMLElement;
}) {
  const lens = useMaterialStore((s) => s.lens);
  const scale = LENS_SCALE[lens];
  const root = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = root.current;
    if (!el) return;
    const copies = [...el.querySelectorAll<HTMLElement>("[data-lens-copy]")];
    const fillCopy = el.querySelector<HTMLElement>(".glass-lens-fill [data-lens-copy]");
    const wash = el.querySelector<HTMLElement>("[data-lens-wash]");
    const tint = el.querySelector<HTMLElement>("[data-lens-tint]");
    const workspace = wallpaper.parentElement;
    let last = "";
    const place = () => {
      // Clear translate first: it counts as overflow and can block the scroll clamp.
      if (el.style.translate) el.style.translate = "";
      const sx = host.scrollLeft;
      const sy = host.scrollTop;
      el.style.translate = sx || sy ? `${sx}px ${sy}px` : "";
      const w = wallpaper.getBoundingClientRect();
      const h = host.getBoundingClientRect();
      const opacity = getComputedStyle(wallpaper).opacity;
      const source = glassSource(host);
      const glass = glassLayer(source);
      const own = getComputedStyle(source);
      const fill = !glass || painted(own) ? own : glass.style;
      const blur = glass ? glass.filter : "";
      const key = [
        w.left,
        w.top,
        w.width,
        w.height,
        h.left,
        h.top,
        h.width,
        h.height,
        opacity,
        fill.backgroundColor,
        fill.backgroundImage,
        blur,
      ].join();
      if (key === last) return;
      last = key;
      for (const copy of copies) {
        copy.style.left = `${w.left - h.left}px`;
        copy.style.top = `${w.top - h.top}px`;
        copy.style.width = `${w.width}px`;
        copy.style.height = `${w.height}px`;
        copy.style.opacity = opacity;
        copy.style.transformOrigin = `${h.left - w.left + h.width / 2}px ${h.top - w.top + h.height / 2}px`;
        copy.style.transform = `scale(${scale})`;
      }
      if (fillCopy) fillCopy.style.filter = blur || (host.hasAttribute(GLASS_MOVING_ATTR) ? "none" : "");
      if (wash) {
        const fills: string[] = [];
        for (
          let node = host.parentElement;
          node && node !== document.body && !node.contains(workspace);
          node = node.parentElement
        ) {
          const color = getComputedStyle(node).backgroundColor;
          if (color !== "rgba(0, 0, 0, 0)" && color !== "transparent")
            fills.push(`linear-gradient(${color}, ${color})`);
        }
        wash.style.backgroundImage = fills.join(", ");
      }
      if (tint) {
        tint.style.backgroundColor = fill.backgroundColor;
        tint.style.backgroundImage = fill.backgroundImage;
      }
    };
    const copy = () => {
      for (const target of copies)
        target.replaceChildren(wallpaper.cloneNode(true));
      last = "";
      place();
    };
    let frame = 0;
    const recopy = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(copy);
    };
    copy();
    // The z-index -1 lens needs the host as stacking context (index.css).
    host.setAttribute(HOST_FLAG, getComputedStyle(host).position === "static" ? "static" : "");
    host.addEventListener("animationend", place);
    host.addEventListener("scroll", place, { passive: true });
    const resize = new ResizeObserver(place);
    resize.observe(host);
    resize.observe(wallpaper);
    const motion = new MutationObserver(place);
    // One observe() per target: a second call replaces its options.
    motion.observe(host, { attributes: true, attributeFilter: [GLASS_MOVING_ATTR, GLASS_SETTLING_ATTR, STATIC_GLASS_ATTR, "style"] });
    for (let node = host.parentElement; node && node !== document.body; node = node.parentElement)
      motion.observe(node, { attributes: true, attributeFilter: ["style"] });
    const mutations = new MutationObserver(recopy);
    mutations.observe(wallpaper, {
      childList: true,
      subtree: true,
      attributes: true,
    });
    const stopPoll = visibleInterval(place, 300);
    window.addEventListener("resize", place);
    return () => {
      host.removeAttribute(HOST_FLAG);
      host.removeEventListener("animationend", place);
      host.removeEventListener("scroll", place);
      resize.disconnect();
      motion.disconnect();
      mutations.disconnect();
      stopPoll();
      window.removeEventListener("resize", place);
      cancelAnimationFrame(frame);
    };
  }, [host, wallpaper, scale]);
  return (
    <div ref={root} aria-hidden="true" className="glass-lens" data-lens={lens}>
      <div className="glass-lens-fill">
        <div data-lens-copy="" className="glass-lens-copy" />
        <div data-lens-wash="" className="glass-lens-layer" />
        <div data-lens-tint="" className="glass-lens-layer" />
      </div>
      <div className="glass-lens-rim">
        <div data-lens-copy="" className="glass-lens-copy" />
      </div>
    </div>
  );
}
