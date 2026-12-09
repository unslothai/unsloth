// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import {
  type TitleStandIn,
  placeTitleTooltip,
  resolveTitleTarget,
  titleStandIn,
} from "@/lib/title-tooltip-placement";
import { roundIfSingleLine } from "@/lib/tooltip-pill";
import { Z_LAYER } from "@/lib/z-layers";

const SHOW_DELAY_MS = 120;
// An empty title is one this layer holds.
const TITLED = '[title]:not([title=""])';

type Shown = { text: string; trigger: HTMLElement };

/** Disabled buttons are `pointer-events: none`, so the hit lands on their parent. */
function pointIn(el: Element, x: number, y: number): boolean {
  const r = el.getBoundingClientRect();
  return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}

const DISABLED_TITLED = `${TITLED}:disabled, ${TITLED}[aria-disabled='true']`;

/**
 * Runs on every pointermove: over margins the hit is the viewport, so message subtrees are skipped.
 */
function disabledUnder(hit: Element | null, x: number, y: number): HTMLElement | null {
  if (!hit) return null;
  if (!hit.querySelector("[data-role]")) {
    for (const el of hit.querySelectorAll<HTMLElement>(DISABLED_TITLED)) {
      if (pointIn(el, x, y)) return el;
    }
    return null;
  }
  const walker = document.createTreeWalker(hit, NodeFilter.SHOW_ELEMENT, {
    acceptNode: (node) =>
      (node as Element).hasAttribute("data-role") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
  });
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node as HTMLElement;
    if (el.hasAttribute("title") && el.matches(DISABLED_TITLED) && pointIn(el, x, y)) return el;
  }
  return null;
}

/** A collapsed composer pill already shows its own label tooltip from CSS. */
function hasOwnHoverLabel(el: Element): boolean {
  if (!el.hasAttribute("data-pill-label")) return false;
  const after = getComputedStyle(el, "::after").content;
  return Boolean(after) && after !== "none" && after !== "normal";
}

/** Draws native `title` tooltips in the tooltip design: the hovered title is held empty, which stops
 *  the OS one, and restored on leave. */
export function TitleTooltipLayer() {
  const [shown, setShown] = useState<Shown | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; pointerX?: number; above?: boolean } | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let current: HTMLElement | null = null;
    let lifted: string | null = null;
    let standIn: TitleStandIn = null;
    let owned = false;
    let timer: number | undefined;

    const lift = (el: HTMLElement) => {
      lifted = el.getAttribute("title") ?? "";
      // Emptied, not removed: with no title the native tooltip would fall back to a titled ancestor's.
      el.setAttribute("title", "");
      if (standIn) el.setAttribute(standIn, lifted);
    };
    // React may rewrite a hovered title (re-lift it) or clear it (drop the tooltip, restore nothing).
    const retitled = new MutationObserver((records) => {
      const el = current;
      if (!el) return;
      const title = el.getAttribute("title");
      if (title) {
        lift(el);
        if (owned) setShown({ text: lifted ?? "", trigger: el });
        return;
      }
      // Our own lift writes "" over the old text; React clearing it removes it, or writes "" over "".
      const cleared = title === null || records.some((r) => r.oldValue === "");
      if (!cleared) return;
      if (standIn) el.removeAttribute(standIn);
      lifted = null;
      standIn = null;
      window.clearTimeout(timer);
      setShown(null);
      setPos(null);
    });

    const release = () => {
      window.clearTimeout(timer);
      retitled.disconnect();
      if (current && lifted !== null && current.getAttribute("title") === "") {
        current.setAttribute("title", lifted);
      }
      if (current && standIn) current.removeAttribute(standIn);
      current = null;
      lifted = null;
      standIn = null;
      owned = false;
      setShown(null);
      setPos(null);
    };

    const track = (x: number, y: number) => {
      const hit = document.elementFromPoint(x, y);
      const found = hit?.closest<HTMLElement>(TITLED) ?? disabledUnder(hit, x, y);
      const el = resolveTitleTarget(
        current,
        found,
        current !== null && (current.contains(hit) || pointIn(current, x, y)),
      );
      if (el === current) return;
      release();
      if (!el || el.closest("svg") || !el.getAttribute("title")?.trim()) return;
      current = el;
      // The title may be the control's only name (an icon button): keep it for assistive tech.
      standIn = titleStandIn({
        labelled: el.hasAttribute("aria-label") || el.hasAttribute("aria-labelledby"),
        named: Boolean(el.textContent?.trim()) || Boolean(el.getAttribute("alt")?.trim()),
        described: el.hasAttribute("aria-describedby") || el.hasAttribute("aria-description"),
      });
      if (standIn && el.hasAttribute(standIn)) standIn = null;
      lift(el);
      retitled.observe(el, { attributes: true, attributeFilter: ["title"], attributeOldValue: true });
      if (el.closest('[data-slot="tooltip-trigger"]') || hasOwnHoverLabel(el)) return;
      timer = window.setTimeout(() => {
        if (current !== el || !el.isConnected || lifted === null) return;
        owned = true;
        setShown({ text: lifted, trigger: el });
      }, SHOW_DELAY_MS);
    };

    const onMove = (event: PointerEvent) => {
      if (event.pointerType === "touch") return;
      track(event.clientX, event.clientY);
    };
    const onLeaveWindow = (event: PointerEvent) => {
      if (!event.relatedTarget) release();
    };
    document.addEventListener("pointermove", onMove, { capture: true, passive: true });
    document.addEventListener("pointerout", onLeaveWindow, true);
    document.addEventListener("pointerdown", release, true);
    document.addEventListener("keydown", release, true);
    window.addEventListener("scroll", release, true);
    window.addEventListener("blur", release);
    return () => {
      release();
      document.removeEventListener("pointermove", onMove, true);
      document.removeEventListener("pointerout", onLeaveWindow, true);
      document.removeEventListener("pointerdown", release, true);
      document.removeEventListener("keydown", release, true);
      window.removeEventListener("scroll", release, true);
      window.removeEventListener("blur", release);
    };
  }, []);

  const pointed = shown?.trigger.hasAttribute("data-tooltip-pointer");
  useLayoutEffect(() => {
    const tip = tipRef.current;
    if (!shown || !tip) return;
    const place = () => {
      const anchor = shown.trigger.getBoundingClientRect();
      roundIfSingleLine(tip);
      const position = placeTitleTooltip(
        anchor,
        tip.getBoundingClientRect(),
        { width: window.innerWidth, height: window.innerHeight },
        pointed ? "top" : "bottom",
      );
      setPos({
        ...position,
        pointerX: pointed ? anchor.left + anchor.width / 2 - position.left : undefined,
        above: position.top < anchor.top,
      });
    };
    place();
    if (pointed) {
      window.addEventListener("resize", place);
      return () => window.removeEventListener("resize", place);
    }
  }, [shown, pointed]);

  if (!shown) return null;
  return createPortal(
    <div
      ref={tipRef}
      role="tooltip"
      data-title-tooltip=""
      className={`tooltip-compact pointer-events-none fixed w-fit max-w-xs ${pointed ? "whitespace-nowrap" : "line-clamp-[12] break-words whitespace-pre-line"}`}
      style={{
        left: pos?.left ?? 0,
        top: pos?.top ?? 0,
        visibility: pos ? "visible" : "hidden",
        zIndex: Z_LAYER.TOOLTIP,
      }}
    >
      <span>{shown.text}</span>
      {pointed && pos?.pointerX !== undefined && (
        <i
          aria-hidden="true"
          className="title-tooltip-pointer"
          data-above={pos.above}
          style={{ left: pos.pointerX }}
        />
      )}
    </div>,
    document.body,
  );
}
