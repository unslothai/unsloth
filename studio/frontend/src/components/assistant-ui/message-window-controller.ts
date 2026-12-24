// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Detach the stable portal target so React retains message state, refs and handlers.
export const REACH = 2000;
const FIND_FLAG = "data-find-bar-open";
const MEDIA = "iframe, video, audio, canvas, textarea, [contenteditable=true]";
// Node.DOCUMENT_POSITION_FOLLOWING, spelled out for non-DOM test hosts.
const FOLLOWING = 4;
const controllers = new WeakMap<HTMLElement, MessageWindowController>();

type Row = {
  root: HTMLElement;
  holder: HTMLElement;
  content: HTMLElement;
  text: HTMLElement;
  saved: Array<[string, string, string]> | null;
  frozen: Array<[string, string, string]> | null;
  // Cached park probe: embedded media or a wide reply keeps the body connected. Set when the row
  // first leaves the reach connected; cleared when it comes back, its body changes or the column resizes.
  kept: boolean;
  watch: MutationObserver | null;
};

class MessageWindowController {
  private rows = new Map<Element, Row>();
  // Document order, so the rows around the viewport are a binary search away (rows never overlap).
  private order: Row[] = [];
  private sorted = true;
  // Connected bodies not known to stay connected: the only rows a frame may park.
  private live = new Set<Row>();
  private kept = new Set<Row>();
  private observer: IntersectionObserver;
  private flags: MutationObserver;
  private resize: ResizeObserver | null = null;
  private width = -1;
  private media = window.matchMedia("print");
  private printing = this.media.matches;
  private pointerHeld = false;
  private scrollbarHeld = false;
  private frame = 0;
  private tick = 0;
  private settling = false;

  private viewport: HTMLElement;
  private adjust: ((deltaPx: number) => void) | null = null;

  constructor(viewport: HTMLElement) {
    this.viewport = viewport;
    viewport.setAttribute("data-windowed-messages", "");
    // IO records may predate a scroll or prepend: they only schedule a frame that reads current geometry.
    this.observer = new IntersectionObserver(this.onIntersect,
      { root: viewport, rootMargin: `${REACH}px 0px` });
    this.flags = new MutationObserver(this.refresh);
    this.flags.observe(document.documentElement, { attributes: true, attributeFilter: [FIND_FLAG] });
    if (typeof ResizeObserver !== "undefined") {
      // A narrower column can make a kept reply fit again, a wider one can make it wide.
      this.resize = new ResizeObserver(this.onResize);
      this.resize.observe(viewport);
    }
    document.addEventListener("selectionchange", this.refresh);
    document.addEventListener("keydown", this.onKeyDown, true);
    viewport.addEventListener("pointerdown", this.onPointerDown, true);
    viewport.addEventListener("focusin", this.onFocus, true);
    viewport.addEventListener("scroll", this.onScroll, { passive: true });
    window.addEventListener("pointerup", this.onPointerUp, true);
    window.addEventListener("pointermove", this.onPointerMove, { capture: true, passive: true });
    window.addEventListener("pointercancel", this.onPointerUp, true);
    window.addEventListener("blur", this.onPointerUp);
    window.addEventListener("beforeprint", this.beforePrint);
    window.addEventListener("afterprint", this.afterPrint);
    this.media.addEventListener("change", this.printChanged);
  }

  add(root: HTMLElement, holder: HTMLElement, content: HTMLElement, adjust?: (deltaPx: number) => void): () => void {
    if (adjust) this.adjust = adjust;
    const text = document.createElement("span");
    text.className = "sr-only";
    const row: Row = { root, holder, content, text, saved: null, frozen: null, kept: false, watch: null };
    this.rows.set(root, row);
    // A new reply streams in after the last row; anything else (history, an edit) sorts on demand.
    const last = this.order[this.order.length - 1];
    if (last && !(last.root.compareDocumentPosition(root) & FOLLOWING)) this.sorted = false;
    this.order.push(row);
    this.live.add(row);
    this.observer.observe(root);
    return () => {
      this.restore(row, false);
      this.releaseHeight(row);
      this.unkeep(row);
      this.observer.unobserve(root);
      this.rows.delete(root);
      this.live.delete(row);
      this.order.splice(this.order.indexOf(row), 1);
      if (this.rows.size === 0) this.dispose();
    };
  }

  restoreForJump(root: HTMLElement): void {
    const row = this.rows.get(root);
    if (row) this.restore(row, false);
  }

  private restoreHeight(row: Row, saved: Array<[string, string, string]>) {
    for (const [name, value, priority] of saved) {
      if (value) row.root.style.setProperty(name, value, priority);
      else row.root.style.removeProperty(name);
    }
  }

  private releaseHeight(row: Row): boolean {
    if (!row.frozen) return false;
    this.restoreHeight(row, row.frozen);
    row.frozen = null;
    return true;
  }

  private restore(row: Row, freeze = this.scrollbarHeld): boolean {
    if (!row.saved) return false;
    row.text.remove();
    row.holder.append(row.content);
    // Hold the scroll range steady until the native thumb is released. The reconnected body may
    // be taller than its frozen height after a reflow, so clip it until then instead of painting
    // over the next messages; release restores the original overflow with the height.
    if (freeze) {
      const style = row.root.style;
      // A row parked again mid drag carries its first frozen snapshot, original overflow included.
      row.frozen = row.saved.some(([name]) => name === "overflow")
        ? row.saved
        : [...row.saved, ["overflow", style.getPropertyValue("overflow"), style.getPropertyPriority("overflow")]];
      style.setProperty("overflow", "hidden");
      style.setProperty("overflow", "clip");
    } else this.restoreHeight(row, row.saved);
    row.saved = null;
    row.root.removeAttribute("data-message-parked");
    this.live.add(row);
    return true;
  }

  // Probed once per stay outside the reach instead of on every scroll: querySelector and
  // scrollWidth both force style and layout of the body.
  private keeps(row: Row): boolean {
    if (row.content.querySelector(MEDIA) || row.root.scrollWidth > row.root.clientWidth + 1) {
      row.kept = true;
      this.kept.add(row);
      this.live.delete(row);
      if (typeof MutationObserver !== "undefined") {
        row.watch = new MutationObserver(() => this.unkeep(row, true));
        row.watch.observe(row.content, { childList: true, subtree: true, attributes: true, attributeFilter: ["contenteditable"] });
      }
      return true;
    }
    return false;
  }

  private unkeep(row: Row, schedule = false) {
    if (!row.kept) return;
    row.kept = false;
    row.watch?.disconnect();
    row.watch = null;
    this.kept.delete(row);
    if (this.rows.has(row.root) && !row.saved) this.live.add(row);
    if (schedule) this.schedule();
  }

  private ordered(): Row[] {
    if (!this.sorted) {
      this.order.sort((a, b) => (a.root.compareDocumentPosition(b.root) & FOLLOWING ? -1 : 1));
      this.sorted = true;
    }
    return this.order;
  }

  /** Index of the first row whose bottom is past `edge`, or at it when `touching` (rows are
   *  stacked in document order). */
  private firstBelow(edge: number, touching = false): number {
    const rows = this.ordered();
    let lo = 0;
    let hi = rows.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const bottom = rows[mid].root.getBoundingClientRect().bottom;
      if (bottom > edge || (touching && bottom === edge)) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }

  private firstVisible(): { anchor: HTMLElement | null; before: number } {
    const index = this.firstBelow(this.viewport.getBoundingClientRect().top);
    const row = this.order[index];
    return row ? { anchor: row.root, before: row.root.getBoundingClientRect().top } : { anchor: null, before: 0 };
  }

  /** The registered row holding focus, found by walking up from it instead of asking every row. */
  private focused(target: Node | null = document.activeElement): Row | undefined {
    for (let node = target as Element | null; node; node = node.parentElement) {
      const row = this.rows.get(node);
      if (row) return row;
    }
    return undefined;
  }

  // Restored rows reflow at the current width; keep the first visible row where the reader left it.
  private keepAnchor(change: () => boolean, known?: { anchor: HTMLElement | null; before: number }) {
    const { anchor, before } = known ?? this.firstVisible();
    // Nothing reconnected or released: skip the layout read on this scroll.
    if (!change() || anchor === null || !anchor.isConnected) return;
    // Zero when the engine anchored natively, so this never corrects twice.
    const delta = anchor.getBoundingClientRect().top - before;
    if (Math.abs(delta) < 0.5) return;
    // The autoscroll owner applies it instantly and resyncs its follow intent; a direct write would
    // animate under scroll-smooth and read as a downward reader scroll.
    if (this.adjust) this.adjust(delta);
    else this.viewport.scrollTo({ top: this.viewport.scrollTop + delta, behavior: "instant" });
  }

  private restoreAll = () => {
    this.keepAnchor(() => {
      let changed = false;
      for (const row of this.rows.values()) {
        changed = this.restore(row, false) || changed;
        changed = this.releaseHeight(row) || changed;
      }
      return changed;
    });
  };

  private held() {
    const selection = document.getSelection();
    return this.printing || document.documentElement.hasAttribute(FIND_FLAG)
      || (selection !== null && !selection.isCollapsed && selection.rangeCount > 0
        && selection.getRangeAt(0).intersectsNode(this.viewport));
  }

  // Visits the rows around the viewport plus the connected ones, not the whole thread: a scroll
  // costs O(visible), whatever the length of the chat.
  private update = () => {
    if (this.tick) {
      cancelAnimationFrame(this.tick);
      this.tick = 0;
    }
    if (this.held()) {
      this.restoreAll();
      return;
    }
    const wanted = new Set<Row>();
    const bounds = this.viewport.getBoundingClientRect();
    const reach = this.scrollbarHeld ? Math.min(REACH, bounds.height) : REACH;
    const focus = this.focused();
    if (focus) wanted.add(focus);
    // Batch layout reads before reconnecting or detaching any subtree.
    const first: { anchor: HTMLElement | null; before: number } = { anchor: null, before: 0 };
    const seen = new Set<Row>();
    const rows = this.ordered();
    for (let index = this.firstBelow(bounds.top - REACH, true); index < rows.length; index++) {
      const row = rows[index];
      const rect = row.root.getBoundingClientRect();
      if (rect.top > bounds.bottom + REACH) break;
      seen.add(row);
      if (first.anchor === null && rect.bottom > bounds.top) {
        first.anchor = row.root;
        first.before = rect.top;
      }
      const margin = row.saved ? reach : REACH;
      // Hysteresis avoids repeated swaps on small drag reversals.
      if (rect.bottom >= bounds.top - margin && rect.top <= bounds.bottom + margin) wanted.add(row);
    }
    const candidates: Array<[Row, number]> = [];
    if (!this.pointerHeld && !this.settling) {
      for (const row of this.live) {
        if (seen.has(row) || wanted.has(row) || row.saved) continue;
        const height = row.root.getBoundingClientRect().height;
        // Embedded media must stay connected, and wide replies own horizontal scroll range.
        if (height > 0 && !this.keeps(row)) candidates.push([row, height]);
      }
    }
    this.keepAnchor(() => this.apply(wanted, candidates), first);
  };

  private apply(wanted: Set<Row>, candidates: Array<[Row, number]>): boolean {
    let changed = candidates.length > 0;
    for (const row of wanted) changed = this.restore(row) || changed;
    for (const [row, height] of candidates) {
      row.saved = row.frozen ?? ["height"].map((name) =>
        [name, row.root.style.getPropertyValue(name), row.root.style.getPropertyPriority(name)]);
      row.frozen = null;
      // Preserve accessible text; focus restores the rich body.
      row.text.textContent = row.content.textContent;
      row.root.style.height = `${height}px`;
      row.content.remove();
      row.holder.append(row.text);
      row.root.setAttribute("data-message-parked", "");
      this.live.delete(row);
    }
    return changed;
  }

  // One update per frame for scroll and IO alike. A frame requested from a scroll event runs
  // before that frame paints, so a jump that outruns IO is still restored before it is seen.
  private schedule = () => {
    if (!this.tick) this.tick = requestAnimationFrame(this.update);
  };

  private onIntersect = (entries: IntersectionObserverEntry[]) => {
    for (const entry of entries) {
      const row = this.rows.get(entry.target);
      // Back inside the reach: probe again when it next leaves, its body may have changed.
      if (row && entry.isIntersecting) this.unkeep(row);
    }
    this.schedule();
  };

  private onResize = (entries: ResizeObserverEntry[]) => {
    const width = entries[entries.length - 1]?.contentRect.width ?? this.width;
    if (width === this.width) return;
    const first = this.width < 0;
    this.width = width;
    if (first) return;
    for (const row of [...this.kept]) this.unkeep(row);
    this.schedule();
  };

  private refresh = () => {
    if (this.held()) this.restoreAll();
    if (this.frame) return;
    // Let find/print code-fence layout changes settle before parking bodies.
    this.settling = true;
    this.frame = requestAnimationFrame(() => {
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        this.settling = false;
        this.update();
      });
    });
  };

  private onScroll = () => {
    // Restore before paint, including jumps that outrun IO.
    this.schedule();
  };

  private onFocus = (event: FocusEvent) => {
    const row = this.focused(event.target as Node);
    if (row) this.restore(row);
  };
  private onPointerDown = (event: PointerEvent) => {
    if (event.button !== 0) return;
    // Native thumb hits target the viewport; text-selection drags target descendants.
    this.scrollbarHeld = event.target === this.viewport && event.pointerType === "mouse";
    this.pointerHeld = !this.scrollbarHeld;
    if (this.scrollbarHeld && !this.held()) {
      const active = [...this.rows.values()].filter((row) => !row.saved && !row.frozen);
      const heights = active.map((row) => row.root.getBoundingClientRect().height);
      active.forEach((row, index) => {
        row.frozen = [["height", row.root.style.getPropertyValue("height"), row.root.style.getPropertyPriority("height")]];
        row.root.style.height = `${heights[index]}px`;
      });
    }
  };
  private onPointerUp = () => {
    this.pointerHeld = false;
    this.scrollbarHeld = false;
    this.keepAnchor(() => {
      let changed = false;
      for (const row of this.rows.values()) changed = this.releaseHeight(row) || changed;
      return changed;
    });
    this.refresh();
  };
  private onPointerMove = (event: PointerEvent) => {
    if ((this.pointerHeld || this.scrollbarHeld) && event.buttons === 0) this.onPointerUp();
  };
  private onKeyDown = (event: KeyboardEvent) => {
    // Reconnect before the browser's select-all default action chooses its range.
    const target = event.target as Element | null;
    if (target?.closest?.("input, textarea, [contenteditable=true]")) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") this.restoreAll();
  };
  private beforePrint = () => { this.printing = true; this.restoreAll(); };
  private afterPrint = () => { this.printing = this.media.matches; this.refresh(); };
  private printChanged = () => { this.printing = this.media.matches; this.refresh(); };

  private dispose() {
    this.observer.disconnect();
    this.flags.disconnect();
    this.resize?.disconnect();
    for (const row of [...this.kept]) this.unkeep(row);
    cancelAnimationFrame(this.frame);
    cancelAnimationFrame(this.tick);
    this.tick = 0;
    document.removeEventListener("selectionchange", this.refresh);
    document.removeEventListener("keydown", this.onKeyDown, true);
    this.viewport.removeEventListener("pointerdown", this.onPointerDown, true);
    this.viewport.removeEventListener("focusin", this.onFocus, true);
    this.viewport.removeEventListener("scroll", this.onScroll);
    window.removeEventListener("pointerup", this.onPointerUp, true);
    window.removeEventListener("pointermove", this.onPointerMove, true);
    window.removeEventListener("pointercancel", this.onPointerUp, true);
    window.removeEventListener("blur", this.onPointerUp);
    window.removeEventListener("beforeprint", this.beforePrint);
    window.removeEventListener("afterprint", this.afterPrint);
    this.media.removeEventListener("change", this.printChanged);
    this.viewport.removeAttribute("data-windowed-messages");
    controllers.delete(this.viewport);
  }
}

/** A file jump needs the actual code block or tool output inside a parked row. */
export function restoreWindowedMessage(viewport: HTMLElement, root: HTMLElement): void {
  controllers.get(viewport)?.restoreForJump(root);
}

export function observeMessageWindow(
  root: HTMLElement,
  holder: HTMLElement,
  content: HTMLElement,
  adjust?: (deltaPx: number) => void,
): (() => void) | undefined {
  const viewport = root.closest<HTMLElement>(".aui-thread-viewport");
  if (!viewport || typeof IntersectionObserver === "undefined") return;
  let controller = controllers.get(viewport);
  if (!controller) {
    controller = new MessageWindowController(viewport);
    controllers.set(viewport, controller);
  }
  return controller.add(root, holder, content, adjust);
}
