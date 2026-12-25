// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The model's hands in a page: reads it as text with refs, and clicks, types and scrolls by ref.
 *  Shipped to the page as source (`pageAgentSource`), so `installPageAgent` must stay
 *  self-contained: no imports and nothing from outside its own body. */

/** `x` and `y` are CSS pixels of the visible page, as a pointer event's clientX and clientY. */
export type AgentCommand =
  | { op: "snapshot"; fullPage?: boolean; ref?: string }
  | { op: "find"; query: string }
  | { op: "describe"; ref: string; x?: number; y?: number }
  | { op: "click"; ref: string; directLinks: boolean; x?: number; y?: number; expect?: string }
  | { op: "locate"; ref: string; scroll: boolean }
  | { op: "pointer"; phase: "down" | "move" | "up" | "cancel"; x: number; y: number; expect?: string }
  | { op: "type"; ref: string; text: string }
  | { op: "select"; ref: string; value: string }
  | { op: "scroll"; direction: "up" | "down"; ref?: string }
  | { op: "press"; key: string; ref?: string }
  | { op: "evaluate"; id: string; doc: string; script: string }
  | { op: "evaluated"; id: string }
  | { op: "status" };

/** What a ref is, so the panel can decide whether acting on it needs the user's OK. */
export type ElementInfo = {
  role: string;
  name: string;
  /** An editor without a label is named by what is written in it; this stays the same at every key. */
  label?: string;
  tag: string;
  type: string;
  href: string;
  autocomplete: string;
  formMethod: string;
  formAction: string;
  formHasPassword: boolean;
  /** Whether one of those password fields holds a value (the user's to type); never the value. */
  formPasswordFilled?: boolean;
  /** For a dropdown described with a value: the label of the option that value selects. */
  option?: string;
  /** For Enter in a field: the label of the button that will submit its form. */
  submitter?: string;
  submits: boolean;
};

export type AgentAnswer = {
  ok: boolean;
  error?: string;
  text?: string;
  links?: string[];
  note?: string;
  navigate?: string;
  info?: ElementInfo;
  quietMs?: number;
  /** Requests the page started recently and is still waiting on. */
  requests?: number;
  title?: string;
  x?: number;
  y?: number;
  width?: number;
  height?: number;
  scrollX?: number;
  scrollY?: number;
  scrolls?: number;
  pending?: boolean;
  hit?: string;
  sig?: string;
  doc?: string;
};

/** `evaluate`: native views splice the script in past the CSP as `run`; the proxied frame compiles it. */
export type PageAgent = {
  run: (command: Record<string, unknown>) => Record<string, unknown>;
  evaluate: (id: string, doc: unknown, run: () => unknown) => Record<string, unknown>;
  owns: (doc: unknown) => boolean;
};

/** Returns the agent it built, so the proxied frame keeps its own reference rather than trusting
 *  KEY, which a page script can define before the agent arrives. */
export function installPageAgent(): PageAgent {
  const KEY = Symbol.for("unsloth.agent");
  const host = window as unknown as Record<symbol, unknown>;

  const VIEW_CHARS = 8000;
  const PAGE_CHARS = 24000;
  const FIND_VALUE_CHARS = 300;
  const FIELD_CHARS = 2000;
  const MAX_LINKS = 400;
  const SKIP = new Set(["script", "style", "noscript", "template", "head", "meta", "link", "title", "unsloth-agent-cursor"]);
  const ROLES = new Set([
    "button",
    "link",
    "checkbox",
    "radio",
    "switch",
    "tab",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "option",
    "combobox",
    "textbox",
    "searchbox",
    "slider",
    "spinbutton",
    "treeitem",
  ]);
  // Mirrors gate.ts, which can't be imported here (this function ships as source).
  const SECRET = /\b(current-password|new-password|one-time-code|cc-[a-z-]+)\b/i;
  const SECRET_NAME = /\b(password|passcode|card ?number|cvc|cvv|security code|ssn|social security)\b/i;
  // Date and time fields are textboxes to the model too; they take their ISO-like value as typed.
  const TEXT_INPUTS = new Set([
    "text", "search", "email", "url", "tel", "number", "password", "",
    "date", "time", "datetime-local", "month", "week",
  ]);
  const DATE_FORMATS: Record<string, string> = {
    date: "2026-03-14", time: "09:30", "datetime-local": "2026-03-14T09:30", month: "2026-03", week: "2026-W11",
  };
  const BUTTON_INPUTS = new Set(["button", "submit", "reset", "image"]);
  const NOT_TEXT = new Set([...BUTTON_INPUTS, "checkbox", "radio", "range", "file", "color", "hidden"]);
  const EDITABLE_TAGS = new Set(["input", "textarea"]);
  const CARET_KEYS = new Set(["ArrowLeft", "ArrowRight", "Home", "End"]);
  // Draft.js and other older editors read keyCode, not key.
  const KEY_CODES: Record<string, number> = {
    Backspace: 8, Tab: 9, Enter: 13, Escape: 27, Space: 32, PageUp: 33, PageDown: 34, End: 35, Home: 36,
    ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, Delete: 46,
  };

  class AgentError extends Error {}
  const refs = new WeakMap<Element, number>();
  const byRef = new Map<number, WeakRef<Element>>();
  let nextRef = 1;
  let lastMutation = performance.now();
  let scrollCount = 0;
  addEventListener("scroll", () => scrollCount++, { capture: true, passive: true });
  try {
    new MutationObserver((records) => {
      // The agent's cursor going in or out (or into a dialog) is not the page changing.
      const own = (node: Node) => node.nodeName === "UNSLOTH-AGENT-CURSOR";
      if (records.every((r) => r.type === "childList" && [...r.addedNodes].every(own) && [...r.removedNodes].every(own))) return;
      lastMutation = performance.now();
    }).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
  } catch {
    // A page without a document element yet: settling then reads as quiet.
  }

  let lastRef = Number.MAX_SAFE_INTEGER;
  const refOf = (el: Element): string => {
    let id = refs.get(el);
    if (id === undefined) {
      // Past its range a number would belong to the next page's refs.
      if (nextRef > lastRef) throw new AgentError("this page has too many elements to number; use browser_find.");
      id = nextRef++;
      refs.set(el, id);
      byRef.set(id, new WeakRef(el));
    }
    return `r${id}`;
  };
  const lookup = (ref: string): Element => {
    const el = byRef.get(Number(String(ref).replace(/^r/i, "")))?.deref();
    if (!el || !el.isConnected) throw new AgentError(`${ref} is no longer on the page; call browser_snapshot for fresh refs.`);
    return el;
  };

  const clean = (value: string | null | undefined, max = 80): string => {
    const text = (value ?? "").replace(/\s+/g, " ").trim();
    return text.length > max ? `${text.slice(0, max - 1)}…` : text;
  };
  const quoted = (value: string) => JSON.stringify(value);
  const clip = (value: string, max: number): string => (value.length > max ? `${value.slice(0, Math.max(0, max - 1))}…` : value);
  const excerpt = (value: string, max: number, near: string[]): string => {
    if (value.length <= max) return value;
    const lower = value.toLowerCase();
    const at = Math.min(...near.map((term) => lower.indexOf(term)).filter((i) => i >= 0), value.length);
    if (at === value.length || at < max / 2) return clip(value, max);
    const start = Math.min(at - Math.floor(max / 2), value.length - max + 1);
    return clip(`…${value.slice(start)}`, max);
  };

  // Form libraries draw their own box over a transparent native checkbox or radio.
  const toggle = (el: Element) => el instanceof HTMLInputElement && (el.type === "checkbox" || el.type === "radio");
  const CONTROL = "a, button, input, select, textarea, summary, [role], [tabindex], [contenteditable]";
  const clipped = (el: Element, rect: DOMRect): boolean => {
    for (let up = el.parentElement; up && up !== document.body; up = up.parentElement) {
      const style = getComputedStyle(up);
      if (style.overflowX === "visible" && style.overflowY === "visible") continue;
      const box = up.getBoundingClientRect();
      if (rect.right <= box.left || rect.left >= box.right || rect.bottom <= box.top || rect.top >= box.bottom) return true;
    }
    return false;
  };
  // Pages aria-hide whole regions, and everything behind a modal; a short drawn label (a price, a count) is still what the user sees.
  const ariaHidden = (el: Element): boolean => {
    if (el.getAttribute("aria-hidden") !== "true") return false;
    if ((el.textContent ?? "").trim().length > 40 || el.matches(CONTROL) || el.querySelector(CONTROL)) return true;
    if ([el, ...Array.from(el.querySelectorAll("*"))].some((node) => node.shadowRoot)) return true;
    const rect = el.getBoundingClientRect();
    if (!sized(rect) || clipped(el, rect)) return true;
    const modals = Array.from(document.querySelectorAll("[aria-modal=true]"));
    try {
      modals.push(...Array.from(document.querySelectorAll("dialog:modal")));
    } catch {
      // Unknown selector.
    }
    return modals.some((modal) => sized(modal.getBoundingClientRect()));
  };
  const hidden = (el: Element, style: CSSStyleDeclaration): boolean =>
    ariaHidden(el) ||
    (el as HTMLElement).hidden === true ||
    style.display === "none" ||
    style.visibility === "hidden" ||
    style.visibility === "collapse" ||
    (style.opacity === "0" && !toggle(el));
  const sized = (rect: DOMRect) => rect.width > 1 && rect.height > 1;
  // A link with display: contents, or whose one child is absolutely placed, is drawn only by its children.
  const boxed = (el: Element): DOMRect => {
    const own = el.getBoundingClientRect();
    if (sized(own) || el.childElementCount === 0) return own;
    return Array.from(el.querySelectorAll("*"), (child) => child.getBoundingClientRect()).find(sized) ?? own;
  };
  // content-visibility skips no inline or display: contents box; their text is still drawn.
  const unrendered = (el: Element, style: CSSStyleDeclaration): boolean =>
    hidden(el, style) ||
    (style.contentVisibility === "hidden" && ((style.display !== "inline" && style.display !== "contents") || el instanceof SVGSVGElement));
  const saysHidden = (el: Element) => el.getAttribute("aria-hidden")?.trim().toLowerCase() === "true";
  // Light DOM a shadow root does not slot is never drawn.
  const unslotted = (node: Element | Text) => Boolean(node.parentElement?.shadowRoot) && !node.assignedSlot;
  // Where a node is drawn: its slot, then up the shadow tree to the host.
  const drawnParent = (node: Element | Text): Element | null =>
    node.assignedSlot ?? node.parentElement ?? (node.parentNode instanceof ShadowRoot ? node.parentNode.host : null);
  const onScreen = (rect: DOMRect) =>
    rect.bottom > 0 && rect.right > 0 && rect.top < window.innerHeight && rect.left < window.innerWidth;

  // Card-style options and upload buttons hide the native box with display: none and draw its label instead.
  const boxOf = (el: Element): HTMLInputElement | null => {
    const box = el instanceof HTMLLabelElement ? el.control : null;
    if (!(box instanceof HTMLInputElement) || !(toggle(box) || box.type === "file")) return null;
    if (box.getClientRects().length > 0 && getComputedStyle(box).visibility !== "hidden") return null;
    return el.querySelector("[role=checkbox], [role=radio], [role=switch]") ? null : box;
  };
  // What only a script makes clickable: the outermost element the pointer turns into a hand over (it is inherited).
  const clickable = (el: Element, style: CSSStyleDeclaration): boolean => {
    if (el === document.body || el === document.documentElement || el instanceof HTMLLabelElement) return false;
    if (el.hasAttribute("onclick")) return true;
    const parent = drawnParent(el);
    return style.cursor === "pointer" && (!parent || getComputedStyle(parent).cursor !== "pointer");
  };

  const roleOf = (el: Element): string | null => {
    const box = boxOf(el);
    if (box) return roleOf(box);
    const explicit = el.getAttribute("role")?.trim().split(/\s+/)[0];
    if (explicit && ROLES.has(explicit)) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === "a" && el.hasAttribute("href")) return "link";
    if (tag === "button" || tag === "summary") return "button";
    if (tag === "select") return "combobox";
    if (tag === "textarea") return "textbox";
    if (tag === "input") {
      const type = ((el as HTMLInputElement).type || "text").toLowerCase();
      if (type === "hidden") return null;
      if (type === "button" || type === "submit" || type === "reset" || type === "image") return "button";
      if (type === "checkbox" || type === "radio") return type;
      if (type === "range") return "slider";
      if (type === "search") return "searchbox";
      if (type === "file") return "file-input";
      if (type === "password") return "password";
      return "textbox";
    }
    if ((el as HTMLElement).isContentEditable && el.hasAttribute("contenteditable")) return "textbox";
    return null;
  };

  // A control's words, minus what the page hides inside it: hidden text must not name a button.
  // screenReader keeps 1px sr-only text, which is how icon buttons are named.
  const visibleText = (root: Element, screenReader = false): string => {
    const words: string[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const up = (child: Element | Text) => (screenReader ? drawnParent(child) : child.parentElement);
      // Text under 2px is for the model, not the user, as in the snapshot.
      const parent = up(node as Text);
      let shown = !parent || Number.parseFloat(getComputedStyle(parent).fontSize) >= 2;
      // In an SVG only drawn <text> shows words: <style>, <desc> and <title> draw none, and WebKit boxes unused <symbol> text.
      const svg = node.parentElement instanceof SVGElement ? node.parentElement : null;
      if (screenReader && svg && (!(svg instanceof SVGTextContentElement) || svg.closest("symbol, defs") || !sized(svg.getBoundingClientRect()))) {
        shown = false;
      }
      if (screenReader && unslotted(node as Text)) shown = false;
      for (let el = parent; el && shown; el = el === root ? null : up(el)) {
        const style = getComputedStyle(el);
        if (unrendered(el, style) || (screenReader && (saysHidden(el) || unslotted(el)))) shown = false;
        // display: contents draws no box of its own.
        else if (!screenReader && el !== root && style.display !== "contents" && !sized(el.getBoundingClientRect())) shown = false;
      }
      if (shown) words.push(node.nodeValue ?? "");
    }
    return words.join(" ");
  };

  const nameOf = (el: Element, max = 80): string => {
    const aria = el.getAttribute("aria-label");
    if (aria?.trim()) return clean(aria, max);
    const labelledBy = el.getAttribute("aria-labelledby");
    if (labelledBy) {
      // Read as the user sees it first: a 1px screen-reader label is only tried after the control's own words.
      const text = labelledBy
        .split(/\s+/)
        .map((id) => {
          const label = document.getElementById(id);
          if (!label) return "";
          if (getComputedStyle(label).display !== "contents" && !sized(label.getBoundingClientRect())) return "";
          return visibleText(label);
        })
        .join(" ");
      if (text.trim()) return clean(text, max);
    }
    const field = el as HTMLInputElement;
    // Asking for labels searches the whole page, for every button of a long table: only where there can be one.
    const labels = el.id || el.closest("label") ? field.labels : null;
    if (labels?.length) {
      const text = Array.from(labels)
        .map((label) => visibleText(label))
        .join(" ");
      if (text.trim()) return clean(text, max);
    }
    const tag = el.tagName.toLowerCase();
    if (tag === "input" && ["button", "submit", "reset"].includes(field.type) && field.value) return clean(field.value, max);
    if (tag === "input" && field.type === "image" && el.getAttribute("alt")) return clean(el.getAttribute("alt"), max);
    if (tag === "input" || tag === "textarea") {
      const hint = el.getAttribute("placeholder") || el.getAttribute("title") || el.getAttribute("name");
      return clean(hint, max);
    }
    if (tag === "select") return clean(el.getAttribute("title") || el.getAttribute("name"), max);
    const text = visibleText(el);
    if (text.trim()) return clean(text, max);
    // An icon control: its picture's alt, a title on it or inside it (an upvote arrow), then screen-reader text or an SVG <title>.
    const img = el.querySelector("img[alt]");
    const titled = el.querySelector("[title], [aria-label]");
    const spoken = (node: Element) => visibleText(node, true).trim();
    const shownAbove = (node: Element): boolean => {
      for (let at = node, up = drawnParent(node); up; at = up, up = drawnParent(up)) {
        if (unslotted(at) || saysHidden(up) || unrendered(up, getComputedStyle(up))) return false;
      }
      return true;
    };
    const spokenLabel = (label: Element | null): string => (label && shownAbove(label) ? spoken(label) : "");
    // WebKit computes display: none for an SVG <title>, so its attributes and ancestors decide, not its box.
    const svgTitle = Array.from(el.querySelectorAll("svg > title")).find(
      (title) => title.textContent?.trim() && !title.closest("symbol, defs") && !saysHidden(title) && getComputedStyle(title).visibility === "visible" && shownAbove(title),
    );
    return clean(
      img?.getAttribute("alt") ||
        el.getAttribute("title") ||
        titled?.getAttribute("aria-label") ||
        titled?.getAttribute("title") ||
        (labelledBy ?? "").split(/\s+/).map((id) => spokenLabel(document.getElementById(id))).join(" ").trim() ||
        spoken(el) ||
        svgTitle?.textContent,
      max,
    );
  };

  // The proxied frame's own address is the shell's; its <base> is the page's.
  const pageUrl = (): URL => new URL(document.baseURI || location.href);

  /** Same-site links as a path: most of a page's links are, and the origin is in the header. */
  const shortHref = (href: string): string => {
    try {
      const url = new URL(href, document.baseURI);
      return clean(url.origin === pageUrl().origin ? url.pathname + url.search + url.hash : url.href, 120);
    } catch {
      return clean(href, 120);
    }
  };

  // The input type, not the role: role="textbox" on a password field must not show its value.
  const isSecret = (el: Element, role: string | null): boolean =>
    role === "password" ||
    (el.tagName.toLowerCase() === "input" && (el as HTMLInputElement).type.toLowerCase() === "password") ||
    SECRET.test(el.getAttribute("autocomplete") ?? "") ||
    Boolean((el as HTMLInputElement).value && SECRET_NAME.test(nameOf(el)));

  // Inline styles the mask replaced, put back after the screenshot.
  const masked = new Map<HTMLElement, string | null>();
  /** Hides what the user typed into secret fields while a screenshot is taken. */
  const mask = (on: boolean): Record<string, unknown> => {
    for (const [el, style] of masked) {
      el.style.cssText = style ?? "";
      if (style === null) el.removeAttribute("style");
    }
    masked.clear();
    cursor.mask(on);
    if (!on) return { ok: true };
    const fields: HTMLInputElement[] = [];
    const visit = (root: Document | ShadowRoot) => {
      fields.push(...Array.from(root.querySelectorAll<HTMLInputElement>("input, textarea, [contenteditable]")));
      for (const host of Array.from(root.querySelectorAll("*"))) if (host.shadowRoot) visit(host.shadowRoot);
    };
    visit(document);
    // A frame's fields (card and code widgets often live in one) can't be read from here: hide it.
    for (const frame of Array.from(document.querySelectorAll<HTMLElement>("iframe, frame"))) {
      masked.set(frame, frame.getAttribute("style"));
      frame.style.setProperty("visibility", "hidden", "important");
    }
    for (const el of fields) {
      const secret = el.isContentEditable
        ? Boolean(el.innerText.trim()) && (SECRET.test(el.getAttribute("autocomplete") ?? "") || SECRET_NAME.test(nameOf(el)))
        : Boolean(el.value) && isSecret(el, roleOf(el));
      if (!secret) continue;
      masked.set(el, el.getAttribute("style"));
      el.style.setProperty("color", "transparent", "important");
      el.style.setProperty("-webkit-text-fill-color", "transparent", "important");
      el.style.setProperty("text-shadow", "none", "important");
    }
    return { ok: true, ...view() };
  };

  const LISTED_OPTIONS = 8;
  const optionList = (options: string[], max: number, near: string[]): string => {
    const wanted = near.length > 0 ? options.filter((option) => near.some((term) => option.toLowerCase().includes(term))) : [];
    const ordered = [...new Set([...wanted, ...options])];
    const listed: string[] = [];
    let chars = 0;
    for (const option of ordered) {
      // Past the first few only when the dropdown itself is being read, as far as there is room.
      if (listed.length >= LISTED_OPTIONS && (max <= FIELD_CHARS || chars + option.length + 3 > max)) break;
      listed.push(option);
      chars += option.length + 3;
    }
    const more = ordered.length - listed.length;
    return `options: ${listed.join(" | ")}${more > 0 ? ` (+${more} more; snapshot this ref to list them)` : ""}`;
  };

  const stateOf = (el: Element, role: string, max = Infinity, near: string[] = []): string[] => {
    const box = boxOf(el);
    if (box) return stateOf(box, role, max, near);
    const parts: string[] = [];
    const tag = el.tagName.toLowerCase();
    if (tag === "input" || tag === "textarea") {
      const field = el as HTMLInputElement;
      if (toggle(el)) parts.push(field.checked ? "checked" : "unchecked");
      // The same fields the panel never types into: what the user filled in stays theirs.
      else if (isSecret(el, role)) {
        parts.push(field.value ? "filled" : "empty");
      }
      else if (field.type === "range") parts.push(`value=${quoted(field.value)} from ${field.min || "0"} to ${field.max || "100"}`);
      else if (role !== "button" && role !== "file-input" && field.value) parts.push(`value=${quoted(excerpt(field.value.trim(), max, near))}`);
    } else if (tag === "select") {
      const select = el as HTMLSelectElement;
      const chosen = select.selectedOptions[0];
      if (chosen) parts.push(`selected=${quoted(clean(chosen.text, 40))}`);
      const options = Array.from(select.options).map((option) => clean(option.text, 30));
      if (options.length) parts.push(optionList(options, max, near));
    } else if (role === "textbox" && (el as HTMLElement).isContentEditable) {
      const value = excerpt((el as HTMLElement).innerText.trim(), max, near);
      const secret = SECRET.test(el.getAttribute("autocomplete") ?? "") || SECRET_NAME.test(nameOf(el));
      if (secret) parts.push(value ? "filled" : "empty");
      else if (value) parts.push(`value=${quoted(value)}`);
    } else if (role === "link") {
      const href = el.getAttribute("href") ?? "";
      if (href && !href.startsWith("javascript:")) parts.push(`-> ${shortHref(href)}`);
    }
    const checked = el.getAttribute("aria-checked");
    if (checked && !toggle(el)) parts.push(checked === "true" ? "checked" : "unchecked");
    const expanded = el.getAttribute("aria-expanded");
    if (expanded) parts.push(expanded === "true" ? "expanded" : "collapsed");
    if (el.getAttribute("aria-selected") === "true" || el.getAttribute("aria-current")) parts.push("current");
    if (el.getAttribute("aria-pressed") === "true") parts.push("pressed");
    if ((el as HTMLButtonElement).disabled || el.getAttribute("aria-disabled") === "true") parts.push("disabled");
    if ((el as HTMLInputElement).required) parts.push("required");
    return parts;
  };

  // Lists reuse a row's elements for other records, so a ref is held to the words the model saw with it. A page
  // is alive, though: counters, clocks and status words change around a control that is still the same one.
  type Words = { role: string; name: string[]; row: string[]; twin: boolean };
  const seen = new WeakMap<Element, Words>();
  // Chinese and Japanese put no spaces between words, so there each character counts. Of numbers only what
  // reads as an id counts (four digits, or letters and digits together): "Order 1042", "5M", not "3 new".
  const WORD = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]|[\p{L}\p{N}]{2,}/gu;
  const CLOCK = /^(just|now|ago|secs?|seconds?|mins?|minutes?|hrs?|hours?|days?|today|yesterday|\d{1,3}|\d{1,2}(s|m|h|d|am|pm))$/;
  const ID = /\d/;
  const wordsOf = (text: string): string[] => [...new Set(text.toLowerCase().match(WORD) ?? [])].filter((word) => !CLOCK.test(word));
  const textUpTo = (el: Element, max: number): string | null => {
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let text = "";
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      text += ` ${(node.nodeValue ?? "").trim()}`;
      if (text.length > max) return null;
    }
    return text;
  };
  const wordsAt = (el: Element, role: string, called: string): Words => {
    const name = wordsOf(called);
    for (let up = drawnParent(el), hops = 0; up && up !== document.body && hops < 4; up = drawnParent(up), hops++) {
      const text = textUpTo(up, 300);
      // Too much text for a row: it says nothing about which record this is.
      if (text === null) break;
      const row = wordsOf(text).filter((word) => !name.includes(word));
      if (row.length > 0) return { role, name, row, twin: false };
    }
    return { role, name, row: [], twin: false };
  };
  const same = (a: string[], b: string[]) => a.length === b.length && a.every((word) => b.includes(word));
  const kept = (before: string[], now: string[]) => before.filter((word) => now.includes(word)).length;
  const FIELD_ROLES = new Set(["textbox", "searchbox", "password", "combobox", "slider", "spinbutton", "file-input"]);
  // A row tells records apart only for a control that others on the page are named like ("Delete", "Delete").
  let named = new Map<string, Words>();
  const remember = (el: Element, role: string, called: string) => {
    if (FIELD_ROLES.has(role)) return;
    const words = wordsAt(el, role, called);
    words.twin = seen.get(el)?.twin === true;
    const key = `${role}\n${called}`;
    const other = named.get(key);
    if (other) other.twin = words.twin = true;
    else named.set(key, words);
    seen.set(el, words);
  };
  const movedAway = (el: Element, was: Words): boolean => {
    const text = el.textContent;
    return Array.from(document.querySelectorAll(el.tagName)).some(
      (node) => node !== el && node.textContent === text && same(wordsAt(node, was.role, nameOf(node, Infinity)).row, was.row),
    );
  };
  const replaced = (el: Element, was: Words): boolean => {
    const now = wordsAt(el, was.role, nameOf(el, Infinity));
    // What a button does is in its few words; a link's or a card's are the page's own text, with badges and counts.
    const text = was.name.length > 5 || was.role === "link" || was.role === "clickable" || was.role === "text" || was.role === "image";
    if (text ? 2 * kept(was.name, now.name) < was.name.length : !same(was.name, now.name)) return true;
    if (!was.twin || was.row.length === 0 || same(was.row, now.row)) return false;
    if (kept(was.row, now.row) === 0 || was.row.some((word) => ID.test(word) && !now.row.includes(word))) return true;
    return movedAway(el, was);
  };
  /** The element an action is for, refused if the page has since put something else in its place. */
  const target = (ref: string): Element => {
    const el = lookup(ref);
    const was = seen.get(el);
    if (was && replaced(el, was)) {
      throw new AgentError(`${ref} now shows something else than when you read it; call browser_snapshot and choose again.`);
    }
    return el;
  };

  const elementLine = (el: Element, role: string, max?: number, near?: string[]): string => {
    const name = nameOf(el);
    remember(el, role, name.endsWith("…") ? nameOf(el, Infinity) : name);
    return [`[${refOf(el)}] ${role}`, name ? quoted(name) : "", ...stateOf(el, role, max, near)].filter(Boolean).join(" ");
  };

  const BLOCK = /^(block|flex|grid|table|list-item|table-row|table-cell|flow-root)/;
  const CELL_ROLES = new Set(["cell", "gridcell", "columnheader", "rowheader"]);

  // A view snapshot of a block taller than the screen starts at its first line on screen, so scrolling moves on.
  const onScreenPart = (node: Text, keepsLines: boolean): string => {
    const value = node.nodeValue ?? "";
    const range = document.createRange();
    const lineBottom = (from: number) => {
      range.setStart(node, from);
      range.setEnd(node, Math.min(value.length, from + 64));
      return range.getClientRects()[0]?.bottom ?? Infinity;
    };
    if (lineBottom(0) > 0) return value;
    let lo = 0;
    let hi = value.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (lineBottom(mid) > 0) hi = mid;
      else lo = mid + 1;
    }
    if (lo >= value.length) return "";
    const start = keepsLines ? value.lastIndexOf("\n", lo - 1) + 1 : lo;
    return `…${keepsLines ? "\n" : ""}${value.slice(start)}`;
  };

  // Not visibility: a child can restore it, so the control's own style decides.
  const hiddenWithin = (el: Element, top: Element): boolean => {
    for (let up = el.parentElement; up && up !== top; up = up.parentElement) {
      const style = getComputedStyle(up);
      if (ariaHidden(up) || (up as HTMLElement).hidden === true || style.display === "none" || style.opacity === "0") return true;
    }
    return false;
  };
  const read = (root: Element, wholePage: boolean, budget: number, skip?: Element, from?: Element): { text: string; links: string[]; cut: boolean; cutAt?: Element } => {
    const lines: string[] = [];
    const links: string[] = [];
    let used = 0;
    let cut = false;
    let cutAt: Element | undefined;
    let started = !from;
    let buffer = "";
    let bufferShown = false;
    let bufferKeepsLines = false;
    let bufferCode = false;
    let overflow = false;
    // Tracked apart: endsWith on a long concatenated buffer flattens it every line (quadratic).
    let lineOpen = false;
    // Length after flush collapses whitespace, so the stop below never cuts text that fits.
    let bufferChars = 0;
    let spaceEnd = true;
    const add = (text: string) => {
      if (!text) return;
      buffer += text;
      lineOpen = !text.endsWith("\n");
      bufferChars += text.length - (spaceEnd && /^\s/.test(text) ? 1 : 0);
      spaceEnd = /\s$/.test(text);
    };
    let inPre = 0;
    let inHeading = false;
    let row: string[] | null = null;
    let cell: string[] | null = null;
    let rowRef = "";
    type Carry = { col: number; rows: number; text: string };
    const carries = new Map<Element, Carry[]>();
    let carried: Carry[] = [];
    let fresh: Carry[] = [];
    let span = { cols: 1, rows: 1 };
    // Carried text alone does not make an off-screen row worth reading.
    let rowShown = false;
    const age = (pending: Carry[]) => pending.map((c) => ({ ...c, rows: c.rows - 1 })).filter((c) => c.rows > 0);
    // Rows read line by line or hidden (but laid out) still use up a row of each rowspan over them.
    const skipRow = (el: Element) => {
      const group = el.parentElement;
      const pending = group && carries.get(group);
      if (pending) carries.set(group, age(pending));
    };
    const fillCarried = () => {
      for (let hit = carried.find((c) => c.col === row?.length); row && hit; hit = carried.find((c) => c.col === row?.length))
        row.push(hit.text);
    };
    const addCell = (text: string) => {
      if (!row) return;
      fillCarried();
      const col = row.length;
      if (text) rowShown = true;
      for (let i = 0; i < span.cols; i++) {
        row.push(text);
        if (span.rows > 1) fresh.push({ col: col + i, rows: span.rows - 1, text });
      }
    };
    const push = (line: string) => {
      if (cut) return;
      if (cell || row) {
        if (!cell) rowShown = true;
        (cell ?? row)?.push(line);
        return;
      }
      if (used + line.length + 1 > budget) {
        cut = true;
        return;
      }
      lines.push(line);
      used += line.length + 1;
    };
    const flush = () => {
      const code = bufferCode;
      const text = bufferKeepsLines
        ? buffer.replace(/[^\S\n]+$/gm, "").replace(/^\n+|\s+$/g, "")
        : buffer
            .split("\n")
            .map((line) => clean(line, Infinity))
            .filter(Boolean)
            .join("\n");
      // A lone symbol is an icon or a bullet; a lone digit or letter is a count or a grade.
      if (text && bufferShown && (row || text.length > 1 || /[\p{L}\p{N}]/u.test(text))) {
        // Fence longer than any backtick run inside (CommonMark), cut inside it so the more-below note stays out.
        let longest = 2;
        if (code) for (const run of text.match(/`+/g) ?? []) longest = Math.max(longest, run.length);
        const fence = code ? "`".repeat(longest + 1) : "";
        const room = budget - used - 1 - (code ? 2 * fence.length + 2 : 0);
        const fits = Boolean(row) || text.length <= room || room <= 1;
        const body = fits ? text : `${text.slice(0, room - 1)}…`;
        push(code ? `${fence}\n${body}\n${fence}` : body);
        if (!fits) cut = true;
      }
      buffer = "";
      bufferShown = false;
      bufferKeepsLines = false;
      bufferCode = code && inPre > 0;
      lineOpen = false;
      bufferChars = 0;
      spaceEnd = true;
    };
    const endRow = (group?: Element | null) => {
      flush();
      if (cell) addCell(cell.join(" "));
      fillCarried();
      while (row && carried.some((c) => c.col > (row?.length ?? 0))) {
        row.push("");
        fillCarried();
      }
      if (group) carries.set(group, [...age(carried), ...fresh]);
      const cells = row;
      const shown = rowShown;
      const prefix = rowRef;
      row = cell = null;
      rowRef = "";
      carried = fresh = [];
      rowShown = false;
      if (!cells || !shown) return;
      const line = prefix + cells.map((text) => (text ? ` ${text.replace(/\s*\n\s*/g, " ").replace(/\|/g, "\\|")} ` : " ")).join("|").trim();
      const room = budget - used - 1;
      if (line.length <= room) push(line);
      else {
        if (room > 1) push(`${line.slice(0, room - 1)}…`);
        cut = true;
      }
    };
    const walk = (el: Element) => {
      visit(el);
      // The innermost element unwinds first: the one whose words no longer fit.
      if (cut || overflow) cutAt ??= el;
    };
    const visit = (el: Element) => {
      if (cut || el === skip) return;
      if (el === from) started = true;
      // Only what holds the starting point is opened until it is reached.
      if (!started && !lineage(from ?? null).includes(el)) return;
      const tag = el.tagName.toLowerCase();
      if (SKIP.has(tag)) return;
      const style = getComputedStyle(el);
      if (hidden(el, style)) {
        if (!row && style.display !== "none" && (el.tagName === "TR" || el.getAttribute("role")?.trim().split(/\s+/)[0] === "row")) skipRow(el);
        return;
      }
      const role = roleOf(el);
      const rect = role ? boxed(el) : el.getBoundingClientRect();
      const shown = wholePage || onScreen(rect);
      if (role) {
        if (sized(rect) || role === "checkbox" || role === "radio") {
          flush();
          if (shown && started) {
            const left = budget - used - 1;
            // A field scrolls inside its box: its whole value would crowd out the controls drawn after it.
            const room = el === root ? left : Math.min(left, FIELD_CHARS);
            let line = elementLine(el, role, room);
            const fits = line.length <= room;
            const rest = !fits && room < left ? " (snapshot its ref for the rest)" : "";
            if (!fits) {
              const target = room - rest.length;
              let lo = 0;
              let hi = target;
              while (lo < hi) {
                const mid = (lo + hi + 1) >> 1;
                if (elementLine(el, role, mid).length <= target) lo = mid;
                else hi = mid - 1;
              }
              line = elementLine(el, role, lo) + rest;
            }
            push(line);
            if (!fits && !rest) cut = true;
            if (role === "link" && links.length < MAX_LINKS) {
              const href = (el as HTMLAnchorElement).href;
              if (href) links.push(href);
            }
          }
        }
        // A custom combobox wraps its field, so the walk must go on into it.
        const field = tag === "select" || tag === "textarea";
        const more =
          !inHeading &&
          !field &&
          el.getAttribute("aria-expanded") !== "false" &&
          role !== "textbox" &&
          role !== "searchbox" &&
          (((el.textContent ?? "").length > 80 && clean(visibleText(el), Infinity).length > 80) ||
            Array.from(el.querySelectorAll(CONTROL)).some((child) => {
              const box = child.getBoundingClientRect();
              return (
                roleOf(child) && sized(box) && !clipped(child, box) && !hidden(child, getComputedStyle(child)) && !hiddenWithin(child, el)
              );
            }));
        if (!more && (role !== "combobox" || field)) return;
      }
      const handled = !role && shown && !inPre && sized(rect) && clickable(el, style);
      if (tag === "iframe" || tag === "canvas" || tag === "video" || tag === "img") {
        if (shown && sized(rect)) {
          const label = clean(tag === "img" ? el.getAttribute("alt") : tag === "iframe" ? el.getAttribute("title") : "", 80);
          if (tag !== "img" || label) {
            flush();
            push(handled && label ? elementLine(el, "image") : `${tag === "img" ? "image" : tag}${label ? ` ${quoted(label)}` : ""}`);
          }
        }
        return;
      }
      const refHere = () => {
        elementLine(el, "clickable");
        return `[${refOf(el)}] `;
      };
      const heading = /^h([1-6])$/.exec(tag);
      if (heading) {
        flush();
        const text = clean(visibleText(el), 200);
        const line = !handled || el.querySelector(CONTROL) ? text : nameOf(el) === text ? elementLine(el, "clickable") : refHere() + text;
        if (shown && text) push(`${"#".repeat(Number(heading[1]))} ${line}`);
        // Its links and buttons still get refs; its words are already out.
        inHeading = true;
        for (const child of Array.from(el.querySelectorAll("a[href], button, input, [role]"))) if (!hiddenWithin(child, el)) walk(child);
        inHeading = false;
        return;
      }
      const block = BLOCK.test(style.display);
      // A block inside a code block is one of its lines (highlighters wrap each line), not a paragraph.
      const codeLine = block && inPre > 0;
      // Code lines share one buffer, so each keeps the per-block rule: a line off screen or with no size stays out.
      if (codeLine && !(shown && sized(rect))) return;
      const ariaRole = el.getAttribute("role")?.trim().split(/\s+/)[0] ?? "";
      // A row holding a table, code, headings, lists or paragraphs is layout (an email or old site), read line by line.
      const opensRow =
        !row &&
        (tag === "tr" || ariaRole === "row") &&
        !el.querySelector(
          "table, pre, h1, h2, h3, h4, h5, h6, ul, ol, dl, blockquote, p ~ p, [role=table], [role=grid], [role=treegrid], [role=row], [role=heading], [role=list]",
        );
      const opensCell = Boolean(row) && !cell && (tag === "td" || tag === "th" || CELL_ROLES.has(ariaRole));
      // Past a card's length of text it is a region of the page, not a thing to press.
      const alone = handled && !opensRow && !el.querySelector(CONTROL) && textUpTo(el, 200) !== null ? nameOf(el) : "";
      if (alone && !opensCell) {
        flush();
        push(elementLine(el, "clickable"));
        // An aria-label or a long name cut short can stand for less than the card shows: its price, its stock.
        if (alone === clean(visibleText(el), Infinity)) return;
      }
      if (opensRow) {
        flush();
        rowRef = handled && nameOf(el) ? refHere() : "";
        row = [];
        carried = (el.parentElement && carries.get(el.parentElement)) ?? [];
        fresh = [];
      } else if (!row && (tag === "tr" || ariaRole === "row")) skipRow(el);
      else if (opensCell) {
        flush();
        cell = [];
        const native = tag === "td" || tag === "th";
        const cols = native ? (el as HTMLTableCellElement).colSpan : Number(el.getAttribute("aria-colspan"));
        const rows = native ? (el as HTMLTableCellElement).rowSpan : Number(el.getAttribute("aria-rowspan") ?? 1);
        // A span of 0 runs to the end of the row group (HTML and ARIA 1.2).
        span = { cols: Math.min(Math.max(cols, 1) || 1, 1000), rows: rows === 0 ? 65534 : Math.max(rows, 1) || 1 };
      }
      if (block && !codeLine) flush();
      if (codeLine && lineOpen) add("\n");
      if (tag === "pre") {
        inPre++;
        if (block) bufferCode = true;
      }
      // A label's words are already its field's name.
      const labelled = tag === "label" && Boolean((el as HTMLLabelElement).control);
      // Text too small to read is there for the model, not the user. Only this element's own text:
      // a font-size:0 parent whose children reset it is a common inline-block layout trick.
      const unreadable = Number.parseFloat(style.fontSize) < 2;
      const keepsLines = /^(pre|break-spaces)/.test(style.whiteSpace);
      if (tag === "br") {
        add("\n");
        if (keepsLines) bufferKeepsLines = true;
        return;
      }
      const children = el.shadowRoot ? [...Array.from(el.shadowRoot.childNodes), ...Array.from(el.childNodes)] : Array.from(el.childNodes);
      for (const node of children) {
        if (cut || overflow) return;
        if (bufferShown && bufferChars > budget - used) {
          overflow = true;
          return;
        }
        if (node.nodeType === Node.TEXT_NODE) {
          if (!started) continue;
          const raw = node.nodeValue ?? "";
          const value = wholePage || rect.top >= 0 || !shown || !raw.trim() ? raw : onScreenPart(node as Text, keepsLines);
          if (unreadable) add(" ");
          else if (!labelled) {
            add(keepsLines ? value : value.replace(/\s+/g, " "));
            if (keepsLines && value.includes("\n")) bufferKeepsLines = true;
            if (value.trim() && shown && sized(rect)) bufferShown = true;
          }
        } else if (node.nodeType === Node.ELEMENT_NODE) {
          walk(node as Element);
        }
      }
      if (tag === "pre") inPre--;
      if (codeLine) {
        if (lineOpen) add("\n");
        bufferKeepsLines = true;
      } else if (block) flush();
      if (opensCell && cell) {
        flush();
        const text = cell.join(" ");
        cell = null;
        addCell(alone && text ? refHere() + text : text);
      } else if (opensRow) endRow(el.parentElement);
    };
    walk(root);
    endRow();
    if (overflow) cut = true;
    return { text: lines.join("\n"), links, cut, cutAt };
  };

  const scroller = (): Element => document.scrollingElement ?? document.documentElement;

  const scrolls = (node: Element): boolean => {
    const overflow = getComputedStyle(node).overflowY;
    return (overflow === "auto" || overflow === "scroll") && node.scrollHeight > node.clientHeight + 1;
  };
  const panelAround = (from: Element | null): Element | null => {
    for (let node = from; node && node !== document.body && node !== scroller(); node = drawnParent(node)) if (scrolls(node)) return node;
    return null;
  };
  /** What browser_scroll moves: the page, or in an app whose page is fixed, the panel under the middle of the screen. */
  const scrolled = (): Element => {
    const page = scroller();
    const panel = panelAround(deepAt(window.innerWidth / 2, window.innerHeight / 2));
    const dialog = panel ? openDialog() : null;
    if (panel && dialog && (dialog.contains(panel) || panel.contains(dialog))) return panel;
    return page.scrollHeight > page.clientHeight + 1 ? page : (panel ?? page);
  };

  const position = (): string => {
    const page = scroller();
    const height = Math.max(page.scrollHeight, document.body?.scrollHeight ?? 0);
    if (height <= window.innerHeight + 4) {
      const panel = scrolled();
      if (panel === page || panel.scrollHeight <= panel.clientHeight + 4) return "";
      const from = Math.round(panel.scrollTop);
      return `Showing ${from}-${from + panel.clientHeight}px of ${panel.scrollHeight}px of the panel; scroll for more.`;
    }
    const top = Math.round(page.scrollTop || window.scrollY);
    const bottom = Math.min(height, top + window.innerHeight);
    return `Showing ${top}-${bottom}px of ${height}px; scroll for more.`;
  };

  // Many sites keep their dialogs in the page, hidden until needed.
  const drawn = (el: Element): boolean => {
    const check = (el as Element & { checkVisibility?: (options?: object) => boolean }).checkVisibility;
    if (check) return check.call(el, { checkOpacity: true, checkVisibilityCSS: true });
    return el.getClientRects().length > 0 && !hidden(el, getComputedStyle(el));
  };
  const openDialog = (): Element | null =>
    Array.from(document.querySelectorAll("dialog[open], [role=dialog][aria-modal=true], [role=alertdialog]")).filter(drawn).pop() ?? null;

  // Where the last view was cut, so scrolling down goes there and not past what was never shown.
  let leftOff: WeakRef<Element> | null = null;
  // Set when the page can scroll no further yet its last view was cut: the next view goes on from there.
  let resume: WeakRef<Element> | null = null;
  const snapshot = (fullPage: boolean, ref?: string): Record<string, unknown> => {
    named = new Map();
    const root = ref ? lookup(ref) : (document.body ?? document.documentElement);
    const limit = fullPage || ref ? PAGE_CHARS : VIEW_CHARS;
    const from = ref || fullPage ? undefined : resume?.deref();
    resume = null;
    let { text, links, cut, cutAt } = read(root, fullPage || Boolean(ref), limit, undefined, from?.isConnected ? from : undefined);
    const dialog = openDialog();
    // Dialogs sit at the end of the page, where the cut falls: the one in front is read first then.
    if (cut && dialog && !ref && !from) {
      const front = read(dialog, fullPage, limit);
      if (front.text) {
        const rest = read(root, fullPage, Math.max(0, limit - front.text.length), dialog);
        text = `${front.text}\n\nBehind the dialog:\n${rest.text}`;
        links = [...front.links, ...rest.links].slice(0, MAX_LINKS);
        cut = front.cut || rest.cut;
        cutAt = front.cut ? front.cutAt : rest.cutAt;
      }
    }
    if (!ref && !fullPage) leftOff = cut && cutAt && cutAt !== from ? new WeakRef(cutAt) : null;
    const header = !ref && !fullPage ? position() : "";
    const tail = cut ? "\n… (more below: use browser_scroll, browser_find, or a snapshot ref)" : "";
    const notes = [header, from ? "Continued from where the last view was cut." : "", dialog ? "A dialog is open." : ""].filter(Boolean).join(" ");
    return { ok: true, text: `${notes ? `${notes}\n` : ""}${text || "(nothing readable here)"}${tail}`, links, doc: refOf(document.documentElement) };
  };

  const find = (query: string): Record<string, unknown> => {
    named = new Map();
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    const hits: string[] = [];
    const links: string[] = [];
    // The snapshot's rules too, so hidden text can't reach the model through a search instead.
    const visible = (el: Element) => {
      if (!sized(el.getBoundingClientRect())) return false;
      for (let node: Element | null = el; node; node = parentOf(node)) if ((node as HTMLElement).hidden === true || ariaHidden(node)) return false;
      const check = (el as Element & { checkVisibility?: (options?: object) => boolean }).checkVisibility;
      if (check && !toggle(el)) return check.call(el, { checkOpacity: true, checkVisibilityCSS: true });
      if (check && !check.call(el, { checkVisibilityCSS: true })) return false;
      for (let node: Element | null = el; node; node = parentOf(node)) {
        if (hidden(node, getComputedStyle(node))) return false;
      }
      return true;
    };
    const all: Element[] = [];
    const gather = (root: Element | ShadowRoot) => {
      for (const el of Array.from(root.querySelectorAll("*"))) {
        if (all.length >= 30000) return;
        all.push(el);
        if (el.shadowRoot) gather(el.shadowRoot);
      }
    };
    if (document.body) gather(document.body);
    for (const el of all) {
      if (hits.length >= 20) break;
      const tag = el.tagName.toLowerCase();
      if (SKIP.has(tag)) continue;
      const role = roleOf(el);
      let haystack = "";
      if (role) haystack = `${role} ${nameOf(el, Infinity)} ${stateOf(el, role).join(" ")}`;
      else {
        const own = Array.from(el.childNodes)
          .filter((node) => node.nodeType === Node.TEXT_NODE)
          .map((node) => node.nodeValue ?? "")
          .join(" ");
        if (!own.trim() || Number.parseFloat(getComputedStyle(el).fontSize) < 2) continue;
        haystack = own;
      }
      const lower = haystack.toLowerCase();
      if (!terms.every((term) => lower.includes(term))) continue;
      if (!visible(el)) continue;
      const rect = el.getBoundingClientRect();
      const where = rect.bottom < 0 ? " (above)" : rect.top > window.innerHeight ? " (below)" : "";
      if (role) {
        hits.push(`${elementLine(el, role, FIND_VALUE_CHARS, terms)}${where}`);
        const href = (el as HTMLAnchorElement).href;
        if (role === "link" && href) links.push(href);
      } else {
        remember(el, "text", nameOf(el, Infinity));
        hits.push(`[${refOf(el)}] text ${quoted(clean(haystack, 160))}${where}`);
      }
    }
    return { ok: true, text: hits.length ? hits.join("\n") : `Nothing on this page matches ${quoted(query)}.`, links };
  };

  // The normalized type: a button with an invalid type attribute is a submit button.
  const isSubmitter = (node: Element) =>
    node instanceof HTMLButtonElement
      ? node.type === "submit"
      : node instanceof HTMLInputElement && (node.type === "submit" || node.type === "image");
  /** The button Enter in a field submits with, as a browser picks it: the form's first submit button
   *  in tree order (form.elements leaves out <input type=image>). */
  const defaultButton = (form: HTMLFormElement | null) =>
    form
      ? (Array.from((form.getRootNode() as Document | ShadowRoot).querySelectorAll("button, input")).find(
          (node) => (node as HTMLInputElement).form === form && isSubmitter(node),
        ) as HTMLButtonElement | HTMLInputElement | undefined)
      : undefined;

  type Point = { x: number; y: number };
  const pointIn = (command: Record<string, unknown>): Point | null =>
    typeof command.x === "number" && typeof command.y === "number" && Number.isFinite(command.x) && Number.isFinite(command.y)
      ? { x: command.x, y: command.y }
      : null;

  // The agent's pointer (Settings > Browser). Everything it moves lives in a closed shadow root, which
  // no MutationObserver on the document sees, so the page and the settle wait only see it inserted
  // once; it moves by transform (compositor only) and pointer-events: none keeps it out of hit tests.
  // CSSOM and createElementNS only: a page's CSP or Trusted Types can block <style> and innerHTML.
  const cursor = (() => {
    const SVG = "http://www.w3.org/2000/svg";
    const IDLE_MS = 4000;
    let on = false;
    // Reduce motion: the cursor jumps and fades instead of gliding, and presses get no ring.
    let still = false;
    // Studio's accent as "r,g,b"; only digits parsed from rgb() ever reach a style.
    let rgb = "59,130,246";
    let parts: { host: HTMLElement; mover: HTMLElement; arrow: SVGSVGElement; ring: HTMLElement; rgb: string } | null = null;
    let shown = false;
    let masking = false;
    let idle = 0;
    // Only the host needs !important (page CSS can reach it); inside the closed root it would also
    // outrank the ring's animation.
    const styled = <E extends Element>(el: E, css: Record<string, string>, important = false): E => {
      for (const [name, value] of Object.entries(css)) {
        (el as unknown as HTMLElement).style.setProperty(name, value, important ? "important" : "");
      }
      return el;
    };
    // The glow is on the arrow alone: under a shared filter the ring's pulse would re-run it every frame.
    const tint = () => {
      if (!parts || parts.rgb === rgb) return;
      parts.rgb = rgb;
      parts.arrow.style.filter = `drop-shadow(0 0 3px rgba(${rgb},.95)) drop-shadow(0 0 7px rgba(${rgb},.55))`;
      parts.ring.style.borderColor = `rgba(${rgb},.9)`;
    };
    const build = () => {
      if (parts?.host.isConnected) return parts;
      remove();
      const host = styled(document.createElement("unsloth-agent-cursor"), {
        all: "initial", display: "block", position: "fixed", left: "0", top: "0", width: "0", height: "0",
        overflow: "visible", "pointer-events": "none", "z-index": "2147483647", contain: "layout style size",
      }, true);
      host.setAttribute("aria-hidden", "true");
      const root = host.attachShadow({ mode: "closed" });
      const mover = styled(document.createElement("div"), {
        position: "absolute", left: "0", top: "0", opacity: "0", "will-change": "transform, opacity",
        transition: "opacity 160ms ease-out",
      });
      const ring = styled(document.createElement("div"), {
        position: "absolute", left: "-14px", top: "-14px", width: "28px", height: "28px", "box-sizing": "border-box",
        "border-radius": "50%", border: "2px solid", opacity: "0",
      });
      // Hugeicons cursor-02 with corners rounded by a round-joined fill stroke, scaled back about
      // its tip at (3, 3); the rounded tip lands 1.25px short of (0, 0), hence the offset.
      const arrow = styled(document.createElementNS(SVG, "svg"), {
        position: "absolute", left: "-1.25px", top: "-1.25px", width: "24px", height: "24px", overflow: "visible",
      });
      arrow.setAttribute("viewBox", "0 0 24 24");
      const shape = document.createElementNS(SVG, "g");
      shape.setAttribute("transform", "translate(3 3) scale(.837) translate(-3 -3)");
      for (const [color, width] of [["#fff", "6.5"], ["#0b0b0f", "3.5"]]) {
        const path = document.createElementNS(SVG, "path");
        path.setAttribute(
          "d",
          "M9.80282 4.62973L15.8364 6.99069C19.3164 8.35243 21.0564 9.03329 20.9987 10.1133C20.941 11.1934 19.1251 11.6886 15.4933 12.6791C14.412 12.974 13.8713 13.1215 13.4964 13.4963C13.1215 13.8712 12.9741 14.4119 12.6791 15.4933C11.6887 19.125 11.1934 20.9409 10.1134 20.9986C9.03335 21.0563 8.35249 19.3163 6.99075 15.8363L4.62979 9.80276C3.20411 6.15934 2.49127 4.33764 3.41448 3.41442C4.3377 2.49121 6.15941 3.20405 9.80282 4.62973Z",
        );
        path.setAttribute("fill", color);
        path.setAttribute("stroke", color);
        path.setAttribute("stroke-width", width);
        path.setAttribute("stroke-linejoin", "round");
        shape.append(path);
      }
      arrow.append(shape);
      mover.append(ring, arrow);
      root.append(mover);
      parts = { host, mover, arrow, ring, rgb: "" };
      shown = false;
      return parts;
    };
    // A modal dialog, an open popover or a fullscreen element paints above every z-index (and fullscreen
    // shows only its own subtree), so the cursor goes into the topmost one. Not the top layer itself:
    // a popover's ::backdrop could take the user's clicks.
    const layer = (): Element => {
      let top: Element | null = document.fullscreenElement;
      // Queried apart: a selector this engine doesn't know would void the other.
      for (const selector of ["dialog:modal", ":popover-open"]) {
        try {
          const open = document.querySelectorAll(selector);
          if (open.length > 0) top = open[open.length - 1];
        } catch {
          // Unknown selector.
        }
      }
      return top && !/^(video|img|canvas|iframe|input|textarea|select)$/i.test(top.tagName) ? top : document.documentElement;
    };
    function remove() {
      window.clearTimeout(idle);
      parts?.host.remove();
      parts = null;
      shown = false;
    }
    return {
      get on() {
        return on;
      },
      /** From every command, so turning it off in Settings clears it at the next call. */
      configure(command: Record<string, unknown>) {
        if (typeof command.cursor === "boolean" && command.cursor !== on) {
          on = command.cursor;
          if (!on) remove();
        }
        const color = typeof command.cursorColor === "string" ? /^rgb\((\d{1,3}), (\d{1,3}), (\d{1,3})\)$/.exec(command.cursorColor) : null;
        if (color) rgb = color.slice(1).map((part) => Math.min(255, Number(part))).join(",");
        if (typeof command.cursorStill === "boolean") still = command.cursorStill;
      },
      /** Glides to `at` (CSS px of the viewport); `press` adds the ring. Drag steps come every frame,
       *  so they follow closely (`glideMs`); a jump to a new target eases. */
      show(at: Point, press: boolean, glideMs = 180) {
        if (!on) return;
        const c = build();
        tint();
        const parent = layer();
        if (c.host.parentNode !== parent) {
          parent.append(c.host);
          shown = false;
        }
        // Appearing after a rest: at the target, not gliding in from where it faded, and without the
        // forced layout a transition reset would need.
        const glide = shown && !still;
        c.mover.style.transition = glide
          ? `transform ${glideMs}ms cubic-bezier(.2,.7,.3,1), opacity 160ms ease-out`
          : "opacity 160ms ease-out";
        c.mover.style.transform = `translate3d(${Math.round(at.x)}px, ${Math.round(at.y)}px, 0)`;
        c.mover.style.opacity = masking ? "0" : "1";
        shown = true;
        if (press && !still && typeof c.ring.animate === "function") {
          c.ring.animate(
            [
              { transform: "scale(.35)", opacity: 0.9 },
              { transform: "scale(1.5)", opacity: 0 },
            ],
            { duration: 420, delay: glide ? glideMs : 0, easing: "ease-out" },
          );
        }
        window.clearTimeout(idle);
        idle = window.setTimeout(() => {
          shown = false;
          if (parts) parts.mover.style.opacity = "0";
        }, IDLE_MS);
      },
      /** Out of the model's screenshots: it would read the pointer as part of the page. */
      mask(hide: boolean) {
        masking = hide;
        if (!parts) return;
        parts.mover.style.transition = "none";
        parts.mover.style.opacity = !hide && shown ? "1" : "0";
      },
    };
  })();
  /** Where an action will land, taken before it runs: a click can remove its own target. Scrolled as
   *  the action itself scrolls (so its own scroll is then a no-op); a dropdown, which isn't scrolled, as it is. */
  const aimAt = (command: Record<string, unknown>): Point | null => {
    const op = command.op;
    if (op !== "click" && op !== "type" && op !== "select" && op !== "pointer") return null;
    const at = pointIn(command);
    if (at || op === "pointer") return at;
    const el = byRef.get(Number(String(command.ref ?? "").replace(/^r/i, "")))?.deref();
    if (!el?.isConnected) return null;
    if (op === "click") el.scrollIntoView({ block: "center", inline: "center" });
    else if (op === "type") el.scrollIntoView({ block: "center" });
    const rect = el.getBoundingClientRect();
    return sized(rect) ? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 } : null;
  };

  const deepAt = (x: number, y: number): Element | null => {
    let el = document.elementFromPoint(x, y);
    while (el?.shadowRoot) {
      const inner = el.shadowRoot.elementFromPoint(x, y);
      if (!inner || inner === el) break;
      el = inner;
    }
    return el;
  };
  const focused = (): Element | null => {
    let el = document.activeElement;
    while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
    return el;
  };
  const elementAt = ({ x, y }: Point): Element => {
    const outside = "that point is outside the visible page; take a screenshot to see what is there.";
    if (x < 0 || y < 0 || x >= window.innerWidth || y >= window.innerHeight) throw new AgentError(outside);
    const el = deepAt(x, y);
    if (!el) throw new AgentError(outside);
    if (el instanceof HTMLIFrameElement || el.tagName.toLowerCase() === "frame") {
      throw new AgentError("that point is inside an embedded frame, which the browser tools can't reach.");
    }
    return el;
  };

  const describe = (ref: string, value?: unknown, point?: Point | null): Record<string, unknown> => {
    const found = point ? elementAt(point) : ref ? target(ref) : (focused() ?? document.body);
    // A click on text inside a button or label reaches that control (a label being its field or
    // button), which may submit; a point or a ref can land on text inside one, so gate the control.
    const control = point || ref ? (lineage(found).find((node) => roleOf(node) !== null) ?? found) : found;
    const holder = control.closest("button, label") ?? control;
    const el = holder instanceof HTMLLabelElement && holder.control ? holder.control : holder;
    const field = el as HTMLInputElement;
    const form = (field.form ?? el.closest("form")) as HTMLFormElement | null;
    // Through shadow roots, as linkOut finds it, so the link is gated before a native click follows it.
    const anchor = linkOf(el);
    const tag = el.tagName.toLowerCase();
    const type = (field.type || "").toLowerCase();
    const submits = Boolean(form) && isSubmitter(el);
    // What actually submits: this button, or for Enter in a field the form's default button.
    // Its formaction/formmethod override the form's, as browsers and the proxied frame honor.
    const submitter = submits ? el : defaultButton(form);
    const method = submitter?.getAttribute("formmethod") || form?.getAttribute("method") || "get";
    const action = submitter?.hasAttribute("formaction")
      ? new URL(submitter.getAttribute("formaction") ?? "", document.baseURI).href
      : form?.action || pageUrl().href;
    // form.elements, not descendants: a field joins a form from anywhere with form="id".
    const passwords = Array.from(form?.elements ?? []).filter(
      (node): node is HTMLInputElement => (node as HTMLInputElement).type === "password",
    );
    const unlabelled = (el as HTMLElement).isContentEditable && roleOf(el) === "textbox" && !el.getAttribute("aria-label") && !el.getAttribute("aria-labelledby");
    const info = {
      role: roleOf(el) ?? (anchor ? "link" : "element"),
      name: nameOf(el) || nameOf(anchor ?? el),
      ...(unlabelled
        ? { label: clean(el.getAttribute("aria-placeholder") || el.getAttribute("data-placeholder") || el.getAttribute("title")) }
        : {}),
      tag,
      type,
      href: anchor?.href ?? "",
      autocomplete: (el.getAttribute("autocomplete") ?? "").toLowerCase(),
      formMethod: form ? method.toLowerCase() : "get",
      formAction: form ? action : "",
      formHasPassword: passwords.length > 0,
      formPasswordFilled: passwords.some((field) => field.value !== ""),
      submits,
      // What choose() will pick, so the panel gates that option's label, not the model's words.
      ...(el instanceof HTMLSelectElement && typeof value === "string"
        ? { option: clean(findOption(el, value)?.text ?? "", 200) }
        : {}),
      ...(!submits && submitter ? { submitter: clean(nameOf(submitter), 200) } : {}),
    };
    return point ? { ok: true, info, hit: refOf(found), sig: JSON.stringify(info), doc: refOf(document.documentElement) } : { ok: true, info };
  };

  const stillAt = (at: Point, expect: unknown, sig?: unknown): Element => {
    const el = elementAt(at);
    if (typeof expect === "string" && expect && refOf(el) !== expect) {
      throw new AgentError("the page changed under that point; take a screenshot to see it again.");
    }
    // And what it is: an href or form can change on the same node between the check and the act.
    if (typeof sig === "string" && sig && describe("", undefined, at).sig !== sig) {
      throw new AgentError("the page changed under that point; take a screenshot to see it again.");
    }
    return el;
  };

  const covering = (el: Element): Element | null => {
    const rect = boxed(el);
    const top = deepAt(rect.left + rect.width / 2, rect.top + rect.height / 2);
    const above = lineage(el);
    if (!top || above.includes(top) || lineage(top).includes(el)) return null;
    if ((top as HTMLLabelElement).control === el) return null;
    // Only an overlay counts: a styled box over a real checkbox is how many sites draw them.
    for (const node of lineage(top)) {
      if (node === document.body || above.includes(node)) return null;
      const position = getComputedStyle(node).position;
      if (position === "fixed" || position === "sticky") return node;
    }
    return null;
  };

  const mouse = (el: Element, type: string, at?: Point, buttons = 0, relatedTarget: Element | null = null): boolean => {
    const rect = boxed(el);
    const init = {
      bubbles: !/(enter|leave)$/.test(type),
      cancelable: true,
      composed: true,
      clientX: at ? at.x : rect.left + rect.width / 2,
      clientY: at ? at.y : rect.top + rect.height / 2,
      button: 0,
      buttons,
      relatedTarget,
      view: window,
    };
    const event = type.startsWith("pointer")
      ? new PointerEvent(type, { ...init, pointerId: 1, pointerType: "mouse", isPrimary: true })
      : new MouseEvent(type, init);
    return el.dispatchEvent(event);
  };

  const linkOf = (el: Element): HTMLAnchorElement | null =>
    lineage(el).find((node): node is HTMLAnchorElement => node instanceof HTMLAnchorElement && node.hasAttribute("href")) ?? null;
  const INNER = "button, input, select, textarea, summary, [role=button], [role=checkbox], [role=switch]";
  /** A button inside a link: its own handler runs, and the link is followed only if that lets it be. The link is
   *  disarmed at the last moment, so the page's handlers still see it whole. */
  const linkAfter = (el: Element, act: () => void): string | null => {
    const anchor = linkOf(el);
    const href = anchor?.getAttribute("href");
    if (!anchor || href == null) return null;
    const full = anchor.href;
    let click: Event | null = null;
    const disarm = () => anchor.removeAttribute("href");
    const first = (event: Event) => {
      click = event;
      for (const stop of ["stopPropagation", "stopImmediatePropagation"] as const) {
        const own = event[stop].bind(event);
        event[stop] = () => {
          own();
          disarm();
        };
      }
    };
    window.addEventListener("click", first, true);
    window.addEventListener("click", disarm);
    try {
      act();
    } finally {
      window.removeEventListener("click", first, true);
      window.removeEventListener("click", disarm);
      anchor.setAttribute("href", href);
    }
    return click && !(click as Event).defaultPrevented ? full : null;
  };
  const linkOut = (el: Element, directLinks: boolean): string | null => {
    const anchor = linkOf(el);
    const href = anchor?.href ?? "";
    if (!anchor || !/^https?:/i.test(href)) return null;
    const target = new URL(href);
    // href="#" has an empty hash, yet stays on the page like any other fragment.
    const hashOnly = href.includes("#") && target.href.split("#")[0] === pageUrl().href.split("#")[0];
    return !hashOnly && (directLinks || anchor.target === "_blank") ? href : null;
  };

  const parentOf = (node: Element): Element | null => {
    if (node.parentElement) return node.parentElement;
    const root = node.getRootNode();
    return root instanceof ShadowRoot ? root.host : null;
  };
  const lineage = (el: Element | null): Element[] => {
    const chain: Element[] = [];
    for (let node = el; node; node = parentOf(node)) chain.push(node);
    return chain;
  };

  let hovered: Element | null = null;
  const hoverTo = (el: Element, at: Point, buttons = 0) => {
    if (hovered !== el) {
      const old = hovered?.isConnected ? hovered : null;
      const before = lineage(old);
      const after = lineage(el);
      if (old) {
        mouse(old, "pointerout", at, buttons, el);
        mouse(old, "mouseout", at, buttons, el);
        for (const node of before.filter((node) => !after.includes(node))) {
          mouse(node, "pointerleave", at, buttons, el);
          mouse(node, "mouseleave", at, buttons, el);
        }
      }
      mouse(el, "pointerover", at, buttons, old);
      mouse(el, "mouseover", at, buttons, old);
      for (const node of after.filter((node) => !before.includes(node)).reverse()) {
        mouse(node, "pointerenter", at, buttons, old);
        mouse(node, "mouseenter", at, buttons, old);
      }
      hovered = el;
    }
    mouse(el, "pointermove", at, buttons);
    mouse(el, "mousemove", at, buttons);
  };

  const FOCUSABLE = "a[href], button, input, select, textarea, summary, [tabindex], [contenteditable]";
  const pressAt = (el: Element, at: Point, expect?: unknown, sig?: unknown) => {
    hoverTo(el, at);
    // A hover handler can open an overlay or rewire the target: the press waits for a fresh check.
    if (expect && stillAt(at, expect, sig) !== el) {
      throw new AgentError("the page changed under that point; take a screenshot to see it again.");
    }
    mouse(el, "pointerdown", at, 1);
    if (mouse(el, "mousedown", at, 1)) (el.closest(FOCUSABLE) as HTMLElement | null)?.focus?.({ preventScroll: true });
  };

  const clickAt = (at: Point, directLinks: boolean, expect: unknown, sig: unknown): Record<string, unknown> => {
    const el = stillAt(at, expect, sig);
    // As a real click: a disabled control takes none, and a dispatched one would still reach its listeners.
    if (el.closest(":disabled")) return { ok: false, error: `${refOf(el)} is disabled or read-only.` };
    const navigate = linkOut(el, directLinks);
    const press = () => {
      pressAt(el, at, expect, sig);
      mouse(el, "pointerup", at);
      mouse(el, "mouseup", at);
      mouse(el, "click", at);
    };
    if (navigate) return followed(el, navigate, press);
    press();
    return { ok: true };
  };

  const locate = (ref: string, scroll: boolean): Record<string, unknown> => {
    const el = target(ref);
    const centre = () => {
      const rect = el.getBoundingClientRect();
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    };
    const inView = ({ x, y }: Point) => x >= 0 && y >= 0 && x < window.innerWidth && y < window.innerHeight;
    if (scroll && !inView(centre())) el.scrollIntoView({ block: "nearest", inline: "nearest" });
    const at = centre();
    if (!inView(at)) return { ok: true };
    if (!lineage(elementAt(at)).includes(el)) {
      return { ok: false, error: `${ref} is covered by an overlay; snapshot to find its close button, or scroll first.` };
    }
    return { ok: true, ...at };
  };

  // `html`: the source is draggable, so a browser would send drag events, not mouse moves.
  let drag: { html: { source: Element; data: DataTransfer; over: Element | null; accepted: boolean } | null } | null = null;
  const dragEvent = (el: Element, type: string, at: Point, data: DataTransfer): boolean =>
    el.dispatchEvent(
      new DragEvent(type, { bubbles: true, cancelable: true, composed: true, clientX: at.x, clientY: at.y, dataTransfer: data, view: window }),
    );

  const pointer = (phase: unknown, at: Point, expect: unknown, sig: unknown): Record<string, unknown> => {
    // The press and the release are held to the elements the user was asked about; moves are not.
    const el = phase === "down" || phase === "up" ? stillAt(at, expect, sig) : elementAt(at);
    if (phase === "down") {
      if (el.closest(":disabled")) return { ok: false, error: `${refOf(el)} is disabled or read-only.` };
      pressAt(el, at, expect, sig);
      drag = { html: null };
      const source = lineage(el).find((node) => node.getAttribute("draggable") === "true");
      if (source && typeof DataTransfer === "function" && typeof DragEvent === "function") {
        const data = new DataTransfer();
        if (dragEvent(source, "dragstart", at, data)) drag.html = { source, data, over: null, accepted: false };
      }
      return { ok: true };
    }
    if (phase === "move") {
      const html = drag?.html;
      if (!html) {
        hoverTo(el, at, drag ? 1 : 0);
        return { ok: true };
      }
      dragEvent(html.source, "drag", at, html.data);
      if (html.over !== el) {
        if (html.over) dragEvent(html.over, "dragleave", at, html.data);
        dragEvent(el, "dragenter", at, html.data);
        html.over = el;
      }
      html.accepted = !dragEvent(el, "dragover", at, html.data);
      return { ok: true };
    }
    const html = drag?.html;
    drag = null;
    if (phase === "cancel") {
      key(document.activeElement ?? document.body, "Escape");
      if (html) dragEvent(html.source, "dragend", at, html.data);
      else {
        hoverTo(el, at, 1);
        mouse(el, "pointerup", at);
        mouse(el, "mouseup", at);
      }
      return { ok: true };
    }
    if (html) {
      if (html.over !== el) {
        if (html.over) dragEvent(html.over, "dragleave", at, html.data);
        dragEvent(el, "dragenter", at, html.data);
        html.over = el;
      }
      html.accepted = !dragEvent(el, "dragover", at, html.data);
      // Drop zone handlers can rewire the target: the drop waits for a fresh check, as the press does.
      if (expect && stillAt(at, expect, sig) !== el) {
        dragEvent(html.source, "dragend", at, html.data);
        throw new AgentError("the page changed under that point; take a screenshot to see it again.");
      }
      if (html.accepted) dragEvent(el, "drop", at, html.data);
      dragEvent(html.source, "dragend", at, html.data);
      return html.accepted ? { ok: true } : { ok: true, note: "Nothing at the end point took the drop." };
    }
    hoverTo(el, at, 1);
    if (expect && stillAt(at, expect, sig) !== el) {
      throw new AgentError("the page changed under that point; take a screenshot to see it again.");
    }
    mouse(el, "pointerup", at);
    mouse(el, "mouseup", at);
    return { ok: true };
  };

  const SCRIPT_CHARS = 20000;
  const scripts = new Map<string, { done: boolean; text: string }>();
  const thrown = (error: unknown): string => {
    try {
      return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    } catch {
      return "an error";
    }
  };
  const shown = (value: unknown): string => {
    if (value === undefined) return "undefined (use return to give back a value)";
    try {
      const json = JSON.stringify(value, (_key, item) =>
        item instanceof Element ? `<${item.tagName.toLowerCase()}>` : typeof item === "bigint" ? String(item) : item,
      );
      if (json !== undefined) return json;
    } catch {
    }
    try {
      return String(value);
    } catch {
      return "a value that can't be shown";
    }
  };
  /** `doc`: the document the user approved the script on (`status` gives it); any other refuses. */
  const evaluate = (id: string, doc: unknown, start: () => unknown): Record<string, unknown> => {
    if (typeof doc !== "string" || refOf(document.documentElement) !== doc) {
      return { ok: false, error: "the page changed while the user was asked, so the script did not run; take a snapshot." };
    }
    const oldest = scripts.keys().next().value;
    if (scripts.size >= 20 && oldest !== undefined) scripts.delete(oldest);
    const entry = { done: false, text: "" };
    scripts.set(String(id), entry);
    const finish = (text: string) => {
      entry.done = true;
      entry.text = text.length > SCRIPT_CHARS ? `${text.slice(0, SCRIPT_CHARS)}… (cut)` : text;
    };
    try {
      Promise.resolve(start()).then(
        (value) => finish(`Returned: ${shown(value)}`),
        (error) => finish(`Threw ${thrown(error)}`),
      );
    } catch (error) {
      finish(`Threw ${thrown(error)}`);
    }
    return { ok: true, pending: true };
  };
  const compileAndEvaluate = (id: string, doc: unknown, script: string): Record<string, unknown> => {
    let start: () => unknown;
    try {
      const AsyncFunction = Object.getPrototypeOf(async () => undefined).constructor as new (body: string) => () => unknown;
      start = new AsyncFunction(script);
    } catch (error) {
      start = () => Promise.reject(error);
    }
    return evaluate(id, doc, start);
  };
  const evaluated = (id: string): Record<string, unknown> => {
    const entry = scripts.get(id);
    if (!entry) return { ok: false, error: "the script's page went away before it finished; take a snapshot." };
    if (!entry.done) return { ok: true, pending: true };
    scripts.delete(id);
    return { ok: true, text: entry.text };
  };

  const followed = (el: Element, navigate: string, press: () => void): Record<string, unknown> => {
    const inner = lineage(el).slice(0, lineage(el).indexOf(linkOf(el) as Element)).some((node) => node.matches(INNER));
    if (!inner) return { ok: true, navigate };
    const after = linkAfter(el, press);
    return { ok: true, ...(after ? { navigate: after } : {}) };
  };

  const click = (ref: string, directLinks: boolean): Record<string, unknown> => {
    const el = target(ref);
    // As a real click: a disabled control takes none.
    if ((boxOf(el) ?? el.closest("button, input, select, textarea") ?? el).matches(":disabled")) {
      return { ok: false, error: `${ref} is disabled or read-only.` };
    }
    el.scrollIntoView({ block: "center", inline: "center" });
    const over = covering(el);
    if (over) {
      // No page words here: errors reach the model outside the untrusted-content fence.
      return { ok: false, error: `${ref} is covered by an overlay; snapshot to find its close button, or scroll first.` };
    }
    const navigate = linkOut(el, directLinks);
    const press = () => {
      mouse(el, "pointerover");
      mouse(el, "pointerdown");
      mouse(el, "mousedown");
      (el as HTMLElement).focus?.({ preventScroll: true });
      mouse(el, "pointerup");
      mouse(el, "mouseup");
      if (el instanceof HTMLElement) el.click();
      else mouse(el, "click");
    };
    if (navigate) return followed(el, navigate, press);
    press();
    return { ok: true };
  };

  const setValue = (el: HTMLInputElement | HTMLTextAreaElement, value: string) => {
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    // The prototype's setter, so frameworks that wrap the element's own setter see the change.
    Object.getOwnPropertyDescriptor(proto, "value")?.set?.call(el, value);
    el.dispatchEvent(new InputEvent("input", { bubbles: true, composed: true, inputType: "insertText", data: value }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };

  // Lexical and Slate apply only a beforeinput they cancel; execCommand fires one only in WebKit.
  const edit = (el: Element, inputType: string, data: string | null, command: () => boolean): boolean => {
    const selection = window.getSelection();
    const targetRanges = selection?.rangeCount ? [new StaticRange(selection.getRangeAt(0))] : [];
    if (!el.dispatchEvent(new InputEvent("beforeinput", { bubbles: true, cancelable: true, composed: true, inputType, data, targetRanges }))) return true;
    const drop = (event: Event) => event.stopImmediatePropagation();
    window.addEventListener("beforeinput", drop, true);
    try {
      return command();
    } finally {
      window.removeEventListener("beforeinput", drop, true);
    }
  };

  const key = (target: Element, name: string): boolean => {
    const codes: Record<string, string> = { " ": "Space", Space: "Space" };
    const keyName = name === "Space" ? " " : name;
    const keyCode = KEY_CODES[name] ?? 0;
    const init = { key: keyName, code: codes[name] ?? name, keyCode, which: keyCode, bubbles: true, cancelable: true, composed: true };
    const down = target.dispatchEvent(new KeyboardEvent("keydown", init));
    if (down && keyName === "Enter") target.dispatchEvent(new KeyboardEvent("keypress", { ...init, charCode: 13, keyCode: 13 }));
    target.dispatchEvent(new KeyboardEvent("keyup", init));
    return down;
  };

  // The agent works only in its own tab: a target or formtarget aimed at a new tab would be dropped
  // by the panel (tabs open only on a real click); the target is read after the event, so it is
  // repointed for the action and restored on a later timer.
  const inOwnTab = <T>(act: () => T): T => {
    const restore: Array<() => void> = [];
    const point = (el: unknown, name: string) => {
      if (!(el instanceof Element) || !el.hasAttribute(name)) return;
      const old = el.getAttribute(name) ?? "";
      el.setAttribute(name, "_self");
      restore.push(() => el.setAttribute(name, old));
    };
    const onSubmit = (event: Event) => {
      point((event as SubmitEvent).submitter, "formtarget");
      point(event.target, "target");
    };
    const onClick = (event: Event) => {
      const link = event.composedPath().find((node) => node instanceof Element && node.matches("a[href], area[href]"));
      point(link, "target");
    };
    window.addEventListener("submit", onSubmit, true);
    window.addEventListener("click", onClick, true);
    try {
      return act();
    } finally {
      window.removeEventListener("submit", onSubmit, true);
      window.removeEventListener("click", onClick, true);
      if (restore.length) setTimeout(() => restore.forEach((undo) => undo()));
    }
  };

  // Also on the target's root: submit and invalid do not leave a shadow root.
  const watch = (on: Node, act: () => void): Set<string> => {
    const seen = new Set<string>();
    const mark = (event: Event) => seen.add(event.type);
    const types = ["submit", "click", "invalid"];
    const at = [window, on.getRootNode()];
    at.forEach((where) => types.forEach((type) => where.addEventListener(type, mark, true)));
    try {
      act();
    } finally {
      at.forEach((where) => types.forEach((type) => where.removeEventListener(type, mark, true)));
    }
    return seen;
  };
  const sentOr = (seen: Set<string>, otherwise: Record<string, unknown>): Record<string, unknown> =>
    seen.has("submit")
      ? { ok: true, note: "Submitted the form." }
      : seen.has("invalid")
        ? { ok: false, error: "the form did not send: a field is empty or invalid; snapshot to see which." }
        : otherwise;

  const press = (name: string, on?: Element): Record<string, unknown> => {
    const held = focused();
    const active = on ?? (held && held !== document.body ? held : null);
    const target = active ?? document.body ?? document.documentElement;
    // WebKit acts on a synthetic keypress (implicit submit, a button's click), and so may the page's
    // own key handler: acting again would send the form or click the button twice.
    let proceed = false;
    const seen = watch(target, () => {
      proceed = key(target, name);
    });
    if (!proceed || seen.has("submit") || seen.has("click")) return sentOr(seen, { ok: true });
    if (name === "Escape") {
      // A synthetic Escape closes no <dialog>; as the browser does it, the page can still refuse.
      const modal = openDialog();
      let blocks = false;
      try {
        blocks = modal instanceof HTMLDialogElement && modal.matches(":modal");
      } catch {
        // Unknown selector.
      }
      if (blocks && modal instanceof HTMLDialogElement && modal.dispatchEvent(new Event("cancel", { cancelable: true }))) modal.close();
      return { ok: true };
    }
    const tag = target.tagName.toLowerCase();
    if (name === "Enter") {
      const field = target as HTMLInputElement;
      const inputType = tag === "input" ? (field.type || "text").toLowerCase() : "";
      // Only a text field sends its form on Enter, the case the panel gates as a submit.
      if (tag === "input" && field.form && !NOT_TEXT.has(inputType)) {
        // As a real Enter: a click on the button describe() gated, so the page's click handlers run too.
        const form = field.form;
        const button = defaultButton(form);
        if (button?.matches(":disabled")) {
          return { ok: false, error: "Enter did not send the form: its submit button is disabled; snapshot to see what it still needs." };
        }
        const fields = Array.from(form.elements).filter((node) => node instanceof HTMLInputElement && TEXT_INPUTS.has(node.type));
        if (!button && fields.length > 1) {
          return { ok: false, error: "Enter does not send a form with several fields and no submit button; click the control that sends it." };
        }
        const pressed = watch(form, () => (button ? button.click() : form.requestSubmit()));
        return sentOr(pressed, { ok: true, note: "Pressed the form's submit button." });
      }
      if (tag === "button" || tag === "a" || BUTTON_INPUTS.has(inputType)) (target as HTMLElement).click();
      // A synthetic Enter inserts no line break.
      else if (tag === "textarea") {
        const area = target as HTMLTextAreaElement;
        if (area.readOnly || area.matches(":disabled")) return { ok: false, error: "that key does nothing in this field; click or type instead." };
        const end = area.selectionEnd ?? area.value.length;
        const start = area.selectionStart ?? end;
        setValue(area, `${area.value.slice(0, start)}\n${area.value.slice(end)}`);
        area.setSelectionRange?.(start + 1, start + 1);
      } else if ((target as HTMLElement).isContentEditable) {
        edit(target, "insertParagraph", null, () => document.execCommand("insertParagraph") || document.execCommand("insertText", false, "\n"));
      }
    } else if (name === "Space" && (tag === "button" || (tag === "input" && ["checkbox", "radio"].includes((target as HTMLInputElement).type)))) {
      (target as HTMLElement).click();
    } else if ((name === "Backspace" || name === "Delete") && (tag === "input" || tag === "textarea")) {
      const field = target as HTMLInputElement;
      const end = field.selectionEnd ?? field.value.length;
      const start = field.selectionStart ?? end;
      // A selection goes either way; otherwise one character before (Backspace) or after (Delete).
      const [from, to] = start !== end ? [start, end] : name === "Backspace" ? [Math.max(0, start - 1), end] : [start, Math.min(field.value.length, end + 1)];
      setValue(field, field.value.slice(0, from) + field.value.slice(to));
      try {
        field.setSelectionRange?.(from, from);
      } catch {
        // Number and email fields have no caret to place; the character is gone all the same.
      }
    } else if ((name === "Backspace" || name === "Delete") && (target as HTMLElement).isContentEditable) {
      const backward = name === "Backspace";
      edit(target, backward ? "deleteContentBackward" : "deleteContentForward", null, () => document.execCommand(backward ? "delete" : "forwardDelete"));
    } else if (CARET_KEYS.has(name) && (tag === "input" || tag === "textarea")) {
      // A synthetic key doesn't move the caret, so move it as the key would on one line.
      const field = target as HTMLInputElement;
      const at = field.selectionStart ?? 0;
      const to = name === "Home" ? 0 : name === "End" ? field.value.length : Math.max(0, Math.min(field.value.length, at + (name === "ArrowLeft" ? -1 : 1)));
      try {
        field.setSelectionRange(to, to);
      } catch {
        return { ok: false, error: "that key does nothing in this field; click or type instead." };
      }
    } else if (active && (EDITABLE_TAGS.has(tag) || (target as HTMLElement).isContentEditable) && name !== "Escape" && name !== "Tab") {
      // Not a field key we can act out: say so rather than report a change that didn't happen.
      return { ok: false, error: "that key does nothing in this field; click or type instead." };
    } else if (name === "Tab") {
      const focusable = Array.from(
        document.querySelectorAll<HTMLElement>("a[href], button, input, select, textarea, [tabindex]:not([tabindex='-1'])"),
      ).filter((el) => !(el as HTMLButtonElement).disabled && el.getClientRects().length > 0);
      const next = focusable[(focusable.indexOf(target as HTMLElement) + 1) % Math.max(1, focusable.length)];
      next?.focus();
    } else if (!active) {
      const page = scroller();
      const step = window.innerHeight * 0.85;
      if (name === "PageDown" || name === "Space") page.scrollBy(0, step);
      else if (name === "PageUp") page.scrollBy(0, -step);
      else if (name === "Home") page.scrollTo(0, 0);
      else if (name === "End") page.scrollTo(0, page.scrollHeight);
      else if (name === "ArrowDown") page.scrollBy(0, 80);
      else if (name === "ArrowUp") page.scrollBy(0, -80);
    }
    return { ok: true };
  };

  const type = (ref: string, text: string): Record<string, unknown> => {
    const el = lookup(ref);
    el.scrollIntoView({ block: "center" });
    (el as HTMLElement).focus?.({ preventScroll: true });
    const tag = el.tagName.toLowerCase();
    const field = el as HTMLInputElement;
    if ((tag === "textarea" || tag === "input") && (field.matches(":disabled") || field.readOnly)) {
      return { ok: false, error: `${ref} is disabled or read-only.` };
    }
    const slider = tag === "input" && field.type.toLowerCase() === "range";
    if (slider && !Number.isFinite(Number.parseFloat(text))) return { ok: false, error: `${ref} takes a value like a number such as 42.` };
    if (slider || tag === "textarea" || (tag === "input" && TEXT_INPUTS.has(field.type.toLowerCase()))) {
      // A date or time field drops a value it can't parse: tried on a detached field of the same
      // type first, so a bad value never blanks the page's field or fires its change handlers.
      // A number field drops text too, which would read as "typed" with the field left empty.
      const format = DATE_FORMATS[field.type.toLowerCase()] ?? (field.type.toLowerCase() === "number" ? "a number such as 42" : "");
      if (format && text) {
        const probe = document.createElement("input");
        probe.type = field.type;
        probe.value = text;
        if (!probe.value) return { ok: false, error: `${ref} takes a value like ${format}.` };
      }
      setValue(field, text);
    } else if ((el as HTMLElement).isContentEditable) {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(el);
      selection?.removeAllRanges();
      selection?.addRange(range);
      document.dispatchEvent(new Event("selectionchange"));
      const insert = () => {
        // Draft.js takes text from textInput, and WebKit inserts it itself.
        const textInput = document.createEvent("TextEvent");
        textInput.initTextEvent("textInput", true, true, window, text);
        let inserted = false;
        const mark = () => (inserted = true);
        window.addEventListener("input", mark, true);
        try {
          inserted = !el.dispatchEvent(textInput) || inserted;
        } finally {
          window.removeEventListener("input", mark, true);
        }
        return inserted || document.execCommand("insertText", false, text);
      };
      if (!edit(el, "insertText", text, insert)) {
        el.textContent = text;
        el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: text }));
      }
    } else {
      return { ok: false, error: `${ref} is not a text field.` };
    }
    return { ok: true };
  };

  const optionsLike = (select: HTMLSelectElement, value: string): HTMLOptionElement[] => {
    const wanted = clean(value, Infinity).toLowerCase();
    // An empty value would match the first option by inclusion.
    if (!wanted) return [];
    const options = Array.from(select.options).filter((option) => !option.disabled);
    const text = (option: HTMLOptionElement) => clean(option.text, Infinity).toLowerCase();
    const exact = options.find((option) => text(option) === wanted || option.value.toLowerCase() === wanted);
    if (exact) return [exact];
    // From the start of a word, so "US" is not Australia; Chinese, Japanese and Thai have no such starts.
    const spaced = !/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u.test(wanted);
    const like = options.filter((option) => {
      const words = text(option);
      for (let at = words.indexOf(wanted); at >= 0; at = words.indexOf(wanted, at + 1)) {
        if (!spaced || !/[\p{L}\p{N}]$/u.test(words.slice(0, at))) return true;
      }
      return false;
    });
    const first = like.filter((option) => text(option).startsWith(wanted));
    return first.length === 1 ? first : like;
  };
  const findOption = (select: HTMLSelectElement, value: string): HTMLOptionElement | undefined => {
    const like = optionsLike(select, value);
    return like.length === 1 ? like[0] : undefined;
  };

  const choose = (ref: string, value: string): Record<string, unknown> => {
    const el = target(ref);
    if (el instanceof HTMLSelectElement) {
      // :disabled, not .disabled: a disabled fieldset disables what is inside it.
      if (el.matches(":disabled")) return { ok: false, error: `${ref} is disabled or read-only.` };
      const option = findOption(el, value);
      if (!option && optionsLike(el, value).length > 1) {
        return { ok: false, error: `${ref} has several options like that; snapshot it and give one option's whole text.` };
      }
      if (!option && Array.from(el.options).some((o) => o.disabled && clean(o.text, Infinity).toLowerCase() === clean(value, Infinity).toLowerCase())) {
        return { ok: false, error: `${ref} has that option, but it can't be chosen now.` };
      }
      if (!option) return { ok: false, error: `${ref} has no such option; snapshot it to see its options.` };
      // Not el.value: a list of several choices keeps the ones already made.
      option.selected = true;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
      return { ok: true, note: `Selected ${quoted(clean(option.text, 60))}.` };
    }
    const role = roleOf(el);
    const field = boxOf(el) ?? el;
    if (role === "checkbox" || role === "radio" || role === "switch") {
      const wanted = clean(value, Infinity).toLowerCase();
      const onWords = ["true", "on", "yes", "checked", "1", "check"];
      const offWords = ["false", "off", "no", "unchecked", "0", "uncheck"];
      let on = onWords.includes(wanted);
      // State commands keep their meaning even when a label or HTML value says "No".
      if (!on && !offWords.includes(wanted)) {
        const label = nameOf(el, Infinity);
        on = Boolean(wanted) && (
          wanted === label.toLowerCase() || wanted === clean(label).toLowerCase() ||
          (field instanceof HTMLInputElement && wanted === clean(field.value, Infinity).toLowerCase())
        );
        if (!on) {
          return { ok: false, error: `${ref} is a ${role}; value must be "true", "false" or its own label. Pick the ref of the option to choose.` };
        }
      }
      const current = toggle(field) ? (field as HTMLInputElement).checked : el.getAttribute("aria-checked") === "true";
      if (current && !on && role === "radio") {
        return { ok: false, error: `${ref} is a radio button; select another option in its group instead.` };
      }
      if (current !== on) return click(ref, false);
      return { ok: true, note: `Already ${on ? "checked" : "unchecked"}.` };
    }
    return { ok: false, error: `${ref} is not a dropdown or checkbox; click it, then click the option.` };
  };

  /** `within`: the model gave a direction with the ref, so the panel around it moves once it is on screen. */
  const scrollPage = (direction: string, ref: string | undefined, within: boolean): Record<string, unknown> => {
    const el = ref ? lookup(ref) : null;
    const panel = el && within && onScreen(el.getBoundingClientRect()) && !clipped(el, el.getBoundingClientRect()) ? panelAround(el) : null;
    if (el && !panel) {
      el.scrollIntoView({ block: "center" });
      return { ok: true };
    }
    const sign = direction === "up" ? -1 : 1;
    const target = panel ?? scrolled();
    const before = target.scrollTop;
    let step = Math.max(200, target.clientHeight * 0.85);
    const next = leftOff?.deref();
    if (sign > 0 && next?.isConnected && !panel) {
      const top = next.getBoundingClientRect().top - (target === scroller() ? 0 : target.getBoundingClientRect().top);
      if (top > 40 && top < step) step = top - 8;
    }
    leftOff = null;
    target.scrollBy(0, sign * step);
    if (target.scrollTop === before && sign > 0 && next?.isConnected) {
      resume = new WeakRef(next);
      return { ok: true };
    }
    if (target.scrollTop === before) return { ok: true, note: `Already at the ${direction === "up" ? "top" : "bottom"}.` };
    return { ok: true };
  };

  // The framed page's sandbox shows no dialogs: alert() is dropped and confirm() is always no, without a word. The
  // model is told, since "ok" there reads as done. Native views show the user the real dialog, so they are left alone.
  const answering = (command: Record<string, unknown>, act: () => Record<string, unknown>): Record<string, unknown> => {
    if (command.framed !== true) return act();
    const own = { alert: window.alert, confirm: window.confirm };
    const said: string[] = [];
    const asked: string[] = [];
    window.alert = (message?: unknown) => void said.push(clean(String(message ?? ""), 200));
    window.confirm = (message?: string) => {
      asked.push(clean(String(message ?? ""), 200));
      return false;
    };
    try {
      const answer = act();
      const notes = [
        asked.length > 0 ? "" : answer.note,
        ...said.slice(0, 3).map((words) => `The page said: ${quoted(words)}.`),
        ...asked.slice(0, 3).map((words) => `The page asked to confirm ${quoted(words)}. This panel can't, so it took that as no: ask the user to do this step in their own browser.`),
      ].filter(Boolean);
      return { ...answer, ...(notes.length > 0 ? { note: notes.join(" ") } : {}) };
    } finally {
      window.alert = own.alert;
      window.confirm = own.confirm;
    }
  };

  const dispatch = (command: Record<string, unknown>): Record<string, unknown> => {
    // Each page numbers its refs from where the panel says, so a ref kept from the last page
    // misses rather than landing on whatever has that number here.
    if (nextRef === 1 && typeof command.base === "number" && Number.isSafeInteger(command.base) && command.base > 0) {
      nextRef = command.base;
      if (typeof command.span === "number" && Number.isSafeInteger(command.span) && command.span > 0) {
        lastRef = command.base + command.span - 1;
      }
    }
    try {
      const ref = typeof command.ref === "string" ? command.ref : "";
      switch (command.op) {
        case "status": {
          // Fetch/XHR the proxied shell counts as open since `since` (routes/browser_network.py).
          const pending = host[Symbol.for("unsloth.browser.pending")];
          const since = typeof command.since === "number" ? command.since : Number.POSITIVE_INFINITY;
          return {
            ok: true,
            quietMs: Math.round(performance.now() - lastMutation),
            // Absent where nothing counts them (native views), so a wait can't take that for "none open".
            ...(typeof pending === "function" ? { requests: Number(pending(since)) || 0 } : {}),
            title: document.title,
            ...view(),
          };
        }
        case "snapshot":
          return snapshot(command.fullPage === true, ref || undefined);
        case "find":
          return find(String(command.query ?? ""));
        case "describe":
          return describe(ref, command.value, pointIn(command));
        case "click": {
          const at = pointIn(command);
          return answering(command, () =>
            inOwnTab(() =>
              at ? clickAt(at, command.directLinks === true, command.expect, command.sig) : click(ref, command.directLinks === true),
            ),
          );
        }
        case "locate":
          return locate(ref, command.scroll === true);
        case "pointer": {
          const at = pointIn(command);
          return at ? inOwnTab(() => pointer(command.phase, at, command.expect, command.sig)) : { ok: false, error: "unknown command" };
        }
        case "evaluate":
          return compileAndEvaluate(String(command.id ?? ""), command.doc, String(command.script ?? ""));
        case "evaluated":
          return evaluated(String(command.id ?? ""));
        case "focus":
          (lookup(ref) as HTMLElement).focus?.({ preventScroll: true });
          return { ok: true };
        case "type":
          return inOwnTab(() => type(ref, String(command.text ?? "")));
        case "select":
          return inOwnTab(() => choose(ref, String(command.value ?? "")));
        case "scroll":
          return scrollPage(String(command.direction ?? "down"), ref || undefined, command.within === true);
        case "press":
          return answering(command, () => inOwnTab(() => press(String(command.key ?? ""), ref ? lookup(ref) : undefined)));
        case "mask":
          return mask(command.on === true);
        default:
          return { ok: false, error: "unknown command" };
      }
    } catch (error) {
      // Only the agent's own words: a page script can throw anything, and errors reach the model unfenced.
      if (error instanceof AgentError) return { ok: false, error: clean(error.message, 300) };
      return { ok: false, error: "the page's own script failed during that action; take a fresh snapshot." };
    }
  };

  const run = (command: Record<string, unknown>): Record<string, unknown> => {
    cursor.configure(command);
    let aim: Point | null = null;
    try {
      aim = cursor.on ? aimAt(command) : null;
    } catch {
      // Only a picture: the action still runs.
    }
    const answer = dispatch(command);
    if (aim && answer.ok === true) {
      try {
        const move = command.op === "pointer" && command.phase === "move";
        cursor.show(aim, command.op !== "pointer" || command.phase === "down", move ? 40 : 180);
      } catch {
        // Only a picture: the action already happened.
      }
    }
    return answer;
  };

  // For native views, which look it up on every call. A page that defines KEY first still wins
  // there: the agent shares the page's world, so its answers are untrusted.
  function view() {
    return {
      width: window.innerWidth,
      height: window.innerHeight,
      scrollX: Math.round(window.scrollX),
      scrollY: Math.round(window.scrollY),
      scrolls: scrollCount,
      doc: refOf(document.documentElement),
    };
  }
  const owns = (doc: unknown): boolean => typeof doc === "string" && refOf(document.documentElement) === doc;
  const agent: PageAgent = { run, evaluate, owns };
  if (!Object.prototype.hasOwnProperty.call(host, KEY)) Object.defineProperty(host, KEY, { value: agent, enumerable: false });
  return agent;
}

export function pageAgentSource(): string {
  return `(${installPageAgent.toString()})();`;
}
