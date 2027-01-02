// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Body style selectors made WebKit walk the whole thread, so rules key on mirrored attributes.

import assert from "node:assert/strict";
import test from "node:test";

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { readSrc } from "./helpers/kit.ts";

type Init = { childList?: boolean; attributes?: boolean; subtree?: boolean; attributeFilter?: string[] };

class FakeElement {
  attrs = new Map<string, string>();
  children: FakeElement[] = [];
  parentElement: FakeElement | null = null;
  style = { pointerEvents: "" };
  name: string;
  constructor(name: string, className = "", role?: string) {
    this.name = name;
    if (className) this.attrs.set("class", className);
    if (role) this.attrs.set("role", role).set("data-state", "open");
  }
  append(...kids: FakeElement[]): this {
    for (const kid of kids) {
      kid.parentElement = this;
      this.children.push(kid);
    }
    return this;
  }
  remove(): void {
    const siblings = this.parentElement?.children ?? [];
    siblings.splice(siblings.indexOf(this), 1);
    this.parentElement = null;
  }
  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }
  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }
  removeAttribute(name: string): void {
    this.attrs.delete(name);
  }
  hasAttribute(name: string): boolean {
    return this.attrs.has(name);
  }
  descendants(): FakeElement[] {
    return this.children.flatMap((kid) => [kid, ...kid.descendants()]);
  }
  contains(other: FakeElement): boolean {
    return other === this || this.descendants().includes(other);
  }
  getElementsByClassName(name: string): FakeElement[] {
    return this.descendants().filter((el) => (el.getAttribute("class") ?? "").split(" ").includes(name));
  }
  querySelectorAll(selector: string): FakeElement[] {
    assert.match(selector, /\[role="dialog"\]/);
    return this.descendants().filter(
      (el) =>
        ["dialog", "alertdialog", "menu", "listbox"].includes(el.getAttribute("role") ?? "") &&
        (!selector.endsWith("[data-state]") || el.hasAttribute("data-state")),
    );
  }
  querySelector(selector: string): FakeElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

const observers: { cb: (records: unknown[]) => void; targets: [FakeElement, Init][] }[] = [];
class FakeMutationObserver {
  entry: (typeof observers)[number];
  constructor(cb: (records: unknown[]) => void) {
    this.entry = { cb, targets: [] };
    observers.push(this.entry);
  }
  observe(target: FakeElement, init: Init) {
    this.entry.targets.push([target, init]);
  }
  disconnect() {
    this.entry.targets = [];
  }
}

function deliverStyle(target: FakeElement): void {
  for (const o of observers) {
    const hit = o.targets.some(
      ([t, init]) =>
        init.attributeFilter?.includes("style") && (t === target || (init.subtree && t.contains(target))),
    );
    if (hit) o.cb([{ type: "attributes", attributeName: "style", target }]);
  }
}

function deliverChildList(target: FakeElement): void {
  for (const o of observers) {
    if (o.targets.some(([t, init]) => t === target && init.childList)) {
      o.cb([{ type: "childList", target }]);
    }
  }
}

// body>[root>[sidebar>[row>action], shell>[header>toolbar, main>[threadRoot>viewport>msgs]]], portal]
const body = new FakeElement("body");
const root = new FakeElement("root");
const sidebar = new FakeElement("sidebar");
const rowAction = new FakeElement("rowAction", "sidebar-row-action");
const shell = new FakeElement("shell", "pointer-events-auto");
const header = new FakeElement("header");
const toolbar = new FakeElement("toolbar", "pointer-events-auto");
const main = new FakeElement("main");
const threadRoot = new FakeElement("threadRoot", "aui-root aui-thread-root relative");
const viewport = new FakeElement("viewport", "aui-thread-viewport");
const messages = Array.from({ length: 50 }, (_, i) => new FakeElement(`msg${i}`, "pointer-events-auto"));
const menuPortal = new FakeElement("menuPortal");
const nonModalMenu = new FakeElement("nonModalMenu", "", "menu");
body.append(
  root.append(
    sidebar.append(new FakeElement("row").append(rowAction)),
    shell.append(header.append(toolbar), main.append(threadRoot.append(viewport.append(...messages)))),
  ),
  menuPortal.append(nonModalMenu),
);

Object.assign(globalThis, { MutationObserver: FakeMutationObserver });
const doc = { body } as unknown as Document;
const lock = await import("../src/lib/modal-pointer-lock.ts");
const ATTRS = [
  lock.MODAL_LOCK_THREAD_ATTR,
  lock.MODAL_LOCK_PATH_ATTR,
  lock.MODAL_LOCK_REGION_ATTR,
  lock.MODAL_LOCK_LOWER_ATTR,
];

function marked(): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const el of body.descendants()) {
    for (const attr of ATTRS) if (el.hasAttribute(attr)) (out[attr] ??= []).push(el.name);
  }
  return out;
}

function coveredOnce(el: FakeElement): boolean {
  let regions = 0;
  for (let node: FakeElement | null = el; node && node !== body; node = node.parentElement) {
    if (node.hasAttribute(lock.MODAL_LOCK_REGION_ATTR)) regions += 1;
    if (node.hasAttribute(lock.MODAL_LOCK_THREAD_ATTR)) return regions === 0;
  }
  return regions === 1 || (regions === 0 && el.hasAttribute(lock.MODAL_LOCK_PATH_ATTR));
}

const stop = lock.watchModalPointerLock(doc);

test("no modal rule keys on an inline style, and lock attributes above a thread are subject-only", () => {
  const css = readSrc("index.css");
  // Any [style*=...] selector makes WebKit walk the subtree on each ancestor inline style flip.
  assert.doesNotMatch(css, /\[style[*^$~|]?=/);
  for (const attr of ["data-modal-lock-thread", "data-modal-lock-path"]) {
    let uses = 0;
    for (let at = css.indexOf(`[${attr}]`); at >= 0; at = css.indexOf(`[${attr}]`, at + 1)) {
      uses += 1;
      // A combinator at paren depth 0 would make the attribute an ancestor.
      let depth = 0;
      for (let i = at + attr.length + 2; i < css.length; i++) {
        const ch = css[i];
        if (ch === "(") depth += 1;
        else if (ch === ")") depth -= 1;
        if (depth < 0) depth = 0; // closed the :is() this attribute sits in
        if (depth > 0) continue;
        if (ch === "," || ch === "{") break;
        assert.ok(!/[\s>+~]/.test(ch) || /^\s*[,{]/.test(css.slice(i)), `${attr} used as an ancestor near ${css.slice(at, at + 80)}`);
      }
    }
    assert.ok(uses > 0, attr);
  }
  assert.match(readSrc("main.tsx"), /watchModalPointerLock\(document\);/);
});

test("no stylesheet keys a descendant rule on an attribute a modal toggles above the chat", () => {
  // Keyed before a combinator, these toggled attributes make WebKit re-match the chat.
  const root = fileURLToPath(new URL("../src/", import.meta.url));
  const sheets = readdirSync(root, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".css"));
  assert.ok(sheets.length > 1, "stylesheets found");
  const toggled = ["data-scroll-locked", "aria-hidden", "data-aria-hidden"];
  const offenders: string[] = [];
  for (const file of sheets) {
    const css = readFileSync(join(root, file), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    for (const block of css.split("}")) {
      const prelude = block.slice(0, block.lastIndexOf("{") >= 0 ? block.lastIndexOf("{") : 0);
      for (const selector of splitTopLevel(prelude)) {
        for (const attr of toggled) {
          const re = new RegExp(`\\[${attr}(?:[\\]=~|^$*]|\\])`, "g");
          for (let m = re.exec(selector); m; m = re.exec(selector)) {
            if (combinatorAfter(selector, m.index)) offenders.push(`${file}: ${selector.trim()}`);
          }
        }
      }
    }
  }
  assert.deepEqual(offenders, []);
});

function splitTopLevel(prelude: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < prelude.length; i++) {
    const ch = prelude[i];
    if (ch === "(" || ch === "[") depth += 1;
    else if (ch === ")" || ch === "]") depth -= 1;
    else if (ch === "," && depth === 0) {
      out.push(prelude.slice(start, i));
      start = i + 1;
    }
  }
  out.push(prelude.slice(start));
  return out.map((s) => s.trim()).filter((s) => s && !s.startsWith("@"));
}

function combinatorAfter(selector: string, at: number): boolean {
  let depth = 0;
  let i = selector.indexOf("]", at) + 1;
  for (; i < selector.length; i++) {
    const ch = selector[i];
    if (ch === "(" || ch === "[") depth += 1;
    else if (ch === ")" || ch === "]") {
      depth -= 1;
      if (depth < 0) return false; // Inside :is() / :not(), the attribute's own compound decides.
    } else if (depth === 0 && /[\s>+~]/.test(ch)) return /\S/.test(selector.slice(i));
  }
  return false;
}

test("nothing is marked until the body lock goes up", () => {
  assert.deepEqual(marked(), {});
});

test("the lock splits the page into regions around the thread and marks no message", () => {
  body.style.pointerEvents = "none";
  deliverStyle(body);
  assert.deepEqual(marked()[lock.MODAL_LOCK_THREAD_ATTR], ["threadRoot"]);
  assert.deepEqual(marked()[lock.MODAL_LOCK_PATH_ATTR]?.sort(), ["main", "root", "shell"]);
  assert.deepEqual(marked()[lock.MODAL_LOCK_REGION_ATTR]?.sort(), ["header", "menuPortal", "sidebar"]);
  for (const el of body.descendants()) {
    if (threadRoot.contains(el) && el !== threadRoot) {
      assert.equal(ATTRS.some((attr) => el.hasAttribute(attr)), false, `${el.name} inside the thread was marked`);
    } else {
      assert.ok(coveredOnce(el), `${el.name} is not covered by exactly one lock rule scope`);
    }
  }
});

test("a child mounted next to the thread while locked joins a region", () => {
  const banner = new FakeElement("banner", "pointer-events-auto");
  main.append(banner);
  deliverChildList(main);
  assert.ok(banner.hasAttribute(lock.MODAL_LOCK_REGION_ATTR));
  const late = new FakeElement("late", "pointer-events-auto");
  header.append(late);
  assert.ok(coveredOnce(late));
});

test("a stacked modal layer marks the layer under it as lower, and lifts it again", () => {
  const dialog = new FakeElement("dialog", "", "dialog");
  const dialogPortal = new FakeElement("dialogPortal").append(dialog);
  body.append(dialogPortal);
  deliverChildList(body);
  assert.ok(dialogPortal.hasAttribute(lock.MODAL_LOCK_REGION_ATTR));
  dialog.style.pointerEvents = "none";
  deliverStyle(dialog);
  assert.ok(dialog.hasAttribute(lock.MODAL_LOCK_LOWER_ATTR));
  dialog.style.pointerEvents = "auto";
  deliverStyle(dialog);
  assert.equal(dialog.hasAttribute(lock.MODAL_LOCK_LOWER_ATTR), false);
  toolbar.style.pointerEvents = "none";
  deliverStyle(toolbar);
  assert.equal(toolbar.hasAttribute(lock.MODAL_LOCK_LOWER_ATTR), false);
  toolbar.style.pointerEvents = "";
});

test("unlocking clears every mark and stops watching the page", () => {
  body.style.pointerEvents = "";
  deliverStyle(body);
  assert.deepEqual(marked(), {});
  const active = observers.filter((o) => o.targets.length > 0);
  assert.equal(active.length, 1, "only the body style observer stays connected");
  assert.deepEqual(active[0].targets.map(([t]) => t.name), ["body"]);
});

test("a layer already lower when the lock goes up is marked at once", () => {
  nonModalMenu.style.pointerEvents = "none";
  body.style.pointerEvents = "none";
  deliverStyle(body);
  assert.ok(nonModalMenu.hasAttribute(lock.MODAL_LOCK_LOWER_ATTR));
  body.style.pointerEvents = "";
  deliverStyle(body);
  assert.deepEqual(marked(), {});
  nonModalMenu.style.pointerEvents = "";
});

test("a dialog and its menu that leave together take the lock with them", () => {
  for (const portal of body.children.slice(1)) portal.remove();
  const browser = new FakeElement("browser", "", "dialog");
  browser.removeAttribute("data-state");
  const dialog = new FakeElement("dialog", "", "dialog");
  const menu = new FakeElement("menu", "", "menu");
  body.append(browser, dialog, menu);
  body.style.pointerEvents = "none";
  deliverStyle(body);
  menu.remove();
  deliverChildList(body);
  assert.equal(body.style.pointerEvents, "none", "the dialog is still open");
  dialog.remove();
  deliverChildList(body);
  assert.equal(body.style.pointerEvents, "");
  assert.deepEqual(marked(), {});
  // Radix can put the old lock back after the last layer is gone.
  body.style.pointerEvents = "none";
  deliverStyle(body);
  assert.equal(body.style.pointerEvents, "");
});

test("a second watcher on the same document is a no-op", () => {
  const before = observers.length;
  const again = lock.watchModalPointerLock(doc);
  assert.equal(observers.length, before);
  again();
  stop();
  assert.equal(observers.filter((o) => o.targets.length > 0).length, 0);
});
