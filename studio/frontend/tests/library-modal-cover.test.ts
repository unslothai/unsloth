// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Opening a menu over a Library of 2,000 pictures restyled all 24,000 elements, twice. */

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const CSS = readSrc("index.css");
const ROOT = readSrc("app/routes/__root.tsx");
const LIBRARY = new URL("../src/features/library/", import.meta.url);
const PAGES = readdirSync(LIBRARY, { recursive: true, encoding: "utf8" })
  .filter((name) => name.endsWith(".tsx"))
  .map((name) => name.replaceAll("\\", "/"));

function rule(selector: string): string {
  const at = CSS.indexOf(`${selector} {`);
  assert.ok(at >= 0, `missing rule ${selector}`);
  return CSS.slice(at, CSS.indexOf("}", at) + 1);
}

const coverZ = Number(/z-index: (\d+);/.exec(rule(".modal-lock-cover"))?.[1]);

test("the Library's cards do not inherit a modal layer's body pointer-events lock", () => {
  assert.match(rule(":where(.modal-lock-apart)"), /pointer-events: auto;/);
});

test("both Library layouts opt out of the lock, and no page without a cover does", () => {
  const mains = PAGES.flatMap((name) =>
    (readSrc(`features/library/${name}`).match(/<main\b[^>]*className="[^"]*"/g) ?? []).map((tag) => [name, tag]),
  );
  assert.deepEqual(mains.map(([name]) => name).sort(), ["chats/chats-library.tsx", "library-page.tsx"]);
  for (const [name, tag] of mains) assert.match(tag, /className="modal-lock-apart /, name);
  assert.match(ROOT, /const isLibraryRoute = pathname === "\/library";/);
});

test("the cover is inert until a menu or dialog locks the page", () => {
  const cover = rule(".modal-lock-cover");
  for (const declaration of ["position: fixed;", "inset: 0;", "pointer-events: none;", "user-select: none;"]) {
    assert.ok(cover.includes(declaration), `cover lost ${declaration}`);
  }
  assert.doesNotMatch(cover, /background|backdrop-filter|box-shadow|opacity|transform|will-change/);
  assert.match(
    rule("[data-modal-lock-region] .modal-lock-cover,\n\t.modal-lock-cover[data-modal-lock-region]"),
    /pointer-events: auto;/,
  );
});

test("the cover sits beside the scroller, so the wheel does not scroll the page under a menu", () => {
  const at = ROOT.search(/\{isLibraryRoute && \(\s*<div\s+aria-hidden="true"\s+className="modal-lock-cover"/);
  assert.ok(at > ROOT.indexOf("</SidebarInset>") && at < ROOT.indexOf("</SidebarProvider>"));
  assert.equal(ROOT.split("modal-lock-cover").length - 1, 1);
  assert.match(ROOT.slice(at, at + 400), /onPointerDown=\{\(\) => getSelection\(\)\?\.removeAllRanges\(\)\}/);
});

test("the cover is above everything in the Library and below the bars that stay live", () => {
  // The phone bar and the macOS drag strip stay usable under a menu, as before.
  const live = [...readSrc("components/navbar.tsx").matchAll(/modal-pe-live[^"]*\bz-\[?(\d+)/g)].map((m) => Number(m[1]));
  assert.ok(live.length >= 3 && Math.min(...live) > coverZ, `${live} against ${coverZ}`);
  for (const name of PAGES) {
    for (const [classes, z] of readSrc(`features/library/${name}`).matchAll(/"[^"\n]*(?<![\w-])z-\[?(\d+)[^"\n]*"/g)) {
      assert.ok(Number(z) < coverZ || classes.includes("pointer-events-none"), `${name}: ${classes}`);
    }
  }
});
