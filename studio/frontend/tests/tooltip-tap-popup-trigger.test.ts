// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { actsOnClick, opensPopup } from "../src/components/ui/touch-click.ts";

const el = (attrs: Record<string, string>) => ({
  getAttribute: (name: string) => attrs[name] ?? null,
});

test("popover and menu triggers open a popup", () => {
  assert.equal(opensPopup(el({ "aria-haspopup": "dialog" })), true);
  assert.equal(opensPopup(el({ "aria-haspopup": "menu" })), true);
  assert.equal(opensPopup(el({ "aria-haspopup": "true" })), true);
});

test("plain buttons still get the tap-pinned tooltip", () => {
  assert.equal(opensPopup(el({})), false);
  assert.equal(opensPopup(el({ "aria-haspopup": "false" })), false);
  assert.equal(opensPopup(null), false);
});

// 18298: preventDefault cancels the popover open.
test("the tap pin skips popup triggers before preventDefault", () => {
  const src = readFileSync(
    new URL("../src/components/ui/tooltip.tsx", import.meta.url),
    "utf8",
  );
  const guard = src.indexOf("opensPopup(e.currentTarget)");
  const prevent = src.indexOf("e.preventDefault();", guard);
  assert.ok(guard > 0 && prevent > guard);
});

type More = {
  type?: string;
  form?: unknown;
  href?: string;
  closest?: string;
  control?: Element;
  inside?: boolean;
};
const tag = (tagName: string, more: More = {}) => ({
  tagName,
  type: more.type,
  form: more.form,
  control: more.control,
  contains: () => Boolean(more.inside),
  closest: () => (more.closest ? ({ matches: () => more.closest === "menuitem" } as unknown as Element) : null),
  getAttribute: (name: string) => (name === "href" ? (more.href ?? null) : null),
});
const control = {} as Element;

// 29491: a tap on Generate only showed its tooltip, the form was never sent.
test("a tap goes through where the browser acts on the click", () => {
  const form = {};
  assert.equal(actsOnClick(tag("BUTTON", { type: "submit", form })), true);
  assert.equal(actsOnClick(tag("BUTTON", { type: "reset", form })), true);
  assert.equal(actsOnClick(tag("A", { href: "https://huggingface.co" })), true);
  assert.equal(actsOnClick(tag("LABEL", { control, inside: true })), true);
  assert.equal(actsOnClick(tag("INPUT", { type: "checkbox" })), true);
});

test("buttons with only a click handler keep the tap-pinned tooltip", () => {
  assert.equal(actsOnClick(tag("BUTTON", { type: "button", form: {} })), false);
  assert.equal(actsOnClick(tag("BUTTON", { type: "submit", form: null })), false);
  assert.equal(actsOnClick(tag("A")), false);
  assert.equal(actsOnClick(tag("SPAN")), false);
  assert.equal(actsOnClick(null), false);
});

test("a tap chooses a menu item", () => {
  assert.equal(actsOnClick(tag("SPAN", { closest: "menuitem" })), true);
  assert.equal(actsOnClick(tag("BUTTON", { type: "button", closest: "button" })), false);
});

test("a label beside its control keeps its help tooltip", () => {
  assert.equal(actsOnClick(tag("LABEL", { control })), false);
  assert.equal(actsOnClick(tag("LABEL")), false);
});

test("the tap pin skips those before preventDefault", () => {
  const src = readFileSync(
    new URL("../src/components/ui/tooltip.tsx", import.meta.url),
    "utf8",
  );
  const guard = src.indexOf("actsOnClick(e.currentTarget)");
  const prevent = src.indexOf("e.preventDefault();", guard);
  assert.ok(guard > 0 && prevent > guard);
});
