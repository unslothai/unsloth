// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Studio's script in a live page, run as the text a page gets. Its layout work is checked in a browser. */

import assert from "node:assert/strict";
import { test } from "node:test";

import { pageScript } from "../src/features/chat/live/page-script.ts";
import { pageWindow } from "./helpers/live-page-window.ts";

function open(data: Record<string, string> = {}, options?: Parameters<typeof pageWindow>[0]) {
  const page = pageWindow(options);
  page.run(pageScript({ data, close: "Close", network: false }));
  return page;
}

test("a page finds its saved progress and reports what changes, all of it, once", () => {
  const page = open({ best: "7" });
  assert.equal(page.run("localStorage.getItem('best') + localStorage.best + localStorage.length"), "771");
  assert.equal(page.run("localStorage.nope ?? localStorage.getItem('nope')"), null);
  page.run("localStorage.best = 8; localStorage.setItem('level', 2); sessionStorage.setItem('tab', 'x')");
  assert.deepEqual(page.events("storage"), []);
  page.tick(250);
  assert.deepEqual(
    page.events("storage").map(({ data }) => data),
    [{ best: "8", level: "2" }],
  );
  assert.equal(page.run("Object.keys(localStorage).join() + ('level' in localStorage)"), "best,leveltrue");
  // Nothing new to save.
  page.run("localStorage.best = 8; localStorage.removeItem('nope')");
  page.tick(1000);
  assert.equal(page.events("storage").length, 1);
  page.run("delete localStorage.level; localStorage.clear()");
  page.tick(250);
  assert.deepEqual(page.events("storage").at(-1)?.data, {});
});

test("progress is there after a page reloads itself, also what wasn't sent yet", () => {
  const before = open({ best: "7" });
  before.run("localStorage.best = 9; sessionStorage.round = 2; name = 'Ada'");
  const after = open({ best: "7" }, { name: before.windowName });
  assert.equal(after.run("localStorage.best + sessionStorage.round"), "92");
  // "var name" in a page is the window's name, which holds the progress.
  assert.equal(after.run("name"), "");
  after.tick(250);
  assert.deepEqual(after.events("storage").at(-1)?.data, { best: "9" });
});

test("a change over 20 KB fails as in a full localStorage and leaves the rest", () => {
  const page = open({ best: "7" });
  const attempt = (text: string) => page.run(`try { localStorage.big = ${text}; "" } catch (error) { error.name }`);
  // {"best":"7","big":"..."} with 20,480 bytes.
  assert.equal(attempt("'x'.repeat(20459)"), "");
  assert.equal(attempt("'x'.repeat(20460)"), "QuotaExceededError");
  assert.equal(page.run("localStorage.big.length"), 20459);
  // Bytes, not characters.
  assert.equal(attempt("'ä'.repeat(10230)"), "QuotaExceededError");
  assert.equal(page.run("sessionStorage.big = 'x'.repeat(99999); sessionStorage.big.length"), 99999);
});

test("the keyboard stays in the chat until the reader is in the page", () => {
  const page = open();
  page.run("var box = new HTMLElement(); box.focus()");
  assert.equal(page.run("box.focused"), 0);
  // A swipe isn't a tap, and a script can't click for the reader.
  assert.equal(page.emit("pointerdown", { pointerType: "touch" }), true);
  page.emit("click", { isTrusted: false });
  page.run("box.focus()");
  assert.equal(page.run("box.focused"), 0);
  page.emit("click");
  page.run("box.focus()");
  assert.equal(page.run("box.focused"), 1);
  page.blur();
  page.run("box.focus()");
  assert.equal(page.run("box.focused"), 1);
  // The mouse button goes down before the page can take the click for itself.
  assert.equal(page.emit("pointerdown", { pointerType: "mouse" }), false);
  page.run("box.focus()");
  assert.equal(page.run("box.focused"), 2);
});

test("the wheel reaches the page only while the reader is in it", () => {
  const page = open();
  assert.equal(page.emit("wheel"), true);
  page.emit("focus");
  assert.equal(page.emit("wheel"), false);
  page.blur();
  assert.equal(page.emit("wheel"), true);
});

test("animation frames wait while the page is hidden, and go on where they were", () => {
  const page = open();
  page.run("var drawn = 0; (function draw() { drawn += 1; requestAnimationFrame(draw); })()");
  page.paint();
  page.paint();
  assert.equal(page.run("drawn"), 3);
  page.command({ animation: "off" });
  page.paint();
  page.paint();
  assert.equal(page.run("drawn"), 3);
  page.command({ animation: "on" });
  page.paint();
  page.paint();
  assert.equal(page.run("drawn"), 5);
  page.run("var other = 0; cancelAnimationFrame(requestAnimationFrame(() => { other += 1; }))");
  page.paint();
  assert.equal(page.run("other"), 0);
});

test("no animation frame is earlier than the moment the page asked for it", () => {
  const page = open();
  page.tick(100);
  page.run("var last = performance.now(), steps = []; (function draw(now) { steps.push(now - last); last = now; requestAnimationFrame(draw); })(last)");
  // The browser says when the frame was due.
  page.paint(92);
  page.tick(16);
  page.paint(108);
  page.paint();
  assert.deepEqual(page.run("JSON.stringify(steps)"), "[0,0,8,8]");
});

test("a theme change rewrites the colours, and the page doesn't hear about it", () => {
  const page = open();
  page.run("var heard = 0; addEventListener('message', () => { heard += 1; })");
  page.command({ theme: { scheme: "dark", colors: { ink: "#eee", bad: "#f88" } } });
  assert.equal(page.colors.textContent, "@layer unsloth{:root{color-scheme:dark;--ink:#eee;--bad:#f88}}");
  // Only the frame around it gives commands.
  page.emit("message", { source: {}, data: { type: "unsloth:live-command", theme: { scheme: "light", colors: {} } } });
  assert.match(page.colors.textContent, /dark/);
  assert.equal(page.run("heard"), 1);
});

test("a page says once a second that it runs, also while it waits for a file, and once that it has loaded", () => {
  const page = open();
  page.tick(2000);
  assert.deepEqual(page.sent.map(({ event }) => event), ["alive", "alive"]);
  page.emit("load");
  page.tick(3000);
  assert.deepEqual(
    page.sent.filter(({ event }) => event !== "height").map(({ event }) => event),
    ["alive", "alive", "loaded", "alive", "alive", "alive"],
  );
  // Some games stop everything there could be when they start again.
  page.run("for (let id = 0; id < 100; id += 1) { clearInterval(id); clearTimeout(id); }");
  page.tick(2000);
  assert.equal(page.events("alive").length, 7);
});

test("a picture from a slow server doesn't keep a page from being loaded", () => {
  const page = open();
  page.emit("DOMContentLoaded");
  page.tick(3000);
  page.emit("load");
  assert.equal(page.events("loaded").length, 1);
});

test("errors carry the page's own line, and no more than 100 are sent", () => {
  const page = open();
  page.emit("error", { message: "Uncaught Error: a", filename: "about:srcdoc", lineno: 12, colno: 3, error: { stack: "s" } });
  page.emit("error", { message: "b", filename: "https://cdn.example/lib.js", lineno: 1, colno: 9 });
  page.emit("error", { message: "c", filename: "data:text/javascript;charset=utf-8,%0Ac()", lineno: 2, colno: 1 });
  page.emit("error", { message: "d", filename: "data:text/javascript,export%20default%201", lineno: 1, colno: 9 });
  page.emit("error", { message: "ResizeObserver loop completed with undelivered notifications." });
  page.emit("unhandledrejection", { reason: { code: 5 } });
  assert.deepEqual(
    page.events("error").map(({ message, stack, line, column }) => [message, stack, line, column]),
    [
      ["Uncaught Error: a", "s", 12, 3],
      ["b", "", 0, 0],
      ["c", "", 2, 1],
      ["d", "", 0, 0],
      ['Unhandled promise rejection: {"code":5}', "", 0, 0],
    ],
  );
  for (let i = 0; i < 200; i += 1) page.emit("error", { message: "x".repeat(5000) });
  assert.equal(page.events("error").length, 100);
  assert.equal(String(page.events("error").at(-1)?.message).length, 2048);
});

test("prompt() is an error of its own kind, confirm() says yes, and ask() sends text", () => {
  const page = open();
  assert.equal(page.run("prompt('Name?')"), null);
  assert.equal(page.events("error")[0]?.kind, "prompt");
  assert.equal(page.run("confirm('Reset?')"), true);
  page.run("ask('Why?'); ask('x'.repeat(3000))");
  assert.deepEqual(
    page.events("ask").map(({ text }) => String(text).length),
    [4, 2000],
  );
});

test("saved progress can't end the script it is in", () => {
  const text = pageScript({ data: { a: "</script><!--" }, close: "Close", network: true });
  assert.doesNotMatch(text, /<\/script|<!--/i);
  const page = pageWindow();
  page.run(text);
  assert.equal(page.run("localStorage.a"), "</script><!--");
});
