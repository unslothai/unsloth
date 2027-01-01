// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { captureFullPage } from "../src/features/browser/agent/full-page.ts";

const TOO_LONG = /7 tiles/;
const RETAKE = /take a new one/;
const RESTORE_FAILED = /could not restore/;
const INCOMPLETE = /Incomplete screenshot/;

function page(height = 180, start = 24) {
  let top = start;
  const captured: number[] = [];
  const view = (y?: number, doc?: string) => {
    if (y !== undefined) {
      if (doc !== "r1") {
        throw new Error("Missing document guard");
      }
      top = y;
    }
    return Promise.resolve({
      ok: true,
      width: 96,
      height: 80,
      scrollX: 0,
      scrollY: top,
      doc: "r1",
      documentHeight: height,
    });
  };
  const capture = () => {
    captured.push(top);
    return Promise.resolve(`data:image/png;base64,${top}`);
  };
  return { view, capture, captured, top: () => top };
}

test("overlapping CSS ranges reach the bottom in order and restore the original position", async () => {
  for (const [height, expected] of [
    [80, [0]],
    [81, [0, 1]],
    [150, [0, 70]],
    [180, [0, 70, 100]],
    [290, [0, 70, 140, 210]],
  ] as const) {
    const start = Math.min(height - 80, 24);
    const p = page(height, start);
    const result = await captureFullPage(p.view, p.capture);
    assert.deepEqual(
      result.tiles.map((t) => t.y),
      expected,
    );
    assert.deepEqual(p.captured, expected);
    assert.equal(p.top(), start);
  }
});

test("an oversized page can be read one tile at a time", async () => {
  const p = page(480);
  await assert.rejects(captureFullPage(p.view, p.capture), TOO_LONG);
  await assert.rejects(captureFullPage(p.view, p.capture, 8), TOO_LONG);
  assert.deepEqual(p.captured, []);
  const result = await captureFullPage(p.view, p.capture, 6);
  assert.deepEqual(
    result.tiles.map((t) => t.y),
    [350],
  );
  assert.deepEqual(p.captured, [350]);
  assert.equal(p.top(), 24);
});

test("a horizontal scrollbar reduces coverage without changing the screenshot size", async () => {
  const p = page(1100);
  const view = async (y?: number, doc?: string) => ({
    ...(await p.view(y, doc)),
    width: 640,
    height: 400,
    visibleHeight: 383,
  });
  const shot = await captureFullPage(view, (at) => {
    assert.equal(at.height, 400);
    return p.capture();
  });
  assert.deepEqual(p.captured, [0, 335, 670, 717]);
  assert.equal(shot.viewport_height, 383);
  assert.equal(p.top(), 24);
});

test("a tile requested at the current offset can still move during capture", async () => {
  const p = page(180, 70);
  let shifted = false;
  const view = (y?: number, doc?: string) => {
    if (!shifted && y === 70) {
      shifted = true;
      return p.view(69, doc);
    }
    return p.view(y, doc);
  };
  const shot = await captureFullPage(view, p.capture, 2);
  assert.deepEqual(p.captured, [69]);
  assert.equal(shot.tiles[0].y, 69);
  assert.equal(p.top(), 70);
});

function position(scrollY: number, documentHeight: number) {
  return Promise.resolve({
    ok: true,
    doc: "r1",
    width: 1000,
    height: 800,
    scrollX: 0,
    scrollY,
    documentHeight,
  });
}

test("minor reflow reports the captured range and restores the original view", async () => {
  for (const [total, settled, actual] of [
    [12169, 12164, 700],
    [8227, 8224, 698],
  ]) {
    let top = 0;
    let size = total;
    const view = (y?: number) => {
      top = y ?? top;
      return position(top, size);
    };
    const shot = await captureFullPage(
      view,
      () => {
        const image = String(top);
        top = actual;
        size = settled;
        return Promise.resolve(image);
      },
      2,
    );
    assert.deepEqual(shot.tiles, [{ y: actual, image: String(actual) }]);
    assert.equal(shot.document_height, settled);
    assert.equal(top, 0);
  }
});

test("a small reflow cannot lose either edge or admit scrolling during a capture", async () => {
  for (const fault of ["none", "first", "last", "moving", "drift", "restore"]) {
    let top = 50;
    let size = 1900;
    const view = (y?: number) => {
      if (y === undefined) {
        return position(top, size);
      }
      top = Math.min(y, size - 800);
      if (y === 0 && fault === "first") {
        top = 1;
      }
      if (top === size - 800 && fault === "last") {
        top--;
      }
      if (y === 50 && fault === "restore") {
        top += 20;
      }
      return position(top, size);
    };
    const result = captureFullPage(view, () => {
      const image = String(top);
      if (fault === "moving" && top >= 700) {
        top++;
      }
      if (fault === "drift") {
        size += 5;
      }
      if (top === 1100) {
        size = 1905;
      }
      return Promise.resolve(image);
    });
    if (fault !== "none") {
      await assert.rejects(result, INCOMPLETE, fault);
    } else {
      const shot = await result;
      assert.deepEqual(
        shot.tiles.map((t) => t.y),
        [0, 700, 1105],
      );
      assert.equal(shot.document_height, 1905);
      assert.equal(shot.tiles[2].image, "1105");
    }
    if (fault !== "restore") {
      assert.equal(top, 50);
    }
  }
});

test("failed, cancelled or incomplete captures never return a prefix of the page", async () => {
  for (const fault of [
    "snap",
    "resize",
    "height",
    "capture",
    "cancel",
    "bytes",
  ]) {
    const p = page();
    const stop = new AbortController();
    const view = async (y?: number, doc?: string) => {
      const at = await p.view(y, doc);
      if (at.scrollY === 70) {
        if (fault === "snap") {
          at.scrollY = 72;
        }
        if (fault === "resize") {
          at.width = 90;
        }
        if (fault === "height") {
          at.documentHeight = 200;
        }
      }
      return at;
    };
    const capture = () => {
      if (p.top() === 70) {
        if (fault === "capture") {
          throw new Error("failed");
        }
        if (fault === "cancel") {
          stop.abort();
        }
        if (fault === "bytes") {
          return Promise.resolve("x".repeat(12_000_000));
        }
      }
      return p.capture();
    };
    await assert.rejects(
      captureFullPage(view, capture, undefined, stop.signal),
      Error,
      fault,
    );
    assert.equal(p.top(), 24, fault);
    assert.ok(p.captured.length < 3, fault);
  }
});

test("an aborted request never scrolls and late cancellation restores the view", async () => {
  const p = page();
  const stop = new AbortController();
  stop.abort();
  await assert.rejects(
    captureFullPage(p.view, p.capture, undefined, stop.signal),
    { name: "AbortError" },
  );
  assert.deepEqual(p.captured, []);
  assert.equal(p.top(), 24);
  const late = new AbortController();
  const capture = async () => {
    const image = await p.capture();
    if (p.top() === 100) {
      late.abort();
    }
    return image;
  };
  await assert.rejects(
    captureFullPage(p.view, capture, undefined, late.signal),
    { name: "AbortError" },
  );
  assert.deepEqual(p.captured, [0, 70, 100]);
  assert.equal(p.top(), 24);
});

test("withhold even complete captures when restoring the original view fails", async () => {
  const p = page();
  const view = (y?: number, doc?: string) =>
    y === 24 ? Promise.reject(new Error("tab closed")) : p.view(y, doc);
  await assert.rejects(captureFullPage(view, p.capture), RESTORE_FAILED);
  assert.deepEqual(p.captured, [0, 70, 100]);
});

test("the executor masks each tile, restores the view and invalidates screenshot coordinates", async () => {
  const { register } = await import("node:module");
  register("./helpers/browser-executor-resolver.mjs", import.meta.url);
  const globals = globalThis as Record<string, unknown>;
  globals.window = { __TAURI__: true };
  await import("../src/lib/api-base.ts");
  Reflect.deleteProperty(globals, "window");
  const { parseBrowserAction, runBrowserAction } = await import(
    "../src/features/browser/agent/executor.ts"
  );
  const { useBrowserAgentStore } = await import(
    "../src/features/browser/agent/agent-store.ts"
  );
  const { useBrowserStore } = await import("../src/features/browser/store.ts");
  useBrowserAgentStore.setState({ showCursor: false });
  const url = "https://example.com/long";
  const ctx = { runKey: "r", userText: `open ${url}` };
  const posted: {
    ok: boolean;
    error?: string;
    tiles?: { y: number }[];
    image?: string;
  }[] = [];
  globals.__authFetch = (_url: string, init: { body: string }) => {
    posted.push(JSON.parse(init.body).result);
    return Promise.resolve(new Response(null, { status: 200 }));
  };
  const p = page();
  const events: string[] = [];
  const scrollsOnMask: number[] = [];
  const frameAgent = async (_id: string, op: Record<string, unknown>) => {
    if (op.op === "mask") {
      events.push(op.on ? "mask" : "unmask");
      if (op.on && scrollsOnMask.length) {
        await p.view(scrollsOnMask.shift(), "r1");
      }
    }
    const view = await p.view(
      op.top as number | undefined,
      op.doc as string | undefined,
    );
    return {
      installed: true,
      result: {
        ...view,
        text: "article",
        links: [],
        requests: 0,
        quietMs: 500,
      },
    };
  };
  globals.__frameAgent = frameAgent;
  globals.__capture = () => {
    events.push(`capture ${p.top()}`);
    return new Blob(["test"], { type: "image/png" });
  };
  const act = async (op: string, args = {}) => {
    const action = parseBrowserAction({
      id: String(posted.length),
      session_id: "s",
      op,
      ...args,
    });
    assert.ok(action);
    await runBrowserAction(action, ctx);
    const reply = posted.at(-1);
    assert.ok(reply);
    return reply;
  };
  const stop = useBrowserStore.subscribe((state) => {
    for (const tab of state.tabs) {
      if (tab.loading) {
        useBrowserStore.getState().updateTab(tab.id, { loading: false });
      }
    }
  });
  try {
    assert.equal((await act("navigate", { url })).ok, true);
    const panel = { isConnected: true };
    const doc = { hidden: false, querySelectorAll: () => [panel] };
    globals.document = doc;
    globals.FileReader = class {
      result = "data:image/png;base64,dGVzdA==";
      onload?: () => void;
      readAsDataURL() {
        this.onload?.();
      }
    };
    const fullPage = { full_page: true };
    const full = await act("screenshot", fullPage);
    assert.ok(full.ok, full.error);
    assert.deepEqual(
      full.tiles?.map((item) => item.y),
      [0, 70, 100],
    );
    assert.deepEqual(events, [
      "mask",
      "capture 0",
      "unmask",
      "mask",
      "capture 70",
      "unmask",
      "mask",
      "capture 100",
      "unmask",
    ]);
    assert.equal(p.top(), 24);
    const move = await act("move", { x: 4, y: 5 });
    assert.match(move.error ?? "", RETAKE);
    const tile = await act("screenshot", { ...fullPage, tile: 2 });
    assert.deepEqual(
      tile.tiles?.map((item) => item.y),
      [70],
    );
    // A scroll handler can run between the settled read and masking.
    for (const keepsMoving of [false, true]) {
      scrollsOnMask.push(69);
      if (keepsMoving) scrollsOnMask.push(70);
      events.length = 0;
      const shifted = await act("screenshot", { ...fullPage, tile: 2 });
      assert.equal(shifted.ok, !keepsMoving, shifted.error);
      assert.deepEqual(
        shifted.tiles?.map((item) => item.y),
        keepsMoving ? undefined : [69],
      );
      assert.deepEqual(events, [
        "mask",
        "unmask",
        "mask",
        ...(keepsMoving ? [] : ["capture 69"]),
        "unmask",
      ]);
      assert.equal(p.top(), 24);
    }
    const viewport = await act("screenshot");
    assert.ok(viewport.image && !viewport.tiles);

    const shots: string[] = [];
    globals.__shots = shots;
    panel.isConnected = false;
    const detached = await act("screenshot", fullPage);
    assert.equal(detached.ok, false);
    assert.ok(detached.error?.includes("page changed"), detached.error);
    assert.deepEqual(shots, []);

    // A minimised window can still have an active chat and a native page.
    panel.isConnected = true;
    doc.hidden = true;
    globals.__native = true;
    globals.__callNative = (
      _name: string,
      args: { tabId: string; command: { op: Record<string, unknown> } },
    ) => frameAgent(args.tabId, args.command.op);
    const hidden = await act("screenshot", fullPage);
    assert.ok(hidden.ok, hidden.error);
    assert.deepEqual(shots, ["page", "page", "page"]);
    assert.equal(p.top(), 24);
  } finally {
    stop();
    for (const key of [
      "__authFetch",
      "__capture",
      "__callNative",
      "__native",
      "__shots",
      "__frameAgent",
      "document",
      "FileReader",
    ]) {
      Reflect.deleteProperty(globals, key);
    }
  }
});
