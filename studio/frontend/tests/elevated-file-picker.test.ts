// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

class FakeDataTransfer {
  readonly files: File[] = [];
  readonly items = { add: (file: File) => this.files.push(file) };
}

class FakeInput extends EventTarget {
  type = "file";
  multiple = false;
  disabled = false;
  webkitdirectory = false;
  files: File[] | null = null;
  nativeClicks = 0;
  click() {
    this.nativeClicks += 1;
  }
  showPicker() {
    this.nativeClicks += 1;
  }
}

Object.assign(globalThis, { DataTransfer: FakeDataTransfer });

const { installNativeFilePicker } = await import(
  "../src/lib/elevated-file-picker.ts"
);

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

function setup(picked: unknown, bytes: Record<string, string> = {}) {
  const win = {
    HTMLInputElement: FakeInput,
    document: new EventTarget(),
  } as unknown as Window & typeof globalThis;
  const calls = { pick: [] as unknown[], errors: [] as string[] };
  const uninstall = installNativeFilePicker(win, {
    pick: async (request) => {
      calls.pick.push(request);
      return picked as never;
    },
    read: async (token) => {
      if (!(token in bytes)) throw new Error(`gone ${token}`);
      return new TextEncoder().encode(bytes[token]).buffer as ArrayBuffer;
    },
    reportError: (message) => calls.errors.push(message),
  });
  const input = new FakeInput();
  const events: string[] = [];
  for (const name of ["input", "change", "cancel"]) {
    input.addEventListener(name, () => events.push(name));
  }
  return { win, calls, uninstall, input, events };
}

const file = (token: string, name: string, extra = {}) => ({
  token,
  name,
  mimeType: "image/png",
  lastModifiedMs: 1000,
  relativePath: null,
  error: null,
  ...extra,
});

test("a file input click delivers the native pick as input + change", async () => {
  const { calls, uninstall, input, events } = setup(
    [file("t1", "a.png"), file("t2", "b.png", { relativePath: "shots/b.png" })],
    { t1: "png", t2: "hi" },
  );
  input.multiple = true;
  input.click();
  await settle();
  assert.equal(input.nativeClicks, 0);
  assert.deepEqual(calls.pick, [{ multiple: true, directory: false }]);
  assert.deepEqual(events, ["input", "change"]);
  const files = input.files ?? [];
  assert.deepEqual(
    files.map((f) => [f.name, f.type, f.lastModified]),
    [
      ["a.png", "image/png", 1000],
      ["b.png", "image/png", 1000],
    ],
  );
  assert.equal(await files[1].text(), "hi");
  assert.equal(
    (files[1] as File & { webkitRelativePath: string }).webkitRelativePath,
    "shots/b.png",
  );
  uninstall();
  input.click();
  assert.equal(input.nativeClicks, 1);
});

test("cancel fires cancel; unreadable files are reported and skipped", async () => {
  const cancelled = setup(null);
  cancelled.input.showPicker();
  await settle();
  assert.deepEqual(cancelled.events, ["cancel"]);

  const partial = setup(
    [
      file("t1", "a.png"),
      file("", "x.png", { error: "Could not open x.png" }),
      file("t2", "b.png"),
      file("t3", "c.png"),
    ],
    { t1: "a" },
  );
  partial.input.click();
  await settle();
  assert.deepEqual(partial.events, ["input", "change"]);
  assert.deepEqual(partial.calls.errors, ["Could not open x.png (+2 more)"]);
  assert.deepEqual(
    partial.input.files?.map((f) => f.name),
    ["a.png"],
  );

  const none = setup([file("t1", "a.png")]);
  none.input.click();
  await settle();
  assert.deepEqual(none.events, ["cancel"]);
  assert.equal(none.input.files, null);
});

test("real clicks on a file input are taken over; other and disabled inputs are not", async () => {
  const { win, calls, input } = setup(null);
  const event = new Event("click", { cancelable: true });
  Object.defineProperty(event, "target", { value: input });
  win.document.dispatchEvent(event);
  await settle();
  assert.equal(event.defaultPrevented, true);
  assert.equal(calls.pick.length, 1);

  const text = new FakeInput();
  text.type = "text";
  text.click();
  assert.equal(text.nativeClicks, 1);
  const disabled = new FakeInput();
  disabled.disabled = true;
  disabled.click();
  await settle();
  assert.equal(calls.pick.length, 1);
});

test("only an elevated Windows desktop app installs it, outside the startup bundle", () => {
  const main = readSrc("main.tsx");
  assert.match(
    main,
    /if \(uaLower\.includes\("windows"\)\) \{[^}]*if \(isTauri\) \{[^}]*import\("\.\/lib\/elevated-file-picker"\)/s,
  );
  assert.doesNotMatch(main, /^import .*elevated-file-picker/m);
  assert.match(
    readSrc("lib/elevated-file-picker.ts"),
    /if \(!elevated\) \{\s*return;/,
  );
});
