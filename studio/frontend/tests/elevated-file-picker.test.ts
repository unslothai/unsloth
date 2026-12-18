// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

class FakeFileList extends Array<File> {}

class FakeDataTransfer {
  private readonly list = new FakeFileList();
  readonly items = { add: (file: File) => this.list.push(file) };
  get files() {
    return this.list;
  }
}

class FakeInput extends EventTarget {
  type = "file";
  accept = "";
  multiple = false;
  disabled = false;
  webkitdirectory = false;
  files: FakeFileList | null = null;
  nativeClicks = 0;
  click() {
    this.nativeClicks += 1;
  }
  showPicker() {
    this.nativeClicks += 1;
  }
}

class FakeDocument extends EventTarget {}

Object.assign(globalThis, { DataTransfer: FakeDataTransfer });

const { acceptToExtensions, installNativeFilePicker, mimeForName } =
  await import("../src/lib/elevated-file-picker.ts");

function fakeWindow() {
  return {
    HTMLInputElement: FakeInput,
    document: new FakeDocument(),
  } as unknown as Window & typeof globalThis;
}

function backend(picked: unknown, bytes: Record<string, string> = {}) {
  const calls = {
    pick: [] as unknown[],
    read: [] as string[],
    release: [] as string[][],
    errors: [] as string[],
  };
  return {
    calls,
    pick: async (request: unknown) => {
      calls.pick.push(request);
      return picked as never;
    },
    read: async (token: string) => {
      calls.read.push(token);
      if (!(token in bytes)) throw new Error(`gone ${token}`);
      return new TextEncoder().encode(bytes[token]).buffer as ArrayBuffer;
    },
    release: async (tokens: string[]) => {
      calls.release.push(tokens);
    },
    reportError: (message: string) => {
      calls.errors.push(message);
    },
  };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

test("accept lists become dialog extensions", () => {
  assert.deepEqual(acceptToExtensions(""), []);
  assert.deepEqual(acceptToExtensions("*"), []);
  assert.deepEqual(acceptToExtensions(".png, .JPG ,image/png"), ["png", "jpg"]);
  assert.deepEqual(acceptToExtensions(".json,*/*"), []);
  const images = acceptToExtensions("image/*");
  for (const ext of ["png", "jpg", "jpeg", "webp", "gif", "heic"])
    assert.ok(images.includes(ext), ext);
  assert.ok(!images.includes("mp4"));
  assert.deepEqual(acceptToExtensions("application/x-unknown"), []);
});

test("File.type follows Chromium's common names", () => {
  assert.equal(mimeForName("Photo.PNG"), "image/png");
  assert.equal(mimeForName("clip.mov"), "video/quicktime");
  assert.equal(mimeForName("a.tar.gz"), "");
  assert.equal(mimeForName("README"), "");
});

test("a file input click opens the native picker and delivers files as change", async () => {
  const win = fakeWindow();
  const fake = backend(
    [
      {
        token: "t1",
        name: "a.png",
        size: 3,
        lastModifiedMs: 1000,
        relativePath: null,
      },
      {
        token: "t2",
        name: "b.txt",
        size: 2,
        lastModifiedMs: 2000,
        relativePath: null,
      },
    ],
    { t1: "png", t2: "hi" },
  );
  const uninstall = installNativeFilePicker(win, fake);
  const input = new FakeInput();
  input.accept = "image/*,.txt";
  input.multiple = true;
  const seen: string[] = [];
  input.addEventListener("input", () => seen.push("input"));
  input.addEventListener("change", () => seen.push("change"));
  input.click();
  await settle();
  assert.equal(input.nativeClicks, 0);
  assert.deepEqual(seen, ["input", "change"]);
  const request = fake.calls.pick[0] as {
    extensions: string[];
    multiple: boolean;
    directory: boolean;
  };
  assert.equal(request.multiple, true);
  assert.equal(request.directory, false);
  assert.ok(
    request.extensions.includes("png") && request.extensions.includes("txt"),
  );
  assert.deepEqual(fake.calls.read, ["t1", "t2"]);
  const files = input.files ?? [];
  assert.deepEqual(
    [...files].map((file) => [file.name, file.type, file.lastModified]),
    [
      ["a.png", "image/png", 1000],
      ["b.txt", "text/plain", 2000],
    ],
  );
  assert.equal(await files[1].text(), "hi");
  uninstall();
  input.click();
  assert.equal(input.nativeClicks, 1);
});

test("cancelling fires cancel and leaves files untouched", async () => {
  const win = fakeWindow();
  installNativeFilePicker(win, backend(null));
  const input = new FakeInput();
  let cancelled = 0;
  let changed = 0;
  input.addEventListener("cancel", () => cancelled++);
  input.addEventListener("change", () => changed++);
  input.showPicker();
  await settle();
  assert.equal(cancelled, 1);
  assert.equal(changed, 0);
  assert.equal(input.files, null);
});

test("a read failure releases the unread tokens and reports it", async () => {
  const win = fakeWindow();
  const fake = backend(
    [
      {
        token: "t1",
        name: "a.png",
        size: 1,
        lastModifiedMs: 0,
        relativePath: null,
      },
      {
        token: "t2",
        name: "b.png",
        size: 1,
        lastModifiedMs: 0,
        relativePath: null,
      },
      {
        token: "t3",
        name: "c.png",
        size: 1,
        lastModifiedMs: 0,
        relativePath: null,
      },
    ],
    { t1: "a" },
  );
  installNativeFilePicker(win, fake);
  const input = new FakeInput();
  let cancelled = 0;
  input.addEventListener("cancel", () => cancelled++);
  input.click();
  await settle();
  assert.deepEqual(fake.calls.release, [["t2", "t3"]]);
  assert.deepEqual(fake.calls.errors, ["gone t2"]);
  assert.equal(cancelled, 1);
  assert.equal(input.files, null);
});

test("folder picks keep webkitRelativePath", async () => {
  const win = fakeWindow();
  installNativeFilePicker(
    win,
    backend(
      [
        {
          token: "t1",
          name: "x.png",
          size: 1,
          lastModifiedMs: 0,
          relativePath: "shots/b/x.png",
        },
      ],
      { t1: "x" },
    ),
  );
  const input = new FakeInput();
  input.webkitdirectory = true;
  input.click();
  await settle();
  assert.equal(
    (input.files?.[0] as File & { webkitRelativePath: string })
      .webkitRelativePath,
    "shots/b/x.png",
  );
});

test("real clicks on a file input are taken over; other inputs and disabled ones are not", async () => {
  const win = fakeWindow();
  const fake = backend(null);
  installNativeFilePicker(win, fake);
  const input = new FakeInput();
  const event = new Event("click", { cancelable: true });
  Object.defineProperty(event, "target", { value: input });
  win.document.dispatchEvent(event);
  assert.equal(event.defaultPrevented, true);
  await settle();
  assert.equal(fake.calls.pick.length, 1);

  const text = new FakeInput();
  text.type = "text";
  text.click();
  assert.equal(text.nativeClicks, 1);

  const disabled = new FakeInput();
  disabled.disabled = true;
  disabled.click();
  await settle();
  assert.equal(fake.calls.pick.length, 1);
});

test("only an elevated Windows desktop app installs it, outside the startup bundle", () => {
  const main = readSrc("main.tsx");
  assert.match(
    main,
    /if \(uaLower\.includes\("windows"\)\) \{[^}]*if \(isTauri\) \{[^}]*import\("\.\/lib\/elevated-file-picker"\)/s,
  );
  assert.doesNotMatch(main, /^import .*elevated-file-picker/m);
  const lib = readSrc("lib/elevated-file-picker.ts");
  assert.match(lib, /invoke<boolean>\("desktop_file_picker_elevated"\)/);
  assert.match(lib, /if \(!elevated\) return;/);
});
