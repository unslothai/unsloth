// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { setImmediate } from "node:timers/promises";

register("./helpers/tauri-core-resolver.mjs", import.meta.url);
const calls: { command: string }[] = [];
Object.assign(globalThis, {
  window: { __TAURI_INTERNALS__: {} },
  __TAURI_CORE_STUB__: {
    calls,
    mode: "ok",
    result: [{ name: "a #1.png", mimeType: "image/png", base64: "AQ==" }],
  },
});
const { pasteClipboardFiles } = await import(
  "../src/features/chat/utils/clipboard-files.ts"
);

async function paste({
  uri = "",
  text = "",
  trusted = true,
  files = [] as File[],
} = {}) {
  calls.length = 0;
  const added: File[] = [];
  let prevented = false;
  pasteClipboardFiles(
    {
      clipboardData: {
        files,
        items: [],
        types: ["text/uri-list", ...(text ? ["text/plain"] : [])],
        getData: (type: string) => (type === "text/uri-list" ? uri : text),
      } as unknown as DataTransfer,
      isTrusted: trusted,
      defaultPrevented: false,
      preventDefault: () => {
        prevented = true;
      },
    },
    (batch) => {
      added.push(...batch);
    },
  );
  // Wait for the handler's dynamic import and the stubbed invoke to settle.
  await import("@tauri-apps/api/core");
  await setImmediate();
  return { added, prevented, commands: calls.map((call) => call.command) };
}

test("WebKitGTK hides the file URI but a trusted paste still attaches the native file", async () => {
  const { added, commands } = await paste();
  assert.deepEqual(commands, ["read_native_clipboard_files"]);
  assert.deepEqual(
    added.map((file) => file.name),
    ["a #1.png"],
  );
});

test("URLs, plain text and untrusted events leave the native clipboard alone", async () => {
  for (const input of [
    { uri: "https://example.org/" },
    { text: "hello" },
    { trusted: false },
  ]) {
    assert.deepEqual(await paste(input), {
      added: [],
      prevented: false,
      commands: [],
    });
  }
});

test("a browser file takes precedence over the native clipboard", async () => {
  const file = new File(["data"], "browser.png");
  assert.deepEqual(await paste({ files: [file] }), {
    added: [file],
    prevented: true,
    commands: [],
  });
});
