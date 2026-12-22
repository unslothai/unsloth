// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { decodeFileText, looksLikeText } = await import("../src/components/file-viewer/text-bytes.ts");
const { documentKind } = await import("../src/components/file-viewer/kind.ts");
const { mediaKind } = await import("../src/features/browser/media-kind.ts");
const bytes = (hex: string) => Uint8Array.from(Buffer.from(hex, "hex"));

test("text from before UTF-8 reads in the script it was written in", () => {
  for (const [hex, text] of [
    ["6e61c3af7665", "naïve"],
    ["436166e920805aFC72696368", "Café €Zürich"],
    ["93fa967b8cea82cc8365834c83588367", "日本語のテキスト"],
    ["c6fccbdcb8eca4cea5c6a5ada5b9a5c8", "日本語のテキスト"],
    ["bec8b3e7c7cfbcbcbfe4", "안녕하세요"],
    ["d5e2cac7ced2b5c4cec4bcfe", "这是我的文件"],
    ["b36fac4fa7daaabaa4e5a5f3", "這是我的文件"],
    ["cff0e8e2e5f22c20ece8f0", "Привет, мир"],
  ]) assert.equal(decodeFileText(bytes(hex!)), text);
  assert.equal(decodeFileText(bytes("616263c3"), "a.txt", true), "abc");
});

test("a file's kind comes from its name, else its bytes", async () => {
  assert.equal(documentKind("run.ipynb"), "notebook");
  assert.equal(mediaKind("logo.svg", ""), "image");
  for (const [hex, text] of [["616c6c3a0a096d616b65", true], ["436166e9", true], ["fffe41000a00", true], ["", true], ["7f454c4602010100", false]] as const) {
    assert.equal(await looksLikeText(new Blob([bytes(hex)])), text, hex);
  }
});
