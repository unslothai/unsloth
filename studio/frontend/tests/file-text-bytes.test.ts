// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { decodeFileText, looksLikeText } = await import("../src/components/file-viewer/text-bytes.ts");
const { documentKind } = await import("../src/components/file-viewer/kind.ts");
const { mediaKind } = await import("../src/features/browser/media-kind.ts");

const bytes = (hex: string) => Uint8Array.from(hex.match(/../g)!, (pair) => Number.parseInt(pair, 16));
const latin1 = (text: string) => Uint8Array.from(text, (char) => char.charCodeAt(0));

test("text from before UTF-8 reads in the script it was written in", () => {
  assert.equal(decodeFileText(new TextEncoder().encode("naïve 日本")), "naïve 日本");
  assert.equal(decodeFileText(latin1("Caf\xe9 Z\xfcrich, 20 \x80 na\xefve")), "Café Zürich, 20 € naïve");
  assert.equal(decodeFileText(latin1("M\xfcller\nSch\xe4fer\n")), "Müller\nSchäfer\n");
  // 日本語のテキスト, in Shift_JIS and in EUC-JP.
  assert.equal(decodeFileText(bytes("93fa967b8cea82cc8365834c83588367")), "日本語のテキスト");
  assert.equal(decodeFileText(bytes("c6fccbdcb8eca4cea5c6a5ada5b9a5c8")), "日本語のテキスト");
  // 안녕하세요
  assert.equal(decodeFileText(bytes("bec8b3e7c7cfbcbcbfe4")), "안녕하세요");
  // 这是我的文件, 這是我的文件
  assert.equal(decodeFileText(bytes("d5e2cac7ced2b5c4cec4bcfe")), "这是我的文件");
  assert.equal(decodeFileText(bytes("b36fac4fa7daaabaa4e5a5f3")), "這是我的文件");
  // Привет, мир
  assert.equal(decodeFileText(bytes("cff0e8e2e5f22c20ece8f0")), "Привет, мир");
});

test("a page or sheet cut mid-character is still UTF-8", () => {
  assert.equal(decodeFileText(new TextEncoder().encode("abc é").subarray(0, 5), "a.txt", true), "abc ");
});

test("a file whose name says nothing is told by its bytes", async () => {
  assert.equal(await looksLikeText(new Blob(["all: build\n\tmake\n"])), true);
  assert.equal(await looksLikeText(new Blob([latin1("Caf\xe9")])), true);
  assert.equal(await looksLikeText(new Blob([bytes("fffe41000a00")])), true);
  assert.equal(await looksLikeText(new Blob([])), true);
  assert.equal(await looksLikeText(new Blob([bytes("7f454c4602010100")])), false);
  assert.equal(await looksLikeText(new Blob(["text", bytes("0001")])), false);
});

test("a notebook and an SVG have views of their own", () => {
  assert.equal(documentKind("run.ipynb"), "notebook");
  assert.equal(mediaKind("logo.svg", ""), "image");
});
