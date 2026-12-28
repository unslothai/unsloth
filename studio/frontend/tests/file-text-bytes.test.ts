// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { decodeFileText, looksLikeText } = await import("../src/components/file-viewer/text-bytes.ts");
const bytes = (hex: string) => Uint8Array.from(Buffer.from(hex, "hex"));

test("older encodings read in their own script, and a stray byte does not garble UTF-8", async () => {
  for (const [hex, text] of [
    ["436166e920805aFC72696368", "Café €Zürich"],
    ["93fa967b8cea82cc8365834c83588367", "日本語のテキスト"],
    ["bec8b3e7c7cfbcbcbfe4", "안녕하세요"],
    ["d5e2cac7ced2b5c4cec4bcfe", "这是我的文件"],
    ["cff0e8e2e5f22c20ece8f0", "Привет, мир"],
    [`${Buffer.from("Café — ✓").toString("hex")}ff`, "Café — ✓\ufffd"],
  ]) assert.equal(decodeFileText(bytes(hex!)), text);
  for (const [hex, text] of [["436166e9", true], ["fffe41000a00", true], ["7f454c4602010100", false]] as const) assert.equal(await looksLikeText(new Blob([bytes(hex)])), text);
});
