// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { markdownToHtml } from "../src/features/chat/utils/conversation-html.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";

const BOLD = {
  "睡眠には**「休息」**が大切": "睡眠には<strong>「休息」</strong>が大切",
  "이는 **한계대체율(MRTS)**과 같다": "이는 <strong>한계대체율(MRTS)</strong>과 같다",
  "**睡眠环境：**保持安静": "<strong>睡眠环境：</strong>保持安静",
  "很**“重要”**的事": "很<strong>“重要”</strong>的事",
  "**「A」**と**「B」**の2点": "<strong>「A」</strong>と<strong>「B」</strong>の2点",
  "これは*「斜体」*です": "これは<em>「斜体」</em>です",
  "NHK**「ニュース」**is on": "NHK<strong>「ニュース」</strong>is on",
  "_注意_：**「重要」**です": "<em>注意</em>：<strong>「重要」</strong>です",
  "**_「注」_**は": "<strong><em>「注」</em></strong>は",
  "*見る`「*」`*です": "<em>見る<code>「*」</code></em>です",
  "*「漢」\\*字*です": "<em>「漢」*字</em>です",
  "_**日本語**_": "<em><strong>日本語</strong></em>",
  "*「**(重要)**」*": "<em>「<strong>(重要)</strong>」</em>",
};
const AS_WRITTEN = ['a**"b"**c', "2 ** 3 ** 4", "** 太字ではない **", "`**「コード」**が`"];

const paragraph = (markdown: string) =>
  /^<p>(.*)<\/p>\n$/s.exec(markdownToHtml(markdown))?.[1].replaceAll("&quot;", '"');

test("HTML and PDF exports keep bold next to Japanese, Korean and Chinese", () => {
  for (const [markdown, html] of Object.entries(BOLD)) assert.equal(paragraph(markdown), html);
  for (const markdown of AS_WRITTEN.slice(0, 3)) assert.equal(paragraph(markdown), markdown);
  assert.equal(paragraph(AS_WRITTEN[3]), "<code>**「コード」**が</code>");
});

test("Read aloud leaves out the marks around bold text", () => {
  for (const [markdown, html] of Object.entries(BOLD))
    assert.equal(markdownToSpeechText(markdown), html.replace(/<[^>]+>/g, ""));
  for (const markdown of AS_WRITTEN)
    assert.equal(markdownToSpeechText(markdown), markdown.replaceAll("`", ""));
});
