// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type MarkedExtension, Tokenizer } from "marked";
import { attention } from "micromark-core-commonmark";
import type {
  Code,
  Extension,
  Tokenizer as MicromarkTokenizer,
} from "micromark-util-types";
import type { CjkPlugin } from "streamdown";

// CommonMark reads ** between a letter and punctuation as plain text. Chinese, Japanese and Korean
// put no space there, so beside their characters punctuation counts as a letter.
const CJK =
  "\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}\\p{Script=Hangul}\\u3000-\\u303f\\u30fb-\\u30fe\\uff00-\\uffef";
const CJK_CHARACTER = new RegExp(`[${CJK}]`, "u");
const PUNCTUATION = /[\p{P}\p{S}]/u;

const matches = (pattern: RegExp, code: Code) =>
  code !== null && code > 0 && pattern.test(String.fromCodePoint(code));

const tokenize: MicromarkTokenizer = function (effects, ok, nok) {
  const { previous } = this;
  return attention.tokenize.call(
    this,
    effects,
    (code) => {
      const run = this.events.at(-1)?.[1];
      if (
        run &&
        (matches(CJK_CHARACTER, previous) || matches(CJK_CHARACTER, code))
      ) {
        run._open ||= matches(PUNCTUATION, code);
        run._close ||= matches(PUNCTUATION, previous);
      }
      return ok(code);
    },
    nok,
  );
};

export const cjkEmphasis: Extension = {
  text: { 42: { ...attention, tokenize } },
};

function remarkCjkEmphasis(this: { data(): object }) {
  const data = this.data() as { micromarkExtensions?: Extension[] };
  data.micromarkExtensions = [...(data.micromarkExtensions ?? []), cjkEmphasis];
}

export const cjk: CjkPlugin = {
  name: "cjk",
  type: "cjk",
  remarkPluginsBefore: [remarkCjkEmphasis],
  remarkPluginsAfter: [],
  remarkPlugins: [remarkCjkEmphasis],
};

const MARK = "(?!\\*)[\\p{P}\\p{S}]";
const CLOSING = `${MARK}(?=\\*+[${CJK}])|(?=[${CJK}])${MARK}(?=\\*)`;
const OPENING = `(?<=[${CJK}]\\*+)${MARK}|(?<=\\*)(?=[${CJK}])${MARK}`;
const BESIDE_EMPHASIS = new RegExp(`${CLOSING}|${OPENING}`, "gu");
const OPENS_ON_MARK = new RegExp(`^\\*+${MARK}`, "u");
const OPENS_ON_CJK = new RegExp(`^\\*+[${CJK}]`, "u");

// Marked passes the same paragraph for every `*` in it, with nested text in between.
const lettersByMask = new Map<string, string>();
function marksAsLetters(mask: string): string {
  let letters = lettersByMask.get(mask);
  if (letters === undefined) {
    letters = CJK_CHARACTER.test(mask)
      ? mask.replace(BESIDE_EMPHASIS, (mark) => "a".repeat(mark.length))
      : mask;
    if (lettersByMask.size >= 32) lettersByMask.clear();
    lettersByMask.set(mask, letters);
  }
  return letters;
}

export const cjkEmphasisForMarked: MarkedExtension = {
  tokenizer: {
    // Not the emStrongMask hook: its text is also searched for `_`, which keeps the usual rule.
    emStrong(src, mask, previous = "") {
      if (!src.startsWith("*")) return false;
      const opens =
        OPENS_ON_MARK.test(src) &&
        (CJK_CHARACTER.test(previous) || OPENS_ON_CJK.test(src));
      return Tokenizer.prototype.emStrong.call(
        this,
        src,
        marksAsLetters(mask),
        opens ? "" : previous,
      );
    },
  },
};
