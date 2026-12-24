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
const CLOSING = new RegExp(
  `${MARK}(?=\\*+[${CJK}])|(?=[${CJK}])${MARK}(?=\\*)`,
  "gu",
);
const OPENING = new RegExp(
  `(?<=[${CJK}]\\*+)${MARK}|(?<=\\*)(?=[${CJK}])${MARK}`,
  "gu",
);
const OPENS_ON_MARK = new RegExp(`^\\*+${MARK}`, "u");
const OPENS_ON_CJK = new RegExp(`^\\*+[${CJK}]`, "u");
const asLetters = (mark: string) => "a".repeat(mark.length);

export const cjkEmphasisForMarked: MarkedExtension = {
  hooks: {
    emStrongMask: (text) =>
      text.includes("*") && CJK_CHARACTER.test(text)
        ? text.replace(CLOSING, asLetters).replace(OPENING, asLetters)
        : text,
  },
  tokenizer: {
    emStrong(src, masked, previous = "") {
      const opens =
        OPENS_ON_MARK.test(src) &&
        (CJK_CHARACTER.test(previous) || OPENS_ON_CJK.test(src));
      return opens
        ? Tokenizer.prototype.emStrong.call(this, src, masked)
        : false;
    },
  },
};
