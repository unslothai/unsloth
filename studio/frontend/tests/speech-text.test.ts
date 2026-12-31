// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";

test("read-aloud does not speak emphasis markers (#12547)", () => {
  assert.equal(
    markdownToSpeechText(
      "This is **bold**, *italic*, __also bold__ and ~~gone~~.",
    ),
    "This is bold, italic, also bold and gone.",
  );
});

test("read-aloud keeps approximation marks and strips intentional strikes", () => {
  assert.equal(
    markdownToSpeechText("~$15–~$25 or ~£6–~£9. ~~$45~~ ~$55~."),
    "~$15–~$25 or ~£6–~£9. $45 $55.",
  );
});

test("headings, bullets and numbered items lose their symbols but keep a pause", () => {
  const spoken = markdownToSpeechText(
    "## Steps\n\n- Install the package\n- Run `unsloth studio`\n\n1. First\n2. Second!",
  );
  assert.equal(
    spoken,
    "Steps.\nInstall the package.\nRun unsloth studio.\nFirst.\nSecond!",
  );
  assert.doesNotMatch(spoken, /[#*`]|^\s*[-\d]/m);
});

test("links and images read as their text, not their URLs", () => {
  assert.equal(
    markdownToSpeechText(
      "See [the docs](https://unsloth.ai/docs) and ![a cat](cat.png).",
    ),
    "See the docs and a cat.",
  );
});

test("code keeps its content but drops the fences", () => {
  assert.equal(
    markdownToSpeechText("Run this:\n\n```bash\npip install unsloth\n```"),
    "Run this:\npip install unsloth",
  );
});

test("blockquotes, rules, tables and html are read as plain text", () => {
  assert.equal(
    markdownToSpeechText(
      "> quoted **line**\n\n---\n\n| Model | Size |\n| --- | --- |\n| Qwen | 7B |\n\n<br>",
    ),
    "quoted line\nModel, Size.\nQwen, 7B.",
  );
});

test("math is read as words and plain text passes through unchanged", () => {
  assert.equal(
    markdownToSpeechText("Euler: $e^{i\\pi}+1=0$"),
    "Euler: e to the power of i pi plus 1 equals 0",
  );
  assert.equal(markdownToSpeechText("Just a sentence."), "Just a sentence.");
  assert.equal(
    markdownToSpeechText("It costs $5 and $10 today."),
    "It costs $5 and $10 today.",
  );
  assert.equal(markdownToSpeechText("Inline \\(x^2\\)"), "Inline x squared");
  assert.equal(markdownToSpeechText(""), "");
});

test("read-aloud speaks LaTeX math as words, not backslash commands", () => {
  const cases: [string, string][] = [
    ["$$x = \\frac{5 \\pm 1}{2}$$", "x equals 5 plus or minus 1 over 2"],
    ["\\[\\boxed{x = 2, 3}\\]", "x equals 2, 3"],
    [
      "$x_1 = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$",
      "x sub 1 equals minus b plus or minus square root of b squared minus 4ac over 2a",
    ],
    ["$\\sqrt[3]{27} = 3$", "cube root of 27 equals 3"],
    [
      "$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$",
      "sum from i equals 1 to n i equals n(n plus 1) over 2",
    ],
    [
      "$\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$",
      "limit as x to 0 sin x over x equals 1",
    ],
    ["$90^\\circ$ and $50\\%$", "90 degrees and 50 percent"],
    [
      "$\\alpha \\leq \\beta \\neq \\infty$",
      "alpha less than or equal to beta not equal to infinity",
    ],
    ["\\(\\text{area} = \\pi r^2\\)", "area equals pi r squared"],
    [
      "$$\\begin{aligned} a &= 1 \\\\ b &= 2 \\end{aligned}$$",
      "a equals 1, b equals 2",
    ],
    ["$\\mathcal{F}\\{f\\}$ and $\\unknowncmd{y}$", "F f and unknowncmd y"],
    ["## Area $\\pi r^2$", "Area pi r squared."],
    [
      "| a | b |\n|---|---|\n| $x^3$ | $\\frac12$ |",
      "a, b.\nx cubed, 1 over 2.",
    ],
  ];
  for (const [input, spoken] of cases) {
    assert.equal(markdownToSpeechText(input), spoken, input);
  }
});

test("read-aloud keeps accents, roman-font math and limit bounds", () => {
  const cases: [string, string][] = [
    ["$\\dot{x} = v$", "x dot equals v"],
    ["$\\bar{x}$ and $\\hat{\\beta}$", "x bar and beta hat"],
    ["$\\vec{v}$", "vector v"],
    [
      "$g = 9.8\\,\\mathrm{m\\,s^{-2}}$",
      "g equals 9.8 m s to the power of minus 2",
    ],
    ["$\\sum\\limits_{i=1}^{n} i$", "sum from i equals 1 to n i"],
    ["$\\int\\nolimits_0^1 x$", "integral from 0 to 1 x"],
    ["$\\operatorname*{argmax}_x f$", "argmax sub x f"],
    ["\\[\\boxed{\\$50}\\]", "$50"],
    ["$f^{\\prime}(x) = 2x$", "f prime (x) equals 2x"],
    ["$\\|x\\|_2 = 1$", "norm x norm sub 2 equals 1"],
    ["$\\lim_{x \\to 0^+} f(x)$", "limit as x to 0 plus f(x)"],
    [
      "$$\\begin{aligned} a &= 1 \\\\[6pt] b &= 2 \\end{aligned}$$",
      "a equals 1, b equals 2",
    ],
    ["$$\\begin{array}{cc} 1 & 2 \\end{array}$$", "1 2"],
    ["$$\\begin{alignedat}{2} x &= 1 \\end{alignedat}$$", "x equals 1"],
  ];
  for (const [input, spoken] of cases) {
    assert.equal(markdownToSpeechText(input), spoken, input);
  }
});

test("text inside raw HTML and footnotes is read, as the page shows it", () => {
  assert.equal(
    markdownToSpeechText(
      "<details><summary>More</summary>\n\nHidden <b>text</b>\n\n</details>\n\nSee note[^1].\n\n[^1]: The note.\n\nEnd.",
    ),
    "More\nHidden text\nSee note.\nEnd.\nThe note.",
  );
  assert.equal(
    markdownToSpeechText("<div>Visible answer</div>\n<!-- note -->"),
    "Visible answer",
  );
});

test("tags the page shows as text are read, and entities read as their characters", () => {
  assert.equal(
    markdownToSpeechText("Use <placeholder> here, a Vec<T>, and <b>bold</b>."),
    "Use <placeholder> here, a Vec<T>, and bold.",
  );
  assert.equal(
    markdownToSpeechText("<div>AT&amp;T &lt; 5 &#33; &#x41;</div>"),
    "AT&T < 5 ! A",
  );
});

test("raw HTML reads as the chat shows it: quoted attributes, literal tags, named entities", () => {
  assert.equal(
    markdownToSpeechText('<div aria-label="a > b">visible</div>'),
    "visible",
  );
  assert.equal(
    markdownToSpeechText(
      "<div>The <small> tag and <script>alert(1)</script></div>",
    ),
    "The <small> tag and <script>alert(1)</script>",
  );
  assert.equal(
    markdownToSpeechText("<div>caf&eacute; &copy; &hellip;</div>"),
    "café © …",
  );
});

test("HTML tags keep the word boundaries the page shows", () => {
  assert.equal(markdownToSpeechText("hello<br>world"), "hello\nworld");
  assert.equal(
    markdownToSpeechText("| a<br>b | c |\n|---|---|\n| 1 | 2 |"),
    "a\nb, c.\n1, 2.",
  );
  assert.equal(markdownToSpeechText("<div>H<sub>2</sub>O</div>"), "H2O");
});

test("read-aloud skips emoji sequences but preserves surrounding words", () => {
  const spoken = markdownToSpeechText(
    "Japan 🇯🇵 developer 👩‍💻 thumbs 👍🏽 heart ❤️",
  );

  assert.match(spoken, /Japan\s+developer\s+thumbs\s+heart/);

  for (const emoji of ["🇯🇵", "👩‍💻", "👍🏽", "❤️"]) {
    assert.equal(spoken.includes(emoji), false);
  }
});

test("read-aloud handles emoji-only messages", () => {
  assert.equal(markdownToSpeechText("😀 👨‍💻 🇯🇵").trim(), "");
  for (const input of [
    "# 😀",
    "- 😀\n- 👍",
    "1. 😀",
    "| 😀 | 😘 |\n| --- | --- |\n| 🥰 | ❤️ |",
  ]) {
    assert.equal(markdownToSpeechText(input), "", input);
  }
});

test("read-aloud preserves word boundaries around emojis", () => {
  for (const input of [
    "Hello😀world",
    "Hello😀😀world",
    "Hello👩‍💻👍🏽world",
  ]) {
    assert.equal(markdownToSpeechText(input), "Hello world", input);
  }
});

test("read-aloud cleans the reported German and English replies", () => {
  assert.equal(
    markdownToSpeechText("Hallo! 🥰❤️ Schön, dass du da bist. 😘"),
    "Hallo! Schön, dass du da bist.",
  );
  assert.equal(
    markdownToSpeechText("Hello! 🥰❤️ It's wonderful to see you. 😘"),
    "Hello! It's wonderful to see you.",
  );
});

test("read-aloud keeps the digit or symbol of keycap emoji", () => {
  assert.equal(
    markdownToSpeechText("Total time 1\uFE0F\u20E32\uFE0F\u20E3 minutes"),
    "Total time 12 minutes",
  );
  for (const key of "0123456789#*") {
    assert.equal(markdownToSpeechText(`Press ${key}\uFE0F\u20E3 now`), `Press ${key} now`);
    assert.equal(markdownToSpeechText(`Press ${key}\u20E3 now`), `Press ${key} now`);
  }
  assert.equal(markdownToSpeechText("Rated 🔟 out of 🔟"), "Rated 10 out of 10");
  assert.equal(
    markdownToSpeechText("1️⃣ Install\n2️⃣ Run 🚀"),
    "1 Install\n2 Run",
  );
});

test("read-aloud preserves ordinary symbols and whitespace without emojis", () => {
  assert.equal(
    markdownToSpeechText("© 2026 ® ™ ℹ 123 # *"),
    "© 2026 ® ™ ℹ 123 # *",
  );
  assert.equal(markdownToSpeechText("`two  spaces`"), "two  spaces");
  assert.equal(markdownToSpeechText("word🥰❤️, next"), "word, next");
  assert.equal(markdownToSpeechText("$A ↔ B$"), "A ↔ B");
  assert.equal(markdownToSpeechText("Sex: ♀ / ♂"), "Sex: ♀ / ♂");
  assert.equal(markdownToSpeechText("Watch ⌚\uFE0E"), "Watch ⌚\uFE0E");
  assert.equal(markdownToSpeechText("©️ ®️ ™️ ℹ️"), "");
});
