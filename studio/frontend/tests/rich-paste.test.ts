// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { pasteLongTextAsFile, pastedTextOf } from "../src/features/chat/utils/pasted-text.ts";
import {
  htmlNodeToMarkdown,
  insertAtCaret,
  type PasteNode,
  richPasteMarkdown,
} from "../src/features/chat/utils/rich-paste.ts";
import { cpuNow } from "./helpers/cpu-clock.ts";

type Child = PasteNode | string;
function el(tag: string, attrs: Record<string, string> | Child = {}, ...kids: Child[]): PasteNode {
  const attributes = typeof attrs === "object" && !("nodeType" in attrs) ? attrs : {};
  const all = typeof attrs === "object" && !("nodeType" in attrs) ? kids : [attrs as Child, ...kids];
  const childNodes = all.map((kid) =>
    typeof kid === "string"
      ? { nodeType: 3, nodeName: "#text", childNodes: [], textContent: kid }
      : kid,
  );
  const text = (node: PasteNode): string =>
    node.nodeType === 3 ? (node.textContent ?? "") : Array.from(node.childNodes).map(text).join("");
  const node: PasteNode = {
    nodeType: 1,
    nodeName: tag.toUpperCase(),
    childNodes,
    textContent: "",
    getAttribute: (name) => attributes[name] ?? null,
  };
  node.textContent = text(node);
  return node;
}

function clipboard(html: string, plain: string, types: string[] = ["text/html", "text/plain"]) {
  return {
    types,
    getData: (type: string) => (type === "text/html" ? html : type === "text/plain" ? plain : ""),
  };
}

function katex(expression: PasteNode, visible: string, tex?: string, attrs: Record<string, string> = {}) {
  const annotation = tex ? [el("annotation", { encoding: "application/x-tex" }, tex)] : [];
  const math = el("math", attrs, el("semantics", el("mrow", expression), ...annotation));
  return el(
    "span", { class: "katex" },
    el("span", { class: "katex-mathml" }, math),
    el("span", { class: "katex-html", "aria-hidden": "true" }, visible),
  );
}

for (const annotated of [true, false]) {
  test(`KaTeX ${annotated ? "with TeX" : "with only MathML"} pastes once inline and in a long file`, () => {
    const cost = katex(el("mn", "10"), "10", annotated ? "10" : undefined);
    const area = katex(el("msup", el("mi", "x"), el("mn", "2")), "x2", annotated ? "x^2" : undefined);
    const title = el("h2", "Area and cost");
    const line = el("p", "Pay ", cost, " dollars each. Find the area ", area, ".");
    const expected = `## Area and cost\n\nPay 10 dollars each. Find the area ${annotated ? "$x^2$" : "$x^{2}$"}.`;
    const data = clipboard("<h2>Area and cost</h2>", "Pay 10 dollars each.");
    assert.equal(richPasteMarkdown(data, () => el("body", title, line)), expected);

    const intro = "Example. ".repeat(500).trim();
    const plain = intro + "\nPay 10 dollars each.";
    const clipboardData = { ...clipboard("<h2>Area and cost</h2>", plain), files: [], items: [] } as unknown as DataTransfer;
    const event = { clipboardData, defaultPrevented: false, preventDefault() {} };
    const convert = () => richPasteMarkdown(clipboardData, () => el("body", el("p", intro), title, line));
    const files: File[] = [];
    pasteLongTextAsFile(event, (file) => void files.push(file), undefined, undefined, convert);
    pasteLongTextAsFile(event, (file) => void files.push(file));
    assert.deepEqual(files.map((file) => pastedTextOf(file)), [intro + "\n\n" + expected, plain]);
  });
}

test("a pasted number needs no heading or bold text to trigger KaTeX conversion", () => {
  const data = clipboard(
    'Pay <span class="katex"><span class="katex-mathml"><math><semantics><mrow><mn>10</mn></mrow></semantics></math></span><span class="katex-html">10</span></span> dollars.',
    "Pay \n10\n10 dollars.",
  );
  const body = el("body", "Pay ", katex(el("mn", "10"), "10"), " dollars.");
  assert.equal(richPasteMarkdown(data, () => body), "Pay 10 dollars.");
  const partial = clipboard('<span class="katex-mathml">x2</span>', "x²");
  assert.equal(richPasteMarkdown(partial, () => el("span", { class: "katex-mathml" }, "x2")), null);
});

test("a KaTeX fraction keeps its operands separate and TeX is cleaned like other text", () => {
  const fraction = el("mfrac", el("mn", "1"), el("mn", "2"));
  assert.equal(htmlNodeToMarkdown(katex(fraction, "12")), "$\\frac{1}{2}$");
  assert.equal(htmlNodeToMarkdown(katex(fraction, "12", "\u0001\\tfrac12")), "$\\tfrac12$");
});

test("everyday KaTeX formulas paste once when Chromium drops the TeX", () => {
  const mi = (value: string) => el("mi", value);
  const mn = (value: string) => el("mn", value);
  const mo = (value: string) => el("mo", value);
  const row = (...parts: PasteNode[]) => el("mrow", ...parts);
  const square = (value: string) => el("msup", mi(value), mn("2"));
  for (const [shown, ...parts] of [
    ["x+1=5", mi("x"), mo("+"), mn("1"), mo("="), mn("5")],
    ["-5", mo("\u2212"), mn("5")],
    ["10.5", mn("10.5")],
    ["50%", mn("50"), mi("%")],
    ["10 kg", mn("10"), el("mtext", " kg")],
    ["$E=mc^{2}$", mi("E"), mo("="), mi("m"), square("c")],
    ["$x_{i}$", el("msub", mi("x"), mi("i"))],
    ["$x_{1}^{2}$", el("msubsup", mi("x"), mn("1"), mn("2"))],
    ["$\\sqrt{x+1}$", el("msqrt", row(mi("x"), mo("+"), mn("1")))],
    ["$\\frac{x^{2}}{50\\%}$", el("mfrac", square("x"), row(mn("50"), mi("%")))],
  ] as [string, ...PasteNode[]][]) {
    assert.equal(htmlNodeToMarkdown(katex(row(...parts), "drawn")), shown);
  }
  assert.equal(htmlNodeToMarkdown(katex(mn("10.5"), "10.5", "10.5")), "10.5");
  const spaced = row(mn("10"), el("mspace", { width: "1em" }), mn("20"));
  assert.equal(htmlNodeToMarkdown(katex(spaced, "1020")), "10 20");
  const matrix = el("mtable", el("mtr", el("mtd", mn("1"))));
  assert.equal(htmlNodeToMarkdown(katex(matrix, "1")), "11");
});

test("KaTeX words, set braces, dollars and binomials keep their meaning without the TeX", () => {
  const mi = (value: string) => el("mi", value);
  const mo = (value: string) => el("mo", value);
  const row = (...parts: PasteNode[]) => el("mrow", ...parts);
  const square = (base: PasteNode) => el("msup", base, el("mn", "2"));
  const choose = el("mfrac", { linethickness: "0px" }, mi("n"), mi("k"));
  for (const [shown, math] of [
    ["{1,2}", row(mo("{"), el("mn", "1"), mo(","), el("mn", "2"), mo("}"))],
    ["$x^{2}∈\\{1\\}$", row(square(mi("x")), mo("∈"), mo("{"), el("mn", "1"), mo("}"))],
    ["$\\operatorname{sin}x^{2}$", row(mi("sin"), mo("\u2061"), square(mi("x")))],
    ["$n\\operatorname{log}n$", row(mi("n"), mi("log"), mo("\u2061"), mi("n"))],
    ["$\\text{my\\_var is }x^{2}$", row(el("mtext", "my_var is "), square(mi("x")))],
    ["$\\textdollar 5x^{2}$", row(mi("$"), el("mn", "5"), square(mi("x")))],
    ["$a\\operatorname{mod}x^{2}$", row(mi("a"), mo("mod"), square(mi("x")))],
    ["$\\vert{}A\\vert{}x^{2}$", row(mo("|"), mi("A"), mo("|"), square(mi("x")))],
    ["$\\text{a\\textbar{}b}x^{2}$", row(el("mtext", "a|b"), square(mi("x")))],
    ["$({n \\atop k})$", row(mo("("), choose, mo(")"))],
  ] as const) assert.equal(htmlNodeToMarkdown(katex(math, "drawn")), shown);
});

test("KaTeX vectors, number sets and negative gaps keep their meaning without the TeX", () => {
  const letter = (mathvariant: string, value: string) => el("mi", { mathvariant }, value);
  const gap = (width: string) => el("mrow", el("mn", "3"), el("mspace", { width }), el("mn", ".14"));
  for (const [math, shown] of [
    [el("msup", letter("bold", "v"), el("mn", "2")), "${\\mathbf{v}}^{2}$"],
    [letter("double-struck", "R"), "$\\mathbb{R}$"],
    [letter("normal", "\u0393"), "\u0393"],
    [gap("-1pt"), "3.14"],
    [gap("1em"), "3 .14"],
    [el("mrow", el("msup", el("mi", "x"), el("mn", "2")), el("mspace", { width: "1em" }), el("mi", "y")), "$x^{2}\\;y$"],
    [el("mrow", el("msup", el("mi", "x"), el("mn", "2")), el("mspace", { width: "1em" })), "$x^{2}\\;$"],
  ] as const) assert.equal(htmlNodeToMarkdown(katex(math, "drawn")), shown);
});

test("KaTeX TeX with a dollar or a display equation still renders after a paste", () => {
  const square = el("msup", el("mi", "x"), el("mn", "2"));
  assert.equal(htmlNodeToMarkdown(katex(square, "drawn", "\\$5x^2")), "$\\textdollar 5x^2$");
  assert.equal(htmlNodeToMarkdown(katex(square, "drawn", "a*b*c")), "$a*b*c$");
  const equation = katex(square, "drawn", "x^2\\tag{1}", { display: "block" });
  assert.equal(htmlNodeToMarkdown(el("p", "So ", equation, " holds")), "So\n\n$$\nx^2\\tag{1}\n$$\n\nholds");
});

test("simple display math stays separate from prose, and TeX ties paste as spaces", () => {
  const equation = el("mrow", el("mi", "x"), el("mo", "="), el("mn", "1"));
  const mass = el("mrow", el("mn", "10"), el("mtext", "\u00a0"), el("mi", "k"), el("mi", "g"));
  for (const annotated of [true, false]) {
    const block = katex(equation, "x=1", annotated ? "x=1" : undefined, { display: "block" });
    assert.equal(htmlNodeToMarkdown(el("p", "Before", block, "After")), "Before\n\n$$\nx=1\n$$\n\nAfter");
    assert.equal(htmlNodeToMarkdown(katex(mass, "10 kg", annotated ? "10~kg" : undefined)), "10 kg");
  }
});

test("partial KaTeX and unrelated spans still use normal rich paste", () => {
  const visible = el("span", { class: "katex-html", "aria-hidden": "true" }, el("strong", "10"));
  assert.equal(htmlNodeToMarkdown(el("span", { class: "katex" }, visible)), "**10**");
  assert.equal(htmlNodeToMarkdown(el("span", { class: "label" }, "Pay ", visible)), "Pay **10**");
});

test("links keep their target, and bare URLs stay bare", () => {
  const body = el("body", el("p", "See ", el("a", { href: "https://unsloth.ai/docs" }, "the docs"), " or ", el("a", { href: "https://x.com/a b" }, "https://x.com/a b"), "."));
  assert.equal(htmlNodeToMarkdown(body), "See [the docs](https://unsloth.ai/docs) or https://x.com/a%20b.");
});

test("spaces inside a link's tag still separate it from its neighbours", () => {
  const body = el("body", el("p", "Read", el("a", { href: "https://unsloth.ai/docs" }, " the docs "), "now"));
  assert.equal(htmlNodeToMarkdown(body), "Read [the docs](https://unsloth.ai/docs) now");
});

test("a Wikipedia formula keeps its TeX, and other pictures stay out", () => {
  const shown = el("msup", el("mi", "x"), el("mn", "2"));
  const math = (data: string) => el("math", { class: "mwe-math-element mwe-math-element-inline", "data-mw": data }, shown);
  const tex = (extsrc: string) => math(JSON.stringify({ name: "math", attrs: {}, body: { extsrc } }));
  const picture = (alt: string) => el("img", { class: "mwe-math-fallback-image-inline mw-invert", alt });
  const says = (...kids: Child[]) => htmlNodeToMarkdown(el("body", el("p", "So ", ...kids, ".")));
  assert.equal(says(tex("\\textstyle ax^2 + bx + c = 0"), " and ", tex("x^2")), "So $ax^2 + bx + c = 0$ and $x^2$.");
  assert.equal(says(picture("{\\displaystyle \\pi r^{2}}"), " and ", picture("x")), "So $\\pi r^{2}$ and $x$.");
  assert.equal(says(tex("{\\displaystyle x}+{y}")), "So ${\\displaystyle x}+{y}$.");
  assert.equal(says(math("bad"), " or ", math("{}"), " or ", el("math", shown)), "So x2 or x2 or x2.");
  assert.equal(says("round", el("img", { class: "not-mwe-math", alt: "A circle" })), "So round.");
});

test("pasting just a Wikipedia formula keeps one copy, including on older wikis", () => {
  const attrs = { class: "mwe-math-element" };
  const data = JSON.stringify({ body: { extsrc: "\\frac{40}{8}" } });
  const math = el("math", { ...attrs, "data-mw": data }, "408");
  const image = el("img", { class: "mwe-math-fallback-image-inline", alt: "x^2" });
  const legacy = el("span", attrs, el("span", el("math", "x2")), image);
  const paste = (html: string, node: PasteNode) => richPasteMarkdown(clipboard(html, "plain"), () => el("body", node));
  assert.equal(paste(`<math class="mwe-math-element" data-mw='${data}'>408</math>`, math), "$\\frac{40}{8}$");
  assert.equal(paste('<img class="mwe-math-fallback-image-inline" alt="x^2">', image), "$x^2$");
  assert.equal(paste('<span class="mwe-math-element"><math>x2</math><img class="mwe-math-fallback-image-inline" alt="x^2"></span>', legacy), "$x^2$");
});

test("Markdown escaping in links and tables preserves the meaning of TeX", () => {
  const math = (alt: string) => el("img", { class: "mwe-math-fallback-image-inline", alt });
  const link = el("a", { href: "https://example.org" }, "[range] ", math("\\left[0,1\\right]"));
  assert.equal(htmlNodeToMarkdown(link), "[\\[range\\] $\\left[0,1\\right]$](https://example.org)");
  const cell = el("td", "a|b ", math("|x|"), " ", math("\\|v\\|"));
  assert.equal(htmlNodeToMarkdown(el("table", el("tr", cell))), "a|b $|x|$ $\\|v\\|$");
  assert.equal(htmlNodeToMarkdown(el("table", el("tr", el("td", math("x"))))), "| $x$ |\n| --- |");
  const code = el("tr", el("td", el("pre", "print(x)")), el("td", math("|x|")));
  assert.equal(htmlNodeToMarkdown(el("table", code)), "```\nprint(x)\n```\n\n$|x|$");
});

test("Wikipedia display equations keep their own block and line breaks", () => {
  const tex = "\\begin{align}\n  x &= 1\n\\end{align}";
  const math = el("math", { class: "mwe-math-element", display: "block", "data-mw": JSON.stringify({ body: { extsrc: tex } }) });
  const image = el("img", { class: "mwe-math-fallback-image-display", alt: tex });
  const wrapper = el("span", { class: "mwe-math-element", "data-mw": JSON.stringify({ attrs: { display: "block" }, body: { extsrc: tex } }) }, image);
  for (const node of [math, image, wrapper]) {
    assert.equal(htmlNodeToMarkdown(el("p", "See ", node, " next")), `See\n\n$$\n${tex}\n$$\n\nnext`);
  }
  const row = el("tr", el("td", "A"), el("td", math), el("td", "B"));
  const table = el("table", row);
  const nested = el("table", el("tr", el("td", table)));
  for (const node of [table, nested]) {
    assert.equal(htmlNodeToMarkdown(node), `A\n\n$$\n${tex}\n$$\n\nB`);
  }
  const captioned = el("table", el("caption", math), el("tr", el("td", "A")));
  assert.equal(htmlNodeToMarkdown(captioned), `$$\n${tex}\n$$\n\n| A |\n| --- |`);
});

test("display fences stay on separate lines when replacing a selection", () => {
  const input = { value: "Explain OLD please", selectionStart: 8, selectionEnd: 11, focus() {} } as HTMLTextAreaElement;
  const globals = globalThis as Record<string, unknown>;
  const saved = globals.document;
  let next = "";
  try {
    globals.document = {};
    insertAtCaret(input, "$$\nx=1\n$$", (text) => { next = text; });
  } finally {
    if (saved === undefined) delete globals.document;
    else globals.document = saved;
  }
  assert.equal(next, "Explain \n\n$$\nx=1\n$$\n\n please");
});

test("tables preserve TeX separators and literal text bars", () => {
  for (const alt of ["\\begin{array}{c|c}a&b\\end{array}", "\\begin{matrix}a\\\\|b|\\end{matrix}", "\\text{a|b}"]) {
    const array = el("img", { class: "mwe-math-fallback-image-inline", alt });
    const row = el("tr", el("td", "A"), el("td", array));
    assert.equal(htmlNodeToMarkdown(el("table", row)), `A\t$${alt}$`);
  }
});

test("adjacent formulas and literal dollars have unambiguous delimiters", () => {
  const math = (alt: string) => el("img", { class: "mwe-math-fallback-image-inline", alt });
  assert.equal(htmlNodeToMarkdown(math("x +\n- y")), "$x + - y$");
  assert.equal(htmlNodeToMarkdown(math("x + % note\n- y")).trim(), "$$\nx + % note\n- y\n$$");
  assert.equal(htmlNodeToMarkdown(el("p", math("x"), el("span", math("y")))), "$x$ $y$");
  assert.equal(htmlNodeToMarkdown(math("\\text{cost}=\\$5")), "$$\\text{cost}=\\$5$$");
  assert.equal(htmlNodeToMarkdown(math("5\\$")), "$$ 5\\$ $$");
});

test("unsafe or relative links paste as their text only", () => {
  const body = el("body", el("a", { href: "javascript:alert(1)" }, "click"), " ", el("a", { href: "/relative" }, "here"));
  assert.equal(htmlNodeToMarkdown(body), "click here");
});

test("tables become GFM tables with escaped pipes and ragged rows padded", () => {
  const body = el(
    "body",
    el(
      "table",
      el("thead", el("tr", el("th", "Model"), el("th", "VRAM"))),
      el("tbody", el("tr", el("td", "Qwen | 7B"), el("td", el("b", "8 GB"))), el("tr", el("td", "Llama"))),
    ),
  );
  assert.equal(
    htmlNodeToMarkdown(body),
    ["| Model | VRAM |", "| --- | --- |", "| Qwen \\| 7B | **8 GB** |", "| Llama |  |"].join("\n"),
  );
});

test("a button that is all a heading or a table cell says keeps its words", () => {
  const sort = (name: string) => el("th", el("div", el("button", name, el("svg", "arrow"))));
  const body = el(
    "body",
    el("h3", el("button", "Can I cancel any time?")),
    el("p", "Yes."),
    el(
      "table",
      el("thead", el("tr", sort("Country"), sort("Population 2026"))),
      el("tbody", el("tr", el("th", el("button", el("span", "India"), el("span", "Show details"))), el("td", el("button", "1,476,625,576")))),
    ),
  );
  assert.equal(
    htmlNodeToMarkdown(body),
    [
      "### Can I cancel any time?",
      "",
      "Yes.",
      "",
      "| Country | Population 2026 |",
      "| --- | --- |",
      "| India Show details | 1,476,625,576 |",
    ].join("\n"),
  );
});

test("a button's value stays in one piece, and its words apart", () => {
  const says = (...parts: (string | PasteNode)[]) =>
    htmlNodeToMarkdown(el("h2", el("button", ...parts.map((part) => (typeof part === "string" ? el("span", part) : part)))));
  const kept = (value: string) => el("span", { style: "white-space: pre-wrap" }, value);
  assert.equal(says("1", ",", "234"), "## 1,234");
  assert.equal(says(kept("1,234"), kept(".56")), "## 1,234.56");
  assert.equal(says("$", "10", "/mo"), "## $10/mo");
  assert.equal(says("12", ":", "30"), "## 12:30");
  assert.equal(says("-", "5", "%"), "## -5%");
  assert.equal(says(kept("Total"), kept("2026")), "## Total 2026");
  assert.equal(says("In 2024,", "25 people"), "## In 2024, 25 people");
  assert.equal(says("1", "234"), "## 1 234");
  assert.equal(says("1234.", "56"), "## 1234.56");
  assert.equal(says("$", "1000,", "50/mo"), "## $1000,50/mo");
  assert.equal(says("In 12024,", "25"), "## In 12024, 25");
  assert.equal(says("2024.", "25 people"), "## 2024. 25 people");
  assert.equal(says("Step 1.", "2 minutes"), "## Step 1. 2 minutes");
  assert.equal(says("Total $1,", "234"), "## Total $1,234");
  assert.equal(says("1.", "5 million"), "## 1.5 million");
  assert.equal(says("12:", "30 pm"), "## 12:30 pm");
  assert.equal(says("3:", "10 rules"), "## 3: 10 rules");
  const flex = { style: "display: flex; gap: 8px;" };
  const label = (...parts: (string | PasteNode)[]) => htmlNodeToMarkdown(el("h2", el("button", ...parts)));
  assert.equal(htmlNodeToMarkdown(el("h2", el("button", flex, "Total", el("span", "2026")))), "## Total 2026");
  assert.equal(label(el("span", flex, el("span", "Open"), el("span", "now"))), "## Open now");
  assert.equal(label("Un", el("b", "sloth")), "## Unsloth");
  assert.equal(says("Weights:", "All"), "## Weights: All");
  assert.equal(says("Any fees?", "See prices"), "## Any fees? See prices");
  assert.equal(says("New", " ", "York"), "## New York");
});

test("a table cell of several buttons is a toolbar, and an icon button beside a heading's is not counted", () => {
  const body = el(
    "table",
    el("tr", el("th", el("button", "File"), el("button", el("svg", "sort"))), el("th")),
    el("tr", el("td", "a.txt"), el("td", el("button", "Copy"), el("button", "Delete"))),
  );
  assert.equal(htmlNodeToMarkdown(body), "| File |  |\n| --- | --- |\n| a.txt |  |");
});

test("a button that opens a section keeps its words, and other buttons are dropped", () => {
  const expander = (name: string, more: Record<string, string> = {}) => el("button", { "aria-expanded": "false", ...more }, name);
  const body = el(
    "body",
    el("nav", expander("Products"), el("h3", expander("Pricing")), el("a", { href: "https://x.com/docs" }, "Docs")),
    el("header", el("div", expander("Theme")), el("table", el("tr", el("td", expander("Region")), el("td", "EU")))),
    el("div", el("b", "Plan"), expander("Do you offer refunds?"), "Within 30 days."),
    el("div", el("button", { "aria-expanded": "true" }, el("span", "1,234"), el("span", ".56"), el("span", "dollars"))),
    "Alpha", el("h2"), "Beta",
    el("div", "Code", el("button", "Copy"), el("button", "Share"), expander("More", { "aria-haspopup": "menu" })),
    el("h2", "Results", el("button", "Copy link"), expander("hide")),
    el("table", el("tr", el("th", "Pro", el("button", "Get started")), el("td", "$10"), el("td", el("nav", expander("Plans"))))),
    el("footer", expander("English")),
  );
  assert.equal(
    htmlNodeToMarkdown(body),
    [
      "[Docs](https://x.com/docs)",
      "",
      "|  | EU |",
      "| --- | --- |",
      "",
      "**Plan** Do you offer refunds? Within 30 days.",
      "",
      "1,234.56 dollars",
      "",
      "Alpha",
      "",
      "Beta",
      "",
      "Code",
      "",
      "## Results",
      "",
      "| Pro | $10 |  |",
      "| --- | --- | --- |",
    ].join("\n"),
  );
});

test("a section's own header keeps its question, and the page's header does not", () => {
  const question = (name: string) => el("button", { "aria-expanded": "false" }, name);
  const body = el(
    "body",
    el("header", el("section", el("header", question("Theme")))),
    el("article", el("header", el("h2", question("How long is shipping?"))), el("p", "Two days.")),
    el("main", el("section", el("header", question("Is it free?")), "Yes.", el("footer", el("nav", question("Share")), el("button", "Copy")))),
    el("footer", question("English")),
  );
  assert.equal(htmlNodeToMarkdown(body), "## How long is shipping?\n\nTwo days.\n\nIs it free?\n\nYes.");
});

test("merged cells keep the other values under their own headers", () => {
  const body = el(
    "body",
    el(
      "table",
      el("tr", el("th", "Group"), el("th", "Value"), el("th", "Note")),
      el("tr", el("td", { rowspan: "2" }, "A"), el("td", "10"), el("td", "x")),
      el("tr", el("td", { colspan: "2" }, "20")),
    ),
  );
  assert.equal(
    htmlNodeToMarkdown(body),
    ["| Group | Value | Note |", "| --- | --- | --- |", "| A | 10 | x |", "|  | 20 |  |"].join("\n"),
  );
});

test("lists, nesting, headings, quotes and emphasis", () => {
  const body = el(
    "body",
    el("h2", "Setup"),
    el("ol", el("li", "Install ", el("code", "uv")), el("li", "Run", el("ul", el("li", el("em", "fast")), el("li", "safe")))),
    el("blockquote", el("p", "Quoted ", el("strong", "text"))),
  );
  assert.equal(
    htmlNodeToMarkdown(body),
    ["## Setup", "", "1. Install `uv`", "2. Run", "   - *fast*", "   - safe", "", "> Quoted **text**"].join("\n"),
  );
});

test("pasting a rendered checklist keeps the state of each task, including Studio's wrapped boxes", () => {
  const box = { type: "checkbox", disabled: "" };
  const parse = () => el("body", el("ul",
    el("li", "  ", el("input", { ...box, checked: "" }), " Pack shirts"),
    el("li", el("span", el("input", box)), " Pack socks"),
    el("li", el("p", el("input", { ...box, checked: "checked" }), " Book hotel")),
  ));
  const data = clipboard("<ul>...</ul>", "Pack shirts\nPack socks\nBook hotel");
  assert.equal(richPasteMarkdown(data, parse), "- [x] Pack shirts\n- [ ] Pack socks\n- [x] Book hotel");
});

test("a checklist copied from a GitHub issue keeps every box, though one item holds all its tasks", () => {
  const row = (label: string, attrs: Record<string, string>) =>
    el("div", { class: "position-relative" }, el("div", { "data-testid": "tasklist-item" }, el("div", { class: "left-aligned-content" },
      el("div", { class: "drag-drop-container" }),
      el("div", { class: "checkbox-items" },
        el("input", { disabled: "", "data-component": "Checkbox", type: "checkbox", ...attrs }),
        el("div", { class: "task-list-html" }, " ", el("strong", label), " today")),
    )));
  const body = el("body", el("ul", { class: "contains-task-list" },
    el("li", { class: "base-task-list-item" }, el("div", { class: "container" }, el("div", { class: "base-list-item" },
      row("Pack", { checked: "", "aria-checked": "true" }), row("Book", { "aria-checked": "false" }), row("Pay", { checked: "", "aria-checked": "true" }))))));
  assert.equal(htmlNodeToMarkdown(body), "- [x] **Pack** today\n  [ ] **Book** today\n  [x] **Pay** today");
});

test("a task keeps its box inside a label or a crossed-out item, and with no text", () => {
  const box = { type: "checkbox", disabled: "" };
  const struck = el("li", el("input", { ...box, checked: "" }), " Pay rent");
  struck.style = { textDecorationLine: "line-through" };
  const emptyStruck = el("li", el("input", { ...box, checked: "" }));
  emptyStruck.style = { textDecorationLine: "line-through" };
  const sameLineBlock = el("li", el("input", { ...box, checked: "" }), " > 50%");
  sameLineBlock.style = { textDecorationLine: "line-through" };
  const body = el("body", el("ul",
    el("li", el("label", el("input", box), " Call")),
    struck,
    emptyStruck,
    sameLineBlock,
    el("li", el("strong", el("input", { ...box, checked: "" })), " Sign"),
    el("li", el("div", el("input", { ...box, checked: "" })), el("div", el("strong", el("input", box), " Next"))),
  ));
  assert.equal(htmlNodeToMarkdown(body), "- [ ] Call\n- [x] ~~Pay rent~~\n- [x]\n- [x] ~~> 50%~~\n- [x] Sign\n- [x]\n  [ ] **Next**");
});

test("tasks keep their boxes when only part of a list was selected and its tags stayed behind", () => {
  const box = { type: "checkbox", disabled: "" };
  const paste = (plain: string, ...parts: Child[]) =>
    richPasteMarkdown(clipboard('<input type="checkbox" disabled="">', plain), () => el("body", ...parts));
  const row = (label: string, attrs: Record<string, string>) => el("div", el("div", el("input", { ...box, ...attrs }), el("div", " ", label)));
  assert.equal(paste("Pack\nBook", row("Pack", { checked: "" }), row("Book", {})), "[x] Pack\n\n[ ] Book");
  assert.equal(
    paste("Shirts\nSocks\nHat", el("li", " Shirts"), el("li", el("input", { ...box, checked: "" }), " Socks"), el("li", el("input", box), " Hat")),
    "- Shirts\n- [x] Socks\n- [ ] Hat",
  );
  assert.equal(
    paste("First\ntrailing", el("li", el("input", { ...box, checked: "" }), " First"), "trailing"),
    "- [x] First\ntrailing",
  );
  assert.equal(
    richPasteMarkdown(
      clipboard('<li role="checkbox" aria-checked="true">Pack</li><li aria-checked="false" role="checkbox">Book</li>', "Pack\nBook"),
      () => el("body", el("li", { role: "checkbox", "aria-checked": "true" }, "Pack"), el("li", { "aria-checked": "false", role: "checkbox" }, "Book")),
    ),
    "- [x] Pack\n- [ ] Book",
  );
  assert.equal(richPasteMarkdown(clipboard("<li>Plain</li>", "Plain"), () => el("body", el("li", "Plain"))), null);
});

test("a Google Docs checklist keeps its boxes, nested tasks included", () => {
  const task = (state: string, label: string, level = "1") => {
    const item = el("li", { dir: "ltr", role: "checkbox", "aria-checked": state, "aria-level": level, style: "white-space:pre;" },
      el("img", { alt: state === "true" ? "checked" : "unchecked", "aria-roledescription": "checkbox" }),
      el("p", { role: "presentation" }, el("span", { style: "white-space:pre-wrap;" }, label)));
    if (state === "true") item.style = { textDecorationLine: "line-through" };
    return item;
  };
  const body = el("body", el("b", { style: "font-weight:normal;", id: "docs-internal-guid-1" }, el("ul",
    task("true", "Passport"), task("false", "Charger"), el("ul", task("false", "Cable", "2")), el("li", el("p", "Plain")))));
  assert.equal(htmlNodeToMarkdown(body), "- [x] ~~Passport~~\n- [ ] Charger\n  - [ ] Cable\n- Plain");
  const dual = el("ul", el("li", { role: "checkbox", "aria-checked": "true" }, el("input", { type: "checkbox", disabled: "", checked: "" }), " Both"));
  assert.equal(htmlNodeToMarkdown(dual), "- [x] Both");
});

test("preserved whitespace hides no task box and stays in an ordinary item", () => {
  const box = { type: "checkbox", disabled: "", checked: "" };
  const pre = { style: "white-space:pre-wrap" };
  const struck = el("li", pre, " ", el("input", box), " Pay rent");
  struck.style = { textDecorationLine: "line-through" };
  assert.equal(htmlNodeToMarkdown(el("ul", pre,
    el("li", " ", el("span", " "), el("input", box), " Shirts"),
    el("li", el("strong", " ", el("input", box), " Bold")),
    struck,
    el("li", el("input", box), "\nPay rent"),
    el("li", el("div", el("input", box), "Socks"), el("div", "  ", el("input", box), "Hat")),
  )), "- [x] Shirts\n- [x] **Bold**\n- [x] ~~Pay rent~~\n- [x]\n  Pay rent\n- [x] Socks\n  [x] Hat");
  assert.equal(
    htmlNodeToMarkdown(el("div", pre, el("input", box), el("span", "\n"), el("input", { type: "checkbox", disabled: "" }), " Next")),
    "[x]\n[ ] Next",
  );
  assert.equal(
    htmlNodeToMarkdown(el("ul", pre, el("li", "    ", el("span", "if x:\n        return 1")))),
    "-     if x:\n          return 1",
  );
});

test("a list, code block or table under a box with no label stays its own block", () => {
  const box = { type: "checkbox", disabled: "" };
  const body = el("body", el("ul",
    el("li", el("input", box), el("ul", el("li", el("input", { ...box, checked: "" }), " Subtask"))),
    el("li", el("input", box), el("ol", el("li", "First"))),
    el("li", el("input", box), el("pre", "npm test")),
    el("li", el("input", box), el("table", el("tr", el("th", "Day")), el("tr", el("td", "Monday")))),
    el("li", { role: "checkbox", "aria-checked": "true" }, el("ul", el("li", "Child"))),
    el("li", { role: "checkbox", "aria-checked": "true" }, el("pre", "npm test")),
  ));
  assert.equal(
    htmlNodeToMarkdown(body),
    "- [ ]\n  - [x] Subtask\n- [ ]\n  1. First\n- [ ]\n  ```\n  npm test\n  ```\n- [ ]\n  | Day |\n  | --- |\n  | Monday |\n- [x]\n  - Child\n- [x]\n  ```\n  npm test\n  ```",
  );
});

test("form controls and hidden or trailing inputs are not task markers", () => {
  const box = { type: "checkbox", disabled: "", checked: "" };
  const body = el("body", el("ol",
    el("li", el("input", { type: "checkbox", checked: "" }), "Editable"),
    el("li", el("input", { type: "text", disabled: "", value: "skip" }), "Field"),
    el("li", el("span", { hidden: "" }, el("input", box)), "Hidden"),
    el("li", { hidden: "" }, el("input", box), "Hidden item"),
    el("li", { hidden: "", role: "checkbox", "aria-checked": "true" }, "Hidden aria"),
    el("li", el("input", { ...box, style: "display: none" }), "Invisible"),
    el("li", { style: "--my-display: none" }, el("input", box), "Custom var"),
    el("li", "After", el("input", box)),
    el("li", "Tasks", el("ul", el("li", el("input", box), "Done"))),
  ));
  assert.equal(htmlNodeToMarkdown(body), "1. Editable\n2. Field\n3. Hidden\n4. Hidden item\n5. Hidden aria\n6. Invisible\n7. [x] Custom var\n8. After\n9. Tasks\n   - [x] Done");
});

test("code blocks keep their indentation and language", () => {
  const body = el("body", el("pre", el("code", { class: "language-python" }, "def f():\n    return 1\n")));
  assert.equal(htmlNodeToMarkdown(body), "```python\ndef f():\n    return 1\n```");
});

test("code inside a list item keeps its blank lines", () => {
  const body = el("body", el("ul", el("li", "Example", el("pre", el("code", 'message = """first\n\nthird"""')))));
  assert.equal(htmlNodeToMarkdown(body), '- Example\n  ```\n  message = """first\n\n  third"""\n  ```');
});

test("Google Docs: the normal-weight wrapper adds nothing, styled spans become emphasis", () => {
  const body = el(
    "body",
    el("b", { style: "font-weight:normal;" }, el("span", { style: "font-weight:700" }, "Bold"), " and ", el("span", { style: "font-style:italic" }, "italic")),
  );
  assert.equal(htmlNodeToMarkdown(body), "**Bold** and *italic*");
});

test("rich paste falls back to the plain text when it would add nothing", () => {
  const parse = () => el("body", el("b", { style: "font-weight:normal" }, "just words"));
  assert.equal(richPasteMarkdown(clipboard('<b style="font-weight:normal">just words</b>', "just words"), parse), null);
  assert.equal(richPasteMarkdown(clipboard("<div><span>x</span></div>", "x"), () => el("body", "x")), null);
  assert.equal(richPasteMarkdown(clipboard("", "plain only")), null);
});

test("code copied from VS Code is never converted", () => {
  const data = clipboard("<div><a href='https://a.b'>x</a></div>", "x", ["text/plain", "text/html", "vscode-editor-data"]);
  assert.equal(richPasteMarkdown(data, () => el("body", el("a", { href: "https://a.b" }, "x"))), null);
});

test("the copied text's edge spaces survive conversion", () => {
  const parse = () => el("body", el("strong", "Hello "));
  assert.equal(richPasteMarkdown(clipboard("<strong>Hello </strong>", "Hello "), parse), "**Hello** ");
});

test("a structural paste returns the Markdown", () => {
  const html = '<p>Read <a href="https://unsloth.ai">Unsloth</a></p>';
  const parse = () => el("body", el("p", "Read ", el("a", { href: "https://unsloth.ai" }, "Unsloth")));
  assert.equal(richPasteMarkdown(clipboard(html, "Read Unsloth"), parse), "Read [Unsloth](https://unsloth.ai)");
});

test("a copy holding only a code block or styled spans still converts", () => {
  const code = () => el("body", el("pre", el("code", { class: "language-python" }, "def f():\n    return 1\n")));
  const fenced = richPasteMarkdown(
    clipboard('<pre><code class="language-python">def f():\n    return 1\n</code></pre>', "def f():\n    return 1\n"),
    code,
  );
  assert.match(fenced ?? "", /^```python\ndef f\(\):\n {4}return 1\n```/);
  const styled = () => el("body", el("span", { style: "font-weight:700" }, "Bold"), " text");
  assert.equal(
    richPasteMarkdown(clipboard('<span style="font-weight:700">Bold</span> text', "Bold text"), styled),
    "**Bold** text",
  );
});

const withStrike = (...args: Parameters<typeof el>) => ({
  ...el(...args),
  style: { textDecorationLine: "line-through" },
});
const struck = (child: Child, style = "") => withStrike("span", { style }, child);

test("a styled strike reaches Markdown once, including a paste with no other formatting", () => {
  for (const property of ["text-decoration", "text-decoration-line"]) {
    const css = property + ": underline line-through";
    const data = clipboard('<span style="' + css + '">deposit</span>', "deposit");
    const span = struck("deposit", css);
    span.style.textDecorationLine = "underline line-through";
    assert.equal(richPasteMarkdown(data, () => span), "~~deposit~~");
  }
  assert.equal(htmlNodeToMarkdown(struck("9 AM", "font-weight:bold")), "~~**9 AM**~~");
  assert.equal(htmlNodeToMarkdown(el("s", struck("9 AM"))), "~~9 AM~~");
  assert.equal(htmlNodeToMarkdown(struck(el("del", "9 AM"))), "~~9 AM~~");
  assert.equal(htmlNodeToMarkdown(struck(katex(el("mn", "10"), "10"))), "~~10~~");
  assert.equal(htmlNodeToMarkdown(el("ul", el("li", struck("done")), el("li", "next"))), "- ~~done~~\n- next");
});

test("a strike on a list item, cell, paragraph, link or <strike> tag is kept", () => {
  assert.equal(htmlNodeToMarkdown(el("ul", withStrike("li", "done"), el("li", "next"))), "- ~~done~~\n- next");
  assert.equal(
    htmlNodeToMarkdown(el("table", el("tr", withStrike("td", "done"), el("td", "9 AM")))),
    "| ~~done~~ | 9 AM |\n| --- | --- |",
  );
  assert.equal(htmlNodeToMarkdown(el("div", withStrike("p", "done"), el("p", "next"))), "~~done~~\n\nnext");
  assert.equal(htmlNodeToMarkdown(withStrike("a", { href: "https://a.b" }, "old")), "[~~old~~](https://a.b)");
  assert.equal(htmlNodeToMarkdown(withStrike("p", el("s", "done"))), "~~done~~");
  assert.equal(htmlNodeToMarkdown(withStrike("div", el("ul", el("li", "kept")))), "- kept");
  const data = clipboard("<div><strike>done</strike></div><div>next</div>", "done\nnext");
  assert.equal(richPasteMarkdown(data, () => el("body", el("div", el("strike", "done")), el("div", "next"))), "~~done~~\n\nnext");
});

test("touching struck runs share one pair of marks", () => {
  const pre = "white-space:pre-wrap;";
  assert.equal(htmlNodeToMarkdown(el("p", struck("old", pre), struck("price", pre + "font-weight:700"))), "~~old**price**~~");
  assert.equal(htmlNodeToMarkdown(el("p", el("s", "a"), el("del", "b"), struck("c"))), "~~abc~~");
  const bold = "font-weight:700";
  assert.equal(htmlNodeToMarkdown(el("p", struck("old", bold), struck("price", bold))), "~~**oldprice**~~");
  assert.equal(htmlNodeToMarkdown(el("p", el("s", el("b", el("i", "a"))), el("s", el("b", "b")))), "~~***a*b**~~");
  assert.equal(htmlNodeToMarkdown(el("p", struck("old "), struck("price"), " now")), "~~old~~ ~~price~~ now");
  assert.equal(htmlNodeToMarkdown(el("p", "~~~~", el("code", "~~~~"), struck("a"))), "~~~~`~~~~`~~a~~");
});

test("joining styles keeps adjacent code spans separate", () => {
  for (const [tag, mark] of [["s", "~~"], ["b", "**"], ["i", "*"]]) {
    const code = (text: string) => el(tag, el("code", text));
    assert.equal(htmlNodeToMarkdown(el("p", code("a"), code("b"), code("c`d"))), mark + "`a` `b` ``c`d``" + mark);
  }
});

test("a decoration hint stops at the next property", () => {
  const plain = "text-decoration: underline, example: line-through";
  const data = clipboard(`<p>${plain}</p>`, plain);
  assert.equal(richPasteMarkdown(data, () => assert.fail("plain text should not be parsed")), null);
});

test("use the browser's resolved decoration when a later declaration cancels a strike", () => {
  for (const line of ["underline", "none"]) {
    const span = el("span", { style: "text-decoration:line-through;text-decoration:" + line }, "deposit");
    assert.equal(htmlNodeToMarkdown({ ...span, style: { textDecorationLine: line } }), "deposit");
  }
});

test("a table caption and line breaks inside code survive", () => {
  assert.equal(
    htmlNodeToMarkdown(el("table", el("caption", "Use these limits"), el("tr", el("th", "A")), el("tr", el("td", "1")))),
    "Use these limits\n\n| A |\n| --- |\n| 1 |",
  );
  assert.equal(
    htmlNodeToMarkdown(el("pre", "def f():", el("br"), "    return 1")),
    "```\ndef f():\n    return 1\n```",
  );
});

test("text styled to keep its whitespace keeps its line breaks and indentation", () => {
  const body = el(
    "body",
    el("p", el("b", "x"), " question"),
    el("div", { style: "white-space: pre-wrap" }, "Call ", el("code", "f"), ":\ndef f():\n    return 1\n\n\ndef g():\n\treturn 2"),
  );
  assert.equal(htmlNodeToMarkdown(body), "**x** question\n\nCall `f`:\ndef f():\n    return 1\n\n\ndef g():\n\treturn 2");
});

test("Google Docs code lines keep their indentation", () => {
  const line = (text: string) => el("p", el("span", { style: "font-family:'Courier New';white-space:pre;white-space:pre-wrap;" }, text));
  const body = el("body", el("b", { style: "font-weight:normal;" }, line("def f():"), line("    return 1")));
  assert.equal(htmlNodeToMarkdown(body), "def f():\n\n    return 1");
});

test("non-breaking space indents survive, and blank non-breaking paragraphs do not", () => {
  const body = el("body", el("p", el("b", "Retry")), el("p", " "), el("p", "def f():"), el("p", "    return 1"));
  assert.equal(htmlNodeToMarkdown(body), "**Retry**\n\ndef f():\n\n    return 1");
});

test("Google Docs bold, italic and links keep valid Markdown around their spaces", () => {
  const docs = "white-space:pre;white-space:pre-wrap;";
  const span = (text: string, style = "") => el("span", { style: style + docs }, text);
  const body = el(
    "body",
    el(
      "b",
      { style: "font-weight:normal;" },
      el("p", span("This is "), span("bold ", "font-weight:700;"), span("and"), span(" italic", "font-style:italic;")),
      el("p", el("a", { href: "https://x.com" }, span("https://x.com")), span(" and "), el("a", { href: "https://y.com" }, span("site "))),
    ),
  );
  assert.equal(htmlNodeToMarkdown(body), "This is **bold** and *italic*\n\nhttps://x.com and [site](https://y.com)");
});

test("preformatted edge whitespace is restored once, and bold code keeps its indent", () => {
  const docs = "white-space:pre;white-space:pre-wrap;";
  const body = el(
    "body",
    el("b", { style: "font-weight:normal;" }, el("p", el("span", { style: docs }, "    if x:")), el("p", el("span", { style: `${docs}font-weight:700` }, "        return 1"))),
  );
  const plain = "    if x:\n        return 1";
  const data = { types: ["text/html"], getData: (type: string) => (type === "text/html" ? "<b>x</b>" : plain) };
  assert.equal(richPasteMarkdown(data, () => body), "    if x:\n\n        **return 1**");
});

test("a non-breaking space inside code is kept as data", () => {
  const body = el("body", el("pre", el("code", "s = 'a\u00a0b'")));
  assert.equal(htmlNodeToMarkdown(body), "```\ns = 'a\u00a0b'\n```");
});

test("a descendant that resets white-space collapses its own text again", () => {
  const body = el("body", el("div", { style: "white-space:pre-wrap" }, el("b", "Q"), ":\n", el("span", { style: "white-space: normal" }, "hello\n    world")));
  assert.equal(htmlNodeToMarkdown(body), "**Q**:\nhello world");
});

test("blank lines in a list item survive adjacent preformatted spans", () => {
  const pre = { style: "white-space:pre-wrap" };
  const body = el("body", el("ul", el("li", el("span", pre, "a\nb"), el("span", pre, "c\n\nd"))));
  assert.equal(htmlNodeToMarkdown(body), "- a\n  bc\n\n  d");
});

test("pre-line keeps line breaks but collapses spaces", () => {
  const body = el("body", el("div", { style: "white-space:pre-line" }, el("b", "Note"), el("br"), el("br"), "    run  fast\n  next"));
  assert.equal(htmlNodeToMarkdown(body), "**Note**\n\nrun fast\nnext");
});

test("pre-line keeps runs of blank lines", () => {
  const body = el("body", el("div", { style: "white-space:pre-line" }, el("b", "Code"), '\nmessage = """first\n\n\nfourth"""'));
  assert.equal(htmlNodeToMarkdown(body), '**Code**\nmessage = """first\n\n\nfourth"""');
});

test("long whitespace runs convert in linear time", () => {
  const run = (ch: string) => `a${ch.repeat(60_000)}b`;
  const bodies = [
    el("body", el("p", el("b", "x"), run(" "))),
    el("body", el("div", { style: "white-space:pre-wrap" }, el("b", run(" ")))),
    el("body", el("table", el("tr", el("td", { style: "white-space:pre-wrap" }, run(" ")), el("td", run("\u00a0"))))),
    el("body", el("div", { style: "white-space:pre-wrap" }, el("b", "a\n\n".repeat(20_000)))),
  ];
  const start = cpuNow();
  for (const body of bodies) htmlNodeToMarkdown(body);
  const plain = run(" ");
  richPasteMarkdown({ types: ["text/html"], getData: (type: string) => (type === "text/html" ? "<b>x</b>" : plain) }, () => el("body", el("b", "q")));
  for (const open of ["<input ", "<li "]) {
    const repeated = open.repeat(20_000);
    assert.equal(richPasteMarkdown(clipboard(repeated, "x"), () => assert.fail("unclosed tag should not parse")), null);
  }
  assert.ok(cpuNow() - start < 1000);
});

test("layout non-breaking spaces in preformatted spans become spaces", () => {
  const body = el("body", el("div", { style: "white-space:pre-wrap" }, el("b", "Run"), ":\nx\u00a0=\u00a01"));
  assert.equal(htmlNodeToMarkdown(body), "**Run**:\nx = 1");
});

test("a non-breaking space inside inline code is kept as data", () => {
  const body = el("body", el("p", el("b", "Check:"), " ", el("code", "ord('\u00a0') == 160")));
  assert.equal(htmlNodeToMarkdown(body), "**Check:** `ord('\u00a0') == 160`");
});

test("emphasis closes and reopens around preserved paragraph breaks", () => {
  const body = el("body", el("div", { style: "white-space:pre-wrap" }, el("b", "first\n\nsecond"), " tail"));
  assert.equal(htmlNodeToMarkdown(body), "**first**\n\n**second** tail");
});

test("splitting emphasis across a preserved blank-line run leaks no marker", () => {
  const body = el("body", el("b", { style: "white-space:pre-line" }, "first\n\n\nsecond"));
  assert.equal(htmlNodeToMarkdown(body), "**first**\n\n\n**second**");
});

test("a non-breaking space in inline code inside a table cell is kept", () => {
  const body = el("body", el("table", el("tr", el("th", "k")), el("tr", el("td", el("code", "ord(' ')")))));
  assert.equal(htmlNodeToMarkdown(body), "| k |\n| --- |\n| `ord(' ')` |");
});

test("random nested markup never leaks internal markers", () => {
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  const pick = <T>(items: T[]) => items[Math.floor(rnd() * items.length)];
  const atoms = ["a", " ", "  ", "\n", "\n\n", "\n\n\n", "\t", " ", "    x", "`", "|", "*"];
  const styles = ["", "white-space:pre-wrap", "white-space:pre-line", "white-space:normal", "font-weight:700", "font-style:italic"];
  const tags = ["b", "i", "s", "span", "p", "div", "code", "a", "br", "ul", "li", "table", "tr", "td", "caption", "pre", "blockquote", "h2", "input"];
  const gen = (depth: number): Child => {
    if (depth <= 0 || rnd() < 0.3) return Array.from({ length: 1 + Math.floor(rnd() * 3) }, () => pick(atoms)).join("");
    const tag = pick(tags);
    if (tag === "input") return el("input", { type: "checkbox", disabled: "", ...(rnd() < 0.5 ? { checked: "" } : {}) });
    const attrs: Record<string, string> = { style: pick(styles), href: "https://x.com" };
    if (tag === "li" && rnd() < 0.3) Object.assign(attrs, { role: "checkbox", "aria-checked": rnd() < 0.5 ? "true" : "false" });
    return el(tag, attrs, ...Array.from({ length: Math.floor(rnd() * 4) }, () => gen(depth - 1)));
  };
  for (let i = 0; i < 3000; i++) {
    const out = htmlNodeToMarkdown(el("body", gen(5)));
    assert.doesNotMatch(out, /[\u0001-\u0007\u000e-\u0010]/);
  }
});

test("emphasis around a code block never enters the code", () => {
  const body = el("body", el("del", el("p", "before"), el("pre", el("code", "x = 1\n\ny = 2")), el("p", "after")));
  assert.equal(htmlNodeToMarkdown(body), "~~before~~\n\n```\nx = 1\n\ny = 2\n```\n\n~~after~~");
});

test("preserved text starting with a backtick still splits emphasis at paragraphs", () => {
  const body = el("body", el("b", { style: "white-space:pre-wrap" }, "`x`\n\nsecond"));
  assert.equal(htmlNodeToMarkdown(body), "**`x`**\n\n**second**");
});

test("internal marker characters in copied text are dropped", () => {
  const body = el("body", el("p", el("b", "a\u0002b"), el("code", "c\u0003d")), el("pre", "e\u0004f\u0005"));
  assert.equal(htmlNodeToMarkdown(body), "**ab**`cd`\n\n```\nef\n```");
});

test("list items and table cells that reset white-space collapse their text", () => {
  const body = el(
    "body",
    el("ul", { style: "white-space:pre-wrap" }, el("li", { style: "white-space:normal" }, "first\n    second")),
    el("table", { style: "white-space:pre-wrap" }, el("tr", el("th", "k")), el("tr", el("td", { style: "white-space:normal" }, el("b", "a\n    b")))),
  );
  assert.equal(htmlNodeToMarkdown(body), "- first second\n\n| k |\n| --- |\n| **a b** |");
});

test("a preserved link label is split into one link per paragraph", () => {
  const body = el("body", el("a", { href: "https://x.com", style: "white-space:pre-wrap" }, "first\n\nsecond"));
  assert.equal(htmlNodeToMarkdown(body), "[first](https://x.com)\n\n[second](https://x.com)");
});

test("a link around only a code block keeps its destination", () => {
  const body = el("body", el("a", { href: "https://x.com/s.py" }, el("pre", "x = 1")));
  assert.equal(htmlNodeToMarkdown(body), "```\nx = 1\n```\n\nhttps://x.com/s.py");
});

test("table section and row white-space resets reach their cells", () => {
  const body = el(
    "body",
    el("table", { style: "white-space:pre-wrap" }, el("tbody", { style: "white-space:normal" }, el("tr", el("th", "k")), el("tr", el("td", el("b", "a    b"))))),
  );
  assert.equal(htmlNodeToMarkdown(body), "| k |\n| --- |\n| **a b** |");
});

test("code lines drawn as blocks keep their line breaks", () => {
  const code = "```python\na = 1  # x\n\n\nb = 2\n```";
  const pre = (...lines: Child[]) => el("body", el("pre", { class: "language-python" }, el("code", ...lines)));
  for (const [tag, attrs] of [
    ["span", { class: "block before:w-6" }],
    ["span", { class: "line" }],
    ["span", { style: "color: red; display: block;" }],
    ["div", {}],
    ["li", {}],
    ["tr", {}],
  ] as [string, Record<string, string>][]) {
    const line = (...kids: Child[]) => el(tag, attrs, ...kids);
    const lines = [line(el("span", "a = 1"), "  # x"), line("\n"), line("\n"), line("b = 2")];
    assert.equal(htmlNodeToMarkdown(pre(...lines)), code, `${tag} ${JSON.stringify(attrs)}`);
    const spaced = [line("a = 1  # x"), "\n", line(), "\n", line(), "\n", line("b = 2"), "\n"];
    assert.equal(htmlNodeToMarkdown(pre(...spaced)), code, `${tag} with line breaks between`);
  }
  assert.equal(htmlNodeToMarkdown(pre(el("div", "a = 1"), el("div", el("br")), el("div", "b = 2"), "c = 3")), "```python\na = 1\n\nb = 2\nc = 3\n```");
  const added = [el("span", { class: "token prefix" }, "+"), el("span", { class: "token inserted line" }, "a = "), el("span", { style: "display: inline-block" }, "1")];
  assert.equal(htmlNodeToMarkdown(pre(...added)), "```python\n+a = 1\n```");
});
