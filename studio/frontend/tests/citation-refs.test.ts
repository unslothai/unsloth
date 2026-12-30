// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { Element, Root } from "hast";

import {
  CITATION_REF_TAG,
  rehypeCitationRefs,
  rememberCitedReply,
  supportingSentence,
  withoutCitationMarkers,
  withoutSourceMarks,
} from "../src/components/assistant-ui/citation-refs.ts";
import {
  citationsByNumber,
  numberedCitations,
} from "../src/components/assistant-ui/citation-utils.ts";

const el = (tagName: string, ...children: (Element | string)[]): Element => ({
  type: "element",
  tagName,
  properties: {},
  children: children.map((child) =>
    typeof child === "string" ? { type: "text", value: child } : child,
  ),
});

function run(numbers: number[], ...children: (Element | string)[]): Root {
  const tree: Root = { type: "root", children: [el("p", ...children)] };
  (
    rehypeCitationRefs as unknown as (options: { numbers: number[] }) => (
      tree: Root,
    ) => void
  )({ numbers })(tree);
  return tree;
}

function show(node: Root | Element): string {
  return node.children
    .map((child) => {
      if (child.type === "text") return child.value;
      if (child.type !== "element") return "";
      return child.tagName === CITATION_REF_TAG
        ? `{${child.properties.number}}`
        : `<${child.tagName}>${show(child)}`;
    })
    .join("");
}

test("passage numbers become links; other brackets, code and links stay", () => {
  for (const [written, shown] of [
    ["It costs 5 【source:1】【source:2】.", "It costs 5{1}{2}."],
    ["It costs 5【source:2】", "It costs 5{2}"],
    ["It costs 5 [1, 2].", "It costs 5 [1, 2]."],
    ['It costs 5 [id="1"].', 'It costs 5 [id="1"].'],
    ["It costs 5 (chunk id: 2).", "It costs 5 (chunk id: 2)."],
    [
      "In 2024 [7] it rose, a[0], [1, 9], [note]",
      "In 2024 [7] it rose, a[0], [1, 9], [note]",
    ],
  ] as const) {
    assert.equal(show(run([1, 2], written)), `<p>${shown}`);
  }
  assert.equal(
    show(run([1], el("code", "x[1]"), el("a", "[1]"), " here 【source:1】.")),
    "<p><code>x[1]<a>[1] here{1}.",
  );
});

test("the sentence that backs a claim is picked from the passage", () => {
  const passage =
    "Basic costs 5 dollars. Team costs 18 dollars.\nLunch is at noon.";
  assert.equal(
    supportingSentence("The Team plan is 18 dollars.", passage),
    "Team costs 18 dollars.",
  );
  assert.equal(supportingSentence("Cats sleep a lot", passage), null);
});

const PASSAGES = [
  {
    number: 4,
    text: "The Falcon speaker has a mass of 495 grams with the strap attached. A full charge gives 14 hours.",
  },
  {
    number: 5,
    text: "Faults on the Harbor are repaired free of charge for 40 months from purchase.",
  },
];

test("similar wording never creates a citation", () => {
  for (const passage of PASSAGES) {
    assert.equal(withoutSourceMarks(passage.text, PASSAGES), passage.text);
    assert.equal(show(run([4, 5], passage.text)), "<p>" + passage.text);
  }
  for (const text of [
    "The documents do not say how long the Falcon speaker is under guarantee.",
    "Faults on the Harbor are not repaired free of charge for 40 months from purchase.",
    "Faults on the Harbor are repaired free of charge for 99 months from purchase, for 40 months from purchase.",
    "```\nFalcon speaker mass 495 grams strap attached\n```",
    "Run this:\n\n    Falcon speaker mass 495 grams strap attached",
    "| Falcon speaker | mass 495 grams | strap attached |",
  ]) {
    assert.equal(withoutSourceMarks(text, PASSAGES), text);
  }
});

test("read aloud leaves out citations, and only in replies that have them", () => {
  const reply = "It weighs 495 g 【source:2】.";
  assert.equal(withoutCitationMarkers(reply), reply);
  rememberCitedReply(reply, [1, 2]);
  assert.equal(withoutCitationMarkers(reply), "It weighs 495 g.");
  assert.equal(
    withoutCitationMarkers("The output is [2]."),
    "The output is [2].",
  );
});

test("a number that two searches of an old reply share names no passage", () => {
  const search = (...rows: [number, string][]) => ({
    type: "tool-call",
    toolName: "search_knowledge_base",
    result: `passages\n__RAG_SOURCES__:${JSON.stringify(
      rows.map(([citationId, chunkId]) => ({
        citationId,
        chunkId,
        filename: "a.md",
        text: chunkId,
      })),
    )}`,
  });
  const numbers = (...parts: ReturnType<typeof search>[]) => [
    ...citationsByNumber(numberedCitations(parts)).keys(),
  ];
  assert.deepEqual(
    numbers(search([1, "a"], [2, "b"], [3, "c"]), search([1, "d"], [2, "b"])),
    [2, 3],
  );
  assert.deepEqual(numbers(search([1, "a"]), search([2, "d"])), [1, 2]);
});

const LEASE = [1, 2, 3].map((number) => ({ number, text: "The rent is due on the 5th." }));

test("a copied reply loses its source marks", () => {
  for (const [written, copied] of [
    ["The rent is $950 【source:1】, the deposit $1,200 【source:2】.", "The rent is $950, the deposit $1,200."],
    ["Use $x$ 【source:1】$y$ and $a$【source:2】$b$.", "Use $x$ $y$ and $a$ $b$."],
    ["Pay 【source:1】$25.", "Pay $25."],
    ["Either £1,200 【source:1】 or £1,500 【source:2】.", "Either £1,200 or £1,500."],
    ["**£950 【source:1】** and *due* 【source:2】\n\n- the 5th【source:3】", "**£950** and *due*\n\n- the 5th"],
    ["Write to a@b.example 【source:1】【source:2】. Bye 【source:1】【source:2】.", "Write to a@b.example. Bye."],
    ["Bills 【source:1】 are yours (see 【source:2】).", "Bills are yours (see)."],
    ["\\(x^2\\) is \\[y\\] 【source:1】. It costs $5 【source:2】.", "\\(x^2\\) is \\[y\\]. It costs $5."],
    ["Due 【source:1】  \nand £25 【source:2】\r\nlate.", "Due  \nand £25\r\nlate."],
    ["| Rent |\n| --- |\n| £950 【source:1】 |", "| Rent |\n| --- |\n| £950 |"],
    ["Bins 【source:1】free, 家賃【source:2】です", "Bins free, 家賃です"],
    ["The rent【source:1】is due 【source:2】_every Friday_.", "The rent is due _every Friday_."],
    ["The rent【source:1】**is** due【source:2】[today](/lease).", "The rent **is** due [today](/lease)."],
    ["The **rent**【source:1】is £950【source:1】per month.", "The **rent** is £950 per month."],
    ["The [rent](/lease)【source:1】is due.", "The [rent](/lease) is due."],
    ["[rent](/Rent_(musical))【source:1】is due.", "[rent](/Rent_(musical)) is due."],
    ["**Rent 【source:1】**[details](/lease)", "**Rent** [details](/lease)"],
    ["**Rent 【source:1】**_is due_.", "**Rent** _is due_."],
    ["A fee 【source:1】<b>must</b> be paid.", "A fee <b>must</b> be paid."],
    ["A <b>fee 【source:1】</b>must be paid.", "A <b>fee</b> must be paid."],
    ["The Café【source:1】is open. Miete【source:2】überweisen.", "The Café is open. Miete überweisen."],
    ["A fee 【source:1】**must** be paid. See 【source:2】`fees`.", "A fee **must** be paid. See `fees`."],
    ["Pay the rent【source:1】.The fee is £25【source:2】.", "Pay the rent.The fee is £25."],
    ["£950 【source:1】 [9]. £25 [9] 【source:2】. Due ([9]【source:1】【source:2】).", "£950 [9]. £25 [9]. Due ([9])."],
    ["<b>Rent 【source:1】</b>, the <code> tag 【source:2】.", "<b>Rent</b>, the <code> tag."],
    ["The fee【source:1】【source:2】is due.", "The fee is due."],
    ["Rent is £950 (【source:1】). Due (【source:1】, 【source:2】) on Friday.", "Rent is £950. Due on Friday."],
    ["<div>The <b>rent</b>【source:1】is due 【source:2】<i>now</i>.</div>", "<div>The <b>rent</b> is due <i>now</i>.</div>"],
    ["<div>Revenue < £1m 【source:1】.</div>", "<div>Revenue < £1m.</div>"],
    ["<div>A <b>fee 【source:1】</b>must be paid.</div>", "<div>A <b>fee</b> must be paid.</div>"],
    ["<div>Rent is £950 【source:1】.</div>", "<div>Rent is £950.</div>"],
    ["<div>\n<code>【source:1】</code> Due 【source:2】.\n</div>", "<div>\n<code>【source:1】</code> Due.\n</div>"],
    ["It costs 5【source:1】, 【source:2】. Pay【source:1】; 【source:2】now.", "It costs 5. Pay now."],
    ["A <code>b</code> c 【source:1】, <code>d</code>.", "A <code>b</code> c, <code>d</code>."],
  ])
    assert.equal(withoutSourceMarks(written, LEASE), copied);
});

test("a copied reply keeps numbers that are no source marks", () => {
  for (const kept of [
    "Run `sys.argv[1]`.",
    "```python\nx = a[1]\n```",
    "Set argv[1] to 5.",
    "$A[1] = 3$ and $\\sqrt[3]{8}$",
    "$$\nM[1] + M[2]\n$$",
    "\\(v[1]\\)",
    "[1](https://a.example) and [the page [2]](https://b.example)",
    "https://a.example/?q=[1]",
    "See [1].\n\n[1]: https://a.example",
    "Under clause [7].",
    "Open report[1].pdf, report[2].PDF or Müllplan-2024[1].docx.",
    "Open report[1].Pdf or backup[1].7z.",
    "Open lease [1].pdf.",
    "Set thresholds = [1, 2];",
    "matrix = [[0.5, 0.5], [1, 2]]",
    `labels = ["1"]; return ['2'];`,
    "values = ([1, 2]); array = np.array([1,2])",
    "values = np.array([1, 2], dtype=int); plot(x, [1, 2]);",
    "print(values[1], values[2])",
    "Set coords[1, 2] += 20.",
    "Use values[1] + values[2] for the total. Return x[1] * y[2].",
    "if values[1] != 0: return values[1] // 2 + (values[2] << 2)",
    "Set coords[1] = 20. Then coords[1] += 20 and coords[2] *= 3.",
    "Under clauses [7], [8] and [1, 9].",
    "Read grid[1][9].",
    "| No. | Rule |\n| --- | --- |\n| [1] | Noise |",
    "| Files |\n| --- |\n| [1] lease.pdf<br>[2] rota.pdf |",
    "[2] lease.pdf\n1. [3] rota.pdf",
    "Paid[^1].\n\n[^1]: By bank.",
    "Use <code>argv[1]</code>, <CODE class=\"x\">**b[2]**</CODE> or <pre>c[1]</pre>.",
    "Use <code>a[1] + <code>b[1]</code> + c[1]</code>.",
    'See <a href="https://a.example">page [1]</a>.',
    "| Name |\n| --- |\n| <code>argv[1]</code> |",
    "~~[1]~~\n\nPay by Friday.",
  ])
    assert.equal(withoutSourceMarks(`${kept}\n\nDue on the 5th 【source:2】.`, LEASE), `${kept}\n\nDue on the 5th.`);
  const rules = [{ number: 1, text: "[1] Quiet hours start at 22:00.\n[2] The door stays shut." }, LEASE[1]];
  assert.equal(withoutSourceMarks("Clauses [1], [2] govern the rent 【source:1】.", rules), "Clauses [1], [2] govern the rent.");
  assert.equal(withoutSourceMarks("Clauses [1, 2] govern the rent 【source:1】.", rules), "Clauses [1, 2] govern the rent.");
  assert.equal(withoutSourceMarks("Rule [1] covers noise 【source:1】.", rules), "Rule [1] covers noise.");
  assert.equal(withoutSourceMarks("Clause [1].", []), "Clause [1].");
  assert.equal(withoutSourceMarks("Try 【source:1】. Use `values[2]", LEASE), "Try. Use `values[2]");
  const code = [{ number: 1, text: 'Read argv[1], grid[1], grid[1][2] and row["1"].' }, LEASE[1]];
  assert.equal(withoutSourceMarks('return row["1"]; 【source:1】', code), 'return row["1"];');
  assert.equal(withoutSourceMarks("資料【source:1】です。 Run 【source:1】 now.", code), "資料です。 Run now.");
  assert.equal(
    withoutSourceMarks("Read argv[1]【source:2】. Use grid[1][2]【source:1】.", code),
    "Read argv[1]. Use grid[1][2].",
  );
  assert.equal(withoutSourceMarks("$$5 \\[ w[1] \\]\n", LEASE), "$$5 \\[ w[1] \\]\n");
});

test("read aloud drops the marks of a reply split by a tool call", () => {
  const parts = ["Rent is £950 【source:1】.", "The deposit is £1,200 【source:2】."];
  parts.forEach((part) => rememberCitedReply(part, [1, 2]));
  assert.equal(withoutCitationMarkers(parts.join("\n\n")), "Rent is £950.\n\nThe deposit is £1,200.");
});

test("explicit passage references preserve unrelated numbers and protected Markdown", () => {
  const sources = [{ number: 1, text: "Rent" }];
  const raw = "Rent is £950 【source:1】. See rule [1], argv[1], [1](url), $x[1]$ and `【source:1】`. 【source:9】";
  const expected = raw.replace(" 【source:1】.", ".");
  assert.equal(withoutSourceMarks(raw, sources), expected);
  assert.equal(withoutCitationMarkers(raw, [1]), expected);
  assert.equal(show(run([1], "See rule [1]. Rent 【source:1】.")), "<p>See rule [1]. Rent{1}.");
  assert.equal(withoutSourceMarks("Rent 【source:", sources), "Rent 【source:");
  assert.equal(withoutSourceMarks(raw, [{ number: 2, text: "" }]), raw);
});
