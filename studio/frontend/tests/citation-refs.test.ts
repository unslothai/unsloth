// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { Element, Root } from "hast";

import {
  CITATION_REF_TAG,
  addMissingCitations,
  rehypeCitationRefs,
  supportingSentence,
  withoutSourceMarks,
} from "../src/components/assistant-ui/citation-refs.ts";
import {
  citationsByNumber,
  numberedCitations,
} from "../src/components/assistant-ui/citation-utils.ts";
import { markdownToSpeechText } from "../src/features/chat/utils/speech-text.ts";
import { holdBackSourceMark, readableSourceMarks } from "../src/lib/source-marks.ts";

const el = (tagName: string, ...children: (Element | string)[]): Element => ({
  type: "element",
  tagName,
  properties: {},
  children: children.map((child) =>
    typeof child === "string" ? { type: "text", value: child } : child,
  ),
});

const cite = rehypeCitationRefs as unknown as (options: {
  numbers: number[];
  bracketed?: boolean;
}) => (tree: Root) => void;

function run(numbers: number[], ...children: (Element | string)[]): Root {
  const tree: Root = { type: "root", children: [el("p", ...children)] };
  cite({ numbers })(tree);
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
    ["It costs 5 [source:2].", "It costs 5{2}."],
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

test("a reply without numbers gets only the ones it plainly comes from", () => {
  assert.equal(
    addMissingCitations(
      "The Falcon speaker has a mass of 495 grams. A full charge gives 14 hours.\nFaults on the Harbor are repaired free for 40 months.",
      PASSAGES,
    ),
    "The Falcon speaker has a mass of 495 grams. A full charge gives 14 hours. 【source:4】\nFaults on the Harbor are repaired free for 40 months. 【source:5】",
  );
  assert.match(
    addMissingCitations(
      "- Speakers\n    - The Falcon speaker has a mass of 495 grams.",
      PASSAGES,
    ),
    /grams\. 【source:4】$/,
  );
  for (const [open, close] of [
    ["`", "`"],
    ["[", "](/a)"],
  ]) {
    const text = `Intro.\n${open}The Falcon speaker has a mass of 495 grams. Falcon grams${close}.`;
    assert.equal(addMissingCitations(text, PASSAGES), `${text} 【source:4】`);
  }
  for (const text of [
    "The documents do not say how long the Falcon speaker is under guarantee.",
    "Faults on the Harbor are not repaired free of charge for 40 months from purchase.",
    "Faults on the Harbor are repaired free of charge for 99 months from purchase, for 40 months from purchase.",
    "```\nFalcon speaker mass 495 grams strap attached\n```",
    "Run this:\n\n    Falcon speaker mass 495 grams strap attached",
    "| Falcon speaker | mass 495 grams | strap attached |",
  ]) {
    assert.equal(addMissingCitations(text, PASSAGES), text);
  }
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
    assert.equal(withoutSourceMarks(written), copied);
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
    assert.equal(withoutSourceMarks(`${kept}\n\nDue on the 5th 【source:2】.`), `${kept}\n\nDue on the 5th.`);
  assert.equal(withoutSourceMarks("Clauses [1], [2] govern the rent 【source:1】."), "Clauses [1], [2] govern the rent.");
  assert.equal(withoutSourceMarks("Clauses [1, 2] govern the rent 【source:1】."), "Clauses [1, 2] govern the rent.");
  assert.equal(withoutSourceMarks("Rule [1] covers noise 【source:1】."), "Rule [1] covers noise.");
  assert.equal(withoutSourceMarks("Clause [1]."), "Clause [1].");
  assert.equal(withoutSourceMarks("Try 【source:1】. Use `values[2]"), "Try. Use `values[2]");
  assert.equal(withoutSourceMarks('return row["1"]; 【source:1】'), 'return row["1"];');
  assert.equal(withoutSourceMarks("資料【source:1】です。 Run 【source:1】 now."), "資料です。 Run now.");
  assert.equal(
    withoutSourceMarks("Read argv[1]【source:2】. Use grid[1][2]【source:1】."),
    "Read argv[1]. Use grid[1][2].",
  );
  assert.equal(withoutSourceMarks("$$5 \\[ w[1] \\]\n"), "$$5 \\[ w[1] \\]\n");
});

test("read aloud drops the marks of every part of a reply", () => {
  assert.equal(
    markdownToSpeechText("Rent is £950 【source:1】.\n\nThe deposit is £1,200 【source:2】. See rule [1]."),
    "Rent is £950.\nThe deposit is £1,200. See rule [1].",
  );
});

test("a mark never reaches the reader as written", () => {
  const raw = "Rent is £950 【source:1】. See rule [1], argv[1], [1](url), $x[1]$ and `【source:1】`. 【source:9】";
  assert.equal(
    withoutSourceMarks(raw),
    "Rent is £950. See rule [1], argv[1], [1](url), $x[1]$ and `【source:1】`.",
  );
  assert.equal(withoutSourceMarks("Rent 【source:"), "Rent 【source:");
  assert.equal(show(run([1], "See rule [1]. Rent 【source:1】, 【source:9】.")), "<p>See rule [1]. Rent{1}, [9].");
  assert.equal(show(run([], "Rent 【source:2】.")), "<p>Rent [2].");
  assert.equal(readableSourceMarks("Rent 【source:12】."), "Rent [12].");
  for (const part of ["【", "【sour", "【source:", "【source:12"])
    assert.equal(holdBackSourceMark("Rent " + part), "Rent");
  for (const kept of ["Rent", "Rent 【note", "Rent 【source:1】"]) assert.equal(holdBackSourceMark(kept), kept);
});

test("a reply saved before the source mark keeps its buttons", () => {
  const tree: Root = { type: "root", children: [el("p", "Rent [1, 2]. Fee (chunk id: 2). See [9] and ", el("code", "x[1]"))] };
  cite({ numbers: [1, 2], bracketed: true })(tree);
  assert.equal(show(tree), "<p>Rent{1}{2}. Fee{2}. See [9] and <code>x[1]");
});

test("an amount the passage gives to something else is not cited", () => {
  const cited = (claim: string, ...texts: string[]) =>
    addMissingCitations(claim, texts.map((text, i) => ({ number: i + 1, text }))).slice(claim.length);
  const basic = "The Basic plan costs $45 per month.";
  const wrong = "The Basic plan costs $25 per month. The Family plan costs $45 per month.";
  const swapped = "The Family plan costs $45 per month. The Basic plan costs $25 per month.";
  const paraphrase = "The Basic plan price is $45 per month.";
  assert.equal(cited(basic, wrong, paraphrase), cited(basic, "", paraphrase));
  assert.equal(cited(basic, paraphrase, wrong), cited(basic, paraphrase));
  const family = "The Family plan costs $45 per month.";
  assert.equal(cited(basic, wrong.replace("month.", "month with no setup fee."), family), "");
  assert.equal(cited(basic, family, wrong), "");
  const rejected = "The Basic plan costs $25 per month with no setup fee. Family costs $45.";
  for (const text of [
    "The Basic plan includes 10 seats. " + family,
    "The Basic plan costs $45 per year.",
    "The Basic plan costs €45 per month.",
    "The Basic plan costs $25 per month. It does not cost $45 per month.",
    "The Basic plan costs $25 per month, while Family costs $45 per month.",
    "The Basic plan includes 45 seats and costs $25 per month.",
    "The Basic plan costs $45 per year and includes 100 API calls per month.",
    "The Basic plan costs $45 per year and includes monthly reports.",
    "The Basic plan used to cost $45 per month.",
    "The Basic plan costs $45 per quarter.",
    "The Basic plan costs $45 per user per month.",
    "The Basic Plus plan costs $45 per month.",
    "The Family subscription with Basic plan features costs $45 per month.",
    "The Basic plan costs $45. That is its annual price. The Family plan costs $10 per month.",
    "The Basic plan costs $45 or more per month.",
    "The Basic plan costs $45+ per month.",
    "The Basic plan costs from $45 per month.",
    "The Basic plan costs $45 more per month.",
    "The Basic plan costs A$45 per month.",
    "The Basic plan cost ≠ $45 per month.",
    "The Basic plan has $45 per month.",
    "The Basic plan includes 45 API calls. The Basic plan costs $25 per month.",
    "“The Basic plan costs $45 per month.” This is incorrect. The actual monthly price is $25.",
    "The Basic plan costs -$45 per month.",
    "The Basic plan costs − $45 per month.",
    "The Basic plan will cost $45 per month. Its current price is $25 per month.",
    "Is the Basic plan price $45 per month? No, it costs $60 per month.",
    "The Basic plan costs an additional $45 per month. The total monthly cost is $70.",
    "The Basic plan costs $45 as a one-time setup fee. Add-ons are billed per month.",
    "For $45 per month, the Family plan includes all that the Basic plan costs.",
    "The Basic plan includes 45 seats. The Basic plan costs $45K per month.",
    "The Family plan, an upgrade from the Basic plan, costs $45 per month.",
  ])
    assert.equal(cited(basic, rejected, text), "", text);
  assert.equal(cited(basic, rejected, "The Basic plan includes 10 seats. " + family, basic), " 【source:3】");
  assert.equal(cited("The Basic plan does not cost $45 per month.", "The Basic plan costs $25 per month. The Family plan does not cost $45 per month."), " 【source:1】");
  for (const sign of ["<", ">", "~"])
    assert.equal(
      cited(`The response latency is ${sign}45 ms.`, "The response latency is 60 ms. The request latency is 45 ms.", "The response latency is 45 ms."),
      " 【source:1】",
    );
  const euros = (text: string) => text.replace(/\$(\d+)/g, "$1 €");
  assert.equal(cited(euros(basic), euros(rejected), euros(basic).replace("€", "£")), "");
  assert.equal(cited(euros(basic), euros(rejected), euros(paraphrase)), " 【source:2】");
  const charge = "Alice charges Bob $45 per hour.";
  assert.equal(cited(charge, "Alice charges Bob $25 per hour without a contract. Carol charges $45.", "Bob charges Alice $45 per hour."), "");
  assert.equal(cited("Alice charges $45 per hour.", "Alice charges $25 per hour without a contract. Carol charges $45.", "Alice is charged $45 per hour."), "");
  const both = "The Basic subscription plan costs $10 and includes 10 seats.";
  assert.equal(cited(both, both.replace("10 seats", "5 seats"), both.replace("10 seats", "seats")), " 【source:1】");
  assert.equal(cited("Our Basic plan costs $45 per month.", rejected.replace("The Basic", "Our Basic"), "Your Basic plan costs $45 per month."), "");
  const lucas = "Lucas earns $45 per hour.";
  assert.equal(cited(lucas, "Lucas earns $25 per hour without a contract. Alice earns $45.", lucas.replace("Lucas", "Luca")), "");
  const ratio = "The product cost is 45% of the price.";
  assert.equal(cited(ratio, "The product cost is 25% of the price without shipping. The delivery cost is 45%.", "The product price is 45% of the cost."), "");
  assert.equal(
    cited("The savings bond pays $100 interest cost.", "The savings bond pays $50 interest cost with no fee. The other bond pays $100.", "The $100 savings bond pays interest cost."),
    "",
  );
  for (const [name, alike] of [["नीता", "नीति"], ["S-Class", "A-Class"]] as const) {
    const named = (text: string) => text.replace("Basic", name);
    assert.equal(cited(named(basic), named(rejected), basic.replace("Basic", alike), named(basic)), " 【source:3】");
  }
  const perGb = "The Basic plan costs $0.15 per GB.";
  for (const other of [perGb.replace("GB", "Gb"), perGb.replace("GB", "GB/s"), perGb.replace("$", "-US$")])
    assert.equal(cited(perGb, "The Basic plan costs $0.10 per GB with no setup fee. Family costs $0.15.", other, perGb), " 【source:3】");
  const costPlus = "The Cost Plus plan costs $45 per month.";
  assert.equal(cited(costPlus, rejected.replace("Basic", "Cost Plus"), costPlus.replace("Cost ", "") + " " + costPlus.replace("45", "25")), "");
  const owed = "The Acme contractor is charged $45 per hour.";
  assert.equal(cited(owed, "The Acme contractor is charged $25 per hour without a contract. The Harbor contractor is charged $45.", owed.replace("is ", "")), "");
  const costco = "The Costco membership costs $45 per year.";
  assert.equal(cited(costco, "The Costco membership costs $25 per year with no setup fee. The PriceSmart membership is $45.", costco.replace("Costco", "PriceSmart")), "");
  const plus = "The Basic Plus plan costs $45 per month.";
  assert.equal(cited(plus, rejected.replace("Basic", "Basic Plus"), plus.replace("45", "60") + " " + basic), "");
  const acme = (text: string) => text.replaceAll("The ", "The Acme ");
  assert.equal(cited(acme(basic), acme(rejected), acme(family)), "");
  assert.equal(cited(acme(basic), acme(rejected), acme(paraphrase)), " 【source:2】");
  assert.equal(cited(basic, rejected, paraphrase), " 【source:2】");
  assert.equal(cited(basic, rejected, "The Basic plan's cost is $45 per month."), " 【source:2】");
  assert.equal(
    cited("The Basic plan costs 45 dollars per month.", "The Basic plan costs 25 dollars for the first month. It costs $45 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(
    cited("The Basic plan costs 45 US dollars per month.", "The Basic plan costs 25 US dollars per month initially. The Basic plan costs $45 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(cited("The Falcon cable is 100 m long.", "The Falcon cable is 100m long. The Harbor cable is 100 m long."), " 【source:1】");
  assert.equal(
    cited("The $lookup stage reads 45 documents.", "The $lookup stage reads 25 documents initially. It reads 45 documents after initialization."),
    " 【source:1】",
  );
  assert.equal(cited("The Basic plan costs about $45 per month.", "The Basic plan costs $44.99 per month. The Family plan costs $45 per month."), " 【source:1】");
  assert.equal(
    cited("The Basic instance's per-minute equivalent cost is $1.", "The Basic instance's hourly cost is $60. The Family instance's per-minute equivalent cost is $1."),
    " 【source:1】",
  );
  assert.equal(
    cited("The Basic plan costs 4500 JPY per month.", "The Basic plan costs 2500 JPY per month initially. The Basic plan costs ¥4500 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(
    cited("The USD transfer takes 3 days internationally.", "The USD transfer takes 2 days domestically. It takes 3 days internationally."),
    " 【source:1】",
  );
  assert.equal(
    cited("The Basic plan costs 45 British pounds per month.", "The Basic plan costs 25 British pounds for the first month. The Basic plan costs £45 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(cited("The monthly rent is 4500 rupees.", "The monthly rent is 2500 rupees initially. The monthly rent is ₹4500 thereafter."), " 【source:1】");
  assert.equal(cited("The monthly rent is ฿4500.", "The monthly rent is ฿2500 initially. The monthly rent is 4500 baht thereafter."), " 【source:1】");
  assert.equal(
    cited("The crate weighs 45 pounds with its pallet.", "The crate weighs 25 pounds empty. The crate weighs 45 lb with its pallet."),
    " 【source:1】",
  );
  assert.equal(
    cited("The Basic plan has a monthly discount of 10%.", "The Basic plan has a monthly fee of 15%. The Family plan has a monthly fee of 10%.", "The Basic plan has a monthly discount of 10 percent."),
    " 【source:2】",
  );
  const terse = "The Basic plan costs $25. Family costs $45 per month.";
  for (const text of [wrong, swapped, terse, wrong.replace("The Family", "After May the Family"), wrong.replace("costs", "currently costs")]) {
    assert.equal(cited(basic, text), "");
    assert.equal(cited(basic, text, basic), " 【source:2】");
    assert.equal(cited(basic, basic, text), " 【source:1】");
  }
  assert.equal(cited("The Family plan costs $45 per month.", wrong), " 【source:1】");
  assert.equal(cited("The Basic plan costs $25 per month and Family costs $45.", wrong), " 【source:1】");
  for (const text of [
    "The Basic plan costs $25 for the first month. After that, the same plan costs $45 per month.",
    "The Basic plan includes 100 API calls per month. It costs $45 per month.",
    "Before May the Basic plan costs $25 per month. The current monthly price of the Basic plan is $45.",
    "The Basic plan costs $25 for the first month. After that it costs $45 per month.",
    "The Basic plan costs $25 for the first month. After that, its price is $45 per month.",
    "The Basic plan costs $25 for the first month. Regular price: $45 per month.",
    "The Basic plan costs $25 for the first month. On renewal the plan costs $45 per month.",
    "The Basic plan costs $25 for the first month. After the first month the plan costs $45 per month.",
    "The Basic plan costs $25 for the first month. From the second month, the plan costs $45 per month.",
  ])
    assert.equal(cited(basic, text), " 【source:1】");
  for (const text of [
    "The monthly cost of the Family plan is $25. The Basic plan costs $45 per month.",
    "The Basic plan includes 100 API calls monthly. The Basic plan costs $45 per month.",
    "The previous monthly cost of the Basic plan was $25. The current monthly cost is $45.",
    "The monthly cost of the Basic plan is $25 for the first month. The monthly price for Basic is $45 thereafter.",
    "The setup cost of the Basic plan is $25. The subscription price for the Basic plan is $45 per month.",
  ])
    assert.equal(cited("The monthly cost of the Basic plan is $45.", text), " 【source:1】");
  assert.equal(
    cited("The Basic plan has a monthly cost of $45.", "The Basic plan has a monthly limit of 100 API calls. The regular monthly price for the Basic plan is $45."),
    " 【source:1】",
  );
  const possessive = "The Basic plan's monthly subscription cost is $45.";
  assert.equal(cited(possessive, "The Basic plan's monthly subscription cost is $25 for the first month. The Basic plan's current subscription cost is $45 per month."), " 【source:1】");
  assert.equal(cited(possessive, possessive.replace("$45", "$25") + " " + possessive.replace("Basic", "Family")), "");
  const service = "The price of the Basic plan for monthly service is $45.";
  assert.equal(cited(service, "The price of the Basic plan for monthly service is $25 initially. The Basic plan's regular service price is $45 per month thereafter."), " 【source:1】");
  assert.equal(cited(service, service.replace("$45", "$25") + " " + service.replace("Basic", "Family")), "");
  assert.equal(
    cited("The monthly price for Basic is $45.", "The Basic plan is billed at a monthly rate of $25. The subscription price for the Basic plan is $45 per month."),
    " 【source:1】",
  );
  assert.equal(
    cited("The monthly Basic plan costs $45.", "The Basic plan costs $25 for the first month. The Basic subscription plan costs $45 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(
    cited("La formule Basic coûte 45 euros par mois.", "The Basic subscription. La formule Basic coûte 25 euros le premier mois. Elle coûte 45 euros par mois ensuite."),
    " 【source:1】",
  );
  assert.equal(cited(basic, "The Basic plan costs $45.00 per month. The Family plan costs $45 per year."), " 【source:1】");
  assert.equal(
    cited("The Basic plan costs $1200 per year.", "The Basic plan costs $1,200 per year. The Family plan costs $1200 per term."),
    " 【source:1】",
  );
  assert.equal(
    cited(basic, "The Basic plan costs $25 for the first month. The Basic plan costs $45.00 per month thereafter. The Family plan costs $45 per year."),
    " 【source:1】",
  );
  for (const bound of ["costs less than $45", "costs $45 or lower", "costs a maximum of $45", "costs from $45", "costs as much as $45"])
    assert.equal(cited(`The Basic plan ${bound} per month.`, "The Basic plan costs $25 per month. The Family plan costs $45 per month."), " 【source:1】", bound);
  assert.equal(
    cited(basic, "The Basic plan costs $25 for the first month. The Family plan costs $65 per month. The former plan costs $45 per month thereafter."),
    " 【source:1】",
  );
  assert.equal(cited("The Basic plan costs $45.5 per month.", "The Basic plan costs $45.50 per month. The Family plan costs $45.5 per year."), " 【source:1】");
  assert.equal(
    cited("The Basic plan costs 45 euros.", "Cost overview. El plan Basic cuesta 25 euros al mes. Este plan cuesta 45 euros después del primer mes."),
    " 【source:1】",
  );
  assert.equal(cited(basic, "Basic plan cost: $25/month. Family plan cost: $45/month."), "");
  assert.equal(cited("The Basic plan costs $0 per month.", "The Basic plan costs $0.00 per month. The Family plan costs $0 per year."), " 【source:1】");
  assert.equal(cited(basic, "The Basic plan costs $25 for the first month. Each plan costs $45 per month thereafter."), " 【source:1】");
  assert.equal(cited(basic, "The Basic plan costs $25 every month. The Family plan costs $45 every month."), "");
  assert.equal(cited("The Basic plan costs $0.15 per request.", "The Basic plan costs $0.150 per request. The Family plan costs $0.15 per request."), " 【source:1】");
  assert.equal(
    cited("The Basic plan provides 100 Mbps of bandwidth.", "The Basic plan provides 100Mbps of bandwidth. The Family plan provides 100 Mbps of bandwidth."),
    " 【source:1】",
  );
  assert.equal(cited(basic, "The Basic plan costs $25 for the first month. The plan after the first month costs $45 per month."), " 【source:1】");
  assert.equal(cited(basic, "The Basic plan costs $25 per month. The cost of the Family plan is $45 per month."), "");
  assert.equal(cited(basic, "The Basic plan costs $25 for the first month. Each of the plans costs $45 per month thereafter."), " 【source:1】");
  assert.equal(
    cited("The Basic plan's monthly equivalent cost is $45.", "The Basic plan's annual subscription cost is $540. The Family plan's monthly equivalent cost is $45."),
    " 【source:1】",
  );
  for (const later of ["Renewal costs", "Subsequent months cost", "Family costs"])
    assert.equal(cited(basic, `The Basic plan costs $25 for the first month. ${later} $45 per month.`), later.startsWith("Family") ? "" : " 【source:1】");
  const wage = "Alice earns $45 per hour on the weekends.";
  for (const text of ["She earns $45 per hour on weekends.", "Her weekend rate is $45 per hour."])
    assert.equal(cited(wage, "Alice earns $25 per hour on weekdays. " + text), " 【source:1】");
  assert.equal(cited(wage, "Alice earns $25 per hour on weekdays. Bob earns $45 per hour on the weekends.", "Alice pays $45 per hour on the weekends."), "");
  assert.equal(cited(wage, "Alice earns $25 per hour on weekdays. Bob earns $45 per hour on the weekends."), "");
  const billed = "The Basic plan is billed at a monthly rate of $45.";
  assert.equal(cited(billed, "The Basic plan is billed at a monthly rate of $25 initially. The Basic plan's current rate is $45 per month."), " 【source:1】");
  assert.equal(cited(billed, billed.replace("$45", "$25") + " " + billed.replace("Basic", "Family")), "");
  const battery = "The Falcon speaker has a battery life of 14 hours at half volume.";
  const loud = "The Falcon speaker has a battery life of 9 hours at full volume. ";
  assert.equal(cited(battery, loud + "During playback the Falcon speaker lasts for 14 hours at half volume."), " 【source:1】");
  assert.equal(cited(battery, loud + "The speaker's rated battery life is 14 hours at half volume."), " 【source:1】");
  assert.equal(
    cited("The Basic plan provides 100Mbps of bandwidth.", "The Basic plan provides 50Mbps of bandwidth for the first month. The Basic internet plan provides 100Mbps thereafter."),
    " 【source:1】",
  );
  assert.equal(cited(battery, loud + "The Harbor speaker has a battery life of 14 hours at half volume."), "");
  assert.equal(cited("The Falcon speaker plays for 14 hours.", "The Falcon speaker plays for 9 hours. The Harbor speaker plays for 14 hours."), "");
  assert.equal(
    cited("The monthly cost of the Basic plan is $45.", "The monthly cost of the Basic plan is $25. The monthly cost of the Family plan is $45."),
    "",
  );
});

test("a citation is not added when the source quantity has another unit or sign", () => {
  for (const [claim, passage, cited] of [
    ["The mass of the sample is 50 mg.", "The mass of the sample is 50 µg.", false],
    ["The sensor temperature was 25 °C.", "The sensor temperature was −25 °C.", false],
    ["Длина кабеля составила 100 м.", "Длина кабеля составила 100 мм.", false],
    ["Длина кабеля составила 100 м.", "Длина кабеля составила 110 м.", false],
    ["Длина кабеля составила 100 м.", "Длина кабеля составила 100 м.", true],
    ["The mass of the sample is 50 mg.", "The mass of the sample is 50 mg.", true],
    ["The sensor temperature was 25 °C.", "The sensor temperature was 25 °C.", true],
    ["The sensor temperature was -25 °C.", "The sensor temperature was −25 °C.", true],
    ["The Basic plan costs $45 per month.", "The Basic plan costs -$45 per month.", false],
    ["The response latency is 45 ms.", "The response latency is 45 s.", false],
    ["The Falcon cable is 100 m long.", "The Falcon cable is 100 mm long.", false],
  ] as const)
    assert.equal(
      addMissingCitations(claim, [{ number: 4, text: passage }]),
      cited ? `${claim} 【source:4】` : claim,
    );
});

test("a number in a name or heading need not be in the supporting sentence", () => {
  for (const [claim, text] of [
    ["Qwen3 supports tool calling and long context windows.", "Qwen3 is a model family. It supports tool calling and long context windows with up to 128K tokens."],
    ["Qwen3 supports tool calling.", "Qwen2 supports tool calling. Qwen3 is a model family. It supports tool calling."],
    ["The model supports a long context window of 128K tokens.", "The Qwen3 model supports a long context window. The maximum is 128K tokens."],
    ["Section 7 lets the tenant end the lease early after giving written notice.", "Section 7. Termination\nThe tenant may end the lease early after giving 30 days of written notice."],
    ["Revenue grew strongly in 2023 thanks to cloud subscriptions.", "Annual report 2023. Revenue grew strongly by 15% thanks to cloud subscriptions."],
    ["Revenue grew strongly in 2023 thanks to cloud subscriptions.", "Revenue grew strongly in 2022 thanks to cloud subscriptions.\nReport for fiscal 2023\nRevenue grew strongly."],
    ["Revenue grew strongly in fiscal year 2023 thanks to cloud subscriptions.", "Fiscal year 2023 results. Revenue grew strongly by 15% thanks to cloud subscriptions."],
  ])
    assert.equal(addMissingCitations(claim!, [{ number: 1, text: text! }]), claim + " 【source:1】");
});
