// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type { Element, Root } from "hast";

import {
  CITATION_REF_TAG,
  addMissingCitations,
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
    ["It costs 5 [1, 2].", "It costs 5{1}{2}."],
    ["It costs 5【2】", "It costs 5{2}"],
    ['It costs 5 [id="1"].', "It costs 5{1}."],
    ["It costs 5 (chunk id: 2).", "It costs 5{2}."],
    [
      "In 2024 [7] it rose, a[0], [1, 9], [note]",
      "In 2024 [7] it rose, a[0], [1, 9], [note]",
    ],
  ] as const) {
    assert.equal(show(run([1, 2], written)), `<p>${shown}`);
  }
  assert.equal(
    show(run([1], el("code", "x[1]"), el("a", "[1]"), " here [1].")),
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
    "The Falcon speaker has a mass of 495 grams. A full charge gives 14 hours. [4]\nFaults on the Harbor are repaired free for 40 months. [5]",
  );
  assert.match(
    addMissingCitations(
      "- Speakers\n    - The Falcon speaker has a mass of 495 grams.",
      PASSAGES,
    ),
    /grams\. \[4\]$/,
  );
  for (const [open, close] of [
    ["`", "`"],
    ["[", "](/a)"],
  ]) {
    const text = `Intro.\n${open}The Falcon speaker has a mass of 495 grams. Falcon grams${close}.`;
    assert.equal(addMissingCitations(text, PASSAGES), `${text} [4]`);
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

test("read aloud leaves out citations, and only in replies that have them", () => {
  const reply = "It weighs 495 g [2].";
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
    ["The rent is $950 [1], the deposit $1,200 [2].", "The rent is $950, the deposit $1,200."],
    ["Use $x$ [1]$y$ and $a$【2】$b$.", "Use $x$ $y$ and $a$ $b$."],
    ["Pay [1]$25.", "Pay $25."],
    ["Either £1,200 [1] or £1,500 [2].", "Either £1,200 or £1,500."],
    ["**£950 [1]** and *due* [2]\n\n- the 5th【3】", "**£950** and *due*\n\n- the 5th"],
    ["Write to a@b.example [1, 2]. Bye [1], [2].", "Write to a@b.example. Bye."],
    ["Bills ([1]) are yours (see [2]).", "Bills are yours (see)."],
    ["\\(x^2\\) is \\[y\\] [1]. It costs $5 [2].", "\\(x^2\\) is \\[y\\]. It costs $5."],
    ["Due [1]  \nand £25 [2]\r\nlate.", "Due  \nand £25\r\nlate."],
    ["| Rent |\n| --- |\n| £950 [1] |", "| Rent |\n| --- |\n| £950 |"],
    ["Bins 【1】free, 家賃【2】です", "Bins free, 家賃です"],
    ["The rent【1】is due [2]_every Friday_.", "The rent is due _every Friday_."],
    ["The rent【1】**is** due【2】[today](/lease).", "The rent **is** due [today](/lease)."],
    ["The **rent**【1】is £950【1】per month.", "The **rent** is £950 per month."],
    ["The [rent](/lease)【1】is due.", "The [rent](/lease) is due."],
    ["[rent](/Rent_(musical))【1】is due.", "[rent](/Rent_(musical)) is due."],
    ["**Rent [1]**[details](/lease)", "**Rent** [details](/lease)"],
    ["**Rent [1]**_is due_.", "**Rent** _is due_."],
    ["A fee [1]<b>must</b> be paid.", "A fee <b>must</b> be paid."],
    ["A <b>fee [1]</b>must be paid.", "A <b>fee</b> must be paid."],
    ["The Café【1】is open. Miete【2】überweisen.", "The Café is open. Miete überweisen."],
    ["A fee [1]**must** be paid. See [2]`fees`.", "A fee **must** be paid. See `fees`."],
    ["Pay the rent[1].The fee is £25[2].", "Pay the rent.The fee is £25."],
    ["£950 [1], [9]. £25 [9] [2]. Due ([1]; [9]; [2]).", "£950 [9]. £25 [9]. Due ([9])."],
    ["<b>Rent [1]</b>, the <code> tag [2].", "<b>Rent</b>, the <code> tag."],
    ["A <code>b</code> c [1], <code>d</code>.", "A <code>b</code> c, <code>d</code>."],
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
    assert.equal(withoutSourceMarks(`${kept}\n\nDue on the 5th [2].`, LEASE), `${kept}\n\nDue on the 5th.`);
  const rules = [{ number: 1, text: "[1] Quiet hours start at 22:00.\n[2] The door stays shut." }, LEASE[1]];
  assert.equal(withoutSourceMarks("Clauses [1], [2] govern the rent [1].", rules), "Clauses [1], [2] govern the rent.");
  assert.equal(withoutSourceMarks("Clauses [1, 2] govern the rent [1].", rules), "Clauses [1, 2] govern the rent.");
  assert.equal(withoutSourceMarks("Rule [1] covers noise [1].", rules), "Rule [1] covers noise.");
  assert.equal(withoutSourceMarks("Clause [1].", []), "Clause [1].");
  assert.equal(withoutSourceMarks("Try [1]. Use `values[2]", LEASE), "Try. Use `values[2]");
  const code = [{ number: 1, text: 'Read argv[1], grid[1], grid[1][2] and row["1"].' }, LEASE[1]];
  assert.equal(withoutSourceMarks('return row["1"]; [1]', code), 'return row["1"];');
  assert.equal(withoutSourceMarks("資料【1】です。 Run [1] now.", code), "資料です。 Run now.");
  assert.equal(
    withoutSourceMarks("Read argv[1][2]. Use grid[1][2][1].", code),
    "Read argv[1]. Use grid[1][2].",
  );
  assert.equal(withoutSourceMarks("$$5 \\[ w[1] \\]\n", LEASE), "$$5 \\[ w[1] \\]\n");
});

test("a single price needs support from the sentence shown on hover", () => {
  const claim = "The Basic subscription plan costs $45 per month.";
  const spring = "The Basic subscription plan costs $25 per month. Family costs $45.";
  const summer = claim + " Family costs $65.";
  for (const [a, b] of [[spring, summer], [summer, spring]]) {
    const passages = [{ number: 1, text: a }, { number: 2, text: b }];
    assert.equal(addMissingCitations(claim, passages), claim + (a === summer ? " [1]" : " [2]"));
  }
  assert.equal(addMissingCitations(claim, [{ number: 1, text: spring }]), claim);
  assert.equal(addMissingCitations(claim, [
    { number: 1, text: spring.replace("costs", "currently costs") },
  ]), claim);
  const both = "Basic costs $25 per month and Family costs $45.";
  assert.equal(addMissingCitations(both, [{ number: 1, text: spring }]), both + " [1]");
});

test("a matching price cannot outweigh a better match for the plan", () => {
  for (const [claim, current] of [
    ["The Basic plan costs just $45 per month.", "The Basic plan is just $45 per month."],
    ["The Basic plan includes 5 active users.", "Current Basic plan limits\nIt includes 5 active users."],
  ]) {
    const text = "Previous terms\n" + claim.replace("5", "3") + "\nCurrent terms\n" + current;
    assert.equal(addMissingCitations(claim, [{ number: 1, text }]), claim + " [1]");
  }
  const business = "The Small Business subscription plan costs $45 per month.";
  assert.equal(addMissingCitations(business, [
    { number: 1, text: business.replace("$45", "$25") },
    { number: 2, text: business.replace("Small Business", "Family") },
  ]), business);
  const basic = "Basic costs $45 per month.";
  const family = "Family costs $45 per month.";
  const old = basic.replace("$45", "$25");
  const current = basic.replace("costs", "currently costs");
  assert.equal(addMissingCitations(basic, [
    { number: 1, text: "Basic never costs $45 per month." },
    { number: 2, text: "Previous pricing\n" + basic + "\nCurrent pricing\nbasic currently costs $25 per month." },
  ]), basic);
  const plan = "Basic plan costs $45 per month.";
  for (const text of [
    "Basic plan is free. Family plan costs $45 per month.",
    "Basic plan costs $45 per month. Basic plan costs $25 per month now, not $45.",
    "Basic plan is free, but Family plan requires a monthly payment. It costs $45 per month.",
  ]) assert.equal(addMissingCitations(plan, [
    { number: 1, text: "Basic plan never costs $45 per month." },
    { number: 2, text },
  ]), plan);
  const data = "Data transfer costs $45 per GB.";
  assert.equal(addMissingCitations(data, [
    { number: 1, text: data.replace("costs", "currently costs") },
    { number: 2, text: data.replace("GB", "Gb") },
  ]), data + " [1]");
  const cents = basic.replace("$45", "$45.00");
  const history = "Previous pricing\n" + old + "\nCurrent pricing\n" + basic;
  for (const claim of [current, cents]) {
    assert.equal(addMissingCitations(claim, [
      { number: 1, text: history + " Monthly total is $45.00." },
    ]), claim + " [1]");
  }
  assert.equal(addMissingCitations(cents, [
    { number: 1, text: basic + " Monthly total: $45.00." },
  ]), cents + " [1]");
  assert.equal(addMissingCitations(basic, [
    { number: 1, text: current },
    { number: 2, text: "Previous pricing\n" + basic + "\nCurrent pricing\n" + current.replace("$45", "$25") },
  ]), basic + " [1]");
  assert.equal(addMissingCitations(basic, [{
    number: 1, text: old + " Basic currently costs $45 each month.",
  }]), basic + " [1]");
  for (const text of [old + " " + family, family + " " + old]) {
    const wrong = { number: 1, text };
    assert.equal(addMissingCitations(basic, [wrong]), basic);
    assert.equal(addMissingCitations(basic, [wrong, { number: 2, text: basic }]), basic + " [2]");
    assert.equal(addMissingCitations(family, [wrong]), family + " [1]");
  }
});

test("direct evidence beats a numberless or negated sentence", () => {
  const battery = "The battery lasts more than 10 hours.";
  assert.equal(addMissingCitations(battery, [
    { number: 1, text: "The battery lasts more than 5 hours. In fact, it lasts more than 10 hours." },
    { number: 2, text: "The battery lasts at most 10 hours." },
  ]), battery + " [1]");
  const minimum = "The Basic plan costs more than $45 per month.";
  assert.equal(addMissingCitations(minimum, [
    { number: 1, text: minimum.replace("$45", "$25") + " In fact, it costs more than $45 per month." },
    { number: 2, text: minimum.replace("more than", "at most") },
  ]), minimum + " [1]");
  const users = "The Small Business subscription plan includes 5 active users.";
  assert.equal(addMissingCitations(users, [{
    number: 1, text: users.replace("5 active users", "100 active projects") + " It includes 5 active users.",
  }]), users + " [1]");
  const excluded = "The Basic subscription plan does not cost $45 per month.";
  assert.equal(addMissingCitations(excluded, [{
    number: 1, text: excluded.replace("$45", "$25") + " It does not cost $45 per month either.",
  }]), excluded + " [1]");
  const claim = "The Basic subscription plan costs $45 per month.";
  const direct = "Basic subscription plan. It costs $45 per month.";
  for (const text of [
    "The Basic subscription plan includes 100 API calls per month. It costs $45 per month.",
    "Current pricing\nThe Basic subscription plan currently costs $45 per month.\nPrevious pricing\nThe Basic subscription plan costs $25 per month.",
    "Previous pricing\nThe Basic subscription plan costs $25 per month.\nCurrent Basic subscription plan pricing\nIt costs $45 per month.",
    "Previous pricing\nThe Basic subscription plan costs $25 per month.\nCurrent pricing\nThe current monthly price for the Basic subscription plan is $45.",
    "Previous pricing\nThe Basic subscription plan costs $25 per month.\nCurrent pricing\nThe Basic subscription costs $45 per month.",
  ]) assert.equal(addMissingCitations(claim, [{ number: 1, text }]), claim + " [1]");
  for (const price of ["more than $45", "€45", "−$45"]) {
    assert.equal(addMissingCitations(claim, [
      { number: 1, text: claim.replace("costs", "currently costs") },
      { number: 2, text: claim.replace("$45", price) },
    ]), claim + " [1]");
  }
  for (const extra of [
    "The Basic subscription plan includes 100 API calls per month.",
    "The Basic subscription plan costs $100 to set up.",
    "The Basic subscription plan costs $25 for the first month.",
    "This subscription never costs $25 per month.",
  ]) assert.equal(addMissingCitations(claim, [{ number: 1, text: direct + " " + extra }]), claim + " [1]");
  assert.equal(addMissingCitations(claim, [
    { number: 1, text: "The Basic subscription plan is billed per month. It costs $45 per month." },
    { number: 2, text: "The Basic subscription plan is free. The Family plan costs $45 per month." },
  ]), claim + " [1]");
  for (const wrong of [
    "Basic subscription plan costs are calculated per month. The Family plan costs $45.",
    "The Basic subscription plan costs $25 monthly. The Family plan costs $45 per month.",
    "The Basic subscription plan never costs $45 per month.",
  ]) {
    for (const pair of [[direct, wrong], [wrong, direct]]) {
      const passages = pair.map((text, i) => ({ number: i + 1, text }));
      assert.equal(addMissingCitations(claim, passages), claim + ` [${pair.indexOf(direct) + 1}]`);
    }
  }
});

test("a number naming the subject need not be repeated in the supporting sentence", () => {
  const qwen = "Qwen3 supports tool calling and long context windows.";
  const description = "Qwen3 is a model family. It supports tool calling and long context windows.";
  assert.equal(addMissingCitations(qwen, [
    { number: 1, text: description + " " + qwen.replace("Qwen3", "Qwen2") },
    { number: 2, text: "Qwen3 supports tool calling but has a short context. Qwen2 supports long context windows." },
  ]), qwen + " [1]");
  for (const [claim, text] of [
    [qwen, description],
    ["Qwen3 supports tool calling.", "Qwen2 supports tool calling. Qwen3 is a model family. It supports tool calling."],
    ["The Qwen3 model supports tool calling.", "The Qwen2 model supports tool calling.\nQwen3 model details\nIt supports tool calling."],
    [qwen, description.replace("windows.", "windows with up to 128K tokens.")],
    ["GPT-4 supports tool calling and long context windows.", "GPT-4 is a model family. It supports tool calling and long context windows with up to 128K tokens."],
    ["The model supports a long context window of 128K tokens.", "The Qwen3 model supports a long context window. The maximum is 128K tokens."],
    ["Section 7 lets the tenant end the lease early after giving written notice.", "Section 7. Termination\nThe tenant may end the lease early after giving 30 days of written notice."],
    ["Revenue grew strongly in fiscal year 2023 thanks to cloud subscriptions.", "Fiscal year 2023 results. Revenue grew strongly by 15% thanks to cloud subscriptions."],
    ["Revenue grew strongly in fiscal year 2023 thanks to cloud subscriptions.", "Fiscal year 2023 results. Revenue grew strongly thanks to cloud subscriptions."],
    ["Section 7 lets the tenant end the lease early after giving written notice.", "Section 7. Termination\nThe tenant may end the lease early after giving written notice."],
  ]) assert.equal(addMissingCitations(claim, [{ number: 1, text }]), claim + " [1]");
});
