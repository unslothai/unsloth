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
