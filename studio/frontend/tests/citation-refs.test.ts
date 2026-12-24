// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Numbers in an answer become links to the passage they name; a reply that cites nothing gets the plain matches.

import assert from "node:assert/strict";
import test from "node:test";
import type { Element, Root } from "hast";

import {
  CITATION_REF_TAG,
  addMissingCitations,
  hasCitationMarker,
  rehypeCitationRefs,
  rememberCitedReply,
  supportingSentence,
  withoutCitationMarkers,
} from "../src/components/assistant-ui/citation-refs.ts";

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

function claims(node: Root | Element): string[] {
  return node.children.flatMap((child) =>
    child.type !== "element"
      ? []
      : child.tagName === CITATION_REF_TAG
        ? [String(child.properties.claim)]
        : claims(child),
  );
}

test("every way a model writes a passage number becomes a link", () => {
  for (const [written, shown] of [
    ["It costs 5 [1].", "It costs 5{1}."],
    ["It costs 5 [1, 2].", "It costs 5{1}{2}."],
    ["It costs 5 [1][2]", "It costs 5{1}{2}"],
    ["It costs 5【2】", "It costs 5{2}"],
    ['It costs 5 [id="1"].', "It costs 5{1}."],
    ["It costs 5 [chunk 2].", "It costs 5{2}."],
    ["It costs 5 (chunk id: 2).", "It costs 5{2}."],
  ] as const) {
    assert.equal(show(run([1, 2], written)), `<p>${shown}`, written);
  }
});

test("brackets that name no passage stay as written", () => {
  for (const text of [
    "In 2024 [7] it rose.",
    "an array a[0]",
    "[1, 9]",
    "see [note]",
    "[TODO]",
  ]) {
    assert.equal(show(run([1, 2], text)), `<p>${text}`);
  }
  assert.equal(show(run([], "It costs 5 [1].")), "<p>It costs 5 [1].");
});

test("code and links keep their brackets", () => {
  const tree = run(
    [1],
    "Use ",
    el("code", "x[1]"),
    " or ",
    el("a", "[1]"),
    " here [1].",
  );
  assert.equal(show(tree), "<p>Use <code>x[1] or <a>[1] here{1}.");
});

test("a link carries the sentence it backs up, formatting included", () => {
  const tree = run(
    [1, 2],
    "The fee is 5. It has ",
    el("strong", "10 GB"),
    " of storage [1]. Next one [2]",
  );
  assert.deepEqual(claims(tree), ["It has 10 GB of storage", "Next one"]);
});

test("the sentence that backs a claim is picked from the passage", () => {
  const passage =
    "Plans differ. Basic costs 5 dollars and holds 10 GB. Team costs 18 dollars.\nLunch is at noon.";
  assert.equal(
    supportingSentence("The Team plan is 18 dollars.", passage),
    "Team costs 18 dollars.",
  );
  assert.equal(
    supportingSentence("Basic includes 10 GB", passage),
    "Basic costs 5 dollars and holds 10 GB.",
  );
  assert.equal(supportingSentence("Cats sleep a lot", passage), null);
  assert.equal(
    supportingSentence(
      "每年有二十天假期",
      "办公室在节假日关闭。员工每年享有二十天带薪假期。访客须佩戴证件。",
    ),
    "员工每年享有二十天带薪假期。",
  );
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

test("a reply without numbers gets the ones its sentences plainly come from", () => {
  assert.equal(
    addMissingCitations(
      "The Falcon speaker weighs 495 grams with the strap attached.\n\nFaults on the Harbor are repaired free for 40 months.",
      PASSAGES,
    ),
    "The Falcon speaker weighs 495 grams with the strap attached. [4]\n\nFaults on the Harbor are repaired free for 40 months. [5]",
  );
});

test("sentences in a row from one passage share a number", () => {
  assert.equal(
    addMissingCitations(
      "The Falcon speaker has a mass of 495 grams. A full charge gives 14 hours.",
      PASSAGES,
    ),
    "The Falcon speaker has a mass of 495 grams. A full charge gives 14 hours. [4]",
  );
});

test("nothing is added to refusals, headings, code, tables or unrelated text", () => {
  for (const text of [
    "The provided documents do not say how long the Falcon speaker is under guarantee.",
    "# Falcon speaker mass 495 grams strap attached",
    "```\nFalcon speaker mass 495 grams strap attached\n```",
    "| Falcon speaker | mass 495 grams | strap attached |",
    "Rain whispers through the trees, a silver thread, soft and free.",
    "Yes.",
  ]) {
    assert.equal(addMissingCitations(text, PASSAGES), text);
  }
});

test("a reply counts as cited only when it names a passage it was given", () => {
  assert.equal(hasCitationMarker("It costs 5 [4].", new Set([4, 5])), true);
  assert.equal(hasCitationMarker("It costs 5 [1].", new Set([4, 5])), false);
});

test("read aloud leaves out citations, and only in replies that have them", () => {
  assert.equal(
    withoutCitationMarkers("It costs 5 euros [4], paid once [4, 5].", [4, 5]),
    "It costs 5 euros, paid once.",
  );
  assert.equal(
    withoutCitationMarkers("The output is [5].", [4]),
    "The output is [5].",
  );

  const reply = "It weighs 495 g [2].";
  assert.equal(withoutCitationMarkers(reply), reply);
  rememberCitedReply(reply, [1, 2]);
  assert.equal(withoutCitationMarkers(reply), "It weighs 495 g.");
  assert.equal(
    withoutCitationMarkers(`${reply}\n\nMore text.`),
    "It weighs 495 g.\n\nMore text.",
  );
  assert.equal(
    withoutCitationMarkers("The output is [2]."),
    "The output is [2].",
  );
});
