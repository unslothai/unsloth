// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Element, Root } from "hast";

import { tableMathPlugin } from "../src/lib/table-cell-math.ts";

const plugin = tableMathPlugin as unknown as () => (tree: Root) => void;

const tdWith = (children: Element["children"]): Element => ({
  type: "element",
  tagName: "td",
  properties: {},
  children,
});

const run = (td: Element): Root => {
  const root: Root = {
    type: "root",
    children: [
      {
        type: "element",
        tagName: "table",
        properties: {},
        children: [
          {
            type: "element",
            tagName: "tbody",
            properties: {},
            children: [
              {
                type: "element",
                tagName: "tr",
                properties: {},
                children: [td],
              },
            ],
          },
        ],
      },
    ],
  };
  const transformer = plugin() as unknown as (tree: Root) => void;
  transformer(root);
  return root;
};

const firstTd = (root: Root): Element => {
  const table = root.children[0];
  if (table.type !== "element") {
    throw new Error("expected element");
  }
  const tbody = table.children[0];
  if (tbody.type !== "element") {
    throw new Error("expected element");
  }
  const tr = tbody.children[0];
  if (tr.type !== "element") {
    throw new Error("expected element");
  }
  const td = tr.children[0];
  if (td.type !== "element") {
    throw new Error("expected element");
  }
  return td;
};

const textTd = (value: string): Element => tdWith([{ type: "text", value }]);

test("inline math in <td> becomes katex span", () => {
  const td = firstTd(run(textTd("$x^2$")));
  const span = td.children[0];
  assert.equal(span.type, "element");
  if (span.type !== "element") {
    throw new Error("expected element");
  }
  assert.equal(span.tagName, "span");
  assert.deepEqual(span.properties.className, ["katex"]);
  // katex markup contains the rendered mathml/html spans
  assert.ok(JSON.stringify(span).includes("math"));
});

test("display math and parenthesis delimiters", () => {
  const td = firstTd(run(textTd("\\(y^2\\) and \\[z^2\\]")));
  const spans = td.children.filter(
    (c): c is Element => c.type === "element" && c.tagName === "span",
  );
  assert.equal(spans.length, 2);
});

test("math nested in formatting inside <td> becomes katex span", () => {
  const strong: Element = {
    type: "element",
    tagName: "strong",
    properties: {},
    children: [{ type: "text", value: "$x^2$" }],
  };
  const td = firstTd(run(tdWith([strong])));
  const span = td.children[0];
  assert.equal(span.type, "element");
  if (span.type !== "element") {
    throw new Error("expected element");
  }
  assert.equal(span.tagName, "strong");
  const inner = span.children[0];
  assert.equal(inner.type, "element");
});

test("math inside <code> in <td> stays literal", () => {
  const code: Element = {
    type: "element",
    tagName: "code",
    properties: {},
    children: [{ type: "text", value: "$x^2$" }],
  };
  const td = firstTd(run(tdWith([code])));
  assert.equal(td.children.length, 1);
  assert.equal(td.children[0].type, "element");
});

test("currency stays plain", () => {
  for (const value of ["$1,000", "$1,000$", "$5 to $10"]) {
    const td = firstTd(run(textTd(value)));
    assert.equal(td.children.length, 1);
    assert.equal(td.children[0].type, "text");
  }
});

test("unclosed $ stays plain (streaming)", () => {
  const td = firstTd(run(textTd("$x^2 and more")));
  assert.equal(td.children.length, 1);
  assert.equal(td.children[0].type, "text");
});
