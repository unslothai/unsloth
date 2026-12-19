// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Root, RootContent, Text } from "hast";
import { fromHtml } from "hast-util-from-html";
import katex from "katex";
import type { Plugin } from "unified";

import { looksLikeMathBody } from "./latex.ts";

const MATH_SPAN_RE =
  /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\)|\$[^$]+?\$)/g;
// Math inside these stays literal: code samples must not be rendered as math.
const SKIP_TAGS = new Set(["code", "pre", "script", "style", "textarea"]);

function mathBody(span: string): string {
  return span
    .replace(/^\$\$|\$\$$/g, "")
    .replace(/^\\\[|\\\]$/g, "")
    .replace(/^\\\(|\\\)$/g, "")
    .replace(/^\$|\$$/g, "")
    .trim();
}

function spanIsMath(span: string): boolean {
  const body = mathBody(span);
  return body.length > 0 && looksLikeMathBody(body);
}

function mathElement(body: string, display: boolean): RootContent {
  const html = katex.renderToString(body, {
    throwOnError: false,
    displayMode: display,
  });
  const fragment = fromHtml(html, { fragment: true });
  const nodes = fragment.children.filter(
    (c): c is Exclude<RootContent, { type: "doctype" }> => c.type !== "doctype",
  );
  return nodes.length === 1
    ? nodes[0]
    : {
        type: "element",
        tagName: "span",
        properties: { className: ["katex"] },
        children: nodes,
      };
}

function splitTextNodes(child: Text): RootContent[] {
  const out: RootContent[] = [];
  let cursor = 0;
  for (const match of child.value.matchAll(MATH_SPAN_RE)) {
    const start = match.index ?? 0;
    if (start < cursor) {
      continue;
    }
    const span = match[0];
    if (!spanIsMath(span)) {
      continue;
    }
    if (start > cursor) {
      out.push({ type: "text", value: child.value.slice(cursor, start) });
    }
    out.push(
      mathElement(
        mathBody(span),
        span.startsWith("$$") || span.startsWith("\\["),
      ),
    );
    cursor = start + span.length;
  }
  if (cursor === 0) {
    return [child];
  }
  if (cursor < child.value.length) {
    out.push({ type: "text", value: child.value.slice(cursor) });
  }
  return out;
}

function replaceMathText(node: { children: RootContent[] }): void {
  const children: RootContent[] = [];
  for (const child of node.children) {
    if (child.type === "text") {
      children.push(...splitTextNodes(child));
    } else if (child.type === "element" && !SKIP_TAGS.has(child.tagName)) {
      replaceMathText(child);
      children.push(child);
    } else {
      children.push(child);
    }
  }
  node.children = children;
}

export const tableMathPlugin: Plugin<[], Root> = function tableMathPlugin() {
  return function transformer(tree: Root) {
    const walk = (node: Root | RootContent): void => {
      if (node.type !== "element") {
        return;
      }
      if (node.tagName === "td" || node.tagName === "th") {
        replaceMathText(node);
        return;
      }
      for (const child of node.children) {
        walk(child);
      }
    };
    for (const child of tree.children) {
      walk(child);
    }
  };
};
