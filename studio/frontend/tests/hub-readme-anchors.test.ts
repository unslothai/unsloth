// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Streamdown } from "streamdown";

import {
  readmeAnchorIds,
  rehypeReadmeAnchors,
  scrollToReadmeAnchor,
} from "../src/features/hub/lib/readme-anchors.ts";
import { withLiteralUnknownTags } from "../src/lib/markdown-data-images.ts";
import { readSrc } from "./helpers/kit.ts";

function render(markdown: string) {
  return renderToStaticMarkup(
    createElement(
      Streamdown,
      {
        mode: "static",
        components: { a: "a" },
        rehypePlugins: withLiteralUnknownTags({}, [rehypeReadmeAnchors], {
          dataImages: true,
        }),
      },
      markdown,
    ),
  );
}

function anchors(html: string): Map<string, string> {
  const found = new Map<string, string>();
  for (const [, , id, inner] of html.matchAll(
    /(?=<(h[1-6]|span|li)\b[^>]*\sid="([^"]+)"[^>]*>([\s\S]*?)<\/\1>)/g,
  )) {
    found.set(id, inner.replace(/<[^>]+>/g, "").trim());
  }
  return found;
}

function landing(html: string, href: string): string | undefined {
  const found = anchors(html);
  const id = readmeAnchorIds(href).find((candidate) => found.has(candidate));
  return id === undefined ? undefined : found.get(id);
}

const CARD = `[TL;DR](#TL;DR) [Best](#best-practices) [Run](#6-how-to-run-locally)
[LMDeploy](#63-inference-with-lmdeploy-recommended) [pip](#quick-start---pip)
[Summary](##model-summary) [Download](#how-to-download-and-use-🍷-fineweb) [Wine](#-fineweb)
[Quant](#quantization) [Quant again](#quantization-1) [Intro](#模型介绍) [Cafe](#café)
[Start](#Start) [Loss](#loss) [Note](#user-content-fn-1)

# 🍷 FineWeb

## TL;DR

## Best Practices

## 6. How to Run Locally

### 6.3 Inference with LMDeploy (Recommended)

### Quick start - pip

## Model Summary

## How to download and use 🍷 FineWeb

### Quantization

### Quantization

## 模型介绍

## Café

# <span id="Start">快速开始/Quick Start</span>

- <a name="loss">**Loss:**</a> the difference between the output and the data.

A claim[^1].

[^1]: The source.
`;

test("every table-of-contents link in a card lands on its heading", () => {
  const html = render(CARD);
  for (const [href, text] of [
    ["#TL;DR", "TL;DR"],
    ["#best-practices", "Best Practices"],
    ["#6-how-to-run-locally", "6. How to Run Locally"],
    [
      "#63-inference-with-lmdeploy-recommended",
      "6.3 Inference with LMDeploy (Recommended)",
    ],
    ["#quick-start---pip", "Quick start - pip"],
    ["##model-summary", "Model Summary"],
    [
      "#how-to-download-and-use-%F0%9F%8D%B7-fineweb",
      "How to download and use 🍷 FineWeb",
    ],
    ["#-fineweb", "🍷 FineWeb"],
    ["#%E6%A8%A1%E5%9E%8B%E4%BB%8B%E7%BB%8D", "模型介绍"],
    ["#caf%C3%A9", "Café"],
    ["#Start", "快速开始/Quick Start"],
    ["#loss", "Loss:"],
    ["#user-content-fn-1", "The source. ↩"],
  ]) {
    assert.equal(landing(html, href), text, href);
  }
});

test("repeated headings get numbered ids like GitHub", () => {
  const html = render(CARD);
  const ids = [...anchors(html)]
    .filter(([, text]) => text === "Quantization")
    .map(([id]) => id);
  assert.deepEqual(ids, [
    "user-content-quantization",
    "user-content-quantization-1",
  ]);
});

test("named anchors render as plain text, not as blocked links", () => {
  const html = render('<a name="loss">**Loss:**</a> the difference.');
  assert.doesNotMatch(html, /blocked/i);
  assert.equal(anchors(html).get("user-content-loss"), "Loss:");
});

test("hash links in a card scroll inside it instead of opening a new tab", () => {
  const source = readSrc("features/hub/catalog/model-readme.tsx");
  const start = source.indexOf('if (rawHref.startsWith("#"))');
  const hashBranch = source.slice(
    start,
    source.indexOf("return (", source.indexOf("</a>", start)),
  );
  assert.match(
    hashBranch,
    /event\.preventDefault\(\);\s*scrollToReadmeAnchor\(event\.currentTarget, rawHref\);/,
  );
  assert.doesNotMatch(hashBranch, /target=/);
  assert.match(source, /"\[&_\[id\]\]:scroll-mt-16"/);
  const scroll = readSrc("features/hub/lib/readme-anchors.ts");
  assert.match(scroll, /link\.closest\("\.hub-readme-prose"\)/);
  assert.match(
    scroll,
    /anchor\.closest\("details"\)[\s\S]*details\.open = true/,
  );
  assert.match(
    scroll,
    /new ResizeObserver\(\(\) => anchor\.scrollIntoView\(\)\)/,
  );
  assert.match(
    source,
    /\? \[\s*rehypeReadmeAnchors,\s*\[rehypeReadmeUrls, \{ baseUrl: current\.baseUrl \}\],\s*\]\s*: \[rehypeReadmeAnchors\]/,
  );
});

test("a settled scroll leaves no listeners on window", () => {
  const timers: (() => void)[] = [];
  let disconnects = 0;
  const win = Object.assign(new EventTarget(), {
    setTimeout: (fn: () => void) => timers.push(fn),
  });
  const globals = globalThis as Record<string, unknown>;
  const saved = ["window", "CSS", "ResizeObserver"].map((k) => globals[k]);
  globals.window = win;
  globals.CSS = { escape: (id: string) => id };
  globals.ResizeObserver = class {
    observe() {}
    disconnect() {
      disconnects++;
    }
  };
  try {
    const anchor = { closest: () => null, scrollIntoView() {} };
    const readme = { querySelector: () => anchor };
    const link = { closest: () => readme } as unknown as Element;
    scrollToReadmeAnchor(link, "#loss");
    timers.forEach((fn) => fn());
    assert.equal(disconnects, 1);
    for (const type of ["wheel", "touchstart", "keydown", "pointerdown"]) {
      win.dispatchEvent(new Event(type));
    }
    assert.equal(disconnects, 1);
  } finally {
    ["window", "CSS", "ResizeObserver"].forEach((k, i) => {
      if (saved[i] === undefined) delete globals[k];
      else globals[k] = saved[i];
    });
  }
});
