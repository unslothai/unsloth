// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { type Components, Streamdown, useIsCodeFenceIncomplete } from "streamdown";
import ts from "./helpers/typescript.mjs";

import { fenceLanguage } from "../src/features/chat/artifacts/html-fences.ts";
import { readSrc } from "./helpers/kit.ts";

const MARKDOWN_TEXT = readSrc("components/assistant-ui/markdown-text.tsx");

type Actions = { disabled: boolean; language: string | null; source: string };

function chatPre(): Components["pre"] {
  const parsed = ts.createSourceFile("markdown-text.tsx", MARKDOWN_TEXT, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const components = parsed.statements
    .filter(ts.isVariableStatement)
    .flatMap((statement) => [...statement.declarationList.declarations])
    .find((node) => ts.isIdentifier(node.name) && node.name.text === "STREAMDOWN_COMPONENTS");
  assert.ok(components?.initializer && ts.isObjectLiteralExpression(components.initializer));
  const pre = components.initializer.properties
    .filter(ts.isPropertyAssignment)
    .find((property) => property.name.getText(parsed) === "pre");
  if (!pre) return undefined;
  const name = pre.initializer.getText(parsed);
  const declaration = parsed.statements
    .filter(ts.isFunctionDeclaration)
    .find((node) => node.name?.text === name);
  assert.ok(declaration);
  const { outputText } = ts.transpileModule(
    `${declaration.getText(parsed)}; exports.render = ${name};`,
    { compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React } },
  );
  const context = {
    exports: {} as { render: Components["pre"] },
    React,
    cloneElement: React.cloneElement,
    fenceLanguage,
    useLiveReply: () => null,
    isValidElement: React.isValidElement,
    useIsCodeFenceIncomplete,
    trimTrailingNewlines: (text: string) => text.replace(/\n+$/, ""),
    CodeBlockActions: (props: Actions) =>
      React.createElement("div", {
        "data-code-block-actions": "",
        "data-disabled": String(props.disabled),
        "data-language": props.language ?? "",
        "data-source": props.source,
      }),
  };
  runInNewContext(outputText, context);
  return context.exports.render;
}

function render(markdown: string, streaming = false): string {
  const pre = chatPre();
  return renderToStaticMarkup(
    React.createElement(
      Streamdown,
      {
        mode: streaming ? "streaming" : "static",
        isAnimating: streaming,
        controls: { code: false },
        components: pre ? { pre } : {},
      },
      markdown,
    ),
  );
}

function actionSources(html: string): string[] {
  return [...html.matchAll(/data-code-block-actions="" data-disabled="false" data-language="([^"]*)" data-source="([^"]*)"/g)]
    .map((match) => `${match[1]}:${match[2].replace(/&#x27;/g, "'").replace(/&quot;/g, '"')}`);
}

test("code in a numbered step, a bullet and a quote gets the Copy and Download bar", () => {
  const html = render([
    "1. Create the environment:",
    "",
    "   ```bash",
    "   python -m venv .venv",
    "   ```",
    "",
    "2. Install:",
    "",
    "   ```bash",
    "   pip install requests",
    "   ```",
    "",
    "- In Python:",
    "",
    "  ```python",
    "  print('ok')",
    "  ```",
    "",
    "> ```bash",
    "> deactivate",
    "> ```",
  ].join("\n"));
  assert.deepEqual(actionSources(html), [
    "bash:python -m venv .venv",
    "bash:pip install requests",
    "python:print('ok')",
    "bash:deactivate",
  ]);
  assert.equal((html.match(/data-streamdown="code-block"/g) ?? []).length, 4);
});

test("a nested mermaid diagram keeps its own controls and no code bar", () => {
  const html = render(["- Flow:", "", "  ```mermaid", "  graph TD; A-->B", "  ```"].join("\n"));
  assert.deepEqual(actionSources(html), []);
});

test("inline code stays inline", () => {
  const html = render("1. Run `pip install requests` first.");
  assert.deepEqual(actionSources(html), []);
  assert.match(html, /data-streamdown="inline-code"/);
});

test("a nested block still being written shows its bar disabled, once", () => {
  const html = render(["1. Install:", "", "   ```bash", "   pip install req"].join("\n"), true);
  assert.equal((html.match(/data-code-block-actions=""/g) ?? []).length, 1);
  assert.match(html, /data-code-block-actions="" data-disabled="true" data-language="bash"/);
});

test("a finished tilde or four-backtick fence gets the bar too", () => {
  const settled = MARKDOWN_TEXT.slice(MARKDOWN_TEXT.indexOf("const settledFence ="));
  const branch = settled.slice(0, settled.indexOf("if (props.isIncomplete)"));
  assert.match(branch, /<CodeBlockActions\s*disabled=\{false\}\s*language=\{settledFence\.language\}\s*source=\{settledFence\.text\}/);
});
