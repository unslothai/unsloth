// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";

import { withTypeExtension } from "../src/features/browser/download-safety.ts";
import { readSrc } from "./helpers/kit.ts";
import { openingTag } from "./helpers/tsx-ast.ts";

const PATH = "components/assistant-ui/tool-fallback.tsx";
const source = ts.createSourceFile(
  PATH,
  readSrc(PATH),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function findDeclaration(name: string): ts.VariableDeclaration {
  let found: ts.VariableDeclaration | undefined;
  (function visit(node: ts.Node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(source) === name)
      found = node;
    if (!found) ts.forEachChild(node, visit);
  })(source);
  assert.ok(found, `${PATH}: no ${name}`);
  return found;
}

function insideContent(node: ts.Node): boolean {
  for (let parent = node.parent; parent; parent = parent.parent) {
    if (
      ts.isJsxElement(parent) &&
      parent.openingElement.tagName.getText(source) === "ToolFallbackContent"
    ) {
      return true;
    }
  }
  return false;
}

test("the tool picture renders outside the collapsible pane", () => {
  const impl = findDeclaration("ToolFallbackImpl");
  const images: ts.Node[] = [];
  (function visit(node: ts.Node) {
    if (openingTag(node)?.tagName.getText(source) === "ToolFallbackImages")
      images.push(node);
    ts.forEachChild(node, visit);
  })(impl);
  assert.equal(images.length, 1, "the card renders the picture once");
  assert.equal(insideContent(images[0]), false);
});

test("only a view_image or MCP image result moves out of the pane", () => {
  const picture = findDeclaration("picture").initializer?.getText(source) ?? "";
  assert.match(picture, /!isCancelled/);
  assert.match(picture, /!widget/);
  assert.match(picture, /toolName === "view_image" \|\| toolName\.startsWith\("mcp__"\)/);
  assert.match(picture, /isMcpImageResult\(shown\)/);
});

test("the pane shows only the text of a picture that moved out", () => {
  assert.match(
    source.text,
    /<ToolFallbackResult result=\{picture \? picture\.text : shown\} \/>/,
  );
});

// A stretched flex child is enlarged to the chat width, and with a height cap it is also distorted.
test("a tool picture keeps its own size, capped, and opens in the image viewer", () => {
  let images: ts.FunctionDeclaration | undefined;
  source.forEachChild((node) => {
    if (ts.isFunctionDeclaration(node) && node.name?.text === "ToolFallbackImages")
      images = node;
  });
  assert.ok(images);
  const classes = new Map<string, string>();
  let onClick = "";
  (function visit(node: ts.Node) {
    const tag = openingTag(node);
    for (const attr of tag?.attributes.properties ?? []) {
      if (!ts.isJsxAttribute(attr)) continue;
      const name = attr.name.getText(source);
      const value = attr.initializer?.getText(source) ?? "";
      if (name === "className") classes.set(tag!.tagName.getText(source), value);
      if (name === "onClick") onClick = value;
    }
    ts.forEachChild(node, visit);
  })(images);
  assert.match(classes.get("div") ?? "", /\bitems-start\b/);
  assert.match(classes.get("button") ?? "", /\bmax-w-full\b/);
  assert.match(classes.get("button") ?? "", /svg\/i\.test\(img\.mimeType\) && "w-full"/);
  assert.match(
    classes.get("img") ?? "",
    /\bh-auto\b.*max-h-\[min\(70dvh,620px\)\].*\bmax-w-full\b/,
  );
  assert.equal(onClick, "{() => open(i)}");
  assert.match(images.getText(source), /openImageViewer\(/);
});

test("a downloaded tool picture is named for its real type, never one the server made up", () => {
  assert.match(source.text, /fileName: withTypeExtension\(`tool-result-\$\{i \+ 1\}`, img\.mimeType, true\)/);
  // The types mcp_client.py labels image payloads with, plus the image/jpg some servers send.
  for (const [type, extension] of [
    ["image/png", "png"],
    ["image/apng", "apng"],
    ["image/jpeg", "jpg"],
    ["image/jpg", "jpg"],
    ["image/gif", "gif"],
    ["image/webp", "webp"],
    ["image/bmp", "bmp"],
    ["image/avif", "avif"],
    ["image/tiff", "tiff"],
    ["image/vnd.microsoft.icon", "ico"],
    ["image/svg+xml", "svg"],
  ]) {
    assert.equal(withTypeExtension("tool-result-1", type, true), `tool-result-1.${extension}`);
  }
  assert.equal(withTypeExtension("tool-result-1", "image/exe", true), "tool-result-1");
});

test("a result whose type is not an image is not shown or offered as one", () => {
  const guard = source.statements.find(
    (node): node is ts.FunctionDeclaration =>
      ts.isFunctionDeclaration(node) && node.name?.text === "isMcpImageResult",
  );
  assert.ok(guard);
  const isMcpImageResult = new Function(
    `${ts.transpile(guard.getText(source), { target: ts.ScriptTarget.ESNext })}; return isMcpImageResult;`,
  )() as (value: unknown) => boolean;
  const result = (...types: string[]) => ({
    text: "ok",
    images: types.map((mimeType) => ({ data: "AAAA", mimeType })),
  });
  assert.equal(isMcpImageResult(result("image/png", "image/JPEG")), true);
  for (const type of ["application/x-msdownload", "text/x-sh", "text/html", "ximage/png", ""]) {
    assert.equal(isMcpImageResult(result(type)), false, type);
    assert.equal(isMcpImageResult(result("image/png", type)), false, type);
  }
});

test("an image from Studio's own image model opens in the viewer, and a video keeps its controls", () => {
  const card = readSrc("components/assistant-ui/tool-ui-image-generation.tsx");
  const figure = card.slice(card.indexOf("function SandboxMediaFigure("), card.indexOf("function GeneratedImagePlaceholder("));
  // The blob outlives the card's object URL, which is revoked on unmount.
  assert.match(figure, /openImageViewer\(\[\{[^\]]*load: \(\) => Promise\.resolve\(blob\)/);
  assert.match(figure, /kind === "image" \? \(\s*<button[^]*?onClick=\{handleOpen\}[^]*?<img[^]*?<\/button>\s*\) : \(\s*<video/);
});

test("the viewer says so when a file doesn't decode, and doesn't offer it for download", () => {
  const viewer = readSrc("components/image-viewer.tsx");
  assert.match(viewer, /fetched\.url === brokenUrl\s*\? \{ key: fetched\.key, failed: true \}/);
  assert.match(viewer, /onError=\{\(\) => setBrokenUrl\(loaded\.url\)\}/);
  assert.match(viewer, /disabled=\{!loaded \|\| "failed" in loaded \|\| !loaded\.blob\}/);
});

test("the viewer closes for a toast's action and when another page opens, not for a toast's close button", () => {
  const viewer = readSrc("components/image-viewer.tsx");
  assert.match(viewer, /!target\.closest\("\[data-sonner-toast\] \[data-action\]"\)\s*\) \{\s*event\.preventDefault\(\);/);
  assert.match(viewer, /if \(pathname !== openedOn\) close\(\);/);
});

test("the viewer covers the Mac window's top, so it carries the drag strip under its buttons", () => {
  const viewer = readSrc("components/image-viewer.tsx");
  const strip = viewer.indexOf("<ModalDragStrip />");
  assert.ok(strip > 0 && strip < viewer.indexOf("<RoundButton", viewer.indexOf("function ViewerBody")));
});
