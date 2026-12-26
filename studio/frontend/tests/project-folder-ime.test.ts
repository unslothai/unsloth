// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
} from "../src/features/chat/utils/composer-preferences.ts";
import { readSrc } from "./helpers/kit.ts";

const FILE = "features/chat/projects-page.tsx";

function folderInputAttrs() {
  const source = ts.createSourceFile(
    FILE,
    readSrc(FILE),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  const matches: ts.JsxAttributes[] = [];
  function visit(node: ts.Node) {
    if (
      ts.isJsxSelfClosingElement(node) &&
      node.tagName.getText(source) === "Input" &&
      node.attributes.getText(source).includes("commitFolderDialog(draft)")
    ) {
      matches.push(node.attributes);
    }
    ts.forEachChild(node, visit);
  }
  visit(source);
  assert.equal(matches.length, 1, "unique folder name input");
  return { source, attrs: matches[0] };
}

function compile(text: string, deps: Record<string, unknown>) {
  const code = ts.transpileModule(`return (${text});`, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.None,
    },
  }).outputText;
  return new Function(...Object.keys(deps), code)(...Object.values(deps));
}

function fixture() {
  const { source, attrs } = folderInputAttrs();
  const folderImeRef = { current: newInputImeState() };
  const effects: string[] = [];
  const spread = attrs.properties.find(ts.isJsxSpreadAttribute);
  assert.ok(spread, "folder input spreads IME handlers");
  const ime = compile(spread.expression.getText(source), {
    inputImeHandlers,
    folderImeRef,
  });
  const keyAttr = attrs.properties.find(
    (a): a is ts.JsxAttribute =>
      ts.isJsxAttribute(a) && a.name.getText(source) === "onKeyDown",
  );
  assert.ok(keyAttr?.initializer && ts.isJsxExpression(keyAttr.initializer));
  const onKey = compile(keyAttr.initializer.expression!.getText(source), {
    imeOwnsInputKeydown,
    folderImeRef,
    draft: "Folder",
    commitFolderDialog: () => effects.push("submit"),
  }) as (event: object) => void;
  let now = 1000;
  function key({ isComposing = false, keyCode = 13, advance = 1000 } = {}) {
    now += advance;
    onKey({
      key: "Enter",
      keyCode,
      metaKey: false,
      ctrlKey: false,
      shiftKey: false,
      altKey: false,
      repeat: false,
      timeStamp: now,
      nativeEvent: { isComposing },
      preventDefault: () => effects.push("prevent"),
    });
  }
  return {
    effects,
    key,
    start: () => ime.onCompositionStart(),
    end: () => ime.onCompositionEnd({ timeStamp: now + 999 }),
  };
}

const submits = (effects: string[]) =>
  effects.filter((e) => e === "submit").length;

test("folder name: IME candidate Enter does not save or preventDefault", () => {
  const f = fixture();
  f.start();
  f.key({ isComposing: true });
  assert.deepEqual(f.effects, []);
  f.end();
  f.key({ keyCode: 229 });
  assert.equal(submits(f.effects), 1);
});

test("folder name: WebKit compositionend-before-keydown waits for a separate Enter", () => {
  const f = fixture();
  f.start();
  f.end();
  f.key({ keyCode: 229 });
  assert.equal(submits(f.effects), 0);
  f.key({ keyCode: 229, advance: 100 });
  assert.equal(submits(f.effects), 1);
});

test("folder name: plain Enter saves", () => {
  const f = fixture();
  f.key();
  assert.deepEqual(f.effects, ["prevent", "submit"]);
});
