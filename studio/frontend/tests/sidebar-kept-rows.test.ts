// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { jsxRuntime, open, react, zustandCreate } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

const SOURCE = readSrc("components/app-sidebar.tsx");
const FILE = ts.createSourceFile("app-sidebar.tsx", SOURCE, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);

function functionNamed(name: string, within: ts.Node = FILE): ts.FunctionDeclaration {
  let found: ts.FunctionDeclaration | undefined;
  const visit = (node: ts.Node) => {
    if (ts.isFunctionDeclaration(node) && node.name?.text === name) found = node;
    else ts.forEachChild(node, visit);
  };
  visit(within);
  assert.ok(found, `no function ${name}`);
  return found;
}

test("a kept row is drawn again only for what it shows, and its handlers read the newest list", async () => {
  const code = ts.transpileModule(`${functionNamed("KeptRow").getText(FILE)}\nreturn KeptRow;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
  const KeptRow = new Function("useRef", "useLayoutEffect", "useMemo", code)(react.useRef, react.useLayoutEffect, react.useMemo);
  let draws = 0;
  let title = "before";
  let ids = ["a"];
  const page = open(KeptRow, () => ({
    shows: [title],
    list: { ids },
    children: (list: { current: { ids: string[] } }) => {
      draws += 1;
      return jsxRuntime.jsx("button", { title, onClick: () => list.current.ids });
    },
  }));
  await page.settle();
  ids = ["a", "b"];
  await page.settle();
  assert.equal(draws, 1);
  assert.deepEqual(page.find("button")[0].props.onClick(), ["a", "b"]);
  title = "after";
  await page.settle();
  assert.equal(draws, 2);
  assert.equal(page.find("button")[0].props.title, "after");
});

/** The names of the sidebar itself that `node` uses. */
function sidebarNames(node: ts.Node, owned: Set<string>): Set<string> {
  const names = new Set<string>();
  const visit = (at: ts.Node) => {
    if (ts.isTypeNode(at)) return;
    if (ts.isIdentifier(at) && owned.has(at.text)) {
      const { parent } = at;
      const isKey =
        (ts.isPropertyAccessExpression(parent) && parent.name === at) ||
        (ts.isPropertyAssignment(parent) && parent.name === at) ||
        ts.isJsxAttribute(parent);
      if (!isKey) names.add(at.text);
    }
    ts.forEachChild(at, visit);
  };
  visit(node);
  return names;
}

const declaredIn = (body: ts.Block) => {
  const names = new Map<string, ts.Node | undefined>();
  const bind = (name: ts.BindingName, from: ts.Node | undefined) => {
    if (ts.isIdentifier(name)) names.set(name.text, from);
    else for (const element of name.elements) if (ts.isBindingElement(element)) bind(element.name, from);
  };
  for (const statement of body.statements) {
    if (ts.isVariableStatement(statement)) for (const d of statement.declarationList.declarations) bind(d.name, d.initializer);
    if (ts.isFunctionDeclaration(statement) && statement.name) names.set(statement.name.text, undefined);
  }
  return names;
};

// The same function in every draw: state setters, store actions, and helpers that only read refs.
const STEADY = ["latest", "dnd", "togglePinnedChat", "setHomeIfEmptyId", "clearSelection", "rowDragProps"];

for (const [name, shownCount] of [
  ["renderChatSidebarItem", 21],
  ["renderProjectFolderRow", 13],
] as const) {
  test(`${name}: everything the kept row draws from is in its list of shown values`, () => {
    const sidebar = functionNamed("AppSidebar").body as ts.Block;
    const row = functionNamed(name, sidebar);
    const own = declaredIn(row.body as ts.Block);
    const params = new Set(row.parameters.map((p) => p.name.getText(FILE)));
    const owned = new Set([...declaredIn(sidebar).keys(), ...own.keys(), ...params]);
    const kept: ts.JsxElement[] = [];
    const visit = (node: ts.Node) => {
      if (ts.isJsxElement(node) && node.openingElement.tagName.getText(FILE) === "KeptRow") kept.push(node);
      ts.forEachChild(node, visit);
    };
    visit(row);
    assert.equal(kept.length, 1);
    const attribute = kept[0].openingElement.attributes.properties.find(
      (p): p is ts.JsxAttribute => ts.isJsxAttribute(p) && p.name.getText(FILE) === "shows",
    );
    const shows = (attribute?.initializer as ts.JsxExpression).expression as ts.ArrayLiteralExpression;
    const shown = new Set(shows.elements.map((element) => element.getText(FILE).replace("?.", ".")));
    assert.equal(shown.size, shownCount);
    const checked = new Set<string>();
    const check = (node: ts.Node) => {
      for (const used of sidebarNames(node, owned)) {
        if (shown.has(used) || STEADY.includes(used) || checked.has(used)) continue;
        checked.add(used);
        if (params.has(used) || [...shown].some((value) => value.startsWith(`${used}.`))) {
          // An object made anew for every draw: each field read must be shown.
          const text = node.getText(FILE);
          for (const [, field] of text.matchAll(new RegExp(`(?<![\\w.])${used}\\??\\.(\\w+)`, "g"))) {
            assert.ok([...shown].some((value) => value.startsWith(`${used}.${field}`)), `${used}.${field} is not in shows`);
          }
          continue;
        }
        const from = own.get(used);
        assert.ok(from, `${used} is not in shows`);
        check(from);
      }
    };
    for (const child of kept[0].children) if (ts.isJsxExpression(child) && child.expression) check(child.expression);
  });
}

test("typing a new name stays inside the rename dialog", () => {
  const inputs = (node: ts.Node) => node.getText(FILE).match(/<Input\s[^>]*?value=\{(\w+)\}/g) ?? [];
  assert.equal(inputs(functionNamed("RenameDialog")).length, 1);
  assert.equal(inputs(functionNamed("AppSidebar")).length, 0, "a key typed there draws every row");
});

test("pins read again without a change leave the sidebar's list as it is", async () => {
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: () => "mark", setItem: () => {} } });
  Object.defineProperty(globalThis, "window", { configurable: true, value: { location: { origin: "" } } });
  let publish = (_ids: string[]) => {};
  const usePinnedChatsStore = zustandCreate(() => ({ pinnedIds: [] }));
  const nothing = new Proxy({}, { get: () => () => ({}) });
  const { refreshPinnedChats } = loadWithStubs<{ refreshPinnedChats: () => Promise<void> }>(
    new URL("../src/features/chat/sync-pinned-chats.ts", import.meta.url),
    new Proxy(
      {
        "@/features/auth": { AUTH_SESSION_MARK_KEY: "mark", hasAuthToken: () => true },
        "./stores/pinned-chats-store": { usePinnedChatsStore, setPinnedChatsActions: () => {}, discardUnboundPinEdits: () => {} },
        "./utils/pinned-chats-sync": {
          createPinnedChatsSync: (options: { publish: typeof publish }) => {
            publish = options.publish;
            return { refresh: async () => {} };
          },
        },
      } as Record<string, unknown>,
      { has: () => true, get: (from, name) => from[String(name)] ?? nothing },
    ),
  );
  await refreshPinnedChats();
  publish(["a", "b"]);
  const shown = usePinnedChatsStore.getState().pinnedIds;
  assert.deepEqual(shown, ["a", "b"]);
  publish(["a", "b"]);
  assert.equal(usePinnedChatsStore.getState().pinnedIds, shown);
  publish(["b", "a"]);
  assert.deepEqual(usePinnedChatsStore.getState().pinnedIds, ["b", "a"]);
});
