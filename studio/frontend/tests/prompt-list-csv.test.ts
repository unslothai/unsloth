// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import vm from "node:vm";
import ts from "./helpers/typescript.mjs";
import * as csvExport from "../src/features/chat/utils/csv-export.ts";
import { parseCsv } from "../src/features/chat/utils/csv-parse.ts";

import { readSrc } from "./helpers/kit.ts";

type List = { id: string; name: string; items: string[] };

const SOURCE = readSrc(
  "features/chat/prompt-storage/prompt-storage-dialog.tsx",
);

function slice(start: string, end: string): string {
  const from = SOURCE.indexOf(start);
  const to = SOURCE.indexOf(end);
  assert.ok(from !== -1 && to > from, `${start} not found`);
  return SOURCE.slice(from, to);
}

// The real exporter and importer, with the download and the store replaced by spies.
function listCsv(activeTab = "prompts") {
  const javascript = ts.transpileModule(
    [
      slice("function exportAllListsCsv(", "function contentBlocksToText("),
      slice(
        "async function importPromptsFromText(",
        "async function importCollectionFromText(",
      ),
      slice("const handleImportFile =", "const bulkExportDisabled ="),
      "globalThis.__lists = { exportAllListsCsv, importListsFromText, handleImportFile };",
    ].join("\n"),
    {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
      },
    },
  ).outputText;
  const downloads: string[] = [];
  const saved: List[] = [];
  const prompts: string[] = [];
  const refreshed: string[] = [];
  let ids = 0;
  const context: Record<string, unknown> = {
    exports: {},
    ...csvExport,
    activeTab,
    useCallback: (fn: unknown) => fn,
    toast: { success() {}, warning() {}, error: assert.fail },
    refreshEntries: () => refreshed.push("prompts"),
    refreshLists: () => refreshed.push("lists"),
    bulkSavePromptEntries: async (entries: { text: string }[]) => {
      prompts.push(...entries.map((entry) => entry.text));
    },
    parseCsv,
    newId: () => `new-${++ids}`,
    now: () => 0,
    downloadBlob: async (body: string) => {
      downloads.push(body);
    },
    bulkSavePromptLists: async (lists: List[]) => {
      saved.push(...lists);
    },
  };
  vm.runInNewContext(javascript, context);
  const { exportAllListsCsv, importListsFromText, handleImportFile } = context.__lists as {
    handleImportFile: (event: unknown) => Promise<void>;
    exportAllListsCsv: (lists: List[]) => Promise<void>;
    importListsFromText: (
      text: string,
      isCsv: boolean,
    ) => Promise<{ count: number }>;
  };
  return {
    async importFile(text: string, name = "from-studio.csv") {
      const file = { name, text: async () => text };
      await handleImportFile({ target: { files: [file] } });
      return { prompts, lists: lists(saved), refreshed };
    },
    async exportCsv(lists: List[]): Promise<string> {
      downloads.length = 0;
      await exportAllListsCsv(lists);
      return downloads[0];
    },
    async importCsv(text: string): Promise<List[]> {
      saved.length = 0;
      await importListsFromText(text, true);
      return [...saved];
    },
  };
}

// Copy out of the vm realm: deepStrictEqual compares prototypes.
const lists = (entries: List[]) =>
  entries.map(({ name, items }) => ({ name, items: [...items] }));

test("a CSV export of several lists imports back as the same lists, even when they share a name", async () => {
  const { exportCsv, importCsv } = listCsv();
  const original: List[] = [
    { id: "a", name: "Review", items: ["A1", "A2"] },
    { id: "b", name: "Review", items: ["B1", 'Say "hi", then\nwave'] },
    { id: "c", name: "Code", items: ["C1"] },
  ];

  const body = await exportCsv(original);
  assert.ok(body.startsWith("﻿list,list_name,order,prompt_text\n"), body);

  const imported = await importCsv(body);
  assert.deepEqual(lists(imported), lists(original));
  assert.deepEqual(
    imported.map(({ id }) => id),
    ["new-1", "new-2", "new-3"],
  );
});

test("a CSV export of one list keeps the list_name,order,prompt_text layout", async () => {
  const { exportCsv, importCsv } = listCsv();
  const original: List[] = [{ id: "a", name: "Review", items: ["A1", "A2"] }];

  const body = await exportCsv(original);
  assert.ok(body.startsWith("﻿list_name,order,prompt_text\n"), body);
  assert.deepEqual(lists(await importCsv(body)), lists(original));
});

test("a list_name,order,prompt_text CSV still imports one list per name, in order", async () => {
  const { importCsv } = listCsv();
  const row = (...cells: string[]) => cells.map(csvExport.csvEscape).join(",");
  const doc = csvExport.csvDocument([
    "list_name,order,prompt_text",
    row("Review", "2", "second"),
    row("Other", "1", "only"),
    row("Review", "1", "first"),
    row("Review", "3", " \n "),
  ]);

  assert.deepEqual(lists(await importCsv(doc)), [
    { name: "Review", items: ["first", "second"] },
    { name: "Other", items: ["only"] },
  ]);
});

test("a prompt list CSV round trip preserves whitespace in prompt text", async () => {
  const { exportCsv, importCsv } = listCsv();
  const original: List[] = [
    { id: "a", name: "Python", items: ["    print(42)\n", "\nuse this prefix "] },
  ];

  const imported = await importCsv(await exportCsv(original));
  assert.deepEqual(lists(imported), lists(original));
});

test("Import reads Studio CSVs by header from either Prompt Storage tab", async () => {
  const original = [
    { id: "a", name: "Review", items: ["One", "Two"] },
    { id: "b", name: "Review", items: ["First", 'Say "hi", then\nwave'] },
  ];
  for (const tab of ["prompts", "lists"]) {
    for (const entries of [original.slice(0, 1), original]) {
      const { exportCsv, importFile } = listCsv(tab);
      const csv = await exportCsv(entries);
      assert.deepEqual(await importFile(csv), {
        prompts: [], lists: lists(entries), refreshed: ["lists"],
      });
    }
    const csv = '\uFEFF"Name",TEXT\r\nRevision,"Hello, world"';
    assert.deepEqual(await listCsv(tab).importFile(csv), {
      prompts: ["Hello, world"], lists: [], refreshed: ["prompts"],
    });
  }
});

test("Import reads Studio JSONL by record shape from either Prompt Storage tab", async () => {
  for (const tab of ["prompts", "lists"]) {
    assert.deepEqual(await listCsv(tab).importFile('\n{"name":"Trip","items":["One","Two"]}\n', "a.jsonl"), {
      prompts: [], lists: [{ name: "Trip", items: ["One", "Two"] }], refreshed: ["lists"],
    });
    assert.deepEqual(await listCsv(tab).importFile('{"name":"Greeting","text":"Hello"}', "a.jsonl"), {
      prompts: ["Hello"], lists: [], refreshed: ["prompts"],
    });
  }
});

test("Import keeps the open tab for files Studio did not write", async () => {
  const custom = "name,body,notes\nGreeting,Hello,World";
  assert.deepEqual((await listCsv("prompts").importFile(custom)).prompts, ["Hello"]);
  assert.deepEqual((await listCsv("lists").importFile(custom)).lists, [{ name: "Greeting", items: ["World"] }]);
  for (const text of ["", "null", "not json", '{"text":"a","items":["b"]}']) {
    for (const tab of ["prompts", "lists"]) {
      assert.deepEqual((await listCsv(tab).importFile(text, "a.jsonl")).refreshed, [tab]);
    }
  }
});
