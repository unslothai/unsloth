// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Rolldown splits by which pages share a module, so a start fetched about 380 files, half of them
// under 2 KB. All of them load on every start (main.tsx fetches the Chat page on any route), so
// they ship as a few large files: what the entry imports, and what the Chat page imports on top.

import { type Plugin, minifySync, normalizePath } from "vite";

const CHAT_PAGE_MODULE = "/src/features/chat/chat-page.tsx";

// One file each started the macOS app later than the many small ones: WebKit reads a file only once
// it is complete. In a few parts it reads the first while the next arrive.
const PARTS = 4;
const SMALLEST_PART = 250_000;

type ModuleGraph = {
  getModuleIds(): Iterable<string>;
  getModuleInfo(id: string): {
    isEntry?: boolean;
    importedIds: readonly string[];
    code?: string | null;
  } | null;
};

/** What `root` imports statically, in the order it runs: every module after its own imports. */
export function runOrder(graph: ModuleGraph, root: string): string[] {
  const order: string[] = [];
  const seen = new Set([root]);
  // Once per module: Rolldown builds the info anew on every call, and the icon index imports 6,059.
  const visit = (id: string) => ({
    id,
    imports: graph.getModuleInfo(id)?.importedIds ?? [],
    next: 0,
  });
  const stack = [visit(root)];
  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    if (top.next === top.imports.length) {
      order.push(top.id);
      stack.pop();
      continue;
    }
    const id = top.imports[top.next];
    top.next += 1;
    if (!seen.has(id)) {
      seen.add(id);
      stack.push(visit(id));
    }
  }
  return order;
}

/**
 * Module id to its part, for parts of about equal size that run one after the other. A cut through
 * an import cycle would change the order the cycle runs in, so there is none.
 */
export function cutIntoParts(
  graph: ModuleGraph,
  order: string[],
  smallest = SMALLEST_PART,
): Map<string, number> {
  const position = new Map(order.map((id, index) => [id, index]));
  // The icon package's index names every icon; nearly all are dropped from the build.
  const size = (id: string) =>
    id.includes("/core-free-icons/")
      ? 0
      : (graph.getModuleInfo(id)?.code?.length ?? 0);
  const total = order.reduce((sum, id) => sum + size(id), 0);
  const partSize = Math.max(total / PARTS, smallest);
  const parts = new Map<string, number>();
  let part = 0;
  let filled = 0;
  let cycleEnd = 0;
  for (const [index, id] of order.entries()) {
    parts.set(id, part);
    filled += size(id);
    for (const imported of graph.getModuleInfo(id)?.importedIds ?? []) {
      cycleEnd = Math.max(cycleEnd, position.get(imported) ?? 0);
    }
    if (
      cycleEnd <= index &&
      part < PARTS - 1 &&
      filled >= (part + 1) * partSize
    ) {
      part += 1;
    }
  }
  return parts;
}

type StartParts = { entry: Map<string, number>; chat: Map<string, number> };

/** The modules a start runs, by the part they ship in; a module left out is split as before. */
export function startParts(graph: ModuleGraph, smallest?: number): StartParts {
  const ids = [...graph.getModuleIds()];
  const entries = ids.filter((id) => graph.getModuleInfo(id)?.isEntry);
  // A file runs as a whole: with a second page in the build, one page would run the other's.
  if (entries.length !== 1) {
    return { entry: new Map(), chat: new Map() };
  }
  const chatPage = ids.find((id) =>
    normalizePath(id).endsWith(CHAT_PAGE_MODULE),
  );
  // The page itself keeps its own small file: import("./chat-page") and the preload look for it.
  const chat = chatPage
    ? runOrder(graph, chatPage).filter((id) => id !== chatPage)
    : [];
  return {
    entry: cutIntoParts(graph, runOrder(graph, entries[0]), smallest),
    chat: cutIntoParts(graph, chat, smallest),
  };
}

/**
 * The same code with every character above ASCII written as an escape. A browser keeps a file that holds one
 * character above U+00FF at two bytes for each of its characters, and in the start files 8,800 of them did
 * that to 7.3 million. Text a program can see unescaped (String.raw, licenses) stays as it is.
 */
export function asciiOnly(fileName: string, code: string): string {
  const { code: ascii, errors } = minifySync(fileName, code, {
    module: true,
    compress: false,
    mangle: false,
    codegen: { asciiOnly: true, legalComments: "inline" },
  });
  if (errors.length > 0) {
    throw new Error(`${fileName}: ${errors[0].message}`);
  }
  return ascii;
}

const START_FILE = /^(startup|chat-start)-\d+$/;

export function joinStartFiles(smallest?: number): Plugin {
  let parts: StartParts = { entry: new Map(), chat: new Map() };
  let minified = true;
  const numbers = Array.from({ length: PARTS }, (_, index) => index);
  return {
    name: "join-start-files",
    apply: "build",
    config: () => ({
      build: {
        rolldownOptions: {
          output: {
            codeSplitting: {
              // A group takes its modules' imports along, so the one that runs first comes first.
              groups: [
                ...numbers.map((part) => ({
                  name: `startup-${part}`,
                  tags: ["$initial" as const],
                  test: (id: string) => parts.entry.get(id) === part,
                  priority: 2 * PARTS - part,
                })),
                ...numbers.map((part) => ({
                  name: `chat-start-${part}`,
                  test: (id: string) => parts.chat.get(id) === part,
                  priority: PARTS - part,
                })),
              ],
            },
          },
        },
      },
    }),
    configResolved(config) {
      minified = Boolean(config.build.minify);
    },
    buildEnd(error) {
      if (!error) {
        parts = startParts(this, smallest);
      }
    },
    // Not for every file: the catalogs of non-Latin scripts are smaller at two bytes.
    generateBundle(_options, bundle) {
      if (!minified || parts.entry.size === 0) {
        return;
      }
      for (const chunk of Object.values(bundle)) {
        if (
          chunk.type === "chunk" &&
          !chunk.map &&
          (chunk.isEntry || START_FILE.test(chunk.name))
        ) {
          chunk.code = asciiOnly(chunk.fileName, chunk.code);
        }
      }
    },
    // import() of a module in these files (a cycle breaker, say) splits nothing off them.
    onLog(_level, log) {
      if (
        log.code === "INEFFECTIVE_DYNAMIC_IMPORT" &&
        log.id &&
        (parts.entry.has(log.id) || parts.chat.has(log.id))
      ) {
        return false;
      }
    },
  };
}
