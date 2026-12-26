// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Plugin, minifySync, normalizePath } from "vite";

const CHAT_PAGE_MODULE = "/src/features/chat/chat-page.tsx";

// WebKit reads a file only once complete.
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

export function runOrder(graph: ModuleGraph, root: string): string[] {
  const order: string[] = [];
  const seen = new Set([root]);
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

/** Never cut an import cycle: it would change its run order. */
export function cutIntoParts(
  graph: ModuleGraph,
  order: string[],
  smallest = SMALLEST_PART,
): Map<string, number> {
  const position = new Map(order.map((id, index) => [id, index]));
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

export function startParts(graph: ModuleGraph, smallest?: number): StartParts {
  const ids = [...graph.getModuleIds()];
  const entries = ids.filter((id) => graph.getModuleInfo(id)?.isEntry);
  // A file runs as a whole; a second page entry would run the other page.
  if (entries.length !== 1) {
    return { entry: new Map(), chat: new Map() };
  }
  const chatPage = ids.find((id) =>
    normalizePath(id).endsWith(CHAT_PAGE_MODULE),
  );
  const chat = chatPage
    ? runOrder(graph, chatPage).filter((id) => id !== chatPage)
    : [];
  return {
    entry: cutIntoParts(graph, runOrder(graph, entries[0]), smallest),
    chat: cutIntoParts(graph, chat, smallest),
  };
}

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
    // Not every file: non-Latin catalogs are smaller at two bytes.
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
