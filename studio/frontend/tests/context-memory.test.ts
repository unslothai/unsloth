// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function memoryApi(text: string, enabled = true, threadEnabled = true) {
  const urls: URL[] = [];
  const api = loadWithStubs<
    typeof import("../src/features/settings/api/learned-memory.ts")
  >(
    new URL("../src/features/settings/api/learned-memory.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string) => {
          const url = new URL(path, "http://localhost");
          urls.push(url);
          return Response.json(
            url.pathname === "/api/chat/memory-context"
              ? { text, omitted: 1 }
              : {
                  enabled,
                  thread_enabled: threadEnabled,
                  revision: 2,
                  used_bytes: 90,
                  max_bytes: 2048,
                  entries: {
                    ...(url.searchParams.has("project_id")
                      ? {
                          sample: {
                            value: "Project test fact",
                            source_thread_id: "chat/A",
                          },
                        }
                      : {}),
                    other: {
                      value: "A saved fact outside this chat's context",
                    },
                  },
                },
          );
        },
      },
      "@/lib/format-fastapi-error": {},
    },
  );
  return { api, urls };
}

test("shows only the selected personal and project facts, preserving arbitrary fact text", async () => {
  const value = 'Uses "two"\nlines.';
  const { api, urls } = memoryApi(
    [
      "<remembered_facts>",
      "Instructions.",
      `personal.style: ${JSON.stringify(value)}`,
      'project.style: "Rust"',
      "</remembered_facts>",
    ].join("\n"),
  );
  const result = await api.loadChatContextMemory("chat/A", 3000);
  assert.deepEqual(JSON.parse(JSON.stringify(result)), {
    enabled: true,
    omitted: 1,
    savedHere: [],
    groups: [
      { label: "Personal", facts: [{ key: "style", text: value }] },
      { label: "Project", facts: [{ key: "style", text: "Rust" }] },
    ],
  });
  assert.deepEqual(
    urls.map((url) => url.searchParams.get("thread_id")),
    ["chat/A", "chat/A"],
  );
  assert.equal(urls[1].searchParams.get("context_length"), "3000");
});

test("source includes a project fact saved by this chat even when omitted from its prompt", async () => {
  const { api } = memoryApi("");
  const result = await api.loadChatContextMemory(
    "chat/A",
    3000,
    "sample-project",
  );
  assert.equal(result.groups.length, 0);
  assert.deepEqual(result.savedHere, [
    { key: "project.sample", text: "Project test fact", scope: "Project" },
  ]);
  assert.deepEqual(
    (await api.loadChatContextMemory("chat/B", 3000, "sample-project"))
      .savedHere,
    [],
  );
});

test("account and conversation opt-outs skip the facts request", async () => {
  for (const [global, thread] of [
    [false, true],
    [true, false],
  ]) {
    const { api, urls } = memoryApi("", global, thread);
    const result = await api.loadChatContextMemory("chat", 8192);
    assert.equal(result.enabled, false);
    assert.equal(result.groups.length, 0);
    assert.equal(!!result.unavailableReason, !global);
    assert.equal(urls.length, 1);
  }
});

test("an unfamiliar server format remains available as plain text", async () => {
  const { api } = memoryApi("Different memory format.");
  assert.equal(
    (await api.loadChatContextMemory("chat", 8192)).rawText,
    "Different memory format.",
  );
});

test("a standalone consumer renders its own categories and memory without a chat runtime", () => {
  const ui = { react: React, "react/jsx-runtime": jsxRuntime };
  const { ContextSummary } = loadWithStubs<
    typeof import("../src/components/context-summary.tsx")
  >(new URL("../src/components/context-summary.tsx", import.meta.url), {
    ...ui,
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/utils": {
      cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
    },
    "@/lib/copy-to-clipboard": {},
    "lucide-react": {},
  });
  const { ContextMemorySection } = loadWithStubs<
    typeof import("../src/components/context-memory-section.tsx")
  >(new URL("../src/components/context-memory-section.tsx", import.meta.url), {
    ...ui,
    "@/components/ui/switch": {},
  });
  const panel = React.createElement(
    ContextSummary,
    {
      data: {
        used: 200,
        capacity: 800,
        segments: [
          {
            key: "steps",
            label: "Agent steps",
            tokens: 200,
            color: "var(--color-sky-400)",
          },
        ],
      },
    },
    React.createElement(ContextMemorySection, {
      title: "Workspace memory",
      load: async () => {
        throw new Error("A collapsed section must not request memory.");
      },
    }),
  );
  const html = renderToStaticMarkup(panel);
  assert.match(html, /Agent steps/);
  assert.match(html, /25%/);
  assert.match(html, /Workspace memory/);
});
