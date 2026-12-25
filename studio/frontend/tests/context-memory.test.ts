// SPDX-License-Identifier: AGPL-3.0-only

import assert from "node:assert/strict";
import test from "node:test";
import * as React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function memoryApi(body: object) {
  const urls: URL[] = [];
  const api = loadWithStubs<
    typeof import("../src/features/settings/api/learned-memory.ts")
  >(
    new URL("../src/features/settings/api/learned-memory.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string) => {
          urls.push(new URL(path, "http://localhost"));
          return Response.json(body);
        },
      },
      "@/lib/format-fastapi-error": {},
    },
  );
  return { api, urls };
}

test("reads selected facts and chat attribution independently of prompt wording", async () => {
  const personal = {
    scope: "personal",
    key: "style",
    value: 'Uses "two"\nlines.',
  };
  const project = { scope: "project", key: "style", value: "Rust" };
  const omitted = {
    scope: "project",
    key: "sample",
    value: "An omitted project fact",
  };
  const snapshot = {
    status: "enabled",
    omitted: 1,
    facts: [personal, project],
    saved_here: [omitted],
  };
  const { api, urls } = memoryApi({
    ...snapshot,
    text: "An arbitrary prompt format.",
  });
  assert.deepEqual(
    await api.loadChatContextMemory("chat/A", 3000, "load error"),
    snapshot,
  );
  assert.deepEqual(
    urls.map((url) => url.pathname),
    ["/api/chat/memory-context"],
  );
  assert.equal(urls[0].searchParams.get("thread_id"), "chat/A");
  assert.equal(urls[0].searchParams.get("context_length"), "3000");
});

test("a connection chat lets the backend size memory like the chat request", async () => {
  const snapshot = { status: "enabled", omitted: 0, facts: [], saved_here: [] };
  const { api, urls } = memoryApi(snapshot);
  await api.loadChatContextMemory("chat", null, "load error", {
    providerType: "openrouter",
    providerId: "conn-1",
    model: "vendor/new-model",
    compactionPercent: 75,
    contextWindow: 131072,
  });
  const params = urls[0].searchParams;
  assert.equal(params.get("context_length"), null);
  assert.equal(params.get("provider_type"), "openrouter");
  assert.equal(params.get("provider_id"), "conn-1");
  assert.equal(params.get("model"), "vendor/new-model");
  assert.equal(params.get("compaction_percent"), "75");
  assert.equal(params.get("context_window"), "131072");
});

test("distinguishes why a chat has no memory", async () => {
  for (const status of [
    "settings_disabled",
    "project_disabled",
    "thread_disabled",
    "missing_thread",
  ]) {
    const snapshot = { status, omitted: 0, facts: [], saved_here: [] };
    const { api } = memoryApi(snapshot);
    assert.deepEqual(
      await api.loadChatContextMemory("chat", 8192, "load error"),
      snapshot,
    );
  }
});

test("settings can read the original memory response", async () => {
  const { api } = memoryApi({ text: "Legacy prompt.", omitted: 2 });
  assert.deepEqual(await api.getMemoryContext("chat", 8192), {
    text: "Legacy prompt.",
    omitted: 2,
  });
  await assert.rejects(
    api.loadChatContextMemory("chat", 8192, "localized error"),
    {
      message: "localized error",
    },
  );
});

test("memory settings carry the project's memory mode when the server sends it", async () => {
  const base = {
    enabled: true,
    thread_enabled: true,
    revision: 0,
    used_bytes: 0,
    max_bytes: 2048,
    entries: {},
  };
  for (const mode of ["default", "project_only", "off"]) {
    const { api } = memoryApi({ ...base, project_mode: mode });
    assert.equal((await api.requestLearnedMemory("thread_id=t")).project_mode, mode);
  }
  for (const body of [base, { ...base, project_mode: "personal" }]) {
    const { api } = memoryApi(body);
    assert.equal((await api.requestLearnedMemory("")).project_mode, undefined);
  }
});

test("a standalone consumer renders its own categories and memory without a chat runtime", () => {
  const ui = { react: React, "react/jsx-runtime": jsxRuntime };
  const ContextSummaryModule = loadWithStubs<
    typeof import("../src/components/context-summary.tsx")
  >(new URL("../src/components/context-summary.tsx", import.meta.url), {
    ...ui,
    "@/i18n": {
      useT: () => (key: string, values?: { tokens?: string }) =>
        [key, values?.tokens].filter(Boolean).join(" "),
    },
    "@/lib/utils": {
      cn: (...values: unknown[]) => values.filter(Boolean).join(" "),
    },
    "@/lib/copy-to-clipboard": {},
    "@/lib/chevron-icons": {},
    "@hugeicons/react": { HugeiconsIcon: () => null },
  });
  const { ContextSummary } = ContextSummaryModule;
  const { ContextMemorySection } = loadWithStubs<
    typeof import("../src/components/context-memory-section.tsx")
  >(new URL("../src/components/context-memory-section.tsx", import.meta.url), {
    ...ui,
    "@/components/context-summary": { DisclosureSummary: ContextSummaryModule.DisclosureSummary },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/chevron-icons": {},
    "@hugeicons/react": { HugeiconsIcon: () => null },
  });
  const panel = React.createElement(
    ContextSummary,
    {
      technicalDetails: "Generation usage",
      data: {
        used: 1759,
        capacity: 7024,
        compactAt: 5268,
        segments: [
          {
            key: "steps",
            label: "Agent steps",
            tokens: 1759,
            color: "var(--color-sky-400)",
          },
        ],
      },
    },
    React.createElement(ContextMemorySection, {
      title: "Workspace memory",
      load: async () => ({ status: "enabled" as const, facts: [], saved_here: [], omitted: 0 }),
    }),
  );
  const html = renderToStaticMarkup(panel);
  assert.match(html, /Agent steps/);
  assert.match(html, /25%/);
  assert.match(html, /Workspace memory/);
  const technical = html.match(/<details[^>]*>.*<\/details>/)?.[0];
  assert.ok(technical);
  assert.match(technical, /common\.technicalDetails/);
  assert.match(technical, /<dt>Agent steps<\/dt><dd[^>]*>1,759<\/dd>/);
  assert.match(technical, /context\.compactsAt 5,268/);
  assert.match(technical, /Generation usage/);

  const inline = renderToStaticMarkup(
    React.createElement(ContextSummary, {
      data: panel.props.data,
      exactCounts: true,
    }),
  );
  assert.match(inline, /aria-hidden="true">1,759<\/span>/);
  assert.match(inline, /context\.compactsAt 5,268/);
});

test("the memory list says how many there are, what this chat saved, and why there are none", () => {
  const fact = (key: string, scope = "personal") => ({ scope, key, value: `fact ${key}` });
  const render = (snapshot: object) => {
    let first = true;
    const { ContextMemorySection } = loadWithStubs<
      typeof import("../src/components/context-memory-section.tsx")
    >(new URL("../src/components/context-memory-section.tsx", import.meta.url), {
      // The first state is the loaded snapshot, which static markup would never fetch.
      react: {
        ...React,
        useState: (initial: unknown) => {
          const value = first ? snapshot : initial;
          first = false;
          return [value, () => {}];
        },
      },
      "react/jsx-runtime": jsxRuntime,
      "@/components/context-summary": {
        DisclosureSummary: ({ value }: { value: React.ReactNode }) =>
          React.createElement("summary", null, value),
      },
      "@/i18n": {
        useT: () => (key: string, values?: { count?: number }) =>
          [key, values?.count].filter((part) => part !== undefined).join(" "),
      },
      "@/lib/chevron-icons": {},
      "@hugeicons/react": { HugeiconsIcon: () => null },
    });
    return renderToStaticMarkup(
      React.createElement(ContextMemorySection, { load: async () => snapshot as never }),
    );
  };
  const loaded = { status: "enabled", facts: [], saved_here: [], omitted: 0 };

  const mixed = render({
    ...loaded,
    facts: [fact("old"), fact("new"), fact("new", "project")],
    saved_here: [fact("new")],
  });
  assert.match(mixed, /<summary>3<\/summary>/);
  assert.equal(mixed.match(/context\.memorySavedHere/g)?.length, 1);
  assert.equal(mixed.match(/context\.memoryProject/g)?.length, 1);
  assert.ok(mixed.indexOf("fact new") < mixed.indexOf("fact old"), "this chat's own come first");

  const many = render({ ...loaded, facts: Array.from({ length: 9 }, (_, i) => fact(`${i}`)), omitted: 2 });
  assert.equal(many.match(/<li/g)?.length, 4);
  assert.match(many, /context\.memoryShowAll 9/);
  assert.match(many, /context\.memoryOmitted 2/);

  assert.match(render(loaded), /context\.memoryNone/);
  assert.match(render({ ...loaded, status: "thread_disabled" }), /memoryOff<\/summary>.*memoryThreadDisabled/);
});
