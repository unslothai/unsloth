// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  PALETTE_PERMISSION_MODES,
  ejectableLoadedModels,
  isDirectPermissionMode,
  isScheduledTaskActive,
  loadedModelSubtitle,
  retryShortcutUntilHandled,
  runPaletteUnload,
  scheduleAfterModalClose,
  scheduledTaskKeywords,
  sortRunnableScheduledTasks,
  unloadAllLoadedModels,
} from "../src/components/command-palette-helpers.ts";
import type { LoadedModelEntry } from "../src/features/loaded-models/loaded-models-sources.ts";
import type { ScheduledTask } from "../src/features/scheduled-tasks/api.ts";
import { en } from "../src/i18n/locales/en.ts";

function makeLoadedModel(
  overrides: Partial<LoadedModelEntry> = {},
): LoadedModelEntry {
  return {
    id: "chat:qwen3-8b",
    kind: "text",
    source: "chat",
    name: "Qwen/Qwen3-8B-GGUF",
    detail: "Q4_K_M · CUDA",
    residentMib: 4096,
    residentOnGpu: true,
    ...overrides,
  };
}

function makeScheduledTask(
  overrides: Partial<ScheduledTask> = {},
): ScheduledTask {
  return {
    id: "task-1",
    title: "Daily Digest",
    named: true,
    prompt: "Summarize updates",
    schedule: { kind: "daily", time: "09:00" },
    timezone: "UTC",
    enabled: true,
    status: "active",
    model: "Qwen/Qwen3-8B",
    reasoningEffort: null,
    allowModelLoad: false,
    archiveSuccessful: false,
    projectId: null,
    notify: "all",
    nextRunAt: Date.now() + 60_000,
    lastRun: null,
    createdAt: Date.now() - 60_000,
    updatedAt: Date.now() - 60_000,
    ...overrides,
  };
}

test("PALETTE_PERMISSION_MODES exposes safe modes and excludes full access", () => {
  assert.deepEqual([...PALETTE_PERMISSION_MODES], ["ask", "auto", "off"]);
  assert.equal(isDirectPermissionMode("ask"), true);
  assert.equal(isDirectPermissionMode("auto"), true);
  assert.equal(isDirectPermissionMode("off"), true);
  assert.equal(isDirectPermissionMode("full"), false);
});

test("ejectableLoadedModels excludes models that are still loading without mutating input", () => {
  const ready = makeLoadedModel({ id: "chat:1" });
  const loading = makeLoadedModel({ id: "image:2", kind: "image", source: "image", loading: true });
  const inactive = makeLoadedModel({ id: "video:3", kind: "video", source: "video", inactive: true });
  const input = [ready, loading, inactive];

  const result = ejectableLoadedModels(input);
  assert.deepEqual(
    result.map((entry) => entry.id),
    ["chat:1", "video:3"],
  );
  assert.equal(input.length, 3);
});

test("unloadAllLoadedModels skips loading entries and returns zero summary on empty input", async () => {
  let called = 0;
  const eject = async () => {
    called += 1;
  };

  assert.deepEqual(await unloadAllLoadedModels([], eject), {
    attempted: 0,
    succeeded: 0,
    failed: 0,
    errors: [],
  });
  assert.deepEqual(
    await unloadAllLoadedModels([makeLoadedModel({ loading: true })], eject),
    {
      attempted: 0,
      succeeded: 0,
      failed: 0,
      errors: [],
    },
  );
  assert.equal(called, 0);
});

test("unloadAllLoadedModels unloads all ejectable models and reports full success", async () => {
  const unloaded: string[] = [];
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "image:2", kind: "image", source: "image" }),
    makeLoadedModel({ id: "video:3", kind: "video", source: "video", loading: true }),
  ];

  const result = await unloadAllLoadedModels(entries, async (entry) => {
    unloaded.push(entry.id);
  });

  assert.deepEqual(unloaded, ["chat:1", "image:2"]);
  assert.deepEqual(result, {
    attempted: 2,
    succeeded: 2,
    failed: 0,
    errors: [],
  });
});

test("unloadAllLoadedModels does not count a declined stop-chats prompt as a failure", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "image:2", kind: "image", source: "image" }),
  ];
  const outcomes: Record<string, { status: string }> = {
    "chat:1": { status: "declined" },
    "image:2": { status: "ejected" },
  };
  const eject = async (entry: LoadedModelEntry) => outcomes[entry.id];

  assert.deepEqual(await unloadAllLoadedModels(entries, eject), {
    attempted: 1,
    succeeded: 1,
    failed: 0,
    errors: [],
  });
  assert.deepEqual(
    await unloadAllLoadedModels([entries[0]], eject),
    { attempted: 0, succeeded: 0, failed: 0, errors: [] },
  );
});

test("unloadAllLoadedModels serializes ejects so chat-stop confirmations cannot cancel each other", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "chat:2" }),
    makeLoadedModel({ id: "image:3", kind: "image", source: "image" }),
  ];

  let active = 0;
  let maxConcurrent = 0;
  const order: string[] = [];

  const result = await unloadAllLoadedModels(entries, async (entry) => {
    active += 1;
    maxConcurrent = Math.max(maxConcurrent, active);
    order.push(`start:${entry.id}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
    order.push(`end:${entry.id}`);
    active -= 1;
    return { status: "ejected" };
  });

  assert.equal(maxConcurrent, 1);
  assert.deepEqual(order, [
    "start:chat:1",
    "end:chat:1",
    "start:chat:2",
    "end:chat:2",
    "start:image:3",
    "end:image:3",
  ]);
  assert.deepEqual(result, {
    attempted: 3,
    succeeded: 3,
    failed: 0,
    errors: [],
  });
});

test("scheduleAfterModalClose waits until modal unmounts even on 240Hz displays", () => {
  let clock = 0;
  let ran = 0;
  const queue: (() => void)[] = [];

  scheduleAfterModalClose(
    () => {
      ran += 1;
    },
    () => clock < 200,
    (cb) => {
      queue.push(cb);
    },
    500,
    () => clock,
  );

  while (queue.length > 0) {
    const next = queue.shift()!;
    clock += 4;
    next();
  }

  assert.equal(ran, 1);
  assert.ok(clock >= 200);
});

test("scheduleAfterModalClose falls back after maxWaitMs if modal never clears", () => {
  let clock = 1000;
  let ran = 0;
  const queue: (() => void)[] = [];

  scheduleAfterModalClose(
    () => {
      ran += 1;
    },
    () => true,
    (cb) => {
      queue.push(cb);
    },
    500,
    () => clock,
  );

  while (queue.length > 0) {
    const next = queue.shift()!;
    clock += 100;
    next();
  }

  assert.equal(ran, 1);
  assert.equal(clock, 1500);
});

test("retryShortcutUntilHandled waits for lazy shortcut registration and stops if aborted", () => {
  let clock = 0;
  let attempts = 0;
  const queue: (() => void)[] = [];

  retryShortcutUntilHandled(
    () => {
      attempts += 1;
      return attempts === 4;
    },
    () => true,
    (cb) => {
      queue.push(cb);
    },
    3000,
    () => clock,
  );

  while (queue.length > 0) {
    const next = queue.shift()!;
    clock += 16;
    next();
  }
  assert.equal(attempts, 4);

  let abortedAttempts = 0;
  let stayOnRoute = true;
  retryShortcutUntilHandled(
    () => {
      abortedAttempts += 1;
      stayOnRoute = false;
      return false;
    },
    () => stayOnRoute,
    (cb) => {
      queue.push(cb);
    },
    3000,
    () => clock,
  );
  while (queue.length > 0) {
    queue.shift()!();
  }
  assert.equal(abortedAttempts, 1);
});

test("unloadAllLoadedModels ignores a second batch until the first settles", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "chat:2" }),
  ];
  const unloaded: string[] = [];
  // Like the stop-chats prompt: a new request declines the pending one.
  let pending: ((confirmed: boolean) => void) | null = null;
  const eject = async (entry: LoadedModelEntry) => {
    const confirmed = await new Promise<boolean>((resolve) => {
      pending?.(false);
      pending = resolve;
    });
    if (!confirmed) return { status: "declined" };
    unloaded.push(entry.id);
    return { status: "ejected" };
  };
  const confirmNext = async () => {
    await new Promise((resolve) => setTimeout(resolve, 5));
    const resolve = pending;
    pending = null;
    resolve?.(true);
  };

  const first = unloadAllLoadedModels(entries, eject);
  const second = unloadAllLoadedModels(entries, eject);
  for (let i = 0; i < 4; i += 1) await confirmNext();

  assert.deepEqual(await second, {
    attempted: 0,
    succeeded: 0,
    failed: 0,
    errors: [],
  });
  assert.equal((await first).succeeded, 2);
  assert.deepEqual(unloaded, ["chat:1", "chat:2"]);

  const retry = await unloadAllLoadedModels(entries, async () => {
    throw new Error("boom");
  });
  assert.equal(retry.failed, 2);
  const afterFailure = await unloadAllLoadedModels(entries, async () => {});
  assert.equal(afterFailure.succeeded, 2);
});

test("palette unloads ignore each other until the first settles", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "chat:2" }),
  ];
  let ejects = 0;
  let finish: () => void = () => {};
  const single = runPaletteUnload(
    () =>
      new Promise<string>((resolve) => {
        finish = () => resolve("done");
      }),
  );
  const otherRow = await runPaletteUnload(async () => {
    ejects += 1;
  });
  const batch = await unloadAllLoadedModels(entries, async () => {
    ejects += 1;
  });
  assert.equal(otherRow, undefined);
  assert.equal(batch.attempted, 0);
  assert.equal(ejects, 0);

  finish();
  assert.equal(await single, "done");
  await assert.rejects(
    runPaletteUnload(async () => {
      throw new Error("boom");
    }),
  );
  assert.equal(
    (await unloadAllLoadedModels(entries, async () => {})).succeeded,
    2,
  );
});

test("unloadAllLoadedModels classifies EjectOutcome statuses accurately", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "image:2", kind: "image", source: "image" }),
    makeLoadedModel({ id: "video:3", kind: "video", source: "video" }),
    makeLoadedModel({ id: "stt:4", kind: "stt", source: "stt" }),
    makeLoadedModel({ id: "emb:5", kind: "embedding", source: "embedding" }),
  ];

  const outcomes: Record<string, { status: string }> = {
    "chat:1": { status: "ejected" },
    "image:2": { status: "alreadyFree" },
    "video:3": { status: "aborted" },
    "stt:4": { status: "unverified" },
    "emb:5": { status: "replaced" },
  };

  const result = await unloadAllLoadedModels(entries, async (entry) => outcomes[entry.id]);

  assert.deepEqual(result, {
    attempted: 5,
    succeeded: 2,
    failed: 3,
    errors: ["aborted", "unverified", "replaced"],
  });
});

test("unloadAllLoadedModels isolates per-model failures and reports partial outcome", async () => {
  const entries = [
    makeLoadedModel({ id: "chat:1" }),
    makeLoadedModel({ id: "image:2", kind: "image", source: "image" }),
    makeLoadedModel({ id: "stt:3", kind: "stt", source: "stt" }),
  ];

  const result = await unloadAllLoadedModels(entries, async (entry) => {
    if (entry.id === "image:2") throw new Error("CUDA busy");
    if (entry.id === "stt:3") throw "socket closed";
  });

  assert.deepEqual(result, {
    attempted: 3,
    succeeded: 1,
    failed: 2,
    errors: ["CUDA busy", "socket closed"],
  });
});

test("loadedModelSubtitle formats active, loading, inactive, and serving states cleanly", () => {
  const labels = {
    loading: "Loading...",
    stillInMemory: "Still in memory",
    alsoServing: "Also serving",
  };
  const formatMib = (mib?: number) => (mib ? `${mib} MB` : null);

  assert.equal(
    loadedModelSubtitle(makeLoadedModel(), "Chat", formatMib, labels),
    "Chat · Q4_K_M · CUDA · 4096 MB",
  );
  assert.equal(
    loadedModelSubtitle(
      makeLoadedModel({ loading: true, residentMib: undefined }),
      "Image",
      formatMib,
      labels,
    ),
    "Image · Loading...",
  );
  assert.equal(
    loadedModelSubtitle(
      makeLoadedModel({ inactive: true, residentMib: 2048 }),
      "Video",
      formatMib,
      labels,
    ),
    "Video · Still in memory · 2048 MB",
  );
  assert.equal(
    loadedModelSubtitle(
      makeLoadedModel({ servingCheckpoint: "qwen", residentMib: undefined }),
      "Chat",
      formatMib,
      labels,
    ),
    "Chat · Also serving",
  );
  assert.equal(
    loadedModelSubtitle(
      makeLoadedModel({ detail: "", residentMib: undefined }),
      "Embedding",
      formatMib,
      labels,
    ),
    "Embedding",
  );
});

test("isScheduledTaskActive detects queued and running states only", () => {
  const runBase = {
    id: "run-1",
    taskId: "task-1",
    source: "manual" as const,
    scheduledFor: null,
    threadId: null,
    model: null,
    errorCode: null,
    createdAt: 1,
    startedAt: 2,
    finishedAt: null,
    error: null,
  };

  assert.equal(isScheduledTaskActive(makeScheduledTask({ lastRun: null })), false);
  assert.equal(
    isScheduledTaskActive(makeScheduledTask({ lastRun: { ...runBase, status: "queued" } })),
    true,
  );
  assert.equal(
    isScheduledTaskActive(makeScheduledTask({ lastRun: { ...runBase, status: "running" } })),
    true,
  );
  assert.equal(
    isScheduledTaskActive(makeScheduledTask({ lastRun: { ...runBase, status: "succeeded" } })),
    false,
  );
  assert.equal(
    isScheduledTaskActive(makeScheduledTask({ lastRun: { ...runBase, status: "failed" } })),
    false,
  );
});

test("sortRunnableScheduledTasks orders enabled tasks before paused tasks alphabetically", () => {
  const input = [
    makeScheduledTask({ id: "1", title: "zebra", enabled: false }),
    makeScheduledTask({ id: "2", title: "Beta", enabled: true }),
    makeScheduledTask({ id: "3", title: "alpha", enabled: true }),
    makeScheduledTask({ id: "4", title: "Archive", enabled: false }),
  ];

  const sorted = sortRunnableScheduledTasks(input);
  assert.deepEqual(
    sorted.map((task) => task.id),
    ["3", "2", "4", "1"],
  );
  assert.equal(input[0].id, "1");
});

test("scheduledTaskKeywords includes task title, optional model, and displayed action labels", () => {
  const withModel = scheduledTaskKeywords(
    makeScheduledTask({ title: "Morning Brief", model: "llama-3.3" }),
    ["Run now"],
  );
  assert.ok(withModel.includes("Morning Brief"));
  assert.ok(withModel.includes("llama-3.3"));
  assert.ok(withModel.includes("scheduled"));
  assert.ok(withModel.includes("Run now"));

  const withoutModel = scheduledTaskKeywords(
    makeScheduledTask({ title: "Cleanup", model: null }),
  );
  assert.ok(withoutModel.includes("Cleanup"));
  assert.equal(withoutModel.length, 5);
});

test("command palette lazy-loads Spotlight sections to keep startup bundle lean", async () => {
  const paletteSource = await readFile(
    new URL("../src/components/command-palette.tsx", import.meta.url),
    "utf8",
  );
  assert.match(
    paletteSource,
    /const CommandPaletteSpotlight = lazy\(\(\) =>\s*import\("\.\/command-palette-spotlight"\)/s,
  );
  assert.match(paletteSource, /\{hasOpened && \(\s*<LazyImportBoundary fallback=\{null\}>\s*<Suspense fallback=\{null\}>/s);
});

test("Spotlight component wires loaded models, MCP, skills, safe permissions, and scheduled tasks", async () => {
  const paletteSource = await readFile(
    new URL("../src/components/command-palette.tsx", import.meta.url),
    "utf8",
  );
  const spotlightSource = await readFile(
    new URL("../src/components/command-palette-spotlight.tsx", import.meta.url),
    "utf8",
  );
  assert.match(spotlightSource, /useLoadedModels\(\s*isOpen,?\s*\)/);
  assert.doesNotMatch(spotlightSource, /useLoadedModels\(\s*isOpen,\s*false/);
  assert.doesNotMatch(
    spotlightSource,
    /const handle(?:UnloadAll|ManageApps|SwitchModel|ToggleMcp|ToggleSkills) = \(\) =>\s*runAndClose\(/,
  );
  assert.doesNotMatch(paletteSource, /useShortcutAvailable\("toggleSidebar"/);
  assert.doesNotMatch(paletteSource, /useShortcutAvailable\("findInPage"/);
  assert.doesNotMatch(spotlightSource, /useShortcutAvailable\("openModelPicker"/);
  assert.match(spotlightSource, /const handleSwitchModel = runAfterClose\(/);
  assert.match(spotlightSource, /retryShortcutUntilHandled\(/);
  assert.match(spotlightSource, /!inCompareMode && \(/);
  assert.match(spotlightSource, /t\("shell\.commandPalette\.unloadModel"\)/);
  assert.match(spotlightSource, /t\("shell\.commandPalette\.runTaskNow"\)/);
  assert.match(paletteSource, /scheduleAfterModalClose\(/);
  assert.match(paletteSource, /runAfterClose\(\(\) => requestFind\(null\)\)/);
  assert.match(
    paletteSource,
    /runAfterClose\(\(\) => void triggerShortcut\("toggleSidebar"\)\)/,
  );
  assert.match(spotlightSource, /unloadAllLoadedModels\(entries,\s*ejectLoadedModel\)/);
  assert.match(spotlightSource, /refreshLoadedModels\(\)/);
  assert.match(spotlightSource, /if \(!isDirectPermissionMode\(mode\)\) return;/);
  assert.doesNotMatch(spotlightSource, /setPermissionMode\("full"\)/);
  assert.match(spotlightSource, /setMcpEnabledForChat/);
  assert.match(spotlightSource, /openAppsPage\(\)/);
  assert.match(spotlightSource, /navigate\(\{ to: "\/chat" \}\)\.then/);
  assert.match(spotlightSource, /s\.returnTo !== undefined && s\.split \? s\.split\.projectId : mainProject/);
  assert.match(spotlightSource, /ChatProjectScopeContext\.Provider value=\{project\}>\s*<SpotlightActions/);
  assert.match(spotlightSource, /useSkillsSwitch\(\)/);
  assert.match(
    spotlightSource,
    /useScheduledTasksStore\s*\.getState\(\)\s*\.runNow\(task\.id\)/,
  );
  assert.match(spotlightSource, /useUnseenScheduledRuns\.getState\(\)\.clearTask\(task\.id\)/);
  assert.doesNotMatch(spotlightSource, /value="switch-chat-model"/);
  assert.doesNotMatch(spotlightSource, /value="toggle-mcp-for-chat"/);
  assert.doesNotMatch(spotlightSource, /value="manage-mcp-servers"/);
  assert.doesNotMatch(spotlightSource, /value="toggle-skills"/);
});

test("all shell.commandPalette i18n keys used by the palette exist in en.ts", async () => {
  const paletteSource = await readFile(
    new URL("../src/components/command-palette.tsx", import.meta.url),
    "utf8",
  );
  const spotlightSource = await readFile(
    new URL("../src/components/command-palette-spotlight.tsx", import.meta.url),
    "utf8",
  );
  const combined = `${paletteSource}\n${spotlightSource}`;
  const matches = [...combined.matchAll(/shell\.commandPalette\.([a-zA-Z0-9_]+)/g)];
  assert.ok(matches.length > 0);
  const definedKeys = new Set(Object.keys(en.shell.commandPalette));
  for (const [, key] of matches) {
    assert.ok(
      definedKeys.has(key),
      `Missing i18n key en.shell.commandPalette.${key}`,
    );
  }
});
