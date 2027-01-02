// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import { createRoot } from "react-dom/client";
import * as shallow from "zustand/react/shallow";
import type { RecipeExecutionRecord } from "../src/features/recipe-studio/execution-types.ts";
import type * as HookModule from "../src/features/recipe-studio/hooks/use-recipe-executions.ts";
import type * as HydrationModule from "../src/features/recipe-studio/executions/hydration.ts";
import * as componentView from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./recipe-tracker-resolver.mjs", import.meta.url);
Object.assign((globalThis as { window?: object }).window!, { setTimeout, clearTimeout });

const STUDIO = "../src/features/recipe-studio";
const { deps } = await import("./helpers/recipe-tracker-deps.ts");
const trackerDeps = await import("./helpers/recipe-tracker-deps.ts");
const helpers = await import("../src/features/recipe-studio/executions/execution-helpers.ts");
const runtime = await import("../src/features/recipe-studio/executions/runtime.ts");
const runSettings = await import("../src/features/recipe-studio/executions/run-settings.ts");
const tracker = await import("../src/features/recipe-studio/executions/tracker.ts");
const stores = await import("../src/features/recipe-studio/stores/recipe-executions.ts");
const store = stores.useRecipeExecutionsStore;

const { act, createElement } = React;
type Hook = ReturnType<typeof HookModule.useRecipeExecutions>;
type Listener = (event: unknown) => void;

const saved = new Map<string, Map<string, RecipeExecutionRecord>>();
let streams: Listener[] = [];
let jobStatus = "active";
let anyJobRunning = false;
let answer: (value?: unknown) => void = () => undefined;
const held = () => new Promise((resolve) => (answer = resolve));
const loadedModels: string[] = [];
const requests: string[] = [];
let rejectJob = false;
const { buildRecipePayload } = await import(
  "../src/features/recipe-studio/utils/payload/build-payload.ts"
);
const { buildDefaultSchemaTransform } = await import(
  "../src/features/recipe-studio/utils/processors.ts"
);

const save = (record: RecipeExecutionRecord) => {
  const runs = saved.get(record.recipeId) ?? new Map();
  saved.set(record.recipeId, runs.set(record.id, record));
  return Promise.resolve();
};
const listed = (recipeId: string) => [...(saved.get(recipeId)?.values() ?? [])];

const hydration = loadWithStubs<typeof HydrationModule>(
  new URL(`${STUDIO}/executions/hydration.ts`, import.meta.url),
  {
    "../data/executions-db": {
      listRecipeExecutions: (recipeId: string) => Promise.resolve(listed(recipeId)),
    },
    "./execution-helpers": helpers,
  },
);
const { useRecipeExecutions } = loadWithStubs<typeof HookModule>(
  new URL(`${STUDIO}/hooks/use-recipe-executions.ts`, import.meta.url),
  {
    "@/features/chat": {
      getInferenceStatus: () => Promise.resolve({}),
      validateModel: () => Promise.resolve({}),
      loadModel: ({ model_path }: { model_path: string }) => {
        loadedModels.push(model_path);
        return Promise.resolve({});
      },
      offloadCountsFrom: () => null,
      offloadWarning: () => null,
    },
    "@/features/hub/lib/model-identity": {
      isOllamaModelId: () => false,
      withoutNamedQuant: (id: string) => id,
    },
    "@/features/chat/presets/preset-policy": { unpinnedLoadContext: () => 0 },
    "@/config/env": { usePlatformStore: { getState: () => ({}) } },
    "@/features/model-picker": { isServedByMlx: () => false },
    "@/lib/toast": {
      createLoadingToastIcon: () => null,
      toast: { message: () => 1, success: () => 1, dismiss: () => undefined },
    },
    "@/shared/toast": trackerDeps,
    react: React,
    "zustand/react/shallow": shallow,
    "../api": {
      validateRecipe: () => {
        requests.push("validate");
        return Promise.resolve({ valid: true, errors: [] });
      },
      confirmImportedCommands: () => Promise.resolve(true),
      createRecipeJob: () => {
        requests.push("job");
        return rejectJob
          ? Promise.reject(new Error("test job boundary"))
          : Promise.resolve({ job_id: "job-1" });
      },
      isRecipeJobRunning: () => Promise.resolve(anyJobRunning),
      cancelRecipeJob: held,
      getRecipeJobDataset: held,
    },
    "../data/executions-db": { saveRecipeExecution: save },
    "../executions/execution-helpers": helpers,
    "../executions/hydration": hydration,
    "../executions/run-settings": runSettings,
    "../executions/runtime": runtime,
    "../stores/recipe-executions": stores,
    "../executions/tracker": tracker,
  },
);

const record = (recipeId: string, patch: Partial<RecipeExecutionRecord> = {}) => ({
  ...runtime.createBaseExecutionRecord({ recipeId, kind: "preview", rows: 1, currentSignature: "sig" }),
  ...patch,
});
const settle = () => act(() => new Promise<void>((done) => setTimeout(done, 20)));

function studio(
  recipe: Record<string, unknown> = {},
  result?: Parameters<typeof HookModule.useRecipeExecutions>[0]["payloadResult"],
) {
  const root = createRoot(createContainer() as unknown as Element);
  const payloadResult = { errors: [], payload: { recipe, run: {}, ui: {} } };
  let current: Hook;
  function Page({ recipeId }: { recipeId: string }) {
    current = useRecipeExecutions({
      recipeId,
      currentSignature: "sig",
      payloadResult: result ?? (payloadResult as never),
    });
    return null;
  }
  return {
    get hook() {
      return current;
    },
    // The edit page gives the studio page the recipe id as its key.
    open: async (recipeId: string) => {
      await act(async () => root.render(createElement(Page, { key: recipeId, recipeId })));
      await settle();
    },
    close: () => act(async () => root.unmount()),
  };
}

function resetJob() {
  saved.clear();
  streams = [];
  jobStatus = "active";
  anyJobRunning = false;
  loadedModels.length = 0;
  requests.length = 0;
  rejectJob = false;
  deps.calls = [];
  deps.getRecipeJobStatus = (() => Promise.resolve({ job_id: "job-1", status: jobStatus })) as never;
  deps.getRecipeJobDataset = (() => Promise.resolve({ dataset: [], total: 0 })) as never;
  deps.getRecipeJobAnalysis = (() => Promise.resolve({ num_records: 1 })) as never;
  deps.streamRecipeJobEvents = (({ signal, onEvent }: { signal: AbortSignal; onEvent: Listener }) => {
    streams.push(onEvent);
    return new Promise<void>((done) => signal.addEventListener("abort", () => done()));
  }) as never;
}
const emit = (payload: Record<string, unknown>) =>
  act(async () => streams.forEach((onEvent) => onEvent({ event: "message", id: 1, payload })));
const ids = (hook: Hook) => hook.executions.map((run) => run.id);

test("a run stays in its own recipe and keeps one tracker while recipes are switched", async () => {
  resetJob();
  const other = record("B", { id: "b-run", status: "completed" });
  await save(other);
  const page = studio();
  await page.open("A");
  let finished: Promise<boolean> | undefined;
  await act(async () => {
    finished = page.hook.runPreview();
  });
  await settle();
  const runId = page.hook.selectedExecutionId;
  assert.deepEqual(ids(page.hook), [runId]);
  assert.equal(page.hook.previewLoading, true);
  assert.equal(streams.length, 1);

  await page.open("B");
  await emit({ type: "log", message: "from A" });
  assert.deepEqual(ids(page.hook), ["b-run"]);
  assert.equal(page.hook.selectedExecutionId, "b-run");
  assert.equal(page.hook.previewLoading, false);
  assert.match(listed("A")[0].log_lines.join(), /from A/, "the run is still saved");

  for (let visit = 0; visit < 3; visit += 1) {
    await page.open("A");
    assert.deepEqual(ids(page.hook), [runId]);
    assert.equal(page.hook.executions[0].status, "active");
    assert.equal(page.hook.previewLoading, true, "A is still busy with its run");
    await emit({ type: "log", message: `visit ${visit}` });
    assert.match(page.hook.executions[0].log_lines.join(), new RegExp(`visit ${visit}`));
    await page.open("B");
  }
  assert.equal(streams.length, 1);

  // The run ends while B is open: B keeps its state, A gets the toast and the saved result.
  await act(async () => {
    store.getState().setRunErrors(["B is not valid"]);
    store.getState().setRunDialogOpen(true);
  });
  jobStatus = "completed";
  await emit({ type: "job.completed", dataset: [{ a: 1 }], analysis: {} });
  await act(async () => {
    assert.equal(await finished, true);
  });
  assert.deepEqual(ids(page.hook), ["b-run"]);
  assert.deepEqual(page.hook.runErrors, ["B is not valid"]);
  assert.equal(page.hook.runDialogOpen, true);
  assert.equal(listed("A")[0].status, "completed");
  assert.deepEqual(deps.calls, ["toastSuccess:Preview generated (5 rows)."]);

  await page.open("A");
  assert.equal(page.hook.executions[0].status, "completed");
  assert.deepEqual(page.hook.executions[0].dataset, [{ a: 1 }]);
  assert.equal(page.hook.previewLoading, false);
  assert.equal(streams.length, 1);
  await page.close();
});

test("a run found after a reload is tracked once and can be tracked again after it ended", async () => {
  resetJob();
  await save(record("C", { id: "c-run", jobId: "job-1", status: "active" }));
  const page = studio();
  await page.open("C");
  await page.open("D");
  await page.open("C");
  assert.equal(streams.length, 1);
  assert.equal(page.hook.selectedExecutionId, "c-run");
  jobStatus = "cancelled";
  await emit({ type: "job.cancelled" });
  await settle();
  assert.equal(page.hook.executions[0].status, "cancelled");
  assert.deepEqual(deps.calls, []);

  await save(record("C", { id: "c-run", jobId: "job-1", status: "active" }));
  await page.open("D");
  await page.open("C");
  await settle();
  assert.equal(streams.length, 2);
  assert.equal(page.hook.executions[0].status, "cancelled");
  await page.close();
});

test("an answer to Cancel or to a page of rows keeps what the run reported meanwhile", async () => {
  resetJob();
  await save(record("F", { id: "f-run", jobId: "job-f", kind: "full", status: "active" }));
  const page = studio();
  await page.open("F");
  const run = () => page.hook.executions[0];
  const reply = async (request: Promise<void>, value?: unknown) => {
    await act(async () => {
      answer(value);
      await request;
    });
  };

  const rows = page.hook.loadExecutionDatasetPage("f-run", 2);
  await emit({ type: "log", message: "during the page" });
  await reply(rows, { dataset: [{ a: 1 }], total: 21 });
  assert.equal(run().datasetPage, 2);
  assert.match(run().log_lines.join(), /during the page/);

  const cancel = page.hook.cancelExecution("f-run");
  await emit({ type: "log", message: "during the cancel" });
  await reply(cancel);
  assert.equal(run().status, "cancelling");
  assert.match(run().log_lines.join(), /during the cancel/);

  const late = page.hook.cancelExecution("f-run");
  jobStatus = "cancelled";
  await emit({ type: "job.cancelled" });
  await reply(late);
  assert.equal(run().status, "cancelled", "a run that ended stays ended");
  assert.equal(listed("F")[0].status, "cancelled");
  await page.close();
});

test("a recipe does not replace the local model while a run is active", async () => {
  resetJob();
  const page = studio({
    model_providers: [{ name: "local", is_local: true }],
    model_configs: [{ alias: "m", model: "org/other", provider: "local" }],
    columns: [{ column_type: "llm-text", model_alias: "m" }],
  });
  await page.open("E");
  const start = async (run: () => Promise<boolean>) => {
    let ok: boolean | undefined;
    await act(async () => void run().then((value) => (ok = value)));
    await settle();
    return ok;
  };
  anyJobRunning = true;
  assert.equal(await start(page.hook.runPreview), false);
  assert.match(page.hook.runErrors[0], /still in progress/);
  assert.equal(await start(page.hook.validateFromDialog), false);
  assert.deepEqual(loadedModels, []);
  assert.deepEqual(page.hook.executions, []);

  anyJobRunning = false;
  assert.equal(await start(page.hook.validateFromDialog), true);
  assert.deepEqual(loadedModels, ["org/other"]);
  await page.close();
});

test("an older run stays open while another one is updated", () => {
  const state = store.getState();
  state.resetForRecipe("A");
  const older = record("A", { id: "older", status: "completed", createdAt: 1 });
  state.setExecutions([older]);
  const active = record("A", { id: "active", status: "active", createdAt: 2 });
  state.upsertExecution(active);
  assert.equal(store.getState().selectedExecutionId, "active", "a new run is opened");
  state.selectExecution("older");
  state.upsertExecution({ ...active, log_lines: ["next"] });
  assert.equal(store.getState().selectedExecutionId, "older");
  assert.deepEqual(store.getState().executions[0].log_lines, ["next"]);
});

test("a live record is not replaced by the saved list that was still loading", () => {
  const state = store.getState();
  state.resetForRecipe("A");
  const run = record("A", { id: "run", jobId: "job-1", status: "active" });
  state.upsertExecution({ ...run, status: "completed" });
  state.setExecutions([run, record("A", { id: "old", status: "completed", createdAt: 1 })]);
  assert.deepEqual(
    store.getState().executions.map(({ id, status }) => [id, status]),
    [["run", "completed"], ["old", "completed"]],
  );
});

test("a dataset poll with the same rows keeps the rows that are on screen", async (t) => {
  resetJob();
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  let rows = [{ a: 1 }];
  deps.getRecipeJobDataset = (() =>
    Promise.resolve({ dataset: structuredClone(rows), total: rows.length })) as never;
  const seen: RecipeExecutionRecord["dataset"][] = [];
  Object.assign((globalThis as { window?: object }).window!, { setTimeout, clearTimeout });
  const done = tracker.trackRecipeExecution({
    label: "Full run",
    kind: "full",
    rows: 2,
    jobId: "job-poll",
    initialExecution: record("A", { kind: "full" }),
    notify: false,
    onUpsert: ({ dataset }) => seen.push(dataset),
    onSetPreviewErrors: () => undefined,
  });
  // Three sleeps of the loop, which is longer than the 2.5 s between two dataset reads.
  const poll = async () => {
    for (let step = 0; step < 3; step += 1) {
      for (let i = 0; i < 20; i += 1) await Promise.resolve();
      t.mock.timers.tick(1200);
    }
    for (let i = 0; i < 20; i += 1) await Promise.resolve();
    return seen.at(-1);
  };
  const first = await poll();
  assert.deepEqual(first, [{ a: 1 }]);
  const second = await poll();
  assert.equal(second, first);
  rows = [{ a: 1 }, { a: 2 }];
  assert.deepEqual(await poll(), rows);
  streams[0]({ event: "message", id: 9, payload: { type: "job.cancelled" } });
  t.mock.timers.tick(1200);
  await done;
});

test("a new log line keeps the table columns, a new dataset rebuilds them", async () => {
  const named = (...names: string[]) => Object.fromEntries(names.map((name) => [name, name]));
  const { ExecutionsView } = loadWithStubs<{
    ExecutionsView: (props: Record<string, unknown>) => unknown;
  }>(new URL(`${STUDIO}/components/executions/executions-view.tsx`, import.meta.url), {
    react: componentView.react,
    "react/jsx-runtime": componentView.jsxRuntime,
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": named("HugeiconsIcon"),
    "../../api": {},
    "@/components/ui/badge": named("Badge"),
    "@/components/ui/button": named("Button"),
    "@/shared/toast": {},
    "@/components/ui/progress": named("Progress"),
    "@/components/ui/tabs": named("Tabs", "TabsContent", "TabsList", "TabsTrigger"),
    "@/lib/utils": { cn: () => "" },
    "../../utils/image-preview": { resolveImagePreview: () => null },
    "../../executions/execution-helpers": helpers,
    "./execution-columns-tab": named("ExecutionColumnsTab"),
    "./execution-data-tab": named("ExecutionDataTab"),
    "./execution-overview-tab": named("ExecutionOverviewTab"),
    "./execution-raw-tab": named("ExecutionRawTab"),
    "./execution-sidebar": named("ExecutionSidebar"),
    "./download-execution-dataset": {},
    "./publish-execution-dialog": named("PublishExecutionDialog"),
    "./executions-view-helpers": await import(
      "../src/features/recipe-studio/components/executions/executions-view-helpers.ts"
    ),
  });
  let run = record("A", { id: "run", status: "active", dataset: [{ a: 1, b: "x" }] });
  const view = componentView.open(ExecutionsView, () => ({
    executions: [run],
    selectedExecutionId: "run",
    currentSignature: "sig",
  }));
  const columns = async () => {
    await view.settle();
    return view.find("ExecutionDataTab")[0].props.tableColumns as { header: string }[];
  };
  const before = await columns();
  assert.deepEqual(before.map(({ header }) => header), ["a", "b"]);
  run = { ...run, log_lines: ["next"], progress: { percent: 50 } };
  assert.equal(await columns(), before);
  run = { ...run, dataset: [{ a: 1, b: "x", c: 2 }] };
  assert.deepEqual((await columns()).map(({ header }) => header), ["a", "b", "c"]);
  view.close();
});

const gaussian = {
  id: "a", kind: "sampler", sampler_type: "gaussian",
  name: "answer", mean: "10", std: "2.5",
} as const;
const gaussianNode = { id: "a", type: "sampler", position: { x: 0, y: 0 }, data: {} } as never;

test("a valid schema transform is included in the payload", () => {
  const result = buildRecipePayload(
    { a: gaussian }, [gaussianNode], [],
    [{ ...buildDefaultSchemaTransform(), name: "out", template: '{"text":"{{ answer }}"}' }],
  );
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.payload.recipe.processors, [
    { processor_type: "schema_transform", name: "out", template: { text: "{{ answer }}" } },
  ]);
});

test("preview and full run stop at preflight for an empty transform", async () => {
  for (const template of ["", "  \n "]) {
    resetJob();
    const result = buildRecipePayload(
      { a: gaussian }, [gaussianNode], [],
      [{ ...buildDefaultSchemaTransform(), name: "out", template }],
    );
    assert.deepEqual(result.payload.recipe.processors, []);
    assert.deepEqual(result.errors, ["Schema transform out template: required."]);
    rejectJob = true;
    const page = studio({}, result);
    await page.open("preflight");
    await act(async () => page.hook.setFullRunName("run"));
    await act(async () => {
      assert.equal(await page.hook.runPreview(), false);
      assert.equal(await page.hook.runFull(), false);
    });
    assert.deepEqual(requests, []);
    assert.match(page.hook.runErrors.join(), /out.*required/);
    await page.close();
  }
});

test("a disabled transform permits preview and full run requests", async () => {
  resetJob();
  rejectJob = true;
  const result = buildRecipePayload({ a: gaussian }, [gaussianNode], [], []);
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.payload.recipe.processors, []);
  const page = studio({}, result);
  await page.open("disabled-transform");
  await act(async () => page.hook.setFullRunName("run"));
  await act(async () => {
    await page.hook.runPreview();
    await page.hook.runFull();
  });
  assert.deepEqual(requests, ["validate", "job", "validate", "job"]);
  await page.close();
});
