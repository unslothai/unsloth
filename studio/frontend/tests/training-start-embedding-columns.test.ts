// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after, beforeEach } from "node:test";

import { createSsrServer } from "./helpers/vite-ssr.ts";

const values = new Map<string, string>();
const storage = {
  getItem: (key: string) => values.get(key) ?? null,
  setItem: (key: string, value: string) => values.set(key, value),
  removeItem: (key: string) => values.delete(key),
};
const location = { protocol: "http:", origin: "http://localhost", href: "http://localhost/" };
const ignore = () => undefined;
const head = { appendChild: ignore };
const json = (body: object) =>
  new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });

const MODELS: Record<string, string> = {
  "unsloth/bge-small-en-v1.5": "embeddings",
  "unsloth/Qwen3-0.6B": "text",
  "unsloth/gemma-3-4b-it": "vision",
  "unsloth/orpheus-3b-0.1-ft": "audio",
};
let columns: string[] = [];
let started: Record<string, unknown>[] = [];
Object.assign(globalThis, {
  document: {
    addEventListener: ignore,
    createElement: () => ({ appendChild: ignore }),
    createTextNode: () => ({}),
    documentElement: { dataset: {}, style: {}, getAttribute: () => null },
    getElementsByTagName: () => [head],
    head,
    querySelector: () => null,
    removeEventListener: ignore,
  },
  fetch: (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input instanceof Request ? input.url : input);
    if (url.includes("/datasets/check-format")) {
      // What the server answers for text columns it finds no roles for.
      return Promise.resolve(
        json({
          requires_manual_mapping: true,
          detected_format: "unknown",
          columns,
          is_image: false,
          is_audio: false,
          suggested_mapping: null,
          total_rows: 24,
          warning: "Could not auto-detect column roles",
        }),
      );
    }
    if (url.includes("/api/models/config/")) {
      const kind = MODELS[decodeURIComponent(url).split("/config/")[1].split("?")[0]];
      return Promise.resolve(
        json({
          config: {},
          model_type: kind,
          is_embedding: kind === "embeddings",
          is_vision: kind === "vision",
          is_audio: kind === "audio",
          audio_type_known: true,
        }),
      );
    }
    if (url.includes("/train/start")) {
      started.push(JSON.parse(String(init?.body)));
      return Promise.resolve(json({ job_id: "job", status: "started", message: "ok" }));
    }
    return Promise.resolve(json({}));
  },
  localStorage: storage,
  location,
  window: {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
    addEventListener: ignore,
    localStorage: storage,
    location,
    matchMedia: () => ({ matches: false, addEventListener: ignore }),
    removeEventListener: ignore,
  },
});

const server = await createSsrServer();
after(() => server.close());
const load = (path: string) => server.ssrLoadModule(`/src/features/training/${path}`);
const { useTrainingConfigStore } = await load("stores/training-config-store.ts");
const { useDatasetPreviewDialogStore } = await load("stores/dataset-preview-dialog-store.ts");
const { useTrainingRuntimeStore } = await load("stores/training-runtime-store.ts");
const { startFreshTrainingRun } = await load("lib/start-fresh-training-run.ts");
const { usePlatformStore } = await server.ssrLoadModule("/src/config/env.ts");

const start = async (dataset: string[], model: object) => {
  columns = dataset;
  usePlatformStore.setState({ deviceType: "cuda" });
  useTrainingConfigStore.setState({
    selectedModel: "unsloth/bge-small-en-v1.5",
    trainingMethod: "lora",
    datasetSource: "upload",
    uploadedFile: "/datasets/uploads/rows.jsonl",
    maxSteps: 4,
    ...model,
  });
  await startFreshTrainingRun();
  return {
    started: started.length,
    asked: useDatasetPreviewDialogStore.getState().open,
  };
};
const EMBEDDING = { modelType: "embeddings", isEmbeddingModel: true };
const TEXT = { modelType: "text", isEmbeddingModel: false };

beforeEach(() => {
  started = [];
  // The run that the last test started is over.
  useTrainingRuntimeStore.setState(useTrainingRuntimeStore.getInitialState(), true);
  useDatasetPreviewDialogStore.setState({ open: false });
});

for (const dataset of [
  ["anchor", "positive"],
  ["anchor", "positive", "negative"],
  ["sentence1", "sentence2", "score"],
]) {
  test(`an embedding run with ${dataset.join(", ")} starts without asking for roles`, async () => {
    assert.deepEqual(await start(dataset, EMBEDDING), { started: 1, asked: false });
    assert.equal(started[0].is_embedding, true);
  });
}

test("a language model still asks who speaks in such columns", async () => {
  assert.deepEqual(await start(["anchor", "positive"], TEXT), { started: 0, asked: true });
});

test("the question follows the model that is selected now", async () => {
  const embedding = "unsloth/bge-small-en-v1.5";
  for (const other of Object.keys(MODELS).filter((name) => name !== embedding)) {
    for (const model of [embedding, other, embedding]) {
      useTrainingConfigStore.getState().selectTrainingModel(model, null);
      while (useTrainingConfigStore.getState().modelDefaultsAppliedFor !== model) {
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
      started = [];
      useTrainingRuntimeStore.setState(useTrainingRuntimeStore.getInitialState(), true);
      useDatasetPreviewDialogStore.setState({ open: false });
      const asks = model !== embedding;
      assert.deepEqual(
        await start(["anchor", "positive"], { selectedModel: model }),
        { started: asks ? 0 : 1, asked: asks },
        model,
      );
    }
  }
});
