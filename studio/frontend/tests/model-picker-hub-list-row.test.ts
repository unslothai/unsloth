// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  AUDIO_CATALOG,
  IMAGE_CATALOG,
  curatedRowLabelFor,
  curatedTotalParamsFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { paramsFromId } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import { checkVramFit, estimateLoadingVram } from "../src/lib/vram.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const PICKERS = readSrc(
  "features/model-picker/components/model-selector/pickers.tsx",
);
const source = ts.createSourceFile(
  "pickers.tsx",
  PICKERS,
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function evaluate(name: string, context: Record<string, unknown>) {
  let text: string | undefined;
  const walk = (node: ts.Node): void => {
    if (
      ts.isVariableDeclaration(node) &&
      node.name.getText(source) === name &&
      node.initializer
    ) {
      text ??= node.initializer.getText(source);
    }
    ts.forEachChild(node, walk);
  };
  walk(source);
  assert.ok(text, `no const ${name} = ... in pickers.tsx`);
  const { outputText } = ts.transpileModule(`const value = ${text};`, {
    compilerOptions: { jsx: ts.JsxEmit.React, target: ts.ScriptTarget.ES2022 },
  });
  const scope = {
    React: {
      Fragment: "fragment",
      createElement: (
        type: unknown,
        props: Record<string, unknown> | null,
        ...children: unknown[]
      ) => ({ type, props: props ?? {}, children }),
    },
    useMemo: (fn: () => unknown) => fn(),
    useCallback: (fn: unknown) => fn,
    ...context,
  };
  return new Function(...Object.keys(scope), `${outputText}; return value;`)(
    ...Object.values(scope),
  );
}

const LISTS = ["recommended", "search-recommended", "search-hf"] as const;

function rowIn(list: (typeof LISTS)[number], id: string, over = {}) {
  const render = evaluate("renderHubListRow", {
    recommendedMeta: new Map([
      [id, { meta: "7.1B · GGUF", status: "oom", est: 30 }],
    ]),
    moreById: new Map(),
    curatedRow: () => ({ name: "Curated name", tags: ["BF16"] }),
    isKnownGgufRepo: () => true,
    makeModelOptionKey: (prefix: string, key: string) => `${prefix}::${key}`,
    expandedGguf: null,
    renderHubModelRow: (_id: string, row: unknown) => row,
    renderHubGgufExpander: (repo: string, optionKey: string) => ({
      repo,
      optionKey,
    }),
    ModelRow: "ModelRow",
    hubRepoUrl: (repo: string) => `https://huggingface.co/${repo}`,
    hubRowsShowSize: false,
    cachedIdFor: () => id,
    isPartialRow: () => false,
    partialResumableSet: new Set(),
    capsById: new Map(),
    extractParamLabel: () => null,
    isValueRow: () => false,
    isRuntimeLoadedModel: () => false,
    loadedModelId: null,
    activeGgufVariant: null,
    aliasesOf: () => [id],
    hubModelList: { getOptionProps: (optionKey: string) => optionKey },
    handleModelClick: () => undefined,
    expanderGpuGb: 24,
    expanderSystemGpuGb: 48,
    mediaGpuGb: () => undefined,
    rowNote: undefined,
    focusFirstChildOption: () => true,
    askRowDownload: null,
    rowDownloads: new Map(),
    downloadRowRef: undefined,
    ...over,
  });
  return render(id, list);
}

test("a row carries the same verdict, meta and downloaded mark in all three lists", () => {
  for (const list of LISTS) {
    const { props } = rowIn(list, "org/model-GGUF").children[0];
    assert.equal(props.vramStatus, "oom", list);
    assert.equal(props.vramEst, 30, list);
    assert.equal(props.meta, "7.1B · GGUF", list);
    assert.equal(props.downloaded, true, list);
    assert.equal(props.optionProps, `${list}::org/model-GGUF`);
  }
});

test("a More row keeps its name, description and size column when searched", () => {
  for (const list of LISTS) {
    const { props } = rowIn(list, "org/model-GGUF", {
      moreById: new Map([
        ["org/model-gguf", { name: "More name", description: "Speech" }],
      ]),
    }).children[0];
    assert.equal(props.label, "More name", list);
    assert.equal(props.showSize, true, list);
    assert.equal(props.tooltipText.children[1].children[0], "Speech", list);
  }
});

test("a row is judged by the card it loads on in all three lists", () => {
  for (const list of LISTS) {
    const { props } = rowIn(list, "org/model-GGUF", { mediaGpuGb: () => 12 })
      .children[0];
    assert.equal(props.gpuGb, 12, list);
  }
});

test("the page's own note on a model stands in all three lists", () => {
  for (const list of LISTS) {
    const rowNote = (id: string) => `Note on ${id}`;
    const { props } = rowIn(list, "org/model-GGUF", { rowNote }).children[0];
    assert.equal(props.note, "Note on org/model-GGUF", list);
    assert.equal(rowIn(list, "org/model-GGUF").children[0].props.note, undefined);
  }
});

test("an open row draws the shared quant list under its own option key", () => {
  for (const list of LISTS) {
    const row = rowIn(list, "org/model-GGUF", { expandedGguf: "org/model-GGUF" });
    assert.deepEqual(row.children[1], {
      repo: "org/model-GGUF",
      optionKey: `${list}::org/model-GGUF`,
    });
    assert.equal(rowIn(list, "org/model-GGUF").children[1], false);
  }
});

test("a page that plans its downloads gives every row its size, but not a catalog row that has one", () => {
  const known = { bytes: 49.8e9 };
  const row = (over: object) => rowIn("recommended", "org/a", { askRowDownload: () => null, ...over }).children[0].props;
  assert.equal(row({ rowDownloads: new Map([["org/a", known]]) }).download, known);
  assert.equal(row({}).download, null, "keeps its place until the size is known");
  assert.equal(row({ moreById: new Map([["org/a", { name: "A" }]]) }).download, undefined);
  assert.equal(row({ askRowDownload: null }).download, undefined);
});

test("every Hub list is drawn by the shared row", () => {
  assert.match(PICKERS, /\{moreLabel\}\s*\{renderHubListRow\(id, "recommended"\)\}/);
  assert.match(
    PICKERS,
    /filteredRecommendedIds\.map\(\(id\) =>\s*renderHubListRow\(id, "search-recommended"\),?\s*\)/,
  );
  assert.match(
    PICKERS,
    /searchRowIds\.map\(\(id\) =>\s*renderHubListRow\(id, "search-hf"\)\s*\)/,
  );
});

function rowData(over: Record<string, unknown>) {
  const rows = {
    results: [],
    recommendedSearch: { results: [] },
    catalog: AUDIO_CATALOG,
    curatedTotalParamsFor,
    ...over,
  };
  const listedRowById = evaluate("listedRowById", rows);
  return evaluate("recommendedMeta", {
    catalogSeedRows: [],
    communityBrowse: { results: [] },
    communityQuerySearch: { results: [] },
    moreRows: [],
    recommendedIds: [],
    ...rows,
    listedRowById,
    rowTotalParams: evaluate("rowTotalParams", { ...rows, listedRowById }),
    paramsFromId,
    isKnownGgufRepo: () => false,
    isMlxId: () => false,
    hasMlxCardTag: () => false,
    formatCompact: (n: number) => `${n / 1e9}B`,
    compactBytes: (n: number) => `${n / 1e9}GB`,
    extractParamLabel: () => null,
    loadScopedGpu: (gpu: unknown) => gpu,
    artifactBudget: (gpu: unknown) => gpu,
    catalogFit: () => undefined,
    estimateLoadingVram: (params: number) => params / 1e9,
    checkpointFit: (est: number, gpu: { memoryTotalGb: number }) =>
      est > gpu.memoryTotalGb ? "exceeds" : null,
    gpu: { memoryTotalGb: 8 },
    gpuFor: () => ({ memoryTotalGb: 8 }),
    inferenceGpu: { memoryTotalGb: 8 },
    audioCardGb: 0,
    budgetFraction: 1,
    loadFreesResident: false,
    task: "text-to-speech",
    audioTaskPicker: true,
    diffusionLoad: false,
    ...over,
  });
}

test("a community search result has its size and its device verdict", () => {
  const map = rowData({
    communityQuerySearch: {
      results: [
        { id: "someone/big-tts", totalParams: 30e9, estimatedSizeBytes: 60e9 },
      ],
    },
  });
  assert.deepEqual(map.get("someone/big-tts"), {
    meta: "30B · Safetensors · 60GB",
    status: "exceeds",
    est: 30,
  });
});

test("an audio checkpoint is judged at 16-bit, any other at 4-bit", () => {
  const id = "someone/orpheus-tts";
  const row = (audioTaskPicker: boolean) =>
    rowData({
      communityQuerySearch: { results: [{ id, totalParams: 3.8e9 }] },
      audioTaskPicker,
      estimateLoadingVram,
      checkpointFit: (est: number, gpu: { memoryTotalGb: number }) =>
        checkVramFit(est, gpu.memoryTotalGb),
    }).get(id);
  assert.deepEqual([row(true).est, row(true).status], [9, "exceeds"]);
  assert.deepEqual([row(false).est, row(false).status], [4.8, "fits"]);
});

test("a curated row takes its parameter count from whichever listing has it", () => {
  const id = "unsloth/whisper-small";
  assert.equal(curatedTotalParamsFor(id, AUDIO_CATALOG), undefined);
  const map = rowData({
    catalogSeedRows: [{ id }],
    results: [{ id, totalParams: 2e9 }],
  });
  assert.equal(map.get(id).meta, "2B · Safetensors");
});

test("a listing's parameter count wins over the catalog's", () => {
  const id = "unsloth/whisper-small";
  const map = rowData({
    catalogSeedRows: [{ id, totalParams: 1e9 }],
    results: [{ id, totalParams: 2e9 }],
  });
  assert.equal(map.get(id).meta, "2B · Safetensors");
});

test("a curated row found by typing keeps the size the Hub reports", () => {
  const id = "unsloth/whisper-small";
  const map = rowData({
    catalogSeedRows: [{ id }],
    results: [{ id, totalParams: 2e9, estimatedSizeBytes: 4e9 }],
  });
  assert.equal(map.get(id).meta, "2B · Safetensors · 4GB");
});

test("a curated id no seed or listing carries still has row data", () => {
  const map = rowData({ recommendedIds: ["unsloth/some-edit-model"] });
  assert.equal(map.get("unsloth/some-edit-model").meta, "Safetensors");
});

test("Update from a Hub row's quant list names the installed copy", async () => {
  const requests: Record<string, unknown>[] = [];
  const updateGgufVariant = evaluate("updateGgufVariant", {
    downloadManager: {
      requestStart: async (request: Record<string, unknown>) => {
        requests.push(request);
        return "started";
      },
    },
  });
  const expander = evaluate("renderHubGgufExpander", {
    GgufVariantExpander: "GgufVariantExpander",
    diffusionLoad: true,
    imageLoad: true,
    gpu: {},
    expanderGpuCount: 1,
    loadedQuantsFor: () => [],
    pipelineTagById: new Map(),
    onSelect: undefined,
    resolveDownloadFootprint: undefined,
    onConfigure: undefined,
    hfToken: "",
    hubModelList: {},
    expanderGpuGb: 24,
    mediaGpuGb: () => 12,
    expanderRamGb: 64,
    expanderBudgetGpu: { budgetKnown: true },
    updateGgufVariant,
    loadedModelId: "org/loaded-GGUF",
  });
  const { gpuGb, variantActions } = expander("org/model-GGUF", "key").props;
  assert.equal(gpuGb, 12, "the card this row loads on");
  const { onUpdate } = variantActions;
  await onUpdate("Q4_K_M", 5, "cache:installed-copy");
  await onUpdate("Q4_K_M", 5, null);
  const request = {
    kind: "model",
    repoId: "org/model-GGUF",
    variant: "Q4_K_M",
    expectedBytes: 5,
  };
  assert.deepEqual(requests, [
    { ...request, updateCachePath: "cache:installed-copy" },
    { ...request, downloadDir: null },
  ]);
  assert.equal(
    expander("org/loaded-GGUF", "key").props.variantActions.updateDisabled,
    true,
  );
  assert.match(
    PICKERS,
    /onUpdateVariant\(\s*v\.quant,\s*expectedBytes,\s*v\.cache_ref \?\? v\.cache_path,?\s*\)/,
  );
});

test("Update from an On Device row falls back to the row's own cache", () => {
  assert.match(
    PICKERS,
    /updateGgufVariant\(\s*c\.repo_id,\s*quant,\s*expectedBytes,\s*cachePath \?\? c\.cache_path,?\s*\)/,
  );
});

test("a media row names what differs, not the precision its repository stores", () => {
  const row = (diffusionLoad: boolean) =>
    evaluate("curatedRow", {
      catalog: IMAGE_CATALOG,
      curatedRowLabelFor,
      hostClass: "dense-quant",
      denseQuantSchemes: ["int8", "fp8"],
      slowRows: undefined,
      mediaOffers: null,
      diffusionLoad,
    });
  const media = row(true);
  assert.deepEqual(media("unsloth/Qwen-Image-2.1"), { name: "Qwen-Image 2.1 (Fast FP8)", tags: [], stored: "BF16" });
  assert.deepEqual(media("unsloth/Z-Image-Turbo-unsloth-bnb-4bit").tags, ["bnb-4bit"]);
  assert.deepEqual(row(false)("unsloth/Qwen-Image-2.1").tags, ["BF16"]);
  const rows = IMAGE_CATALOG.flatMap((group) => group.artifacts.map(({ repoId }) => media(repoId)));
  const seen = rows.map(({ name, tags }) => `${name.replace(/ \((Fast FP8|Slow)\)$/, "")} ${tags}`);
  assert.equal(new Set(seen).size, seen.length, "no two rows read alike");
});
