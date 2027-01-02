// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ModelConfigHandoffRequest } from "../src/features/model-picker/model-config/model-config-handoff.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";

registerBundlerResolver();
const { store } = installLocalStorageFake();

const {
  clearModelConfigHandoff,
  createModelConfigHandoffRequestId,
  modelConfigHandoffForDestination,
  modelConfigTarget,
  settingsKeyedPick,
  modelConfigTargetIsResident,
  modelConfigTargetMatchesSelection,
  requestModelConfigHandoff,
  residentModelConfigTarget,
  adoptResidentSnapshotSettings,
  useModelConfigHandoffStore,
} = await import(
  "../src/features/model-picker/model-config/model-config-handoff.ts"
);
const { DEFAULT_PER_MODEL_CONFIG, resolveInitialConfig, savePerModelConfig } =
  await import("../src/features/model-picker/model-config/per-model-config.ts");

const FALLBACK_REQUEST_ID_RE = /^\d+-[a-z0-9]+$/;

function request(
  requestId: string,
  id: string,
  loadId: string,
): ModelConfigHandoffRequest {
  return {
    requestId,
    id,
    meta: {
      source: "hub",
      isLora: false,
      isDownloaded: true,
      loadId,
    },
  };
}

test("handoff request IDs work without native randomUUID", () => {
  assert.match(createModelConfigHandoffRequestId(null), FALLBACK_REQUEST_ID_RE);
  assert.match(
    createModelConfigHandoffRequestId({
      randomUUID: () => {
        throw new Error("unavailable");
      },
    }),
    FALLBACK_REQUEST_ID_RE,
  );
  assert.equal(
    createModelConfigHandoffRequestId({ randomUUID: () => "native-id" }),
    "native-id",
  );
});

test("only the matching consumer can clear the latest handoff", () => {
  const first = request("first", "org/first", "/cache/first");
  const second = request("second", "org/second", "/cache/second");

  requestModelConfigHandoff(first);
  requestModelConfigHandoff(second);
  clearModelConfigHandoff(first.requestId);
  assert.equal(useModelConfigHandoffStore.getState().request, second);

  clearModelConfigHandoff(second.requestId);
  assert.equal(useModelConfigHandoffStore.getState().request, null);
});

test("only the matching unoccupied active Chat destination receives a handoff", () => {
  const pending = request("run-request", "org/model", "/cache/model");
  assert.equal(
    modelConfigHandoffForDestination(pending, {
      active: true,
      newChatId: "run-request",
    }),
    pending,
  );

  const blockedDestinations = [
    { active: false, newChatId: "run-request" },
    { active: true, newChatId: "another-request" },
    { active: true, newChatId: "run-request", threadId: "thread" },
    { active: true, newChatId: "run-request", compareId: "compare" },
    { active: true, newChatId: "run-request", projectId: "project" },
  ];
  for (const destination of blockedDestinations) {
    assert.equal(modelConfigHandoffForDestination(pending, destination), null);
  }
  assert.equal(
    modelConfigHandoffForDestination(null, {
      active: true,
      newChatId: "run-request",
    }),
    null,
  );
});

test("a Windows model path stays opaque while its display name is portable", () => {
  const id = String.raw`C:\Users\models\Llama-3.gguf`;
  const meta = {
    source: "local" as const,
    isLora: false,
    isDownloaded: true,
    isGguf: true,
    loadId: id,
  };

  const target = modelConfigTarget(id, meta);

  assert.equal(target.id, id);
  assert.equal(target.configId, undefined);
  assert.equal(target.meta.loadId, id);
  assert.equal(target.displayName, "Llama-3");
  assert.equal(target.isGguf, true);
  assert.equal(target.apiLoadable, true);
});

test("a GGUF handoff preserves its public identity and exact variant", () => {
  const id = "unsloth/Llama-GGUF";
  const loadId = "/cache/models--unsloth--Llama-GGUF/snapshots/revision";
  const target = modelConfigTarget(id, {
    source: "hub",
    isLora: false,
    loadId,
    ggufVariant: "Q4_K_M",
    ggufFilename: "llama-q4_k_m.gguf",
    isDownloaded: true,
    isGguf: true,
  });

  assert.equal(target.id, loadId);
  assert.equal(target.configId, id);
  assert.equal(target.displayName, "Llama-GGUF · Q4_K_M");
  assert.equal(target.ggufVariant, "Q4_K_M");
  assert.equal(target.meta.ggufFilename, "llama-q4_k_m.gguf");
});

test("an export tag stays apart from the run name so the title cannot clip it", () => {
  const meta = { source: "local", isLora: false } as const;
  const run = "unsloth_Qwen3-4B-Instruct-2507_1796914299";
  const merged = modelConfigTarget("/e/merged", meta, run, "merged");
  assert.equal(merged.displayName, `${run} · merged`);
  assert.deepEqual(merged.nameTag, { name: run, tag: "merged" });
  const gguf = modelConfigTarget(
    "/e/gguf",
    { ...meta, ggufVariant: "Q4_K_M" },
    run,
    "gguf",
  );
  assert.equal(gguf.displayName, `${run} · gguf · Q4_K_M`);
  assert.deepEqual(gguf.nameTag, { name: run, tag: "gguf · Q4_K_M" });
  assert.equal(modelConfigTarget("/e/solo", meta, run).nameTag, undefined);
});

test("configuration residency follows public, loader, variant, and live state", () => {
  const target = modelConfigTarget("Org/Model", {
    source: "hub",
    isLora: false,
    loadId: String.raw`C:\Users\models\snapshots\revision`,
    ggufVariant: "Q4_K_M",
    isDownloaded: true,
    isGguf: true,
  });

  assert.equal(modelConfigTargetMatchesSelection(target, "org/model"), true);
  assert.equal(
    modelConfigTargetMatchesSelection(
      target,
      String.raw`c:\users\models\snapshots\revision`,
    ),
    true,
  );
  assert.equal(
    modelConfigTargetIsResident({
      target,
      selectedId: "org/model",
      activeGgufVariant: "q4_k_m",
      loaded: true,
    }),
    true,
  );
  assert.equal(
    modelConfigTargetIsResident({
      target,
      selectedId: "org/model",
      activeGgufVariant: "Q8_0",
      loaded: true,
    }),
    false,
  );
  assert.equal(
    modelConfigTargetIsResident({
      target,
      selectedId: "org/model",
      activeGgufVariant: "Q4_K_M",
      loaded: false,
    }),
    false,
  );
});

test("only local GGUF files may ignore a derived active variant", () => {
  const localPath = String.raw`C:\Models\Llama.gguf`;
  const localTarget = modelConfigTarget(localPath, {
    source: "local",
    isLora: false,
    loadId: localPath,
    isDownloaded: true,
    isGguf: true,
  });
  const hubTarget = modelConfigTarget("Org/Model.gguf", {
    source: "hub",
    isLora: false,
    loadId: "Org/Model.gguf",
    isDownloaded: true,
    isGguf: true,
  });

  assert.equal(
    modelConfigTargetIsResident({
      target: localTarget,
      selectedId: String.raw`c:\models\llama.gguf`,
      activeGgufVariant: "Q4_K_M",
    }),
    true,
  );
  assert.equal(
    modelConfigTargetIsResident({
      target: hubTarget,
      selectedId: "Org/Model.gguf",
      activeGgufVariant: "Q4_K_M",
    }),
    false,
  );
});

test("an Ollama load identity mirrors its settings only when the API can reach it", () => {
  const id = "ollama-manifest:library/model:latest";
  const link = "/home/u/.ollama/.studio_links/ab12/model-latest.gguf";
  const local = (loadId: string) =>
    ({
      source: "local",
      isLora: false,
      loadId,
      isDownloaded: true,
      isGguf: true,
    }) as const;
  const target = modelConfigTarget(id, local(id), "Llama 3.2");

  assert.equal(target.apiLoadable, true);
  assert.equal(modelConfigTarget(link, local(link), "").apiLoadable, false);
  assert.equal(target.configId, undefined);
  assert.equal(target.displayName, "Llama 3.2");
  assert.equal(
    modelConfigTargetIsResident({
      target,
      selectedId: id,
      activeGgufVariant: "Q4_K_M",
      loaded: true,
    }),
    true,
  );
});

test("non-GGUF weights mirror their settings, a LoRA adapter does not", () => {
  const repo = "mlx-community/Qwen3.5-9B-MLX-8bit";
  const snapshot =
    "/hf/models--mlx-community--Qwen3.5-9B-MLX-8bit/snapshots/abc";
  const cached = modelConfigTarget(repo, {
    source: "hub",
    isLora: false,
    loadId: snapshot,
    isDownloaded: true,
    isGguf: false,
  });
  assert.equal(cached.isGguf, false);
  assert.equal(cached.apiLoadable, true);
  // A local folder row leaves isGguf unset rather than false.
  const folder = "/Users/u/.lmstudio/models/mlx-community/Qwen3.5-4B-MLX-4bit";
  assert.equal(
    modelConfigTarget(folder, { source: "local", isLora: false }).apiLoadable,
    true,
  );
  const adapter = "/Users/u/outputs/checkpoint-60";
  assert.equal(
    modelConfigTarget(adapter, { source: "lora", isLora: true }).apiLoadable,
    false,
  );
});

test("the resident settings key a cached repo by its repo id, GGUF quants included", () => {
  const snapshot =
    "/hf/models--mlx-community--Qwen3.5-9B-MLX-8bit/snapshots/abc";
  const resident = (overrides: {
    modelId?: string;
    ggufVariant?: string | null;
    isGguf?: boolean;
    isLora?: boolean;
  }) =>
    residentModelConfigTarget({
      modelId: snapshot,
      ggufVariant: null,
      isGguf: false,
      isLora: false,
      contextLength: null,
      ...overrides,
    });

  const mlx = resident({});
  assert.equal(mlx.id, snapshot);
  assert.equal(mlx.configId, "mlx-community/Qwen3.5-9B-MLX-8bit");
  assert.equal(mlx.apiLoadable, true);
  const gguf = resident({
    modelId: "/hf/models--unsloth--Qwen3-1.7B-GGUF/snapshots/abc",
    isGguf: true,
    ggufVariant: "Q4_K_M",
  });
  // The auto-switch loads a quant by snapshot path; its saved run settings sit under the repo id.
  assert.equal(gguf.configId, "unsloth/Qwen3-1.7B-GGUF");
  assert.equal(gguf.ggufVariant, "Q4_K_M");
  assert.equal(gguf.apiLoadable, true);
  const file = resident({
    modelId: `${snapshot}/model-Q4_K_M.gguf`,
    isGguf: true,
    ggufVariant: "Q4_K_M",
  });
  assert.equal(file.ggufVariant, null);
  assert.equal(file.configId, undefined);
  const folder = "/Users/u/.lmstudio/models/org/Model-MLX";
  assert.equal(resident({ modelId: folder }).configId, undefined);
  assert.equal(
    resident({ modelId: "/Users/u/outputs/checkpoint-60", isLora: true })
      .apiLoadable,
    false,
  );
});

test("a GGUF snapshot's path-keyed settings and sets follow it to the repo id", async () => {
  store.clear();
  const {
    getRunSettingsLoadedOnce,
    getSelectedRunSettings,
    listSavedRunSettings,
    noteRunSettingsLoadedOnce,
    saveRunSettings,
    setSelectedRunSettings,
  } = await import("../src/features/model-picker/model-config/saved-run-settings.ts");
  const snapshot = "/hf/models--unsloth--Qwen3-1.7B-GGUF/snapshots/abc";
  const repo = "unsloth/Qwen3-1.7B-GGUF";
  const small = { ...DEFAULT_PER_MODEL_CONFIG, maxSeqLength: 4096 };
  // What the sidebar saved before it keyed the quant by repo id.
  savePerModelConfig(snapshot, "Q4_K_M", small);
  assert.ok(saveRunSettings(snapshot, "small", small));
  assert.ok(setSelectedRunSettings(snapshot, "Q4_K_M", "small"));
  noteRunSettingsLoadedOnce(snapshot, "Q4_K_M", { name: null, sent: small });
  saveRunSettings(repo, "ctx8k", { ...DEFAULT_PER_MODEL_CONFIG, maxSeqLength: 8192 });

  adoptResidentSnapshotSettings(snapshot, "Q4_K_M");

  assert.deepEqual(listSavedRunSettings(repo).map((set) => set.name), ["ctx8k", "small"]);
  assert.equal(getSelectedRunSettings(repo, "Q4_K_M"), "small");
  assert.equal(listSavedRunSettings(snapshot).length, 0);
  assert.equal(getRunSettingsLoadedOnce(repo, "Q4_K_M")?.sent.maxSeqLength, 4096);
  assert.equal(getRunSettingsLoadedOnce(snapshot, "Q4_K_M"), null);
  const resolved = resolveInitialConfig(repo, "Q4_K_M");
  assert.equal(resolved.remembered, true);
  assert.equal(resolved.config.maxSeqLength, 4096);
});

test("the sidebar moves path-keyed settings after commit, not while rendering the target", () => {
  const sidebar = readSrc("features/model-picker/components/sidebar-model-config.tsx");
  assert.match(
    sidebar,
    /useLayoutEffect\(\(\) => \{[\s\S]*?adoptResidentSnapshotSettings\(modelId, ggufVariant\);[\s\S]*?setAdopted\(adoptKey\);/,
  );
  assert.match(sidebar, /if \(!useSnapshotSettingsAdopted\(modelId, target\.ggufVariant\)\) return null;/);
  assert.match(sidebar, /if \(!useSnapshotSettingsAdopted\(id, meta\.ggufVariant\)\) return null;/);
});

test("a set the cap left behind keeps its only copy and its selection until there is room", async () => {
  store.clear();
  const {
    SAVED_RUN_SETTINGS_PER_MODEL_MAX,
    deleteSavedRunSettings,
    getPinnedRunSettings,
    getSelectedRunSettings,
    listSavedRunSettings,
    saveRunSettings,
    setPinnedRunSettings,
    setSelectedRunSettings,
  } = await import("../src/features/model-picker/model-config/saved-run-settings.ts");
  const snapshot = "/hf/models--unsloth--Qwen3-1.7B-GGUF/snapshots/abc";
  const repo = "unsloth/Qwen3-1.7B-GGUF";
  for (let i = 0; i < SAVED_RUN_SETTINGS_PER_MODEL_MAX; i++) {
    assert.ok(saveRunSettings(repo, `set ${i}`, DEFAULT_PER_MODEL_CONFIG));
  }
  assert.ok(saveRunSettings(snapshot, "overflow", DEFAULT_PER_MODEL_CONFIG));
  assert.ok(setSelectedRunSettings(snapshot, "Q4_K_M", "overflow"));
  assert.ok(setPinnedRunSettings(snapshot, "Q4_K_M", "overflow"));

  adoptResidentSnapshotSettings(snapshot, "Q4_K_M");

  // Not carried over to a name the repo does not list, and not deleted either.
  assert.equal(listSavedRunSettings(repo).length, SAVED_RUN_SETTINGS_PER_MODEL_MAX);
  assert.equal(getSelectedRunSettings(repo, "Q4_K_M"), undefined);
  assert.equal(getPinnedRunSettings(repo, "Q4_K_M"), null);
  assert.deepEqual(listSavedRunSettings(snapshot).map((set) => set.name), ["overflow"]);
  assert.equal(getSelectedRunSettings(snapshot, "Q4_K_M"), "overflow");

  // Freeing a slot brings it in at once, with no sidebar remount or handoff to re-run adoption.
  assert.ok(deleteSavedRunSettings(repo, "set 0"));

  assert.ok(listSavedRunSettings(repo).some((set) => set.name === "overflow"));
  assert.equal(getSelectedRunSettings(repo, "Q4_K_M"), "overflow");
  assert.equal(getPinnedRunSettings(repo, "Q4_K_M"), "overflow");
  assert.equal(listSavedRunSettings(snapshot).length, 0);
});

test("submitting a cached handoff adopts legacy path-keyed settings", () => {
  store.clear();
  const id = "unsloth/Llama-GGUF";
  const loadId = "/cache/models--unsloth--Llama-GGUF/snapshots/legacy";
  const ggufVariant = "Q4_K_M";
  savePerModelConfig(loadId, ggufVariant, {
    ...DEFAULT_PER_MODEL_CONFIG,
    maxSeqLength: 32768,
  });

  requestModelConfigHandoff({
    requestId: "legacy-settings",
    id,
    meta: {
      source: "hub",
      isLora: false,
      loadId,
      ggufVariant,
      isDownloaded: true,
      isGguf: true,
    },
  });

  const adopted = resolveInitialConfig(id, ggufVariant);
  assert.equal(adopted.remembered, true);
  assert.equal(adopted.config.maxSeqLength, 32768);
  assert.equal(resolveInitialConfig(loadId, ggufVariant).remembered, false);
});


test("full checkpoints mirror remembered engine settings to API loads", () => {
  const meta = { source: "hub", isLora: false, isGguf: false, isDownloaded: true } as const;
  assert.equal(modelConfigTarget("unsloth/Qwen3.5-0.8B", meta).apiLoadable, true);
  assert.equal(modelConfigTarget("local-adapter", { ...meta, isLora: true }).apiLoadable, false);
});

test("a failed load reopens the settings its resident panel uses", () => {
  const key = (target: ReturnType<typeof modelConfigTarget>) => [
    target.configId ?? target.id,
    target.ggufVariant,
  ];
  const cases = [
    { id: "/hf/models--mlx-community--Qwen3.5-9B-MLX-8bit/snapshots/abc", variant: null, isGguf: false },
    { id: "/Users/u/models/llama-Q4_K_M.gguf", variant: "Q4_K_M", isGguf: false },
    { id: "/cache/models--unsloth--Llama-GGUF/snapshots/rev", variant: "Q4_K_M", isGguf: true },
    { id: "unsloth/Qwen3-8B-GGUF", variant: "Q4_K_M", isGguf: true },
  ];
  for (const { id, variant, isGguf } of cases) {
    const pick = settingsKeyedPick(id, {
      source: "local",
      isLora: false,
      ggufVariant: variant ?? undefined,
      isGguf,
    });
    const resident = residentModelConfigTarget({
      modelId: id,
      ggufVariant: variant,
      isGguf,
      isLora: false,
      contextLength: null,
    });
    assert.deepEqual(key(modelConfigTarget(pick.id, pick.meta)), key(resident), id);
  }
  assert.equal(settingsKeyedPick(cases[1].id, { source: "local", isLora: false }).meta.isGguf, true);
  const snapshotQuant = settingsKeyedPick(cases[2].id, {
    source: "local",
    isLora: false,
    ggufVariant: "Q4_K_M",
    isGguf: true,
  });
  assert.equal(snapshotQuant.id, "unsloth/Llama-GGUF");
  assert.equal(snapshotQuant.meta.loadId, cases[2].id);
  assert.equal(snapshotQuant.meta.ggufVariant, "Q4_K_M");
  const named = settingsKeyedPick("unsloth/Qwen3-8B-GGUF:Q4_K_M", {
    source: "hub",
    isLora: false,
    ggufVariant: "Q4_K_M",
  });
  assert.equal(named.id, "unsloth/Qwen3-8B-GGUF");
  assert.equal(named.meta.ggufVariant, "Q4_K_M");
  const snapshot = settingsKeyedPick(cases[0].id, { source: "local", isLora: false });
  const snapshotTarget = modelConfigTarget(snapshot.id, snapshot.meta);
  assert.equal(snapshotTarget.id, cases[0].id);
  assert.equal(snapshotTarget.configId, "mlx-community/Qwen3.5-9B-MLX-8bit");
});
