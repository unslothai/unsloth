// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
const { IMAGE_CATALOG } = await import(
  "../src/features/model-picker/components/model-selector/model-catalog.ts"
);
const { imageModelChoices } = await import("../src/features/chat/create-image-mode.ts");

test("a row shows its artifact's own param count, as the Images selector does", () => {
  const offer = new Set(["unsloth/MiniMax-H3-Image-GGUF", "unsloth/Z-Image-Turbo"]);
  const rows = imageModelChoices(IMAGE_CATALOG, offer, () => null);
  const by = Object.fromEntries(rows.map((r) => [r.repoId, r.totalParams]));
  assert.equal(by["unsloth/MiniMax-H3-Image-GGUF"], undefined);
  assert.ok((by["unsloth/Z-Image-Turbo"] ?? 0) > 0);
});

test("the quant list loads like the model picker's: disk first when on device, then the Hub's", () => {
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /return loadPickerGgufVariants\(/);
  assert.match(picker, /\{ onDevice, canDiscoverRemote: \(\) => !isHuggingFaceOffline\(\) \}/);
  assert.match(picker, /const onDevice = downloaded\.has\(repoId\.toLowerCase\(\)\);/);
  // The cached quants show before the Hub answers, as in the model picker.
  assert.match(picker, /\(listing\) => onCached\(rows\(listing\)\),/);
  assert.match(picker, /settle\(repoId, \{ status: "ready", rows, partial: true \}\)/);
  // A partial (on-device only) list never auto-picks its single quant.
  assert.match(picker, /listing\.status !== "ready" \|\| listing\.partial\) return;/);
  assert.match(picker, /const final = known\?\.status === "ready" && !known\.partial;/);
});

test("a queued turn snapshots the Create image switch it was sent with", async () => {
  const { snapshotQueuedChatRunSettings } = await import(
    "../src/features/chat/utils/queued-chat-run-settings.ts"
  );
  const { useCreateImageStore } = await import("../src/features/chat/stores/create-image-store.ts");
  const state = { params: {} } as Parameters<typeof snapshotQueuedChatRunSettings>[0];
  useCreateImageStore.getState().setEnabled(true);
  const queued = snapshotQueuedChatRunSettings(state);
  useCreateImageStore.getState().setEnabled(false);
  assert.equal(queued.createImageEnabled, true);
  assert.equal(snapshotQueuedChatRunSettings(state).createImageEnabled, false);
  assert.match(
    readSrc("features/chat/api/chat-adapter.ts"),
    /\(queuedRunSettings\?\.createImageEnabled \?\? true\) &&\s*useCreateImageStore\.getState\(\)\.enabled &&\s*!deepResearchArmed;/,
  );
});

test("the download dialog uses the Images page's pick and load toasts, and a superseded load stays out", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /const loadToast = createMediaLoadToast</);
  assert.match(dialog, /classNames: MODEL_LOAD_TOAST_CLASSNAMES,/);
  assert.match(dialog, /loadToast\.open\(\{ name: pick\.name, progress: null \}, pickToastId\);/);
  assert.match(dialog, /if \(!staged\.current\) preparing\.current = pickToast\.show\(pending\.name\);/);
  // loadPick(pick, plan, encoder, pickToastId): the encoder slot is #23554's cached FP8 / INT8 choice.
  assert.match(dialog, /void loadPick\(pending, plan\.plan, undefined, pickToast\.take\(preparing\.current\)\);/);
  // A load deferred to the next turn, or dropped, still closes the toast it was handed.
  assert.match(dialog, /if \(loadOnSend\) \{[\s\S]{0,140}?return noLoad\(\);/);
  assert.match(dialog, /if \(pickToastId !== undefined\) toast\.dismiss\(pickToastId\);/);
  assert.match(dialog, /void loadPick\(done\.pick, done\.plan, done\.encoder, pickToast\.take\(done\.toastId\)\);/);
  assert.match(dialog, /if \(superseded\(\)\) return close\(\);\s*useCreateImageStore\.getState\(\)\.setGenerator/);
  // Load progress is one per server: a newer pick's load owns the toast, and an older load stops polling.
  assert.match(dialog, /if \(loadToastPick !== pick\) return;/);
  assert.match(dialog, /setTimeout\(resolve, LOAD_POLL_MS\)\);[\s\S]{0,140}?if \(superseded\(\)\) return close\(\);/);
  assert.match(dialog, /\} catch \(error\) \{\s*if \(superseded\(\)\) return close\(\);/);
  // Rechecked after the progress read, so a superseded load neither fails nor updates the newer toast.
  assert.match(dialog, /getDiffusionLoadProgress\(\);\s*\} catch \{\s*continue;\s*\}\s*if \(superseded\(\)\) return close\(\);/);
});

test("an Eject during the generator read wins; a Loaded-panel eject clears the pick like the chat picker's", () => {
  assert.match(
    readSrc("features/chat/create-image-ready.ts"),
    /const ejectsAtStart = ejects;[\s\S]*?await getDiffusionStatus\(\)[\s\S]*?if \(ejects !== ejectsAtStart \|\| !useCreateImageStore\.getState\(\)\.enabled\) return null;/,
  );
  const loaded = readSrc("features/loaded-models/loaded-models-api.ts");
  assert.match(loaded, /if \(source === "image"\) clearCreateImageGeneratorFor\(\[entry\.name, entry\.label\]\);/);
  assert.match(loaded, /names\.some\(\(name\) => name && modelIdsMatch\(repo, name\)\)/);
  assert.match(loaded, /const repo = store\.generator \? generatorRepo\(store\.generator\) : null;/);
});

test("a generator's repo half keeps a Windows drive path whole", async () => {
  const { generatorName, generatorRepo } = await import(
    "../src/features/chat/stores/create-image-store.ts"
  );
  assert.equal(generatorRepo(generatorName("org/repo", "model-Q4_K_M.gguf")), "org/repo");
  assert.equal(generatorRepo("org/repo"), "org/repo");
  assert.equal(generatorRepo("D:\\Models\\Z-Image-Turbo"), "D:\\Models\\Z-Image-Turbo");
  assert.equal(generatorRepo(generatorName("D:\\Models\\flux", "flux-Q8_0.gguf")), "D:\\Models\\flux");
  assert.equal(generatorRepo("/models/flux:flux-Q8_0.gguf"), "/models/flux");
  assert.equal(generatorRepo(generatorName("org/image-GGUF", "Q4_K_M/model.gguf")), "org/image-GGUF");
  assert.equal(generatorRepo(generatorName("D:\\Models\\flux", "Q8_0/flux.gguf")), "D:\\Models\\flux");
});

test("paused tool calls show in the existing notice, and the MCP path asks for its hint", () => {
  const notice = readSrc("features/chat/tool-calls-paused-notice.tsx");
  assert.match(notice, /paused &&\s*createImageOn &&\s*!s\.supportsBuiltinImageGeneration &&\s*selectedToolsRunInStudio\(\{ \.\.\.s, enabledMcpServers, toolsEnabled: true \}\)/);
  assert.match(notice, /if \(!\(paused && \(toolsOn \|\| createImageBlocked\)\)\) \{/);
  // A hosted image model still renders while paused, so only a blocked Create image is named.
  assert.match(notice, /<RemoteToolsPausedNotice createImage=\{createImageBlocked\} \/>/);
  assert.match(notice, /\{createImage \? <>\{t\("settings\.remoteLan\.imagePaused"\)\}/);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /\} else if \(createImageServerId !== null\) \{[\s\S]{0,160}?create_image_server: createImageServerId \};/);
});
