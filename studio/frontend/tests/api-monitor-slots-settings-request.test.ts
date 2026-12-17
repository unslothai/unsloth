// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ResidentRunTarget } from "../src/features/api-monitor/slots-settings-request.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const {
  checkpointNamesMonitor,
  keptRunSettingsRequest,
  residentHasRunSettings,
  residentHasSlotsSetting,
  residentMatchesMonitor,
  runSettingsRequest,
  slotsSettingsRequest,
} = await import("../src/features/api-monitor/slots-settings-request.ts");
const { modelConfigTarget, modelConfigTargetIsResident } = await import(
  "../src/features/model-picker/model-config/model-config-handoff.ts"
);

const GGUF: ResidentRunTarget = {
  checkpoint: "unsloth/Qwen3-4B-GGUF",
  ggufVariant: "UD-Q4_K_XL",
  isGguf: true,
  onLlamaCpp: true,
  isLora: false,
  isDiffusion: false,
  loadId: null,
  nativePathToken: null,
  nativePathExpiresAtMs: null,
};

test("Settings opens Advanced without focusing Parallel Slots or changing the load identity", () => {
  const resident = {
    ...GGUF,
    loadId: "/cache/qwen",
    nativePathToken: "token",
    nativePathExpiresAtMs: 1_000,
  };
  const request = runSettingsRequest(resident, "settings", 999);
  const slots = slotsSettingsRequest(resident, "slots", 999);
  assert.equal(request?.focus, "advanced");
  assert.equal(request?.id, resident.checkpoint);
  assert.equal(request?.meta.loadId, resident.loadId);
  assert.equal(request?.meta.nativePathToken, "token");
  assert.deepEqual(request?.meta, slots?.meta);
  assert.equal(runSettingsRequest(resident, "expired", 1_000), null);
  assert.equal(residentHasRunSettings(null), false);
});

test("Settings also supports non-GGUF residents without offering a Slots shortcut", () => {
  const resident = {
    ...GGUF,
    checkpoint: "unsloth/Qwen3-0.6B",
    isGguf: false,
    onLlamaCpp: false,
    ggufVariant: null,
    isLora: true,
  };
  assert.equal(residentHasRunSettings(resident), true);
  assert.equal(
    residentMatchesMonitor(resident, {
      id: resident.checkpoint,
      ggufVariant: null,
    }),
    true,
  );
  assert.equal(runSettingsRequest(resident, "settings")?.meta.isLora, true);
  assert.equal(slotsSettingsRequest(resident, "slots"), null);
});

test("a GGUF resident opens its Run settings on Parallel Slots, as Chat's reload names it", () => {
  assert.deepEqual(slotsSettingsRequest(GGUF, "req-1"), {
    requestId: "req-1",
    id: "unsloth/Qwen3-4B-GGUF",
    focus: "parallelSlots",
    standalone: true,
    meta: {
      source: "local",
      isLora: false,
      loadId: null,
      ggufVariant: "UD-Q4_K_XL",
      nativePathToken: undefined,
      nativePathExpiresAtMs: null,
      isGguf: true,
      isDiffusion: false,
      isDownloaded: true,
    },
  });
});

test("models without a Parallel Slots field stay a plain readout", () => {
  assert.equal(residentHasSlotsSetting(null), false);
  assert.equal(slotsSettingsRequest(null, "req"), null);
  // Transformers, MLX and NPU loads: the monitor reports no llama-server slots for them.
  assert.equal(residentHasSlotsSetting({ ...GGUF, isGguf: false, onLlamaCpp: false }), false);
  // Strata serves a GGUF, but not through llama-server: its settings open as a GGUF's, without slots.
  const strata = { ...GGUF, onLlamaCpp: false };
  assert.equal(residentHasSlotsSetting(strata), false);
  assert.equal(runSettingsRequest(strata, "req")?.meta.isGguf, true);
  // The diffusion runner never receives --parallel.
  assert.equal(residentHasSlotsSetting({ ...GGUF, isDiffusion: true }), false);
});

test("a file-picked GGUF whose access expired cannot be reloaded, so it is not offered", () => {
  const picked = {
    ...GGUF,
    nativePathToken: "tok",
    nativePathExpiresAtMs: 1_000,
  };
  assert.equal(residentHasSlotsSetting(picked, 999), true);
  assert.equal(
    slotsSettingsRequest(picked, "req", 999)?.meta.nativePathToken,
    "tok",
  );
  assert.equal(residentHasSlotsSetting(picked, 1_000), false);
});

test("the readout is offered only when the picker takes the target for the monitor's model", () => {
  const monitor = { id: "unsloth/Qwen3-4B-GGUF", ggufVariant: "UD-Q4_K_XL" };
  assert.equal(residentMatchesMonitor(GGUF, monitor), true);
  // An API auto-switch to another quant of the same repo, before Chat's runtime catches up:
  // Run would reload the old quant.
  assert.equal(
    residentMatchesMonitor(GGUF, { ...monitor, ggufVariant: "Q8_0" }),
    false,
  );
  // A file-picked GGUF: Chat holds the path, the monitor its bare stem; only the server's
  // resident checkpoint ties them.
  const picked = {
    ...GGUF,
    checkpoint: "/home/user/models/qwen3-4b-Q4_K_M.gguf",
    ggufVariant: "Q4_K_M",
    nativePathToken: "tok",
    nativePathExpiresAtMs: Number.MAX_SAFE_INTEGER,
  };
  assert.equal(
    residentMatchesMonitor(picked, {
      id: "qwen3-4b-Q4_K_M",
      ggufVariant: "Q4_K_M",
    }),
    false,
  );
  assert.equal(residentMatchesMonitor(null, monitor), false);
});

test("a kept model's settings open on its own checkpoint and quant", () => {
  const gguf = keptRunSettingsRequest(
    { checkpoint: "unsloth/gemma-3-270m-it-GGUF", quant: "Q4_K_M" },
    "kept",
  );
  assert.equal(gguf.id, "unsloth/gemma-3-270m-it-GGUF");
  assert.equal(gguf.focus, "advanced");
  assert.equal(gguf.meta.ggufVariant, "Q4_K_M");
  assert.equal(gguf.meta.isGguf, true);
  assert.equal(gguf.standalone, true);
  assert.equal(runSettingsRequest(GGUF, "live")?.standalone, true);
  const safetensors = keptRunSettingsRequest(
    { checkpoint: "unsloth/Qwen3-0.6B", quant: null },
    "kept",
  );
  assert.equal(safetensors.meta.ggufVariant, undefined);
  assert.equal(safetensors.meta.isGguf, false);
});

test("a kept standalone GGUF opens its saved settings, keyed without the filename quant", () => {
  const request = keptRunSettingsRequest(
    { checkpoint: "/models/gemma-3-270m-it-Q4_K_M.gguf", quant: "Q4_K_M" },
    "kept",
  );
  assert.equal(request.meta.ggufVariant, undefined);
  assert.equal(request.meta.isGguf, true);
  assert.equal(
    keptRunSettingsRequest(
      { checkpoint: "unsloth/gemma-3-270m-it-GGUF", quant: "Q4_K_M" },
      "kept",
    ).meta.ggufVariant,
    "Q4_K_M",
  );
});

test("a kept HF cache snapshot opens the repo's saved settings and still loads the snapshot", () => {
  const snapshot =
    "/Users/me/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B/snapshots/abc123";
  const request = keptRunSettingsRequest({ checkpoint: snapshot, quant: null }, "kept");
  const target = modelConfigTarget(request.id, request.meta);
  assert.equal(target.configId, "unsloth/Qwen3-0.6B");
  assert.equal(target.id, snapshot);
});

test("a kept quant beside its repo's other quant saves under the repo, not its served name", () => {
  const request = keptRunSettingsRequest(
    { checkpoint: "unsloth/gemma-3-270m-it-GGUF:Q8_0", quant: "Q8_0" },
    "kept",
  );
  assert.equal(request.id, "unsloth/gemma-3-270m-it-GGUF");
  assert.equal(request.meta.ggufVariant, "Q8_0");
});

// The API page's picker checks the target against Chat's checkpoint, so the gate must imply it.
function pickerTakesLiveSettings(resident: ResidentRunTarget, monitorVariant: string | null): boolean {
  const request = runSettingsRequest(resident, "req");
  return (
    request !== null &&
    request.meta.ggufVariant === undefined &&
    modelConfigTargetIsResident({
      target: modelConfigTarget(request.id, request.meta),
      selectedId: resident.checkpoint,
      activeGgufVariant: monitorVariant,
    })
  );
}

test("a model Chat loaded from a local file matches the monitor's file-stem id through the server's path", () => {
  for (const path of ["/models/Qwen3-4B-Q4_K_M.gguf", "C:\\Models\\Qwen3-4B-Q4_K_M.gguf"]) {
    // /status labels a standalone .gguf with the quant in its file name.
    const resident = { ...GGUF, checkpoint: path, ggufVariant: "Q4_K_M" };
    const monitor = { id: "Qwen3-4B-Q4_K_M", ggufVariant: "Q4_K_M" };
    assert.equal(checkpointNamesMonitor(path, monitor.id), true);
    // The monitor never reports the path, so the stem alone can't pick between two files.
    assert.equal(residentMatchesMonitor(resident, monitor), false);
    assert.equal(residentMatchesMonitor(resident, { ...monitor, checkpoint: path }), true);
    assert.equal(pickerTakesLiveSettings(resident, monitor.ggufVariant), true);
  }
});

test("a kept HF-cache file of the primary's repo still needs the primary's quant", () => {
  const resident = {
    ...GGUF,
    checkpoint: "/c/models--org--Repo/snapshots/rev/model-Q4_K_M.gguf",
    ggufVariant: "Q4_K_M",
  };
  assert.equal(residentMatchesMonitor(resident, { id: "org/Repo", ggufVariant: "Q8_0" }), false);
  assert.equal(residentMatchesMonitor(resident, { id: "org/Repo", ggufVariant: "Q4_K_M" }), true);
});

test("a same-named file elsewhere is not the resident, and a repo id still matches without a path", () => {
  const resident = { ...GGUF, checkpoint: "/a/Qwen3-4B-Q4_K_M.gguf", ggufVariant: null };
  const monitor = { id: "Qwen3-4B-Q4_K_M", ggufVariant: null };
  assert.equal(
    residentMatchesMonitor(resident, { ...monitor, checkpoint: "/b/Qwen3-4B-Q4_K_M.gguf" }),
    false,
  );
  // Chat's resident can be a kept slot: with two loaded files sharing the stem, neither is the monitor's.
  const a = { ...monitor, checkpoint: "/a/Qwen3-4B-Q4_K_M.gguf" };
  const kept = { id: "Qwen3-4B-Q4_K_M", checkpoint: "/a/Qwen3-4B-Q4_K_M.gguf" };
  assert.equal(residentMatchesMonitor(resident, { ...a, served: [kept] }), true);
  for (const primary of [
    { id: "Qwen3-4B-Q4_K_M", checkpoint: "/b/Qwen3-4B-Q4_K_M.gguf" },
    // A primary advertised under the monitor's name, loaded from another file.
    { id: "Qwen3-4B-Q4_K_M", checkpoint: "/lm/weights-Q4_K_M.gguf" },
  ]) {
    for (const served of [[primary, kept], [kept, primary]]) {
      assert.equal(residentMatchesMonitor(resident, { ...a, served }), false);
    }
  }
  assert.equal(checkpointNamesMonitor("/b/other.gguf", monitor.id), false);
  assert.equal(checkpointNamesMonitor(null, monitor.id), false);
  const cache = "/home/u/.cache/huggingface/hub/models--unsloth--Qwen3-4B-GGUF/snapshots/abc";
  assert.equal(
    residentMatchesMonitor(GGUF, {
      id: GGUF.checkpoint,
      ggufVariant: GGUF.ggufVariant,
      checkpoint: cache,
    }),
    true,
  );
});

test("a file-picker load listed by its file name matches the monitor's stem", () => {
  // A native lease reports the file name, never the path; the monitor drops the .gguf.
  const label = "gemma-3-270m-it-Q8_0.gguf";
  const resident = {
    ...GGUF,
    checkpoint: label,
    ggufVariant: "Q8_0",
    nativePathToken: "token",
    nativePathExpiresAtMs: 2_000,
  };
  const monitor = { id: "gemma-3-270m-it-Q8_0", ggufVariant: "Q8_0", checkpoint: label };
  assert.equal(residentMatchesMonitor(resident, { ...monitor, checkpoint: null }, 1_000), false);
  assert.equal(residentMatchesMonitor(resident, monitor, 1_000), true);
  const served = [{ id: label, checkpoint: label }];
  assert.equal(residentMatchesMonitor(resident, { ...monitor, served }, 1_000), true);
  assert.equal(pickerTakesLiveSettings({ ...resident, nativePathExpiresAtMs: null }, "Q8_0"), true);
  // After a page reload /status restores only the file name, without a grant to load it again.
  assert.equal(residentMatchesMonitor({ ...resident, nativePathToken: null }, monitor, 1_000), false);
  // An expired lease still can't apply settings.
  assert.equal(residentMatchesMonitor(resident, monitor, 2_000), false);
});

test("a resident an API request renamed still opens its Run settings", () => {
  // Auto-switch records the requested name, so the monitor no longer reports the path's stem.
  const folder = "/models/Qwen4-35B-A3b/abliterated";
  const resident = { ...GGUF, checkpoint: folder, ggufVariant: "Q6_K" };
  const monitor = { id: "Qwen4-35B-A3b/abliterated", ggufVariant: "Q6_K", checkpoint: folder };
  const served = [{ id: monitor.id, checkpoint: folder }];
  assert.equal(residentMatchesMonitor(resident, monitor), false);
  assert.equal(residentMatchesMonitor(resident, { ...monitor, served }), true);
  assert.equal(residentMatchesMonitor(resident, { ...monitor, ggufVariant: "Q8_0", served }), false);
  // The name must label the server's resident, not another loaded model.
  const other = [{ id: monitor.id, checkpoint: "/other/abliterated" }];
  assert.equal(residentMatchesMonitor(resident, { ...monitor, served: other }), false);
  // A picked .gguf renamed to its folder's name.
  const file = `${folder}/abliterated-Q6_K.gguf`;
  const picked = { ...resident, checkpoint: file, ggufVariant: null };
  const renamed = { ...monitor, checkpoint: file, served: [{ id: monitor.id, checkpoint: file }] };
  assert.equal(residentMatchesMonitor(picked, renamed), true);
});

test("a kept slot carrying the monitor's name is not the primary", () => {
  // The primary is listed by its file name, so only the kept slot carries the monitor's id.
  const kept = { ...GGUF, checkpoint: "/a/Qwen3-4B-Q4_K_M.gguf", ggufVariant: null };
  const monitor = {
    id: "Qwen3-4B-Q4_K_M",
    ggufVariant: null,
    checkpoint: "/b/Qwen3-4B-Q4_K_M.gguf",
    served: [
      { id: "Qwen3-4B-Q4_K_M.gguf", checkpoint: "/b/Qwen3-4B-Q4_K_M.gguf" },
      { id: "Qwen3-4B-Q4_K_M", checkpoint: "/a/Qwen3-4B-Q4_K_M.gguf" },
    ],
  };
  assert.equal(residentMatchesMonitor(kept, monitor), false);
  assert.equal(residentMatchesMonitor(kept, { ...monitor, checkpoint: null }), false);
  // The primary renamed to the monitor's id, while Chat still holds the kept slot.
  const primary = [{ id: monitor.id, checkpoint: "/b/Qwen3-4B-Q4_K_M.gguf" }];
  assert.equal(residentMatchesMonitor(kept, { ...monitor, served: primary }), false);
});
