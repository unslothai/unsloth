// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Settings > System lists the other vendor's cards on an NVIDIA + AMD host (#12248).

import assert from "node:assert/strict";
import test from "node:test";

import {
  backendLabel,
  otherVendorGpuRows,
} from "../src/features/settings/lib/other-vendor-gpus.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const { en } = await import("../src/i18n/locales/en.ts");

test("a single-vendor host has no other-vendor rows", () => {
  assert.deepEqual(otherVendorGpuRows(undefined), []);
  assert.deepEqual(otherVendorGpuRows([]), []);
});

test("a nameless sysfs AMD row falls back to its vendor and keeps its qualified id", () => {
  const [row] = otherVendorGpuRows([
    {
      vendor: "amd",
      backend: "rocm",
      index: 0,
      qualified_id: "rocm:0",
      name: null,
      memory_total_gb: 31.86,
      trainable: false,
    },
  ]);
  assert.deepEqual(row, {
    key: "rocm:0",
    name: null,
    vendorLabel: "AMD",
    qualifiedId: "rocm:0",
    memoryTotalGb: 31.86,
    runsGguf: false,
  });
});

test("the card a ROCm llama.cpp runs on beside CUDA torch says it runs GGUF chat", () => {
  const devices = [
    { vendor: "amd", backend: "rocm", index: 0, qualified_id: "rocm:0" },
  ];
  const rocm = { backend: "rocm", devices: [{ index: 0 }] };
  assert.equal(otherVendorGpuRows(devices, rocm)[0].runsGguf, true);
  assert.equal(
    otherVendorGpuRows(devices, { backend: "cuda", devices: [{ index: 0 }] })[0].runsGguf,
    false,
  );
  assert.equal(otherVendorGpuRows(devices, null)[0].runsGguf, false);
});

test("a card a visibility mask hides from llama.cpp is not marked as running GGUF chat", () => {
  // ROCm torch, CUDA llama.cpp, CUDA_VISIBLE_DEVICES=0: llama.cpp sees card 0 only.
  const rows = otherVendorGpuRows(
    [
      { vendor: "nvidia", backend: "cuda", index: 0, qualified_id: "cuda:0" },
      { vendor: "nvidia", backend: "cuda", index: 1, qualified_id: "cuda:1" },
    ],
    { backend: "cuda", devices: [{ index: 0 }] },
  );
  assert.deepEqual(
    rows.map((r) => [r.qualifiedId, r.runsGguf]),
    [
      ["cuda:0", true],
      ["cuda:1", false],
    ],
  );
  assert.equal(en.settings.resources.gpu.runsGguf, "runs GGUF chat");
});

test("an NVIDIA row beside ROCm torch keeps its name; unknown capacity stays unknown", () => {
  const [row] = otherVendorGpuRows([
    {
      vendor: "nvidia",
      index: 0,
      qualified_id: "cuda:0",
      name: "NVIDIA GeForce RTX 4090",
      memory_total_gb: null,
    },
  ]);
  assert.equal(row.name, "NVIDIA GeForce RTX 4090");
  assert.equal(row.vendorLabel, "NVIDIA");
  assert.equal(row.memoryTotalGb, null);
});

test("the note names the installed torch's backend", () => {
  assert.equal(backendLabel("cuda"), "CUDA");
  assert.equal(backendLabel("rocm"), "ROCm");
  assert.match(en.settings.resources.gpu.otherVendorNote, /\{backend\} PyTorch/);
});

test("the System tab renders other_vendor_devices from the training inventory", async () => {
  const tab = await readSrcAsync("features/settings/tabs/resources-tab.tsx");
  assert.match(
    tab,
    /otherVendorGpuRows\(\s*gpuInventory\?\.other_vendor_devices,\s*separateInferenceGpu\?\.available \? separateInferenceGpu : null,?\s*\)/,
  );
  assert.match(tab, /settings\.resources\.gpu\.runsGguf/);
  assert.match(tab, /settings\.resources\.gpu\.otherVendorNote/);
});

test("an unmapped Windows AMD row gets no ROCm id and no GGUF label", () => {
  const rows = otherVendorGpuRows(
    [
      { vendor: "amd", backend: "rocm", index: null, qualified_id: null, name: "AMD Radeon AI PRO R9700" },
      { vendor: "amd", backend: "rocm", index: null, qualified_id: null, name: "AMD Radeon RX 7900 XTX" },
    ],
    { backend: "rocm", devices: [{ index: 0 }, { index: 1 }] },
  );
  assert.deepEqual(
    rows.map((r) => [r.qualifiedId, r.runsGguf]),
    [
      [null, false],
      [null, false],
    ],
  );
  assert.equal(new Set(rows.map((r) => r.key)).size, 2);
});
