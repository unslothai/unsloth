// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  IMAGE_CATALOG,
  VIDEO_CATALOG,
  catalogGroupFitsDevice,
  curatedArtifactFitsDevice,
  groupForRepoId,
  pickDefaultArtifact,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";

const H3 = "MiniMaxAI/MiniMax-H3";
const h3Group = groupForRepoId(H3, VIDEO_CATALOG);
if (!h3Group)
  throw new Error("MiniMax-H3 group missing from the video catalog");
const h3 = h3Group;
const notDownloaded = () => false;
const EXTRA = {
  "minimaxai/minimax-h3": [
    { gpuGb: 14, systemRamGb: 66, requiresQuantisedStreaming: true },
  ],
};

const HOSTS = {
  ada48: { gpuGb: 47.99, systemRamGb: 77 },
  rtx3090: { gpuGb: 24, systemRamGb: 80 },
  a100_40: { gpuGb: 39.39, systemRamGb: 72 },
  g4: { gpuGb: 95.59, systemRamGb: 160 },
  card16: { gpuGb: 15.99, systemRamGb: 88 },
  card12: { gpuGb: 12, systemRamGb: 88 },
};

test("without backend tiers every listed consumer host still lands on GGUF (base routing)", () => {
  for (const [name, host] of Object.entries(HOSTS)) {
    if (name === "g4") continue;
    const pick = pickDefaultArtifact(h3, {
      ...host,
      quantisedStreaming: true,
      isDownloaded: notDownloaded,
    });
    assert.equal(pick.format, "gguf", name);
  }
});

test("backend tiers make the Diffusers INT8 row the default where it runs", () => {
  for (const name of [
    "ada48",
    "rtx3090",
    "a100_40",
    "g4",
    "card16",
  ] as const) {
    const budget = {
      ...HOSTS[name],
      quantisedStreaming: true,
      extraOffloadFitTiers: EXTRA,
    };
    assert.equal(
      pickDefaultArtifact(h3, { ...budget, isDownloaded: notDownloaded })
        .format,
      "bf16",
      name,
    );
    assert.equal(
      curatedArtifactFitsDevice(H3, VIDEO_CATALOG, budget),
      true,
      name,
    );
    assert.equal(catalogGroupFitsDevice(h3, budget, notDownloaded), true, name);
  }
});

test("GGUF stays the fallback when RAM, VRAM or streaming cannot fit", () => {
  const cases = [
    { gpuGb: 8, systemRamGb: 120, quantisedStreaming: true },
    { gpuGb: 48, systemRamGb: 40, quantisedStreaming: true },
    { gpuGb: 12, systemRamGb: 88, quantisedStreaming: true },
    { gpuGb: 12, systemRamGb: 58, quantisedStreaming: true },
    { gpuGb: 24, systemRamGb: 58, quantisedStreaming: true },
    { gpuGb: 48, systemRamGb: 120, quantisedStreaming: false },
    { gpuGb: 48, systemRamGb: 120, quantisedStreaming: undefined },
  ];
  for (const c of cases) {
    const pick = pickDefaultArtifact(h3, {
      ...c,
      extraOffloadFitTiers: EXTRA,
      isDownloaded: notDownloaded,
    });
    assert.equal(pick.format, "gguf", JSON.stringify(c));
  }
});

test("a 12 GB card takes the INT8 row once the backend reports its tier, unless the GGUF is already there", () => {
  const budget = {
    ...HOSTS.card12,
    systemRamGb: 54,
    quantisedStreaming: true,
    extraOffloadFitTiers: {
      "minimaxai/minimax-h3": [
        { gpuGb: 14, systemRamGb: 38, requiresQuantisedStreaming: true },
        { gpuGb: 11.5, systemRamGb: 38, requiresQuantisedStreaming: true },
      ],
    },
  };
  for (const gpuGb of [12, 11.99, 11.94]) {
    assert.equal(
      pickDefaultArtifact(h3, { ...budget, gpuGb, isDownloaded: notDownloaded })
        .format,
      "bf16",
      String(gpuGb),
    );
  }
  assert.equal(curatedArtifactFitsDevice(H3, VIDEO_CATALOG, budget), true);
  const row = curatedPickerFit(H3, VIDEO_CATALOG, budget);
  assert.equal(row?.status, "offload");
  assert.equal(row && "ramGb" in row ? row.ramGb : undefined, 38);
  const before = { ...budget, extraOffloadFitTiers: EXTRA };
  assert.equal(curatedPickerFit(H3, VIDEO_CATALOG, before)?.status, "exceeds");
  const hasGguf = (id: string) => id === "unsloth/MiniMax-H3-GGUF";
  for (const other of [
    { isDownloaded: hasGguf },
    { isDownloaded: notDownloaded, systemRamGb: 28 },
    { isDownloaded: notDownloaded, gpuGb: 8 },
    { isDownloaded: notDownloaded, quantisedStreaming: false },
  ]) {
    assert.equal(
      pickDefaultArtifact(h3, { ...budget, ...other }).format,
      "gguf",
      JSON.stringify(other),
    );
  }
});

test("with the 7.5 GiB tier 8 and 10 GB cards pick INT8, unless the GGUF is already there", () => {
  const extraOffloadFitTiers = {
    "minimaxai/minimax-h3": [
      { gpuGb: 7.5, systemRamGb: 38, requiresQuantisedStreaming: true },
    ],
  };
  for (const gpuGb of [7.99, 10]) {
    const budget = {
      gpuGb,
      systemRamGb: 54,
      quantisedStreaming: true,
      extraOffloadFitTiers,
    };
    const pick = (isDownloaded: (id: string) => boolean) =>
      pickDefaultArtifact(h3, { ...budget, isDownloaded }).format;
    assert.equal(pick(notDownloaded), "bf16", String(gpuGb));
    assert.equal(pick((id) => id === "unsloth/MiniMax-H3-GGUF"), "gguf");
    assert.equal(curatedArtifactFitsDevice(H3, VIDEO_CATALOG, budget), true);
  }
});

test("backend tiers only widen: a host the catalog admits stays admitted with none reported", () => {
  const g4 = { ...HOSTS.g4, quantisedStreaming: true };
  assert.equal(curatedArtifactFitsDevice(H3, VIDEO_CATALOG, g4), true);
  assert.equal(
    curatedArtifactFitsDevice(H3, VIDEO_CATALOG, {
      ...g4,
      extraOffloadFitTiers: {},
    }),
    true,
  );
});

test("backend tiers never replace the size rule of an artifact without catalog tiers", () => {
  const id = "Qwen/Qwen-Image-2512";
  const budget = { gpuGb: 24, systemRamGb: 64, quantisedStreaming: true };
  const before = curatedArtifactFitsDevice(id, IMAGE_CATALOG, budget);
  assert.equal(before, false);
  assert.equal(
    curatedArtifactFitsDevice(id, IMAGE_CATALOG, {
      ...budget,
      extraOffloadFitTiers: {
        [id.toLowerCase()]: [{ gpuGb: 1, systemRamGb: 1 }],
      },
    }),
    before,
  );
});
