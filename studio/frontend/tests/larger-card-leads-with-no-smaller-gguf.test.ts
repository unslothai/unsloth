// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  leadingMediaGguf,
  mediaGgufFit,
} from "../src/features/model-picker/components/model-selector/leading-gguf.ts";
import {
  pickerOrderedGgufVariants,
  recommendedQuantByGroup,
} from "../src/features/model-picker/components/model-selector/variant-order.ts";
import { groupGgufVariantsForPicker } from "../src/features/model-picker/components/model-selector/variant-presentation.ts";

type Repo = { scope: "image" | "video"; default: string; files: [quant: string, filename: string, mib: number][] };

// Every image and video GGUF repository of the catalog with its file sizes in MiB (2026-12-30).
const REPOS: Record<string, Repo> = JSON.parse(
  readFileSync(new URL("./fixtures/media-gguf-files.json", import.meta.url), "utf-8"),
);
const CARDS = [4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48];
const FREE_RAM = [12, 24, 48];
const MIB = 1024 ** 2;

const filesOf = (repo: string, onDisk: readonly string[] = []) =>
  REPOS[repo].files.map(([quant, filename, mib]) => ({
    quant,
    filename,
    size_bytes: mib * MIB,
    downloaded: onDisk.includes(quant),
  }));
const host = (gpuGb: number, systemRamGb = 24) => ({
  gpuGb,
  systemRamGb,
  hostPooledMemory: false,
  budgetKnown: true,
  isMac: false,
});
const lead = (repo: string, on: Parameters<typeof leadingMediaGguf>[4], onDisk?: readonly string[]) =>
  leadingMediaGguf(repo, filesOf(repo, onDisk), REPOS[repo].default, REPOS[repo].scope === "image", on);

test("a larger card never leads with a smaller file", () => {
  const smaller: string[] = [];
  for (const repo of Object.keys(REPOS)) {
    for (const ram of FREE_RAM) {
      let before = { gb: 0, card: 0, quant: "" };
      for (const card of CARDS) {
        const file = lead(repo, host(card, ram));
        assert.ok(file, repo);
        const gb = file.size_bytes;
        if (gb < before.gb) {
          smaller.push(`${repo}, ${ram} GB of RAM: ${before.quant} on ${before.card} GB, ${file.quant} on ${card} GB`);
        } else {
          before = { gb, card, quant: file.quant };
        }
      }
    }
  }
  assert.deepEqual(smaller, []);
});

test("the file that leads is the one marked Recommended, on every card", () => {
  for (const repo of Object.keys(REPOS)) {
    const files = filesOf(repo);
    const groups = groupGgufVariantsForPicker(files);
    for (const ram of FREE_RAM) {
      for (const card of CARDS) {
        const on = host(card, ram);
        const marked = recommendedQuantByGroup(groups, REPOS[repo].default, {
          fitOf: (bytes) => mediaGgufFit(bytes, on),
          anyBudget: true,
          budgetKnown: true,
          cardGb: 0,
          repoId: repo,
        });
        assert.equal(lead(repo, on)?.quant, [...marked.values()][0], `${repo} on ${card} GB`);
      }
    }
  }
});

test("12 GB cards get the Q4 file of the large models, not Q2 or Q3", () => {
  const picks = [
    "unsloth/Qwen-Image-2512-GGUF",
    "unsloth/Qwen-Image-Edit-2511-GGUF",
    "unsloth/MiniMax-H3-Image-GGUF",
    "unsloth/LTX-2.5-GGUF",
    "unsloth/LTX-2.3-GGUF",
  ].map((repo) => lead(repo, host(12))?.quant);
  assert.deepEqual(picks, [
    "Q4_K_M",
    "Q4_K_M",
    "UD-Q4_K_XL",
    "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL",
    "distilled/ltx-2.3-22b-distilled-Q4_K_M",
  ]);
});

test("the plain Q2_K of MiniMax-H3, which breaks the video, never leads while another file is there", () => {
  const h3 = "unsloth/MiniMax-H3-GGUF";
  for (const card of CARDS) {
    assert.equal(lead(h3, host(card))?.filename, "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", `${card} GB`);
  }
  const onDisk = ["minimax_h3_fl2va_pruned-Q2_K", "minimax_h3_fl2va_pruned-Q3_K"];
  assert.equal(lead(h3, host(10), onDisk)?.quant, "minimax_h3_fl2va_pruned-Q3_K");
});

test("the Hub starts on a MiniMax-H3 file on the disk, whichever task it is for", () => {
  const h3 = "unsloth/MiniMax-H3-GGUF";
  const start = (onDisk: string[], gpuGb = 12, ram = 24) =>
    leadingMediaGguf(h3, filesOf(h3, onDisk), REPOS[h3].default, false, host(gpuGb, ram), true)?.quant;
  const [text, reference] = ["minimax_h3_fl2va_pruned-Q3_K", "minimax_h3_ref2va_pruned-Q3_K"];
  assert.equal(start([reference]), reference);
  assert.equal(start([reference, text]), text);
  assert.equal(start(["minimax_h3_ref2va_pruned-Q2_K"]), REPOS[h3].default);
  assert.equal(start(["minimax_h3_ref2va_pruned-Q8_0"], 6, 12), start([], 6, 12), "too large to run");
});

test("of two files on the disk the recommended one starts", () => {
  const ltx = ["distilled/ltx-2.5-22b-distilled-Q2_K", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL"];
  for (const card of [8, 12, 24]) {
    assert.equal(lead("unsloth/Qwen-Image-2512-GGUF", host(card), ["Q2_K", "Q4_K_M"])?.quant, "Q4_K_M");
    assert.equal(lead("unsloth/LTX-2.5-GGUF", host(card), ltx)?.quant, ltx[1]);
  }
  // A file on the disk still goes before a better one that has to be downloaded.
  assert.equal(lead("unsloth/Qwen-Image-2512-GGUF", host(12), ["Q3_K_M"])?.quant, "Q3_K_M");
});

test("a card that only Vulkan reaches counts for the file that leads", () => {
  const flux = "unsloth/FLUX.1-dev-GGUF";
  const noTorchCard = host(0, 48);
  assert.equal(lead(flux, { ...noTorchCard, vulkanCardGb: 8 })?.quant, "Q4_K_M");
  assert.equal(lead(flux, { ...noTorchCard, vulkanCardGb: 24 })?.quant, "Q6_K");
  assert.equal(lead(flux, noTorchCard)?.quant, "Q6_K");
});

test("a file that cannot run does not lead", () => {
  assert.equal(lead("unsloth/Qwen-Image-2512-GGUF", host(6, 6))?.quant, "Q3_K_M");
});

test("a chat model still leads with the largest file that fits on the card", () => {
  const { ordered, recommended } = pickerOrderedGgufVariants(filesOf("unsloth/Qwen-Image-2512-GGUF"), "Q4_K_M", {
    fitOf: (bytes) => mediaGgufFit(bytes, host(12)),
    anyBudget: true,
    budgetKnown: true,
    cardGb: 0,
  });
  assert.deepEqual([...recommended], ["Q4_K_M"]);
  assert.equal(ordered[0].quant, "Q3_K_M");
});
