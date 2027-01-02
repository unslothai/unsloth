// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  type DiffusionRouteSearch,
  diffusionRouteSearch,
  routedGgufFilename,
  routedGgufLabel,
  routedImageFilename,
} from "../src/lib/diffusion-route-search.ts";

import { diffusionFileKind, diffusionRoutePick } from "../src/lib/diffusion-route-pick.ts";

const REPO = "unsloth/Z-Image-Turbo-GGUF";

test("an expander pick routes its exact filename as the quant", () => {
  assert.deepEqual(
    diffusionRouteSearch(REPO, {
      ggufFilename: "z-image-turbo-Q4_K_S.gguf",
      ggufVariant: "Q4_K_S",
    }),
    { model: REPO, quant: "z-image-turbo-Q4_K_S.gguf" },
  );
});

test("a pinned pick routes its label, and never as the quant", () => {
  const search: DiffusionRouteSearch = diffusionRouteSearch(REPO, {
    ggufVariant: "Q4_K_S",
  });
  assert.equal(search.quant, undefined);
  assert.deepEqual(search, { model: REPO, ggufQuant: "Q4_K_S" });
});

test("a non-catalog repo keeps its label too", () => {
  assert.deepEqual(
    diffusionRouteSearch("QuantStack/SomeDiffusion-GGUF", {
      ggufVariant: "Q6_K",
    }),
    { model: "QuantStack/SomeDiffusion-GGUF", ggufQuant: "Q6_K" },
  );
});

test("a curated non-GGUF pick routes the model alone", () => {
  assert.deepEqual(diffusionRouteSearch("unsloth/FLUX.1-schnell", {}), {
    model: "unsloth/FLUX.1-schnell",
  });
});

test("blank metadata is dropped rather than routed", () => {
  assert.deepEqual(
    diffusionRouteSearch(REPO, { ggufFilename: "  ", ggufVariant: "" }),
    { model: REPO },
  );
  assert.deepEqual(
    diffusionRouteSearch(REPO, {
      ggufFilename: " a-Q8_0.gguf ",
      ggufVariant: " Q8_0 ",
    }),
    { model: REPO, quant: "a-Q8_0.gguf" },
  );
  assert.deepEqual(
    diffusionRouteSearch(REPO, { ggufFilename: null, ggufVariant: " Q8_0 " }),
    { model: REPO, ggufQuant: "Q8_0" },
  );
});

test("an arrival naming a real file loads it, label or no label", () => {
  const search = { model: "m", quant: "a-Q8_0.gguf", ggufQuant: "Q4_K_S" };
  assert.equal(routedGgufFilename(search), "a-Q8_0.gguf");
  assert.equal(
    routedGgufLabel(search),
    null,
    "the exact filename wins and needs no listing",
  );
});

test("a label left in the filename slot is resolved, not posted", () => {
  assert.equal(routedGgufLabel({ quant: "Q4_K_S" }), "Q4_K_S");
  assert.equal(routedGgufFilename({ quant: "Q4_K_S" }), null);
});

test("an arrival with only the label slot resolves it", () => {
  assert.equal(routedGgufLabel({ ggufQuant: "Q6_K" }), "Q6_K");
  assert.equal(
    routedGgufFilename({}),
    null,
    "and nothing lands in the filename slot",
  );
});

test("an arrival with neither leaves the old path alone", () => {
  assert.equal(routedGgufLabel({}), null);
  assert.equal(routedGgufFilename({}), null);
  assert.equal(routedGgufLabel({ quant: "  ", ggufQuant: "" }), null);
});

test("case and whitespace do not change which slot a value belongs to", () => {
  assert.equal(routedGgufFilename({ quant: " A-Q8_0.GGUF " }), "A-Q8_0.GGUF");
  assert.equal(routedGgufLabel({ ggufQuant: " Q4_K_S " }), "Q4_K_S");
});

test("Download and Run use the same selected SDXL checkpoint", () => {
  const repo = "cagliostrolab/animagine-xl-4.0";
  for (const filename of ["animagine-xl-4.0.safetensors", "animagine-xl-4.0-opt.safetensors"]) {
    const search = diffusionRouteSearch(repo, { checkpointFilename: filename });
    assert.equal(diffusionFileKind(filename), "single_file");
    assert.deepEqual(diffusionRoutePick(search.model, routedImageFilename(search)), {
      repoId: repo,
      opts: { kind: "single_file", filename },
    });
  }
});

test("the Video page loads the checkpoint that was picked on the Hub page", () => {
  const page = readFileSync(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
  assert.match(page, /const routedFilename = routedImageFilename\(routed\);\s*const routedLabel = routedFilename \? null : routedGgufLabel\(routed\);/);
});
