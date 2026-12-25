// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { curatedPickerFit } from "../src/features/model-picker/components/model-selector/media-picker-fit.ts";
import {
  IMAGE_CATALOG,
  curatedRowLabelFor,
} from "../src/features/model-picker/components/model-selector/model-catalog.ts";
import { classifyHost } from "../src/features/model-picker/components/model-selector/host-artifact-policy.ts";
import { loadScopedGpu } from "../src/features/model-picker/components/model-selector/recommended-fit.ts";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import type * as CardHooks from "../src/hooks/use-media-load-cards.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import * as mediaLoadCards from "../src/lib/media-load-cards.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { cardForRow, cardsDiffer, gpuOnCard, normalizeMediaLoadCards } = mediaLoadCards;

let system: unknown = null;
const gpuHooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: { useState: (initial: unknown) => [initial, () => {}], useEffect: () => {} },
    "./use-system": { getCachedSystemInfo: () => system },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

function pc(cards: number[], mediaCards?: Record<string, unknown>) {
  const gpu = {
    available: true,
    backend: "cuda",
    devices: cards.map((gb, index) => ({
      index,
      visible_ordinal: index,
      index_kind: "physical",
      memory_total_gb: gb,
    })),
  };
  system = {
    status: "ready",
    device_backend: "cuda",
    dense_quant_supported: !mediaCards,
    dense_quant_schemes: mediaCards ? [] : ["int8"],
    media_cards: mediaCards,
    memory: { total_gb: 32, available_gb: 24 },
    gpu,
    inference_gpu: gpu,
  };
  return gpuHooks.useGpuInfo();
}

function verdict(gpu: GpuHooks.GpuInfo, id: string) {
  const row = loadScopedGpu(gpu, true);
  return curatedPickerFit(id, IMAGE_CATALOG, {
    gpuGb: row.memoryTotalGb,
    systemRamGb: row.systemRamAvailableGb,
    denseQuantSchemes: row.denseQuantSchemes,
  })?.status;
}

test("a row is judged by the card its load takes, not by the first one", () => {
  const FLUX = "unsloth/FLUX.1-dev";
  const Z_IMAGE = "unsloth/Z-Image-Turbo";
  const gpu = pc([8, 24]);
  // As every list read it so far: FLUX.1 does not fit, Z-Image is offloaded to RAM.
  assert.deepEqual([verdict(gpu, FLUX), verdict(gpu, Z_IMAGE)], ["exceeds", "offload"]);
  const answer = normalizeMediaLoadCards({ card: 1, cards: {} });
  const onCard = gpuOnCard(gpu, cardForRow(answer, FLUX));
  assert.deepEqual([verdict(onCard, FLUX), verdict(onCard, Z_IMAGE)], ["offload", null]);
  // And the other way round: ticking the small card.
  const small = gpuOnCard(pc([24, 8]), 1);
  assert.equal(small.loadDeviceMemoryGb, 8);
  assert.equal(verdict(small, FLUX), "exceeds");
});

test("two rows of one list can take different cards", () => {
  const gpu = pc([16, 24]);
  const answer = normalizeMediaLoadCards({ card: 0, cards: { "unsloth/Krea-2-Turbo": 1 } });
  const gb = (id: string) => gpuOnCard(gpu, cardForRow(answer, id)).loadDeviceMemoryGb;
  assert.equal(gb("unsloth/krea-2-turbo"), 24);
  assert.equal(gb("unsloth/Qwen-Image-Edit-2511"), 16);
});

test("an unknown answer or card leaves the PC as it was", () => {
  const gpu = pc([8, 24]);
  for (const raw of [null, undefined, {}, { card: null, cards: {} }, { detail: "Not Found" }]) {
    assert.equal(normalizeMediaLoadCards(raw), null);
  }
  assert.equal(gpuOnCard(gpu, cardForRow(null, "a/b")), gpu);
  assert.equal(gpuOnCard(gpu, 7), gpu);
});

test("an old card beside a new one does not take the new card's labels", () => {
  const id = "unsloth/Qwen-Image-2.1-GGUF";
  const gpu = pc([8, 24], {
    0: { dense_quant_supported: false, dense_quant_schemes: [], slow_media_rows: {} },
    1: {
      dense_quant_supported: true,
      dense_quant_schemes: ["int8"],
      slow_media_rows: { [id.toLowerCase()]: false },
    },
  });
  const name = (row: GpuHooks.GpuInfo, repo: string) =>
    curatedRowLabelFor(
      repo,
      IMAGE_CATALOG,
      classifyHost({
        deviceBackend: row.backend,
        budgetKnown: row.budgetKnown,
        denseQuantSupported: row.denseQuantSupported,
      }),
      row.denseQuantSchemes,
      row.slowMediaRows,
    )?.name;
  assert.match(name(gpu, id) ?? "", /\(Slow\)/);
  assert.doesNotMatch(name(gpuOnCard(gpu, 1), id) ?? "", /\(Slow\)/);
  assert.match(name(gpuOnCard(gpu, 1), "unsloth/Qwen-Image-2.1") ?? "", /Fast FP8/);
  assert.match(name(gpuOnCard(gpu, 0), id) ?? "", /\(Slow\)/);
});

test("only a PC whose cards differ has something to ask", () => {
  assert.equal(cardsDiffer(pc([24]).mediaCards), false);
  assert.equal(cardsDiffer(pc([24, 24]).mediaCards), false);
  assert.equal(cardsDiffer(pc([8, 24]).mediaCards), true);
  assert.equal(cardsDiffer(undefined), false);
});

/** Renders the hook until nothing changes; effects run at once. */
function render(gpu: GpuHooks.GpuInfo, options: Record<string, unknown>, reply: unknown) {
  const requests: Record<string, unknown>[] = [];
  const state: unknown[] = [];
  const ran: unknown[][] = [];
  let slot = 0;
  const hooks = loadWithStubs<typeof CardHooks>(
    new URL("../src/hooks/use-media-load-cards.ts", import.meta.url),
    {
      react: {
        useState: (initial: unknown) => {
          const at = slot++;
          if (!(at in state)) state[at] = initial;
          return [
            state[at],
            (next: unknown) => {
              state[at] = typeof next === "function" ? next(state[at]) : next;
            },
          ];
        },
        useCallback: (fn: unknown) => fn,
        useMemo: (read: () => unknown) => read(),
        useEffect: (run: () => void, deps: unknown[]) => {
          if (ran[0]?.every((dep, i) => dep === deps[i])) return;
          ran[0] = deps;
          run();
        },
      },
      "@/features/auth": {
        authFetch: async (_url: string, init: { body: string }) => {
          requests.push(JSON.parse(init.body));
          return { ok: reply !== null, json: async () => reply };
        },
      },
      "@/lib/media-load-cards": mediaLoadCards,
      "./use-gpu-info": { useGpuInfo: () => gpu },
    },
  );
  const draw = () => {
    slot = 0;
    return hooks.useMediaLoadCards("image", {
      open: true,
      catalog: IMAGE_CATALOG,
      ...options,
    } as Parameters<typeof hooks.useMediaLoadCards>[1]);
  };
  return { requests, draw, settle: () => new Promise((done) => setTimeout(done, 0)) };
}

test("the page asks the backend with the load settings, and again for searched rows", async () => {
  const list = render(pc([8, 24]), { speedMode: "off" }, { card: 1, cards: {} });
  assert.equal(list.draw().answer, null);
  await list.settle();
  assert.deepEqual(list.draw().answer, { card: 1, cards: {} });
  assert.equal(list.requests.length, 1);
  assert.equal(list.requests[0].kind, "image");
  assert.equal(list.requests[0].speed_mode, "off");
  assert.ok((list.requests[0].models as string[]).includes("unsloth/FLUX.1-dev"));
  list.draw().ask(["someone/else"]);
  list.draw().ask(["someone/else"]);
  list.draw();
  assert.equal(list.requests.length, 2);
  assert.ok((list.requests[1].models as string[]).includes("someone/else"));
});

test("an older backend, equal cards and a ticked card need no answer", async () => {
  const old = render(pc([8, 24]), {}, null);
  old.draw();
  await old.settle();
  assert.equal(old.draw().answer, null);

  const equal = render(pc([24, 24]), {}, { card: 1, cards: {} });
  assert.equal(equal.draw().answer, null);
  assert.equal(equal.requests.length, 0);

  const closed = render(pc([8, 24]), { open: false }, { card: 1, cards: {} });
  closed.draw();
  assert.equal(closed.requests.length, 0);

  const ticked = render(pc([8, 24]), { gpu: "0" }, { card: 1, cards: {} });
  assert.deepEqual(ticked.draw().answer, { card: 0, cards: {} });
  assert.equal(ticked.requests.length, 0);
  // A stored pick of a card that is gone loads on Automatic.
  const stale = render(pc([8, 24]), { gpu: "5" }, { card: 1, cards: {} });
  stale.draw();
  assert.equal(stale.requests.length, 1);
});
