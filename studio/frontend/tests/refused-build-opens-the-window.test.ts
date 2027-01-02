// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";
import { handler } from "./helpers/page-code.ts";

registerBundlerResolver();
const { LoadRequestError } = await import("../src/lib/multi-model-refusal.ts");
const { UNIFIED_MEMORY_LOAD_REFUSAL } = await import("../src/lib/unified-memory-load-refusal.ts");
const { offersInstead, refusalOf, refused } = await import("../src/features/media-catalog/refused-build.ts");

const REASON = "MiniMax-H3 needs about 40 GB of system RAM";
const refusal = (headers: Record<string, string> = {}) => new LoadRequestError(REASON, 409, headers);
const FAST = { kind: "fast_fp8", repoId: "org/model", loadKind: "pipeline", title: "Fast FP8", note: "", best: true, needsCard: false } as const;
// Listed without a file: its plan names the one that leads the list.
const GGUF = { ...FAST, kind: "gguf", repoId: "org/model-GGUF", loadKind: "gguf", title: "GGUF", best: false } as const;
const GGUF_FILE = { ...GGUF, filename: "model-Q4_K_M.gguf", quant: "Q4_K_M" } as const;
const FULL = { ...FAST, kind: "full", title: "Full model, 16-bit", best: false } as const;
const FILES = { repoId: "org/model-GGUF", files: ["model-Q4_K_M.gguf"], bytes: 5 };
type Request = NonNullable<Parameters<typeof offersInstead>[1]>;
type Plan = Awaited<ReturnType<Request["planOf"]>>;
const runs = (offer: object) => ({ plan: { entries: [], total_bytes: 5 }, entries: [FILES], offer }) as unknown as Plan;
const request = (picked: Request["picked"], refuses: string[], asked: string[] = []): Request => ({
  offers: [FAST, GGUF, FULL],
  picked,
  planOf: async (offer) => {
    asked.push(offer.kind);
    if (refuses.includes(offer.kind)) throw refusal();
    return runs(offer.kind === "gguf" ? GGUF_FILE : offer);
  },
});

test("a refusal says why, any other error says nothing of the build", () => {
  assert.equal(refusalOf(refusal())?.plan.incompatible_reason, REASON);
  assert.equal(refused(refusalOf(refusal())!), true);
  for (const other of [new LoadRequestError("bad file", 400, {}), new LoadRequestError("down", 503, {}), new TypeError("Failed to fetch")])
    assert.equal(refusalOf(other), null);
  assert.equal(refusalOf(refusal({ "x-unsloth-refusal": UNIFIED_MEMORY_LOAD_REFUSAL })), null, "Load anyway answers this one");
});

test("the window opens with the best build that runs, and the refused one keeps its reason", async () => {
  const known = refusalOf(refusal())!;
  const asked: string[] = [];
  const instead = await offersInstead(known, request("fast_fp8", [], asked));
  assert.deepEqual([instead?.offers.picked, instead?.known.entries, asked], ["gguf", [FILES], ["gguf"]]);
  assert.equal(await instead!.offers.planOf(FAST), known, "not asked again");
  assert.deepEqual(instead?.offers.offers, [FAST, GGUF_FILE, FULL], "the build that is marked has its file");
  assert.equal((await offersInstead(known, request("fast_fp8", ["gguf"])))?.offers.picked, "full");
  assert.equal((await offersInstead(known, request("gguf", [])))?.offers.picked, "fast_fp8");
});

test("no window when no build runs, when the model has no offers, or when the refusal has a remedy", async () => {
  const known = refusalOf(refusal())!;
  assert.equal(await offersInstead(known, request("fast_fp8", ["gguf", "full"])), null);
  assert.equal(await offersInstead(known, null), null);
  for (const incompatible_code of ["needs_pytorch", UNIFIED_MEMORY_LOAD_REFUSAL])
    assert.equal(await offersInstead({ ...known, plan: { ...known.plan, incompatible_code } }, request("fast_fp8", [])), null);
});

type Asked = { plan: Plan["plan"]; entries: unknown; offers: Request };
type Way = { reload?: boolean; loras?: object[]; answer?: "take" | "cancel"; refuses?: string[]; inPlan?: boolean };

/** A click on org/model, whose build this PC refuses: the window, the build taken from it and what is loaded instead. */
async function click(page: "video" | "images", { reload, loras, answer = "take", refuses = [], inPlan }: Way = {}) {
  const seen = { windows: [] as Asked[], taken: [] as { kind: string }[], loads: 0, said: [] as unknown[], agreed: { current: null as string | null } };
  const plan = async () => {
    if (!inPlan) throw refusal();
    return { entries: [], total_bytes: 0, incompatible_reason: REASON };
  };
  const scope: Record<string, unknown> = {
    pickSeq: { current: 0 },
    pickGuard: { holds: () => true },
    pendingConsent: { current: null },
    pendingStagedLoad: { current: null },
    agreedOffer: seen.agreed,
    quantRevert: { current: null },
    oversizedLoadOnce: { current: false },
    SWITCHING_MODELS: "Switching models",
    currentLoadAdvanced: () => ({ engine: "auto", loras: page === "images" ? loras : undefined }),
    modelSelectionAction: "load",
    isRetiredCopySnapshot: () => false,
    pickComponentFiles: () => null,
    withSettledVramBudget: (ask: () => unknown) => ask(),
    getVideoDownloadPlan: plan,
    requestDownloadPlan: plan,
    diffusionStagingEntries: (entries: unknown) => entries,
    h3TaskOfFile: () => undefined,
    readAllowOversizedLoad: () => false,
    shouldOfferLoadAnyway: () => false,
    videoLoraRefusal: () => null,
    VramBudgetSaveError: class extends Error {},
    offersInstead,
    refusalOf,
    offersOf: async () => request("fast_fp8", refuses),
    planKey: JSON.stringify,
    requestConsent: async (asked: Asked) => {
      seen.windows.push(asked);
      // As the window: the marked row of its list.
      const offer = asked.offers.offers.find(({ kind }) => kind === asked.offers.picked);
      return answer === "take" ? { plan: asked.plan, entries: asked.entries, upgrade: false, offer } : null;
    },
    takeOfferRef: { current: (offer: { kind: string }) => seen.taken.push(offer) },
    handleLoadRef: { current: async () => (seen.loads++, false) },
    toast: { error: (words: unknown) => seen.said.push(words) },
    reportLoadFailure: (_: unknown, words: unknown) => seen.said.push(words),
  };
  if (page === "video") {
    const run = handler<(...args: unknown[]) => Promise<boolean>>("features/video/video-page.tsx", "planLoad", scope);
    const hold = { notice: reload ? "Reloading the model" : "Switching models" };
    await run(hold, "org/model", { kind: "pipeline", loras }, "hub", 1, false);
  } else {
    const run = handler<(...args: unknown[]) => Promise<boolean>>("features/images/images-page.tsx", "loadOrStage", scope);
    await run("org/model", { kind: "pipeline" }, "hub", reload ? undefined : 1, false, undefined, reload);
  }
  return seen;
}

for (const page of ["video", "images"] as const) {
  test(`${page}: a click on a refused build opens the window, and the build taken there is loaded`, async () => {
    for (const inPlan of [false, true]) {
      const { windows, taken, loads, said, agreed } = await click(page, { inPlan });
      assert.deepEqual([windows.length, loads, said], [1, 0, []]);
      assert.equal(windows[0].offers.picked, "gguf");
      assert.equal(windows[0].plan.incompatible_reason, undefined);
      assert.equal((await windows[0].offers.planOf(FAST)).plan.incompatible_reason, REASON);
      assert.deepEqual(taken, [GGUF_FILE]);
      assert.equal(agreed.current, JSON.stringify([FILES]), "its own load does not ask again");
    }
  });

  test(`${page}: Cancel loads nothing`, async () => {
    const { windows, taken, loads } = await click(page, { answer: "cancel" });
    assert.deepEqual([windows.length, taken, loads], [1, [], 0]);
  });

  test(`${page}: a reload, a LoRA and a model without a build that runs keep their message`, async () => {
    for (const way of [{ reload: true }, { loras: [{ id: "a", weight: 1 }] }, { refuses: ["gguf", "full"] }]) {
      const thrown = await click(page, way);
      assert.deepEqual([thrown.windows.length, thrown.loads, thrown.said], [0, 1, []], `${JSON.stringify(way)}: the load says it`);
      const planned = await click(page, { ...way, inPlan: true });
      assert.deepEqual([planned.windows.length, planned.loads, planned.said], [0, 0, [REASON]], JSON.stringify(way));
    }
  });
}
