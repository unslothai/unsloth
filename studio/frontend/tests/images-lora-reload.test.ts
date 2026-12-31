// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  LORA_RELOAD_REFUSAL,
  bakesLorasAtLoad,
  isLoraEngineRefusal,
  isLoraReloadRefusal,
  loraReloadReason,
  lorasMayFit,
  LORA_MAY_FIT_NOTE,
  waitingLorasNote,
} from "../src/features/images/lib/lora-reload.ts";
import { RELOAD_AND_GENERATE_LABEL, generateGate } from "../src/features/images/lib/generate-gate.ts";
import { readSrc, readText } from "./helpers/kit.ts";

const int8 = (baked: Array<{ id: string; weight: number }> = []) => ({
  loaded: true,
  family: "moss-image",
  transformer_quant: "int8",
  supports_lora: true,
  baked_lora_specs: baked,
});

test("a LoRA on an INT8 build that baked none needs a reload", () => {
  const reason = loraReloadReason(int8(), [{ id: "tarot", weight: 1 }]);
  assert.match(reason ?? "", /INT8 build takes LoRAs only when it loads/);
  assert.match(reason ?? "", /Generate reloads the model/);
  assert.match(loraReloadReason({ ...int8(), transformer_quant: "fp8" }, [{ id: "a", weight: 1 }]) ?? "", /FP8/);
});

test("the baked set, a subset of it, new weights or no LoRA run without a reload", () => {
  const baked = int8([
    { id: "tarot", weight: 1 },
    { id: "ink", weight: 0.5 },
  ]);
  assert.equal(loraReloadReason(baked, [{ id: "tarot", weight: 1 }, { id: "ink", weight: 0.5 }]), null);
  assert.equal(loraReloadReason(baked, [{ id: "tarot", weight: 0.3 }]), null);
  assert.equal(loraReloadReason(baked, []), null);
  assert.equal(loraReloadReason(baked, [{ id: "tarot", weight: 0 }, { id: "  ", weight: 1 }]), null);
  assert.notEqual(loraReloadReason(baked, [{ id: "tarot", weight: 1 }, { id: "other", weight: 1 }]), null);
  assert.notEqual(loraReloadReason(int8([{ id: "tarot", weight: 1 }]), [{ id: "tarot", weight: 1 }, { id: "tarot", weight: 1 }]), null);
});

test("an NVFP4 build bakes LoRAs at load like INT8 / FP8", () => {
  const nvfp4 = { ...int8(), transformer_quant: "nvfp4" };
  assert.equal(bakesLorasAtLoad(nvfp4), true);
  assert.match(loraReloadReason(nvfp4, [{ id: "tarot", weight: 1 }]) ?? "", /NVFP4 build takes LoRAs only when it loads/);
  const baked = { ...nvfp4, baked_lora_specs: [{ id: "tarot", weight: 1 }] };
  assert.equal(loraReloadReason(baked, [{ id: "tarot", weight: 0.4 }]), null);
  assert.equal(loraReloadReason({ ...int8(), transformer_quant: "mxfp8", supports_lora: false }, [{ id: "a", weight: 1 }]), null);
});

test("every scheme the backend bakes LoRAs into reloads here", () => {
  const backend = readFileSync(new URL("../../backend/core/inference/diffusion_lora.py", import.meta.url), "utf8");
  const tuple = /_DIFFUSERS_LORA_BAKED_QUANT = \(([^)]*)\)/.exec(backend);
  assert.ok(tuple, "_DIFFUSERS_LORA_BAKED_QUANT not found");
  const schemes = [...tuple[1].matchAll(/"([a-z0-9_]+)"/g)].map((m) => m[1]);
  assert.ok(schemes.includes("nvfp4"), schemes.join(","));
  for (const quant of schemes) {
    assert.equal(bakesLorasAtLoad({ ...int8(), transformer_quant: quant }), true, quant);
  }
});

test("dense and GGUF builds apply LoRAs per request", () => {
  for (const quant of [null, "", "none", "nf4"]) {
    const s = { ...int8(), transformer_quant: quant };
    assert.equal(bakesLorasAtLoad(s), false, String(quant));
    assert.equal(loraReloadReason(s, [{ id: "tarot", weight: 1 }]), null);
  }
  assert.equal(loraReloadReason({ ...int8(), supports_lora: false }, [{ id: "a", weight: 1 }]), null);
  assert.equal(loraReloadReason({ ...int8(), loaded: false }, [{ id: "a", weight: 1 }]), null);
});

test("MiniMax-H3-Image fixes the selection and weights at every precision", () => {
  const h3 = { loaded: true, family: "minimax-h3-image", transformer_quant: null, supports_lora: true, baked_lora_specs: [{ id: "a", weight: 1 }] };
  assert.equal(loraReloadReason(h3, [{ id: "a", weight: 1 }]), null);
  assert.notEqual(loraReloadReason(h3, [{ id: "a", weight: 0.5 }]), null);
  assert.notEqual(loraReloadReason(h3, []), null);
});

test("the refusal header matches the backend constant", () => {
  assert.equal(isLoraReloadRefusal(400, "lora-reload"), true);
  assert.equal(isLoraReloadRefusal(400, "memory-estimate"), false);
  assert.equal(isLoraReloadRefusal(409, "lora-reload"), false);
  const backend = readText("../../backend/core/inference/diffusion_lora.py");
  assert.match(backend, new RegExp(`LORA_RELOAD_REFUSAL = "${LORA_RELOAD_REFUSAL}"`));
});

test("Generate offers the reload rather than a refused run", () => {
  const gate = generateGate({
    busy: null,
    presetsHydrated: true,
    loaded: true,
    canRecallModel: true,
    external: false,
    switching: false,
    loraReload: loraReloadReason(int8(), [{ id: "tarot", weight: 1 }]),
    queueWaiting: true,
    canQueue: true,
  });
  assert.equal(gate.disabled, false);
  assert.equal(gate.action, "reload");
  assert.equal(gate.label, RELOAD_AND_GENERATE_LABEL);
  assert.match(gate.notice ?? "", /takes LoRAs only when it loads/);
});

test("another LoRA is tried in the place of the loaded one, and more of them than it holds reload", () => {
  const held = { ...int8([{ id: "tarot", weight: 1 }]), lora_slots: 1 };
  assert.equal(lorasMayFit(held, [{ id: "ink", weight: 1 }]), true);
  assert.equal(lorasMayFit(held, [{ id: "tarot", weight: 0.4 }]), false);
  assert.equal(lorasMayFit(held, []), false);
  assert.equal(lorasMayFit(held, [{ id: "tarot", weight: 1 }, { id: "ink", weight: 1 }]), false);
  assert.equal(lorasMayFit({ ...held, lora_slots: 0 }, [{ id: "ink", weight: 1 }]), false);
  assert.equal(lorasMayFit(int8([{ id: "tarot", weight: 1 }]), [{ id: "ink", weight: 1 }]), false);
  const gate = generateGate({
    busy: null, presetsHydrated: true, loaded: true, canRecallModel: true, external: false, switching: false,
    loraReload: null, loraNote: LORA_MAY_FIT_NOTE, queueWaiting: false, canQueue: true,
  });
  assert.deepEqual([gate.action, gate.label, gate.notice], ["generate", "Generate", LORA_MAY_FIT_NOTE]);
});

test("a tried LoRA that does not fit reloads and generates by itself", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const tryLoras = loraCapable && !queueWaiting && lorasMayFit\(status, loras\);/);
  assert.match(page, /err instanceof LoraReloadRefusalError && !compare && !vary\) \{\s*setLoraRefusal\(\{ message: msg, form \}\);/);
  assert.match(page, /if \(tryLoras\) reloadWithLoras\(true, [^;]*\);\s*else offerLoraReload\(loraRefusal\.message\);/);
  // A queued run cannot reload the model.
  const queue = page.slice(page.indexOf("const handleQueue = useCallback("));
  assert.match(queue.slice(0, queue.indexOf("handleGenerate(true)")), /if \(tryLoras\) \{\s*offerLoraReload\(/);
  const models = readText("../../backend/models/inference.py");
  const start = models.indexOf("class DiffusionStatusResponse(BaseModel):");
  assert.match(models.slice(start, models.indexOf("\nclass ", start + 1)), /\n    lora_slots: int = Field\(/);
});

test("the Images page routes Generate, Queue, Compare and refusals through the reload", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /if \(status\?\.loaded && [^{]*loraReload\) \{\s*reloadWithLoras\(true, submitted\);/);
  // The Reapply load keeps the selection even for a resident model another client loaded.
  assert.match(page, /currentLoadAdvanced\(l\.repoId, true, keepLoras, l\)/);
  assert.match(page, /if \(!reapplyLoad\(true\)\)/);
  assert.match(page, /if \(!external && loraReload\) \{\s*toast\.error\(LORA_RELOAD_TITLE/);
  assert.match(page, /err instanceof LoraReloadRefusalError/);
  const api = readSrc("features/images/api.ts");
  assert.match(api, /isLoraReloadRefusal\(response\.status, response\.headers\.get\(MEMORY_REFUSAL_HEADER\)\)/);
});

test("Reload and generate survives a staged engine reload and binds to the load when it starts", () => {
  const page = readSrc("features/images/images-page.tsx");
  // Planning and companion downloads bump no load sequence, so the request waits as "next".
  const reload = page.slice(page.indexOf("const reloadWithLoras = useCallback("));
  assert.match(reload.slice(0, reload.indexOf("reapplyLoad(true)")), /load: "next"/);
  assert.match(page, /pending\.load !== "next" && pending\.load !== loadSeq\.current/);
  assert.match(
    page,
    /const startLoad = \+\+loadSeq\.current;\n\s*if \(pendingRecalledGeneration\.current\?\.load === "next"\) pendingRecalledGeneration\.current\.load = startLoad;/,
  );
  const reapply = page.slice(page.indexOf("const reapplyLoad = useCallback("));
  assert.match(reapply.slice(0, reapply.indexOf("const handleReapply")), /!started && pendingRecalledGeneration\.current\?\.load === "next"/);
});

test("a status without the baked set never asks for a reload, and the backend reports that set", () => {
  // Reading an absent baked set as empty made every Generate a reload.
  const { baked_lora_specs: _omitted, ...noSpecs } = int8([{ id: "tarot", weight: 1 }]);
  assert.equal(loraReloadReason(noSpecs, [{ id: "tarot", weight: 1 }]), null);
  assert.equal(loraReloadReason({ ...noSpecs, baked_lora_specs: null }, [{ id: "tarot", weight: 1 }]), null);
  // DiffusionStatusResponse must declare the field, or pydantic drops it.
  const models = readText("../../backend/models/inference.py");
  const start = models.indexOf("class DiffusionStatusResponse(BaseModel):");
  const end = models.indexOf("\nclass ", start + 1);
  assert.ok(start >= 0 && end > start);
  assert.match(models.slice(start, end), /\n    baked_lora_specs: list\[dict\] = Field\(/);
});

test("a tensor-parallel load that carries LoRAs on its shards runs a new selection without a reload", () => {
  // The backend skips the bake on such a load; a reload would bake and drop tensor parallelism.
  const tp = { ...int8(), tp_lora: true };
  assert.equal(bakesLorasAtLoad(tp), false);
  assert.equal(loraReloadReason(tp, [{ id: "tarot", weight: 1 }]), null);
  assert.equal(bakesLorasAtLoad({ ...int8(), tp_lora: false }), true);
});

test("a load refused because its engine takes no LoRA is recognised by the backend's own wording", () => {
  const backend = readText("../../backend/core/inference/diffusion_lora.py");
  const wording = backend.match(/"(The native sd\.cpp engine cannot apply LoRAs to )\{name\}\."/)?.[1];
  assert.ok(wording);
  assert.equal(isLoraEngineRefusal(`${wording}qwen-image.`), true);
  assert.equal(isLoraEngineRefusal("a/b is a DoRA adapter, which the native sd.cpp engine cannot apply to moss-image."), false);
});

test("without a loaded model the page names the kept LoRAs and can drop them", () => {
  assert.equal(waitingLorasNote([]), null);
  assert.equal(waitingLorasNote([{ id: " ", weight: 1 }, { id: "tarot", weight: 0 }]), null);
  assert.equal(waitingLorasNote([{ id: "a/b:folder/style.safetensors", weight: 1 }]), "LoRA still selected: style.safetensors");
  assert.equal(waitingLorasNote([{ id: "a/tarot", weight: 1 }, { id: "ink", weight: 0.5 }]), "LoRAs still selected: tarot, ink");
  assert.match(readSrc("features/images/images-page.tsx"), /\{loraWaitNote && \([\s\S]{0,500}onClick=\{\(\) => setLoras\(\[\]\)\}/);
});
