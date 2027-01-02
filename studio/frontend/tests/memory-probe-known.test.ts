// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as GpuHooks from "../src/hooks/use-gpu-info.ts";
import type * as SystemHooks from "../src/hooks/use-system.ts";
import { normalizeDenseQuantSchemes } from "../src/lib/dense-quant-schemes.ts";
import { normalizeReportedOffloadFitTiers } from "../src/lib/offload-fit-tiers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

let snapshot: unknown = null;
const hooks = loadWithStubs<typeof GpuHooks>(
  new URL("../src/hooks/use-gpu-info.ts", import.meta.url),
  {
    react: {
      useState: (initial: unknown) => [
        typeof initial === "function" ? initial() : initial,
        () => {},
      ],
      useEffect: () => {},
      useMemo: (read: () => unknown) => read(),
    },
    "./use-system": { getCachedSystemInfo: () => snapshot },
    // Aliased, so passthrough cannot resolve it; use the real implementation, not a stub.
    "@/lib/media-offers": { mediaAnswerOfPc: (_raw: unknown, slowRows: unknown) => ({ offers: null, slowRows }), normalizeMediaOffers: () => null },
    "@/lib/dense-quant-schemes": { normalizeDenseQuantSchemes },
    "@/lib/offload-fit-tiers": { normalizeReportedOffloadFitTiers },
  },
  { relativePassthrough: true },
);

test("GPU and RAM probes distinguish zero from missing or invalid readings", () => {
  for (const backend of ["cuda", "vulkan"]) {
    for (const reading of [0, 8, undefined, null, -1, Number.NaN, Infinity]) {
      const gpu = {
        available: true,
        backend,
        devices: [
          {
            index: 0,
            index_kind: backend === "vulkan" ? "vulkan" : "physical",
            memory_total_gb: 24,
            vram_free_gb: reading,
          },
        ],
      };
      snapshot = {
        status: "ready",
        device_backend: "cuda",
        gpu,
        inference_gpu: gpu,
        memory: { total_gb: 32, available_gb: reading },
      };
      const known = reading === 0 || reading === 8;
      assert.equal(hooks.useGpuDevices()[0].memoryFreeKnown, known);
      assert.equal(hooks.useInferenceGpuInfo().systemRamAvailableKnown, known);
    }
  }
});

test("picker uses measured free bytes for discrete cards and preserves the current PCIe link", () => {
  snapshot = {
    status: "ready",
    device_backend: "cuda",
    gpu: {
      devices: [
        {
          index: 4,
          index_kind: "physical",
          vram_free_gb: 1.25,
          vram_free_bytes: 0,
          pcie_link_width: 8,
          pcie_link_gen: 4,
        },
      ],
    },
  };
  const [card] = hooks.useGpuDevices();
  assert.equal(card.memoryFreeGb, 0);
  assert.equal(card.memoryFreeKnown, true);
  assert.equal(card.pcieLinkWidth, 8);
  assert.equal(card.pcieLinkGen, 4);
});

test("the dense quant schemes are read off the route, and default to none", () => {
  const withSchemes = (schemes?: unknown) => {
    snapshot = {
      status: "ready",
      device_backend: "cuda",
      dense_quant_supported: true,
      ...(schemes === undefined ? {} : { dense_quant_schemes: schemes }),
      gpu: {
        available: true,
        backend: "cuda",
        devices: [{ index: 0, index_kind: "physical", memory_total_gb: 24 }],
      },
      memory: { total_gb: 32, available_gb: 16 },
    };
    return hooks.useGpuInfo();
  };
  assert.deepEqual(withSchemes(["fp8"]).denseQuantSchemes, ["fp8"]);
  assert.deepEqual(withSchemes(["INT8"]).denseQuantSchemes, ["int8"]);
  const older = withSchemes();
  assert.equal(older.denseQuantSupported, true);
  assert.deepEqual(older.denseQuantSchemes, []);
  assert.deepEqual(withSchemes([]).denseQuantSchemes, []);
});

test("resident refresh bypasses cached and in-flight pre-load memory", async () => {
  const requests: { url: string; resolve: (response: Response) => void }[] = [];
  const system = loadWithStubs<typeof SystemHooks>(
    new URL("../src/hooks/use-system.ts", import.meta.url),
    {
      react: {},
      "@/config/env": { refreshDeviceTypeAfterSystemInfo: () => {} },
      "@/features/auth": {
        authFetch: (url: string) =>
          new Promise<Response>((resolve) => {
            requests.push({ url, resolve });
          }),
      },
    },
    { relativePassthrough: true },
  );
  const initial = system.fetchSystemInfo();
  const refreshed = system.fetchSystemInfo({ refreshMemory: true });
  assert.equal(requests.length, 1);
  requests[0].resolve(Response.json({ memory: { available_gb: 20 } }));
  const idle = await initial;
  await Promise.resolve();
  assert.equal(requests[1].url, "/api/system?refresh_memory=true&probe_lora_precision=false");
  requests[1].resolve(
    Response.json({
      memory_refreshed: true,
      memory: { available_gb: 10 },
    }),
  );
  const resident = await refreshed;
  assert.equal(idle?.memory.available_gb, 20);
  assert.equal(resident?.memory.available_gb, 10);
  assert.equal(await system.fetchSystemInfo(), resident);
  const again = system.fetchSystemInfo({ refreshMemory: true });
  assert.equal(requests.length, 3);
  requests[2].resolve(new Response(null, { status: 503 }));
  assert.equal(await again, null);
});

test("a fast monitor poll does not join a pending fetch on the 10 s GPU cache", async () => {
  const requests: { url: string; resolve: (response: Response) => void }[] = [];
  const system = loadWithStubs<typeof SystemHooks>(
    new URL("../src/hooks/use-system.ts", import.meta.url),
    {
      react: {},
      "@/config/env": { refreshDeviceTypeAfterSystemInfo: () => {} },
      "@/features/auth": {
        authFetch: (url: string) =>
          new Promise<Response>((resolve) => {
            requests.push({ url, resolve });
          }),
      },
    },
    { relativePassthrough: true },
  );
  const settings = system.fetchSystemInfo({ force: true });
  const monitor = system.fetchSystemInfo({ force: true, gpuMaxAgeMs: 2000 });
  assert.equal(requests.length, 1);
  requests[0].resolve(Response.json({ memory: { available_gb: 20 } }));
  await settings;
  await Promise.resolve();
  assert.equal(requests[1].url, "/api/system?gpu_max_age=2&probe_lora_precision=false");
  // A pending fetch at least as fresh is shared.
  const sharer = system.fetchSystemInfo({ force: true, gpuMaxAgeMs: 5000 });
  assert.equal(requests.length, 2);
  requests[1].resolve(Response.json({ memory: { available_gb: 18 } }));
  assert.equal((await monitor)?.memory.available_gb, 18);
  assert.equal(await sharer, await monitor);
  // A fresh scalar snapshot still cannot substitute for a driver timeline.
  const plain = system.fetchSystemInfo({force:true, gpuMaxAgeMs:1000});
  const meter = system.fetchSystemInfo({powerHistory:true, gpuMaxAgeMs:1000});
  assert.equal(requests.length, 3);
  requests[2].resolve(Response.json({memory:{available_gb:18}}));
  await plain;
  await Promise.resolve();
  assert.equal(requests[3].url, "/api/system?gpu_power_history=true&gpu_max_age=1&probe_lora_precision=false");
  requests[3].resolve(Response.json({gpu_power_history:[[1200, 340]]}));
  assert.deepEqual((await meter)?.gpu_power_history, [[1200, 340]]);
});
