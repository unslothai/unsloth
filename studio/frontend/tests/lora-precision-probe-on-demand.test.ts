// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as SystemHooks from "../src/hooks/use-system.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { readSrc } from "./helpers/kit.ts";

const VERDICT = { fp8_lora: { supported: false, reason: "sm80 lacks fp8" } };

/** A backend whose probe starts on the first request that allows it and answers `pendingReads` reads later. */
function harness(pendingReads = 1) {
  const urls: string[] = [];
  let probes = 0;
  let left = pendingReads;
  const system = loadWithStubs<typeof SystemHooks>(
    new URL("../src/hooks/use-system.ts", import.meta.url),
    {
      react: {},
      "@/config/env": { refreshDeviceTypeAfterSystemInfo: () => {} },
      "@/features/auth": {
        authFetch: async (url: string) => {
          urls.push(url);
          const asked = !url.includes("probe_lora_precision=false");
          if (probes === 0 && asked) probes = 1;
          else if (probes > 0) left -= 1;
          return Response.json({
            lora_precision_support: probes > 0 && left <= 0 ? VERDICT : null,
          });
        },
      },
    },
    { relativePassthrough: true },
  );
  return { system, urls, probes: () => probes };
}

test("no read outside the Train page starts the LoRA precision probe", async () => {
  const { system, urls, probes } = harness();
  await system.fetchSystemInfo();
  await system.fetchSystemInfo({ force: true });
  await system.fetchSystemInfo({ refreshMemory: true });
  await system.fetchSystemInfo({ probeMedia: true });
  await system.fetchSystemInfo({ force: true, gpuMaxAgeMs: 2000 });
  assert.equal(urls.length, 5);
  assert.equal(probes(), 0);
});

test("the Train page asks past a cached unknown verdict, then reads the cache once Core has answered", async () => {
  const { system, urls, probes } = harness();
  await system.fetchSystemInfo();
  assert.equal(
    (await system.fetchSystemInfo({ probeLoraPrecision: true }))?.lora_precision_support,
    null,
  );
  assert.equal(probes(), 1);
  const answered = await system.fetchSystemInfo({ force: true, probeLoraPrecision: true });
  assert.deepEqual(answered?.lora_precision_support, VERDICT);
  assert.equal(urls.length, 3);
  await system.fetchSystemInfo({ probeLoraPrecision: true });
  assert.equal(urls.length, 3);
});

test("a Train page read does not settle for an ordinary read already in flight", async () => {
  const { system, urls, probes } = harness();
  const ordinary = system.fetchSystemInfo();
  const train = system.fetchSystemInfo({ probeLoraPrecision: true });
  const alsoTrain = system.fetchSystemInfo({ probeLoraPrecision: true });
  await Promise.all([ordinary, train, alsoTrain]);
  assert.equal(probes(), 1);
  assert.equal(urls[0], "/api/system?probe_lora_precision=false");
  assert.equal(urls[1], "/api/system");
});

test("a host with nothing to gate, or an older backend, is asked once", async () => {
  for (const body of [{ lora_precision_support: {} }, {}]) {
    let reads = 0;
    const system = loadWithStubs<typeof SystemHooks>(
      new URL("../src/hooks/use-system.ts", import.meta.url),
      {
        react: {},
        "@/config/env": { refreshDeviceTypeAfterSystemInfo: () => {} },
        "@/features/auth": { authFetch: async () => (reads++, Response.json(body)) },
      },
      { relativePassthrough: true },
    );
    await system.fetchSystemInfo();
    await system.fetchSystemInfo({ probeLoraPrecision: true });
    assert.equal(reads, 1);
  }
});

test("only the Train page asks, on entry and while Memory waits for the verdict", () => {
  assert.match(
    readSrc("features/studio/wizard/training-wizard.tsx"),
    /useEffect\(\(\) => \{\s*void fetchSystemInfo\(\{ probeLoraPrecision: true \}\);\s*\}, \[\]\);/,
  );
  assert.match(
    readSrc("features/studio/sections/training-memory-params.tsx"),
    /useSystemInfo\(\{\s*pollMs: precisionPending \? 5000 : undefined,\s*probeLoraPrecision: true,\s*\}\)/,
  );
  assert.match(readSrc("features/onboarding/use-device-summary.ts"), /authFetch\(systemUrl\(false\)\)/);
});
