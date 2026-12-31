// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The refusal header is shared with the memory refusal, so its value decides.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { register } from "node:module";
import test, { afterEach } from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

const refusal = await import("../src/lib/multi-model-refusal.ts");
const { isMultiModelRefusal, refusalHeadersOf } = refusal;
const { loadDiffusionModel } = await import("../src/features/images/api.ts");
const { loadVideoModel } = await import("../src/features/video/api.ts");
const DETAIL = "Another model holds the GPU and this load would unload it.";
const REFUSED = { "x-unsloth-refusal": "multi-model-always" };
const refused = (err: unknown) =>
  isMultiModelRefusal(null, refusalHeadersOf(err), (err as Error).message);

const LOADS = [
  ["Images", () => loadDiffusionModel({ model_path: "FLUX.2-klein" })],
  ["Video", () => loadVideoModel({ model_path: "LTX-2" })],
] as const;

for (const [page, load] of LOADS) {
  test(`a ${page} load POST keeps the refusal header, and a plain failure reads as before`, async () => {
    const cases: [number, Record<string, string>, string, boolean][] = [
      [409, { ...REFUSED, "retry-after": "5" }, DETAIL, true],
      [500, {}, "CUDA out of memory", false],
    ];
    for (const [status, headers, detail, want] of cases) {
      const body = JSON.stringify({ detail });
      globalThis.fetch = (async () =>
        new Response(body, { status, headers })) as typeof fetch;
      await assert.rejects(load(), (err: unknown) => {
        assert.ok(err instanceof refusal.LoadRequestError);
        assert.deepEqual(
          [err.message, err.status, err.headers["retry-after"]],
          [detail, status, headers["retry-after"]],
        );
        return refused(err) === want;
      });
    }
  });
}

test("the matcher: header value first, then the backend's wording", () => {
  type Bag = Parameters<typeof isMultiModelRefusal>[1];
  type Row = [number | null, Bag, string, boolean];
  const memory = new Headers({ "X-Unsloth-Refusal": "memory-estimate" });
  const cases: Row[] = [
    [200, REFUSED, "x", true], // a padded body's dict, under a 200
    [null, { "X-Unsloth-Refusal": " Multi-Model-Always " }, "", true],
    ...refusal.MULTI_MODEL_REFUSAL_MARKERS.map(
      (m): Row => [null, undefined, m, true],
    ),
    [409, memory, "is set to Always", false],
    [409, undefined, DETAIL, false],
    [409, {}, "", false],
  ];
  for (const [status, headers, message, want] of cases) {
    assert.equal(
      isMultiModelRefusal(status, headers, message),
      want,
      `${JSON.stringify(headers)} ${message}`,
    );
  }
  assert.equal(
    refused(Object.assign(new Error("Refused."), { headers: REFUSED })),
    true,
  );
  assert.equal(refusalHeadersOf(new Error("x")), undefined);
});

test("a chat load refused inside a padded body is recognised by its wording", async () => {
  const detail = "Keep multiple models loaded is set to Always.";
  const body = JSON.stringify({
    _deferred_error: { status_code: 409, detail, headers: REFUSED },
  });
  const server = createServer((req, res) => {
    req.resume();
    req.on("end", () =>
      res.writeHead(200, { "Content-Type": "application/json" }).end(body),
    );
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as { port: number };
  const used: Record<string, unknown> = {
    "@/features/auth": {
      authFetch: (path: string, init?: RequestInit) =>
        originalFetch(`http://127.0.0.1:${port}${path}`, init),
    },
    "./padded-response": await import(
      "../src/features/chat/api/padded-response.ts"
    ),
    "../utils/chat-edited-sampling-keys": { copyChatEditedSamplingKeys: () => {} },
    "@/lib/download-folder": { requestPlan: () => assert.fail("no plan here") },
    "@/lib/format-fastapi-error": await import(
      "../src/lib/format-fastapi-error.ts"
    ),
    "@/features/hf-auth": {
      prepareHfTokenForUse: async () => ({ proceed: true }),
    },
    "@/lib/model-lifecycle-events": {
      withModelLoadNotice: (_r: string, _m: string, run: () => unknown) =>
        run(),
    },
  };
  const stubs = new Proxy(used, {
    has: () => true,
    get: (t, k: string) =>
      t[k] ?? new Proxy({}, { get: () => () => undefined }),
  });
  const chat = loadWithStubs<{ loadModel: (p: object) => Promise<unknown> }>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    stubs,
  );
  try {
    await assert.rejects(
      chat.loadModel({ model_path: "unsloth/Qwen3-0.6B-GGUF" }),
      (err: unknown) => {
        assert.equal((err as Error).message, detail);
        // chat-api drops the padded headers; the wording still matches.
        return refused(err);
      },
    );
  } finally {
    server.close();
  }
});

test("Images, Video and chat raise the refusal under its title, with the owner's settings link", () => {
  const media = [
    "if (isMultiModelRefusal(null, refusalHeadersOf(failure), text)) {",
    "description: text || fallback,\n      action: modelMemorySettingsAction(),",
    'reportLoadFailure(err, "Failed to start load");',
  ];
  const pins: [string, string[]][] = [
    ["features/images/images-page.tsx", media],
    ["features/video/video-page.tsx", media],
    [
      "features/chat/hooks/use-chat-model-runtime.ts",
      [
        "isMultiModelRefusal(null, refusalHeadersOf(err), message);",
        "const title = refusal ? MULTI_MODEL_REFUSAL_TITLE : summary;",
      ],
    ],
  ];
  for (const [path, required] of pins) {
    const source = readSrc(path);
    for (const pin of required)
      assert.ok(source.includes(pin), `${path} missing: ${pin}`);
  }
  // Actions ahead of the engine settings (#19166) do not change what a refusal shows.
  assert.match(
    readSrc("features/chat/hooks/use-chat-model-runtime.ts"),
    /const action = refusal\s*\?\s*modelMemorySettingsAction\(\)\s*:\s*\((?:[\w.]+ \?\? )*engineSettingsAction\(message\) \?\? logsAction\);/,
  );
});

test("the wording matched here is the backend's", (t) => {
  const arbiter = new URL(
    "../../backend/core/inference/gpu_arbiter.py",
    import.meta.url,
  );
  const source = existsSync(arbiter) ? readFileSync(arbiter, "utf8") : "";
  if (!source.includes("MULTI_MODEL_REFUSAL_MARKERS ="))
    return t.skip("the backend exports no refusal markers yet");
  for (const marker of refusal.MULTI_MODEL_REFUSAL_MARKERS)
    assert.ok(source.includes(marker), marker);
});

test("the NVFP4 refusal's settings button keys on the backend's wording", () => {
  const backend = readFileSync(
    new URL("../../backend/routes/inference.py", import.meta.url),
    "utf8",
  );
  const action = readSrc("features/settings/lib/model-memory-action.ts");
  const marker = /ENGINE_SETTINGS_MARKER = "([^"]+)"/.exec(action)?.[1];
  assert.ok(marker);
  const engineMessage = /_GPU_QUANT_ENGINE_MESSAGE = \(([\s\S]*?)\n\)/.exec(backend)?.[1] ?? "";
  const text = [...engineMessage.matchAll(/"([^"]*)"/g)].map((m) => m[1]).join("");
  assert.ok(text.includes(marker), text);
  assert.match(action, /openDialog\("resources", \{ scrollTarget: "resources-engines" \}\)/);
});

test("only the answer to a cancelled load counts as this page's own cancel", () => {
  const { isLoadCancelled, LoadRequestError } = refusal;
  const answer = (message: string, status = 409) =>
    isLoadCancelled(new LoadRequestError(message, status, {}));
  assert.ok(answer("Diffusion load was cancelled."));
  assert.ok(answer("Video load was cancelled."));
  assert.ok(!answer("Diffusion load was cancelled.", 500));
  assert.ok(!answer(DETAIL));
  assert.ok(!isLoadCancelled(new Error("Diffusion load was cancelled.")));
  for (const page of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    assert.match(
      readSrc(page),
      /const cancelledHere = startSeq !== cancelSeq\.current && isLoadCancelled\(err\);\s*if \(!cancelledHere && !offerLoadAnywayFor\(err\)\)/,
    );
  }
});
