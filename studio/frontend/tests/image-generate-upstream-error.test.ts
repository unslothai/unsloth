// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { afterEach } from "node:test";

register("./helpers/settings-api-resolver.mjs", import.meta.url);

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

const { cancelDiffusionGeneration, generateDiffusionImage, GenerateResponseLostError } = await import(
  "../src/features/images/api.ts"
);

function respond(status: number, body: string, contentType: string) {
  globalThis.fetch = (async () =>
    new Response(body, { status, headers: { "content-type": contentType } })) as typeof fetch;
}

test("a JSON 502 from the app shows the upstream reason instead of waiting for a lost run", async () => {
  respond(
    502,
    JSON.stringify({ detail: "Image endpoint returned HTTP 401: invalid api key" }),
    "application/json",
  );
  await assert.rejects(generateDiffusionImage({ prompt: "a sloth" }), (err: unknown) => {
    assert.ok(!(err instanceof GenerateResponseLostError));
    assert.match((err as Error).message, /invalid api key/);
    return true;
  });
});

test("a proxy's HTML 502 is still a lost response", async () => {
  respond(502, "<html>Bad gateway</html>", "text/html");
  await assert.rejects(
    generateDiffusionImage({ prompt: "a sloth" }),
    (err: unknown) => err instanceof GenerateResponseLostError,
  );
});

test("Stop on a connection run targets the connection, a local Stop does not", async () => {
  const urls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    urls.push(String(input));
    return new Response(JSON.stringify({ cancelled: true }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  const { cancelConnectionImageGeneration } = await import(
    "../src/features/images/connection-cancel.ts"
  );
  await cancelConnectionImageGeneration();
  await cancelDiffusionGeneration();
  assert.deepEqual(urls, [
    "/api/inference/images/generate/cancel?target=connection",
    "/api/inference/images/generate/cancel",
  ]);
});

test("Stop on a connection run names the order of this page", async () => {
  const sent: (string | null)[] = [];
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    sent.push(new Headers(init?.headers).get("X-Unsloth-Run-Sequence"));
    return new Response(JSON.stringify({ cancelled: true, images: [] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  const { cancelConnectionImageGeneration } = await import(
    "../src/features/images/connection-cancel.ts"
  );
  await generateDiffusionImage({ prompt: "a sloth" }, { id: "tab-1", more: false });
  await cancelConnectionImageGeneration(undefined, "tab-1");
  await cancelConnectionImageGeneration();
  assert.deepEqual(sent, ["tab-1", "tab-1", null]);

  const { readSrc } = await import("./helpers/kit.ts");
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /connectionRun\.current = external \? \{ sequence: sequenceId \} : null;/);
  assert.match(page, /cancelConnectionImageGeneration\(abort\.signal, connectionRun\.current\.sequence\)/);
});

test("a connected pick retires a staged local pick and skips the hidden seed", async () => {
  const { readSrc } = await import("./helpers/kit.ts");
  const page = readSrc("features/images/images-page.tsx");
  const branch = page.slice(page.indexOf('if (meta.source === "external") {'));
  const body = branch.slice(0, branch.indexOf("pickExternal(id);"));
  assert.doesNotMatch(body, /downloadOnlyPick/);
  assert.match(body, /pickGuard\.cancel\(\);/);
  assert.match(body, /beginPick\(\);/);
  assert.match(page, /if \(seed\.trim\(\) && !cloud\) \{/);
});

test("any local load takes the page back from a connection", async () => {
  const { readSrc } = await import("./helpers/kit.ts");
  const page = readSrc("features/images/images-page.tsx");
  const load = page.slice(page.indexOf("const handleLoad = useCallback("));
  const head = load.slice(0, load.indexOf("if (pollTimer.current) clearTimeout(pollTimer.current);"));
  assert.match(head, /setExternalModelId\(null\);/);
});

test("the connection Stop stays out of the startup bundle's api module", async () => {
  const { readSrc } = await import("./helpers/kit.ts");
  assert.doesNotMatch(readSrc("features/images/api.ts"), /target=connection/);
  assert.match(readSrc("features/images/images-page.tsx"), /from "\.\/connection-cancel"/);
});

test("a connected pick hides ControlNet without clearing the local setup", async () => {
  const { readSrc } = await import("./helpers/kit.ts");
  const page = readSrc("features/images/images-page.tsx");
  const effect = page.slice(page.indexOf("setAvailableControlNets([]);") - 120);
  assert.match(effect.slice(0, 160), /if \(!controlnetSupported\) \{/);
  assert.match(page, /\}, \[controlnetSupported, status\?\.family\]\);/);
});

test("a local run names the model the page shows, so another window's model never draws it", async () => {
  const urls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    urls.push(String(input));
    return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
  }) as typeof fetch;
  const { enqueueDiffusionImage } = await import("../src/features/images/api.ts");
  const { generateVideo } = await import("../src/features/video/api.ts");
  const model = "unsloth/FLUX.2-klein-4B:a&b.gguf";
  await generateDiffusionImage({ prompt: "a sloth" }, undefined, model);
  await enqueueDiffusionImage({ prompt: "a sloth" }, model);
  await generateVideo({ prompt: "a sloth" }, model);
  await generateDiffusionImage({ prompt: "a sloth" }, undefined, null);
  const named = "?expect_model=unsloth%2FFLUX.2-klein-4B%3Aa%26b.gguf";
  assert.deepEqual(urls, [
    `/api/inference/images/generate${named}`,
    `/api/inference/images/queue${named}`,
    `/api/inference/video/generate${named}`,
    "/api/inference/images/generate",
  ]);
});
