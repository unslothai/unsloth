// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// #23301: ejecting a stale Loaded Models row must not unload a replacement
// model loaded by another client in the round trip. The eject names the exact
// load the status showed (expected_load_id, checked by the server under its
// admission lock in #23305); a swapped resident answers superseded and keeps
// generating. The row's displayed load id is carried by
// describeDiffusionStatus/describeVideoStatus and forwarded verbatim.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/loaded-models-eject-resolver.mjs", import.meta.url);

const stub = await import("./helpers/loaded-models-eject-stub.ts");
const auth = await import("./helpers/store-stubs/auth.ts");
const { ejectLoadedModel } = await import(
  "../src/features/loaded-models/loaded-models-api.ts"
);
const { describeDiffusionStatus, describeVideoStatus } =
  await import("../src/features/loaded-models/loaded-models-sources.ts");

function mediaStatus(source: "image" | "video", overrides: Record<string, unknown> = {}) {
  const base = {
    loaded: true,
    repo_id: "model-a",
    resident_load_id: "load-a",
    load_id: "load-a",
    ...overrides,
  };
  return source === "image"
    ? describeDiffusionStatus({ ...base, cpu_offload: false } as never)[0]
    : describeVideoStatus({
        ...base,
        vae_tiling: false,
        speed_optims: [],
        has_audio: false,
        supports_cfg: false,
      } as never)[0];
}

for (const source of ["image", "video"] as const) {
  const path = source === "image" ? "images" : "video";

  test(`${source} eject names the load the row displayed, exactly once`, async () => {
    stub.state.media = { loaded: true, repo_id: "model-a", resident_load_id: "load-a" };
    const bodies: unknown[] = [];
    auth.setAuthFetchHandler((url, init) => {
      assert.equal(url, `/api/inference/${path}/unload`);
      bodies.push(JSON.parse(String(init?.body)));
      return Response.json({ unloaded: true, outcome: "unloaded", loaded: false });
    });
    assert.deepEqual(await ejectLoadedModel(mediaStatus(source)), { status: "ejected" });
    assert.deepEqual(bodies, [{ expected_load_id: "load-a" }]);
  });

  test(`${source} a same-repo reload before the status read is not unloaded (#23301)`, async () => {
    // The row displayed load-a; the same repo was reloaded (load-b) before
    // eject re-read status. The pre-read already names load-b, so nothing is
    // sent and the replacement keeps generating.
    stub.state.media = { loaded: true, repo_id: "model-a", resident_load_id: "load-b" };
    auth.setAuthFetchHandler(() => assert.fail("must not unload a replacement"));
    assert.deepEqual(await ejectLoadedModel(mediaStatus(source)), {
      status: "replaced",
      resident: "model-a",
    });
  });

  test(`${source} a replacement in the round trip answers superseded, no retry`, async () => {
    stub.state.media = { loaded: true, repo_id: "model-a", resident_load_id: "load-a" };
    let calls = 0;
    auth.setAuthFetchHandler(() => {
      calls++;
      stub.state.media = { loaded: true, repo_id: "model-b", resident_load_id: "load-b" };
      return Response.json({ unloaded: false, outcome: "superseded" });
    });
    assert.deepEqual(await ejectLoadedModel(mediaStatus(source)), {
      status: "replaced",
      resident: "model-b",
    });
    assert.equal(calls, 1);
  });
}
