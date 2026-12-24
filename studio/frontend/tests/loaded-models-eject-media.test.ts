// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/loaded-models-eject-resolver.mjs", import.meta.url);

const stub = await import("./helpers/loaded-models-eject-stub.ts");
const auth = await import("./helpers/store-stubs/auth.ts");
const { ejectLoadedModel } = await import("../src/features/loaded-models/loaded-models-api.ts");
const { describeDiffusionStatus, describeVideoStatus, sameLoadedModels } =
  await import("../src/features/loaded-models/loaded-models-sources.ts");

for (const source of ["image", "video"] as const) {
  const path = source === "image" ? "images" : "video";
  function resident(id: string | null) {
    return { loaded: true, repo_id: "org/model", resident_load_id: id, load_id: "pending" };
  }
  function row(id: string | null) {
    const status = {
      ...resident(id), family: null, base_repo: null, device: null, dtype: null,
    };
    return source === "image"
      ? describeDiffusionStatus({ ...status, cpu_offload: false })[0]
      : describeVideoStatus({
          ...status,
          vae_tiling: false,
          speed_optims: [],
          has_audio: false,
          supports_cfg: false,
        })[0];
  }

  test(`${source} eject addresses the displayed resident even with a load pending`, async () => {
    stub.state.media = resident("first");
    const requests: string[] = [];
    auth.setAuthFetchHandler((url, init) => {
      requests.push(url);
      assert.equal(init?.method, "POST");
      assert.deepEqual(JSON.parse(String(init.body)), { expected_load_id: "first" });
      return Response.json({ unloaded: true, outcome: "unloaded", loaded: false });
    });
    assert.deepEqual(await ejectLoadedModel(row("first")), { status: "ejected" });
    assert.deepEqual(requests, [`/api/inference/${path}/unload`]);
  });

  test(`${source} refresh notices a reload of the same repository and retires the old row`, async () => {
    stub.state.media = resident("second");
    assert.equal(sameLoadedModels([row("first")], [row("second")]), false);
    auth.setAuthFetchHandler(() => assert.fail("must not unload a replacement"));
    assert.deepEqual(await ejectLoadedModel(row("first")), { status: "replaced", resident: "org/model" });
  });

  test(`${source} a superseded unload reports the replacement without retrying`, async () => {
    for (const outcome of ["superseded", "cancelled"]) {
      for (const [current, expected] of [
        [{ loaded: true, repo_id: "org/other", resident_load_id: "second" }, { status: "replaced", resident: "org/other" }],
        [{ loaded: false }, { status: "alreadyFree" }],
      ] as const) {
        stub.state.media = resident("first");
        let calls = 0;
        auth.setAuthFetchHandler(() => {
          calls++;
          stub.state.media = current;
          return Response.json({ unloaded: false, outcome });
        });
        assert.deepEqual(await ejectLoadedModel(row("first")), expected);
        assert.equal(calls, 1);
      }
    }
  });

  test(`${source} an unload answer without an outcome is never reported as ejected`, async () => {
    stub.state.media = resident("first");
    auth.setAuthFetchHandler(() => Response.json({ loaded: false }));
    assert.deepEqual(await ejectLoadedModel(row("first")), { status: "unverified" });
  });

  test(`${source} eject never guesses a missing load identity`, async () => {
    auth.setAuthFetchHandler(() => assert.fail("must not issue an unguarded unload"));
    for (const [displayed, current] of [[null, "second"], ["first", null]] as const) {
      stub.state.media = resident(current);
      await assert.rejects(ejectLoadedModel(row(displayed)), /load ID/);
    }
  });
}
