// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ServerModels,
  mayManageServerModels,
  serverModelGroups,
  withLeaving,
} from "../src/features/chat/server-models.ts";

const owner = { enabled: true, isOwner: true };

test("only the owner's enabled local connections are asked for their models", () => {
  for (const providerType of ["ollama", "llama_cpp", "custom"]) {
    assert.equal(mayManageServerModels({ providerType }, owner), true);
  }
  assert.equal(mayManageServerModels({ providerType: "openai" }, owner), false);
  assert.equal(
    mayManageServerModels(
      { providerType: "lmstudio", backendProviderType: "custom" },
      owner,
    ),
    true,
  );
  const ollama = { providerType: "ollama" };
  assert.equal(
    mayManageServerModels(ollama, { ...owner, enabled: false }),
    false,
  );
  assert.equal(
    mayManageServerModels(ollama, { ...owner, isOwner: false }),
    false,
  );
  assert.equal(
    mayManageServerModels({ ...ollama, sharedByOwner: true }, owner),
    false,
  );
});

test("loaded models get Unload, the rest a Load menu where the server has a call for it", () => {
  const data: ServerModels = {
    server: "llama_server",
    can_load: true,
    models: [
      { id: "a", state: "loaded" },
      { id: "b", state: "loading" },
      { id: "c", state: "unloaded" },
      { id: "d", state: "failed" },
    ],
  };
  const ids = (rows: { id: string }[]) => rows.map(({ id }) => id).join("");
  const groups = serverModelGroups(data);
  assert.equal(ids(groups.resident), "ab");
  assert.equal(ids(groups.loadable), "cd");
  assert.equal(groups.moving, true);
  assert.equal(
    serverModelGroups({ ...data, can_load: false }).loadable.length,
    0,
  );
  const other = serverModelGroups({
    server: null,
    can_load: false,
    models: [],
  });
  assert.deepEqual(other, { resident: [], loadable: [], moving: false });
  assert.deepEqual(serverModelGroups(null), other);
});

test("a model that finishes its reply first stays on its way out", () => {
  const data: ServerModels = {
    server: "ollama",
    can_load: true,
    models: [
      { id: "a", state: "loaded" },
      { id: "b", state: "loaded" },
    ],
  };
  const groups = serverModelGroups(withLeaving(data, "a"));
  assert.deepEqual(
    groups.resident.map(({ state }) => state),
    ["unloading", "loaded"],
  );
  assert.equal(groups.moving, true);
  assert.equal(withLeaving(data, null), data);
  const gone = { ...data, models: [{ id: "a", state: "unloaded" as const }] };
  assert.equal(serverModelGroups(withLeaving(gone, "a")).moving, false);
});
