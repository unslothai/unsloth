// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const STORE = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
type Runtime = typeof import(
  "../src/features/chat/stores/chat-runtime-store.ts",
);

test("a read sent before a saved pick cannot revert it; a remote read still can", async () => {
  const { settingsHttp } = await import(
    "./helpers/store-stubs/settings-http.ts"
  );
  const { useChatRuntimeStore } = (await import(
    `${STORE}?scenario=compact-sync`
  )) as Runtime;
  const state = () => useChatRuntimeStore.getState();
  state().setActiveThreadId("t1");
  state().applyThreadScopedSettings("t1", { autoCompactPercent: 50 });
  const before = settingsHttp.gets;
  state().setChatAutoCompactPercent(70);
  await new Promise((resolve) => setTimeout(resolve, 50));
  const sent = settingsHttp.gets - before;
  assert.equal(sent, 1, "the pick was saved");

  state().applyThreadScopedSettings("t1", { autoCompactPercent: 50 });
  assert.equal(
    state().chatAutoCompactPercent,
    70,
    "a stale snapshot keeps the saved pick",
  );
  state().applyThreadScopedSettings("t1", { autoCompactPercent: 70 });
  state().applyThreadScopedSettings(
    "t1",
    { autoCompactPercent: 40 },
    { fromRemote: true },
  );
  assert.equal(
    state().chatAutoCompactPercent,
    40,
    "another tab's later pick lands",
  );
  assert.equal(settingsHttp.gets - before, sent, "nothing re-sent");
});
