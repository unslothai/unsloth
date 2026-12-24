// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  PROVIDER_ICONS_STORAGE_KEY,
  appIconKey,
  isStoredIcon,
  useProviderIconsStore,
} from "../src/features/chat/stores/provider-icons-store.ts";
import { readSrc } from "./helpers/kit.ts";

test("a connection icon is a PNG data URL, set and cleared by connection id", () => {
  const png = "data:image/png;base64,iVBORw0KGgo=";
  assert.ok(isStoredIcon(png));
  assert.ok(!isStoredIcon("data:image/svg+xml,<svg onload=alert(1)>"));
  assert.ok(!isStoredIcon("https://example.com/logo.png"));
  const { setIcon } = useProviderIconsStore.getState();
  setIcon("conn-1", png);
  setIcon("conn-2", "https://example.com/logo.png");
  assert.deepEqual(useProviderIconsStore.getState().icons, { "conn-1": png });
  setIcon("conn-1", null);
  assert.deepEqual(useProviderIconsStore.getState().icons, {});
});

test("a rounded shape is kept per connection, and forgetting a connection drops icon and shape", () => {
  const store = useProviderIconsStore.getState();
  store.setIcon("conn-3", "data:image/png;base64,iVBORw0KGgo=");
  store.setShape("conn-3", "rounded");
  assert.deepEqual(useProviderIconsStore.getState().shapes, {
    "conn-3": "rounded",
  });
  store.setShape("conn-3", "circle");
  assert.deepEqual(useProviderIconsStore.getState().shapes, {});
  store.setShape("conn-3", "none");
  assert.deepEqual(useProviderIconsStore.getState().shapes, {
    "conn-3": "none",
  });
  store.forget("conn-3");
  assert.deepEqual(useProviderIconsStore.getState().icons, {});
  assert.deepEqual(useProviderIconsStore.getState().shapes, {});
});

test("Reset all local preferences clears connection icons", () => {
  assert.ok(
    readSrc("features/settings/tabs/general-tab.tsx").includes(
      `"${PROVIDER_ICONS_STORAGE_KEY}"`,
    ),
  );
});

test("connected apps keep their icons apart from model connections with the same id", () => {
  const store = useProviderIconsStore.getState();
  const png = "data:image/png;base64,iVBORw0KGgo=";
  store.setIcon(appIconKey("abc"), png);
  assert.equal(useProviderIconsStore.getState().icons.abc, undefined);
  assert.equal(useProviderIconsStore.getState().icons[appIconKey("abc")], png);
  store.forget(appIconKey("abc"));
});
