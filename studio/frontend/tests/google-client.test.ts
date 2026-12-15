// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { googlePersonalSetup, parseGoogleClient } from "../src/features/connectors/connector-model.ts";

const callback = "http://127.0.0.1:8888/api/mcp/servers/oauth/callback";
const client = { client_id: "123-example.apps.googleusercontent.com", client_secret: "test" };
const credentials = { id: client.client_id, secret: client.client_secret };

test("Google personal setup chooses the right AI agent client for the platform", () => {
  for (const desktop of [false, true]) {
    const url = new URL(googlePersonalSetup(desktop));
    assert.equal(url.origin, "https://console.cloud.google.com");
    assert.equal(url.searchParams.get("clientType"), desktop ? "desktop" : "web");
    assert.equal(url.searchParams.get("isAgent"), "true");
    assert.ok(url.searchParams.get("apis")?.split(",").includes("wsmcp"));
  }
});

test("desktop imports only the credentials, ignoring file-supplied endpoints", () => {
  const file = JSON.stringify({ installed: { ...client, token_uri: "https://example.org" } });
  assert.deepEqual(parseGoogleClient(file, true, callback), credentials);
  assert.equal(parseGoogleClient(file, false, callback), null);
});

test("existing web clients require an exact registered callback", () => {
  const file = JSON.stringify({ web: { ...client, redirect_uris: [callback] } });
  for (const desktop of [false, true]) {
    assert.deepEqual(parseGoogleClient(file, desktop, callback), credentials);
    assert.equal(parseGoogleClient(file, desktop, callback + "/"), null);
  }
});

test("reject malformed or ambiguous Google credentials", () => {
  for (const file of [
    "bad JSON", "null", "{}", JSON.stringify({ installed: client, web: client }),
    JSON.stringify({ installed: { client_id: client.client_id } }),
    JSON.stringify({ installed: { ...client, client_id: "invalid" } }),
    JSON.stringify({ web: { ...client, redirect_uris: callback + "/suffix" } }),
  ]) {
    assert.equal(parseGoogleClient(file, true, callback), null);
  }
});
