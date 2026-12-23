// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { googleDesktopCallback, googlePersonalSetup, parseGoogleClient } from "../src/features/connectors/connector-model.ts";

const callback = "http://127.0.0.1:8888/api/mcp/servers/oauth/callback";
const client = { client_id: "123-example.apps.googleusercontent.com", client_secret: "test" };
const credentials = { id: client.client_id, secret: client.client_secret };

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
    " ".repeat(65536) + JSON.stringify({ installed: client }),
    "bad JSON", "null", "{}", JSON.stringify({ installed: client, web: client }),
    JSON.stringify({ installed: { client_id: client.client_id } }),
    JSON.stringify({ installed: { ...client, client_id: "invalid" } }),
    JSON.stringify({ web: { ...client, redirect_uris: callback + "/suffix" } }),
  ]) {
    assert.equal(parseGoogleClient(file, true, callback), null);
  }
});

test("Google personal setup uses desktop clients only on HTTP loopback callbacks", () => {
  for (const host of ["127.0.0.1", "localhost", "[::1]"]) {
    const local = googleDesktopCallback(callback.replace("127.0.0.1", host));
    assert.equal(local, true);
    assert.equal(new URL(googlePersonalSetup(local)).searchParams.get("clientType"), "desktop");
  }
  for (const remote of ["https://studio.example", "http://192.168.1.1", "http://localhost.example", "https://example.trycloudflare.com"]) {
    assert.equal(googleDesktopCallback(remote), false);
    assert.equal(new URL(googlePersonalSetup(googleDesktopCallback(remote))).searchParams.get("clientType"), "web");
  }
});
