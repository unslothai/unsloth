// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { mcpSignInRequired } from "../src/features/chat/mcp-sign-in-required.ts";

const TOOL = "mcp__0123456789abcdef__whoami";

test("the backend's sign-in errors name the connector to sign in to", () => {
  assert.deepEqual(
    mcpSignInRequired(
      TOOL,
      "Error: MCP tool 'whoami' did not run: Sign in to this connector first: open Settings > Apps, MCP & Skills and choose Sign in. Tell the user.",
    ),
    {
      serverId: "0123456789abcdef",
      message:
        "Sign in to this connector first: open Settings > Apps, MCP & Skills and choose Sign in.",
    },
  );
  assert.deepEqual(
    mcpSignInRequired(
      "mcp__slack__x",
      "Error: MCP tool 'x' did not run: Sign in before using this connector. Tell the user.",
    ),
    { serverId: "slack", message: "Sign in before using this connector." },
  );
  assert.deepEqual(
    mcpSignInRequired(
      "mcp__slack__x",
      "Error: MCP tool 'x' did not run: Slack permissions changed. Sign in again. Tell the user.",
    ),
    { serverId: "slack", message: "Slack permissions changed. Sign in again." },
  );
});

test("a server id with underscores or hex is kept whole", () => {
  const result = "Error: MCP tool 'x' did not run: Sign in before using this connector. Tell the user.";
  assert.equal(
    mcpSignInRequired("mcp__google_drive_9f3a__files_list", result)?.serverId,
    "google_drive_9f3a",
  );
  assert.equal(
    mcpSignInRequired("mcp__deadbeef00112233__catalog_get-entity_b9d734f2", result)?.serverId,
    "deadbeef00112233",
  );
});

test("an envelope result is read through its text", () => {
  assert.equal(
    mcpSignInRequired(TOOL, {
      text: "Error: MCP tool 'whoami' did not run: Sign in before using this connector. Tell the user.",
      images: [],
    })?.serverId,
    "0123456789abcdef",
  );
  assert.equal(mcpSignInRequired(TOOL, { ok: true }), null);
  assert.equal(mcpSignInRequired(TOOL, undefined), null);
});

test("a tool outside MCP never asks for a sign-in", () => {
  const result = "Error: MCP tool 'x' did not run: Sign in before using this connector. Tell the user.";
  assert.equal(mcpSignInRequired("web_search", result), null);
  assert.equal(mcpSignInRequired("mcp__broken", result), null);
  assert.equal(mcpSignInRequired(123, result), null);
});

test("other MCP errors do not ask for a sign-in", () => {
  assert.equal(mcpSignInRequired(TOOL, "Error: MCP tool 'x' failed: boom"), null);
  assert.equal(
    mcpSignInRequired(TOOL, "Error: MCP tool 'x' failed: Sign in rejected"),
    null,
  );
  assert.equal(
    mcpSignInRequired(
      TOOL,
      "Error: MCP tool 'x' did not run: the MCP server refused the token (HTTP 401: it is missing, wrong or expired). Tell the user to fix this server's Authorization header in the MCP settings; calling it again will not help until then.",
    ),
    null,
  );
});

test("a successful result that mentions signing in is left alone", () => {
  assert.equal(
    mcpSignInRequired(TOOL, "Sign in page loaded. Click Sign in to continue."),
    null,
  );
  assert.equal(
    mcpSignInRequired(
      TOOL,
      "Docs say:\nError: MCP tool 'x' did not run: Sign in before using this connector. Tell the user.",
    ),
    null,
  );
});
