// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Decide = typeof import("../src/features/chat/voice/voice-decide-model.ts");

function load(answer: () => Promise<Response>): Decide {
  return loadWithStubs<Decide>(
    new URL(
      "../src/features/chat/voice/voice-decide-model.ts",
      import.meta.url,
    ),
    {
      "@/features/auth": { authFetch: answer },
      react: { useEffect: () => {}, useState: () => [null, () => {}] },
    },
  );
}

async function failureFor(answer: () => Promise<Response>) {
  const decide = load(answer);
  const err = await decide.fetchVoiceDecision().then(
    () => assert.fail("expected the read to fail"),
    (e: unknown) => e,
  );
  return decide.decisionFailure(err);
}

const json = (status: number, body: unknown) => async () =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });

test("a 403 reads as owner-only", async () => {
  const f = await failureFor(json(403, { detail: "Owner only" }));
  assert.equal(f.ownerOnly, true);
});

test("a 404, a 5xx or no response is unavailable, with the status in the detail", async () => {
  const missing = await failureFor(json(404, { detail: "Not Found" }));
  assert.deepEqual(missing, {
    ownerOnly: false,
    detail: "HTTP 404: Not Found",
  });

  const broken = await failureFor(json(500, {}));
  assert.deepEqual(broken, { ownerOnly: false, detail: "HTTP 500" });

  const offline = await failureFor(async () => {
    throw new TypeError("Failed to fetch");
  });
  assert.deepEqual(offline, { ownerOnly: false, detail: "Failed to fetch" });
});

test("the panel only says owner-only for that case", () => {
  const panel = readSrc("components/assistant-ui/voice-panel.tsx");
  assert.match(
    panel,
    /decision\.failed\.ownerOnly\s*\?\s*"voicePanel\.decideOwnerOnly"\s*:\s*"voicePanel\.decideUnavailable"/,
  );
});
