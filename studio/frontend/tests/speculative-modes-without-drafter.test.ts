// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { shownSpecFallbackReason } from "../src/features/chat/lib/spec-fallback-reason.ts";
import {
  lacksDrafter,
  offeredSpeculativeTypes,
  SPECULATIVE_TYPES,
} from "../src/lib/speculative-modes.ts";

const without = (...modes: string[]) =>
  SPECULATIVE_TYPES.filter((mode) => !modes.includes(mode));

test("a method whose drafter the model does not have is not offered", () => {
  assert.deepEqual(offeredSpeculativeTypes(["dflash"], "auto"), without("dspark"));
  assert.deepEqual(offeredSpeculativeTypes(["dspark"], "auto"), without("dflash"));
  assert.deepEqual(offeredSpeculativeTypes([], "off"), without("dspark", "dflash"));
  assert.deepEqual(offeredSpeculativeTypes(["dflash", "dspark"], "auto"), [...SPECULATIVE_TYPES]);
});

test("an unknown file list rules nothing out", () => {
  assert.deepEqual(offeredSpeculativeTypes(null, "auto"), [...SPECULATIVE_TYPES]);
  assert.equal(lacksDrafter("dspark", null), false);
});

test("a saved choice stays in the menu and is explained", () => {
  assert.ok(offeredSpeculativeTypes(["dflash"], "dspark").includes("dspark"));
  assert.equal(lacksDrafter("dspark", ["dflash"]), true);
  assert.equal(lacksDrafter("dflash", ["dflash"]), false);
  for (const mode of ["auto", "mtp", "ngram", "mtp+ngram", "off"]) {
    assert.equal(lacksDrafter(mode, []), false);
  }
});

test("a drafter that is not published is not reported as a failed download", () => {
  const status = {
    spec_fallback_reason: "drafter_not_found",
    spec_drafter_kind: "dspark",
    spec_dspark_sidecar_absent: true,
    spec_dflash_sidecar_absent: false,
  };
  assert.equal(shownSpecFallbackReason(status), "drafter_not_published");
  assert.equal(
    shownSpecFallbackReason({ ...status, spec_dspark_sidecar_absent: false }),
    "drafter_not_found",
  );
  assert.equal(
    shownSpecFallbackReason({ ...status, spec_drafter_kind: "dflash" }),
    "drafter_not_found",
  );
  assert.equal(
    shownSpecFallbackReason({
      ...status,
      spec_drafter_kind: "dflash",
      spec_dflash_sidecar_absent: true,
    }),
    "drafter_not_published",
  );
  assert.equal(
    shownSpecFallbackReason({ ...status, spec_fallback_reason: "runtime_error" }),
    "runtime_error",
  );
  assert.equal(shownSpecFallbackReason({}), null);
});
