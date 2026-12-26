// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { sameRowProps } from "../src/features/model-picker/components/model-selector/same-row-props.ts";

const onClick = () => {};
const row = () => ({
  label: "unsloth/a",
  tags: ["bf16"],
  optionProps: { id: "option-1", tabIndex: 0, "aria-current": undefined },
  memory: { repoId: "unsloth/a", sizeBytes: 5 },
  onClick,
});

test("a row built again from the same data keeps its drawing", () => {
  assert.equal(sameRowProps(row(), row()), true);
});

test("a row with any change is drawn", () => {
  for (const change of [
    { label: "unsloth/b" },
    { tags: ["4bit"] },
    { tags: ["bf16", "720p"] },
    { tags: undefined },
    { optionProps: { id: "option-2", tabIndex: 0, "aria-current": undefined } },
    { optionProps: { id: "option-1", tabIndex: 0, "aria-current": "true" } },
    { optionProps: { id: "option-1", tabIndex: 0 } },
    { memory: undefined },
    { memory: null },
    { vramEst: 4 },
  ]) {
    assert.equal(sameRowProps(row(), { ...row(), ...change }), false, JSON.stringify(change));
  }
});

test("content drawn afresh is not taken for the same", () => {
  const tooltip = () => ({ type: "span", props: { children: "a" } });
  assert.equal(sameRowProps({ tooltipText: tooltip() }, { tooltipText: tooltip() }), false);
});
