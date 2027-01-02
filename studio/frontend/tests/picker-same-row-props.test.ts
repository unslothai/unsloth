// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, type ReactNode } from "react";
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

test("a note built again from the same data keeps the row's drawing", () => {
  const Abilities = (props: { steps: number; onOpen?: () => void }) => String(props.steps);
  const Other = Abilities.bind(null);
  const row = (note: ReactNode) => ({ label: "unsloth/a", note });
  const note = (steps: number, onOpen = onClick) =>
    createElement("span", null, "steps", createElement(Abilities, { steps, onOpen }));
  assert.equal(sameRowProps(row(note(4)), row(note(4))), true);
  for (const change of [
    note(8),
    note(4, () => {}),
    createElement("div", null, "steps", createElement(Abilities, { steps: 4, onOpen: onClick })),
    createElement("span", null, "steps", createElement(Other, { steps: 4, onOpen: onClick })),
    createElement("span", { key: "b" }, "steps", createElement(Abilities, { steps: 4, onOpen: onClick })),
    createElement("span", null, "steps"),
    "steps",
    null,
  ]) {
    assert.equal(sameRowProps(row(note(4)), row(change)), false);
  }
});
