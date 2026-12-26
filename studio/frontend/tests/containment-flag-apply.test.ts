// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  bindContainmentFlag,
  defineContainmentFlag,
} from "../src/components/assistant-ui/containment-flag.ts";

const FLAG = defineContainmentFlag({ attribute: "data-probe", global: "__PROBE__" });
const scope = globalThis as Record<string, unknown>;

const fakeRoot = (attributes: Record<string, string> = {}) => ({
  attributes,
  setAttribute(name: string, value: string) { attributes[name] = value; },
  removeAttribute(name: string) { delete attributes[name]; },
}) as unknown as Element & { attributes: Record<string, string> };

test("the attribute is set when on and removed, not set falsy, when off", () => {
  const root = fakeRoot({ "data-probe": "on", other: "kept" });
  assert.equal(bindContainmentFlag(FLAG, () => "off", () => true).apply(root), "off");
  assert.deepEqual(root.attributes, { other: "kept" });
  assert.equal(bindContainmentFlag(FLAG, () => undefined, () => true).apply(root), "contain");
  assert.deepEqual(root.attributes, { "data-probe": "on", other: "kept" });
});

test("an engine that cannot find skipped content keeps it off, unless forced from the console", () => {
  const { apply } = bindContainmentFlag(FLAG, () => "contain", () => false);
  const root = fakeRoot();
  assert.equal(apply(root), "off");
  scope.__PROBE__ = "contain";
  try {
    assert.equal(apply(root), "contain");
    assert.deepEqual(root.attributes, { "data-probe": "on" });
  } finally {
    delete scope.__PROBE__;
  }
});

test("a build without import.meta.env, and a page without a document, still answer", () => {
  const { apply } = bindContainmentFlag(FLAG, () => { throw new TypeError("env"); }, () => true);
  assert.equal(apply(null), "contain");
  assert.equal(apply(), "contain");
});

test("the watcher runs the given apply on every assignment", () => {
  const target: Record<string, unknown> = {};
  let applied = 0;
  assert.equal(bindContainmentFlag(FLAG, () => "", () => true).watch(target, () => { applied += 1; return "off"; }), true);
  target.__PROBE__ = false;
  target.__PROBE__ = true;
  assert.equal(applied, 2);
});
