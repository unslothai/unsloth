// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { copyJson, sameJson } from "../src/features/chat/utils/json-values.ts";

let seed = 27739;
function random(n: number): number {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed >>> 16) % n;
}

const TEXTS = ["", "a", "é", "’", "\u2028", "\ud800", "x\ny", "__proto__", "constructor", "0", "1"];

function leaf(): unknown {
  const leaves: (() => unknown)[] = [
    () => null, () => true, () => false, () => 0, () => -0, () => 1.5, () => 1e21, () => Number.NaN,
    () => Number.POSITIVE_INFINITY, () => undefined, () => random, () => Symbol("x"),
    () => TEXTS[random(TEXTS.length)], () => new Date(random(1e6)), () => new Date(Number.NaN),
    () => new Map([[1, 2]]), () => Object("boxed"), () => Object(3), () => /x/, () => Object.create(null),
    () => ({ toJSON: () => ({ z: 1 }) }),
  ];
  return leaves[random(leaves.length)]();
}

function value(depth: number): unknown {
  const kind = depth > 3 ? 0 : random(4);
  if (kind < 2) return leaf();
  if (kind === 2) {
    const list = Array.from({ length: random(4) }, () => value(depth + 1));
    // A hole is written as null.
    if (random(10) === 0) list.length += 1;
    return list;
  }
  const object: Record<string, unknown> = {};
  for (let i = random(5); i > 0; i -= 1) {
    Object.defineProperty(object, TEXTS[random(TEXTS.length)], {
      value: value(depth + 1), configurable: true, enumerable: random(12) > 0, writable: true,
    });
  }
  return object;
}

test("a copy and a comparison give what writing the JSON out would", () => {
  let equal = 0;
  for (let i = 0; i < 20_000; i += 1) {
    const a = [value(0)];
    const b = random(3) === 0 ? JSON.parse(JSON.stringify(a)) : random(2) ? [...a] : [value(0)];
    assert.deepStrictEqual(copyJson(a), JSON.parse(JSON.stringify(a)));
    const same = JSON.stringify(a) === JSON.stringify(b);
    assert.equal(sameJson(a, b), same);
    if (same) equal += 1;
  }
  assert.ok(equal > 5_000 && equal < 19_000, `${equal} equal pairs`);
});

test("a copy is separate, and undefined stays undefined", () => {
  const source = { list: [{ text: "x" }], gone: undefined };
  const copy = copyJson(source);
  copy.list[0].text = "y";
  assert.deepEqual(source.list, [{ text: "x" }]);
  assert.deepEqual(Object.keys(copy), ["list"]);
  assert.equal(copyJson(undefined), undefined);
  assert.equal(sameJson(undefined, undefined), true);
  assert.equal(sameJson(undefined, null), false);
  assert.equal(sameJson({ a: 1, b: 2 }, { b: 2, a: 1 }), false);
});
