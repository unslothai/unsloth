// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isValidElement } from "react";

function sameFields(a: object, b: object, same: (x: unknown, y: unknown) => boolean): boolean {
  const [left, right] = [a as Record<string, unknown>, b as Record<string, unknown>];
  const keys = Object.keys(left);
  return (
    keys.length === Object.keys(right).length &&
    keys.every((key) => Object.hasOwn(right, key) && same(left[key], right[key]))
  );
}

/** Content drawn by the caller (a row's note): equal when it would draw the same. */
function sameContent(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) {
    return true;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((item, at) => sameContent(item, b[at]));
  }
  return (
    isValidElement<object>(a) &&
    isValidElement<object>(b) &&
    a.type === b.type &&
    a.key === b.key &&
    sameFields(a.props, b.props, sameContent)
  );
}

function sameValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (isValidElement(a)) {
    return sameContent(a, b);
  }
  return Array.isArray(a) === Array.isArray(b) && sameFields(a, b, Object.is);
}

export function sameRowProps(a: object, b: object): boolean {
  return sameFields(a, b, sameValue);
}
