// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Object.keys order decides JSON text; undefined, functions and symbols are left out of it. */
function written(value: unknown): boolean {
  return value !== undefined && typeof value !== "function" && typeof value !== "symbol";
}

function isPlain(value: object): boolean {
  if (typeof (value as { toJSON?: unknown }).toJSON === "function") return false;
  if (Array.isArray(value)) return true;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

/** JSON.parse(JSON.stringify(value)), but strings are shared: a stored chat can hold well over 100 MB of them. */
export function copyJson<T>(value: T): T {
  if (typeof value === "number") return (Number.isFinite(value) ? value + 0 : null) as T;
  if (typeof value !== "object" || value === null) return value;
  if (!isPlain(value)) return JSON.parse(JSON.stringify(value));
  if (Array.isArray(value)) {
    return Array.from(value, (item) => (written(item) ? copyJson(item) : null)) as T;
  }
  const copy: Record<string, unknown> = {};
  for (const key of Object.keys(value)) {
    const item = (value as Record<string, unknown>)[key];
    if (!written(item)) continue;
    // Plain assignment would set the prototype.
    if (key === "__proto__") {
      Object.defineProperty(copy, key, { value: copyJson(item), configurable: true, enumerable: true, writable: true });
    } else {
      copy[key] = copyJson(item);
    }
  }
  return copy as T;
}

/** JSON.stringify(a) === JSON.stringify(b), without writing either. */
export function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null || !isPlain(a) || !isPlain(b)) {
    return JSON.stringify(a) === JSON.stringify(b);
  }
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (!sameJson(written(a[i]) ? a[i] : null, written(b[i]) ? b[i] : null)) return false;
    }
    return true;
  }
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left).filter((key) => written(left[key]));
  const others = Object.keys(right).filter((key) => written(right[key]));
  return keys.length === others.length && keys.every((key, i) => key === others[i] && sameJson(left[key], right[key]));
}
