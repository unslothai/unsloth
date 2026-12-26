// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The name to save, or null to keep the old one: nothing typed, only an extension left, or no change. */
export function typedName(value: string, before: string): string | null {
  const name = value.trim();
  const dot = before.lastIndexOf(".");
  const extension = dot > 0 ? before.slice(dot).toLowerCase() : "";
  if (!name || name === before || name.toLowerCase() === extension) return null;
  return name;
}
