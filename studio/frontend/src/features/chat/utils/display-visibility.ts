// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DISPLAY_VISIBILITIES = ["collapsed", "auto", "expanded"] as const;

export type DisplayVisibility = (typeof DISPLAY_VISIBILITIES)[number];

export const DEFAULT_THINKING_VISIBILITY: DisplayVisibility = "collapsed";
/** Synced with the setting; a record without it was saved while "auto" was the default. */
export const THINKING_DEFAULT_VERSION = 1;
export const DEFAULT_TOOL_VISIBILITY: DisplayVisibility = "collapsed";

function isDisplayVisibility(value: unknown): value is DisplayVisibility {
  return DISPLAY_VISIBILITIES.includes(value as DisplayVisibility);
}

export function normaliseDisplayVisibility(
  value: unknown,
  fallback: DisplayVisibility,
): DisplayVisibility {
  return isDisplayVisibility(value) ? value : fallback;
}

/** Legacy boolean: `true` meant collapsed, `false` meant auto. */
export function migrateVisibility(
  stored: unknown,
  legacyCollapseByDefault: unknown,
  fallback: DisplayVisibility,
): DisplayVisibility {
  if (isDisplayVisibility(stored)) {
    return stored;
  }
  if (typeof legacyCollapseByDefault === "boolean") {
    return legacyCollapseByDefault ? "collapsed" : "auto";
  }
  return fallback;
}

export function defaultOpenFor(
  visibility: DisplayVisibility,
  active: boolean,
): boolean {
  switch (visibility) {
    case "expanded":
      return true;
    case "collapsed":
      return false;
    default:
      return active;
  }
}

export function resolveOpen(
  visibility: DisplayVisibility,
  active: boolean,
  override: boolean | null,
): boolean {
  return override ?? defaultOpenFor(visibility, active);
}

export function foldIsActive(
  foldToolsIntoThinking: boolean,
  toolVisibility: DisplayVisibility,
): boolean {
  return foldToolsIntoThinking && toolVisibility !== "expanded";
}
