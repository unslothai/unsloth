// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export class SettingsRouteAbsentError extends Error {
  constructor(route: string) {
    super(`Settings route not served by this backend: ${route}`);
    this.name = "SettingsRouteAbsentError";
  }
}

export function isSettingsRouteAbsent(error: unknown): boolean {
  return error instanceof SettingsRouteAbsentError;
}
