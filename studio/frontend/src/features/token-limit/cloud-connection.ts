// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const OWN_NETWORK =
  /^(localhost|.+\.local|127\..+|0\.0\.0\.0|10\..+|192\.168\..+|172\.(1[6-9]|2\d|3[01])\..+|\[.*\])$/;

export function isCloudConnection({ baseUrl }: { baseUrl: string }): boolean {
  try {
    return !OWN_NETWORK.test(new URL(baseUrl).hostname);
  } catch {
    return true;
  }
}
