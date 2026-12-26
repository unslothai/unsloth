// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function isWebKitGTK(platform: string, userAgent: string): boolean {
  return (
    /linux/i.test(`${platform} ${userAgent}`) &&
    /AppleWebKit/.test(userAgent) &&
    !/android|chrom|edg/i.test(userAgent)
  );
}
