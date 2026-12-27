// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The page may hear only a moment later that it is hidden again. */
const SETTLE_MS = 500;

let pictures = 0;

export const pageInPicture = () => pictures > 0;

export async function inPicture<T>(take: () => Promise<T>): Promise<T> {
  pictures += 1;
  try {
    return await take();
  } finally {
    setTimeout(() => {
      pictures -= 1;
    }, SETTLE_MS);
  }
}
