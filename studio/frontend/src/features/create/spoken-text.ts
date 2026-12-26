// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Spoken words after what is already there, a space apart. */
export const withSpoken = (text: string, spoken: string): string =>
  text === "" || /\s$/.test(text) ? text + spoken : `${text} ${spoken}`;
