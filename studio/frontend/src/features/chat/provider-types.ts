// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Provider type strings, in a module that imports nothing.
 *
 * These are readable while modules are still loading, so a top-level Map or switch can use them
 * as keys. Anything the @/features/chat barrel exports can be in the cycle and cannot.
 */

export const REMOTE_UNSLOTH_PROVIDER_TYPE = "unsloth_studio";
