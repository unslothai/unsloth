// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The complete English baseline: the startup strings plus the strings of surfaces that load on
// use. The app never imports this file (it would put every string on the startup path); the
// parity check, the locale types and tests do. See ../README.md.

import { enStartup } from "../en/startup.ts";
import { enSurfaces } from "../en/surfaces.ts";
import { mergeMessageTrees } from "../english.ts";

export const en = mergeMessageTrees(enStartup, enSurfaces);
