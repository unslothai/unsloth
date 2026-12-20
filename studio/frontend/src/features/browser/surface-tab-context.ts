// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

/** The tab a Studio view draws in, so a view open in two tabs can tell them apart. */
export const SurfaceTabIdContext = createContext<string | null>(null);
