// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// English strings the first screen can render. Builds replace this module with the literal
// strings (vite-plugin-english-split.ts), so locales/en.ts never joins the startup bundle.

import { en } from "../locales/en.ts";
import type { MessageTree } from "../types.ts";
import { splitEnglish } from "./split.ts";

export const enStartup: MessageTree = splitEnglish(en).startup;
