// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// English strings of surfaces that load on use (LAZY_SURFACES in split.ts). Every module that
// names one of these keys imports this file, so the strings arrive with that module's chunk.
// Builds replace this module with the literal strings (vite-plugin-english-split.ts).

import { addEnglishMessages } from "../english.ts";
import { en } from "../locales/en.ts";
import type { MessageTree } from "../types.ts";
import { splitEnglish } from "./split.ts";

export const enSurfaces: MessageTree = splitEnglish(en).surfaces;

addEnglishMessages(enSurfaces);
