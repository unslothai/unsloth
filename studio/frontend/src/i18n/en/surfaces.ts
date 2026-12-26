// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { addEnglishMessages } from "../english.ts";
import { en } from "../locales/en.ts";
import type { MessageTree } from "../types.ts";
import { splitEnglish } from "./split.ts";

export const enSurfaces: MessageTree = splitEnglish(en).surfaces;

addEnglishMessages(enSurfaces);
