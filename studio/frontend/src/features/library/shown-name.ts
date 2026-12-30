// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { itemTitle } from "@/features/audio/records/use-record";
import type { LibraryItem } from "./api";

export const CARD_WORDS = 12;

export const shownName = (item: LibraryItem): string =>
  item.audio?.workflow === "separate" ? item.name : itemTitle(item, CARD_WORDS);

export const searchNames = (entry: { name: string } | LibraryItem): string[] =>
  "contentType" in entry ? [entry.name, shownName(entry)] : [entry.name];
